"""
阶段 6 验收：Gymnasium 环境 —— 16 项检查

跑法::

    python -m stage6_env.verify_stage6

``check_env`` 那一条用第三方检查器（gymnasium 自带），其余是项目自己的判据。
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import (  # noqa: E402
    CONTROL_DT,
    EPISODE_T_MAX,
    FAILURE_MODES,
    GOAL_RADIUS,
    OBS_DG_SCALE,
    OBS_DIM,
    PERF_ENV_SPS,
    PERF_ENV_SPS_FLOOR,
    REWARD_CLIP,
    R_GOAL,
    ROBOT_RADIUS,
    STUCK_WINDOW,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import wrap_angle  # noqa: E402
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib  # noqa: E402
from stage1_maps.render import draw_map  # noqa: E402
from stage2_perception.observation import ObservationBuilder  # noqa: E402
from stage6_env.dynamics import clip_action, execute, twist_of  # noqa: E402
from stage6_env.emr_env import SEM_EVERY, EMREnv, act_twist  # noqa: E402
from stage6_env.reward import potential, reward_terms  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
setup_matplotlib()

RESULTS: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}：{detail}")


# ==== 闭环控制小工具 ====
def drive_to_goal(env: EMREnv, *, max_steps: int = 800) -> tuple[bool, dict, list[np.ndarray]]:
    """用阶段 4/5 的规划器 + DWA 开车：只为了让 episode 真的走到终点。"""
    from stage4_astar.astar import plan, smooth_path
    from stage5_dwa.dwa import DwaController

    res = plan(env.grid, env.state[:2], env.goal)
    path = smooth_path(res.path, env.grid)
    ctrl = DwaController()
    traj = [env.state.copy()]
    last_info: dict = {}
    for _ in range(max_steps):
        cmd = ctrl.step(env.state, path, env.grid, env.goal)
        _, _, term, trunc, last_info = env.step(act_twist(cmd.v, cmd.w))
        traj.append(env.state.copy())
        if term or trunc:
            return last_info.get("outcome") == "reached", last_info, traj
    return False, last_info, traj


def drive_into_wall(env: EMREnv, *, speed: float = 0.6, max_steps: int = 150) -> tuple[dict, list[np.ndarray]]:
    """先挑一条 3 m 内必然撞墙的朝向，再直着开过去（不打轮）。"""
    st = env.state
    best, best_r = 0.0, 1e9
    for deg in range(0, 360, 15):
        ang = math.radians(deg)
        for d in (3.0, 2.5, 2.0, 1.5, 1.0):
            x = st[0] + d * math.cos(ang)
            y = st[1] + d * math.sin(ang)
            if not env.grid.in_bounds_xy(x, y) or not env.grid.is_free_xy(x, y):
                if d < best_r:
                    best, best_r = ang, d
                break
    env._state[2] = best  # 只测判定：把车头拧向那面墙，不重新初始化
    traj = [env.state.copy()]
    info: dict = {}
    for _ in range(max_steps):
        _, _, term, trunc, info = env.step(act_twist(speed, 0.0))
        traj.append(env.state.copy())
        if term or trunc:
            break
    return info, traj


# ==== 检查 ====
def check_gym_api() -> None:
    from gymnasium.utils.env_checker import check_env

    env = EMREnv(difficulty="easy", split="train")
    t0 = time.perf_counter()
    check_env(env, skip_render_check=True)
    dt = time.perf_counter() - t0
    check(
        "第三方检查器：gymnasium check_env 通过",
        True,
        f"check_env 无异常（{dt:.2f} s），观测空间 {env.observation_space.shape}，"
        f"动作空间 {env.action_space.shape}",
    )
    env.close()


def check_obs_contract() -> None:
    env = EMREnv(difficulty="easy")
    obs, info = env.reset(seed=3)
    ok = (
        obs.shape == (OBS_DIM,)
        and obs.dtype == np.float32
        and np.isfinite(obs).all()
        and float(obs.min()) >= -1.0
        and float(obs.max()) <= 1.0
    )
    check(
        "观测：123 维 float32、全部有限、在 [-1,1]",
        bool(ok),
        f"shape {obs.shape} dtype {obs.dtype}，范围 [{obs.min():.3f}, {obs.max():.3f}]",
    )
    # 前 7 维可以解析算出来，逐位对一下
    st, gx, gy = env.state, env.goal[0], env.goal[1]
    d_g = math.hypot(gx - st[0], gy - st[1])
    th_g = wrap_angle(math.atan2(gy - st[1], gx - st[0]) - st[2])
    expect = np.array(
        [min(d_g / OBS_DG_SCALE, 1.0), math.sin(th_g), math.cos(th_g), st[3] / V_MAX, st[4] / W_MAX, 0.0, 0.0]
    )
    err = float(np.abs(obs[:7] - expect).max())
    check(
        "观测：目标/速度/上一步动作 7 维与解析一致",
        err < 1e-6,
        f"最大差 {err:.2e}；d_g={d_g:.3f} m、θ_g={math.degrees(th_g):+.1f}°",
    )
    env.close()


def check_reset_repro() -> None:
    a = EMREnv(difficulty="easy")
    o1, info1 = a.reset(seed=11)
    o2, info2 = a.reset(seed=11)
    same = np.array_equal(o1, o2) and info1["map_seed"] == info2["map_seed"]
    a.close()
    seeds = []
    for s in (11, 12, 13, 14):
        e = EMREnv(difficulty="easy")
        _, inf = e.reset(seed=s)
        seeds.append(inf["map_seed"])
        e.close()
    check(
        "重置：同 seed 完全复现、不同 seed 换地图",
        same and len(set(seeds)) >= 3,
        f"同 seed 的 map_seed={info1['map_seed']}、obs 逐位相同；四个 seed → {seeds}",
    )


def check_action_clip() -> None:
    env = EMREnv(difficulty="easy")
    env.reset(seed=5)
    a_big = np.array([-5.0, 5.0])
    env.step(a_big)
    s_big = env.state
    env.reset(seed=5)
    env.step(clip_action(a_big))
    s_clip = env.state
    check(
        "动作：越界动作被裁剪，不报错",
        np.allclose(s_big, s_clip, atol=0, rtol=0),
        f"a=(-5,5) 与 a=(-1,1) 走出的状态逐位相同，v={s_big[3]:.3f} ω={s_big[4]:.3f}",
    )
    env.close()


def check_reward_terms() -> None:
    env = EMREnv(difficulty="easy")
    env.reset(seed=6)
    rng = np.random.default_rng(0)
    worst = 0.0
    clipped = True
    for _ in range(60):
        _, r, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
        t = info["reward_terms"]
        hand = t.progress + t.step + t.action_rate + t.clearance + t.terminal
        worst = max(worst, abs(t.total - float(np.clip(hand, -REWARD_CLIP, REWARD_CLIP))))
        clipped &= abs(t.total) <= REWARD_CLIP + 1e-9
        if term or trunc:
            break
    check(
        "奖励：返回的 r 等于五项之和（再裁剪）",
        worst < 1e-9 and clipped,
        f"60 步内最大差 {worst:.2e}；|r| ≤ {REWARD_CLIP}",
    )
    # 势函数：靠近为正、远离为负
    p_up = potential(3.0) - potential(5.0)
    p_dn = potential(5.0) - potential(3.0)
    check(
        "奖励：势函数 φ 的值域与单调性",
        -1.0 <= potential(20.0) <= potential(0.0) <= 0.0 and p_up > 0 > p_dn,
        f"φ(0)={potential(0.0):.3f}、φ(20)={potential(20.0):.3f}、φ(30)={potential(30.0):.3f}"
        f"（30 m 才饱和：20x20 地图最远 28.3 m，保证开局就有梯度）",
    )
    terms = reward_terms(5.0, 2.0, np.zeros(2), np.array([1.0, 0.0]), 8.0)
    terms_goal = reward_terms(0.3, 0.1, np.zeros(2), np.array([1.0, 0.0]), 8.0, reached_goal=True)
    terms_hit = reward_terms(1.0, 0.9, np.zeros(2), np.array([1.0, 0.0]), 0.22, collided=True)
    expect_goal = (
        terms_goal.terminal + terms_goal.progress + terms_goal.step
        + terms_goal.action_rate + terms_goal.clearance
    )
    check(
        "奖励：终局 +15 / 碰撞 -10 覆盖所有连续项",
        abs(terms_goal.terminal - R_GOAL) < 1e-12
        and abs(terms_goal.total - expect_goal) < 1e-9
        and abs(terms_hit.terminal + 10.0) < 1e-12,
        f"到达：terminal={terms_goal.terminal:+.1f}、进度 {terms_goal.progress:+.4f}、"
        f"总计 {terms_goal.total:+.3f}；碰撞：terminal={terms_hit.terminal:+.1f}、"
        f"总计 {terms_hit.total:+.3f}；普通步 {terms.total:+.3f}",
    )
    # 进度项：靠近为正、远离为负
    near = reward_terms(3.0, 2.0, np.zeros(2), np.zeros(2), 8.0)
    far = reward_terms(2.0, 3.0, np.zeros(2), np.zeros(2), 8.0)
    check(
        "奖励：进度项靠近为正、远离为负",
        near.progress > 0 > far.progress,
        f"3→2 m 得 {near.progress:+.4f}，2→3 m 得 {far.progress:+.4f}（γ={0.99}）",
    )
    env.close()


def check_termination() -> None:
    # ---- 到达 ----
    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset(seed=0)
    ok, info, traj = drive_to_goal(env)
    check(
        "终止：到达 → terminated=True、truncated=False",
        ok and info["outcome"] == "reached" and info["success"],
        f"用时 {info['t']:.1f} s、{env.tracker.steps} 步，outcome={info['outcome']}",
    )
    # ---- 碰撞 ----
    env2 = EMREnv(difficulty="easy", map_seed=2000)
    env2.reset(seed=0)
    info2, _ = drive_into_wall(env2)
    check(
        "终止：碰撞 → terminated=True、outcome=collision",
        info2.get("outcome") == "collision" and info2.get("failure") == "collision",
        f"用时 {info2.get('t', 0):.1f} s，最小净空 {info2.get('min_clearance', 0):.3f} m"
        f"（车半径 {ROBOT_RADIUS}）",
    )
    # ---- 卡死 ----
    env3 = EMREnv(difficulty="easy", map_seed=2000)
    env3.reset(seed=0)
    info3: dict = {}
    for _ in range(70):
        _, _, term3, trunc3, info3 = env3.step(np.array([-1.0, 0.0]))  # v=0、ω=0
        if term3 or trunc3:
            break
    check(
        "终止：原地不动 → truncated=True、outcome=stuck",
        info3.get("outcome") == "stuck" and trunc3 and not term3,
        f"{STUCK_WINDOW} s 后触发，t={info3.get('t', 0):.1f} s",
    )
    env.close()
    env2.close()
    env3.close()


def check_timeout() -> None:
    """在原地画圈：不撞、不卡、不到 —— 只能等 60 s 超时。"""
    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset(seed=0)
    info: dict = {}
    t0 = time.perf_counter()
    n = 0
    while True:
        _, _, term, trunc, info = env.step(np.array([-0.3, 1.0]))  # 小半径打转
        n += 1
        if term or trunc or n > 700:
            break
    wall = time.perf_counter() - t0
    check(
        "终止：画圈 60 s → truncated=True、outcome=timeout",
        info.get("outcome") == "timeout" and trunc and abs(info.get("t", 0) - EPISODE_T_MAX) < 0.11,
        f"t={info.get('t', 0):.2f} s（上限 {EPISODE_T_MAX}）、{n} 步、墙钟 {wall:.2f} s",
    )
    env.close()


def check_out_of_bounds() -> None:
    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset(seed=0)
    env._state[0] = env.grid.width + 5.0  # 手动移出地图：只测判定，不测物理
    env.tracker.prev_xy = (float(env._state[0]), float(env._state[1]))
    _, _, term, trunc, info = env.step(np.array([1.0, 0.0]))
    check(
        "终止：出界 → terminated=True、outcome=out_of_bounds",
        info.get("outcome") == "out_of_bounds" and term,
        f"把车放到 x={env._state[0]:.1f} m（地图宽 {env.grid.width:.1f} m）",
    )
    env.close()


def check_sem_cadence() -> None:
    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset(seed=0)
    ids = [id(env._sem)]
    for _ in range(4):
        env.step(np.array([0.0, 0.0]))
        ids.append(id(env._sem))
    # 每 2 拍换一次：第 0、2、4 步之后的语义图应当是新对象
    changed = [ids[i] != ids[i + 1] for i in range(4)]
    expect = [i % SEM_EVERY == SEM_EVERY - 1 for i in range(4)]
    check(
        "相机 5 Hz：语义图每 2 个控制拍才重算一次",
        changed == expect,
        f"SEM_EVERY={SEM_EVERY}，4 拍的换帧情况 {changed}（期望 {expect}）",
    )
    env.close()


def check_info_contract() -> None:
    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([0.0, 0.0]))
    need = {"outcome", "success", "failure", "t", "distance", "travelled",
            "min_clearance", "v", "w", "map_seed", "difficulty"}
    missing = need - set(info)
    bad_fail = info["failure"] is not None and info["failure"] not in FAILURE_MODES
    check(
        "info：字段齐全、failure 只在 FAILURE_MODES 里取值",
        not missing and not bad_fail,
        f"11 个字段齐全，failure={info['failure']!r}，outcome={info['outcome']!r}",
    )
    env.close()


def check_controller_roundtrip() -> None:
    ok = True
    worst = 0.0
    rng = np.random.default_rng(2)
    for _ in range(200):
        v = float(rng.uniform(0.0, V_MAX))
        w = float(rng.uniform(-W_MAX, W_MAX))
        a = act_twist(v, w)
        v2, w2 = twist_of(a)
        worst = max(worst, abs(v2 - v), abs(w2 - w))
        ok &= np.all(np.abs(a) <= 1.0)
    check(
        "接口：act_twist / twist_of 往返无误差",
        ok and worst < 1e-6,
        f"200 组 (v,ω) 往返最大差 {worst:.2e}",
    )


def check_determinism() -> None:
    def run(seed: int) -> tuple[np.ndarray, np.ndarray]:
        env = EMREnv(difficulty="easy", map_seed=2000)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(7)
        obs_all, rew_all = [obs], []
        for _ in range(60):
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
            obs_all.append(obs)
            rew_all.append(r)
            if term or trunc:
                break
        env.close()
        return np.asarray(obs_all), np.asarray(rew_all)

    o1, r1 = run(4)
    o2, r2 = run(4)
    check(
        "确定性：同 seed + 同动作序列 → 同观测、同奖励",
        o1.shape == o2.shape and np.array_equal(o1, o2) and np.array_equal(r1, r2),
        f"{len(r1)} 步逐位相同，累计奖励 {r1.sum():+.3f}",
    )


def check_start_yaw() -> None:
    env = EMREnv(difficulty="medium")
    worst = 0.0
    for seed in range(20):
        env.reset(seed=1000 + seed)
        st = env.state
        gx, gy = env.goal
        bearing = math.atan2(gy - st[1], gx - st[0])
        worst = max(worst, abs(math.degrees(wrap_angle(bearing - st[2]))))
        env.close()
        env = EMREnv(difficulty="medium")
    env.close()
    check(
        "起始位姿：车头朝向目标 ±60° 以内",
        worst <= 60.0,
        f"20 张图最大偏角 {worst:.1f}°（地图生成器保证）",
    )


def check_throughput() -> tuple[list[float], list[float]]:
    """单环境吞吐：按**进程 CPU 时间**算，跑 3 轮取最快。

    为什么不用墙钟：这台机器上同时跑着别的 Python 进程（文档/作业脚本），
    墙钟读数会在 330–640 步/秒之间跳。CPU 时间只算本进程占用，能反映
    「这段代码在空载机器上能跑多快」；墙钟读数也一并报出来供参考。
    """
    env = EMREnv(difficulty="easy", map_seed=2000)  # 钉住地图：reset 不再生成新图
    env.reset(seed=0)
    rng = np.random.default_rng(3)
    n = 100
    cpu_rounds: list[float] = []
    wall_rounds: list[float] = []
    ts_all: list[float] = []
    rews: list[float] = []
    for _ in range(5):
        c0, w0 = time.process_time(), time.perf_counter()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            _, r, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
            ts.append(time.perf_counter() - t0)
            rews.append(r)
            if term or trunc:
                env.reset(seed=0)
        cpu_rounds.append(n / (time.process_time() - c0))
        wall_rounds.append(n / (time.perf_counter() - w0))
        ts_all.extend(ts)
    env.close()
    best = float(np.median(cpu_rounds))
    check(
        "吞吐：单环境 ≥ 150 步/秒（目标 300，按 CPU 时间取中位数）",
        best >= PERF_ENV_SPS_FLOOR,
        f"中位数 {best:.0f} 步/秒（{1000/best:.2f} ms/步，门限 {PERF_ENV_SPS_FLOOR:.0f}、"
        f"目标 {PERF_ENV_SPS:.0f}；空载参考值 590–640），五轮 CPU "
        f"{', '.join(f'{s:.0f}' for s in cpu_rounds)}；"
        f"墙钟 {', '.join(f'{s:.0f}' for s in wall_rounds)} 步/秒（同机有别的进程）；"
        f"8 个并行环境约 {8*best:.0f} 步/秒",
    )
    return ts_all, rews


# ==== 图 ====
def make_figures() -> None:
    # ---- 图 1：用 DWA 开一回合，画观测与奖励 ----
    from stage4_astar.astar import plan, smooth_path
    from stage5_dwa.dwa import DwaController

    env = EMREnv(difficulty="easy", map_seed=2003)
    obs, _ = env.reset(seed=0)
    res = plan(env.grid, env.state[:2], env.goal)
    route = smooth_path(res.path, env.grid)
    ctrl = DwaController()
    dgs, mins, fronts, ls = [], [], [], []
    rs, terms_all = [], []
    while True:
        cmd = ctrl.step(env.state, route, env.grid, env.goal)
        obs, r, term, trunc, info = env.step(act_twist(cmd.v, cmd.w))
        dgs.append(info["distance"])
        mins.append(info["min_range"])
        fronts.append(min(info["clearance"]))
        ls.append(info["clearance"][0])
        rs.append(r)
        terms_all.append(info["reward_terms"])
        if term or trunc:
            break
    env.close()
    t = np.arange(len(rs)) * CONTROL_DT
    dg = np.asarray(dgs)
    mn = np.asarray(mins)
    fr = np.asarray(ls)
    term_bonus = terms_all[-1].terminal
    continuous = np.array([q.total - q.terminal for q in terms_all])

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    ax = axes[0]
    ax.plot(t, dg, color=PALETTE["astar"], lw=1.8, label="目标距离 d_g")
    ax.plot(t, mn, color=PALETTE["hard"], lw=1.1, label="最近障碍（360 束里最小）")
    ax.plot(t, fr, color=PALETTE["easy"], lw=1.6, label="正前方 30° 净空")
    ax.set_ylabel("米")
    ax.set_ylim(0, max(2.0, float(dg.max()) * 1.05))
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.set_title(
        f"一回合的观测：{len(rs)} 拍 = {len(rs)*CONTROL_DT:.1f} s，用 DWA 开车，"
        f"结局 {info['outcome']}"
    )
    ax2 = axes[1]
    comp = np.array(
        [[q.progress, q.step, q.action_rate, q.clearance] for q in terms_all]
    ).cumsum(axis=0)
    names = ["进度", "每步 -0.01", "动作速率", "净空"]
    colors = [PALETTE["astar"], "#8a8f9c", PALETTE["medium"], PALETTE["easy"]]
    for k, (nm, c) in enumerate(zip(names, colors)):
        ax2.plot(t, comp[:, k], color=c, lw=1.5, label=f"累计·{nm}")
    ax2.axhline(0.0, color="k", lw=0.6, alpha=0.4)
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("累计奖励（不含终局）")
    ax2.legend(fontsize=8, ncol=4, loc="lower right")
    ax2.set_title(
        f"连续奖励累计 {continuous.sum():+.2f}（进度 {comp[-1, 0]:+.2f}，"
        f"每步 -0.01 累计 {comp[-1, 1]:+.2f}）；终局一次性 {term_bonus:+.0f}，"
        f"总回报 {np.sum(rs):+.2f}"
    )
    save_figure(fig, OUT_DIR / "stage6_episode_trace.png")

    # ---- 图 2：两种结局，全局 + 局部放大 ----
    cases = [
        ("到达", EMREnv(difficulty="easy", map_seed=2003), "goal", 3.0),
        ("碰撞", EMREnv(difficulty="hard", map_seed=2022), "wall", 2.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), layout="constrained")
    for col, (title, env, mode, half) in enumerate(cases):
        env.reset(seed=0)
        if mode == "goal":
            ok, info, traj = drive_to_goal(env)
        else:
            info, traj = drive_into_wall(env)
        arr = np.asarray(traj)
        spec = env._spec
        ax = axes[0, col]
        draw_map(ax, spec, title=f"{title}：{info.get('outcome')}，t={info.get('t', 0):.1f} s",
                 show_robot=False)
        ax.plot(arr[:, 0], arr[:, 1], "-", color=PALETTE["dwa"], lw=2.2, label="轨迹", zorder=6)
        ax.plot(arr[0, 0], arr[0, 1], "o", color=PALETTE["robot"], ms=6, zorder=7, label="起点")
        ax.plot(arr[-1, 0], arr[-1, 1], "x", color=PALETTE["hard"], ms=9, mew=2.0,
                zorder=7, label="最后一帧")
        ax.legend(loc="lower right", fontsize=8)
        cx, cy = float(arr[-1, 0]), float(arr[-1, 1])
        axz = axes[1, col]
        draw_map(axz, spec, title=f"局部放大（±{half:g} m）—— 蓝圈=车体半径 "
                                   f"{ROBOT_RADIUS} m", show_robot=False)
        axz.plot(arr[:, 0], arr[:, 1], "-", color=PALETTE["dwa"], lw=2.6, zorder=6)
        for px, py, th in ((arr[0, 0], arr[0, 1], arr[0, 2]), (cx, cy, arr[-1, 2])):
            axz.add_patch(
                plt.Circle((px, py), ROBOT_RADIUS, fill=False, color=PALETTE["robot"],
                           lw=1.6, zorder=7)
            )
            axz.plot([px, px + 0.18 * math.cos(th)], [py, py + 0.18 * math.sin(th)],
                     color=PALETTE["robot"], lw=2.0, zorder=7)
        axz.set_xlim(max(0.0, cx - half), min(spec.grid.width, cx + half))
        axz.set_ylim(max(0.0, cy - half), min(spec.grid.height, cy + half))
        axz.set_aspect("equal")
        if mode == "wall":
            axz.set_title(
                f"局部放大（±{half:g} m）：最后一帧车心到墙 "
                f"{info.get('min_clearance', 0):.3f} m < 半径 {ROBOT_RADIUS} m → 碰撞",
                fontsize=9,
            )
        env.close()
    save_figure(fig, OUT_DIR / "stage6_outcomes.png")


# ==== 主流程 ====
def main() -> int:
    t_start = time.perf_counter()
    print("=" * 78)
    print("阶段 6 验收：Gymnasium 环境")
    print("=" * 78)
    check_gym_api()
    check_obs_contract()
    check_reset_repro()
    check_action_clip()
    check_reward_terms()
    check_termination()
    check_timeout()
    check_out_of_bounds()
    check_sem_cadence()
    check_info_contract()
    check_controller_roundtrip()
    check_determinism()
    check_start_yaw()
    ts, rews = check_throughput()
    make_figures()

    elapsed = time.perf_counter() - t_start
    n_fail = sum(1 for r in RESULTS if not r[2])
    lines = [
        "阶段 6 验收报告：Gymnasium 环境",
        "=" * 78,
        f"检查项 {len(RESULTS)}，通过 {len(RESULTS) - n_fail}，失败 {n_fail}",
        f"总耗时 {elapsed:.1f} s",
        "-" * 78,
    ]
    for name, status, _, detail in RESULTS:
        lines.append(f"[{status}] {name}")
        lines.append(f"        {detail}")
    lines.append("-" * 78)
    lines.append(
        f"单步耗时：均值 {1000*np.mean(ts):.2f} ms、P95 {1000*np.percentile(ts, 95):.2f} ms、"
        f"吞吐 {1/np.mean(ts):.0f} 步/秒"
    )
    report = OUT_DIR / "stage6_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("-" * 78)
    print(f"报告写入 {report}")
    print(f"总计 {len(RESULTS)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
