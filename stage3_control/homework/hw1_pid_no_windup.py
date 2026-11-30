"""==== 阶段 3 · 作业 1：把积分关进笼子 —— 条件积分 vs 朴素积分 ====

目标
    亲手实现一版 `pid_step()`：比例 + 积分，输出限幅，积分项带条件更新。
    然后用同一串误差同时喂给「条件积分」和「朴素积分」，看谁在饱和后还记得刹车。

原理
    PID 的输出是  u = kp·e + ki·∫e dt。执行器有上限（这里是 ±0.5），
    一旦 u 顶到上限，误差却还没归零，朴素写法会继续把误差往积分里塞：
    积分状态越攒越大，等误差真的归零，输出仍然停在限幅上 —— 车冲过头，
    再反向修，来回甩。条件积分只在「输出没饱和」或「这一拍误差会把输出
    从限幅上拉回来」时才更新积分状态。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw1_pid_no_windup.py

产出
    1) 饱和 50 拍后两种写法的积分状态与输出
    2) 误差突然归零那一拍的输出（冲过头的直接证据）
    3) 误差退到 0.1 后 25 拍，两种写法能不能重新跟上
    末尾打印 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import SIM_DT

#: 仿真步长，0.02 s
DT = SIM_DT
#: 比例增益
KP = 2.0
#: 积分增益
KI = 1.0
#: 输出限幅，模拟「电机最多给这么大」
OUT_LIMIT = 0.5
#: 饱和测试用的恒定误差
E_SAT = 0.30
#: 退饱和测试用的误差
E_BACK = 0.10
#: 饱和段拍数
N_SAT = 50
#: 退饱和段拍数
N_BACK = 25


def pid_step(
    integral: float,
    error: float,
    dt: float,
    *,
    kp: float,
    ki: float,
    out_limit: float,
    anti_windup: bool = True,
) -> tuple[float, float, bool]:
    """走一拍 PID（只有 P 和 I，微分项本作业不关心）。

    参数
        integral  上一拍结束时的积分状态（∫e dt，不是 ki·∫e dt）
        error     这一拍的误差
        dt        步长，秒
        kp, ki    比例、积分增益
        out_limit 输出限幅（对称）
        anti_windup  True 用条件积分，False 用朴素积分

    返回
        (输出, 新积分状态, 这一拍是否饱和)

    提示
        1. 先算「如果无条件积分」会得到的 i_try = integral + error*dt。
        2. 再算未限幅输出 raw = kp*error + ki*i_try。
        3. out = clip(raw, -out_limit, +out_limit)，饱和就是 out != raw。
        4. 只有当 anti_windup 为假，或者「没饱和」，或者「误差的方向能把
           输出从限幅上拉回来」时，才把 integral 更新成 i_try。
        5. 判断「拉回来」：raw 超出上限且 error < 0，或 raw 低于下限且
           error > 0。用乘法写可以一句话搞定：(raw - out) * error > 0
           表示还在往限幅外面推。
    """
    raise NotImplementedError("请先实现 pid_step()")


def run_sequence(
    errors: list[float],
    *,
    integral: float = 0.0,
    kp: float = KP,
    ki: float = KI,
    out_limit: float = OUT_LIMIT,
    anti_windup: bool = True,
) -> tuple[float, float, bool]:
    """把一串误差按顺序喂进去，返回末拍的 (输出, 积分状态, 是否饱和)。

    这是脚手架，不用你写；它只是帮你把「连续 50 拍」写短一点。
    """
    out = 0.0
    saturated = False
    for error in errors:
        out, integral, saturated = pid_step(
            integral,
            error,
            DT,
            kp=kp,
            ki=ki,
            out_limit=out_limit,
            anti_windup=anti_windup,
        )
    return out, integral, saturated


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 1：把积分关进笼子 —— 条件积分 vs 朴素积分")
    print("=" * 78)
    try:
        # 1) 两个控制器都顶着 +0.3 的误差跑 50 拍，输出早就该饱和了
        out_c, i_c, sat_c = run_sequence([E_SAT] * N_SAT, anti_windup=True)
        out_n, i_n, sat_n = run_sequence([E_SAT] * N_SAT, anti_windup=False)
        print(f"1) 误差恒 +{E_SAT:.2f}、输出上限 ±{OUT_LIMIT:.1f}，连打 {N_SAT} 拍")
        print(f"   条件积分：积分状态 {i_c:.4f}  输出 {out_c:+.6f}  饱和={sat_c}")
        print(f"   朴素积分：积分状态 {i_n:.4f}  输出 {out_n:+.6f}  饱和={sat_n}")

        # 2) 误差突然归零：理想情况输出应当立刻掉到 0
        out_c0, _, _ = run_sequence([0.0], integral=i_c, anti_windup=True)
        out_n0, _, _ = run_sequence([0.0], integral=i_n, anti_windup=False)
        print("2) 下一拍误差突然归零")
        print(f"   条件积分：输出 {out_c0:+.6f}")
        print(f"   朴素积分：输出 {out_n0:+.6f}   ← 误差没了，车还在往前冲")

        # 3) 误差退到 0.1 再跑 25 拍：条件积分应当重新开始攒
        out_c2, i_c2, _ = run_sequence([E_BACK] * N_BACK, integral=i_c, anti_windup=True)
        out_n2, i_n2, _ = run_sequence([E_BACK] * N_BACK, integral=i_n, anti_windup=False)
        print(f"3) 误差退到 +{E_BACK:.2f}，再跑 {N_BACK} 拍")
        print(f"   条件积分：积分 {i_c2:.4f}  输出 {out_c2:+.6f}")
        print(f"   朴素积分：积分 {i_n2:.4f}  输出 {out_n2:+.6f}   ← 还钉在限幅上")

        ok = (
            abs(i_c) < 1e-12
            and abs(i_n - 0.30) < 1e-9
            and abs(out_c0) < 1e-12
            and abs(out_n0 - 0.30) < 1e-9
            and abs(i_c2 - 0.05) < 1e-9
            and abs(out_c2 - 0.25) < 1e-9
            and abs(out_n2 - 0.50) < 1e-12
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：饱和 50 拍后条件积分=0、朴素=0.30；"
              "归零输出 0 vs +0.30；退饱和后 0.25 vs 0.50")
        print(f" 结论：{'积分被关进笼子，饱和期间不再攒账' if ok else '还没有达到预期，回看第 4 步判断'}")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) 饱和期间条件积分的积分状态为什么是 {i_c:.4f}？"
              "如果把误差换成 -0.3，还会是 0 吗？")
        print(f" 2) 第 3 段条件积分输出 {out_c2:.2f}、朴素 {out_n2:.2f}，"
              "差出来的部分是哪一段历史造成的？")
        print(f" 3) 如果 out_limit 大到永远不饱和（比如 10），两种写法还会差 {out_n2 - out_c2:.2f} 吗？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
