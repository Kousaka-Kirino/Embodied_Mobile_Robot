"""
阶段 11 · Webots extern 控制器（胶水层，本机不运行）

这个文件只有一件事该做：把 Webots 的设备读出来，交给 ``bridge.py``，
再把轮速写回去。所有容易出错的换算（坐标、角度、单位、时间步）都在 ``bridge.py``，
因为那里能用纯函数验收；这里只依赖 Webots 的 Python API，本机没装 Webots 时
import 会失败，所以 ``main()`` 里的 import 全部放在函数内部。

用法（需要真的装了 Webots）::

    # 1. 生成世界文件
    python -m stage11_webots.scene --seed 2000 --out stage11_webots/outputs/easy_2000.wbt

    # 2. 在 Webots 里打开它，控制器的 controller 字段指向 "extern"
    # 3. 用 extern 方式启动这个脚本
    python stage11_webots/controller.py --goal 12.0 10.0

exteern 控制器的约定：Webots 以子进程方式启动本脚本，并通过 ``WEBOTS_CONTROLLER_URL``
环境变量告诉它连哪个仿真；这里用 ``Robot()`` 默认构造即可。
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage11_webots.bridge import (  # noqa: E402
    SUBSTEPS,
    SensorFrame,
    WebotsBridge,
    scan_webots_to_ours,
    webots_to_state,
    wrap_angle,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Webots extern 控制器（阶段 11）")
    parser.add_argument("--goal", nargs=2, type=float, required=True, help="目标 (x, y)")
    parser.add_argument("--policy", default="straight", choices=["straight", "bc"])
    parser.add_argument("--model", default="models/bc_policy.pt")
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--print-every", type=int, default=50)
    args = parser.parse_args(argv)

    from controller import Camera, Lidar, Motor, Robot  # 只有装着 Webots 才有

    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    motors = [robot.getDevice("left wheel"), robot.getDevice("right wheel")]
    for motor in motors:
        motor.setPosition(math.inf)  # 速度控制模式
    lidar = robot.getDevice("lidar") or robot.getDevice("Lidar")
    lidar.enable(timestep)
    camera = robot.getDevice("camera") or robot.getDevice("Camera")
    if camera is not None:
        camera.enable(int(round(1000.0 / 5)))  # 5 Hz

    policy = _make_policy(args)
    bridge = WebotsBridge(policy=policy, goal_xy=(args.goal[0], args.goal[1]))
    step = 0
    while robot.step(timestep) != -1 and step < args.max_steps:
        pose = webots_to_state(robot.getSelf().getField("translation").getSFVec3f(),
                               robot.getSelf().getField("rotation").getSFRotation())
        ranges = scan_webots_to_ours(lidar.getRangeImage())
        frame = SensorFrame(stamp=robot.getTime(), pose=pose, ranges=ranges)
        cmd = bridge.step(frame)
        motors[0].setVelocity(cmd.left_rad_s)
        motors[1].setVelocity(cmd.right_rad_s)
        if step % args.print_every == 0:
            print(f"[{robot.getTime():6.2f}s] {cmd.describe()} pose=({pose[0]:.2f},{pose[1]:.2f},{math.degrees(pose[2]):+.0f}°)")
        if math.hypot(pose[0] - bridge.goal_xy[0], pose[1] - bridge.goal_xy[1]) < 0.25:
            print("到达目标")
            break
        step += 1
    return 0


def _make_policy(args: argparse.Namespace):
    """策略：``straight`` 是「朝目标直走」的假策略，用来单独验证接口；``bc`` 加载行为克隆权重。"""
    if args.policy == "straight":
        def straight(obs):
            # 观测前 3 维是 (d_g/scale, sin θ_g, cos θ_g)，直接按方位转过去
            sin_t, cos_t = float(obs[1]), float(obs[2])
            return [1.0, max(-1.0, min(1.0, 1.2 * math.atan2(sin_t, cos_t)))]

        return straight
    from stage7_ppo.imitation import BCPolicy

    return BCPolicy(path=ROOT / args.model)


if __name__ == "__main__":
    raise SystemExit(main())
