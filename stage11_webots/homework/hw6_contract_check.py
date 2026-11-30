"""
============================================================================
阶段 11 · 作业 6：五处接口，一张契约表
============================================================================

目标
----
阶段 11 的全部风险不在算法，而在五个「数据格式约定」：yaw 用轴角还是
欧拉角、激光束序从哪边数、仿真步与决策步怎么对齐、电机吃的是哪种速度、
位姿真值从哪读。这五处任何一处写错，程序都不会抛异常，只会**静默地**
让车走歪、转错、停不下来。

这道题要求你把五处接口做成一张契约表：逐项去 ``stage11_webots/bridge.py``
里找到对应的函数与常量（不是自己重写一遍），跑一个可判定的检查，打印
``PASS`` / ``FAIL`` 和一行证据。五条全 PASS 才算接上了真 Webots。

原理
----
    契约 = 「双方约定好的格式」，每条都要能用一个数值判定：

        1. yaw        轴角 (x,y,z,angle) → 绕 z 的转角；+z 与 −z 符号相反
        2. 束序       Webots: −fov/2…+fov/2 两端含；我们: −π + i·2π/n
        3. 时间步     20 ms 仿真 × SUBSTEPS 5 = 100 ms 决策
        4. 电机单位   m/s → rad/s（÷r），rad/s → RPM（×60/2π）
        5. 位姿真值   Webots 的 supervisor 读 ground truth；里程计会累积漂移

    「检查」不是再实现一遍，而是调用桥接层的函数，看返回值是否落在
    物理上应该的数值上；证据行要写出具体数字，方便事后追。

运行
----
    python stage11_webots/homework/hw6_contract_check.py

产出
----
    终端：5 行契约表（接口 / 结果 / 证据）+ 一行合计；任何一项 FAIL
          都会以退出码 1 结束
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LIDAR_BEAMS, SIM_DT, WHEEL_BASE, WHEEL_RADIUS
from stage11_webots import bridge as B
from stage11_webots.proto import robot_proto_text
from stage11_webots.scene import world_text
from stage1_maps.mapgen import make_map


def check_yaw() -> tuple[bool, str]:
    """契约 1：yaw 的轴角表示。

    去 ``bridge.py`` 找 ``yaw_from_rotation`` / ``state_to_webots`` /
    ``webots_to_state``。要验：轴 (0,0,+1,0.7) → +0.700 rad，轴
    (0,0,−1,0.7) → −0.700 rad；再随机 200 组位姿往返，误差应为 0。
    """
    raise NotImplementedError("请先实现 check_yaw()")


def check_beam_order() -> tuple[bool, str]:
    """契约 2：激光束序。

    去 ``bridge.py`` 找 ``ours_angles`` / ``webots_angles`` /
    ``nearest_index_table``。要验：360 束重排后的最大角度误差 ≤ 半束宽；
    顺带确认 ``robot_proto_text()`` 里的 ``fieldOfView`` 就是 2π。
    """
    raise NotImplementedError("请先实现 check_beam_order()")


def check_time_step() -> tuple[bool, str]:
    """契约 3：仿真步与决策步。

    去 ``bridge.py`` 找 ``SUBSTEPS``；去 ``scene.py`` 的 ``world_text`` 里
    找 ``basicTimeStep``。要验：SUBSTEPS × SIM_DT == 100 ms，且世界文件
    里写的 basicTimeStep 是 20.0 ms。
    """
    raise NotImplementedError("请先实现 check_time_step()")


def check_units() -> tuple[bool, str]:
    """契约 4：电机单位。

    去 ``bridge.py`` 找 ``wheel_angular_velocity`` 与 ``twist_to_wheels``。
    要验：0.6 m/s → 12.00 rad/s；ω=1.2 原地转 → 两轮 ∓0.204 m/s。
    """
    raise NotImplementedError("请先实现 check_units()")


def check_pose_source() -> tuple[bool, str]:
    """契约 5：位姿真值的来源。

    去 ``scene.py`` 看 ``world_text`` 有没有把机器人设成 ``supervisor TRUE``；
    再去 ``controller.py`` 看它是不是用 ``getSelf().getField("translation")``
    读位姿。要验：两处都在，且世界文件里只有 1 台机器人。
    """
    raise NotImplementedError("请先实现 check_pose_source()")


def run_contract() -> list[tuple[str, bool, str]]:
    """按顺序跑五条检查，返回 ``[(接口名, 是否通过, 证据), …]``。

    提示：直接依次调用上面五个函数即可；不要在这里重写检查逻辑。
    """
    raise NotImplementedError("请先实现 run_contract()")


def main() -> int:
    print("=" * 78)
    print(" 作业 6：五处接口，一张契约表")
    print("=" * 78)

    try:
        rows = run_contract()
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" {'接口':<12}{'结果':<6}证据")
    print(" " + "-" * 72)
    for name, passed, evidence in rows:
        mark = "PASS" if passed else "FAIL"
        print(f" {name:<12}{mark:<6}{evidence}")

    n_pass = sum(1 for _, passed, _ in rows if passed)
    ok = len(rows) == 5 and n_pass == 5
    print()
    print(f" 合计：{n_pass} PASS / {len(rows) - n_pass} FAIL"
          f"（{'五处接口全部对上' if ok else '还有接口没对上，回去看证据列'}）")

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 这五处里，哪一处错了会「车照跑但越跑越歪」，哪一处会「直接不动」？")
    print("  2. 为什么位姿要 supervisor 读真值，而不是拿轮速积分出来的里程计？")
    print("  3. 如果 fov 从 360° 改成 270°，这张表里哪几行会变？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：5 张契约全部 PASS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
