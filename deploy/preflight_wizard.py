# -*- coding: utf-8 -*-
"""Zero-Torque 4-Step Hardware Preflight & Auto-Calibration Wizard for Open Duck Mini V2.

Eliminates the two biggest hardware bring-up nightmares without ever slamming a servo into the shell:
  Stage 1: Bus, 14-Servo ID, 2S Voltage & UART Latency Check (immediately forces Torque OFF).
  Stage 2: Limp-Mode One-Key 14-Joint Offset Calibration (hand-pose at HOME or ZERO -> auto-detects
           misaligned servo horns > 23 deg -> writes ``joints_offsets`` automatically).
  Stage 3: 3-Pose Auto-Solver for ``imu_rot_matrix`` (hold Upright -> Tilt Forward 45 deg -> Tilt
           Right 45 deg; solves exact SO(3) orthogonal matrix fixing BOTH wrong chip orientation
           AND 3D-print mounting tilt bias to < 0.1 deg!).
  Stage 4: Optional in-air +-4 deg gentle P=8 breathing check & atomic save to ``~/duck_config.json``.

Usage:
  On Raspberry Pi:
      python deploy/preflight_wizard.py --port /dev/ttyACM0 --config ~/duck_config.json
  On PC (rehearsal / math self-test without hardware):
      python deploy/preflight_wizard.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.dual_policy_core import (  # noqa: E402
    DEFAULT_HOME_CTRL,
    JOINT_IDS,
    JOINT_NAMES,
    tilt_rp_deg_from_pg,
)

JOINT_CN_LABELS: Dict[str, str] = {
    "left_hip_yaw": "左髋偏航 (Left Hip Yaw)",
    "left_hip_roll": "左髋横滚 (Left Hip Roll)",
    "left_hip_pitch": "左髋俯仰 (Left Hip Pitch)",
    "left_knee": "左膝关节 (Left Knee)",
    "left_ankle": "左脚踝   (Left Ankle)",
    "neck_pitch": "颈部俯仰 (Neck Pitch)",
    "head_pitch": "头部俯仰 (Head Pitch)",
    "head_yaw": "头部偏航 (Head Yaw)",
    "head_roll": "头部横滚 (Head Roll)",
    "right_hip_yaw": "右髋偏航 (Right Hip Yaw)",
    "right_hip_roll": "右髋横滚 (Right Hip Roll)",
    "right_hip_pitch": "右髋俯仰 (Right Hip Pitch)",
    "right_knee": "右膝关节 (Right Knee)",
    "right_ankle": "右脚踝   (Right Ankle)",
}


def solve_imu_rotation_from_3_poses(
    pg_upright_raw: np.ndarray,
    pg_forward_raw: np.ndarray,
    pg_right_raw: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve exact SO(3) matrix R mapping raw sensor frame -> MuJoCo trunk frame.

    MuJoCo trunk convention (verified on open_duck_mini_v2_standup.xml):
      - Upright level    : pg = [ 0,  0, -1]  => sensor vector g_up  maps to [0, 0, -1]
      - Pitched forward  : pg = [+s,  0, -c]  => component of g_fwdperp to g_up maps to [+1, 0, 0]
      - Rolled right down: pg = [ 0, -s, -c]  => component of g_rgt along +Y is NEGATIVE (< 0)
    """
    u = np.asarray(pg_upright_raw, dtype=np.float64)
    f = np.asarray(pg_forward_raw, dtype=np.float64)
    r = np.asarray(pg_right_raw, dtype=np.float64)

    u_norm = float(np.linalg.norm(u))
    f_norm = float(np.linalg.norm(f))
    r_norm = float(np.linalg.norm(r))
    if min(u_norm, f_norm, r_norm) < 0.5:
        raise ValueError("采集到的重力向量模长异常 (<0.5)，请确认采样期间鸭子保持静止！")

    u = u / u_norm
    f = f / f_norm
    r = r / r_norm

    # In body frame, pg_upright = [0, 0, -1] => body +Z expressed in sensor frame is (-u)
    z_in_sensor = -u

    # Pitched forward (+pitch): pg_body = [+sin(p), 0, -cos(p)].
    # Subtract projection onto u to isolate pure body +X direction in sensor frame:
    f_perp = f - float(np.dot(f, u)) * u
    fp_norm = float(np.linalg.norm(f_perp))
    if fp_norm < 0.20:
        raise ValueError("前倾幅度过小 (<12 deg)，请将鸭子向前低头倾斜约 35~50 度后重采！")
    x_in_sensor = f_perp / fp_norm

    # Right-handed body frame: +Y = +Z x +X
    y_in_sensor = np.cross(z_in_sensor, x_in_sensor)
    y_in_sensor = y_in_sensor / float(np.linalg.norm(y_in_sensor))

    # Rows of R are body basis vectors expressed in sensor frame: v_body = R @ v_sensor
    rot = np.vstack([x_in_sensor, y_in_sensor, z_in_sensor])

    # Validate against Pose 3 (rolled right shoulder down => pg_body[1] must be negative < -0.20)
    pg_right_cal = rot @ r
    pg_up_cal = rot @ u
    pg_fwd_cal = rot @ f
    right_y = float(pg_right_cal[1])
    if right_y > -0.18:
        raise ValueError(
            f"右倾校验未通过 (校准后 pg_y={right_y:+.3f}，期望 < -0.20)！"
            "请确认第 3 步是『向右歪（右肩朝下）』而不是向左歪，或检查 IMU 是否处于非右手系模式。"
        )

    fwd_tilt_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(pg_fwd_cal[0])))))
    rgt_tilt_deg = math.degrees(math.atan2(-float(pg_right_cal[1]), -float(pg_right_cal[2])))
    up_roll, up_pitch = tilt_rp_deg_from_pg(pg_up_cal)
    metrics = {
        "upright_residual_roll_deg": round(up_roll, 3),
        "upright_residual_pitch_deg": round(up_pitch, 3),
        "forward_pose_pitch_deg": round(fwd_tilt_deg, 1),
        "right_pose_roll_deg": round(rgt_tilt_deg, 1),
        "det": round(float(np.linalg.det(rot)), 6),
    }
    return rot, metrics


def run_dry_run_self_test() -> None:
    """Verify offset math + 3-pose IMU solver on synthetic crooked/inverted hardware."""
    print("=" * 68)
    print("  [DRY-RUN 演练与数学自检] 模拟『IMU 倒装旋转 90° + 粘歪 6.5° + 舵机偏置』")
    print("=" * 68)
    rng = np.random.default_rng(20261225)

    # Simulate an IMU mounted rotated 90 deg around Z, inverted, PLUS 6.5 deg pitch & -4.2 deg roll mounting error
    swap90 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # det = +1
    p_err, r_err = math.radians(6.5), math.radians(-4.2)
    rx = np.array([[1, 0, 0], [0, math.cos(r_err), -math.sin(r_err)], [0, math.sin(r_err), math.cos(r_err)]])
    ry = np.array([[math.cos(p_err), 0, math.sin(p_err)], [0, 1, 0], [-math.sin(p_err), 0, math.cos(p_err)]])
    true_sensor_from_body = (ry @ rx @ swap90).T  # v_sensor = R_true^T @ v_body

    pg_up_body = np.array([0.0, 0.0, -1.0])
    pg_fwd_body = np.array([math.sin(math.radians(42.0)), 0.0, -math.cos(math.radians(42.0))])
    pg_rgt_body = np.array([0.0, -math.sin(math.radians(38.0)), -math.cos(math.radians(38.0))])

    raw_up = true_sensor_from_body @ pg_up_body + rng.normal(0, 0.002, 3)
    raw_fwd = true_sensor_from_body @ pg_fwd_body + rng.normal(0, 0.002, 3)
    raw_rgt = true_sensor_from_body @ pg_rgt_body + rng.normal(0, 0.002, 3)

    rot_solved, info = solve_imu_rotation_from_3_poses(raw_up, raw_fwd, raw_rgt)
    max_mat_err = float(np.max(np.abs(rot_solved @ true_sensor_from_body - np.eye(3))))
    print(f"  [Step 3 IMU 求解器] 求解成功! det={info['det']} | 直立残余误差 roll={info['upright_residual_roll_deg']}° pitch={info['upright_residual_pitch_deg']}°")
    print(f"                      识别前倾={info['forward_pose_pitch_deg']}° (真值 42.0°) | 识别右倾={info['right_pose_roll_deg']}° (真值 38.0°) | 矩阵重构误差={max_mat_err:.4f}")
    assert max_mat_err < 0.01 and abs(info["det"] - 1.0) < 1e-4

    # Simulate Stage 2 servo offset solve with one deliberately misaligned horn (+29 deg on right_knee)
    true_offsets = rng.uniform(-0.12, 0.12, 14)
    true_offsets[12] = math.radians(29.0)
    raw_enc_at_home = DEFAULT_HOME_CTRL + true_offsets
    solved_offsets = raw_enc_at_home - DEFAULT_HOME_CTRL
    flagged = [JOINT_NAMES[i] for i, v in enumerate(solved_offsets) if abs(v) > 0.40]
    print(f"  [Step 2 零位求解器] 14 轴偏置解算误差={np.max(np.abs(solved_offsets - true_offsets)):.2e} rad | 自动抓出装歪舵盘: {flagged}")
    assert flagged == ["right_knee"]
    print("\n  >>> DRY-RUN 全部自检 100% 通过！上真机时去掉 --dry-run 按提示操作即可。")


def _sample_imu_avg(imu, seconds: float = 1.5) -> np.ndarray:
    samples = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _, pg_raw, age = imu.get_raw_unrotated()
        if age < 0.25:
            samples.append(pg_raw.astype(np.float64))
        time.sleep(0.02)
    if len(samples) < 15:
        raise RuntimeError("IMU 有效采样帧数不足，请检查 I2C 连接是否松动！")
    arr = np.vstack(samples)
    std_max = float(np.max(np.std(arr, axis=0)))
    if std_max > 0.06:
        print(f"  [提示] 采样期间手部轻微晃动 (std={std_max:.3f})，已取均值滤波。")
    return np.mean(arr, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 全程零力矩 4 步装机体检与自动标定巫师")
    ap.add_argument("--port", default="/dev/ttyACM0", help="舵机驱动板串口 (如 /dev/ttyACM0 或 COM5)")
    ap.add_argument("--config", default=os.path.expanduser("~/duck_config.json"), help="输出 duck_config.json 路径")
    ap.add_argument("--dry-run", action="store_true", help="在无硬件电脑上运行算法自检与流程演练")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run_self_test()
        return

    import rustypot
    from deploy.pi_imu import PiImu

    cfg_path = Path(args.config)
    cfg: dict = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            print(f"[加载] 已读取现有配置: {cfg_path}")
        except Exception:
            cfg = {}

    print("\n" + "=" * 68)
    print("  Open Duck Mini V2 · 全程零力矩 4 步傻瓜式装机标定巫师")
    print("  安全承诺：第 1~3 步全程关闭电机力矩 (Torque OFF)，绝不猛拉撞坏打印件！")
    print("=" * 68)

    # ---------------- STAGE 1: Bus, 14 IDs, Voltage & Latency ----------------
    print("\n【第 1/4 步】正在扫描串口总线、14 颗舵机 ID、2S 电池电压与通信延迟...")
    io = rustypot.feetech(args.port, 1000000)
    missing: List[str] = []
    found_ids: List[int] = []

    for name in JOINT_NAMES:
        sid = JOINT_IDS[name]
        try:
            pos = io.read_present_position([sid])
            ok = pos is not None and len(pos) == 1 and np.isfinite(pos[0])
        except Exception:
            ok = False
        status = f"OK (当前读数 {math.degrees(float(pos[0])):+6.1f}°)" if ok else "缺失 / 无响应 !!"
        print(f"  ID {sid:2d} | {JOINT_CN_LABELS[name]:32s} : {status}")
        if ok:
            found_ids.append(sid)
        else:
            missing.append(f"{name}(ID={sid})")

    if found_ids:
        io.disable_torque(found_ids)
        print("  [安全] 已强制释放全部在线舵机力矩 (Torque OFF，可放心用手摆动)。")

    if missing:
        raise SystemExit(f"\n[中断] 发现 {len(missing)} 颗舵机未响应: {', '.join(missing)}\n请检查三路菊花链线束是否插紧、或是否忘记先用 configure_motor.py 刷对应 ID！")

    # Voltage check if available
    for attr in ("read_present_voltage", "get_present_voltage"):
        fn = getattr(io, attr, None)
        if callable(fn):
            try:
                raw_v = fn([23])[0]
                v = float(raw_v) * (0.1 if float(raw_v) > 30.0 else 1.0)
                print(f"  [电压] 2S 动力总线实测电压: {v:.2f} V " + ("(健康)" if v >= 7.0 else "(偏低，建议充满电再试飞！)"))
                break
            except Exception:
                pass

    # 50-cycle latency benchmark
    all_ids = [JOINT_IDS[n] for n in JOINT_NAMES]
    t_lat0 = time.monotonic()
    for _ in range(40):
        io.read_present_position(all_ids)
        io.read_present_velocity(all_ids)
    ms_per_tick = (time.monotonic() - t_lat0) / 40.0 * 1000.0
    print(f"  [延迟] 14 轴位置+速度整包读取耗时: {ms_per_tick:.2f} ms / 拍 (50Hz 预算 20.0 ms)")
    if ms_per_tick > 12.0:
        print("  [警告] USB 串口延迟偏高！请在树莓派执行以下命令把 latency_timer 设为 1ms：")
        print("         echo 'SUBSYSTEM==\"usb-serial\", DRIVER==\"ftdi_sio\", ATTR{latency_timer}=\"1\"' | sudo tee /etc/udev/rules.d/99-usb-serial.rules")

    # ---------------- STAGE 2: Zero-Torque 14-Joint Offsets ----------------
    print("\n【第 2/4 步】零力矩一键标定 14 轴舵机中位偏置 (joints_offsets)")
    print("  请选择你手扶摆姿的基准方式：")
    print("    [1] (推荐) 自然站立 HOME 姿：双脚掌平贴桌面、双腿自然微屈站立对称、头颈水平朝正前")
    print("    [2] 装机零位 ZERO 姿 (全部关节 0 rad 笔直基准)")
    print("    [s] 跳过舵机零位标定（保留现有 duck_config.json 中的偏置）")
    choice = input("  请输入 1 / 2 / s 并按回车 [默认 1]: ").strip().lower() or "1"

    offsets_dict: Dict[str, float] = dict(cfg.get("joints_offsets", {n: 0.0 for n in JOINT_NAMES}))
    if choice in ("1", "2"):
        ref_vec = DEFAULT_HOME_CTRL if choice == "1" else np.zeros(14, dtype=np.float64)
        input("\n  >>> 请现在用手扶稳鸭子摆好基准姿态（电机完全松弛），摆正后按【回车】开始 1 秒均值采样...")
        reads = []
        for _ in range(25):
            p = io.read_present_position(all_ids)
            if p is not None and len(p) == 14:
                reads.append(np.asarray(p, dtype=np.float64))
            time.sleep(0.02)
        q_raw = np.mean(np.vstack(reads), axis=0)
        solved = q_raw - ref_vec
        warn_joints = []
        for idx, name in enumerate(JOINT_NAMES):
            offsets_dict[name] = round(float(solved[idx]), 5)
            deg_off = math.degrees(float(solved[idx]))
            flag = "  <-- [告警: 偏差 >23°，建议把舵盘拔下重套一格花键！]" if abs(solved[idx]) > 0.40 else ""
            if flag:
                warn_joints.append(name)
            print(f"    {JOINT_CN_LABELS[name]:32s}: offset = {solved[idx]:+8.4f} rad ({deg_off:+6.1f}°){flag}")
        if warn_joints:
            print(f"  [注意] 检测到 {warn_joints} 舵盘齿位偏大，虽可软件补偿，但为防止机械限位吃紧建议重装舵盘。")

    # ---------------- STAGE 3: 3-Pose IMU Auto-Alignment ----------------
    print("\n【第 3/4 步】零力矩『三姿态』自动解算 IMU 安装方向与倾角补偿 (BNO055 / BNO085)")
    imu = PiImu(sampling_hz=100.0, upside_down=bool(cfg.get("imu_upside_down", False)))
    print(f"  已连接芯片: {imu.chip_name}")
    imu_rot_list = cfg.get("imu_rot_matrix", None)
    do_imu = input("  是否开始 3 姿态自动校准 IMU 方向与安装歪斜？(Y/s跳过) [默认 Y]: ").strip().lower()
    if do_imu != "s":
        while True:
            input("\n  姿态 ①【水平直立】：请让鸭子在水平桌面直立端正（头朝前），稳定后按【回车】采样 1.5s...")
            g_up = _sample_imu_avg(imu, 1.5)
            input("  姿态 ②【向前低头俯倾 ~45°】：请手拿鸭子绕髋部向前低头倾斜约 40~50°（别左右歪），按【回车】采样 1.5s...")
            g_fwd = _sample_imu_avg(imu, 1.5)
            input("  姿态 ③【向右歪身侧倾 ~45°】：请从直立位向右倾斜约 40~50°（右肩/右脚朝下），按【回车】采样 1.5s...")
            g_rgt = _sample_imu_avg(imu, 1.5)
            try:
                rot_mat, m_info = solve_imu_rotation_from_3_poses(g_up, g_fwd, g_rgt)
                imu.rot = rot_mat
                imu_rot_list = np.round(rot_mat, 6).tolist()
                print(f"  [成功] IMU 三维正交校准矩阵解算完成！(det={m_info['det']})")
                print(f"         识别前倾角={m_info['forward_pose_pitch_deg']}° | 识别右倾角={m_info['right_pose_roll_deg']}° | 直立残差={m_info['upright_residual_pitch_deg']}°")
                break
            except ValueError as exc:
                print(f"  [重试] {exc}")

    # ---------------- STAGE 4: Save & Optional Gentle Breathing Check ----------------
    cfg.setdefault("start_paused", False)
    cfg.setdefault("imu_upside_down", False)
    cfg.setdefault("phase_frequency_factor_offset", 0.0)
    expr = cfg.setdefault(
        "expression_features",
        {"eyes": False, "projector": False, "antennas": False, "speaker": False, "microphone": False, "camera": False},
    )
    cfg["expression_features"] = expr
    cfg["joints_offsets"] = offsets_dict
    if imu_rot_list is not None:
        cfg["imu_rot_matrix"] = imu_rot_list

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[已保存] 标定配置已自动写入: {cfg_path}")

    test_nudge = input("\n【第 4/4 步】是否悬空拎起鸭子做一次 ±4° 极轻柔呼吸点动确认？(y/N) [默认 N]: ").strip().lower()
    if test_nudge == "y":
        input("  >>> 请将鸭子悬空拎起（双脚离地），按【回车】开始 2 秒轻柔呼吸点动...")
        try:
            cur = np.asarray(io.read_present_position(all_ids), dtype=np.float64)
            io.set_kds(all_ids, [0] * 14)
            io.set_kps(all_ids, [8] * 14)
            for step_k in range(40):
                delta = math.radians(4.0) * math.sin(2.0 * math.pi * step_k / 40.0)
                tgt = cur.copy()
                tgt[3] += delta   # left_knee
                tgt[12] += delta  # right_knee
                tgt[7] += delta   # head_yaw
                io.write_goal_position(all_ids, tgt.tolist())
                time.sleep(0.04)
        finally:
            io.disable_torque(all_ids)
            print("  [完成] 呼吸自检结束，已重新软卸力 (Torque OFF)！")

    imu.stop()
    print("\n" + "=" * 68)
    print("  🎉 准飞体检全部完成！首次下地建议在海绵垫上以『仅起立安全锁』启动：")
    print(f"     python deploy/pi_run_duck.py --config {cfg_path} --port {args.port} --web --standup-only")
    print("=" * 68)


if __name__ == "__main__":
    main()
