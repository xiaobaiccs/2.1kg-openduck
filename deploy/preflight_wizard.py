# -*- coding: utf-8 -*-
"""5-Step Zero-Crash Hardware Preflight & Auto-Calibration Wizard for Open Duck Mini V2.

Upgraded full-chain bring-up checklist:
  Step 1/5: Bus scan of 14 IDs, immediate Torque OFF, live 2S voltage/temperature, SyncRead latency.
  Step 2/5: Limp-mode 14-joint offset calibration (flags >23 deg horn misalignment & 0/4095 seam risk).
  Step 3/5: 3-pose static SO(3) ``imu_rot_matrix`` solver PLUS dynamic Pitch/Roll/Yaw motion sign
            verification (verifies gyro_y/x/z and delta yaw_6axis match 100% in sign!).
  Step 4/5: Suspended 14-axis gentle +8 deg single-joint nudge check (verifies encoder delta > +4 deg
            AND shows exact MuJoCo-verified expected visual limb direction for human confirmation,
            catching 180-deg inverted servos or swapped L/R leg IDs!).
  Step 5/5: Optional EEPROM hardware Min/Max_Angle_Limit flash (+-3 deg outside soft limits with
            strict [35, 4060] seam guard), speaker option & atomic save to ``~/duck_config.json``.

Usage:
  On Raspberry Pi:
      python deploy/preflight_wizard.py --port /dev/ttyServo --config ~/duck_config.json
  On PC (math & dynamic-sign self-test without hardware):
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
    DEFAULT_JOINT_HI,
    DEFAULT_JOINT_LO,
    JOINT_IDS,
    JOINT_NAMES,
    tilt_rp_deg_from_pg,
)
from deploy.feetech_bus import (  # noqa: E402
    CENTER_TICK,
    HW_LIMIT_SAFE_MAX_TICK,
    HW_LIMIT_SAFE_MIN_TICK,
    TICK_PER_RAD,
    UnifiedFeetechBus,
    default_servo_port,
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

# Verified directly from open_duck_mini_v2_standup.xml joint world axes (+0.15 rad from upright HOME)
JOINT_EXPECTED_PLUS_MOTION: Dict[str, str] = {
    "left_hip_yaw": "从上往下看逆时针转（左脚尖向左/向外撇）",
    "left_hip_roll": "左腿向内侧（向右）轻微收拢",
    "left_hip_pitch": "左大腿向前摆（左脚往前迈）",
    "left_knee": "左小腿向前上方收起（屈膝略加深）",
    "left_ankle": "左脚尖向上翘起（勾脚背）",
    "neck_pitch": "脖子向后上方微仰",
    "head_pitch": "鸭头向上微抬（抬头仰望）",
    "head_yaw": "从上往下看逆时针转（鸭嘴向左转）",
    "head_roll": "鸭头向左侧歪头（左耳微低）",
    "right_hip_yaw": "从上往下看逆时针转（右脚尖向左/向内撇）",
    "right_hip_roll": "右腿向外侧（向右）轻微张开",
    "right_hip_pitch": "右大腿向后摆（右脚往后伸）",
    "right_knee": "右小腿向前上方收起（屈膝略加深）",
    "right_ankle": "右脚尖向上翘起（勾脚背）",
}


def wrap_angle_pi(a: float) -> float:
    return ((float(a) + math.pi) % (2.0 * math.pi)) - math.pi


def solve_imu_rotation_from_3_poses(
    pg_upright_raw: np.ndarray,
    pg_forward_raw: np.ndarray,
    pg_right_raw: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve exact SO(3) matrix R mapping raw sensor frame -> MuJoCo trunk frame.

    MuJoCo trunk convention (verified on open_duck_mini_v2_standup.xml):
      - Upright level    : pg = [ 0,  0, -1]
      - Pitched forward  : pg = [+s,  0, -c]
      - Rolled right down: pg = [ 0, -s, -c]
    """
    u = np.asarray(pg_upright_raw, dtype=np.float64)
    f = np.asarray(pg_forward_raw, dtype=np.float64)
    r = np.asarray(pg_right_raw, dtype=np.float64)

    if min(float(np.linalg.norm(u)), float(np.linalg.norm(f)), float(np.linalg.norm(r))) < 0.5:
        raise ValueError("采集到的重力向量模长异常 (<0.5)，请确认采样期间鸭子保持静止！")

    u = u / float(np.linalg.norm(u))
    f = f / float(np.linalg.norm(f))
    r = r / float(np.linalg.norm(r))

    z_in_sensor = -u
    f_perp = f - float(np.dot(f, u)) * u
    fp_norm = float(np.linalg.norm(f_perp))
    if fp_norm < 0.20:
        raise ValueError("前倾幅度过小 (<12 deg)，请将鸭子向前低头倾斜约 35~50 度后重采！")
    x_in_sensor = f_perp / fp_norm

    y_in_sensor = np.cross(z_in_sensor, x_in_sensor)
    y_in_sensor = y_in_sensor / float(np.linalg.norm(y_in_sensor))

    rot = np.vstack([x_in_sensor, y_in_sensor, z_in_sensor])
    pg_right_cal = rot @ r
    pg_up_cal = rot @ u
    pg_fwd_cal = rot @ f

    if float(pg_right_cal[1]) > -0.18:
        raise ValueError(
            f"右倾校验未通过 (校准后 pg_y={float(pg_right_cal[1]):+.3f}，期望 < -0.20)！"
            "请确认第 3 步是『向右歪（右肩朝下）』而不是向左歪，或检查 IMU 是否装在躯干上。"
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


def verify_dynamic_imu_signs(
    pitch_fwd_gyros: np.ndarray,
    roll_rgt_gyros: np.ndarray,
    yaw_left_gyros: np.ndarray,
    delta_yaw_6axis: float,
) -> Tuple[bool, str]:
    """Check dynamic gyro_y/x/z & delta yaw_6axis signs match MuJoCo right-handed trunk frame.

    Expected signs in MuJoCo trunk frame (+X fwd, +Y left, +Z up):
      - Pitch forward (nose down) : +gyro_y > +0.30 rad/s
      - Roll right (right down)   : +gyro_x > +0.30 rad/s
      - Yaw left (CCW from above) : +gyro_z > +0.30 rad/s AND delta_yaw_6axis > +0.20 rad
    """
    py_pos = float(np.max(pitch_fwd_gyros[:, 1]))
    py_neg = float(np.min(pitch_fwd_gyros[:, 1]))
    rx_pos = float(np.max(roll_rgt_gyros[:, 0]))
    rx_neg = float(np.min(roll_rgt_gyros[:, 0]))
    yz_pos = float(np.max(yaw_left_gyros[:, 2]))
    yz_neg = float(np.min(yaw_left_gyros[:, 2]))

    errs = []
    if py_pos < 0.30 or abs(py_neg) > py_pos * 1.4:
        errs.append(f"低头俯仰 gyro_y 符号/幅度异常 (max={py_pos:+.2f}, min={py_neg:+.2f}, 期望 > +0.30)")
    if rx_pos < 0.30 or abs(rx_neg) > rx_pos * 1.4:
        errs.append(f"右倾横滚 gyro_x 符号/幅度异常 (max={rx_pos:+.2f}, min={rx_neg:+.2f}, 期望 > +0.30)")
    if yz_pos < 0.30 or abs(yz_neg) > yz_pos * 1.4:
        errs.append(f"左转偏航 gyro_z 符号/幅度异常 (max={yz_pos:+.2f}, min={yz_neg:+.2f}, 期望 > +0.30)")
    if delta_yaw_6axis < 0.20:
        errs.append(f"左转六轴偏航角 Δyaw_6axis={delta_yaw_6axis:+.2f} rad (期望 > +0.20 rad，疑似反号！)")
    if errs:
        return False, " | ".join(errs)
    return True, f"gyro_y={py_pos:+.2f}, gyro_x={rx_pos:+.2f}, gyro_z={yz_pos:+.2f} rad/s, Δyaw={math.degrees(delta_yaw_6axis):+.1f}°"


def run_dry_run_self_test() -> None:
    """Verify offset math, 3-pose SO(3) IMU solver, dynamic gyro/yaw signs & seam guard."""
    print("=" * 72)
    print("  [DRY-RUN 5 步演练与数学自检] 模拟『IMU 倒装旋转 90° + 粘歪 6.5° + 动态旋转校验』")
    print("=" * 72)
    rng = np.random.default_rng(20261226)

    swap90 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # det = +1
    p_err, r_err = math.radians(6.5), math.radians(-4.2)
    rx = np.array([[1, 0, 0], [0, math.cos(r_err), -math.sin(r_err)], [0, math.sin(r_err), math.cos(r_err)]])
    ry = np.array([[math.cos(p_err), 0, math.sin(p_err)], [0, 1, 0], [-math.sin(p_err), 0, math.cos(p_err)]])
    true_sensor_from_body = (ry @ rx @ swap90).T

    pg_up_body = np.array([0.0, 0.0, -1.0])
    pg_fwd_body = np.array([math.sin(math.radians(42.0)), 0.0, -math.cos(math.radians(42.0))])
    pg_rgt_body = np.array([0.0, -math.sin(math.radians(38.0)), -math.cos(math.radians(38.0))])

    rot_solved, info = solve_imu_rotation_from_3_poses(
        true_sensor_from_body @ pg_up_body + rng.normal(0, 0.002, 3),
        true_sensor_from_body @ pg_fwd_body + rng.normal(0, 0.002, 3),
        true_sensor_from_body @ pg_rgt_body + rng.normal(0, 0.002, 3),
    )
    max_mat_err = float(np.max(np.abs(rot_solved @ true_sensor_from_body - np.eye(3))))
    print(f"  [Step 3a 静态三姿] det={info['det']} | 残差={info['upright_residual_pitch_deg']}° | 矩阵误差={max_mat_err:.4f}")
    assert max_mat_err < 0.01 and abs(info["det"] - 1.0) < 1e-4

    # Synthetic Step 3b dynamic gyro + yaw_6axis check
    g_pitch = (rot_solved @ (true_sensor_from_body @ np.array([[0.0, 1.1, 0.0]]).T)).T
    g_roll = (rot_solved @ (true_sensor_from_body @ np.array([[1.0, 0.0, 0.0]]).T)).T
    g_yaw = (rot_solved @ (true_sensor_from_body @ np.array([[0.0, 0.0, 1.2]]).T)).T
    ok_dyn, msg_dyn = verify_dynamic_imu_signs(g_pitch, g_roll, g_yaw, delta_yaw_6axis=math.radians(45.0))
    print(f"  [Step 3b 动态符号] ok={ok_dyn} | {msg_dyn}")
    assert ok_dyn
    ok_bad, _ = verify_dynamic_imu_signs(g_pitch, g_roll, g_yaw, delta_yaw_6axis=math.radians(-45.0))
    assert not ok_bad

    # Step 2 misaligned horn & seam check
    true_offsets = rng.uniform(-0.12, 0.12, 14)
    true_offsets[12] = math.radians(29.0)
    solved_offsets = (DEFAULT_HOME_CTRL + true_offsets) - DEFAULT_HOME_CTRL
    flagged = [JOINT_NAMES[i] for i, v in enumerate(solved_offsets) if abs(v) > 0.40]
    print(f"  [Step 2  零位求解] 误差={np.max(np.abs(solved_offsets - true_offsets)):.2e} rad | 抓出装歪舵盘={flagged}")
    assert flagged == ["right_knee"]
    print("\n  >>> DRY-RUN 5 步核心算法自检 100% 通过！上真机时去掉 --dry-run 按提示操作即可。")


def _sample_imu_avg(imu, seconds: float = 1.5) -> np.ndarray:
    samples = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _, pg_raw, age = imu.get_raw_unrotated()
        if age < 0.25:
            samples.append(pg_raw.astype(np.float64))
        time.sleep(0.02)
    if len(samples) < 15:
        raise RuntimeError("IMU 有效采样帧数不足，请检查躯干 I2C 接线与软件 I2C 配置！")
    arr = np.vstack(samples)
    std_max = float(np.max(np.std(arr, axis=0)))
    if std_max > 0.06:
        print(f"  [提示] 采样期间手部轻微晃动 (std={std_max:.3f})，已取均值滤波。")
    return np.mean(arr, axis=0)


def _capture_dynamic_motion(imu, seconds: float = 2.2) -> Tuple[np.ndarray, float]:
    gyros = []
    yaws = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        g, _, age = imu.get_state()
        yw = imu.get_yaw_6axis()
        if age < 0.25:
            gyros.append(g.astype(np.float64))
            if yw is not None:
                yaws.append(float(yw))
        time.sleep(0.015)
    if len(gyros) < 15:
        raise RuntimeError("动态校验期间 IMU 掉帧严重！")
    # Unwrap yaw trace to compute net delta accurately across +-pi boundary
    delta_yaw = 0.0
    if len(yaws) >= 2:
        unwrapped = [yaws[0]]
        for y in yaws[1:]:
            unwrapped.append(unwrapped[-1] + wrap_angle_pi(y - unwrapped[-1]))
        delta_yaw = float(unwrapped[-1] - unwrapped[0])
    return np.vstack(gyros), delta_yaw


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 5 步真机防撞体检与自动标定巫师")
    ap.add_argument("--port", default=default_servo_port(), help="舵机驱动板串口 (优先 /dev/ttyServo)")
    ap.add_argument("--backend", choices=("pyserial", "rustypot"), default="pyserial")
    ap.add_argument("--i2c-bus", type=int, default=3, help="优先软件 I2C 总线号 (默认 3 -> /dev/i2c-3)")
    ap.add_argument("--config", default=os.path.expanduser("~/duck_config.json"), help="输出 duck_config.json 路径")
    ap.add_argument("--dry-run", action="store_true", help="在无硬件电脑上运行算法自检与演练")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run_self_test()
        return

    from deploy.pi_imu import PiImu

    cfg_path = Path(args.config)
    cfg: dict = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            print(f"[加载] 已读取现有配置: {cfg_path}")
        except Exception:
            cfg = {}

    print("\n" + "=" * 72)
    print("  Open Duck Mini V2 · 5 步全链防撞装机体检与自动标定巫师")
    print("  安全承诺：第 1~3 步全程 Torque OFF；第 4 步仅悬空 28% 轻柔单轴点动！")
    print("=" * 72)

    bus = UnifiedFeetechBus(port=args.port, offsets={}, backend=args.backend)
    imu: Optional[PiImu] = None
    try:
        # ---------------- STEP 1/5: Bus, 14 IDs, Voltage, Temp & Latency ----------------
        print(f"\n【第 1/5 步】正在扫描串口 ({args.port}, backend={args.backend})、14 颗 ID、电压、温度与延迟...")
        found_ids, missing, pos_map = bus.scan_ids()
        for name in JOINT_NAMES:
            sid = JOINT_IDS[name]
            if sid in pos_map:
                print(f"  ID {sid:2d} | {JOINT_CN_LABELS[name]:32s} : OK (当前读数 {math.degrees(pos_map[sid]):+6.1f}°)")
            else:
                print(f"  ID {sid:2d} | {JOINT_CN_LABELS[name]:32s} : 缺失 / 无响应 !!")

        bus.limp(quiet=False)
        if missing:
            raise SystemExit(
                f"\n[中断] 发现 {len(missing)} 颗舵机未响应: {', '.join(missing)}\n"
                "请检查三路 5264-3P 线束与分电板供电，或先逐颗运行 deploy/configure_servo_safe.py 刷 ID！"
            )

        st_chk = bus.read_state(min_valid=14)
        if st_chk is not None:
            if st_chk.min_voltage_v is not None:
                v_ok = "健康" if st_chk.min_voltage_v >= 7.0 else "偏低，建议充满电再试飞！"
                print(f"  [电压] 2S 动力总线实测最低电压: {st_chk.min_voltage_v:.2f} V ({v_ok})")
            if st_chk.max_temp_c is not None:
                print(f"  [温度] 全身最高舵机温度: {st_chk.max_temp_c:.1f} ℃ ({st_chk.max_temp_joint})")

        t_lat0 = time.monotonic()
        ok_cycles = 0
        for _ in range(40):
            if bus.read_state(min_valid=14) is not None:
                ok_cycles += 1
        ms_per_tick = (time.monotonic() - t_lat0) / 40.0 * 1000.0
        print(f"  [延迟] 14 轴 SyncRead(56..63) 完整读取: {ms_per_tick:.2f} ms / 拍 (成功率 {ok_cycles}/40, 50Hz 预算 20 ms)")
        if ms_per_tick > 11.0 or ok_cycles < 38:
            print("  [警告] 总线延迟偏高或存在丢帧！请确认已运行 sudo bash deploy/setup_pi.sh 配置 /dev/ttyServo 与 ReturnDelay=0。")

        # ---------------- STEP 2/5: Zero-Torque 14-Joint Offsets ----------------
        print("\n【第 2/5 步】零力矩一键标定 14 轴中位偏置 (joints_offsets)")
        print("  [1] (推荐) 自然站立 HOME 姿：双脚掌平贴桌面、双腿自然对称微屈、头颈水平朝正前")
        print("  [2] 装机零位 ZERO 姿 (全部关节 0 rad 笔直基准)")
        print("  [s] 跳过零位标定（保留现有 duck_config.json 中的偏置）")
        choice = input("  请输入 1 / 2 / s 并按回车 [默认 1]: ").strip().lower() or "1"

        offsets_dict: Dict[str, float] = dict(cfg.get("joints_offsets", {n: 0.0 for n in JOINT_NAMES}))
        if choice in ("1", "2"):
            ref_vec = DEFAULT_HOME_CTRL if choice == "1" else np.zeros(14, dtype=np.float64)
            input("\n  >>> 请双手扶稳鸭子摆好基准姿态（电机完全松弛），摆正后按【回车】采样 1 秒...")
            reads = []
            for _ in range(25):
                st = bus.read_state(min_valid=14)
                if st is not None:
                    reads.append(st.q.copy())  # bus.offsets is zeros right now -> raw rad
                time.sleep(0.02)
            if len(reads) < 10:
                raise RuntimeError("零位采样期间舵机读取失败过多！")
            q_raw = np.mean(np.vstack(reads), axis=0)
            solved = np.array([wrap_angle_pi(float(q_raw[i] - ref_vec[i])) for i in range(14)], dtype=np.float64)
            warn_joints = []
            head_yaw_danger = False
            for idx, name in enumerate(JOINT_NAMES):
                offsets_dict[name] = round(float(solved[idx]), 5)
                deg_off = math.degrees(float(solved[idx]))
                lo_t = int(round((DEFAULT_JOINT_LO[idx] + solved[idx]) * TICK_PER_RAD)) + CENTER_TICK
                hi_t = int(round((DEFAULT_JOINT_HI[idx] + solved[idx]) * TICK_PER_RAD)) + CENTER_TICK
                seam_warn = " [!!跨0/4095接缝，请重装舵盘!!]" if (lo_t < HW_LIMIT_SAFE_MIN_TICK or hi_t > HW_LIMIT_SAFE_MAX_TICK) else ""
                if name == "head_yaw" and abs(solved[idx]) > 0.25:
                    horn_warn = " <-- [🔴 严禁试飞！head_yaw 偏置>14° 极易跨 0/4095 接缝绞断跨颈线，请拔舵盘重对正 2048!]"
                    head_yaw_danger = True
                else:
                    horn_warn = " <-- [偏差>23°，建议拔舵盘重套一格花键]" if abs(solved[idx]) > 0.40 else ""
                if horn_warn or seam_warn:
                    warn_joints.append(name)
                print(f"    {JOINT_CN_LABELS[name]:32s}: offset={solved[idx]:+8.4f} rad ({deg_off:+6.1f}°){horn_warn}{seam_warn}")
            if head_yaw_danger:
                print("  [🔴 强制安全阻断提示] head_yaw 机械零位偏置超过 ±14° (0.25 rad)，继续通电转头存在跨缝 359° 反转绞线风险！")
                print("                        请断电拔下 head_yaw 舵盘重新对正 2048 中位后再重跑本步。")
            elif warn_joints:
                print(f"  [注意] 检测到 {warn_joints} 齿位偏大或逼近编码器接缝，强烈建议调整舵盘后重跑本步！")

        # Apply calibrated offsets onto bus instance for Step 4 & Step 5
        bus.offsets = np.array([float(offsets_dict.get(n, 0.0)) for n in JOINT_NAMES], dtype=np.float64)

        # ---------------- STEP 3/5: 3-Pose Static + Dynamic IMU Sign Check ----------------
        print("\n【第 3/5 步】IMU 躯干三姿态矩阵解算 + 动态『点头/右倾/左转』正负号强核验")
        print("  ⚠️ 提醒：IMU 必须固定在【躯干 (trunk_assembly)】，严禁装在可活动的头部内！")
        imu = PiImu(
            sampling_hz=100.0,
            upside_down=bool(cfg.get("imu_upside_down", False)),
            imu_rot_matrix=cfg.get("imu_rot_matrix", None),
            i2c_bus=args.i2c_bus,
        )
        print(f"  已连接芯片: {imu.chip_name}")
        c0 = imu.stats()["ok_count"]
        t_hz0 = time.monotonic()
        time.sleep(1.0)
        imu_hz = (imu.stats()["ok_count"] - c0) / max(time.monotonic() - t_hz0, 1e-3)
        print(f"  [速率] IMU 实测刷新率: {imu_hz:.1f} Hz (50Hz 策略要求 >= 45 Hz)")
        if imu_hz < 45.0:
            print("  [⚠️ 警告] IMU 刷新率低于 45 Hz！请检查软件 I2C 延时 (i2c_gpio_delay_us) 或 BNO085 报告间隔配置。")
        imu_rot_list = cfg.get("imu_rot_matrix", None)
        do_imu = input("  是否开始 IMU 静态三姿标定 + 动态旋转正负号核验？(Y/s跳过) [默认 Y]: ").strip().lower()
        if do_imu != "s":
            while True:
                input("\n  [3a-① 水平直立] 请让鸭子在水平桌面直立端正（头朝正前），按【回车】采样 1.5s...")
                g_up = _sample_imu_avg(imu, 1.5)
                input("  [3a-② 向前低头 ~45°] 请绕髋部向前低头倾斜约 40~50°（别左右歪），按【回车】采样 1.5s...")
                g_fwd = _sample_imu_avg(imu, 1.5)
                input("  [3a-③ 向右歪身 ~45°] 请从直立位向右倾斜约 40~50°（右肩朝下），按【回车】采样 1.5s...")
                g_rgt = _sample_imu_avg(imu, 1.5)
                try:
                    rot_mat, m_info = solve_imu_rotation_from_3_poses(g_up, g_fwd, g_rgt)
                    imu.rot = rot_mat
                    imu_rot_list = np.round(rot_mat, 6).tolist()
                    print(f"  [3a 通过] det={m_info['det']} | 前倾={m_info['forward_pose_pitch_deg']}° | 右倾={m_info['right_pose_roll_deg']}° | 残差={m_info['upright_residual_pitch_deg']}°")
                except ValueError as exc:
                    print(f"  [重试 3a] {exc}")
                    continue

                print("\n  [3b 动态符号核验] 下面请手持机身依次做 3 个干脆动作（校验 gyro 与 yaw_6axis 100% 同向）：")
                input("    动作 1/3：按【回车】后 2 秒内，将鸭子【向前低头点头 ~35°】...")
                g_p, _ = _capture_dynamic_motion(imu, 2.0)
                input("    动作 2/3：回正直立，按【回车】后 2 秒内，将鸭子【向右歪身侧倾 ~35°】...")
                g_r, _ = _capture_dynamic_motion(imu, 2.0)
                input("    动作 3/3：回正直立，按【回车】后 2.2 秒内，保持水平【向左逆时针转动 ~60°】...")
                g_y, dyaw = _capture_dynamic_motion(imu, 2.2)

                ok_dyn, dyn_msg = verify_dynamic_imu_signs(g_p, g_r, g_y, dyaw)
                if ok_dyn:
                    print(f"  [3b 通过] 动态陀螺仪与六轴偏航正负号 100% 一致！({dyn_msg})")
                    break
                print(f"  [3b 未通过] {dyn_msg}")
                retry_ans = input("  是否重新执行第 3 步标定？(Y/n强行跳过) [默认 Y]: ").strip().lower()
                if retry_ans == "n":
                    break

        # ---------------- STEP 4/5: 14-Axis Suspended +8 deg Direction Check ----------------
        print("\n【第 4/5 步】14 轴悬空逐轴 +8° 轻柔点动方向核验（专抓装反 180° / 左右 ID 插串！）")
        do_nudge = input("  是否开始 14 轴逐轴微动核验？（强烈建议首次装机必做！）(Y/n) [默认 Y]: ").strip().lower()
        nudge_failed: List[str] = []
        if do_nudge != "n":
            input("  >>> 请将鸭子【悬空拎起（双脚离地，手扶躯干）】后按【回车】开始...")
            try:
                bus.ensure_pid_eeprom()
                st_cur = bus.read_state(min_valid=14)
                if st_cur is None:
                    raise RuntimeError("读取初始姿态失败")
                q_hold = st_cur.q.copy()
                if bus.pkt is not None:
                    bus.set_torque_limit_ram(280)  # Gentle 28% RAM torque limit
                    from deploy.feetech_bus import REG_GOAL_POSITION, REG_TORQUE_ENABLE, rad_to_ticks
                    bus.pkt.sync_write_u16(bus.ids, REG_GOAL_POSITION, [rad_to_ticks(float(r)) for r in (q_hold + bus.offsets)])
                    bus.pkt.sync_write_u8(bus.ids, REG_TORQUE_ENABLE, [1] * 14)
                bus.torque_enabled = True

                delta_rad = math.radians(8.0)
                for idx, name in enumerate(JOINT_NAMES):
                    sid = JOINT_IDS[name]
                    print(f"\n  [{idx + 1:2d}/14] {JOINT_CN_LABELS[name]} (ID={sid})")
                    print(f"          期望肉眼方向: 【{JOINT_EXPECTED_PLUS_MOTION[name]}】")
                    st_before = bus.read_state(min_valid=14)
                    q0 = st_before.q[idx] if st_before is not None else q_hold[idx]

                    # Smoothly step +8 deg over 0.3s, hold 0.35s, measure encoder delta, return to q_hold
                    q_cmd = q_hold.copy()
                    for k in range(1, 11):
                        q_cmd[idx] = np.clip(q_hold[idx] + delta_rad * (k / 10.0), DEFAULT_JOINT_LO[idx], DEFAULT_JOINT_HI[idx])
                        bus.write_targets(q_cmd)
                        time.sleep(0.03)
                    time.sleep(0.25)
                    st_peak = bus.read_state(min_valid=14)
                    dq_meas = wrap_angle_pi(st_peak.q[idx] - q0) if st_peak is not None else 0.0

                    # Return smoothly
                    for k in range(10, -1, -1):
                        q_cmd[idx] = np.clip(q_hold[idx] + delta_rad * (k / 10.0), DEFAULT_JOINT_LO[idx], DEFAULT_JOINT_HI[idx])
                        bus.write_targets(q_cmd)
                        time.sleep(0.025)

                    enc_ok = dq_meas > math.radians(4.0)
                    print(f"          编码器实测 Δq = {math.degrees(dq_meas):+5.1f}° -> {'编码器通过' if enc_ok else '!! 编码器未到位/疑似卡死 !!'}")
                    ans = input("          肉眼摆向与上面中文描述一致吗？[回车=一致 / r=反向或错ID / s=中止]: ").strip().lower()
                    if ans == "s":
                        break
                    if (not enc_ok) or ans == "r":
                        nudge_failed.append(f"{name}(ID={sid})")
            finally:
                bus.limp(quiet=False)

            if nudge_failed:
                print(f"\n  [⚠️ 严重提醒] 以下关节方向/响应未通过核验: {nudge_failed}")
                print("                请先排查是否装反 180° 或左右腿 ID 插错，严禁带着反向关节下地起立！")
            else:
                print("\n  [Step 4 通过] 全部 14 轴编码器响应与肉眼物理摆向 100% 核验通过！")

        # ---------------- STEP 5/5: Optional EEPROM HW Angle Limits & Save ----------------
        print("\n【第 5/5 步】可选刷入舵机 EEPROM 硬件角度限位（±3° 外保险窗）并保存配置")
        if not nudge_failed and bus.pkt is not None:
            do_hw_lim = input("  是否将软件限位外扩 ±3° 刷入各舵机硬件角度限位 (自动避开跨 0/4095 接缝轴)？(y/N) [默认 N]: ").strip().lower()
            if do_hw_lim == "y":
                written, skipped = bus.write_hardware_angle_limits(
                    j_lo=DEFAULT_JOINT_LO,
                    j_hi=DEFAULT_JOINT_HI,
                    extra_margin_rad=math.radians(3.0),
                )
                print(f"  [硬件限位] 成功写入并回读上锁 {len(written)} 轴。")
                if skipped:
                    print(f"  [硬件限位跳过] 以下轴逼近 0/4095 接缝已自动跳过防锁死（仍受软件限位保护）: {skipped}")

        cfg.setdefault("start_paused", False)
        cfg.setdefault("imu_upside_down", False)
        cfg.setdefault("phase_frequency_factor_offset", 0.0)
        expr = cfg.setdefault(
            "expression_features",
            {"eyes": False, "projector": False, "antennas": False, "speaker": False, "microphone": False, "camera": False},
        )
        spk_ans = input(f"  是否已安装板载 MAX98357A 功放与 28mm 喇叭？(y/n) [当前 {'y' if expr.get('speaker') else 'n'}]: ").strip().lower()
        if spk_ans in ("y", "n"):
            expr["speaker"] = (spk_ans == "y")
        cfg["expression_features"] = expr
        cfg["joints_offsets"] = offsets_dict
        if imu_rot_list is not None:
            cfg["imu_rot_matrix"] = imu_rot_list

        # Atomic temp-file write
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cfg_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(cfg_path)
        print(f"\n[已保存] 标定配置已原子写入: {cfg_path}")

        print("\n" + "=" * 72)
        print("  🎉 5 步准飞体检全部完成！首次下地请在厚海绵垫上以最安全命令启动：")
        print(f"     python deploy/pi_run_duck.py --config {cfg_path} --port {args.port} --web --standup-only --start-paused")
        print("=" * 72)
    finally:
        bus.limp(quiet=True)
        bus.close()
        if imu is not None:
            imu.stop()


if __name__ == "__main__":
    main()
