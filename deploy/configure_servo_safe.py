# -*- coding: utf-8 -*-
"""Zero-pypot safe Feetech STS3215 single-servo ID & protection EEPROM flasher.

Replaces legacy ``configure_motor.py`` (which depended on pypot, wrote P=32, never re-locked
EEPROM Lock=1, and left thermal/overload/voltage protection unverified).

Features:
  1. Pure pyserial via ``deploy.feetech_bus`` (zero pypot/rustypot dependency).
  2. Safety guard: scans bus before writing and ABORTS if >1 servo is connected simultaneously.
  3. Writes verified STS3215 EEPROM protections in one clean unlock/lock cycle:
       - Return_Delay_Time (7)    = 0     (eliminates 500 us * 14 = 7 ms bus overhead)
       - Min/Max_Angle (9..12)    = 0..4095 (clear stale limits before assembly)
       - Max_Temp_Limit (13)      = 70 C
       - Max_Input_Voltage (14)   = 90    (9.0 V: blocks accidental 3S 12V plug-in)
       - Min_Input_Voltage (15)   = 45    (4.5 V: avoids 5.18 V standup drop false cutoff)
       - Max_Torque_Limit (16-17) = 1000  (100%)
       - Unloading_Condition (19) = 44    (Temp[4] + Current[8] + Overload[32])
       - P / D / I (21..23)       = 25 / 0 / 0 (matches XML kp=13.37 N*m/rad)
       - Protection_Current (28)  = 600   (3.90 A: allows 8.4V 3.36A peak without false trip)
       - Homing_Offset (31-32)    = 0
       - Operating_Mode (33)      = 0     (position servo)
       - Protective_Torque (34)   = 20    (20% residual torque AFTER fault triggers!)
       - Protection_Time (35)     = 150   (1.5 s sustained overload window)
       - Overload_Torque (36)     = 80    (80% overload trigger threshold)
       - ID (5)                   = <target_id>
       - Lock (55)                = 1     (MANDATORY EEPROM re-lock!)
  4. Full readback verification + centers horn at 2048 (0.0 rad) + cuts torque so servo stays cool.

Usage:
    python deploy/configure_servo_safe.py --id 20
    python deploy/configure_servo_safe.py --joint left_knee --port /dev/ttyServo
    python deploy/configure_servo_safe.py --batch --port /dev/ttyServo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.dual_policy_core import JOINT_IDS, JOINT_NAMES, RECOMMENDED_SERVO_KD, RECOMMENDED_SERVO_KP  # noqa: E402
from deploy.feetech_bus import (  # noqa: E402
    CENTER_TICK,
    FeetechPacketPort,
    REG_ACCELERATION,
    REG_D_COEFF,
    REG_GOAL_POSITION,
    REG_HOMING_OFFSET,
    REG_I_COEFF,
    REG_ID,
    REG_LOCK,
    REG_MAX_ANGLE_LIMIT,
    REG_MAX_TEMP_LIMIT,
    REG_MAX_TORQUE_LIMIT,
    REG_MAX_VOLTAGE,
    REG_MIN_ANGLE_LIMIT,
    REG_MIN_VOLTAGE,
    REG_OPERATING_MODE,
    REG_OVERLOAD_TORQUE,
    REG_P_COEFF,
    REG_PRESENT_TEMPERATURE,
    REG_PRESENT_VOLTAGE,
    REG_PROTECTION_CURRENT,
    REG_PROTECTION_TIME,
    REG_PROTECTIVE_TORQUE,
    REG_RETURN_DELAY,
    REG_TORQUE_ENABLE,
    REG_TORQUE_LIMIT,
    REG_UNLOADING_CONDITION,
    default_servo_port,
)

ID_TO_JOINT = {v: k for k, v in JOINT_IDS.items()}


def scan_online_servos(pkt: FeetechPacketPort, candidate_ids: Optional[List[int]] = None) -> List[int]:
    """Quick scan prioritizing factory ID=1 + all 14 Duck IDs, falling back to full 0..252 scan."""
    quick_ids = candidate_ids if candidate_ids is not None else sorted(set([1] + list(JOINT_IDS.values())))
    found: List[int] = []
    for sid in quick_ids:
        if pkt.ping(sid, timeout_s=0.008):
            found.append(sid)
    if found:
        return found
    print("  [扫描] 常用 ID (1 及 10..33) 未发现舵机，正在全量扫描 0..252 ...")
    for sid in range(253):
        if sid in quick_ids:
            continue
        if pkt.ping(sid, timeout_s=0.005):
            found.append(sid)
    return found


def flash_one_servo(
    pkt: FeetechPacketPort,
    target_id: int,
    *,
    kp: int = RECOMMENDED_SERVO_KP,
    kd: int = RECOMMENDED_SERVO_KD,
    ki: int = 0,
    max_temp: int = 70,
    max_v_01: int = 90,
    min_v_01: int = 45,
    unloading_mask: int = 44,
    protect_current: int = 600,
    protective_torque: int = 20,
    protection_time: int = 150,
    overload_torque: int = 80,
    center_horn: bool = True,
    allow_multi: bool = False,
) -> bool:
    if not (0 <= target_id <= 252):
        raise ValueError(f"非法舵机 ID: {target_id} (合法范围 0..252)")

    found = scan_online_servos(pkt)
    if not found:
        print("[失败] 总线上未检测到任何舵机！请确认 7.4V 供电已接通、5264-3P 线插紧、串口号正确。")
        return False
    if len(found) > 1 and not allow_multi:
        print(f"[安全中止] 检测到多颗舵机同时在线: {found}！")
        print("           为防止误刷串 ID，装机刷写时【每次只能插 1 颗舵机】！拔掉其余舵机后重试。")
        return False

    cur_id = found[0]
    joint_lbl = ID_TO_JOINT.get(target_id, "custom")
    print(f"\n>>> 检测到单颗舵机当前 ID={cur_id} -> 目标写入 ID={target_id} ({joint_lbl})")

    # 1. Cut torque & unlock EEPROM
    pkt.write_u8(cur_id, REG_TORQUE_ENABLE, 0)
    time.sleep(0.02)
    pkt.write_u8(cur_id, REG_LOCK, 0)
    time.sleep(0.02)

    # 2. Write all verified protection & dynamics EEPROM registers
    writes = [
        ("Return_Delay(7)", REG_RETURN_DELAY, [0]),
        ("Min_Angle(9-10)", REG_MIN_ANGLE_LIMIT, [0, 0]),
        ("Max_Angle(11-12)", REG_MAX_ANGLE_LIMIT, [4095 & 0xFF, (4095 >> 8) & 0xFF]),
        ("Max_Temp(13)", REG_MAX_TEMP_LIMIT, [max_temp & 0xFF]),
        ("Max_Voltage(14)", REG_MAX_VOLTAGE, [max_v_01 & 0xFF]),
        ("Min_Voltage(15)", REG_MIN_VOLTAGE, [min_v_01 & 0xFF]),
        ("Max_Torque(16-17)", REG_MAX_TORQUE_LIMIT, [1000 & 0xFF, (1000 >> 8) & 0xFF]),
        ("Unloading_Cond(19)", REG_UNLOADING_CONDITION, [unloading_mask & 0xFF]),
        ("PID(21..23)", REG_P_COEFF, [kp & 0xFF, kd & 0xFF, ki & 0xFF]),
        ("Protect_Curr(28-29)", REG_PROTECTION_CURRENT, [protect_current & 0xFF, (protect_current >> 8) & 0xFF]),
        ("Homing_Offset(31-32)", REG_HOMING_OFFSET, [0, 0]),
        ("Operating_Mode(33)", REG_OPERATING_MODE, [0]),
        ("Protect_Torque(34)", REG_PROTECTIVE_TORQUE, [protective_torque & 0xFF]),
        ("Protect_Time(35)", REG_PROTECTION_TIME, [protection_time & 0xFF]),
        ("Overload_Torque(36)", REG_OVERLOAD_TORQUE, [overload_torque & 0xFF]),
    ]
    for _, reg, payload in writes:
        pkt.write_bytes(cur_id, reg, payload)
        time.sleep(0.015)

    # 3. Change ID last, then MANDATORY Lock=1
    if cur_id != target_id:
        pkt.write_u8(cur_id, REG_ID, target_id)
        time.sleep(0.05)

    pkt.write_u8(target_id, REG_LOCK, 1)
    time.sleep(0.03)
    pkt.write_u8(target_id, REG_ACCELERATION, 0)
    pkt.write_u16(target_id, REG_TORQUE_LIMIT, 600)
    time.sleep(0.02)

    # 4. Readback verification
    if not pkt.ping(target_id, timeout_s=0.02):
        print(f"[失败] 改 ID 为 {target_id} 后 Ping 无响应！")
        return False

    checks = [
        ("ID(5)", pkt.read_u8(target_id, REG_ID), target_id),
        ("ReturnDelay(7)", pkt.read_u8(target_id, REG_RETURN_DELAY), 0),
        ("MaxTemp(13)", pkt.read_u8(target_id, REG_MAX_TEMP_LIMIT), max_temp),
        ("MaxVolt(14)", pkt.read_u8(target_id, REG_MAX_VOLTAGE), max_v_01),
        ("MinVolt(15)", pkt.read_u8(target_id, REG_MIN_VOLTAGE), min_v_01),
        ("Unload(19)", pkt.read_u8(target_id, REG_UNLOADING_CONDITION), unloading_mask),
        ("P(21)", pkt.read_u8(target_id, REG_P_COEFF), kp),
        ("D(22)", pkt.read_u8(target_id, REG_D_COEFF), kd),
        ("I(23)", pkt.read_u8(target_id, REG_I_COEFF), ki),
        ("ProtCurr(28)", pkt.read_u16(target_id, REG_PROTECTION_CURRENT), protect_current),
        ("Mode(33)", pkt.read_u8(target_id, REG_OPERATING_MODE), 0),
        ("ProtTrq(34)", pkt.read_u8(target_id, REG_PROTECTIVE_TORQUE), protective_torque),
        ("ProtTime(35)", pkt.read_u8(target_id, REG_PROTECTION_TIME), protection_time),
        ("OvldTrq(36)", pkt.read_u8(target_id, REG_OVERLOAD_TORQUE), overload_torque),
        ("Lock(55)", pkt.read_u8(target_id, REG_LOCK), 1),
    ]
    mismatches = [(k, got, exp) for k, got, exp in checks if got != exp]
    v_raw = pkt.read_u8(target_id, REG_PRESENT_VOLTAGE)
    t_raw = pkt.read_u8(target_id, REG_PRESENT_TEMPERATURE)
    v_str = f"{v_raw * 0.1:.1f}V" if v_raw is not None else "N/A"
    t_str = f"{t_raw}C" if t_raw is not None else "N/A"

    if mismatches:
        print(f"[告警] 回读存在不一致项: {mismatches} (当前电压={v_str}, 温度={t_str})")
        return False

    print(
        f"[通过] ID={target_id} ({joint_lbl}) EEPROM 全量写入并上锁 Lock=1 验证成功！\n"
        f"       PID=({kp},{kd},{ki}) | 过温={max_temp}℃ | 电压窗={min_v_01*0.1:.1f}~{max_v_01*0.1:.1f}V | "
        f"过载触发={overload_torque}%/{protection_time*0.01:.1f}s -> 降额={protective_torque}% | "
        f"实测={v_str}, {t_str}"
    )

    # 5. Center at 2048 (0.0 rad) for horn installation, then limp so servo doesn't heat up
    if center_horn:
        print("       正在以 60% 温和力矩转到机械零位 (tick=2048 / 0.0 rad)...")
        pkt.write_u16(target_id, REG_TORQUE_LIMIT, 600)
        pkt.write_u16(target_id, REG_GOAL_POSITION, CENTER_TICK)
        pkt.write_u8(target_id, REG_TORQUE_ENABLE, 1)
        time.sleep(1.2)
        pkt.write_u8(target_id, REG_TORQUE_ENABLE, 0)
        print("       已归零并自动卸力 (Torque OFF)！请趁此时按组装图套好舵盘并贴上 ID 标签。")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 免 pypot 飞特 STS3215 安全刷 ID 与防烧保护脚本")
    ap.add_argument("--port", default=default_servo_port(), help="舵机驱动板串口 (默认 /dev/ttyServo 或 /dev/ttyACM0)")
    ap.add_argument("--id", type=int, default=None, help="目标舵机 ID (如 20)")
    ap.add_argument("--joint", choices=list(JOINT_NAMES), default=None, help="按关节名自动映射 ID (如 left_knee -> 23)")
    ap.add_argument("--batch", action="store_true", help="交互式依次刷完全身 14 颗舵机 (每颗单独插拔)")
    ap.add_argument("--kp", type=int, default=RECOMMENDED_SERVO_KP)
    ap.add_argument("--kd", type=int, default=RECOMMENDED_SERVO_KD)
    ap.add_argument("--ki", type=int, default=0)
    ap.add_argument("--max-temp", type=int, default=70)
    ap.add_argument("--overload-pct", type=int, default=80, help="地址 36: 触发过载保护的力矩阈值 % (默认 80)")
    ap.add_argument("--protect-time", type=int, default=150, help="地址 35: 过载持续时间 (单位 10ms，默认 150 = 1.5s)")
    ap.add_argument("--protect-torque", type=int, default=20, help="地址 34: 触发过载后的降额保命力矩 % (默认 20，严禁设高!)")
    ap.add_argument("--protect-current", type=int, default=600, help="地址 28: 过流保护 (单位 6.5mA，默认 600 = 3.90A)")
    ap.add_argument("--min-v", type=int, default=45, help="地址 15: 最低工作电压 (单位 0.1V，默认 45 = 4.5V)")
    ap.add_argument("--max-v", type=int, default=90, help="地址 14: 最高工作电压 (单位 0.1V，默认 90 = 9.0V)")
    ap.add_argument("--no-center", action="store_true", help="刷完不转到 2048 归零位")
    ap.add_argument("--allow-multi", action="store_true", help="仅调试用：允许多舵机在线")
    args = ap.parse_args()

    if args.protect_torque > 35:
        raise SystemExit(
            f"[安全拒绝] --protect-torque={args.protect_torque}% 过高！地址 34 是触发过载保护后的『降额保命力矩』，必须 <= 35% (推荐 20%)。"
        )
    if args.id is None and args.joint is None and not args.batch:
        ap.error("请指定 --id <号>、--joint <关节名> 或 --batch 之一！")

    pkt = FeetechPacketPort(args.port, baudrate=1_000_000)
    try:
        if args.batch:
            print("=" * 68)
            print("  Open Duck Mini V2 · 14 颗 STS3215 逐颗交互式安全刷机向导")
            print("  规则：每次【只插 1 颗舵机】上电，刷完贴标签、拔下再换下一颗！")
            print("=" * 68)
            for idx, name in enumerate(JOINT_NAMES, start=1):
                sid = JOINT_IDS[name]
                ans = input(f"\n[{idx:2d}/14] 请仅插入【{name} (目标 ID={sid})】，插好后按回车开始 (输入 s 跳过 / q 退出): ").strip().lower()
                if ans == "q":
                    break
                if ans == "s":
                    continue
                flash_one_servo(
                    pkt,
                    sid,
                    kp=args.kp,
                    kd=args.kd,
                    ki=args.ki,
                    max_temp=args.max_temp,
                    max_v_01=args.max_v,
                    min_v_01=args.min_v,
                    protect_current=args.protect_current,
                    protective_torque=args.protect_torque,
                    protection_time=args.protect_time,
                    overload_torque=args.overload_pct,
                    center_horn=not args.no_center,
                    allow_multi=args.allow_multi,
                )
        else:
            target_id = args.id if args.id is not None else JOINT_IDS[args.joint]
            ok = flash_one_servo(
                pkt,
                target_id,
                kp=args.kp,
                kd=args.kd,
                ki=args.ki,
                max_temp=args.max_temp,
                max_v_01=args.max_v,
                min_v_01=args.min_v,
                protect_current=args.protect_current,
                protective_torque=args.protect_torque,
                protection_time=args.protect_time,
                overload_torque=args.overload_pct,
                center_horn=not args.no_center,
                allow_multi=args.allow_multi,
            )
            if not ok:
                sys.exit(1)
    finally:
        pkt.close()


if __name__ == "__main__":
    main()
