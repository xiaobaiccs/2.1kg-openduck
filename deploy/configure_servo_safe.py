# -*- coding: utf-8 -*-
"""Zero-pypot safe Feetech STS3215 single-servo ID & protection EEPROM flasher.

Replaces legacy ``configure_motor.py`` (which depended on pypot, wrote P=32, never re-locked
EEPROM Lock=1, and left thermal/overload/voltage protection unverified).

Features:
  1. Pure pyserial via ``deploy.feetech_bus`` (zero pypot/rustypot dependency).
  2. Safety guard: scans bus before writing and ABORTS if >1 servo is connected simultaneously.
  3. Writes verified STS3215 EEPROM protections in one clean unlock/lock cycle:
       - Min/Max_Angle (9..12)    = 0..4095 (clear stale limits before assembly; pass --keep-limits to preserve)
       - Max_Temp_Limit (13)      = 70 C
       - Max_Input_Voltage (14)   = 90    (9.0 V: blocks accidental 3S 12V plug-in)
       - Min_Input_Voltage (15)   = 50    (5.0 V: >=2.5 V/cell safe floor, clears 5.18 V pulse)
       - Max_Torque_Limit (16-17) = 1000  (100%)
       - Unloading_Condition (19) = 46    (Sensor[2] + Temp[4] + Current[8] + Overload[32])
       - P / D / I (21..23)       = 25 / 0 / 0 (matches XML kp=13.37 N*m/rad)
       - Protection_Current (28)  = 500   (3.25 A: STS memory-table suggested upper limit)
       - Homing_Offset (31-32)    = 0
       - Operating_Mode (33)      = 0     (position servo)
       - Protective_Torque (34)   = 20    (20% residual torque AFTER fault triggers!)
       - Protection_Time (35)     = 150   (1.5 s sustained overload window)
       - Overload_Torque (36)     = 80    (80% overload trigger threshold)
       - Addr 7 (Reserved/Delay)  = read-only by default (use --set-return-delay only if firmware supports it)
       - ID (5)                   = <target_id>
       - Lock (55)                = 1     (MANDATORY EEPROM re-lock!)
  4. Supports strictly read-only ``--dump-all`` register snapshot (Phase BIT2, Overcurrent_Time 38,
     Present_Current 69, limits, PID, Lock) before writing anything to EEPROM.

Usage:
    python deploy/configure_servo_safe.py --dump-all --port /dev/ttyServo
    python deploy/configure_servo_safe.py --id 20
    python deploy/configure_servo_safe.py --joint left_knee --port /dev/ttyServo
    python deploy/configure_servo_safe.py --batch --port /dev/ttyServo
"""

from __future__ import annotations

import argparse
import json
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
    REG_OVERCURRENT_TIME,
    REG_OVERLOAD_TORQUE,
    REG_P_COEFF,
    REG_PHASE,
    REG_PRESENT_CURRENT,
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
    dump_servo_registers,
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


def dump_all_online_servos(pkt: FeetechPacketPort, json_out: Optional[str] = None) -> dict:
    """Strictly read-only full register audit of all online servos (zero EEPROM writes, zero torque)."""
    found = scan_online_servos(pkt)
    if not found:
        print("[失败] 总线上未检测到任何舵机！请确认供电、5264-3P 接线与串口号。")
        return {}
    print("=" * 108)
    print(f"  STS3215 纯只读寄存器快照（共检测到 {len(found)} 颗在线舵机，零写入、零上力矩）")
    print("=" * 108)
    print(
        f"{'ID':>3s} {'Joint':<16s} {'Phase(18)':>10s} {'SpdUnit':>9s} {'PID':>9s} {'Lim[Min,Max]':>13s} "
        f"{'Unld':>4s} {'Curr28':>6s} {'T38':>4s} {'Temp/V':>11s} {'Curr69':>7s} {'Lock':>4s}"
    )
    print("-" * 108)
    report: dict = {}
    bit2_seen = set()
    for sid in found:
        snap = dump_servo_registers(pkt, sid)
        jname = ID_TO_JOINT.get(sid, "unknown")
        snap["joint_name"] = jname
        report[str(sid)] = snap
        ph = snap["phase_18"]
        b2 = snap["phase_bit2_fine_speed"]
        if b2 is not None:
            bit2_seen.add(b2)
        ph_s = f"0x{ph:02X}(B2={b2})" if ph is not None else "N/A"
        unit_s = "0.0146RPM" if b2 == 1 else ("0.732RPM" if b2 == 0 else "N/A")
        pid_s = f"{snap['p_coeff_21']}/{snap['d_coeff_22']}/{snap['i_coeff_23']}"
        lim_s = f"[{snap['min_angle_limit']},{snap['max_angle_limit']}]"
        v_s = f"{snap['present_voltage_01v_62']*0.1:.1f}V" if snap["present_voltage_01v_62"] is not None else "N/A"
        t_s = f"{snap['present_temp_c_63']}C" if snap["present_temp_c_63"] is not None else "N/A"
        c_ma = f"{snap['present_current_69']*6.5:.0f}mA" if snap["present_current_69"] is not None else "N/A"
        print(
            f"{sid:3d} {jname:<16s} {ph_s:>10s} {unit_s:>9s} {pid_s:>9s} {lim_s:>13s} "
            f"{str(snap['unloading_condition_19']):>4s} {str(snap['protection_current_28']):>6s} "
            f"{str(snap['overcurrent_time_38']):>4s} {f'{t_s}/{v_s}':>11s} {c_ma:>7s} {str(snap['lock_55']):>4s}"
        )
    print("-" * 108)
    if len(bit2_seen) > 1:
        print("[告警] 检测到多颗舵机 Phase(18) BIT2 速度单位不一致（混批固件），上机前务必核查！")
    elif len(bit2_seen) == 1:
        b2v = next(iter(bit2_seen))
        print(f"[信息] 所有在线舵机 Phase BIT2 一致为 {b2v}（{'细单位 0.0146 RPM/cnt' if b2v == 1 else '粗单位 0.732 RPM/cnt (50x)'}），pi_run_duck.py 将自动匹配。")
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[保存] 完整只读快照已导出至: {out_p}")
    return report


def flash_one_servo(
    pkt: FeetechPacketPort,
    target_id: int,
    *,
    kp: int = RECOMMENDED_SERVO_KP,
    kd: int = RECOMMENDED_SERVO_KD,
    ki: int = 0,
    max_temp: int = 70,
    max_v_01: int = 90,
    min_v_01: int = 50,
    unloading_mask: int = 46,
    protect_current: int = 500,
    protective_torque: int = 20,
    protection_time: int = 150,
    overload_torque: int = 80,
    keep_limits: bool = False,
    set_return_delay: Optional[int] = None,
    center_horn: bool = True,
    allow_multi: bool = False,
) -> bool:
    if not (0 <= target_id <= 252):
        raise ValueError(f"非法舵机 ID: {target_id} (合法范围 0..252)")
    if protect_current > 500:
        print(f"[WARN] protect_current={protect_current} 高于官方 STS 表建议上限 500 (3.25A)，请确认实物子型号支持！")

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
    old_lo = pkt.read_u16(cur_id, REG_MIN_ANGLE_LIMIT)
    old_hi = pkt.read_u16(cur_id, REG_MAX_ANGLE_LIMIT)
    print(f"\n>>> 检测到单颗舵机当前 ID={cur_id} -> 目标写入 ID={target_id} ({joint_lbl}) | 原限位=[{old_lo}, {old_hi}]")

    # 1. Cut torque & unlock EEPROM
    pkt.write_u8(cur_id, REG_TORQUE_ENABLE, 0)
    time.sleep(0.02)
    pkt.write_u8(cur_id, REG_LOCK, 0)
    time.sleep(0.02)

    # 2. Write all verified protection & dynamics EEPROM registers
    writes = []
    if set_return_delay is not None:
        writes.append(("Return_Delay(7)", REG_RETURN_DELAY, [set_return_delay & 0xFF]))
    if not keep_limits:
        writes.append(("Min_Angle(9-10)", REG_MIN_ANGLE_LIMIT, [0, 0]))
        writes.append(("Max_Angle(11-12)", REG_MAX_ANGLE_LIMIT, [4095 & 0xFF, (4095 >> 8) & 0xFF]))
    writes.extend([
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
    ])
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

    # 4. Readback verification (plus read-only diagnostics on Phase 18 & Overcurrent_Time 38)
    if not pkt.ping(target_id, timeout_s=0.02):
        print(f"[失败] 改 ID 为 {target_id} 后 Ping 无响应！")
        return False

    checks = [
        ("ID(5)", pkt.read_u8(target_id, REG_ID), target_id),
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
    if set_return_delay is not None:
        checks.append(("ReturnDelay(7)", pkt.read_u8(target_id, REG_RETURN_DELAY), set_return_delay & 0xFF))
    mismatches = [(k, got, exp) for k, got, exp in checks if got != exp]
    v_raw = pkt.read_u8(target_id, REG_PRESENT_VOLTAGE)
    t_raw = pkt.read_u8(target_id, REG_PRESENT_TEMPERATURE)
    phase_raw = pkt.read_u8(target_id, REG_PHASE)
    oc_t_raw = pkt.read_u8(target_id, REG_OVERCURRENT_TIME)
    addr7_raw = pkt.read_u8(target_id, REG_RETURN_DELAY)
    v_str = f"{v_raw * 0.1:.1f}V" if v_raw is not None else "N/A"
    t_str = f"{t_raw}C" if t_raw is not None else "N/A"
    ph_str = f"0x{phase_raw:02X}(BIT2={(phase_raw>>2)&1})" if phase_raw is not None else "N/A"
    oct_str = f"{oc_t_raw*10}ms" if oc_t_raw is not None else "N/A"

    if mismatches:
        print(f"[告警] 回读存在不一致项: {mismatches} (当前电压={v_str}, 温度={t_str})")
        return False

    print(
        f"[通过] ID={target_id} ({joint_lbl}) EEPROM 全量写入并上锁 Lock=1 验证成功！\n"
        f"       PID=({kp},{kd},{ki}) | 过温={max_temp}℃ | 电压窗={min_v_01*0.1:.1f}~{max_v_01*0.1:.1f}V | "
        f"卸载位={unloading_mask} | 过流={protect_current*6.5/1000:.2f}A (T38={oct_str}) | "
        f"过载={overload_torque}%/{protection_time*0.01:.1f}s -> 降额={protective_torque}%\n"
        f"       只读核验: Phase(18)={ph_str} | Addr7={addr7_raw} | 实测={v_str}, {t_str}"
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
    ap.add_argument("--dump-all", action="store_true", help="纯只读扫描并导出所有在线舵机关键寄存器快照（零写入、零上力矩）")
    ap.add_argument("--json-out", default="", help="配合 --dump-all 将只读快照保存为 JSON 文件")
    ap.add_argument("--id", type=int, default=None, help="目标舵机 ID (如 20)")
    ap.add_argument("--joint", choices=list(JOINT_NAMES), default=None, help="按关节名自动映射 ID (如 left_knee -> 23)")
    ap.add_argument("--batch", action="store_true", help="交互式依次刷完全身 14 颗舵机 (每颗单独插拔)")
    ap.add_argument("--kp", type=int, default=RECOMMENDED_SERVO_KP)
    ap.add_argument("--kd", type=int, default=RECOMMENDED_SERVO_KD)
    ap.add_argument("--ki", type=int, default=0)
    ap.add_argument("--max-temp", type=int, default=70)
    ap.add_argument("--unloading-mask", type=int, default=46, help="地址 19: 硬件卸载掩码 (默认 46 = 编码器+过温+过流+过载)")
    ap.add_argument("--overload-pct", type=int, default=80, help="地址 36: 触发过载保护的力矩阈值 % (默认 80)")
    ap.add_argument("--protect-time", type=int, default=150, help="地址 35: 过载持续时间 (单位 10ms，默认 150 = 1.5s)")
    ap.add_argument("--protect-torque", type=int, default=20, help="地址 34: 触发过载后的降额保命力矩 % (默认 20，严禁设高!)")
    ap.add_argument("--protect-current", type=int, default=500, help="地址 28: 过流保护 (单位 6.5mA，默认 500 = 3.25A，官方表建议上限)")
    ap.add_argument("--min-v", type=int, default=50, help="地址 15: 最低工作电压 (单位 0.1V，默认 50 = 5.0V)")
    ap.add_argument("--max-v", type=int, default=90, help="地址 14: 最高工作电压 (单位 0.1V，默认 90 = 9.0V)")
    ap.add_argument("--keep-limits", action="store_true", help="保留舵机原有 Min/Max 硬件角度限位，不重置为 0..4095")
    ap.add_argument("--set-return-delay", type=int, default=None, help="可选写入地址 7 (现行 STS 表标为 Reserved，默认不写)")
    ap.add_argument("--no-center", action="store_true", help="刷完不转到 2048 归零位")
    ap.add_argument("--allow-multi", action="store_true", help="仅调试用：允许多舵机在线")
    args = ap.parse_args()

    if args.protect_torque > 35:
        raise SystemExit(
            f"[安全拒绝] --protect-torque={args.protect_torque}% 过高！地址 34 是触发过载保护后的『降额保命力矩』，必须 <= 35% (推荐 20%)。"
        )
    if not args.dump_all and args.id is None and args.joint is None and not args.batch:
        ap.error("请指定 --dump-all、--id <号>、--joint <关节名> 或 --batch 之一！")

    pkt = FeetechPacketPort(args.port, baudrate=1_000_000)
    try:
        if args.dump_all:
            rep = dump_all_online_servos(pkt, json_out=(args.json_out or None))
            if not rep:
                sys.exit(1)
        elif args.batch:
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
                    unloading_mask=args.unloading_mask,
                    protect_current=args.protect_current,
                    protective_torque=args.protect_torque,
                    protection_time=args.protect_time,
                    overload_torque=args.overload_pct,
                    keep_limits=args.keep_limits,
                    set_return_delay=args.set_return_delay,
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
                unloading_mask=args.unloading_mask,
                protect_current=args.protect_current,
                protective_torque=args.protect_torque,
                protection_time=args.protect_time,
                overload_torque=args.overload_pct,
                keep_limits=args.keep_limits,
                set_return_delay=args.set_return_delay,
                center_horn=not args.no_center,
                allow_multi=args.allow_multi,
            )
            if not ok:
                sys.exit(1)
    finally:
        pkt.close()


if __name__ == "__main__":
    main()
