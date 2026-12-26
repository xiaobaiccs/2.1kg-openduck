# -*- coding: utf-8 -*-
"""Unified pure-pyserial Feetech STS3215 half-duplex bus driver (with optional rustypot fallback).

Eliminates Linux serial-port contention (rustypot vs pyserial) by using a single atomic
SyncRead (0x82) transaction over registers 56..63 (8 bytes: Present_Position, Present_Speed,
Present_Load, Present_Voltage, Present_Temperature) for all 14 servos (~4.5 ms @ 1 Mbps).

Verified Feetech STS3215 (SMS_STS) Control Table (little-endian for 2-byte registers):
  EPROM (requires Torque_Enable=0 and Lock=0 to write; always restore Lock=1 afterward):
    5     ID                    (1B)
    7     Reserved / ReturnDelay(1B, Reserved in current STS table; read-only by default)
    9-10  Min_Angle_Limit       (2B, 0..4095)
    11-12 Max_Angle_Limit       (2B, 0..4095)
    13    Max_Temperature_Limit (1B, deg C, set 70)
    14    Max_Input_Voltage     (1B, unit 0.1 V, set 90 -> 9.0 V)
    15    Min_Input_Voltage     (1B, unit 0.1 V, set 50 -> 5.0 V; above 2.5 V/cell, clears 5.18 V pulse)
    16-17 Max_Torque_Limit      (2B, 0..1000, set 1000)
    18    Phase                 (1B, BIT2 selects speed unit: 1=0.0146 RPM/cnt, 0=0.732 RPM/cnt; read-only!)
    19    Unloading_Condition   (1B, bitmask: Sensor[2] + Temp[4] + Current[8] + Overload[32] = 46)
    21    P_Coefficient         (1B, set 25 == XML kp 13.37 N*m/rad)
    22    D_Coefficient         (1B, set 0)
    23    I_Coefficient         (1B, set 0)
    28-29 Protection_Current    (2B, unit 6.5 mA; set 500 -> 3.25 A, STS table suggested upper limit)
    30    Angle_Resolution      (1B, read-only diagnostic)
    31-32 Homing_Offset         (2B, sign-magnitude bit 11, set 0)
    33    Operating_Mode        (1B, 0 = position servo)
    34    Protective_Torque     (1B, post-fault residual torque %, set 20)
    35    Protection_Time       (1B, unit 10 ms, set 150 -> 1.5 s)
    36    Overload_Torque       (1B, overload trigger threshold %, set 80)
    38    Overcurrent_Time      (1B, unit 10 ms, default 200 -> 2.0 s; readback diagnostic)
  SRAM (volatile, zero EEPROM wear):
    40    Torque_Enable         (1B, 0 = OFF, 1 = ON)
    41    Acceleration          (1B, 0 = max / unthrottled)
    42-43 Goal_Position         (2B, 0..4095)
    46-47 Running_Speed         (2B, readback diagnostic)
    48-49 Torque_Limit          (2B, 0..1000 -> 0..100%, used for soft ramp power-on & crouch)
    55    Lock                  (1B, 0 = unlock EPROM, 1 = lock EPROM)
    56-57 Present_Position      (2B, 0..4095 unsigned in Mode 0; 2048 == 0.0 rad)
    58-59 Present_Speed         (2B, sign-magnitude: bit 15 = direction; unit set by Phase BIT2)
    60-61 Present_Load          (2B, sign-magnitude: bit 10 = direction, 0..1000 -> 0.1%)
    62    Present_Voltage       (1B, unit 0.1 V)
    63    Present_Temperature   (1B, deg C)
    69-70 Present_Current       (2B, unit 6.5 mA, diagnostic readback)
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from deploy.dual_policy_core import (
    DEFAULT_JOINT_HI,
    DEFAULT_JOINT_LO,
    JOINT_IDS,
    JOINT_NAMES,
    RECOMMENDED_SERVO_KD,
    RECOMMENDED_SERVO_KP,
)

# Protocol constants
BROADCAST_ID = 0xFE
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_READ = 0x82
INST_SYNC_WRITE = 0x83

# Verified STS3215 register addresses
REG_ID = 5
REG_BAUD_RATE = 6
REG_RETURN_DELAY = 7
REG_MIN_ANGLE_LIMIT = 9
REG_MAX_ANGLE_LIMIT = 11
REG_MAX_TEMP_LIMIT = 13
REG_MAX_VOLTAGE = 14
REG_MIN_VOLTAGE = 15
REG_MAX_TORQUE_LIMIT = 16
REG_PHASE = 18
REG_UNLOADING_CONDITION = 19
REG_P_COEFF = 21
REG_D_COEFF = 22
REG_I_COEFF = 23
REG_PROTECTION_CURRENT = 28
REG_ANGLE_RESOLUTION = 30
REG_HOMING_OFFSET = 31
REG_OPERATING_MODE = 33
REG_PROTECTIVE_TORQUE = 34
REG_PROTECTION_TIME = 35
REG_OVERLOAD_TORQUE = 36
REG_OVERCURRENT_TIME = 38
REG_TORQUE_ENABLE = 40
REG_ACCELERATION = 41
REG_GOAL_POSITION = 42
REG_RUNNING_SPEED = 46
REG_TORQUE_LIMIT = 48
REG_LOCK = 55
REG_PRESENT_POSITION = 56
REG_PRESENT_SPEED = 58
REG_PRESENT_LOAD = 60
REG_PRESENT_VOLTAGE = 62
REG_PRESENT_TEMPERATURE = 63
REG_PRESENT_CURRENT = 69

# Joint group index masks (14-axis order: 0..4 left leg, 5..8 head/neck, 9..13 right leg)
LEG_JOINT_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_JOINT_INDICES = (5, 6, 7, 8)

# Conversion constants (matches rustypot STS3215: 2048 -> 0.0 rad, 4096 ticks = 2*pi rad)
TICKS_PER_REV = 4096
CENTER_TICK = 2048
RAD_PER_TICK = (2.0 * math.pi) / float(TICKS_PER_REV)
TICK_PER_RAD = float(TICKS_PER_REV) / (2.0 * math.pi)
HW_LIMIT_SAFE_MIN_TICK = 35
HW_LIMIT_SAFE_MAX_TICK = 4060


def default_servo_port() -> str:
    """Prefer udev-pinned /dev/ttyServo on Raspberry Pi; fall back to /dev/ttyACM0."""
    if os.path.exists("/dev/ttyServo"):
        return "/dev/ttyServo"
    return "/dev/ttyACM0"


def checksum(body: Sequence[int]) -> int:
    return (~sum(body)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: Sequence[int] = ()) -> bytes:
    length = len(params) + 2
    body = [servo_id & 0xFF, length & 0xFF, instruction & 0xFF] + [p & 0xFF for p in params]
    cs = checksum(body)
    return bytes([0xFF, 0xFF] + body + [cs])


def ticks_to_rad(raw_u16: int) -> float:
    """Decode STS3215 12-bit unsigned position (0..4095, center 2048) to radians in [-pi, pi)."""
    # In Mode 0 position is 0..4095; handle rare sign-magnitude negative bit gracefully
    if raw_u16 & 0x8000:
        ticks = -(raw_u16 & 0x7FFF)
    else:
        ticks = int(raw_u16)
    rad = (ticks - CENTER_TICK) * RAD_PER_TICK
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def rad_to_ticks(rad: float) -> int:
    """Encode radians around 0.0 (center 2048) to STS3215 ticks clamped to [0, 4095]."""
    raw = int(round(float(rad) * TICK_PER_RAD)) + CENTER_TICK
    return max(0, min(4095, raw))


def decode_speed_rad_s(raw_u16: int, speed_scale: float = 1.0) -> float:
    """Decode STS3215 Present_Speed (addr 58-59): Sign-Magnitude with bit 15 (0x8000) as sign.

    STS Phase (addr 18) BIT2 selects speed granularity:
      - BIT2 == 1 -> fine 0.0146 RPM/count (1 step/s -> speed_scale = 1.0)
      - BIT2 == 0 -> coarse 0.732 RPM/count (50 steps/s -> speed_scale = 50.0)
    """
    mag = raw_u16 & 0x7FFF
    sign = -1.0 if (raw_u16 & 0x8000) else 1.0
    return sign * float(mag) * RAD_PER_TICK * float(speed_scale)


def decode_load_pct(raw_u16: int) -> float:
    """Decode STS3215 Present_Load (addr 60-61): Sign-Magnitude with bit 10 (0x0400) as sign, 0.1%."""
    mag = raw_u16 & 0x03FF
    sign = -1.0 if (raw_u16 & 0x0400) else 1.0
    return sign * float(mag) * 0.1


def parse_status_packets(buf: bytes, expected_data_len: int) -> Dict[int, Tuple[int, bytes]]:
    """Sliding 0xFF 0xFF status-packet parser resilient to single-servo drops or framing noise."""
    found: Dict[int, Tuple[int, bytes]] = {}
    n = len(buf)
    expected_len_field = expected_data_len + 2
    pkt_size = expected_data_len + 6
    i = 0
    while i + pkt_size <= n:
        if buf[i] != 0xFF or buf[i + 1] != 0xFF:
            i += 1
            continue
        sid = buf[i + 2]
        plen = buf[i + 3]
        if plen != expected_len_field:
            i += 1
            continue
        frame_body = buf[i + 2 : i + pkt_size - 1]
        if checksum(frame_body) != buf[i + pkt_size - 1]:
            i += 1
            continue
        err = buf[i + 4]
        data = buf[i + 5 : i + pkt_size - 1]
        found[sid] = (err, data)
        i += pkt_size
    return found


@dataclass
class BusState:
    """Atomic 14-axis telemetry snapshot decoded from SyncRead(56..63)."""

    q: np.ndarray
    qd: np.ndarray
    load_pct: np.ndarray
    voltage_v: np.ndarray
    temp_c: np.ndarray
    errors: np.ndarray
    valid_mask: np.ndarray
    raw_pos: np.ndarray
    n_valid: int
    min_voltage_v: Optional[float]
    max_temp_c: Optional[float]
    max_temp_joint: str
    missing_ticks: np.ndarray


class FeetechPacketPort:
    """Low-level pure-pyserial Feetech STS/SMS Protocol v1 transceiver."""

    def __init__(self, port: str, baudrate: int = 1_000_000, timeout_s: float = 0.0065):
        import serial

        self.port_name = str(port)
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self.ser = serial.Serial(
            port=self.port_name,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout_s,
            write_timeout=0.05,
        )
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self) -> None:
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass

    def _read_exact_packets(self, expected_count: int, data_len: int, deadline_s: float) -> Dict[int, Tuple[int, bytes]]:
        pkt_size = data_len + 6
        target_bytes = expected_count * pkt_size
        buf = bytearray()
        t_end = time.monotonic() + deadline_s
        orig_timeout = self.ser.timeout
        try:
            while True:
                rem_time = t_end - time.monotonic()
                if rem_time <= 0.0:
                    break
                rem = max(1, target_bytes - len(buf))
                waiting = self.ser.in_waiting
                if waiting > 0:
                    chunk = self.ser.read(min(waiting, rem))
                else:
                    # Cap each blocking read to remaining deadline (max 2 ms step) so 1 dropped servo never stalls 50 Hz
                    step_to = min(rem_time, 0.002)
                    if self.ser.timeout != step_to:
                        self.ser.timeout = step_to
                    chunk = self.ser.read(rem)
                    if not chunk and len(buf) >= pkt_size and step_to >= 0.0015:
                        # 1.5~2.0 ms of complete RX silence @ 1 Mbps (>10x packet gap) means remaining servos dropped
                        break
                if chunk:
                    buf.extend(chunk)
                    if len(buf) >= target_bytes:
                        parsed = parse_status_packets(bytes(buf), data_len)
                        if len(parsed) >= expected_count:
                            return parsed
        finally:
            if self.ser.timeout != orig_timeout:
                self.ser.timeout = orig_timeout
        return parse_status_packets(bytes(buf), data_len)

    def ping(self, servo_id: int, timeout_s: float = 0.012) -> bool:
        self.ser.reset_input_buffer()
        self.ser.write(build_packet(servo_id, INST_PING))
        parsed = self._read_exact_packets(1, 0, timeout_s)
        return servo_id in parsed

    def read_bytes(self, servo_id: int, addr: int, length: int, timeout_s: float = 0.015) -> Optional[bytes]:
        self.ser.reset_input_buffer()
        self.ser.write(build_packet(servo_id, INST_READ, [addr, length]))
        parsed = self._read_exact_packets(1, length, timeout_s)
        if servo_id not in parsed:
            return None
        return parsed[servo_id][1]

    def read_u8(self, servo_id: int, addr: int) -> Optional[int]:
        data = self.read_bytes(servo_id, addr, 1)
        return int(data[0]) if data is not None and len(data) == 1 else None

    def read_u16(self, servo_id: int, addr: int) -> Optional[int]:
        data = self.read_bytes(servo_id, addr, 2)
        return int(data[0] | (data[1] << 8)) if data is not None and len(data) == 2 else None

    def write_bytes(self, servo_id: int, addr: int, payload: Sequence[int], wait_ack: bool = False) -> bool:
        self.ser.reset_input_buffer()
        self.ser.write(build_packet(servo_id, INST_WRITE, [addr] + list(payload)))
        if not wait_ack or servo_id == BROADCAST_ID:
            return True
        parsed = self._read_exact_packets(1, 0, 0.012)
        return servo_id in parsed

    def write_u8(self, servo_id: int, addr: int, val: int, wait_ack: bool = False) -> bool:
        return self.write_bytes(servo_id, addr, [val & 0xFF], wait_ack=wait_ack)

    def write_u16(self, servo_id: int, addr: int, val: int, wait_ack: bool = False) -> bool:
        v = int(val) & 0xFFFF
        return self.write_bytes(servo_id, addr, [v & 0xFF, (v >> 8) & 0xFF], wait_ack=wait_ack)

    def sync_read(self, ids: Sequence[int], addr: int, length: int, timeout_s: Optional[float] = None) -> Dict[int, Tuple[int, bytes]]:
        if not ids:
            return {}
        self.ser.reset_input_buffer()
        params = [addr & 0xFF, length & 0xFF] + [int(i) & 0xFF for i in ids]
        self.ser.write(build_packet(BROADCAST_ID, INST_SYNC_READ, params))
        budget = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = max(budget, 0.00042 * len(ids) + 0.0035)
        return self._read_exact_packets(len(ids), length, deadline)

    def sync_write_u8(self, ids: Sequence[int], addr: int, values: Sequence[int]) -> None:
        if not ids:
            return
        params: List[int] = [addr & 0xFF, 1]
        for sid, val in zip(ids, values):
            params.append(int(sid) & 0xFF)
            params.append(int(val) & 0xFF)
        self.ser.write(build_packet(BROADCAST_ID, INST_SYNC_WRITE, params))

    def sync_write_u16(self, ids: Sequence[int], addr: int, values: Sequence[int]) -> None:
        if not ids:
            return
        params: List[int] = [addr & 0xFF, 2]
        for sid, val in zip(ids, values):
            v = int(val) & 0xFFFF
            params.append(int(sid) & 0xFF)
            params.append(v & 0xFF)
            params.append((v >> 8) & 0xFF)
        self.ser.write(build_packet(BROADCAST_ID, INST_SYNC_WRITE, params))


class UnifiedFeetechBus:
    """High-safety 14-axis Open Duck Mini V2 bus driver (default: pyserial SyncRead, fallback: rustypot)."""

    def __init__(
        self,
        port: str,
        offsets: Optional[Dict[str, float]] = None,
        kp: int = RECOMMENDED_SERVO_KP,
        kd: int = RECOMMENDED_SERVO_KD,
        ki: int = 0,
        backend: str = "pyserial",
    ):
        self.port = str(port)
        self.backend = str(backend).lower()
        if self.backend not in ("pyserial", "rustypot"):
            raise ValueError(f"Unsupported backend: {backend} (use 'pyserial' or 'rustypot')")

        self.ids: List[int] = [JOINT_IDS[name] for name in JOINT_NAMES]
        offsets = offsets or {}
        self.offsets = np.array([float(offsets.get(name, 0.0)) for name in JOINT_NAMES], dtype=np.float64)
        self.kp = int(kp)
        self.kd = int(kd)
        self.ki = int(ki)
        self.torque_enabled = False

        # Last known valid values for resilient single-servo transient drop hold + per-axis missing counters
        self._last_q = np.zeros(14, dtype=np.float64)
        self._last_qd = np.zeros(14, dtype=np.float64)
        self._last_load = np.zeros(14, dtype=np.float64)
        self._last_volt = np.full(14, np.nan, dtype=np.float64)
        self._last_temp = np.full(14, np.nan, dtype=np.float64)
        self._last_raw_pos = np.full(14, CENTER_TICK, dtype=np.int32)
        self._missing_ticks = np.zeros(14, dtype=np.int32)
        self._speed_scale = np.ones(14, dtype=np.float64)
        self._phase_raw: Dict[int, Optional[int]] = {}
        self._phase_verified = False
        self._have_initial_state = False

        self.pkt: Optional[FeetechPacketPort] = None
        self.io = None
        if self.backend == "pyserial":
            self.pkt = FeetechPacketPort(self.port, baudrate=1_000_000, timeout_s=0.0065)
        else:
            import rustypot

            self.io = rustypot.feetech(self.port, 1_000_000)

    def close(self) -> None:
        if self.pkt is not None:
            self.pkt.close()

    def reset_missing_counters(self) -> None:
        """Clear per-axis consecutive missing frame counters after a verified 14/14 read."""
        self._missing_ticks[:] = 0

    def detect_speed_unit_from_phase(self, strict: bool = True) -> Tuple[float, Dict[int, Optional[int]]]:
        """Read-only inspection of STS Phase (addr 18) BIT2 across all 14 servos while Torque OFF.

        Never writes addr 18. Automatically selects 1.0x (BIT2=1, 0.0146 RPM/cnt) or
        50.0x (BIT2=0, 0.732 RPM/cnt) velocity decoding scale; refuses mixed-batch servos.
        """
        if self.pkt is None:
            return 1.0, {}
        phase_map: Dict[int, Optional[int]] = {}
        bit2_set = set()
        unread: List[str] = []
        for idx, sid in enumerate(self.ids):
            val = self.pkt.read_u8(sid, REG_PHASE)
            phase_map[sid] = val
            if val is None:
                unread.append(f"{JOINT_NAMES[idx]}(ID={sid})")
            else:
                bit2 = (val >> 2) & 1
                bit2_set.add(bit2)
                self._speed_scale[idx] = 1.0 if bit2 == 1 else 50.0

        self._phase_raw = phase_map
        if unread and strict:
            raise RuntimeError(
                f"无法读取舵机 Phase(addr 18) 速度单位位，拒绝带载启动: {unread}。"
                "请先运行 python deploy/configure_servo_safe.py --dump-all 排查接线！"
            )
        if len(bit2_set) > 1:
            detail = {sid: (f"0x{v:02X}(BIT2={(v>>2)&1})" if v is not None else "N/A") for sid, v in phase_map.items()}
            raise RuntimeError(
                f"检测到 14 颗舵机 Phase(18) BIT2 速度单位不一致（混批固件），拒绝带载启动: {detail}"
            )
        if len(bit2_set) == 1:
            bit2_val = next(iter(bit2_set))
            scale = 1.0 if bit2_val == 1 else 50.0
            unit_desc = "0.0146 RPM/count (1.0x)" if bit2_val == 1 else "0.732 RPM/count (50.0x)"
            self._phase_verified = True
            print(f"[HWI] 实测 14 轴 Phase(18) BIT2={bit2_val} -> 自动匹配速度单位 {unit_desc}", flush=True)
            return scale, phase_map
        return 1.0, phase_map

    def scan_ids(self) -> Tuple[List[int], List[str], Dict[int, float]]:
        """Ping/read all 14 expected IDs individually (safe for preflight diagnostics)."""
        found: List[int] = []
        missing: List[str] = []
        pos_map: Dict[int, float] = {}
        for name in JOINT_NAMES:
            sid = JOINT_IDS[name]
            ok = False
            rad = 0.0
            try:
                if self.pkt is not None:
                    raw = self.pkt.read_u16(sid, REG_PRESENT_POSITION)
                    if raw is not None:
                        rad = ticks_to_rad(raw)
                        ok = True
                else:
                    p = self.io.read_present_position([sid])
                    if p is not None and len(p) == 1 and np.isfinite(p[0]):
                        rad = float(p[0])
                        ok = True
            except Exception:
                ok = False
            if ok:
                found.append(sid)
                pos_map[sid] = rad
            else:
                missing.append(f"{name}(ID={sid})")
        return found, missing, pos_map

    def read_state(self, min_valid: int = 12) -> Optional[BusState]:
        """Atomically read all 14 servos' position, velocity, load, voltage, and temperature."""
        if self.pkt is not None:
            parsed = self.pkt.sync_read(self.ids, REG_PRESENT_POSITION, 8)
            n_valid = 0
            valid_mask = np.zeros(14, dtype=bool)
            errors = np.zeros(14, dtype=np.int32)

            q = self._last_q.copy()
            qd = self._last_qd.copy()
            load_pct = self._last_load.copy()
            volt_v = self._last_volt.copy()
            temp_c = self._last_temp.copy()
            raw_pos = self._last_raw_pos.copy()

            for idx, sid in enumerate(self.ids):
                item = parsed.get(sid)
                if item is None:
                    continue
                err, data = item
                if len(data) != 8:
                    continue
                pos_u16 = data[0] | (data[1] << 8)
                spd_u16 = data[2] | (data[3] << 8)
                ld_u16 = data[4] | (data[5] << 8)
                v_u8 = data[6]
                t_u8 = data[7]

                raw_rad = ticks_to_rad(pos_u16)
                # Normalize joint angle relative to offset into [-pi, pi]
                q_val = ((raw_rad - self.offsets[idx] + math.pi) % (2.0 * math.pi)) - math.pi
                qd_val = decode_speed_rad_s(spd_u16, speed_scale=float(self._speed_scale[idx]))
                ld_val = decode_load_pct(ld_u16)
                v_val = float(v_u8) * 0.1
                t_val = float(t_u8)

                if not (math.isfinite(q_val) and math.isfinite(qd_val)):
                    continue

                q[idx] = q_val
                qd[idx] = qd_val
                load_pct[idx] = ld_val
                if 3.0 <= v_val <= 16.0:
                    volt_v[idx] = v_val
                if 0.0 <= t_val <= 125.0:
                    temp_c[idx] = t_val
                raw_pos[idx] = int(pos_u16)
                errors[idx] = int(err)
                valid_mask[idx] = True
                n_valid += 1

            # Track per-axis consecutive missing frames even when total n_valid >= min_valid (fixes P0-01!)
            for idx in range(14):
                if valid_mask[idx]:
                    self._missing_ticks[idx] = 0
                else:
                    self._missing_ticks[idx] += 1

            if n_valid < min_valid or (not self._have_initial_state and n_valid < 14):
                return None

            self._last_q = q.copy()
            self._last_qd = qd.copy()
            self._last_load = load_pct.copy()
            self._last_volt = volt_v.copy()
            self._last_temp = temp_c.copy()
            self._last_raw_pos = raw_pos.copy()
            self._have_initial_state = True

            # Compute battery min_voltage and max_temp strictly from FRESH valid_mask axes (no stale masking!)
            fresh_v = volt_v[valid_mask & np.isfinite(volt_v)]
            min_v = round(float(np.min(fresh_v)), 2) if fresh_v.size > 0 else None
            fresh_t_mask = valid_mask & np.isfinite(temp_c)
            if np.any(fresh_t_mask):
                fresh_indices = np.flatnonzero(fresh_t_mask)
                t_idx = int(fresh_indices[int(np.argmax(temp_c[fresh_indices]))])
                max_t = round(float(temp_c[t_idx]), 1)
                max_t_name = JOINT_NAMES[t_idx]
            else:
                max_t = None
                max_t_name = ""

            return BusState(
                q=q,
                qd=qd,
                load_pct=load_pct,
                voltage_v=volt_v,
                temp_c=temp_c,
                errors=errors,
                valid_mask=valid_mask,
                raw_pos=raw_pos,
                n_valid=n_valid,
                min_voltage_v=min_v,
                max_temp_c=max_t,
                max_temp_joint=max_t_name,
                missing_ticks=self._missing_ticks.copy(),
            )

        # Fallback: rustypot backend
        try:
            pos = self.io.read_present_position(self.ids)
            vel = self.io.read_present_velocity(self.ids)
            if pos is None or vel is None or len(pos) != 14 or len(vel) != 14:
                return None
            q_raw = np.asarray(pos, dtype=np.float64)
            q = ((q_raw - self.offsets + math.pi) % (2.0 * math.pi)) - math.pi
            qd = np.asarray(vel, dtype=np.float64)
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd))):
                return None
            self._last_q = q.copy()
            self._last_qd = qd.copy()
            self._have_initial_state = True
            return BusState(
                q=q,
                qd=qd,
                load_pct=np.zeros(14, dtype=np.float64),
                voltage_v=np.full(14, np.nan, dtype=np.float64),
                temp_c=np.full(14, np.nan, dtype=np.float64),
                errors=np.zeros(14, dtype=np.int32),
                valid_mask=np.ones(14, dtype=bool),
                raw_pos=np.array([rad_to_ticks(v) for v in q_raw], dtype=np.int32),
                n_valid=14,
                min_voltage_v=None,
                max_temp_c=None,
                max_temp_joint="",
                missing_ticks=np.zeros(14, dtype=np.int32),
            )
        except Exception:
            return None

    def read_q_qd(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        st = self.read_state()
        return None if st is None else (st.q, st.qd)

    def write_targets(self, q_target14: np.ndarray) -> bool:
        if not self.torque_enabled:
            return False
        raw_rad = np.asarray(q_target14, dtype=np.float64) + self.offsets
        if not np.all(np.isfinite(raw_rad)):
            return False
        try:
            if self.pkt is not None:
                # Clamp strictly inside [35, 4060] to stay clear of the 0/4095 single-turn magnetic wrap seam
                ticks = [
                    max(HW_LIMIT_SAFE_MIN_TICK, min(HW_LIMIT_SAFE_MAX_TICK, rad_to_ticks(float(r))))
                    for r in raw_rad
                ]
                self.pkt.sync_write_u16(self.ids, REG_GOAL_POSITION, ticks)
                return True
            self.io.write_goal_position(self.ids, raw_rad.tolist())
            return True
        except Exception:
            return False

    def set_torque_limit_ram(self, limit_0_1000: int) -> None:
        """Write volatile RAM Torque_Limit (addr 48-49); zero EEPROM wear."""
        lim = max(0, min(1000, int(limit_0_1000)))
        if self.pkt is not None:
            self.pkt.sync_write_u16(self.ids, REG_TORQUE_LIMIT, [lim] * 14)

    def ensure_pid_eeprom(self) -> int:
        """Check P/D/I while Torque=0; ONLY touch EEPROM on servos whose readback mismatches."""
        if self.pkt is None:
            self.io.disable_torque(self.ids)
            time.sleep(0.03)
            self.io.set_kds(self.ids, [self.kd] * 14)
            self.io.set_kps(self.ids, [self.kp] * 14)
            return 0

        self.pkt.sync_write_u8(self.ids, REG_TORQUE_ENABLE, [0] * 14)
        time.sleep(0.02)
        updated = 0
        for sid in self.ids:
            pid = self.pkt.read_bytes(sid, REG_P_COEFF, 3)
            if pid is not None and len(pid) == 3 and (pid[0], pid[1], pid[2]) == (self.kp, self.kd, self.ki):
                continue
            self.pkt.write_u8(sid, REG_LOCK, 0)
            time.sleep(0.005)
            self.pkt.write_bytes(sid, REG_P_COEFF, [self.kp & 0xFF, self.kd & 0xFF, self.ki & 0xFF])
            time.sleep(0.01)
            self.pkt.write_u8(sid, REG_LOCK, 1)
            time.sleep(0.005)
            updated += 1
        # Ensure unthrottled acceleration in SRAM (zero EEPROM wear)
        self.pkt.sync_write_u8(self.ids, REG_ACCELERATION, [0] * 14)
        return updated

    def bumpless_turn_on(self) -> np.ndarray:
        """Verify P/D/I at Torque=0, lock Goal=q_now, and ramp RAM Torque_Limit 20% -> 50% -> 100%."""
        self.limp(quiet=True)
        time.sleep(0.03)

        if self.pkt is not None and not self._phase_verified:
            self.detect_speed_unit_from_phase(strict=True)

        st0 = None
        for _ in range(12):
            st0 = self.read_state(min_valid=14)
            if st0 is not None:
                break
            time.sleep(0.025)
        if st0 is None:
            raise RuntimeError(
                f"无法从串口 {self.port} 完整读取 14 颗舵机 (IDs={self.ids})，请先运行 deploy/preflight_wizard.py 排查接线！"
            )
        self.reset_missing_counters()

        q_now = st0.q.copy()
        n_fixed = self.ensure_pid_eeprom()
        if n_fixed > 0:
            print(f"[HWI] 在卸力态修正了 {n_fixed} 颗舵机的 EEPROM PID -> ({self.kp},{self.kd},{self.ki}) 并已重锁 Lock=1", flush=True)

        if self.pkt is not None:
            # Lock directly onto raw 12-bit encoder ticks read from servos (zero rad<->tick wrap-around whip!)
            raw_ticks = [max(0, min(4095, int(t))) for t in st0.raw_pos]
            self.pkt.sync_write_u16(self.ids, REG_GOAL_POSITION, raw_ticks)
            self.pkt.sync_write_u16(self.ids, REG_TORQUE_LIMIT, [200] * 14)
            self.pkt.sync_write_u8(self.ids, REG_TORQUE_ENABLE, [1] * 14)
            self.torque_enabled = True
            for lim, dur in ((200, 0.20), (500, 0.20), (1000, 0.20)):
                self.pkt.sync_write_u16(self.ids, REG_TORQUE_LIMIT, [lim] * 14)
                self.pkt.sync_write_u16(self.ids, REG_GOAL_POSITION, raw_ticks)
                time.sleep(dur)
        else:
            # Fallback rustypot mode: write goal=q_now once, avoid mid-torque EEPROM hammering
            self.torque_enabled = True
            self.write_targets(q_now)
            time.sleep(0.15)

        print(
            f"[HWI] RAM 软上电完成 (backend={self.backend}, P={self.kp}, D={self.kd}, Torque_Limit 20%->50%->100%，零 EEPROM 磨损)",
            flush=True,
        )
        return q_now

    def soft_land_and_limp(self, pg: Optional[np.ndarray] = None) -> None:
        """MuJoCo-verified balanced forward crouch + torque ramp-down before cutting torque.

        Prevents the backward tip-over caused by asymmetric knee saturation and cuts peak
        400 g head ground-impact speed vs. instant limp.
        """
        if not self.torque_enabled:
            self.limp(quiet=True)
            return
        try:
            is_upright = pg is not None and float(pg[2]) < -0.85
            if is_upright and self.pkt is not None:
                # Require full 14/14 fresh pose before crafting crouch trajectory; any missing axis falls back to 0ms limp!
                st = self.read_state(min_valid=14)
                if st is not None:
                    q_cur = st.q.copy()
                    # Balanced forward crouch + gentle head tuck (MuJoCo verified: lowers head impact gently forward)
                    q_crouch = q_cur.copy()
                    q_crouch[2] = np.clip(q_cur[2] - 0.12, DEFAULT_JOINT_LO[2] + 0.03, DEFAULT_JOINT_HI[2] - 0.03)
                    q_crouch[3] = np.clip(q_cur[3] + 0.12, DEFAULT_JOINT_LO[3] + 0.03, DEFAULT_JOINT_HI[3] - 0.03)
                    q_crouch[4] = np.clip(q_cur[4] - 0.12, DEFAULT_JOINT_LO[4] + 0.03, DEFAULT_JOINT_HI[4] - 0.03)
                    q_crouch[5] = np.clip(q_cur[5] - 0.15, DEFAULT_JOINT_LO[5] + 0.03, DEFAULT_JOINT_HI[5] - 0.03)
                    q_crouch[6] = np.clip(q_cur[6] - 0.25, DEFAULT_JOINT_LO[6] + 0.03, DEFAULT_JOINT_HI[6] - 0.03)
                    q_crouch[11] = np.clip(q_cur[11] + 0.12, DEFAULT_JOINT_LO[11] + 0.03, DEFAULT_JOINT_HI[11] - 0.03)
                    q_crouch[12] = np.clip(q_cur[12] + 0.12, DEFAULT_JOINT_LO[12] + 0.03, DEFAULT_JOINT_HI[12] - 0.03)
                    q_crouch[13] = np.clip(q_cur[13] - 0.12, DEFAULT_JOINT_LO[13] + 0.03, DEFAULT_JOINT_HI[13] - 0.03)
                    for step_i in range(1, 23):
                        alpha = step_i / 22.0
                        self.write_targets((1.0 - alpha) * q_cur + alpha * q_crouch)
                        time.sleep(0.02)
                    for lim in (450, 250, 120, 50, 0):
                        self.set_torque_limit_ram(lim)
                        time.sleep(0.09)
        except Exception:
            pass
        finally:
            self.limp(quiet=False)

    def limp(self, quiet: bool = False) -> None:
        """Immediate 0 ms emergency torque cut on all 14 servos."""
        self.torque_enabled = False
        try:
            if self.pkt is not None:
                self.pkt.sync_write_u8(self.ids, REG_TORQUE_ENABLE, [0] * 14)
                # Send twice on broadcast-like critical path to survive single UART glitch
                time.sleep(0.004)
                self.pkt.sync_write_u8(self.ids, REG_TORQUE_ENABLE, [0] * 14)
            elif self.io is not None:
                self.io.disable_torque(self.ids)
            if not quiet:
                print("[HWI] 全身 14 轴已软卸力 (Torque OFF)", flush=True)
        except Exception as exc:
            if not quiet:
                print(f"[HWI] 卸力指令异常: {exc}", flush=True)

    def write_hardware_angle_limits(
        self,
        j_lo: np.ndarray = DEFAULT_JOINT_LO,
        j_hi: np.ndarray = DEFAULT_JOINT_HI,
        extra_margin_rad: float = math.radians(3.0),
    ) -> Tuple[List[str], List[str]]:
        """Optionally flash EEPROM Min/Max_Angle_Limit (addr 9..12) with 0/4095 seam guard.

        Returns (written_joint_names, skipped_seam_joint_names).
        """
        if self.pkt is None:
            raise RuntimeError("写入硬件角度限位需要 pyserial 后端")
        self.limp(quiet=True)
        time.sleep(0.03)
        written: List[str] = []
        skipped: List[str] = []

        for idx, name in enumerate(JOINT_NAMES):
            sid = JOINT_IDS[name]
            lo_raw_rad = float(j_lo[idx] + self.offsets[idx] - extra_margin_rad)
            hi_raw_rad = float(j_hi[idx] + self.offsets[idx] + extra_margin_rad)
            lo_tick = int(round(lo_raw_rad * TICK_PER_RAD)) + CENTER_TICK
            hi_tick = int(round(hi_raw_rad * TICK_PER_RAD)) + CENTER_TICK

            # Strictly refuse joints that cross the 0/4095 single-turn seam
            if lo_tick < HW_LIMIT_SAFE_MIN_TICK or hi_tick > HW_LIMIT_SAFE_MAX_TICK or lo_tick >= hi_tick:
                skipped.append(f"{name}(ID={sid}: [{lo_tick},{hi_tick}])")
                continue

            self.pkt.write_u8(sid, REG_LOCK, 0)
            time.sleep(0.005)
            self.pkt.write_bytes(
                sid,
                REG_MIN_ANGLE_LIMIT,
                [lo_tick & 0xFF, (lo_tick >> 8) & 0xFF, hi_tick & 0xFF, (hi_tick >> 8) & 0xFF],
            )
            time.sleep(0.015)
            self.pkt.write_u8(sid, REG_LOCK, 1)
            time.sleep(0.005)

            rb_lo = self.pkt.read_u16(sid, REG_MIN_ANGLE_LIMIT)
            rb_hi = self.pkt.read_u16(sid, REG_MAX_ANGLE_LIMIT)
            if rb_lo == lo_tick and rb_hi == hi_tick:
                written.append(f"{name}(ID={sid}: [{lo_tick},{hi_tick}])")
            else:
                skipped.append(f"{name}(ID={sid}: 回读不一致 {rb_lo}/{rb_hi})")
        return written, skipped


def dump_servo_registers(pkt: FeetechPacketPort, servo_id: int) -> Dict[str, Optional[int]]:
    """Strictly read-only diagnostic snapshot of STS3215 EEPROM & SRAM registers (zero writes, zero torque)."""
    phase = pkt.read_u8(servo_id, REG_PHASE)
    speed_bit2 = ((phase >> 2) & 1) if phase is not None else None
    return {
        "id": pkt.read_u8(servo_id, REG_ID),
        "baud_rate": pkt.read_u8(servo_id, REG_BAUD_RATE),
        "addr7_reserved_or_delay": pkt.read_u8(servo_id, REG_RETURN_DELAY),
        "min_angle_limit": pkt.read_u16(servo_id, REG_MIN_ANGLE_LIMIT),
        "max_angle_limit": pkt.read_u16(servo_id, REG_MAX_ANGLE_LIMIT),
        "max_temp_limit_c": pkt.read_u8(servo_id, REG_MAX_TEMP_LIMIT),
        "max_voltage_01v": pkt.read_u8(servo_id, REG_MAX_VOLTAGE),
        "min_voltage_01v": pkt.read_u8(servo_id, REG_MIN_VOLTAGE),
        "max_torque_limit": pkt.read_u16(servo_id, REG_MAX_TORQUE_LIMIT),
        "phase_18": phase,
        "phase_bit2_fine_speed": speed_bit2,
        "unloading_condition_19": pkt.read_u8(servo_id, REG_UNLOADING_CONDITION),
        "p_coeff_21": pkt.read_u8(servo_id, REG_P_COEFF),
        "d_coeff_22": pkt.read_u8(servo_id, REG_D_COEFF),
        "i_coeff_23": pkt.read_u8(servo_id, REG_I_COEFF),
        "protection_current_28": pkt.read_u16(servo_id, REG_PROTECTION_CURRENT),
        "angle_resolution_30": pkt.read_u8(servo_id, REG_ANGLE_RESOLUTION),
        "homing_offset_31": pkt.read_u16(servo_id, REG_HOMING_OFFSET),
        "operating_mode_33": pkt.read_u8(servo_id, REG_OPERATING_MODE),
        "protective_torque_34": pkt.read_u8(servo_id, REG_PROTECTIVE_TORQUE),
        "protection_time_35": pkt.read_u8(servo_id, REG_PROTECTION_TIME),
        "overload_torque_36": pkt.read_u8(servo_id, REG_OVERLOAD_TORQUE),
        "overcurrent_time_38": pkt.read_u8(servo_id, REG_OVERCURRENT_TIME),
        "torque_enable_40": pkt.read_u8(servo_id, REG_TORQUE_ENABLE),
        "running_speed_46": pkt.read_u16(servo_id, REG_RUNNING_SPEED),
        "torque_limit_48": pkt.read_u16(servo_id, REG_TORQUE_LIMIT),
        "lock_55": pkt.read_u8(servo_id, REG_LOCK),
        "present_position_56": pkt.read_u16(servo_id, REG_PRESENT_POSITION),
        "present_speed_58": pkt.read_u16(servo_id, REG_PRESENT_SPEED),
        "present_load_60": pkt.read_u16(servo_id, REG_PRESENT_LOAD),
        "present_voltage_01v_62": pkt.read_u8(servo_id, REG_PRESENT_VOLTAGE),
        "present_temp_c_63": pkt.read_u8(servo_id, REG_PRESENT_TEMPERATURE),
        "present_current_69": pkt.read_u16(servo_id, REG_PRESENT_CURRENT),
    }
