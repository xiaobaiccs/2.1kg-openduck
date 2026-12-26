# -*- coding: utf-8 -*-
"""Offline fault-injection & safety-regression test suite for Open Duck Mini V2 deployment stack.

Covers all critical findings from hardware & independent third-party safety reviews (K-01..K-07):
  1. Partial-axis permanent dropout (2 knee servos absent for 100 ticks -> trips leg cutoff at tick 8,
     stale temp/speed never mask fresh extrema or decay stall_ticks, transient drop resets on recovery).
  2. STS3215 Phase (addr 18) BIT2 auto-detection (0.0146 RPM vs 0.732 RPM 50x scale + mixed-batch abort).
  3. Read-only --dump-all register snapshot (zero writes) + safe EEPROM defaults (Curr=500, Unload=46,
     MinV=50, Addr7 untouched, --keep-limits preserves limits, Lock=1).
  4. Proactive software thermal cutoff (65 C < 70 C hardware limit).
  5. Hard rejection of unsafe --backend rustypot unless explicitly overridden.
  6. Hard lock preventing web toggle_flip from enabling FLIP during standup_only.
  7. WebController single-operator lease (blocks bystander hijack, allows E-STOP/torque_off from anyone,
     supports explicit take_control with zero-velocity handoff).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.configure_servo_safe import dump_all_online_servos, flash_one_servo
from deploy.dual_policy_core import JOINT_IDS, JOINT_NAMES
from deploy.feetech_bus import (
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    RAD_PER_TICK,
    REG_ID,
    REG_LOCK,
    REG_MAX_ANGLE_LIMIT,
    REG_MIN_ANGLE_LIMIT,
    REG_MIN_VOLTAGE,
    REG_OVERCURRENT_TIME,
    REG_PHASE,
    REG_PRESENT_CURRENT,
    REG_PRESENT_POSITION,
    REG_PRESENT_TEMPERATURE,
    REG_PRESENT_VOLTAGE,
    REG_PROTECTION_CURRENT,
    REG_RETURN_DELAY,
    REG_UNLOADING_CONDITION,
    UnifiedFeetechBus,
)
import deploy.pi_run_duck as prd
from web_teleop.web_controller import WebController


class _MockPacketPort:
    """In-memory STS3215 register table simulator with programmable per-servo dropout & write tracking."""

    def __init__(self, online_ids: Sequence[int], phase_val: int = 0x04):
        self.regs: Dict[int, bytearray] = {}
        self.dropped: set[int] = set()
        self.write_log: List[Tuple[int, int, List[int]]] = []
        for sid in online_ids:
            mem = bytearray(80)
            mem[REG_ID] = sid
            mem[REG_RETURN_DELAY] = 99  # sentinel to prove addr 7 is untouched by default
            mem[REG_MIN_ANGLE_LIMIT] = 500 & 0xFF
            mem[REG_MIN_ANGLE_LIMIT + 1] = (500 >> 8) & 0xFF
            mem[REG_MAX_ANGLE_LIMIT] = 3500 & 0xFF
            mem[REG_MAX_ANGLE_LIMIT + 1] = (3500 >> 8) & 0xFF
            mem[REG_PHASE] = phase_val
            mem[REG_OVERCURRENT_TIME] = 200
            mem[REG_LOCK] = 1
            # Present Pos=2048, Speed=100, Load=0, Volt=78 (7.8V), Temp=35C, Curr=40 (260mA)
            mem[REG_PRESENT_POSITION] = 2048 & 0xFF
            mem[REG_PRESENT_POSITION + 1] = (2048 >> 8) & 0xFF
            mem[REG_PRESENT_POSITION + 2] = 100 & 0xFF
            mem[REG_PRESENT_POSITION + 3] = 0
            mem[REG_PRESENT_VOLTAGE] = 78
            mem[REG_PRESENT_TEMPERATURE] = 35
            mem[REG_PRESENT_CURRENT] = 40 & 0xFF
            mem[REG_PRESENT_CURRENT + 1] = 0
            self.regs[sid] = mem

    def close(self) -> None:
        pass

    def ping(self, servo_id: int, timeout_s: float = 0.012) -> bool:
        del timeout_s
        return (servo_id in self.regs) and (servo_id not in self.dropped)

    def read_bytes(self, servo_id: int, addr: int, length: int, timeout_s: float = 0.015) -> Optional[bytes]:
        del timeout_s
        if servo_id not in self.regs or servo_id in self.dropped:
            return None
        return bytes(self.regs[servo_id][addr : addr + length])

    def read_u8(self, servo_id: int, addr: int) -> Optional[int]:
        b = self.read_bytes(servo_id, addr, 1)
        return int(b[0]) if b is not None else None

    def read_u16(self, servo_id: int, addr: int) -> Optional[int]:
        b = self.read_bytes(servo_id, addr, 2)
        return int(b[0] | (b[1] << 8)) if b is not None else None

    def write_bytes(self, servo_id: int, addr: int, payload: Sequence[int], wait_ack: bool = False) -> bool:
        del wait_ack
        self.write_log.append((servo_id, addr, list(payload)))
        if servo_id not in self.regs or servo_id in self.dropped:
            return False
        if addr == REG_ID and len(payload) == 1:
            new_id = int(payload[0])
            mem = self.regs.pop(servo_id)
            mem[REG_ID] = new_id
            self.regs[new_id] = mem
            return True
        for i, val in enumerate(payload):
            self.regs[servo_id][addr + i] = val & 0xFF
        return True

    def write_u8(self, servo_id: int, addr: int, val: int, wait_ack: bool = False) -> bool:
        return self.write_bytes(servo_id, addr, [val & 0xFF], wait_ack=wait_ack)

    def write_u16(self, servo_id: int, addr: int, val: int, wait_ack: bool = False) -> bool:
        v = int(val) & 0xFFFF
        return self.write_bytes(servo_id, addr, [v & 0xFF, (v >> 8) & 0xFF], wait_ack=wait_ack)

    def sync_read(self, ids: Sequence[int], addr: int, length: int, timeout_s: Optional[float] = None) -> Dict[int, Tuple[int, bytes]]:
        del timeout_s
        out: Dict[int, Tuple[int, bytes]] = {}
        for sid in ids:
            if sid in self.regs and sid not in self.dropped:
                out[sid] = (0, bytes(self.regs[sid][addr : addr + length]))
        return out

    def sync_write_u8(self, ids: Sequence[int], addr: int, values: Sequence[int]) -> None:
        for sid, val in zip(ids, values):
            self.write_u8(sid, addr, val)

    def sync_write_u16(self, ids: Sequence[int], addr: int, values: Sequence[int]) -> None:
        for sid, val in zip(ids, values):
            self.write_u16(sid, addr, val)


def _make_mock_bus(phase_val: int = 0x04) -> Tuple[UnifiedFeetechBus, _MockPacketPort]:
    bus = UnifiedFeetechBus.__new__(UnifiedFeetechBus)
    bus.port = "MOCK"
    bus.backend = "pyserial"
    bus.ids = [JOINT_IDS[n] for n in JOINT_NAMES]
    bus.offsets = np.zeros(14, dtype=np.float64)
    bus.kp, bus.kd, bus.ki = 25, 0, 0
    bus.torque_enabled = True
    bus._last_q = np.zeros(14, dtype=np.float64)
    bus._last_qd = np.zeros(14, dtype=np.float64)
    bus._last_load = np.zeros(14, dtype=np.float64)
    bus._last_volt = np.full(14, np.nan, dtype=np.float64)
    bus._last_temp = np.full(14, np.nan, dtype=np.float64)
    bus._last_raw_pos = np.full(14, 2048, dtype=np.int32)
    bus._missing_ticks = np.zeros(14, dtype=np.int32)
    bus._speed_scale = np.ones(14, dtype=np.float64)
    bus._phase_raw = {}
    bus._phase_verified = False
    bus._have_initial_state = False
    pkt = _MockPacketPort(bus.ids, phase_val=phase_val)
    bus.pkt = pkt
    bus.io = None
    return bus, pkt


def test_1_partial_axis_permanent_dropout() -> None:
    """Reproduce Kimi P0-01: left_knee(23) & right_knee(13) drop permanently for 100 ticks."""
    bus, pkt = _make_mock_bus(phase_val=0x04)
    lk_idx = JOINT_NAMES.index("left_knee")
    rk_idx = JOINT_NAMES.index("right_knee")
    hy_idx = JOINT_NAMES.index("head_yaw")

    # Initial frame: knees report high speed (1000 ticks/s = 1.534 rad/s) & temp 68C
    for sid in (23, 13):
        pkt.regs[sid][REG_PRESENT_POSITION + 2] = 1000 & 0xFF
        pkt.regs[sid][REG_PRESENT_POSITION + 3] = (1000 >> 8) & 0xFF
        pkt.regs[sid][REG_PRESENT_TEMPERATURE] = 68
    st0 = bus.read_state(min_valid=14)
    assert st0 is not None and st0.n_valid == 14 and np.all(st0.missing_ticks == 0)

    # Drop both knees permanently (12/14 still respond)
    pkt.dropped.update({23, 13})
    tripped_at_tick = None
    stall_ticks = np.zeros(14, dtype=np.int32)
    stall_ticks[lk_idx] = 15  # Pre-existing stall counter must NOT be decayed by stale high speed!
    for tick in range(1, 101):
        st = bus.read_state(min_valid=12)
        assert st is not None and st.n_valid == 12
        assert st.missing_ticks[lk_idx] == tick and st.missing_ticks[rk_idx] == tick
        assert st.missing_ticks[0] == 0
        # Fresh max_temp must ignore stale 68C from dropped knees and report 35C from fresh axes
        assert st.max_temp_c == 35.0, f"Stale temp leaked into max_temp_c: {st.max_temp_c}"
        # Guard 4 decay logic must NOT decay stall_ticks on invalid axes
        q_err = np.full(14, 0.90)
        stalled_now = st.valid_mask & (q_err > prd.STALL_STAND_ERR_RAD) & (np.abs(st.qd) < prd.STALL_VEL_QUIET_RAD_S)
        decayed = np.where(st.valid_mask, np.maximum(0, stall_ticks - 2), stall_ticks)
        stall_ticks = np.where(stalled_now, stall_ticks + 1, decayed)
        assert stall_ticks[lk_idx] == 15, f"Stale dropped axis decayed stall_ticks to {stall_ticks[lk_idx]}"
        if tripped_at_tick is None and any(int(st.missing_ticks[i]) >= prd.LEG_AXIS_MISSING_CUTOFF_TICKS for i in LEG_JOINT_INDICES):
            tripped_at_tick = tick
    assert tripped_at_tick == prd.LEG_AXIS_MISSING_CUTOFF_TICKS == 8, f"Expected trip at tick 8, got {tripped_at_tick}"

    # Recovery clears missing_ticks; head_yaw trips at HEAD_AXIS_MISSING_CUTOFF_TICKS (15)
    pkt.dropped.clear()
    st_rec = bus.read_state(min_valid=14)
    assert st_rec is not None and np.all(st_rec.missing_ticks == 0)
    pkt.dropped.add(JOINT_IDS["head_yaw"])
    head_trip = None
    for tick in range(1, 20):
        st = bus.read_state(min_valid=12)
        assert st is not None and st.missing_ticks[hy_idx] == tick
        if head_trip is None and any(int(st.missing_ticks[i]) >= prd.HEAD_AXIS_MISSING_CUTOFF_TICKS for i in HEAD_JOINT_INDICES):
            head_trip = tick
    assert head_trip == prd.HEAD_AXIS_MISSING_CUTOFF_TICKS == 15
    print("[PASS 1/10] P0-01 Partial-axis dropout: leg trips @ tick 8, head @ tick 15, stale temp/qd isolated")


def test_2_phase_bit2_speed_unit_and_mixed_batch() -> None:
    """Verify P0-02 automatic Phase(18) BIT2 detection (1x vs 50x) and mixed-batch refusal."""
    # Fine unit: Phase BIT2=1 -> 1.0x
    bus_f, _ = _make_mock_bus(phase_val=0x04)
    scale_f, _ = bus_f.detect_speed_unit_from_phase(strict=True)
    assert scale_f == 1.0
    st_f = bus_f.read_state(min_valid=14)
    assert st_f is not None
    assert abs(st_f.qd[0] - 100.0 * RAD_PER_TICK) < 1e-9

    # Coarse unit: Phase BIT2=0 -> 50.0x
    bus_c, _ = _make_mock_bus(phase_val=0x00)
    scale_c, _ = bus_c.detect_speed_unit_from_phase(strict=True)
    assert scale_c == 50.0
    st_c = bus_c.read_state(min_valid=14)
    assert st_c is not None
    assert abs(st_c.qd[0] - 5000.0 * RAD_PER_TICK) < 1e-9
    assert abs(st_c.qd[0] / st_f.qd[0] - 50.0) < 1e-9

    # Mixed batch (1 servo BIT2=0, 13 servos BIT2=1) -> must raise RuntimeError!
    bus_m, pkt_m = _make_mock_bus(phase_val=0x04)
    pkt_m.regs[23][REG_PHASE] = 0x00
    raised = False
    try:
        bus_m.detect_speed_unit_from_phase(strict=True)
    except RuntimeError:
        raised = True
    assert raised, "Mixed Phase BIT2 batch MUST raise RuntimeError!"
    print("[PASS 2/10] P0-02 Phase(18) BIT2 auto-scale (1.0x vs 50.0x) & mixed-batch abort verified")


def test_3_readonly_dump_and_safe_flash_defaults() -> None:
    """Verify P1-02/P1-03/P1-04/P2-01: --dump-all writes 0 bytes; flash writes 500/46/50, keeps addr7 & limits."""
    pkt = _MockPacketPort([1], phase_val=0x04)
    with tempfile.TemporaryDirectory() as td:
        jout = Path(td) / "snap.json"
        rep = dump_all_online_servos(pkt, json_out=str(jout))
        assert len(pkt.write_log) == 0, f"Read-only dump performed writes: {pkt.write_log}"
        assert "1" in rep and rep["1"]["phase_bit2_fine_speed"] == 1 and rep["1"]["present_current_69"] == 40
        loaded = json.loads(jout.read_text(encoding="utf-8"))
        assert loaded["1"]["overcurrent_time_38"] == 200

    ok = flash_one_servo(pkt, target_id=23, keep_limits=True, center_horn=False)
    assert ok
    assert pkt.read_u16(23, REG_PROTECTION_CURRENT) == 500
    assert pkt.read_u8(23, REG_UNLOADING_CONDITION) == 46
    assert pkt.read_u8(23, REG_MIN_VOLTAGE) == 50
    assert pkt.read_u8(23, REG_LOCK) == 1
    assert pkt.read_u8(23, REG_RETURN_DELAY) == 99, "Addr 7 must NOT be written by default!"
    assert pkt.read_u16(23, REG_MIN_ANGLE_LIMIT) == 500 and pkt.read_u16(23, REG_MAX_ANGLE_LIMIT) == 3500
    print("[PASS 3/10] P1-02/03/04/P2-01 Read-only --dump-all (0 writes), Curr=500, Unload=46, MinV=50, Addr7 untouched, --keep-limits")


def test_4_thermal_margin() -> None:
    """Verify P1-03 proactive thermal cutoff is strictly below 70 C hardware limit."""
    assert prd.THERMAL_CUTOFF_C == 65.0 and prd.THERMAL_CUTOFF_C < 70.0
    print("[PASS 4/10] P1-03 Software thermal cutoff 65.0 C (< 70 C hardware limit) verified")


def test_5_rustypot_default_refusal() -> None:
    """Verify P1-05 pi_run_duck.py refuses --backend rustypot without --allow-unsafe-rustypot."""
    res = subprocess.run(
        [sys.executable, str(ROOT / "deploy" / "pi_run_duck.py"), "--backend", "rustypot", "--no-web"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "安全拒绝" in combined and "rustypot" in combined, combined
    print("[PASS 5/10] P1-05 Default refusal of unsafe --backend rustypot verified")


def test_6_standup_only_flip_hard_lock() -> None:
    """Verify P1-07 source enforces hard lock on toggle_flip while standup_only=True."""
    src = (ROOT / "deploy" / "pi_run_duck.py").read_text(encoding="utf-8")
    assert "if standup_only and not core.allow_flip:" in src
    assert "网页禁止开启仰卧 FLIP" in src
    print("[PASS 6/10] P1-07 Hard lock blocking web toggle_flip during standup_only verified")


def test_7_web_single_operator_lease_and_emergency_override() -> None:
    """Verify P1-06 + review F-01/F-02: lease blocks bystander cmd/A/resume; estop is idempotent & zero-deadzone."""
    ctrl = WebController(host="127.0.0.1", port=0, preview_mode=True)
    try:
        s1 = SimpleNamespace(cid=1)
        s2 = SimpleNamespace(cid=2)
        ctrl._clients[1] = s1  # type: ignore[assignment]
        ctrl._clients[2] = s2  # type: ignore[assignment]

        # Operator 1 drives forward
        ctrl._handle_client_json(s1, json.dumps({"type": "cmd", "ly": 1.0, "lx": 0.0, "rx": 0.0}))
        cmds1, _, _, _ = ctrl.get_last_command()
        assert cmds1[0] > 0.15, f"Expected operator 1 forward vx, got {cmds1[0]}"

        # Bystander 2 cannot hijack cmd, A, or resume (F-01)
        for bad_msg in (
            {"type": "cmd", "ly": -1.0, "lx": 0.0, "rx": 0.0},
            {"type": "btn", "name": "A", "action": "tap"},
            {"type": "btn", "name": "resume", "action": "tap"},
        ):
            rep = ctrl._handle_client_json(s2, json.dumps(bad_msg))
            assert rep is not None and json.loads(rep)["type"] == "spectator", f"Expected spectator for {bad_msg}, got {rep}"
        cmds_after, btns_after, _, _ = ctrl.get_last_command()
        assert cmds_after[0] > 0.15 and not btns_after.A.triggered
        assert "resume" not in ctrl.pop_pending_actions()

        # Bystander 2 presses emergency E-STOP immediately (0 ms after startup, NO debounce hack -> F-02!)
        ctrl._handle_client_json(s2, json.dumps({"type": "btn", "name": "estop", "action": "tap"}))
        cmds_es, btns_es, _, _ = ctrl.get_last_command()
        acts = ctrl.pop_pending_actions()
        assert cmds_es[0] == 0.0 and "estop" in acts and not btns_es.A.triggered, (
            f"estop must go via idempotent action (not A toggle): cmds={cmds_es[0]}, A={btns_es.A.triggered}, acts={acts}"
        )

        # Same-tick conflict: owner sends resume, bystander sends estop -> estop wins and discards resume!
        ctrl._handle_client_json(s1, json.dumps({"type": "btn", "name": "resume", "action": "tap"}))
        ctrl._handle_client_json(s2, json.dumps({"type": "btn", "name": "estop", "action": "tap"}))
        acts_conflict = ctrl.pop_pending_actions()
        assert "estop" in acts_conflict and "resume" not in acts_conflict

        # Owner alone can send resume cleanly
        ctrl._handle_client_json(s1, json.dumps({"type": "btn", "name": "resume", "action": "tap"}))
        assert "resume" in ctrl.pop_pending_actions()

        # Bystander 2 explicitly takes control -> zeroed handoff & now can drive
        rep_tc = ctrl._handle_client_json(s2, json.dumps({"type": "take_control"}))
        assert rep_tc is not None and json.loads(rep_tc)["type"] == "control_granted"
        ctrl._handle_client_json(s2, json.dumps({"type": "cmd", "ly": -1.0, "lx": 0.0, "rx": 0.0}))
        cmds2, _, _, _ = ctrl.get_last_command()
        assert cmds2[0] < -0.10, f"Expected operator 2 reverse vx after take_control, got {cmds2[0]}"
    finally:
        ctrl.stop()
    print("[PASS 7/10] P1-06 + F-01/F-02 Web lease blocks bystander A/resume; E-STOP idempotent & zero-deadzone")


def test_8_bumpless_raw_tick_nan_and_alarm() -> None:
    """Verify F-02 raw-tick bumpless turn-on (no 359 deg wrap whip), F-03 NaN/Inf reject, F-04 alarm decode."""
    import math
    from deploy.feetech_bus import REG_GOAL_POSITION, rad_to_ticks, ticks_to_rad

    bus, pkt = _make_mock_bus(phase_val=0x04)
    bus.torque_enabled = False
    bus.offsets[7] = 0.50
    pkt.regs[JOINT_IDS["head_yaw"]][REG_PRESENT_POSITION] = 5
    pkt.regs[JOINT_IDS["head_yaw"]][REG_PRESENT_POSITION + 1] = 0
    for sid in bus.ids:
        pkt.regs[sid][21:24] = bytes([25, 0, 0])

    # Confirm old formula would wrap to ~4095, while bumpless_turn_on locks exact raw tick 5
    q_wrapped = ((ticks_to_rad(5) - 0.50 + math.pi) % (2.0 * math.pi)) - math.pi
    assert abs(rad_to_ticks(q_wrapped + 0.50) - 5) > 4000
    bus.bumpless_turn_on()
    goal_writes = [vals for sid, addr, vals in pkt.write_log if sid == JOINT_IDS["head_yaw"] and addr == REG_GOAL_POSITION]
    assert goal_writes and all((v[0] | (v[1] << 8)) == 5 for v in goal_writes), f"Wrong goal ticks: {goal_writes}"

    # F-03 NaN / Inf rejection
    q_bad = np.zeros(14, dtype=np.float64)
    q_bad[3] = float("nan")
    assert bus.write_targets(q_bad) is False
    q_bad[3] = float("inf")
    assert bus.write_targets(q_bad) is False

    # F-04 Hardware alarm decode
    assert prd._decode_servo_alarm(0x2C) == "过温+过流+过载"
    print("[PASS 8/10] F-02/F-03/F-04 Raw-tick soft turn-on, NaN/Inf rejection & hardware alarm decode verified")


def test_9_main_loop_idempotent_estop_and_zero_deadzone() -> None:
    """Verify real pi_run_duck.main() loop: 1st estop @ 0.01s stops, 2nd/3rd estop stays paused, bystander A/resume blocked, owner resume works."""
    import contextlib
    import io
    from unittest import mock

    class _StopLoop(Exception):
        pass

    class _MockIMU:
        chip_name = "MOCK_IMU"
        def get_state(self):
            return np.zeros(3), np.array([0.0, 0.0, -1.0]), 0.0
        def get_yaw_6axis(self):
            return 0.0
        def stop(self):
            pass

    class _MockCore:
        def __init__(self, *args, **kwargs):
            self.state = "STANDUP"
            self.prev_target = np.zeros(14)
            self.allow_flip = False
            self.last_z_est = 0.16
            self.fault_reason = ""
        def _init_core_buffers(self, q, state="STANDUP"):
            self.state = state
        def compute_target(self, **kwargs):
            return np.zeros(14), "STANDUP"

    class _ProbeBus:
        def __init__(self):
            self.torque_enabled = False
            self.pkt = None
            self.io = None
            self._last_raw_pos = np.full(14, 2048, dtype=np.int32)
            self._missing_ticks = np.zeros(14, dtype=np.int32)
            self.turn_on_calls = 0
            self.limp_calls = 0
            self.soft_land_calls = 0
        def reset_missing_counters(self):
            self._missing_ticks[:] = 0
        def bumpless_turn_on(self):
            self.turn_on_calls += 1
            self.torque_enabled = True
            return np.zeros(14)
        def read_state(self, min_valid=12):
            from deploy.feetech_bus import BusState
            return BusState(
                q=np.zeros(14), qd=np.zeros(14), load_pct=np.zeros(14),
                voltage_v=np.full(14, 7.8), temp_c=np.full(14, 35.0),
                errors=np.zeros(14, dtype=np.int32), valid_mask=np.ones(14, dtype=bool),
                raw_pos=np.full(14, 2048, dtype=np.int32), n_valid=14,
                min_voltage_v=7.8, max_temp_c=35.0, max_temp_joint=JOINT_NAMES[0],
                missing_ticks=np.zeros(14, dtype=np.int32),
            )
        def write_targets(self, q):
            return True
        def soft_land_and_limp(self, pg=None):
            self.soft_land_calls += 1
            self.torque_enabled = False
        def limp(self, quiet=False):
            self.limp_calls += 1
            self.torque_enabled = False
        def close(self):
            pass

    real_web = WebController(host="127.0.0.1", port=0, preview_mode=False)
    s1 = SimpleNamespace(cid=1)
    s2 = SimpleNamespace(cid=2)
    real_web._clients[1] = s1  # type: ignore[assignment]
    real_web._clients[2] = s2  # type: ignore[assignment]
    # Operator 1 establishes lease immediately
    real_web._handle_client_json(s1, json.dumps({"type": "cmd", "ly": 0.5, "lx": 0.0, "rx": 0.0}))

    bus = _ProbeBus()
    step_box = {"n": 0}
    orig_get_last = real_web.get_last_command

    def _scripted_get_last():
        step_box["n"] += 1
        n = step_box["n"]
        if n == 1:
            # 0.01s after startup (inside 200ms button deadzone): bystander hits 1st E-STOP -> MUST stop!
            real_web._handle_client_json(s2, json.dumps({"type": "btn", "name": "estop", "action": "tap"}))
        elif n == 2:
            # Verify stopped on step 1; now bystander hits 2nd E-STOP -> MUST remain paused!
            assert bus.torque_enabled is False and bus.soft_land_calls == 1
            real_web._handle_client_json(s2, json.dumps({"type": "btn", "name": "estop", "action": "tap"}))
        elif n == 3:
            # Still paused! Now bystander tries A and resume -> MUST be rejected!
            assert bus.torque_enabled is False and bus.turn_on_calls == 1
            real_web._handle_client_json(s2, json.dumps({"type": "btn", "name": "A", "action": "tap"}))
            real_web._handle_client_json(s2, json.dumps({"type": "btn", "name": "resume", "action": "tap"}))
        elif n == 4:
            # Still paused! Now owner 1 sends explicit resume -> MUST re-energize!
            assert bus.torque_enabled is False and bus.turn_on_calls == 1
            real_web._handle_client_json(s1, json.dumps({"type": "btn", "name": "resume", "action": "tap"}))
        elif n == 5:
            # Owner resumed successfully! (1 soft_land from step 1 E-STOP; finally will perform exit soft_land #2)
            assert bus.torque_enabled is True and bus.turn_on_calls == 2 and bus.soft_land_calls == 1
            raise _StopLoop()
        return orig_get_last()

    real_web.get_last_command = _scripted_get_last  # type: ignore[method-assign]

    try:
        argv = ["pi_run_duck.py", "--web", "--config", str(ROOT / "__nonexistent_cfg__.json")]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(prd, "PiImu", lambda **kwargs: _MockIMU()), \
             mock.patch.object(prd, "UnifiedFeetechBus", lambda **kwargs: bus), \
             mock.patch.object(prd, "DualPolicyCore", _MockCore), \
             mock.patch("web_teleop.web_controller.WebController", lambda *args, **kwargs: real_web), \
             mock.patch("web_teleop.web_controller.get_lan_ips", lambda: []), \
             mock.patch("time.sleep", lambda _s: None), \
             contextlib.redirect_stdout(io.StringIO()):
            try:
                prd.main()
            except _StopLoop:
                pass
    finally:
        real_web.stop()
    assert step_box["n"] == 5 and bus.turn_on_calls == 2 and bus.soft_land_calls == 2 and bus.torque_enabled is False
    print("[PASS 9/10] Main-loop end-to-end: 1st estop @ 0.01s stops, 2nd estop/bystander A/resume blocked, owner resume works")


def test_10_soft_land_requires_14_of_14() -> None:
    """Verify R-03: soft_land_and_limp() skips crouch and immediately limps when any servo is missing (13/14)."""
    from deploy.feetech_bus import REG_GOAL_POSITION, REG_TORQUE_ENABLE

    bus, pkt = _make_mock_bus(phase_val=0x04)
    assert bus.read_state(min_valid=14) is not None
    pkt.write_log.clear()
    # Drop 1 servo (13/14 online)
    pkt.dropped.add(JOINT_IDS["left_knee"])
    bus.soft_land_and_limp(np.array([0.0, 0.0, -1.0]))
    goal_writes = [w for w in pkt.write_log if w[1] == REG_GOAL_POSITION]
    torque_off_writes = [w for w in pkt.write_log if w[1] == REG_TORQUE_ENABLE and w[2] == [0]]
    assert len(goal_writes) == 0, f"soft_land must NOT write crouch Goal_Position with missing servo: {len(goal_writes)}"
    assert len(torque_off_writes) >= 14 and bus.torque_enabled is False
    print("[PASS 10/10] R-03 soft_land_and_limp() skips crouch on 13/14 missing axis and executes immediate 0ms limp")


if __name__ == "__main__":
    test_1_partial_axis_permanent_dropout()
    test_2_phase_bit2_speed_unit_and_mixed_batch()
    test_3_readonly_dump_and_safe_flash_defaults()
    test_4_thermal_margin()
    test_5_rustypot_default_refusal()
    test_6_standup_only_flip_hard_lock()
    test_7_web_single_operator_lease_and_emergency_override()
    test_8_bumpless_raw_tick_nan_and_alarm()
    test_9_main_loop_idempotent_estop_and_zero_deadzone()
    test_10_soft_land_requires_14_of_14()
    print("\nALL 10 FAULT-INJECTION REGRESSION TESTS PASSED!")
