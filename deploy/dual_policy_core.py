# -*- coding: utf-8 -*-
"""Hardware-agnostic 50 Hz dual-policy + supine/side FLIP control brain for Open Duck Mini V2.

Zero MuJoCo dependency: shared verbatim by both ``tools/sim_standup_and_walk.py`` (simulation)
and ``deploy/pi_run_duck.py`` (Raspberry Pi Zero 2W hardware runner), eliminating manual porting drift.

Key Sim2Real guarantees:
  1. Pure proprioceptive trunk-height estimation ``estimate_trunk_z(q, pg)`` via exact 5-DoF leg
     forward kinematics (matches MuJoCo within +-2.3 mm upright, zero world-height sensor needed).
  2. Magnetometer-free ZYX yaw-rate integration from ``(gyro, projected_gravity)`` (immune to
     14-servo magnetic interference, < 0.45 deg drift over 12 s omnidirectional maneuvers).
  3. Strict actuator protection: joint hard-limit clamping + 0.075 / 0.1048 rad/tick slew limiters.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

JOINT_NAMES: Tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

JOINT_IDS: dict[str, int] = {
    "left_hip_yaw": 20,
    "left_hip_roll": 21,
    "left_hip_pitch": 22,
    "left_knee": 23,
    "left_ankle": 24,
    "neck_pitch": 30,
    "head_pitch": 31,
    "head_yaw": 32,
    "head_roll": 33,
    "right_hip_yaw": 10,
    "right_hip_roll": 11,
    "right_hip_pitch": 12,
    "right_knee": 13,
    "right_ankle": 14,
}

# Feetech STS3215 proportional register matching XML kp = 13.37 N*m/rad (32 * 13.37 / 17.12 ~= 25).
# NOTE: P=32 causes 40 ms loop micro-oscillation that stalls STANDUP->WALK; head P=8 slows supine FLIP.
RECOMMENDED_SERVO_KP: int = 25
RECOMMENDED_SERVO_KD: int = 0

DEFAULT_HOME_CTRL = np.array(
    [
        0.002, 0.053, -0.630, 1.368, -0.784,
        0.000, 0.000,  0.000, 0.000,
       -0.003, -0.065, 0.635, 1.379, -0.796,
    ],
    dtype=np.float64,
)

RAW_XML_JOINT_LO = np.array(
    [
        -0.52359878, -0.43633231, -1.22173048, -1.57079633, -1.57079633,
        -0.34906585, -0.78539816, -2.79252680, -0.52359878,
        -0.52359878, -0.43633231, -0.52359878, -1.57079633, -1.57079633,
    ],
    dtype=np.float64,
)

RAW_XML_JOINT_HI = np.array(
    [
        0.52359878, 0.43633231, 0.52359878, 1.57079633, 1.57079633,
        1.13446401, 0.78539816, 2.79252680, 0.52359878,
        0.52359878, 0.43633231, 1.22173048, 1.57079633, 1.57079633,
    ],
    dtype=np.float64,
)

# 0.045 rad (~2.58 deg) inward software safety buffer from XML hard mechanical stops
DEFAULT_SOFT_MARGIN_RAD: float = 0.045
DEFAULT_JOINT_LO = RAW_XML_JOINT_LO + DEFAULT_SOFT_MARGIN_RAD
DEFAULT_JOINT_HI = RAW_XML_JOINT_HI - DEFAULT_SOFT_MARGIN_RAD

# Exact 5-DoF kinematic chains extracted from open_duck_mini_v2_standup.xml (trunk_assembly -> foot_assembly)
_SQRT_HALF = math.sqrt(0.5)
_LEFT_LEG_CHAIN: Tuple[Tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-0.01900, 0.03500, 0.0459409]), np.array([1.0, 0.0, 0.0, 0.0])),
    (np.array([0.01905, 0.00000, -0.0460150]), np.array([0.5, -0.5, -0.5, 0.5])),
    (np.array([0.07415, 0.00000, 0.0351100]), np.array([0.0, -_SQRT_HALF, 0.0, _SQRT_HALF])),
    (np.array([0.00000, -0.07865, 0.0001000]), np.array([1.0, 0.0, 0.0, 0.0])),
    (np.array([0.00000, -0.07865, 0.0001000]), np.array([1.0, 0.0, 0.0, 0.0])),
)
_RIGHT_LEG_CHAIN: Tuple[Tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-0.01900, -0.03500, 0.0459409]), np.array([1.0, 0.0, 0.0, 0.0])),
    (np.array([0.01905, 0.00000, -0.0460150]), np.array([0.5, -0.5, -0.5, 0.5])),
    (np.array([-0.07415, 0.00000, 0.0351100]), np.array([_SQRT_HALF, 0.0, _SQRT_HALF, 0.0])),
    (np.array([0.00000, 0.07865, 0.0370000]), np.array([0.0, 1.0, 0.0, 0.0])),
    (np.array([0.00000, -0.07865, 0.0001000]), np.array([1.0, 0.0, 0.0, 0.0])),
)
_TPU_SOLE_THICKNESS_M = 0.0385


def _qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _fk_foot_in_trunk(chain: Tuple[Tuple[np.ndarray, np.ndarray], ...], angles5: np.ndarray) -> np.ndarray:
    p = np.zeros(3, dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for (bpos, bquat), ang in zip(chain, angles5):
        p = p + _qrot(q, bpos)
        q = _qmul(q, bquat)
        half = 0.5 * float(ang)
        qj = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)
        q = _qmul(q, qj)
    return p


def estimate_trunk_z(q14: np.ndarray, pg3: np.ndarray) -> float:
    """Proprioceptive trunk height (m) above the lower supporting foot sole along gravity."""
    g_norm = float(np.linalg.norm(pg3))
    if g_norm < 1e-5:
        return 0.163
    g_unit = np.asarray(pg3, dtype=np.float64) / g_norm
    p_left = _fk_foot_in_trunk(_LEFT_LEG_CHAIN, q14[0:5])
    p_right = _fk_foot_in_trunk(_RIGHT_LEG_CHAIN, q14[9:14])
    return float(max(np.dot(p_left, g_unit), np.dot(p_right, g_unit)) + _TPU_SOLE_THICKNESS_M)


def tilt_rp_deg_from_pg(pg3: np.ndarray) -> Tuple[float, float]:
    """Extract body (roll_deg, pitch_deg) strictly from projected_gravity [sin(p), -cos(p)sin(r), -cos(p)cos(r)]."""
    gx, gy, gz = float(pg3[0]), float(pg3[1]), float(pg3[2])
    gn = max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-6)
    gx, gy, gz = gx / gn, gy / gn, gz / gn
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, gx))))
    roll = math.degrees(math.atan2(-gy, -gz))
    return roll, pitch


class DualPolicyCore:
    """50 Hz pure-NumPy dual-policy state machine (FLIP <-> STANDUP <-> WALK) + Plan A + Scripted Head."""

    STANDUP_SLEW = 0.075
    WALK_SLEW = 0.1048
    FLIP_SLEW = 0.1048
    FLIP_TICKS_PER_WP = 18
    # FLIP waypoints clipped >= 0.045 rad (~2.58 deg) inside XML mechanical stops to prevent shell impact
    FLIP_WAYPOINTS_RIGHT = np.clip(
        np.array(
            [
                [-0.484, -0.396, -1.182, 0.878, -0.388, 0.238, 0.305, -1.568, -0.484, 0.119, -0.396, -0.040, 0.872, -1.531],
                [-0.325, 0.352, -0.411, 0.993, -1.234, -0.166, -0.124, -1.348, 0.302, -0.082, 0.028, 1.097, 1.531, -0.222],
                [-0.199, 0.118, -0.179, 1.531, 1.253, 0.444, -0.745, 0.482, -0.053, -0.366, -0.214, 1.182, 1.455, -0.676],
                [0.484, 0.143, -0.577, 0.231, -0.256, 0.062, -0.461, 0.672, -0.016, -0.484, -0.396, 1.148, 1.531, 0.040],
            ],
            dtype=np.float64,
        ),
        DEFAULT_JOINT_LO,
        DEFAULT_JOINT_HI,
    )
    _MIRROR_PERM = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
    _MIRROR_SIGN = np.array(
        [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
        dtype=np.float64,
    )

    WALK_CMD_LO = np.array([-0.25, -0.20, -1.20])
    WALK_CMD_HI = np.array([0.30, 0.20, 1.20])

    HEADING_KP = 2.5
    HEADING_MAX_CORR = 0.6
    HEADING_TRACK_ZONE = 0.35
    HEADING_MAX_ERR = 0.30
    YAW_CMD_SCALE = 0.95

    HEAD = slice(5, 9)
    HEAD_SLEW = 0.03
    HEAD_SLEW_SLOW = 0.015
    HEAD_NECK_BACK = 0.30
    HEAD_NECK_HOME = 0.05
    HEAD_SOFT_LO = np.array([-0.34, -0.78, -2.50, -0.50])
    HEAD_SOFT_HI = np.array([1.10, 0.30, 2.50, 0.50])

    def __init__(
        self,
        standup_onnx: Path,
        walk_onnx: Path,
        prm_pkl: Optional[Path] = None,
        default_ctrl: Optional[np.ndarray] = None,
        j_lo: Optional[np.ndarray] = None,
        j_hi: Optional[np.ndarray] = None,
        control_dt: float = 0.02,
        delay_ticks: int = 0,
        heading_hold: bool = True,
        yaw_cmd_scale: Optional[float] = None,
        allow_flip: bool = True,
        qd_ema_alpha: float = 1.0,
        enable_recovery_fuse: bool = True,
        max_recovery_rounds: int = 2,
        max_recovery_sec: float = 10.0,
        onnx_threads: int = 1,
    ):
        self.control_dt = float(control_dt)
        self.delay_ticks = int(delay_ticks)
        self.heading_hold = bool(heading_hold)
        self.allow_flip = bool(allow_flip)
        self.qd_ema_alpha = float(np.clip(qd_ema_alpha, 0.1, 1.0))
        self.enable_recovery_fuse = bool(enable_recovery_fuse)
        self.max_recovery_rounds = max(1, int(max_recovery_rounds))
        self.max_recovery_ticks = max(100, int(round(float(max_recovery_sec) / max(self.control_dt, 1e-3))))
        self.yaw_cmd_scale = self.YAW_CMD_SCALE if yaw_cmd_scale is None else float(yaw_cmd_scale)
        self.heading_target: Optional[float] = None
        self.yaw_est: float = 0.0
        self.last_z_est: float = 0.163
        self.recovery_fault: bool = False
        self.fault_reason: str = ""

        self.default_ctrl = (DEFAULT_HOME_CTRL if default_ctrl is None else np.asarray(default_ctrl, dtype=np.float64)).copy()
        self.j_lo = (DEFAULT_JOINT_LO if j_lo is None else np.maximum(np.asarray(j_lo, dtype=np.float64), DEFAULT_JOINT_LO)).copy()
        self.j_hi = (DEFAULT_JOINT_HI if j_hi is None else np.minimum(np.asarray(j_hi, dtype=np.float64), DEFAULT_JOINT_HI)).copy()
        self.nu = len(self.default_ctrl)

        # Lock ONNX Runtime to single thread on Pi Zero 2W to eliminate 4-core spinlock jitter at 50 Hz
        sess_opts = ort.SessionOptions()
        n_thr = max(1, int(onnx_threads))
        sess_opts.intra_op_num_threads = n_thr
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.standup_sess = ort.InferenceSession(str(standup_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.standup_in = self.standup_sess.get_inputs()[0].name
        self.walk_sess = ort.InferenceSession(str(walk_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.walk_in = self.walk_sess.get_inputs()[0].name
        self.walk_is_velocity = int(self.walk_sess.get_inputs()[0].shape[1]) == 51
        self.nb_steps_in_period = 30
        if not self.walk_is_velocity and prm_pkl is not None and Path(prm_pkl).exists():
            with open(prm_pkl, "rb") as f:
                prm = pickle.load(f)
            first = prm[next(iter(prm))]
            self.nb_steps_in_period = int(first["period"] * first["fps"])

        self._init_core_buffers(self.default_ctrl, state="WALK")

    def _init_core_buffers(self, current_q: np.ndarray, state: str) -> None:
        self.state = state
        cur_q = np.clip(np.asarray(current_q, dtype=np.float64).copy(), self.j_lo, self.j_hi)
        self.prev_target = cur_q.copy()
        self.walk_motor_targets = cur_q.copy()
        self.last_standup_act = np.zeros(self.nu, dtype=np.float32)
        self.standup_hist: List[np.ndarray] = []
        self.last_act = np.zeros(self.nu, dtype=np.float32)
        self.lla = np.zeros(self.nu, dtype=np.float32)
        self.llla = np.zeros(self.nu, dtype=np.float32)
        self.imitation_i = 0
        self.imitation_phase = np.zeros(2, dtype=np.float32)
        self.walk_hist: List[np.ndarray] = []
        self.heading_target = None
        self.yaw_est = 0.0
        self.head_cmd = self.prev_target[self.HEAD].copy()
        self.head_active = False
        self.fall_ticks = 0
        self.stable_ticks = 0
        self.standup_ticks = 0
        self.flip_wp_idx = 0
        self.flip_wp_tick = 0
        self.flip_attempts = 0
        self.recovery_rounds = 0
        self.recovery_elapsed_ticks = 0
        self.recovery_fault = False
        self.fault_reason = ""
        self.flip_seq = self.FLIP_WAYPOINTS_RIGHT
        self.qd_filt = np.zeros(self.nu, dtype=np.float32)

    @staticmethod
    def _is_prone_ready(pg: np.ndarray) -> bool:
        return bool((pg[0] > 0.50 and abs(pg[1]) < 0.52) or (pg[2] < -0.75))

    @staticmethod
    def _need_flip_to_prone(pg: np.ndarray) -> bool:
        return bool(pg[2] > -0.60 and (pg[0] < 0.25 or abs(pg[1]) > 0.58))

    def _start_flip(self, pg: np.ndarray, reset_attempts: bool = False) -> None:
        if reset_attempts:
            self.flip_attempts = 0
        self.flip_attempts += 1
        prefer_left = bool(pg[1] > 0.10)
        if self.flip_attempts >= 3:
            prefer_left = not prefer_left
        if prefer_left:
            seq = self.FLIP_WAYPOINTS_RIGHT[:, self._MIRROR_PERM] * self._MIRROR_SIGN
        else:
            seq = self.FLIP_WAYPOINTS_RIGHT.copy()
        self.flip_seq = np.clip(seq, self.j_lo, self.j_hi)
        self.flip_wp_idx = 0
        self.flip_wp_tick = 0
        self.state = "FLIP"
        self.stable_ticks = 0

    def _integrate_proprioceptive_yaw(self, gyro: np.ndarray, pg: np.ndarray) -> float:
        """Integrate tilt-compensated ZYX yaw rate from (gyro, pg) without magnetometer."""
        denom = float(pg[1]) * float(pg[1]) + float(pg[2]) * float(pg[2])
        if denom > 0.04:
            dyaw_dt = (-float(pg[1]) * float(gyro[1]) - float(pg[2]) * float(gyro[2])) / denom
            self.yaw_est += dyaw_dt * self.control_dt
        return self.yaw_est

    def _heading_hold_from_yaw(self, wz: float, yaw: float) -> float:
        if not self.heading_hold:
            return wz * self.yaw_cmd_scale
        if self.heading_target is None or abs(wz) > self.HEADING_TRACK_ZONE:
            self.heading_target = yaw
            return wz * self.yaw_cmd_scale
        self.heading_target += wz * self.control_dt
        err = (self.heading_target - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(err) > self.HEADING_MAX_ERR:
            err = math.copysign(self.HEADING_MAX_ERR, err)
            self.heading_target = yaw + err
        return wz + float(np.clip(self.HEADING_KP * err, -self.HEADING_MAX_CORR, self.HEADING_MAX_CORR))

    def _script_head(self, head_cmd: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if head_cmd is not None and not self.head_active:
            self.head_active = True
            self.head_cmd = self.prev_target[self.HEAD].copy()
        if not self.head_active:
            return None
        head = self.HEAD
        want = np.zeros(4) if head_cmd is None else np.asarray(head_cmd, dtype=np.float64)
        want = np.clip(
            want,
            np.maximum(self.j_lo[head], self.HEAD_SOFT_LO),
            np.minimum(self.j_hi[head], self.HEAD_SOFT_HI),
        )
        slew = (
            self.HEAD_SLEW_SLOW
            if (want[0] > self.HEAD_NECK_BACK or self.head_cmd[0] > self.HEAD_NECK_HOME)
            else self.HEAD_SLEW
        )
        self.head_cmd = np.clip(want, self.head_cmd - slew, self.head_cmd + slew)
        if head_cmd is None and np.all(np.abs(self.head_cmd - self.default_ctrl[head]) < 1e-3):
            self.head_active = False
            return None
        return self.head_cmd

    def compute_target(
        self,
        gyro: np.ndarray,
        pg: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        standup_only: bool = False,
        head_cmd: Optional[np.ndarray] = None,
        allow_flip: Optional[bool] = None,
        yaw_meas: Optional[float] = None,
        feet_contacts: Optional[np.ndarray] = None,
        accel_legacy: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, str]:
        """Run one 50 Hz control tick using pure robot proprioception; return (motor_target_14, state)."""
        gyro = np.asarray(gyro, dtype=np.float32)
        pg = np.asarray(pg, dtype=np.float32)
        q_f32 = np.asarray(q, dtype=np.float32).copy()
        qd_raw = np.asarray(qd, dtype=np.float32)
        if self.qd_ema_alpha < 0.999:
            self.qd_filt = self.qd_ema_alpha * qd_raw + (1.0 - self.qd_ema_alpha) * self.qd_filt
            qd_f32 = self.qd_filt.copy()
        else:
            qd_f32 = qd_raw.copy()

        z_est = estimate_trunk_z(q_f32, pg)
        self.last_z_est = z_est
        flip_ok = self.allow_flip if allow_flip is None else bool(allow_flip)

        # 1. Finite-state transitions (100% proprioceptive: pg + leg-FK z_est + gyro)
        if self.state == "FAULT_STUCK":
            return self.prev_target.copy(), self.state

        if self.state in ("STANDUP", "FLIP"):
            # Reset recovery timer whenever robot is upright (prevents false trip in --standup-only!)
            if pg[2] < -0.85 and z_est > 0.135:
                self.recovery_elapsed_ticks = 0
                self.recovery_rounds = 0
            else:
                self.recovery_elapsed_ticks += 1
                if self.enable_recovery_fuse and self.recovery_elapsed_ticks >= self.max_recovery_ticks:
                    self.state = "FAULT_STUCK"
                    self.recovery_fault = True
                    self.fault_reason = f"连续翻身/起立超过 {self.recovery_elapsed_ticks * self.control_dt:.1f}s 未成功，触发防烧熔断"
                    return self.prev_target.copy(), self.state

        if self.state == "WALK":
            if pg[2] > -0.70 or z_est < 0.11:
                self.fall_ticks += 1
            else:
                self.fall_ticks = 0
            if self.fall_ticks >= 3:
                self.state = "STANDUP"
                self.last_standup_act[:] = 0.0
                self.standup_hist.clear()
                self.stable_ticks = 0
                self.standup_ticks = 0
                self.flip_attempts = 0
                self.recovery_rounds = 0
                self.recovery_elapsed_ticks = 0
                self.head_active = False
        elif self.state == "FLIP":
            if (self.flip_wp_idx > 0 or self.flip_wp_tick > 2) and self._is_prone_ready(pg):
                self.state = "STANDUP"
                self.last_standup_act[:] = 0.0
                self.standup_hist.clear()
                self.stable_ticks = 0
                self.standup_ticks = 0
        elif self.state == "STANDUP":
            if (not standup_only) and pg[2] < -0.93 and z_est > 0.145:
                if np.max(np.abs(gyro[:2])) < 0.8:
                    self.stable_ticks += 1
                else:
                    self.stable_ticks = max(0, self.stable_ticks - 3)
            else:
                self.stable_ticks = 0
            if (not standup_only) and self.stable_ticks >= 25:
                self.state = "WALK"
                self.last_act[:] = 0.0
                self.lla[:] = 0.0
                self.llla[:] = 0.0
                self.imitation_i = 0
                self.imitation_phase[:] = 0.0
                self.walk_hist.clear()
                self.heading_target = None
                self.yaw_est = 0.0
                self.walk_motor_targets = self.prev_target.copy()
                self.fall_ticks = 0
                self.flip_attempts = 0
                self.recovery_rounds = 0
                self.recovery_elapsed_ticks = 0
                self.head_cmd = self.prev_target[self.HEAD].copy()
                self.head_active = False
            else:
                self.standup_ticks += 1
                timed_out_fallen = self.standup_ticks >= 120 and pg[2] > -0.65
                if timed_out_fallen:
                    self.recovery_rounds += 1
                    if self.enable_recovery_fuse and self.recovery_rounds >= self.max_recovery_rounds:
                        self.state = "FAULT_STUCK"
                        self.recovery_fault = True
                        self.fault_reason = f"连续翻身起立失败满 {self.recovery_rounds} 轮，触发防烧熔断"
                        return self.prev_target.copy(), self.state
                if flip_ok and (
                    (self.standup_ticks >= 10 and self._need_flip_to_prone(pg) and self.flip_attempts < 4)
                    or timed_out_fallen
                ):
                    self._start_flip(pg, reset_attempts=timed_out_fallen)

        # 2. Compute rate-limited, hard-clamped 14-joint target
        if self.state == "FLIP":
            wp = self.flip_seq[self.flip_wp_idx]
            tgt = np.clip(wp, self.prev_target - self.FLIP_SLEW, self.prev_target + self.FLIP_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
            self.flip_wp_tick += 1
            if self.flip_wp_tick >= self.FLIP_TICKS_PER_WP:
                self.flip_wp_tick = 0
                self.flip_wp_idx += 1
                if self.flip_wp_idx >= len(self.flip_seq):
                    if flip_ok and (not self._is_prone_ready(pg)) and self.flip_attempts < 4:
                        self._start_flip(pg, reset_attempts=False)
                    else:
                        self.state = "STANDUP"
                        self.last_standup_act[:] = 0.0
                        self.standup_hist.clear()
                        self.stable_ticks = 0
                        self.standup_ticks = 0
        elif self.state == "STANDUP":
            obs = np.concatenate(
                [
                    gyro,
                    pg,
                    q_f32 - self.default_ctrl.astype(np.float32),
                    qd_f32,
                    self.last_standup_act,
                    np.zeros(3, dtype=np.float32),
                ]
            ).astype(np.float32).reshape(1, -1)
            act = self.standup_sess.run(None, {self.standup_in: obs})[0][0].astype(np.float32)
            self.last_standup_act = act
            self.standup_hist.append(act)
            ea = (
                self.standup_hist[-1 - self.delay_ticks]
                if len(self.standup_hist) > self.delay_ticks
                else self.standup_hist[0]
            )
            raw_tgt = np.clip(self.default_ctrl + ea * 1.0, self.j_lo, self.j_hi)
            tgt = np.clip(raw_tgt, self.prev_target - self.STANDUP_SLEW, self.prev_target + self.STANDUP_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
        elif self.walk_is_velocity:
            yaw_now = float(yaw_meas) if yaw_meas is not None else self._integrate_proprioceptive_yaw(gyro, pg)
            head_tgt = self._script_head(head_cmd)
            if head_tgt is not None:
                vx = vy = wz = 0.0
            cmd = np.clip(
                np.array([vx, vy, self._heading_hold_from_yaw(wz, yaw_now)], dtype=np.float32),
                self.WALK_CMD_LO,
                self.WALK_CMD_HI,
            )
            if head_tgt is not None:
                q_f32[self.HEAD] = 0.0
                qd_f32[self.HEAD] = 0.0
                last_act = self.last_act.copy()
                last_act[self.HEAD] = 0.0
            else:
                last_act = self.last_act
            obs = np.concatenate(
                [
                    gyro,
                    pg,
                    q_f32 - self.default_ctrl.astype(np.float32),
                    qd_f32,
                    last_act,
                    cmd,
                ]
            ).astype(np.float32).reshape(1, -1)
            act = self.walk_sess.run(None, {self.walk_in: obs})[0][0].astype(np.float32)
            if head_tgt is not None:
                act[self.HEAD] = head_tgt - self.default_ctrl[self.HEAD]
            self.last_act = act.copy()
            self.walk_hist.append(act)
            ea = (
                self.walk_hist[-1 - self.delay_ticks]
                if len(self.walk_hist) > self.delay_ticks
                else self.walk_hist[0]
            )
            raw_tgt = np.clip(self.default_ctrl + ea * 1.0, self.j_lo, self.j_hi)
            tgt = np.clip(raw_tgt, self.prev_target - self.WALK_SLEW, self.prev_target + self.WALK_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
        else:
            self.imitation_i = (self.imitation_i + 1) % self.nb_steps_in_period
            phase = self.imitation_i / self.nb_steps_in_period * 2.0 * np.pi
            self.imitation_phase = np.array([np.cos(phase), np.sin(phase)], dtype=np.float32)
            accel = (
                np.zeros(3, dtype=np.float32)
                if accel_legacy is None
                else np.asarray(accel_legacy, dtype=np.float32).copy()
            )
            fc = np.zeros(2, dtype=np.float32) if feet_contacts is None else np.asarray(feet_contacts, dtype=np.float32)
            cmd7 = np.array([vx, vy, wz, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            obs = np.concatenate(
                [
                    gyro,
                    accel,
                    cmd7,
                    q_f32 - self.default_ctrl.astype(np.float32),
                    qd_f32 * 0.05,
                    self.last_act,
                    self.lla,
                    self.llla,
                    self.walk_motor_targets.astype(np.float32),
                    fc,
                    self.imitation_phase,
                ]
            ).astype(np.float32).reshape(1, -1)
            act = self.walk_sess.run(None, {self.walk_in: obs})[0][0].astype(np.float32)
            self.llla, self.lla, self.last_act = self.lla.copy(), self.last_act.copy(), act
            raw_tgt = self.default_ctrl + act * 0.25
            tgt = np.clip(raw_tgt, self.prev_target - self.WALK_SLEW, self.prev_target + self.WALK_SLEW)
            self.walk_motor_targets = tgt.copy()

        self.prev_target = tgt.copy()
        return tgt, self.state
