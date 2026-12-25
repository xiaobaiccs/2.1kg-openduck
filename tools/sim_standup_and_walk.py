# -*- coding: utf-8 -*-
"""Unified Open Duck Mini V2 StandUp (v12d 51-D) + Walk Native Controller.

State Machine (50 Hz control loop):
  - WALK: the walk policy kind is auto-detected from the ONNX input width
      * 51-D  : omni velocity policy (policy_openduck_walk_*.onnx), action_scale=1.0,
                obs = [gyro(3), projected_gravity(3), q-home(14), qd(14), last_action(14), cmd(vx,vy,wz)(3)],
                hard joint-limit clamp + slew=0.1048 rad/tick + delay_ticks action lag
      * 101-D : legacy imitation walk policy (policy_23347200.onnx), action_scale=0.25, slew=0.1048 rad/tick
      -> triggers STANDUP when projected_gravity[2] > -0.70 (tilt > ~45 deg) or z < 0.11m for 3 ticks.
  - Scripted head (51-D WALK only, standing only): step(head_cmd=[neck_pitch, head_pitch, head_yaw,
      head_roll]) feeds zeros in the 12 head observation dims (the policy only ever saw the head at
      HOME) and replaces its head action with the rate-limited target (HEAD_SLEW, clipped to
      HEAD_SOFT_*). Velocity commands are forced to zero until the head is back at HOME.
  - STANDUP (policy_openduck_v12d_l4.onnx, 51-D obs, action_scale=1.0, slew=0.075 rad/tick + jnt clamp)
      -> triggers WALK once projected_gravity[2] < -0.93, z > 0.145m, |gyro_xy| < 0.8 rad/s for 25 ticks (0.5s).

Usage (WSL ~/microduck_rl/.venv/bin/python):
  End-to-end verification (prone -> standup -> walk -> push-fall -> re-standup -> walk):
      python tools/sim_standup_and_walk.py --test-e2e --gif standup_to_walk_v12d.gif
  Interactive MuJoCo viewer (Ctrl + Right-Drag to push robot over):
      python tools/sim_standup_and_walk.py --viewer
"""
import argparse
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Optional
import numpy as np
import mujoco
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML_DIR = ROOT / "native" / "xmls"
DEFAULT_PRM_PKL = ROOT / "native" / "polynomial_coefficients.pkl"
DEFAULT_STANDUP_ONNX = ROOT / "policy_openduck_v12d_l4.onnx"
# Omni velocity policy (51-D); pass --walk-onnx policy_23347200.onnx for the legacy 101-D imitation walk
# (and --yaw-scale 1.0, since YAW_CMD_SCALE is calibrated for this policy).
DEFAULT_WALK_ONNX = ROOT / "policy_openduck_walk_omni_v11_s18_model_7600.onnx"


def load_standup_scene(xml_dir: Path) -> mujoco.MjModel:
    assets = {f: Path(r, f).read_bytes() for r, _, fs in os.walk(xml_dir) for f in fs}
    xml = (xml_dir / "scene_standup_flat.xml").read_text(encoding="utf-8")
    m = mujoco.MjModel.from_xml_string(xml, assets=assets)
    m.opt.timestep = 0.002
    return m


class DualPolicyDuckController:
    """50 Hz dual-policy finite-state controller (+ supine/side roll-over reflex) for Open Duck Mini V2."""

    STANDUP_SLEW = 0.075   # 3.75 rad/s (required by v12d deployment contract)
    WALK_SLEW = 0.1048     # 5.24 rad/s (STS3215 nominal speed limit)
    FLIP_SLEW = 0.1048     # 5.24 rad/s hardware speed limit for supine/side -> prone roll-over reflex
    FLIP_TICKS_PER_WP = 18
    # 4-waypoint supine/right-side -> prone roll-over reflex (left-side rolls mirror via _MIRROR_*).
    FLIP_WAYPOINTS_RIGHT = np.array([
        [-0.484, -0.396, -1.182, 0.878, -0.388,  0.238,  0.305, -1.568, -0.484,  0.119, -0.396, -0.040, 0.872, -1.531],
        [-0.325,  0.352, -0.411, 0.993, -1.234, -0.166, -0.124, -1.348,  0.302, -0.082,  0.028,  1.097, 1.531, -0.222],
        [-0.199,  0.118, -0.179, 1.531,  1.253,  0.444, -0.745,  0.482, -0.053, -0.366, -0.214,  1.182, 1.455, -0.676],
        [ 0.484,  0.143, -0.577, 0.231, -0.256,  0.062, -0.461,  0.672, -0.016, -0.484, -0.396,  1.148, 1.531,  0.040],
    ], dtype=np.float64)
    _MIRROR_PERM = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
    _MIRROR_SIGN = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    # Command ranges the omni velocity policy was trained on (commands are clipped to them).
    WALK_CMD_LO = np.array([-0.25, -0.20, -1.20])
    WALK_CMD_HI = np.array([0.30, 0.20, 1.20])
    # Heading hold (omni velocity policy only): the stepping gait carries a small yaw bias under
    # lateral / forward commands (model_5388, 20 s without this loop: 1-31 deg; with it: < 1 deg),
    # so a long hold drifts.
    HEADING_KP = 2.5          # 1/s
    HEADING_MAX_CORR = 0.6    # rad/s
    # Slow-turn tracking: below this stick rate the heading target is integrated at the stick rate
    # and the heading loop closes on it, so the policy's small-command dead zone (model_5388:
    # +0.10 rad/s -> +0.025 open loop) is compensated. Faster stick rates pass straight through.
    HEADING_TRACK_ZONE = 0.35  # rad/s
    HEADING_MAX_ERR = 0.30     # rad; anti-windup bound on how far the target may lead the nose
    # Yaw-rate calibration of the default walk policy, measured with turn_rate_curve.py. model_5388
    # tracks both turn directions at a gain of 0.98-1.17 from 0.2 rad/s up (1.04 / 1.01 at 1.0 rad/s;
    # a 0.1 rad/s left turn is barely answered), so the stick rate is scaled down slightly. 0.95
    # gives 57 / 55 deg/s for a 57 deg/s command and a 91.3 deg turn in the 90 deg teleop scenario.
    # model_4191 (the previous default) uses the same factor.
    # Re-measure with turn_rate_curve.py whenever DEFAULT_WALK_ONNX changes.
    YAW_CMD_SCALE = 0.95
    # Scripted head while standing (51-D omni policy only): action/observation dims 5..8 =
    # neck_pitch, head_pitch, head_yaw, head_roll. head_cmd targets are absolute joint angles in rad.
    HEAD = slice(5, 9)
    # Head speed limits. 1.5 rad/s covers yaw, roll and looking down. A neck tilted back shifts the
    # CoM up to 27 mm behind the stance centre, and returning two or more other axes from there at
    # 1.5 rad/s drops the duck (head_stand_test.py), so every axis slows to 0.75 rad/s while the
    # neck is commanded past 0.30 rad and until its command is back below 0.05 rad.
    HEAD_SLEW = 0.03
    HEAD_SLEW_SLOW = 0.015
    HEAD_NECK_BACK = 0.30
    HEAD_NECK_HOME = 0.05
    # Software limits inside the joint limits; 2.5 rad yaw leaves >= 12 deg to the +/-2.79 rad stop.
    HEAD_SOFT_LO = np.array([-0.34, -0.78, -2.50, -0.50])
    HEAD_SOFT_HI = np.array([1.10, 0.30, 2.50, 0.50])

    def __init__(
        self,
        standup_onnx: Path = DEFAULT_STANDUP_ONNX,
        walk_onnx: Path = DEFAULT_WALK_ONNX,
        xml_dir: Path = DEFAULT_XML_DIR,
        prm_pkl: Path = DEFAULT_PRM_PKL,
        delay_ticks: int = 1,
        heading_hold: bool = True,
        yaw_cmd_scale: float = None,
    ):
        self.model = load_standup_scene(xml_dir)
        self.data = mujoco.MjData(self.model)
        self.decimation = 10
        self.delay_ticks = delay_ticks
        self.heading_hold = heading_hold
        self.yaw_cmd_scale = self.YAW_CMD_SCALE if yaw_cmd_scale is None else yaw_cmd_scale
        self.heading_target = None

        self.standup_sess = ort.InferenceSession(str(standup_onnx), providers=["CPUExecutionProvider"])
        self.standup_in = self.standup_sess.get_inputs()[0].name
        self.walk_sess = ort.InferenceSession(str(walk_onnx), providers=["CPUExecutionProvider"])
        self.walk_in = self.walk_sess.get_inputs()[0].name
        # 51-D = omni velocity policy, 101-D = legacy imitation walk policy.
        self.walk_is_velocity = int(self.walk_sess.get_inputs()[0].shape[1]) == 51
        if not self.walk_is_velocity:
            with open(prm_pkl, "rb") as f:
                prm = pickle.load(f)
            first = prm[next(iter(prm))]
            self.nb_steps_in_period = int(first["period"] * first["fps"])

        home = self.model.keyframe("home")
        self.home_qpos = home.qpos.copy()
        self.default_ctrl = home.ctrl.astype(np.float64).copy()

        self.nu = self.model.nu
        act_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.actuator(k).name) for k in range(self.nu)]
        self.act_qpos = [int(self.model.jnt_qposadr[j]) for j in act_jids]
        self.act_qvel = [int(self.model.jnt_dofadr[j]) for j in act_jids]
        self.j_lo = np.array([self.model.jnt_range[j, 0] for j in act_jids], dtype=np.float64)
        self.j_hi = np.array([self.model.jnt_range[j, 1] for j in act_jids], dtype=np.float64)

        self.gyro_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
        self.accel_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "accelerometer")]
        self.up_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]
        self.foot1_id = self.data.body("foot_assembly").id
        self.foot2_id = self.data.body("foot_assembly_2").id
        self.floor_id = self.data.body("floor").id

        self.reset_standing()

    def _reset_buffers(self, state: str):
        self.state = state
        cur_q = np.clip(self.data.qpos[self.act_qpos].copy(), self.j_lo, self.j_hi)
        self.prev_target = cur_q.copy()
        self.walk_motor_targets = cur_q.copy()
        self.last_standup_act = np.zeros(self.nu, dtype=np.float32)
        self.standup_hist = []
        self.last_act = np.zeros(self.nu, dtype=np.float32)
        self.lla = np.zeros(self.nu, dtype=np.float32)
        self.llla = np.zeros(self.nu, dtype=np.float32)
        self.imitation_i = 0
        self.imitation_phase = np.zeros(2, dtype=np.float32)
        self.walk_hist = []
        self.heading_target = None
        # Scripted head: the limiter's memory starts from the target currently applied to the head,
        # so entering WALK never steps the head from a stale position.
        self.head_cmd = self.prev_target[self.HEAD].copy()
        self.head_active = False
        self.fall_ticks = 0
        self.stable_ticks = 0
        self.standup_ticks = 0
        self.flip_wp_idx = 0
        self.flip_wp_tick = 0
        self.flip_attempts = 0
        self.flip_seq = self.FLIP_WAYPOINTS_RIGHT

    @staticmethod
    def _is_prone_ready(pg: np.ndarray) -> bool:
        return bool((pg[0] > 0.50 and abs(pg[1]) < 0.52) or (pg[2] < -0.75))

    @staticmethod
    def _need_flip_to_prone(pg: np.ndarray) -> bool:
        return bool(pg[2] > -0.60 and (pg[0] < 0.25 or abs(pg[1]) > 0.58))

    def _start_flip(self, pg: np.ndarray, reset_attempts: bool = False):
        if reset_attempts:
            self.flip_attempts = 0
        self.flip_attempts += 1
        if pg[1] > 0.10:
            seq = self.FLIP_WAYPOINTS_RIGHT[:, self._MIRROR_PERM] * self._MIRROR_SIGN
        else:
            seq = self.FLIP_WAYPOINTS_RIGHT.copy()
        self.flip_seq = np.clip(seq, self.j_lo, self.j_hi)
        self.flip_wp_idx = 0
        self.flip_wp_tick = 0
        self.state = "FLIP"
        self.stable_ticks = 0

    def reset_standing(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[2] = 0.165
        self.data.ctrl[:] = self.default_ctrl
        mujoco.mj_forward(self.model, self.data)
        self._reset_buffers("WALK")

    def reset_prone(self, pitch_deg: float = 100.0, roll_deg: float = 12.0, tuck: float = 0.6):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        p = np.deg2rad(pitch_deg)
        r = np.deg2rad(roll_deg)
        w1, x1, y1, z1 = np.cos(0.5 * p), 0.0, np.sin(0.5 * p), 0.0
        cr, sr = np.cos(0.5 * r), np.sin(0.5 * r)
        self.data.qpos[3:7] = [w1 * cr - x1 * sr, w1 * sr + x1 * cr, y1 * cr + z1 * sr, z1 * cr - y1 * sr]
        self.data.qpos[2] = 0.22
        for idx, off in zip([2, 3, 4, 11, 12, 13], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
            self.data.qpos[self.act_qpos[idx]] = np.clip(
                self.default_ctrl[idx] + off * tuck, self.j_lo[idx] + 0.02, self.j_hi[idx] - 0.02
            )
        self.data.ctrl[:] = self.data.qpos[self.act_qpos]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        self._reset_buffers("STANDUP")

    def _projected_gravity(self) -> np.ndarray:
        rmat9 = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat9, self.data.qpos[3:7])
        return (rmat9.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

    def _heading_hold(self, wz: float) -> float:
        """Yaw-rate command with rate-integrated heading tracking (omni velocity policy only).

        ``wz`` is the raw stick rate. Above ``HEADING_TRACK_ZONE`` it passes through (scaled by the
        yaw-rate calibration) and the target follows the nose. At or below it the heading target
        advances at ``wz`` every control tick and the heading error is fed back on top of ``wz``;
        a centred stick (wz = 0) therefore holds heading exactly as before.
        """
        if not self.heading_hold:
            return wz * self.yaw_cmd_scale
        w, x, y, z = self.data.qpos[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self.heading_target is None or abs(wz) > self.HEADING_TRACK_ZONE:
            self.heading_target = yaw
            return wz * self.yaw_cmd_scale
        self.heading_target += wz * self.decimation * self.model.opt.timestep
        err = (self.heading_target - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(err) > self.HEADING_MAX_ERR:
            err = math.copysign(self.HEADING_MAX_ERR, err)
            self.heading_target = yaw + err
        return wz + float(np.clip(self.HEADING_KP * err, -self.HEADING_MAX_CORR, self.HEADING_MAX_CORR))

    def _feet_contacts(self) -> np.ndarray:
        c1 = c2 = False
        for i in range(self.data.ncon):
            g1 = self.model.geom_bodyid[self.data.contact[i].geom1]
            g2 = self.model.geom_bodyid[self.data.contact[i].geom2]
            if {g1, g2} == {self.foot1_id, self.floor_id}:
                c1 = True
            elif {g1, g2} == {self.foot2_id, self.floor_id}:
                c2 = True
        return np.array([float(c1), float(c2)], dtype=np.float32)

    def _script_head(self, head_cmd) -> Optional[np.ndarray]:
        """Rate-limited scripted head target, or None when the policy drives the head itself.

        Passing a target latches head control on (the limiter picks up from the target currently
        applied to the head). It stays on after the target is released (None) until the head has
        ramped back to HOME, so leaving head mode never snaps the head back at the pipeline's full
        slew. The limiter tracks its own previous command: ``prev_target`` is the command applied one
        tick ago (two ticks old under ``delay_ticks``), and limiting against it halves the head speed.
        """
        if head_cmd is not None and not self.head_active:
            self.head_active = True
            self.head_cmd = self.prev_target[self.HEAD].copy()
        if not self.head_active:
            return None
        head = self.HEAD
        want = np.zeros(4) if head_cmd is None else np.asarray(head_cmd, dtype=np.float64)
        want = np.clip(want, np.maximum(self.j_lo[head], self.HEAD_SOFT_LO),
                       np.minimum(self.j_hi[head], self.HEAD_SOFT_HI))
        slew = self.HEAD_SLEW_SLOW if (want[0] > self.HEAD_NECK_BACK or self.head_cmd[0] > self.HEAD_NECK_HOME) \
            else self.HEAD_SLEW
        self.head_cmd = np.clip(want, self.head_cmd - slew, self.head_cmd + slew)
        if head_cmd is None and np.all(np.abs(self.head_cmd - self.default_ctrl[head]) < 1e-3):
            self.head_active = False
            return None
        return self.head_cmd

    def step(self, vx: float = 0.15, vy: float = 0.0, wz: float = 0.0, standup_only: bool = False,
             head_cmd: Optional[np.ndarray] = None) -> str:
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)
        pg = self._projected_gravity()
        z = float(self.data.qpos[2])

        # State transitions
        if self.state == "WALK":
            if pg[2] > -0.70 or z < 0.11:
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
                self.head_active = False  # the stand-up policy drives all 14 joints
        elif self.state == "FLIP":
            if (self.flip_wp_idx > 0 or self.flip_wp_tick > 2) and self._is_prone_ready(pg):
                self.state = "STANDUP"
                self.last_standup_act[:] = 0.0
                self.standup_hist.clear()
                self.stable_ticks = 0
                self.standup_ticks = 0
        elif self.state == "STANDUP":
            if (not standup_only) and pg[2] < -0.93 and z > 0.145 and np.max(np.abs(gyro[:2])) < 0.8:
                self.stable_ticks += 1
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
                self.walk_motor_targets = self.prev_target.copy()
                self.fall_ticks = 0
                self.flip_attempts = 0
                self.head_cmd = self.prev_target[self.HEAD].copy()
                self.head_active = False
            else:
                self.standup_ticks += 1
                if (
                    (self.standup_ticks >= 10 and self._need_flip_to_prone(pg) and self.flip_attempts < 4)
                    or (self.standup_ticks >= 120 and pg[2] > -0.65)
                ):
                    self._start_flip(pg, reset_attempts=(self.standup_ticks >= 120))

        q = self.data.qpos[self.act_qpos].astype(np.float32)
        qd = self.data.qvel[self.act_qvel].astype(np.float32)

        if self.state == "FLIP":
            wp = self.flip_seq[self.flip_wp_idx]
            tgt = np.clip(wp, self.prev_target - self.FLIP_SLEW, self.prev_target + self.FLIP_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
            self.flip_wp_tick += 1
            if self.flip_wp_tick >= self.FLIP_TICKS_PER_WP:
                self.flip_wp_tick = 0
                self.flip_wp_idx += 1
                if self.flip_wp_idx >= len(self.flip_seq):
                    if not self._is_prone_ready(pg) and self.flip_attempts < 4:
                        self._start_flip(pg, reset_attempts=False)
                    else:
                        self.state = "STANDUP"
                        self.last_standup_act[:] = 0.0
                        self.standup_hist.clear()
                        self.stable_ticks = 0
                        self.standup_ticks = 0
        elif self.state == "STANDUP":
            obs = np.concatenate([
                gyro,
                pg,
                q - self.default_ctrl.astype(np.float32),
                qd,
                self.last_standup_act,
                np.zeros(3, dtype=np.float32),
            ]).astype(np.float32).reshape(1, -1)
            act = self.standup_sess.run(None, {self.standup_in: obs})[0][0].astype(np.float32)
            self.last_standup_act = act
            self.standup_hist.append(act)
            ea = self.standup_hist[-1 - self.delay_ticks] if len(self.standup_hist) > self.delay_ticks else self.standup_hist[0]
            raw_tgt = np.clip(self.default_ctrl + ea * 1.0, self.j_lo, self.j_hi)
            tgt = np.clip(raw_tgt, self.prev_target - self.STANDUP_SLEW, self.prev_target + self.STANDUP_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
        elif self.walk_is_velocity:
            # Scripted head: the policy only ever saw the head at HOME, so hide it (zeros in the 12
            # head observation dims) and overwrite its head action with the rate-limited target.
            head_tgt = self._script_head(head_cmd)
            if head_tgt is not None:
                vx = vy = wz = 0.0  # head control is standing-only
            # Same obs layout as the standup policy with the twist command filled in.
            cmd = np.clip(np.array([vx, vy, self._heading_hold(wz)], dtype=np.float32),
                          self.WALK_CMD_LO, self.WALK_CMD_HI)
            if head_tgt is not None:
                # q / qd are fancy-indexed copies; last_act is the policy's, so copy that one.
                q[self.HEAD] = 0.0
                qd[self.HEAD] = 0.0
                last_act = self.last_act.copy()
                last_act[self.HEAD] = 0.0
            else:
                last_act = self.last_act
            obs = np.concatenate([
                gyro,
                pg,
                q - self.default_ctrl.astype(np.float32),
                qd,
                last_act,
                cmd,
            ]).astype(np.float32).reshape(1, -1)
            act = self.walk_sess.run(None, {self.walk_in: obs})[0][0].astype(np.float32)
            if head_tgt is not None:
                act[self.HEAD] = head_tgt - self.default_ctrl[self.HEAD]
            self.last_act = act.copy()
            self.walk_hist.append(act)
            ea = self.walk_hist[-1 - self.delay_ticks] if len(self.walk_hist) > self.delay_ticks else self.walk_hist[0]
            raw_tgt = np.clip(self.default_ctrl + ea * 1.0, self.j_lo, self.j_hi)
            tgt = np.clip(raw_tgt, self.prev_target - self.WALK_SLEW, self.prev_target + self.WALK_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
        else:
            self.imitation_i = (self.imitation_i + 1) % self.nb_steps_in_period
            phase = self.imitation_i / self.nb_steps_in_period * 2.0 * np.pi
            self.imitation_phase = np.array([np.cos(phase), np.sin(phase)], dtype=np.float32)
            accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3].astype(np.float32).copy()
            accel[0] += 1.3
            cmd = np.array([vx, vy, wz, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            obs = np.concatenate([
                gyro,
                accel,
                cmd,
                q - self.default_ctrl.astype(np.float32),
                qd * 0.05,
                self.last_act,
                self.lla,
                self.llla,
                self.walk_motor_targets.astype(np.float32),
                self._feet_contacts(),
                self.imitation_phase,
            ]).astype(np.float32).reshape(1, -1)
            act = self.walk_sess.run(None, {self.walk_in: obs})[0][0].astype(np.float32)
            self.llla, self.lla, self.last_act = self.lla.copy(), self.last_act.copy(), act
            raw_tgt = self.default_ctrl + act * 0.25
            tgt = np.clip(raw_tgt, self.prev_target - self.WALK_SLEW, self.prev_target + self.WALK_SLEW)
            self.walk_motor_targets = tgt.copy()

        self.prev_target = tgt.copy()
        self.data.ctrl[:] = tgt
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        return self.state


def run_e2e_test(ctrl: DualPolicyDuckController, gif_path: str = ""):
    ctrl.reset_prone(pitch_deg=102.0, roll_deg=14.0, tuck=0.65)
    frames = []
    renderer = None
    cam = None
    if gif_path:
        import imageio.v2 as imageio
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(ctrl.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.distance = 0.85
        cam.azimuth = 135.0
        cam.elevation = -18.0

    transitions = []
    prev_state = ctrl.state
    xy_at_walk1 = None
    xy_before_shove = None
    xy_at_walk2 = None

    # 18s episode (900 ticks @ 50Hz):
    #   0..~2s: Prone -> StandUp (v12d) -> switch to WALK
    #   ~2..7s: Walk forward (vx=0.15)
    #   t=350 (7.0s): Apply forward-diagonal trip impulse to knock robot down!
    #   ~7..9s: Auto detect fall -> StandUp (v12d) -> switch back to WALK
    #   ~9..18s: Continue walking
    for t in range(900):
        st = ctrl.step(vx=0.15, vy=0.0, wz=0.0)
        if st != prev_state:
            transitions.append((t * 0.02, prev_state, st, float(ctrl.data.qpos[2]), float(ctrl.data.sensordata[ctrl.up_adr + 2])))
            if st == "WALK" and xy_at_walk1 is None:
                xy_at_walk1 = ctrl.data.qpos[:2].copy()
            elif st == "WALK" and xy_at_walk1 is not None:
                xy_at_walk2 = ctrl.data.qpos[:2].copy()
            prev_state = st

        if t == 350:
            xy_before_shove = ctrl.data.qpos[:2].copy()
            ctrl.data.qvel[0] += 1.25
            ctrl.data.qvel[1] += 0.25
            ctrl.data.qvel[4] += 4.5  # forward trip torque impulse

        if renderer is not None and t % 3 == 0:
            cam.lookat[:] = [float(ctrl.data.qpos[0]), float(ctrl.data.qpos[1]), 0.14]
            renderer.update_scene(ctrl.data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        import imageio.v2 as imageio
        imageio.mimsave(gif_path, frames, fps=20, loop=0)
        print(f"Saved E2E GIF: {gif_path} ({len(frames)} frames)")

    xy_end = ctrl.data.qpos[:2].copy()
    print("=== E2E Prone -> v12d StandUp -> Walk -> Trip Fall -> Re-StandUp -> Walk ===")
    for ts, s0, s1, hz, hu in transitions:
        print(f"  t={ts:5.2f}s : {s0:7s} -> {s1:7s} (z={hz:.3f}m, u={hu:+.3f})")
    d1 = float(np.linalg.norm(xy_before_shove - xy_at_walk1)) if xy_at_walk1 is not None else 0.0
    d2 = float(np.linalg.norm(xy_end - xy_at_walk2)) if xy_at_walk2 is not None else 0.0
    print(f"  Walk leg 1 distance : {d1:.2f} m")
    print(f"  Walk leg 2 distance : {d2:.2f} m")
    print(f"  Final state         : {ctrl.state} | z={ctrl.data.qpos[2]:.3f}m | u={ctrl.data.sensordata[ctrl.up_adr+2]:+.3f}")
    qw, qx, qy, qz = ctrl.data.qpos[3:7]
    roll = math.degrees(math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx)))))
    print(f"  Final trunk roll/pitch: {roll:+.1f} / {pitch:+.1f} deg")
    ok = len(transitions) >= 3 and ctrl.state == "WALK" and ctrl.data.sensordata[ctrl.up_adr + 2] > 0.90
    if not ok and abs(roll) > 60:
        print("  NOTE: the duck ended up on its side. The stand-up policy only covers prone poses, so it cannot"
              " get up\n        from here; whether a trip ends prone or on the side depends on the gait phase at the"
              " impulse.\n        omni_tools/e2e_trip_sweep.py gives the re-stand rate over a range of trip times.")
    assert ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standup-onnx", default=str(DEFAULT_STANDUP_ONNX))
    ap.add_argument("--walk-onnx", default=str(DEFAULT_WALK_ONNX))
    ap.add_argument("--xml-dir", default=str(DEFAULT_XML_DIR))
    ap.add_argument("--prm", default=str(DEFAULT_PRM_PKL))
    ap.add_argument("--no-heading-hold", action="store_true",
                    help="Disable the heading-hold loop of the omni velocity policy (raw stick yaw rate)")
    ap.add_argument("--yaw-scale", type=float, default=None,
                    help="Yaw-rate calibration factor applied to the stick (default: calibrated for the default policy)")
    ap.add_argument("--test-e2e", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--prone-start", action="store_true")
    ap.add_argument("--supine-start", action="store_true")
    ap.add_argument("--standup-only", action="store_true")
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--gif", default="")
    ap.add_argument("--web", action="store_true", help="Enable phone/browser WebSocket teleop server")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--web-open", action="store_true", help="Also open browser preview on PC")
    args = ap.parse_args()

    ctrl = DualPolicyDuckController(
        standup_onnx=Path(args.standup_onnx),
        walk_onnx=Path(args.walk_onnx),
        xml_dir=Path(args.xml_dir),
        prm_pkl=Path(args.prm),
        heading_hold=not args.no_heading_hold,
        yaw_cmd_scale=args.yaw_scale,
    )
    if args.test_e2e:
        run_e2e_test(ctrl, gif_path=args.gif)
    elif args.viewer:
        import mujoco.viewer
        web = None
        paused = False
        if args.web:
            runtime_pkg = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime"
            if str(runtime_pkg) not in sys.path:
                sys.path.insert(0, str(runtime_pkg))
            from mini_bdx_runtime.web_controller import WebController, get_lan_ips
            web = WebController(host="0.0.0.0", port=args.web_port, preview_mode=True)
            print("=" * 64)
            print("  Open Duck Mini V2 · 手机网页遥控 3D MuJoCo 仿真已启动")
            print("=" * 64)
            print(f"  本机地址 : http://127.0.0.1:{web.port}")
            for ip in get_lan_ips():
                print(f"  手机扫码/访问 : http://{ip}:{web.port}")
            print("  提示: 手机横屏推动左/右摇杆即可实时操控 3D 鸭子；点「模拟摔倒」测试自动爬起！")
            print("        点「Y 头部」切换到站姿动头（偏航 ±2.5 rad），再点一次回到行走")
            print("        点「🔊 B 音效」随机播放魔性鸭叫（可在「天线·透视」切手机/电脑/双端响）")
            print("=" * 64, flush=True)
            if args.web_open:
                import webbrowser
                webbrowser.open(f"http://127.0.0.1:{web.port}")

            pc_sounds: dict = {}
            try:
                import pygame
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                for sdir in web.sound_dirs:
                    for wav in sorted(sdir.glob("*.wav")):
                        if wav.name not in pc_sounds:
                            pc_sounds[wav.name] = pygame.mixer.Sound(str(wav))
                print(f"[Audio] PC 端已就绪，预加载 {len(pc_sounds)} 条音效", flush=True)
            except Exception as exc:
                print(f"[Audio] PC 端音频未启用（不影响手机端发声）: {exc}", flush=True)

            def _play_pc_clip(name: str) -> None:
                snd = pc_sounds.get(name)
                if snd is not None:
                    try:
                        snd.play()
                    except Exception:
                        pass
        else:
            def _play_pc_clip(name: str) -> None:
                del name

        if args.supine_start:
            ctrl.reset_prone(pitch_deg=-90.0, roll_deg=0.0, tuck=0.5)
        elif args.prone_start or args.standup_only:
            ctrl.reset_prone()
        print("MuJoCo Viewer 已启动！提示：按住 Ctrl + 鼠标右键拖动鸭子可施加强力推倒，松手看它自动爬起！")
        prev_sim_state = ctrl.state
        last_fall_sfx_t = -10.0
        last_stand_sfx_t = -10.0
        try:
            with mujoco.viewer.launch_passive(ctrl.model, ctrl.data) as v:
                while v.is_running():
                    t0 = time.time()
                    if web is not None:
                        cmds, btns, _, _ = web.get_last_command()
                        actions = web.pop_pending_actions()
                        if btns.A.triggered:
                            paused = not paused
                            print(f"[Web] E-STOP / 暂停 -> {paused}", flush=True)
                        if "sim_fall" in actions:
                            paused = False
                            ctrl.data.qvel[0] += 1.25
                            ctrl.data.qvel[1] += 0.25
                            ctrl.data.qvel[4] += 4.5
                            if t0 - last_fall_sfx_t > 1.8:
                                last_fall_sfx_t = t0
                                web.trigger_action_sound("fall")
                            print("[Web] 触发推倒测试冲量！", flush=True)
                        if "sim_stand" in actions:
                            paused = False
                            ctrl.reset_standing()
                            print("[Web] 重置站立姿态", flush=True)
                        if not paused:
                            ctrl.step(
                                vx=float(cmds[0]),
                                vy=float(cmds[1]),
                                wz=float(cmds[2]),
                                standup_only=args.standup_only,
                                head_cmd=(cmds[3:7].astype(np.float64) if web.head_control_mode else None),
                            )
                            if prev_sim_state == "WALK" and ctrl.state in ("STANDUP", "FLIP"):
                                if t0 - last_fall_sfx_t > 1.8:
                                    last_fall_sfx_t = t0
                                    web.trigger_action_sound("fall")
                            elif prev_sim_state in ("STANDUP", "FLIP") and ctrl.state == "WALK":
                                if t0 - last_stand_sfx_t > 1.5:
                                    last_stand_sfx_t = t0
                                    web.trigger_action_sound("standup")
                            prev_sim_state = ctrl.state
                        for wav_name in web.pop_pending_pc_sounds():
                            _play_pc_clip(wav_name)
                        w, x, y, zq = ctrl.data.qpos[3:7]
                        roll_deg = float(np.degrees(np.arctan2(2.0 * (w * x + y * zq), 1.0 - 2.0 * (x * x + y * y))))
                        pitch_deg = float(np.degrees(np.arcsin(np.clip(2.0 * (w * y - zq * x), -1.0, 1.0))))
                        u = float(ctrl.data.sensordata[ctrl.up_adr + 2])
                        web.update_telemetry(
                            state="STANDUP" if ctrl.state == "FLIP" else ctrl.state,
                            paused=paused,
                            z=round(float(ctrl.data.qpos[2]), 3),
                            u=round(u, 3),
                            pitch_deg=round(pitch_deg, 1),
                            roll_deg=round(roll_deg, 1),
                            vx_cmd=round(float(cmds[0]), 3),
                            vy_cmd=round(float(cmds[1]), 3),
                            wz_cmd=round(float(cmds[2]), 3),
                        )
                    else:
                        ctrl.step(vx=args.vx, vy=args.vy, wz=args.wz, standup_only=args.standup_only)
                    v.sync()
                    time.sleep(max(0.0, 0.02 - (time.time() - t0)))
        finally:
            if web is not None:
                web.stop()
        os._exit(0)  # Avoid WSLg X11 atexit hang when closing viewer window


if __name__ == "__main__":
    main()
