# -*- coding: utf-8 -*-
"""1:1 Hardware Digital Twin Simulation Test for Locked-In Open Duck Mini V2 BOM.

Selected Hardware Stack Modeled Simultaneously:
  - Brain: Raspberry Pi Zero 2W (50 Hz loop, 1-tick 20 ms pipeline latency)
  - Bus: Waveshare Bus Servo Adapter (A) CH343 1 Mbps half-duplex UART (1.5% packet drop hold)
  - Servos: 14x Feetech STS3215 (7.4V, 1:345, firmware P=25 D=0 => kp=13.37 N*m/rad, R=2.5 Ohm,
            Kt=1.0912 N*m/A, 12-bit 4096-step encoder quantization, +-4% kp spread, +-1.0 deg wizard residual)
  - IMU: GY-BNO055 (400 kHz I2C, IMUPLUS 6-axis magnet-free mode, 8 ms fusion low-pass lag,
         gyro noise/bias, 0.5% I2C frame reuse, +-0.8 deg 3-pose wizard residual)
  - Power: 2S Sony VTC6 18650 (3000 mAh, 30A) + 30A Cont / 60A Pulse BMS + 5V/4A Wide-Input Buck-Boost (3.0-15V)
           (R_pack = 65 mOhm closed-loop 2 ms bus voltage sag V_bus = V_oc - I_tot * R_pack,
            real-time stall torque scaling tau_max(t) = 3.23 * V_bus(t) / 7.4V, I_avionics = 0.38 A)
  - Audio & Harness Mass: MAX98357A + 28mm 4Ohm 3W speaker (+18g in head_assembly) + UBEC/XT30 (+12g in trunk)
  - Structure: PLA 15% shell (mu=0.40) + TPU 95A 40% sole on Tile (0.50) / Wood (0.80) / Foam (1.25)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sim_standup_and_walk import DualPolicyDuckController  # noqa: E402

TICK_RAD = 2.0 * math.pi / 4096.0       # STS3215 12-bit magnetic encoder step (0.0879 deg)
VEL_STEP = 50.0 * TICK_RAD              # STS3215 velocity register step (~0.0767 rad/s)
R_MOTOR = 2.5                           # STS3215 winding resistance (Ohm) from feetech_identification.md
V_NOM = 7.4                             # Nominal 2S voltage (V)
TAU_NOM = 3.23                          # Nominal 7.4V stall torque (N*m)
K_T = TAU_NOM / (V_NOM / R_MOTOR)       # Motor torque constant = 1.0912 N*m/A
R_PACK = 0.065                          # 2x Sony VTC6 (36mOhm) + 30A BMS (15mOhm) + XT30/18AWG (14mOhm)
I_AVIONICS = 0.38                       # Pi Zero 2W + BNO055 + MAX98357A idle draw reflected to 2S bus (A)
USABLE_CAP_AH = 2.55                    # 85% usable capacity of 3000 mAh Sony VTC6 2S pack


def _rot_rp(roll_deg: float, pitch_deg: float) -> np.ndarray:
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    return ry @ rx


def _quantize(val: np.ndarray, step: float) -> np.ndarray:
    return np.round(val / step) * step


class SelectedHardwareTwin:
    """1:1 Digital Twin wrapping DualPolicyDuckController with exact electrical/bus/sensor physics."""

    def __init__(self, v_oc: float = 7.4, floor_mu: float = 0.80, seed: int = 20261225):
        self.rng = np.random.default_rng(seed)
        self.v_oc = float(v_oc)
        self.ctrl = DualPolicyDuckController(delay_ticks=1, heading_hold=True)
        self.ctrl.qd_ema_alpha = 0.70  # Matches deploy/pi_run_duck.py hardware EMA filter
        self.m, self.d = self.ctrl.model, self.ctrl.data

        # 1. Inject real add-on masses: MAX98357A + 28mm 3W speaker (+18g head), UBEC + XT30 (+12g trunk)
        head_id = self.d.body("head_assembly").id
        trunk_id = self.d.body("trunk_assembly").id
        m_head0 = float(self.m.body_mass[head_id])
        m_trunk0 = float(self.m.body_mass[trunk_id])
        self.m.body_mass[head_id] = m_head0 + 0.018
        self.m.body_inertia[head_id] *= (m_head0 + 0.018) / m_head0
        self.m.body_ipos[head_id] += np.array([0.004, 0.0, -0.002])
        self.m.body_mass[trunk_id] = m_trunk0 + 0.012
        self.m.body_inertia[trunk_id] *= (m_trunk0 + 0.012) / m_trunk0
        self.m.body_ipos[trunk_id] += np.array([-0.003, 0.002, -0.002])
        mujoco.mj_setConst(self.m, self.d)
        self.total_mass_kg = float(np.sum(self.m.body_mass))

        # 2. STS3215 part-to-part tolerance (+-4% kp, +-3% stall torque) & post-wizard +-1.0 deg offset
        self.kp_scale = self.rng.uniform(0.96, 1.04, size=self.ctrl.nu)
        self.tau_tol = self.rng.uniform(0.97, 1.03, size=self.ctrl.nu)
        for k in range(self.ctrl.nu):
            kp = 13.37 * float(self.kp_scale[k])
            self.m.actuator_gainprm[k, 0] = kp
            self.m.actuator_biasprm[k, 1] = -kp
        self.enc_bias = self.rng.uniform(-math.radians(1.0), math.radians(1.0), size=self.ctrl.nu)

        # 3. GY-BNO055 post-wizard mounting residual (+-0.8 deg) + warm gyro bias + 8ms fusion filter
        self.imu_rot = _rot_rp(float(self.rng.uniform(-0.8, 0.8)), float(self.rng.uniform(-0.8, 0.8)))
        self.gyro_bias = self.rng.uniform(-0.008, 0.008, size=3)
        self.yaw_drift = 0.0
        self.pg_filt = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        self.lf_site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self.rf_site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self.set_floor_friction(floor_mu)
        self.reset_telemetry()

    def set_floor_friction(self, mu: float) -> None:
        for g in range(self.m.ngeom):
            gname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if "foot_bottom" in gname:
                self.m.geom_friction[g, 0] = float(mu)

    def reset_telemetry(self) -> None:
        self.i_log: list[float] = []
        self.i_phase_log: list[float] = []
        self.v_log: list[float] = []
        self.prev_q_12bit = _quantize(self.d.qpos[self.ctrl.act_qpos] + self.enc_bias, TICK_RAD)
        self.last_q_bus = self.prev_q_12bit.copy()
        self.last_qd_bus = np.zeros(self.ctrl.nu)
        self.last_gyro = np.zeros(3, dtype=np.float32)
        self.last_pg = self.ctrl._projected_gravity().copy()
        self.pg_filt = self.ctrl._projected_gravity().astype(np.float64)
        self.last_ctrl_applied = self.d.ctrl[:].copy()
        self.yaw_drift = 0.0
        self.v_bus_curr = self.v_oc

    def reset_standing(self) -> None:
        self.ctrl.reset_standing()
        self.reset_telemetry()

    def reset_supine(self, pitch_deg: float = -92.0, roll_deg: float = 6.0, tuck: float = 0.55) -> None:
        self.ctrl.reset_prone(pitch_deg=pitch_deg, roll_deg=roll_deg, tuck=tuck)
        self.reset_telemetry()

    def body_rp_deg(self) -> tuple[float, float]:
        w, x, y, z = self.d.qpos[3:7]
        roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
        return roll, pitch

    def body_yaw_rad(self) -> float:
        w, x, y, z = self.d.qpos[3:7]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def step(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        head_cmd: Optional[np.ndarray] = None,
    ) -> str:
        # A. Read GY-BNO055 (400kHz I2C, 8ms LP-filtered gravity, 0.5% I2C clock-stretch frame hold)
        if self.rng.random() < 0.005:
            gyro_m, pg_m = self.last_gyro.copy(), self.last_pg.copy()
        else:
            gyro_true = self.d.sensordata[self.ctrl.gyro_adr : self.ctrl.gyro_adr + 3].astype(np.float64)
            gyro_m = (
                self.imu_rot @ gyro_true + self.gyro_bias + self.rng.normal(0.0, 0.012, 3)
            ).astype(np.float32)
            pg_raw = self.imu_rot @ self.pg_filt + self.rng.normal(0.0, 0.008, 3)
            pg_m = (pg_raw / max(float(np.linalg.norm(pg_raw)), 1e-6)).astype(np.float32)
            self.last_gyro, self.last_pg = gyro_m.copy(), pg_m.copy()

        self.yaw_drift += float(self.rng.normal(0.0, 0.003 * 0.02))
        yaw_6axis = self.body_yaw_rad() + self.yaw_drift

        # B. Read 14x STS3215 over Waveshare 1 Mbps UART (12-bit pos & firmware delta-tick vel, 1.5% drop)
        q_12bit_true = _quantize(self.d.qpos[self.ctrl.act_qpos] + self.enc_bias, TICK_RAD)
        qd_fw_true = _quantize((q_12bit_true - self.prev_q_12bit) / 0.02, VEL_STEP)
        self.prev_q_12bit = q_12bit_true.copy()

        if self.rng.random() < 0.015:
            q_m = self.last_q_bus.astype(np.float32)
            qd_m = self.last_qd_bus.astype(np.float32)
        else:
            q_m = q_12bit_true.astype(np.float32)
            qd_m = qd_fw_true.astype(np.float32)
            self.last_q_bus, self.last_qd_bus = q_m.copy(), qd_m.copy()

        # C. Pi Zero 2W 50 Hz ONNX DualPolicyCore inference
        tgt, state = self.ctrl.compute_target(
            gyro=gyro_m,
            pg=pg_m,
            q=q_m,
            qd=qd_m,
            vx=vx,
            vy=vy,
            wz=wz,
            head_cmd=head_cmd,
            yaw_meas=yaw_6axis,
        )

        # D. Write 12-bit goal position back over 1 Mbps UART (1.5% TX drop -> servo holds previous goal)
        if self.rng.random() >= 0.015:
            q_goal_reg = _quantize(tgt + self.enc_bias, TICK_RAD)
            self.last_ctrl_applied = q_goal_reg - self.enc_bias
        self.d.ctrl[:] = self.last_ctrl_applied

        # E. 10x 2 ms physics substeps with exact STS3215 H-bridge PWM + back-EMF 2S battery bus model
        alpha_imu = 0.002 / (0.008 + 0.002)  # 8 ms BNO055 fusion time constant
        for _ in range(self.ctrl.decimation):
            tau_pwm = self.d.actuator_force[: self.ctrl.nu]
            qd_true = self.d.qvel[self.ctrl.act_qvel]
            tau_ceil = np.maximum(self.m.actuator_forcerange[: self.ctrl.nu, 1], 1e-3)
            # Firmware PWM duty cycle lambda in [-1, 1]; back-EMF K_e * qd_true is in XML joint damping
            lam = np.clip(tau_pwm / tau_ceil, -1.0, 1.0)
            v_term = lam * self.v_bus_curr
            i_winding = np.clip((v_term - K_T * qd_true) / R_MOTOR, -3.2, 3.2)
            i_bus_servos = float(np.sum(np.maximum(0.0, lam * i_winding))) + 14 * 0.015
            i_tot = i_bus_servos + I_AVIONICS
            v_bus = max(4.5, self.v_oc - i_tot * R_PACK)
            self.v_bus_curr = v_bus
            self.i_log.append(i_tot)
            self.i_phase_log.append(float(np.sum(np.abs(i_winding))))
            self.v_log.append(v_bus)

            v_ratio = v_bus / V_NOM
            for k in range(self.ctrl.nu):
                t_lim = TAU_NOM * v_ratio * float(self.tau_tol[k])
                self.m.actuator_forcerange[k] = [-t_lim, t_lim]

            mujoco.mj_step(self.m, self.d)
            pg_true = self.ctrl._projected_gravity().astype(np.float64)
            self.pg_filt = (1.0 - alpha_imu) * self.pg_filt + alpha_imu * pg_true

        return state


def run_all_tests() -> None:
    base_twin = SelectedHardwareTwin(v_oc=7.4, floor_mu=0.80)
    print("=" * 78)
    print("  OPEN DUCK MINI V2 · 1:1 SELECTED HARDWARE DIGITAL TWIN VERIFICATION")
    print(f"  Total Assembled Twin Mass: {base_twin.total_mass_kg:.3f} kg (incl. Pi Zero 2W + VTC6x2 + Speaker + UBEC)")
    print("=" * 78)

    all_pass = True

    # ---------------- STAGE 1: 3-Voltage Supine FLIP -> v12d_l4 STANDUP ----------------
    print("\n[Stage 1] 2S VTC6 + 30A BMS Power & Supine-to-Standup Test (Wood Floor mu=0.80)")
    for label, voc in [("Full 8.20V", 8.20), ("Nominal 7.40V", 7.40), ("Low-Batt 6.90V", 6.90)]:
        tw = SelectedHardwareTwin(v_oc=voc, floor_mu=0.80, seed=202601 + int(voc * 100))
        tw.reset_supine(pitch_deg=-92.0, roll_deg=7.0, tuck=0.55)
        stood_s = None
        for t in range(350):
            st = tw.step(0.0, 0.0, 0.0)
            if st == "WALK" and stood_s is None:
                stood_s = (t + 1) * 0.02
                break
        i_2ms_pk = max(tw.i_log)
        # 20 ms (10-substep) sliding-window peak current relevant to 30A continuous BMS thermal/MOS rating
        i_arr = np.asarray(tw.i_log)
        i_20ms_pk = float(np.max(np.convolve(i_arr, np.ones(10) / 10.0, mode="valid")))
        i_avg = float(np.mean(i_arr))
        v_min = min(tw.v_log)
        # 30A BMS continuous (<30A @20ms) & 60A hardware short-trip (<60A @2ms); 5V Buck-Boost min input 3.5V
        ok = (stood_s is not None) and (i_20ms_pk < 30.0) and (i_2ms_pk < 60.0) and (v_min > 3.50)
        all_pass = all_pass and ok
        stood_lbl = f"{stood_s:.2f}s" if stood_s is not None else "NONE"
        ubec_note = "BuckUBEC OK" if v_min >= 5.55 else "NEED Buck-Boost!"
        print(
            f"  {label:14s} | Stood={stood_lbl:6s} | I_20ms={i_20ms_pk:5.2f}A (2ms_pk={i_2ms_pk:5.2f}A) "
            f"| V_min={v_min:4.2f}V ({ubec_note}) | I_avg={i_avg:4.2f}A | {'PASS' if ok else 'FAIL'}"
        )

    # ---------------- STAGE 2: Zero-Jitter Stand & Sound-Action Head Pose ----------------
    print("\n[Stage 2] 12-Bit Quantized Standing Stability & Scripted 3-Axis Head Control (7.40V)")
    tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=202602)
    tw.reset_standing()
    for _ in range(50):
        tw.step(0.0, 0.0, 0.0)
    tw.reset_telemetry()
    xy_samples, dacts = [], []
    prev_a = tw.ctrl.last_act.copy()
    for _ in range(150):  # 3.0 s still stand
        tw.step(0.0, 0.0, 0.0)
        xy_samples.append(tw.d.qpos[:3].copy())
        dacts.append(float(np.sqrt(np.mean((tw.ctrl.last_act - prev_a) ** 2))))
        prev_a = tw.ctrl.last_act.copy()
    xy_arr = np.asarray(xy_samples)
    jitter_mm = float(np.max(np.ptp(xy_arr[-100:], axis=0)) * 1000.0)
    dact_rms = float(np.mean(dacts[-100:]))
    head_q_deg = np.degrees(tw.d.qpos[tw.ctrl.act_qpos][5:9])
    i_stand = float(np.mean(tw.i_log))
    stand_min = (USABLE_CAP_AH / i_stand) * 60.0

    # Scripted head look + return (mimicking quack / emote linkage while standing)
    head_falls = 0
    max_rp_head = 0.0
    for _ in range(90):
        st = tw.step(0.0, 0.0, 0.0, head_cmd=np.array([0.22, -0.25, 0.60, 0.22]))
        if st != "WALK":
            head_falls += 1
        r, p = tw.body_rp_deg()
        max_rp_head = max(max_rp_head, abs(r), abs(p))
    peak_yaw_deg = float(math.degrees(tw.d.qpos[tw.ctrl.act_qpos[7]]))
    for _ in range(90):
        st = tw.step(0.0, 0.0, 0.0, head_cmd=None)
        if st != "WALK":
            head_falls += 1
    ret_yaw_deg = float(math.degrees(tw.d.qpos[tw.ctrl.act_qpos[7]]))
    ok_s2 = (jitter_mm < 3.0) and (head_falls == 0) and (abs(peak_yaw_deg) > 28.0) and (abs(ret_yaw_deg) < 5.5)
    all_pass = all_pass and ok_s2
    print(
        f"  Still Stand 3s | Trunk p2p jitter={jitter_mm:.2f} mm | dAct={dact_rms:.4f} | HeadDeg={np.round(head_q_deg, 1).tolist()}"
    )
    print(
        f"  Stand Power    | I_stand={i_stand:.2f}A (~{i_stand*7.4:.1f}W) | Est. Standby Runtime={stand_min:.0f} min"
    )
    print(
        f"  3-Axis Head    | PeakYaw={peak_yaw_deg:+.1f} deg -> Return={ret_yaw_deg:+.1f} deg | MaxTilt={max_rp_head:.1f} deg | Falls={head_falls} | {'PASS' if ok_s2 else 'FAIL'}"
    )

    # ---------------- STAGE 3: Omnidirectional Walk, Foot Clearance & Stop-to-Reverse ----------------
    print("\n[Stage 3] Omnidirectional Gait, Foot Clearance & Stop-to-Reverse (7.40V, Wood mu=0.80)")
    # 3a. Steady forward +0.25 m/s
    tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=202603)
    tw.reset_standing()
    for _ in range(50):
        tw.step(0.25, 0.0, 0.0)
    tw.reset_telemetry()
    x0 = float(tw.d.qpos[0])
    lf_z, rf_z, l_rolls, r_rolls = [], [], [], []
    falls_fwd = 0
    for _ in range(200):  # 4.0 s
        if tw.step(0.25, 0.0, 0.0) != "WALK":
            falls_fwd += 1
        lf_z.append(float(tw.d.site_xpos[tw.lf_site, 2]))
        rf_z.append(float(tw.d.site_xpos[tw.rf_site, 2]))
        q_now = tw.d.qpos[tw.ctrl.act_qpos]
        l_rolls.append(math.degrees(float(q_now[1])))
        r_rolls.append(math.degrees(float(q_now[10])))
    v_fwd = (float(tw.d.qpos[0]) - x0) / 4.0
    clr_l = (max(lf_z) - min(lf_z)) * 1000.0
    clr_r = (max(rf_z) - min(rf_z)) * 1000.0
    i_walk = float(np.mean(tw.i_log))
    walk_min = (USABLE_CAP_AH / i_walk) * 60.0
    ok_fwd = (falls_fwd == 0) and (v_fwd > 0.19) and (min(clr_l, clr_r) > 20.0)
    all_pass = all_pass and ok_fwd
    print(
        f"  Fwd +0.25 m/s  | v_act={v_fwd:+.3f} m/s | FootLift L/R={clr_l:.1f}/{clr_r:.1f} mm "
        f"| HipRoll L/R={np.mean(l_rolls):+.1f}/{np.mean(r_rolls):+.1f} deg | I_walk={i_walk:.2f}A (~{walk_min:.0f} min) | {'PASS' if ok_fwd else 'FAIL'}"
    )

    # 3b. Stop -> Fast Reverse (-0.20), Stop -> Slow Reverse (-0.1125), Strafe Left/Right (+-0.16)
    for name, (vx, vy), min_disp in [
        ("Stop->FastBack (-0.20)", (-0.20, 0.0), 0.50),
        ("Stop->SlowBack (-0.11)", (-0.1125, 0.0), 0.20),
        ("Strafe Left    (+0.16)", (0.0, 0.16), 0.42),
        ("Strafe Right   (-0.16)", (0.0, -0.16), 0.42),
    ]:
        tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=202610 + int((vx + vy) * 100))
        tw.reset_standing()
        for _ in range(80):
            tw.step(0.15, 0.0, 0.0)
        for _ in range(80):
            tw.step(0.0, 0.0, 0.0)
        p0 = tw.d.qpos[:2].copy()
        fl = 0
        for _ in range(200):
            if tw.step(vx, vy, 0.0) != "WALK":
                fl += 1
        dp = tw.d.qpos[:2] - p0
        axis_d = float(dp[0] if vx != 0 else dp[1])
        sign_ok = (axis_d * (vx if vx != 0 else vy)) > 0 and abs(axis_d) >= min_disp and fl == 0
        all_pass = all_pass and sign_ok
        print(f"  {name:22s} | 4s disp=({dp[0]:+.3f}m, {dp[1]:+.3f}m) | v_act={axis_d/4.0:+.3f} m/s | Falls={fl} | {'PASS' if sign_ok else 'FAIL'}")

    # ---------------- STAGE 4: Plan A Closed-Loop Slow Turn & Fast Spin ----------------
    print("\n[Stage 4] Plan A Slow Turn & Fast Spin Tracking under GY-BNO055 6-Axis Drift")
    for wz_cmd in [0.10, -0.10, 0.80, -0.80]:
        tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=202630 + int(wz_cmd * 100))
        tw.reset_standing()
        for _ in range(40):
            tw.step(0.0, 0.0, wz_cmd)
        yaw_acc = 0.0
        prev_y = tw.body_yaw_rad()
        fl = 0
        for _ in range(200):  # 4.0 s
            if tw.step(0.0, 0.0, wz_cmd) != "WALK":
                fl += 1
            y = tw.body_yaw_rad()
            dy = (y - prev_y + math.pi) % (2.0 * math.pi) - math.pi
            yaw_acc += dy
            prev_y = y
        wz_act = yaw_acc / 4.0
        ratio = wz_act / wz_cmd
        ok_t = (fl == 0) and (0.72 <= ratio <= 1.25)
        all_pass = all_pass and ok_t
        print(f"  Turn wz={wz_cmd:+.2f} rad/s | wz_actual={wz_act:+.3f} rad/s ({ratio*100:5.1f}%) | Falls={fl} | {'PASS' if ok_t else 'FAIL'}")

    # ---------------- STAGE 5: 3 Household Surfaces Full Mission ----------------
    print("\n[Stage 5] Multi-Surface Full Mission (Supine FLIP -> Standup -> Fwd -> Rev -> Strafe)")
    for sname, mu in [("Polished Tile (mu=0.50)", 0.50), ("Wood Floor    (mu=0.80)", 0.80), ("EVA Foam Mat  (mu=1.25)", 1.25)]:
        tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=mu, seed=202650 + int(mu * 100))
        tw.reset_supine(pitch_deg=-90.0, roll_deg=-8.0, tuck=0.60)
        stood_t = None
        walk_falls = 0
        p_s = p_f = p_b = p_e = np.zeros(2)
        yaw_ref = 0.0
        for t in range(950):
            if stood_t is None:
                vx, vy = 0.0, 0.0
            else:
                dt_w = t - stood_t
                if dt_w < 60:
                    vx, vy = 0.0, 0.0
                elif dt_w < 180:
                    vx, vy = 0.22, 0.0
                elif dt_w < 290:
                    vx, vy = -0.18, 0.0
                elif dt_w < 380:
                    vx, vy = 0.0, 0.15
                else:
                    break
            prev_st = tw.ctrl.state
            st = tw.step(vx, vy, 0.0)
            if stood_t is None and st == "WALK":
                stood_t = t
            elif stood_t is not None:
                if prev_st == "WALK" and st != "WALK":
                    walk_falls += 1
                dt_w = t - stood_t
                if dt_w == 60:
                    p_s = tw.d.qpos[:2].copy()
                    yaw_ref = tw.body_yaw_rad()
                elif dt_w == 179:
                    p_f = tw.d.qpos[:2].copy()
                elif dt_w == 289:
                    p_b = tw.d.qpos[:2].copy()
                elif dt_w == 379:
                    p_e = tw.d.qpos[:2].copy()
        hx, hy = math.cos(yaw_ref), math.sin(yaw_ref)
        fwd_d = float((p_f[0] - p_s[0]) * hx + (p_f[1] - p_s[1]) * hy)
        rev_d = float((p_b[0] - p_f[0]) * hx + (p_b[1] - p_f[1]) * hy)
        lat_d = float(-(p_e[0] - p_b[0]) * hy + (p_e[1] - p_b[1]) * hx)
        ok_m = (stood_t is not None) and (walk_falls == 0) and (fwd_d > 0.30) and (rev_d < -0.20) and (lat_d > 0.12)
        all_pass = all_pass and ok_m
        st_lbl = f"{stood_t * 0.02:.2f}s" if stood_t is not None else "NONE"
        print(
            f"  {sname:23s} | Stood={st_lbl:5s} | Fwd={fwd_d:+.2f}m Rev={rev_d:+.2f}m Lat={lat_d:+.2f}m "
            f"| WalkFalls={walk_falls} | {'PASS' if ok_m else 'FAIL'}"
        )

    # ---------------- STAGE 6: Mid-Walk Violent Shove -> Autonomous Recovery ----------------
    print("\n[Stage 6] Mid-Walk Violent Shove -> Autonomous Fall Detection -> Standup -> Resume Walk")
    tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=202660)
    tw.reset_standing()
    detected_fall = False
    recovered_walk = False
    p_at_rec = None
    yaw_rec = 0.0
    t_rec = 0.0
    for t in range(600):
        if t == 100:
            tw.d.qvel[0] -= 1.20
            tw.d.qvel[1] += 0.95
            tw.d.qvel[3] += 3.8
            tw.d.qvel[4] -= 4.6
        st = tw.step(0.18, 0.0, 0.0)
        if t > 100 and st in ("STANDUP", "FLIP"):
            detected_fall = True
        if detected_fall and st == "WALK" and not recovered_walk:
            recovered_walk = True
            t_rec = (t - 100) * 0.02
            p_at_rec = tw.d.qpos[:2].copy()
            yaw_rec = tw.body_yaw_rad()
    if p_at_rec is not None:
        dp = tw.d.qpos[:2] - p_at_rec
        post_rec_walk = float(dp[0] * math.cos(yaw_rec) + dp[1] * math.sin(yaw_rec))
    else:
        post_rec_walk = 0.0
    ok_s6 = detected_fall and recovered_walk and (post_rec_walk > 0.25)
    all_pass = all_pass and ok_s6
    print(
        f"  Violent Shove  | Detected={detected_fall} | Recovered={recovered_walk} (in {t_rec:.2f}s) "
        f"| Post-Recovery Fwd={post_rec_walk:+.2f}m | {'PASS' if ok_s6 else 'FAIL'}"
    )

    print("\n" + "=" * 78)
    print(f"  OVERALL SELECTED HARDWARE TWIN VERDICT: {'ALL 6 STAGES PASSED (100%)' if all_pass else 'CHECK WARNINGS'}")
    print("=" * 78)
    if not all_pass:
        sys.exit(1)


def _update_3d_hud(viewer, pos_xyz: np.ndarray, label_ascii: str, v_bus: float, highlight_red: bool = False) -> None:
    """Render a floating 3D telemetry badge & voltage-colored indicator orb above the duck."""
    try:
        scn = viewer.user_scn
        scn.ngeom = 0
        if highlight_red or v_bus < 5.50:
            rgba = np.array([0.96, 0.25, 0.37, 0.92], dtype=np.float32)  # Red: <5.5V Buck-Boost zone / shove
        elif v_bus < 6.30:
            rgba = np.array([0.98, 0.72, 0.15, 0.90], dtype=np.float32)  # Amber: transient load sag
        else:
            rgba = np.array([0.20, 0.83, 0.60, 0.88], dtype=np.float32)  # Emerald: nominal bus
        g = scn.geoms[0]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.014, 0.0, 0.0], dtype=np.float64),
            np.array([pos_xyz[0], pos_xyz[1], pos_xyz[2] + 0.24], dtype=np.float64),
            np.eye(3, dtype=np.float64).flatten(),
            rgba,
        )
        g.label = label_ascii[:98]
        scn.ngeom = 1
    except Exception:
        pass


def run_visual_showcase(loop_forever: bool = True, max_ticks: int = 0) -> None:
    """Interactive 3D MuJoCo live tour of all 6 selected-hardware digital twin test stages."""
    tw = SelectedHardwareTwin(v_oc=7.40, floor_mu=0.80, seed=20261225)
    print("=" * 78)
    print("  🎬 OPEN DUCK MINI V2 · 选定硬件 1:1 数字孪生 3D 实时演播已启动")
    print(f"  整机孪生质量: {tw.total_mass_kg:.3f} kg | 14x STS3215(P=25, 12-bit) | 2S VTC6(65mΩ) | GY-BNO055")
    print("  操作提示: 鼠标左键旋转视角 · 滚轮缩放 · 右键平移 · Ctrl+右键拖拽鸭子可随时人为推倒测试")
    print("           头顶悬浮球颜色: 🟢母线正常(>=6.3V) · 🟡大电流压降 · 🔴跌破5.5V(需自动升降压)/受外力冲击")
    print("=" * 78)

    stages = [
        ("S1/6 LowBatt 6.9V Flip", "【关卡 1/6】低电量 6.90V 仰卧翻身起立（观察母线瞬跌至 ~5.2V 自动升降压护航）", 330),
        ("S2/6 12bit Stand+Head", "【关卡 2/6】12-bit 编码器零抖正头静立 (0.74mm) + 站姿三轴大角度扭头联动", 230),
        ("S3/6 Omni Walk+Rev", "【关卡 3/6】30mm 高抬腿直行 -> 急停快退 -> 极慢倒退(-0.11) -> 左右横移", 540),
        ("S4/6 PlanA Slow/Fast Turn", "【关卡 4/6】GY-BNO055 六轴抗磁：方案 A 极慢微转(±0.10) 与原地快转(±0.80)", 320),
        ("S5/6 Slick Tile mu=0.50", "【关卡 5/6】抛光滑瓷砖 (mu=0.50)：仰卧翻身起立 + 低摩擦稳步直行与倒退", 380),
        ("S6/6 Violent Shove Rescue", "【关卡 6/6】行进中突遭斜向暴力猛推摔倒 -> 自主检测 -> 3秒翻身起立恢复行走", 320),
    ]

    global_ticks = 0
    with mujoco.viewer.launch_passive(tw.m, tw.d) as v:
        v.cam.distance = 0.92
        v.cam.elevation = -18.0
        v.cam.azimuth = 132.0
        round_idx = 0
        while v.is_running():
            round_idx += 1
            for s_idx, (hud_tag, cn_title, n_ticks) in enumerate(stages):
                if not v.is_running():
                    break
                # Stage setup
                if s_idx == 0:
                    tw.v_oc = 6.90
                    tw.set_floor_friction(0.80)
                    tw.reset_supine(pitch_deg=-92.0, roll_deg=7.0, tuck=0.55)
                elif s_idx == 1:
                    tw.v_oc = 7.40
                    tw.set_floor_friction(0.80)
                    tw.reset_standing()
                elif s_idx in (2, 3):
                    tw.v_oc = 7.40
                    tw.set_floor_friction(0.80)
                    if tw.ctrl.state != "WALK":
                        tw.reset_standing()
                    else:
                        tw.reset_telemetry()
                elif s_idx == 4:
                    tw.v_oc = 7.40
                    tw.set_floor_friction(0.50)
                    tw.reset_supine(pitch_deg=-90.0, roll_deg=-8.0, tuck=0.60)
                elif s_idx == 5:
                    tw.v_oc = 7.40
                    tw.set_floor_friction(0.80)
                    tw.reset_standing()

                print(f"\n>>> (第 {round_idx} 轮) {cn_title}", flush=True)
                v_stage_min = 99.0
                i_stage_pk = 0.0

                for t in range(n_ticks):
                    if not v.is_running():
                        break
                    t0 = time.perf_counter()
                    vx = vy = wz = 0.0
                    head_cmd = None
                    shove_flash = False

                    if s_idx == 0:
                        sub = "6.9V Supine->Stand"
                    elif s_idx == 1:
                        if t < 70:
                            sub = "Still Stand"
                        elif t < 155:
                            head_cmd = np.array([0.22, -0.25, 0.60, 0.22])
                            sub = "3-Axis Head Look"
                        else:
                            head_cmd = None
                            sub = "Head Center"
                    elif s_idx == 2:
                        if t < 150:
                            vx, sub = 0.25, "Fwd +0.25"
                        elif t < 200:
                            vx, sub = 0.0, "Hard Stop"
                        elif t < 310:
                            vx, sub = -0.20, "FastRev -0.20"
                        elif t < 390:
                            vx, sub = -0.1125, "SlowRev -0.11"
                        elif t < 465:
                            vy, sub = 0.16, "StrafeL +0.16"
                        else:
                            vy, sub = -0.16, "StrafeR -0.16"
                    elif s_idx == 3:
                        if t < 80:
                            wz, sub = 0.10, "SlowTurnL +0.10"
                        elif t < 160:
                            wz, sub = -0.10, "SlowTurnR -0.10"
                        elif t < 240:
                            wz, sub = 0.80, "FastSpinL +0.80"
                        else:
                            wz, sub = -0.80, "FastSpinR -0.80"
                    elif s_idx == 4:
                        if tw.ctrl.state == "WALK":
                            vx = 0.22 if t < 290 else -0.18
                            sub = "Tile Walk" if vx > 0 else "Tile Rev"
                        else:
                            sub = "Tile Flip/Stand"
                    elif s_idx == 5:
                        vx = 0.18
                        if t == 65:
                            tw.d.qvel[0] -= 1.20
                            tw.d.qvel[1] += 0.95
                            tw.d.qvel[3] += 3.8
                            tw.d.qvel[4] -= 4.6
                            print("  💥 [外力冲击] 已施加斜向猛推冲量！观察自主跌倒检测与翻身恢复...", flush=True)
                        shove_flash = 65 <= t <= 85
                        sub = "SHOVE!" if shove_flash else "Auto-Recover+Walk"

                    st = tw.step(vx=vx, vy=vy, wz=wz, head_cmd=head_cmd)
                    i_recent = tw.i_log[-10:]
                    v_recent = tw.v_log[-10:]
                    i_20ms = float(np.mean(i_recent))
                    v_2ms_min = float(np.min(v_recent))
                    v_stage_min = min(v_stage_min, v_2ms_min)
                    i_stage_pk = max(i_stage_pk, i_20ms)

                    # Smoothly pan camera XY lookat to keep the duck centered without fighting mouse orbit
                    v.cam.lookat[0] += 0.12 * (float(tw.d.qpos[0]) - float(v.cam.lookat[0]))
                    v.cam.lookat[1] += 0.12 * (float(tw.d.qpos[1]) - float(v.cam.lookat[1]))
                    v.cam.lookat[2] = 0.15

                    hud_str = f"[{hud_tag}] {sub} | {st} | V={v_2ms_min:.2f}V (min {v_stage_min:.2f}V) | I={i_20ms:.1f}A"
                    _update_3d_hud(v, tw.d.qpos[:3], hud_str, v_2ms_min, highlight_red=shove_flash)
                    v.sync()

                    if t % 25 == 0:
                        print(
                            f"  t={t*0.02:4.1f}s | {sub:17s} | 状态={st:7s} | 母线最低={v_2ms_min:4.2f}V "
                            f"(本关极值 {v_stage_min:4.2f}V) | 20ms电流={i_20ms:5.2f}A (峰值 {i_stage_pk:5.2f}A)",
                            flush=True,
                        )

                    global_ticks += 1
                    if max_ticks > 0 and global_ticks >= max_ticks:
                        return
                    elapsed = time.perf_counter() - t0
                    if elapsed < 0.02:
                        time.sleep(0.02 - elapsed)

            if not loop_forever:
                break
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser(description="1:1 Selected Hardware Digital Twin Test & 3D Visual Showcase")
    ap.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo live showcase of all 6 stages")
    ap.add_argument("--once", action="store_true", help="Exit after playing the 6 stages once in --viewer mode")
    args = ap.parse_args()
    if args.viewer:
        run_visual_showcase(loop_forever=not args.once)
    else:
        run_all_tests()


if __name__ == "__main__":
    main()
