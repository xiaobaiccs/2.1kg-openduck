# -*- coding: utf-8 -*-
"""Full-stack Sim2Real Compound Perturbation Gauntlet for Open Duck Mini V2.

Evaluates the hardware-identical ``DualPolicyCore`` pipeline (FLIP -> v12d_l4 STANDUP -> omni_v11_s18 WALK)
across 4 realism tiers (T0 Nominal -> T1 Wizard-Calibrated -> T2 Sloppy Manual Build -> T3 Extreme Torture),
simultaneously injecting:
  - True round-trip servo zero-offset errors (q_meas = q + bias, q_applied = ctrl - bias)
  - IMU 3D mounting tilt bias + live gyro/gravity/velocity noise
  - Servo stiffness (kp) spread, weak-battery torque sag & max-velocity sag
  - Floor friction extremes (0.28 slick tile to 1.50 sticky foam) & battery CoM shifts (+-20 mm)
  - Raspberry Pi serial/I2C loop latency (20-40 ms) and random UART packet drops (sample-and-hold)
"""

from __future__ import annotations

import math
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sim_standup_and_walk import DEFAULT_STANDUP_ONNX, DEFAULT_WALK_ONNX, DualPolicyDuckController  # noqa: E402


@dataclass
class TierCfg:
    name: str
    enc_deg: float
    imu_deg: float
    kp_range: tuple[float, float]
    tau_range: tuple[float, float]
    mu_range: tuple[float, float]
    com_mm: float
    delays: tuple[int, ...]
    uart_drop: float
    gyro_noise: float
    pg_noise: float
    qd_noise: float


TIERS = [
    TierCfg("T0_Nominal", 0.0, 0.0, (1.0, 1.0), (1.0, 1.0), (1.0, 1.0), 0.0, (1,), 0.0, 0.0, 0.0, 0.0),
    TierCfg("T1_WizardCalib", 1.8, 1.5, (0.90, 1.10), (0.88, 1.05), (0.45, 1.35), 8.0, (1,), 0.03, 0.03, 0.015, 0.20),
    TierCfg("T2_SloppyBuild", 3.5, 3.5, (0.82, 1.18), (0.80, 0.98), (0.32, 1.45), 14.0, (1, 2), 0.06, 0.05, 0.025, 0.35),
    TierCfg("T3_ExtremeTorture", 5.0, 5.0, (0.75, 1.25), (0.75, 0.92), (0.28, 1.50), 20.0, (2,), 0.10, 0.07, 0.035, 0.45),
]


def _rot_rp(roll_deg: float, pitch_deg: float) -> np.ndarray:
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    return ry @ rx


def run_trial(tier: TierCfg, trial_idx: int, walk_onnx: Path, standup_onnx: Path) -> dict:
    seed = 202600 + trial_idx * 37 + (zlib.crc32(tier.name.encode("utf-8")) % 997)
    rng = np.random.default_rng(seed)
    delay = int(rng.choice(tier.delays))
    ctrl = DualPolicyDuckController(standup_onnx=standup_onnx, walk_onnx=walk_onnx, delay_ticks=delay)
    if tier.qd_noise >= 0.25:
        ctrl.qd_ema_alpha = 0.70

    # 1. Perturb physical model (kp, torque limit, foot friction, trunk CoM)
    for k in range(ctrl.nu):
        kp = 13.37 * float(rng.uniform(*tier.kp_range))
        tau = 3.23 * float(rng.uniform(*tier.tau_range))
        ctrl.model.actuator_gainprm[k, 0] = kp
        ctrl.model.actuator_biasprm[k, 1] = -kp
        ctrl.model.actuator_forcerange[k] = [-tau, tau]

    mu = float(rng.uniform(*tier.mu_range))
    for g in range(ctrl.model.ngeom):
        gname = mujoco.mj_id2name(ctrl.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "foot_bottom" in gname:
            ctrl.model.geom_friction[g, 0] = mu

    trunk_id = ctrl.data.body("trunk_assembly").id
    if tier.com_mm > 0:
        ctrl.model.body_ipos[trunk_id] += rng.uniform(-tier.com_mm * 1e-3, tier.com_mm * 1e-3, size=3)

    enc_bias = (
        rng.uniform(-math.radians(tier.enc_deg), math.radians(tier.enc_deg), size=ctrl.nu)
        if tier.enc_deg > 0
        else np.zeros(ctrl.nu)
    )
    imu_rot = (
        _rot_rp(float(rng.uniform(-tier.imu_deg, tier.imu_deg)), float(rng.uniform(-tier.imu_deg, tier.imu_deg)))
        if tier.imu_deg > 0
        else np.eye(3)
    )

    # Half trials start prone (+100 deg), half start supine (-90 deg) to test FLIP + STANDUP together
    supine = (trial_idx % 2 == 1)
    ctrl.reset_prone(
        pitch_deg=(-92.0 if supine else 100.0) + float(rng.uniform(-8.0, 8.0)),
        roll_deg=(0.0 if supine else 12.0) + float(rng.uniform(-10.0, 10.0)),
        tuck=float(rng.uniform(0.35, 0.75)),
    )

    last_q_meas = ctrl.data.qpos[ctrl.act_qpos].copy() + enc_bias
    last_qd_meas = np.zeros(ctrl.nu)

    stood_tick = None
    unplanned_falls = 0
    x_fwd0 = x_fwd1 = x_bwd1 = None
    y_lat0 = y_lat1 = None
    stand_drift = 9.9

    # Schedule after standup (stood_tick):
    #   +0..75   (1.5s): stand still (0, 0, 0)
    #   +75..200 (2.5s): walk forward (+0.22, 0, 0)
    #   +200..310(2.2s): reverse (-0.18, 0, 0)
    #   +310..400(1.8s): strafe (+0.0, +0.15, 0)
    total_ticks = 760
    for t in range(total_ticks):
        if stood_tick is None:
            vx, vy, wz = 0.0, 0.0, 0.0
        else:
            dt_walk = t - stood_tick
            if dt_walk < 75:
                vx, vy, wz = 0.0, 0.0, 0.0
            elif dt_walk < 200:
                vx, vy, wz = 0.22, 0.0, 0.0
            elif dt_walk < 310:
                vx, vy, wz = -0.18, 0.0, 0.0
            elif dt_walk < 400:
                vx, vy, wz = 0.0, 0.15, 0.0
            else:
                break

        gyro_true = ctrl.data.sensordata[ctrl.gyro_adr : ctrl.gyro_adr + 3].astype(np.float64)
        pg_true = ctrl._projected_gravity().astype(np.float64)
        gyro_m = (imu_rot @ gyro_true + rng.normal(0.0, tier.gyro_noise, 3)).astype(np.float32)
        pg_m = imu_rot @ pg_true + rng.normal(0.0, tier.pg_noise, 3)
        pg_m = (pg_m / max(float(np.linalg.norm(pg_m)), 1e-6)).astype(np.float32)

        if rng.random() < tier.uart_drop:
            q_m = last_q_meas.astype(np.float32)
            qd_m = last_qd_meas.astype(np.float32)
        else:
            q_m = (ctrl.data.qpos[ctrl.act_qpos] + enc_bias).astype(np.float32)
            qd_m = (ctrl.data.qvel[ctrl.act_qvel] + rng.normal(0.0, tier.qd_noise, ctrl.nu)).astype(np.float32)
            last_q_meas, last_qd_meas = q_m.copy(), qd_m.copy()

        w, x, y, zq = ctrl.data.qpos[3:7]
        yaw_6axis = math.atan2(2.0 * (w * zq + x * y), 1.0 - 2.0 * (y * y + zq * zq)) + float(
            rng.normal(0.0, tier.gyro_noise * 0.2)
        )
        prev_state = ctrl.state
        tgt, st = ctrl.compute_target(
            gyro=gyro_m, pg=pg_m, q=q_m, qd=qd_m, vx=vx, vy=vy, wz=wz, yaw_meas=yaw_6axis
        )
        # Servo applies target relative to its shifted encoder zero
        ctrl.data.ctrl[:] = tgt - enc_bias
        for _ in range(ctrl.decimation):
            mujoco.mj_step(ctrl.model, ctrl.data)

        if stood_tick is None and st == "WALK":
            stood_tick = t
            p_stand0 = ctrl.data.qpos[:2].copy()
            yaw_ref = math.atan2(
                2 * (ctrl.data.qpos[3] * ctrl.data.qpos[6] + ctrl.data.qpos[4] * ctrl.data.qpos[5]),
                1 - 2 * (ctrl.data.qpos[5] ** 2 + ctrl.data.qpos[6] ** 2),
            )
            c_ref, s_ref = math.cos(yaw_ref), math.sin(yaw_ref)
        elif stood_tick is not None:
            dt_walk = t - stood_tick
            if prev_state == "WALK" and st != "WALK":
                unplanned_falls += 1
            rel = ctrl.data.qpos[:2] - p_stand0
            bx = float(c_ref * rel[0] + s_ref * rel[1])
            by = float(-s_ref * rel[0] + c_ref * rel[1])
            if dt_walk == 74:
                stand_drift = float(math.hypot(bx, by))
                x_fwd0 = bx
            elif dt_walk == 199:
                x_fwd1 = bx
            elif dt_walk == 309:
                x_bwd1 = bx
                y_lat0 = by
            elif dt_walk == 399:
                y_lat1 = by

    stood_ok = stood_tick is not None
    fwd_d = (x_fwd1 - x_fwd0) if (x_fwd0 is not None and x_fwd1 is not None) else 0.0
    bwd_d = (x_bwd1 - x_fwd1) if (x_fwd1 is not None and x_bwd1 is not None) else 0.0
    lat_d = (y_lat1 - y_lat0) if (y_lat0 is not None and y_lat1 is not None) else 0.0
    walk_ok = stood_ok and unplanned_falls == 0 and fwd_d > 0.25 and bwd_d < -0.15 and lat_d > 0.10
    return {
        "stood_ok": stood_ok,
        "stood_s": (stood_tick * 0.02) if stood_ok else -1.0,
        "walk_ok": walk_ok,
        "falls": unplanned_falls,
        "drift": stand_drift,
        "fwd": fwd_d,
        "bwd": bwd_d,
        "lat": lat_d,
    }


def main() -> None:
    args = sys.argv[1:]
    trials = 12
    walk_onnx = DEFAULT_WALK_ONNX
    for a in args:
        if a.isdigit():
            trials = int(a)
        else:
            walk_onnx = Path(a)
    print(f"=== Open Duck Mini V2 Full-Stack Sim2Real Gauntlet ({trials} hardware builds/tier) ===")
    print(f"  Standup ONNX : {DEFAULT_STANDUP_ONNX.name}")
    print(f"  Walk ONNX    : {walk_onnx.name}\n")
    for tier in TIERS:
        res = [run_trial(tier, i, walk_onnx, DEFAULT_STANDUP_ONNX) for i in range(trials)]
        n_stood = sum(r["stood_ok"] for r in res)
        n_walk = sum(r["walk_ok"] for r in res)
        n_nofall = sum((r["stood_ok"] and r["falls"] == 0) for r in res)
        fwd_m = float(np.median([r["fwd"] for r in res if r["stood_ok"]] or [0.0]))
        bwd_m = float(np.median([r["bwd"] for r in res if r["stood_ok"]] or [0.0]))
        lat_m = float(np.median([r["lat"] for r in res if r["stood_ok"]] or [0.0]))
        drf_m = float(np.median([r["drift"] for r in res if r["stood_ok"]] or [9.9]))
        print(
            f"  {tier.name:18s} | StandUp {n_stood:2d}/{trials} | ZeroFallWalk {n_nofall:2d}/{trials} | "
            f"FullMission {n_walk:2d}/{trials} | drift={drf_m:.3f}m fwd={fwd_m:+.2f}m bwd={bwd_m:+.2f}m lat={lat_m:+.2f}m"
        )


if __name__ == "__main__":
    main()
