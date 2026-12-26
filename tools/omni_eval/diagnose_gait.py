# -*- coding: utf-8 -*-
"""Diagnose the 3 user-reported visual/control issues on model_5388 (and model_5787):
1. Standing leg asymmetry (splayed leg) after settle & after walk->stop
2. Stop -> direct backward at phone teleop speeds (-0.075, -0.1125, -0.15, -0.22)
3. Foot lift height, air duration, and floor-dragging/slip during forward & backward walking.
"""
import math
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim_standup_and_walk import DEFAULT_WALK_ONNX, DualPolicyDuckController  # noqa: E402

models = sys.argv[1:] or [str(DEFAULT_WALK_ONNX)]


def inspect_model(path: str):
    ctrl = DualPolicyDuckController(walk_onnx=Path(path), heading_hold=True)
    m, d = ctrl.model, ctrl.data
    lf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    jnames = [m.actuator(k).name for k in range(m.nu)]

    print(f"\n================ {Path(path).name} ================")

    # 1. Standing pose after 3s of zero command (from stand, and from fwd -> stop)
    for label, seq in [
        ("stand 3s", [(0.0, 150)]),
        ("fwd 2s -> stop 3s", [(0.15, 100), (0.0, 150)]),
    ]:
        ctrl.reset_standing()
        for vx, n in seq:
            for _ in range(n):
                ctrl.step(vx=vx, vy=0.0, wz=0.0)
        q = d.qpos[ctrl.act_qpos]
        # Left indices 0..4: hip_yaw, hip_roll, hip_pitch, knee, ankle; Right: 9..13
        l_roll, r_roll = math.degrees(q[1]), math.degrees(q[10])
        l_pitch, r_pitch = math.degrees(q[2]), math.degrees(q[11])
        l_knee, r_knee = math.degrees(q[3]), math.degrees(q[12])
        l_ank, r_ank = math.degrees(q[4]), math.degrees(q[13])
        lf_z, rf_z = float(d.site_xpos[lf_site, 2]), float(d.site_xpos[rf_site, 2])
        print(
            f"[1. Pose | {label}] z={d.qpos[2]:.3f}m | "
            f"hip_roll L={l_roll:+.1f}° R={r_roll:+.1f}° (sum={l_roll+r_roll:+.1f}°) | "
            f"hip_pitch L={l_pitch:+.1f}° R={r_pitch:+.1f}° | "
            f"knee L={l_knee:+.1f}° R={r_knee:+.1f}° | foot_z L={lf_z*1000:.1f}mm R={rf_z*1000:.1f}mm"
        )

    # 2. Stop -> direct backward across web teleop gears (50%, 75%, 100%, full -0.22)
    print("[2. Stop -> Direct Backward (4s after 2s stop)]")
    for vx_back in (-0.075, -0.1125, -0.15, -0.22):
        ctrl.reset_standing()
        for _ in range(100):  # walk fwd 2s
            ctrl.step(vx=0.1125, vy=0.0, wz=0.0)
        for _ in range(100):  # stop 2s
            ctrl.step(vx=0.0, vy=0.0, wz=0.0)
        x0 = float(d.qpos[0])
        for _ in range(200):  # direct backward 4s
            ctrl.step(vx=vx_back, vy=0.0, wz=0.0)
        dx = float(d.qpos[0]) - x0
        print(f"  cmd vx={vx_back:+.4f} -> dx={dx:+.3f}m ({dx/4.0:+.3f} m/s) | z={d.qpos[2]:.3f}m")

    # 3. Foot lift height, air duty, and contact slip during forward/backward walk
    print("[3. Gait Clearance & Floor Scuffing (4s steady walk)]")
    for name, vx in [("fwd +0.15 (web 100%)", 0.15), ("fwd +0.25", 0.25), ("back -0.15", -0.15), ("back -0.22", -0.22)]:
        ctrl.reset_standing()
        for _ in range(50):
            ctrl.step(vx=vx, vy=0.0, wz=0.0)
        lz, rz, l_air, r_air, slip_v = [], [], 0, 0, []
        prev_lf = d.site_xpos[lf_site, :2].copy()
        prev_rf = d.site_xpos[rf_site, :2].copy()
        for _ in range(200):
            ctrl.step(vx=vx, vy=0.0, wz=0.0)
            c = ctrl._feet_contacts()
            lf_p = d.site_xpos[lf_site].copy()
            rf_p = d.site_xpos[rf_site].copy()
            lz.append(lf_p[2])
            rz.append(rf_p[2])
            if c[0] < 0.5:
                l_air += 1
            else:
                slip_v.append(float(np.linalg.norm(lf_p[:2] - prev_lf) / 0.02))
            if c[1] < 0.5:
                r_air += 1
            else:
                slip_v.append(float(np.linalg.norm(rf_p[:2] - prev_rf) / 0.02))
            prev_lf, prev_rf = lf_p[:2], rf_p[:2]
        # baseline site z at home is ~2.5mm; report absolute site z
        print(
            f"  {name:20s} | peak_z L={max(lz)*1000:4.1f}mm R={max(rz)*1000:4.1f}mm | "
            f"p90_z L={np.percentile(lz,90)*1000:4.1f}mm R={np.percentile(rz,90)*1000:4.1f}mm | "
            f"air% L={l_air/2:4.1f}% R={r_air/2:4.1f}% | contact_slip_mean={np.mean(slip_v):.3f}m/s"
        )


for mp in models:
    inspect_model(mp)
