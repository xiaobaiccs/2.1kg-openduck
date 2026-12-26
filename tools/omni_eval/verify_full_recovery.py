# -*- coding: utf-8 -*-
"""Verify DualPolicyDuckController.step() directly across 24 poses + 10 dynamic trip falls (no test harness overrides)."""
import sys
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim_standup_and_walk as ssw

ctrl = ssw.DualPolicyDuckController()

cases = [
    ("prone +90", 90, 0, 0.6),
    ("prone +105", 105, 0, 0.8),
    ("supine -90 t0.0", -90, 0, 0.0),
    ("supine -90 t0.5", -90, 0, 0.5),
    ("supine -90 t0.9", -90, 0, 0.9),
    ("supine -105 t0.6", -105, 0, 0.6),
    ("supine -75 t0.5", -75, 0, 0.5),
    ("supine -120 t0.5", -120, 0, 0.5),
    ("upside 180 t0.5", 180, 0, 0.5),
    ("upside 180 t0.8", 180, 0, 0.8),
    ("supine -90 r+20", -90, 20, 0.5),
    ("supine -90 r-20", -90, -20, 0.5),
    ("supine -90 r+40", -90, 40, 0.5),
    ("supine -90 r-40", -90, -40, 0.5),
    ("sideR 0/+90 t0.0", 0, 90, 0.0),
    ("sideR 0/+90 t0.5", 0, 90, 0.5),
    ("sideR 0/+90 t0.9", 0, 90, 0.9),
    ("sideL 0/-90 t0.0", 0, -90, 0.0),
    ("sideL 0/-90 t0.5", 0, -90, 0.5),
    ("sideL 0/-90 t0.9", 0, -90, 0.9),
    ("oblq -45/+75", -45, 75, 0.5),
    ("oblq -45/-75", -45, -75, 0.5),
    ("oblq +45/+85", 45, 85, 0.5),
    ("oblq +45/-85", 45, -85, 0.5),
]

passed = 0
for name, p, r, t in cases:
    ctrl.reset_prone(pitch_deg=p, roll_deg=r, tuck=t)
    states = []
    for k in range(360):  # up to 7.2s
        st = ctrl.step(vx=0.0, vy=0.0, wz=0.0, standup_only=False)
        if not states or states[-1] != st:
            states.append(st)
        if st == "WALK" and k > 20:
            break
    # step 0.5s in WALK to confirm stable standing
    for _ in range(25):
        st = ctrl.step(vx=0.0, vy=0.0, wz=0.0, standup_only=False)
    u = float(ctrl.data.sensordata[ctrl.up_adr + 2])
    z = float(ctrl.data.qpos[2])
    ok = (ctrl.state == "WALK" and u > 0.90 and z > 0.14)
    passed += int(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name:18s} | path={'->'.join(states):26s} | u={u:+.2f} z={z:.3f}")

print(f"\nSTATIC POSE RECOVERY: {passed}/{len(cases)} passed\n")

# Dynamic push/trip falls in 8 directions (forward, backward, left-side, right-side, diagonal)
shoves = [
    ("trip fwd",       ( 1.25,  0.25,  0.0,  4.5,  0.0)),
    ("shove back",     (-1.40,  0.00,  0.0, -5.0,  0.0)),
    ("shove back-L",   (-1.20,  0.50,  1.2, -4.5,  2.5)),
    ("shove back-R",   (-1.20, -0.50, -1.2, -4.5, -2.5)),
    ("shove side-L",   ( 0.00,  1.30,  5.0,  0.0,  0.0)),
    ("shove side-R",   ( 0.00, -1.30, -5.0,  0.0,  0.0)),
    ("hard flip back", (-1.00,  0.20,  0.0, -6.5,  1.0)),
    ("hard trip fwd",  ( 1.40, -0.30, -2.0,  5.5,  0.0)),
]
dyn_pass = 0
for sname, (vx_s, vy_s, wx_s, wy_s, wz_s) in shoves:
    ctrl.reset_standing()
    for _ in range(100):  # walk 2s
        ctrl.step(vx=0.15, vy=0.0, wz=0.0)
    ctrl.data.qvel[0] += vx_s
    ctrl.data.qvel[1] += vy_s
    ctrl.data.qvel[3] += wx_s
    ctrl.data.qvel[4] += wy_s
    ctrl.data.qvel[5] += wz_s
    states = [ctrl.state]
    for _ in range(450):  # 9s to fall, flip if needed, standup, and resume walk
        st = ctrl.step(vx=0.15, vy=0.0, wz=0.0)
        if states[-1] != st:
            states.append(st)
    u = float(ctrl.data.sensordata[ctrl.up_adr + 2])
    z = float(ctrl.data.qpos[2])
    ok = (ctrl.state == "WALK" and u > 0.90 and z > 0.14)
    dyn_pass += int(ok)
    print(f"{'PASS' if ok else 'FAIL'} {sname:16s} | path={'->'.join(states):32s} | u={u:+.2f} z={z:.3f}")

print(f"\nDYNAMIC SHOVE RECOVERY: {dyn_pass}/{len(shoves)} passed")
