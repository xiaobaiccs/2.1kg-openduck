# -*- coding: utf-8 -*-
"""Slow-turn check through the real teleop controller (DualPolicyDuckController.step)."""
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim_standup_and_walk import DualPolicyDuckController  # noqa: E402

walk = sys.argv[1] if len(sys.argv) > 1 else None


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run(ctrl, wz, seconds=10.0, vx=0.0, vy=0.0):
    ctrl.reset_standing()
    for _ in range(25):
        ctrl.step(vx=0.0, vy=0.0, wz=0.0)
    yaws, states = [], set()
    for _ in range(int(seconds * 50)):
        states.add(ctrl.step(vx=vx, vy=vy, wz=wz))
        yaws.append(yaw_of(ctrl.data.qpos[3:7]))
    y = np.unwrap(np.array(yaws))
    rate = (y[-1] - y[50]) / ((len(y) - 51) * 0.02)
    return rate, float(ctrl.data.qpos[2]), states


kw = {} if walk is None else {"walk_onnx": Path(walk)}
for hold in (False, True):
    ctrl = DualPolicyDuckController(heading_hold=hold, **kw)
    rows = []
    for wz in (0.0, 0.05, -0.05, 0.10, -0.10, 0.20, -0.20, 0.30, -0.30, 0.50, -0.50, 1.0, -1.0):
        r, z, st = run(ctrl, wz)
        bad = "" if st == {"WALK"} else "!" + "/".join(sorted(st))
        rows.append(f"{wz:+.2f}->{r:+.3f}{bad}")
    print(f"heading_hold={hold}: " + "  ".join(rows))
# slow turn while walking forward / strafing
ctrl = DualPolicyDuckController(heading_hold=True, **kw)
for vx, vy, wz in ((0.15, 0.0, 0.10), (0.15, 0.0, -0.10), (0.0, 0.12, 0.10), (0.0, -0.12, -0.10)):
    r, z, st = run(ctrl, wz, vx=vx, vy=vy)
    print(f"combo vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} -> yaw rate {r:+.3f}  z={z:.3f}  {sorted(st)}")
