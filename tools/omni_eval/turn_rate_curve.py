# -*- coding: utf-8 -*-
"""Turn-rate calibration curve of a walk policy through the simulator controller (Windows).

For each yaw-rate command: hold it for SECONDS, report the mean yaw rate over the last 70 % of
the window, the linear drift during the turn and the overshoot after release (heading change in
the 2 s after the command returns to zero, heading hold on).

Usage: python turn_rate_curve.py [walk_onnx] [seconds]      env YAW_SCALE (unset = controller default;
set 1.0 to measure the raw policy, which is how YAW_CMD_SCALE in sim_standup_and_walk.py is derived),
WZ_LIST (comma separated commands, default the standard 10), TRIALS (perturbed starts per command,
default 1 = the deterministic rollout; with more the median rate is reported)
"""
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim_standup_and_walk as S  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SECONDS = float(args[1]) if len(args) > 1 else 6.0
TRIALS = int(os.environ.get("TRIALS", "1"))
ctrl = S.DualPolicyDuckController(walk_onnx=Path(args[0]) if args else S.DEFAULT_WALK_ONNX,
                                  yaw_cmd_scale=float(os.environ["YAW_SCALE"]) if "YAW_SCALE" in os.environ else None)


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run(cmd, secs):
    unw, prev = 0.0, yaw_of(ctrl.data.qpos[3:7])
    for _ in range(int(secs * 50)):
        ctrl.step(*cmd)
        y = yaw_of(ctrl.data.qpos[3:7])
        unw += (y - prev + math.pi) % (2 * math.pi) - math.pi
        prev = y
    return math.degrees(unw)


def one(wz, rng=None):
    """One 6-part rollout; with rng the stance starts from joint angles perturbed by +-0.01 rad."""
    ctrl.reset_standing()
    if rng is not None:
        ctrl.data.qpos[ctrl.act_qpos] += rng.uniform(-0.01, 0.01, ctrl.nu)
        mujoco.mj_forward(ctrl.model, ctrl.data)
    run((0.0, 0.0, 0.0), 0.6)
    p0 = ctrl.data.qpos[:2].copy()
    total = run((0.0, 0.0, wz), SECONDS)
    # mean rate over the last 70 % (after the start-up transient)
    ctrl.reset_standing()
    if rng is not None:
        ctrl.data.qpos[ctrl.act_qpos] += rng.uniform(-0.01, 0.01, ctrl.nu)
        mujoco.mj_forward(ctrl.model, ctrl.data)
    run((0.0, 0.0, 0.0), 0.6)
    run((0.0, 0.0, wz), SECONDS * 0.3)
    tail = run((0.0, 0.0, wz), SECONDS * 0.7)
    ctrl.reset_standing()
    if rng is not None:
        ctrl.data.qpos[ctrl.act_qpos] += rng.uniform(-0.01, 0.01, ctrl.nu)
        mujoco.mj_forward(ctrl.model, ctrl.data)
    run((0.0, 0.0, 0.0), 0.6)
    run((0.0, 0.0, wz), SECONDS)
    release = run((0.0, 0.0, 0.0), 2.0)
    drift = float(np.linalg.norm(ctrl.data.qpos[:2] - p0))
    return total, tail / (SECONDS * 0.7), release, drift


name = Path(args[0]).name if args else S.DEFAULT_WALK_ONNX.name
print(f"policy: {name}  heading_hold={ctrl.heading_hold}  window {SECONDS:.0f} s  trials {TRIALS}")
print(f"{'cmd rad/s':>10s} {'cmd deg/s':>10s} {'meas deg/s':>11s} {'gain':>6s} {'after release deg':>18s} {'drift m':>8s}")
wz_list = [float(v) for v in os.environ["WZ_LIST"].split(",")] if "WZ_LIST" in os.environ \
    else [0.25, 0.5, 0.75, 1.0, 1.2, -0.25, -0.5, -0.75, -1.0, -1.2]
for wz in wz_list:
    rs = [one(wz, None if t == 0 else np.random.default_rng(2000 + t)) for t in range(TRIALS)]
    rate = float(np.median([r[1] for r in rs]))
    spread = max(r[1] for r in rs) - min(r[1] for r in rs)
    cmd_dps = math.degrees(wz)
    print(f"{wz:+10.2f} {cmd_dps:+10.1f} {rate:+11.1f} {rate / cmd_dps:6.2f} {rs[0][2]:+18.1f} {rs[0][3]:8.2f}"
          + (f"  spread {spread:5.1f} deg/s" if TRIALS > 1 else ""))
