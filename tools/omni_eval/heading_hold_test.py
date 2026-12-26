# -*- coding: utf-8 -*-
"""Long-hold test through the simulator controller (native MuJoCo, Windows): heading hold on vs off.

Runs each web-range stick command through DualPolicyDuckController.step() for LONG seconds from
several perturbed starts and reports medians of the motion along the commanded axis, the leak on
the other axis and the final heading error, with the heading-hold loop enabled and disabled.

Usage: python heading_hold_test.py <onnx> [<onnx> ...]      env LONG_SECONDS (default 20), TRIALS (default 5),
YAW_SCALE (unset = the simulator controller's default calibration; set 1.0 to test a raw policy)
"""
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim_standup_and_walk as S  # noqa: E402

LONG_SECONDS = float(os.environ.get("LONG_SECONDS", "20"))
TRIALS = int(os.environ.get("TRIALS", "5"))
CMDS = [("fwd +0.15", (0.15, 0.0, 0.0), 0), ("back -0.15", (-0.15, 0.0, 0.0), 0),
        ("left +0.20", (0.0, 0.20, 0.0), 1), ("right -0.20", (0.0, -0.20, 0.0), 1),
        ("turnL +1.0", (0.0, 0.0, 1.0), 2), ("turnR -1.0", (0.0, 0.0, -1.0), 2),
        ("stand", (0.0, 0.0, 0.0), -1)]


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run(ctrl, cmd, rng):
    ctrl.reset_standing()
    if rng is not None:
        ctrl.data.qpos[ctrl.act_qpos] += rng.uniform(-0.01, 0.01, ctrl.nu)
        mujoco.mj_forward(ctrl.model, ctrl.data)
    for _ in range(20):
        ctrl.step(0.0, 0.0, 0.0)
    p0 = ctrl.data.qpos[:2].copy()
    yaw0 = yaw_of(ctrl.data.qpos[3:7])
    unw, prev = 0.0, yaw0
    for _ in range(int(LONG_SECONDS * 50)):
        ctrl.step(*cmd)
        y = yaw_of(ctrl.data.qpos[3:7])
        unw += (y - prev + math.pi) % (2 * math.pi) - math.pi
        prev = y
    d = ctrl.data.qpos[:2] - p0
    c, s = math.cos(yaw0), math.sin(yaw0)
    dx, dy = float(c * d[0] + s * d[1]), float(-s * d[0] + c * d[1])
    return dx, dy, math.degrees(unw), float(ctrl.data.sensordata[ctrl.up_adr + 2]), ctrl.state


def med(vals):
    return float(np.median(vals))


for onnx in sys.argv[1:]:
    for hold in (True, False):
        ctrl = S.DualPolicyDuckController(walk_onnx=Path(onnx), heading_hold=hold,
                                          yaw_cmd_scale=float(os.environ["YAW_SCALE"]) if "YAW_SCALE" in os.environ else None)
        tag = (f"{Path(onnx).stem.replace('policy_openduck_walk_', '')} heading_hold={'on ' if hold else 'off'} "
               f"yaw_scale={ctrl.yaw_cmd_scale:.2f}")
        print(f"\n=== {tag}  velocity_policy={ctrl.walk_is_velocity}  {LONG_SECONDS:.0f} s, {TRIALS} starts (medians) ===")
        print(f"{'stick':12s} {'along':>8s} {'leak':>7s} {'heading err':>12s} {'up':>5s} {'same axis':>10s}")
        for name, cmd, axis in CMDS:
            rs = [run(ctrl, cmd, None if t == 0 else np.random.default_rng(1000 + t)) for t in range(TRIALS)]
            if axis == -1:
                along = med([math.hypot(r[0], r[1]) for r in rs])
                leak = 0.0
                herr = med([abs(r[2]) for r in rs])
                same = sum(1 for r in rs if math.hypot(r[0], r[1]) < 0.10 and abs(r[2]) < 15.0)
                label = "holds"
            elif axis == 2:
                sign = 1.0 if cmd[2] > 0 else -1.0
                along = med([r[2] for r in rs])
                leak = med([math.hypot(r[0], r[1]) for r in rs])
                herr = med([abs(r[2] - cmd[2] * LONG_SECONDS * 180 / math.pi) for r in rs])
                same = sum(1 for r in rs if sign * r[2] >= 0.5 * sign * cmd[2] * LONG_SECONDS * 180 / math.pi)
                label = "tracks"
            else:
                vals = [r[axis] for r in rs]
                along = med(vals)
                leak = med([abs(r[1 - axis]) for r in rs])
                herr = med([abs(r[2]) for r in rs])
                same = sum(1 for r in rs if r[axis] * cmd[axis] >= 0 and abs(r[axis]) >= 0.5 * abs(cmd[axis]) * LONG_SECONDS)
                label = "tracks"
            up = min(r[3] for r in rs)
            states = "".join("W" if r[4] == "WALK" else "S" for r in rs)
            unit = "deg" if axis == 2 else "m"
            print(f"{name:12s} {along:+8.2f}{unit[:1]} {leak:7.2f} {herr:10.1f}deg {up:+5.2f} {same}/{TRIALS} {label:6s} {states}")
