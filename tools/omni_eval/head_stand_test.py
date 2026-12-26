# -*- coding: utf-8 -*-
"""Scripted head while standing, through the real controller (DualPolicyDuckController.step(head_cmd=...)).

Every stability case runs from several perturbed standing starts and must stay in WALK; where the
head target is released it must also ramp home and hand control back to the policy. On the ticks
the head limiter drives, the applied head target may never step more than HEAD_SLEW.
  1 poses held, then released: single axes, combinations, fast-tier boundary (neck +0.30)
  2 sinusoidal head motion               3 shove when the head starts moving
  4 arbitrary command sequences: random sticks, partial releases
  5 contract: standing-only interlock, soft limits, fast / slow ramp time, head commands outside
    WALK, web controller range

Usage: python head_stand_test.py [walk_onnx]      env TRIALS (default 5), SEED (default 0)
"""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim_standup_and_walk as S  # noqa: E402

TRIALS = int(os.environ.get("TRIALS", "5"))
BASE_SEED = int(os.environ.get("SEED", "0"))
DT = 0.02
CLS = S.DualPolicyDuckController
HEAD, SLEW, SLEW_SLOW = CLS.HEAD, CLS.HEAD_SLEW, CLS.HEAD_SLEW_SLOW
MAX = np.array([1.10, 0.30, 2.50, 0.50])       # neck_pitch, head_pitch, head_yaw, head_roll
LET = "NPYR"
N, P, Y, R = (np.eye(4)[k] * MAX[k] for k in range(4))


def pose(*vecs):
    return sum(vecs, np.zeros(4)) if vecs else None


def label(v):
    return "+".join(f"{LET[k]}{v[k]:+.2f}" for k in range(4) if abs(v[k]) > 1e-9) if v is not None else "home"


def tilt_deg(ctrl):
    g = ctrl._projected_gravity()
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))


def start(ctrl, seed, shove=0.0):
    rng = np.random.default_rng(BASE_SEED + seed)
    ctrl.reset_standing()
    ctrl.data.qpos[ctrl.act_qpos] += rng.normal(0.0, 0.03, ctrl.nu)
    mujoco.mj_forward(ctrl.model, ctrl.data)
    for _ in range(50):
        ctrl.step(0.0, 0.0, 0.0)
    if shove > 0.0:
        a = rng.uniform(-math.pi, math.pi)
        ctrl.data.qvel[0] += shove * math.cos(a)
        ctrl.data.qvel[1] += shove * math.sin(a)
    return rng, ctrl.data.qpos[:2].copy()


def play(ctrl, p0, segments, hold_err_of=None, until_released=False):
    """Run (head_cmd, ticks) segments. Returns metrics, or None as soon as the duck leaves WALK."""
    hist, m = [], {"step": 0.0, "tilt": 0.0, "drift": 0.0, "err": 0.0, "hold_err": 0.0}
    for tgt, ticks in segments:
        for _ in range(ticks):
            if ctrl.step(0.0, 0.0, 0.0, head_cmd=tgt) != "WALK":
                return None
            hist.append((ctrl.prev_target[HEAD].copy(), ctrl.head_active))
            d = ctrl.data.qpos[:2] - p0
            m["drift"] = max(m["drift"], float(np.hypot(d[0], d[1])))
            m["tilt"] = max(m["tilt"], tilt_deg(ctrl))
            if ctrl.head_active:
                m["err"] = max(m["err"], float(np.abs(ctrl.data.qpos[ctrl.act_qpos][HEAD] - ctrl.head_cmd).max()))
            elif until_released:
                break
    # The limiter drives applied(i) = act(i-1) and applied(i-1) = act(i-2) only when it was active
    # on both earlier ticks; around a hand-over the step is the policy's own head action.
    for i in range(2, len(hist)):
        if hist[i - 2][1] and hist[i - 1][1]:
            m["step"] = max(m["step"], float(np.abs(hist[i][0] - hist[i - 1][0]).max()))
    if hold_err_of is not None:
        m["hold_err"] = float(np.abs(ctrl.data.qpos[ctrl.act_qpos][HEAD] - hold_err_of).max())
    return m


def release(ctrl, p0, m):
    """Drop the head command: it must ramp home, then hand control back to the policy."""
    r = play(ctrl, p0, [(None, 900)], until_released=True)
    if r is None:
        return False
    m["step"] = max(m["step"], r["step"])
    m["tilt"] = max(m["tilt"], r["tilt"])
    return not ctrl.head_active


def trial(ctrl, segments, seed, shove=0.0, hold=None):
    _, p0 = start(ctrl, seed, shove)
    m = play(ctrl, p0, segments, hold_err_of=hold)
    return m if m is not None and release(ctrl, p0, m) else None


def ok(m):
    # Actions are float32, so the applied target carries ~1e-7 rad of rounding on top of the limit.
    return (m is not None and m["step"] <= SLEW + 1e-5 and m["err"] < 0.25 and m["hold_err"] < 0.10)


def report(name, results):
    good = sum(ok(r) for r in results)
    done = [r for r in results if r is not None]
    print(f"{'PASS' if good == len(results) else 'FAIL'} {name:34s} | up {good}/{len(results)} | "
          f"tilt_max={max(r['tilt'] for r in done) if done else float('nan'):4.1f} "
          f"drift_max={(max(r['drift'] for r in done) if done else 0)*1000:4.1f}mm "
          f"limiter_step_max={(max(r['step'] for r in done) if done else 0):.3f}")
    return good == len(results)


def hold_pose(v):
    return [(v, int(np.abs(v).max() / SLEW_SLOW) + int(1.5 / DT))]


def main():
    kw = {} if len(sys.argv) < 2 else {"walk_onnx": Path(sys.argv[1])}
    ctrl = CLS(**kw)
    failed = []
    total = 0

    print(f"== 1. pose held, then released. fast {SLEW / DT:.2f} rad/s, slow {SLEW_SLOW / DT:.2f} rad/s, {TRIALS} starts ==")
    singles = [np.eye(4)[k] * v for k, vs in enumerate(((-0.34, 0.30, 0.60, 0.90, 1.10), (-0.78, -0.50, -0.30, 0.30),
                                                         (-2.50, -1.57, -0.50, 0.50, 1.57, 2.50), (-0.50, 0.50)))
               for v in vs]
    neck030 = np.array([0.30, 0.0, 0.0, 0.0])
    boundary = [neck030 + a for a in (P, Y, R, P + Y, P + R, Y + R, P + Y + R)]
    looks = [N + P, -N / 1.10 * 0.34 - P / 0.30 * 0.78, N + Y, N + R, P + Y, Y + R, P + Y + R,
             N + P + Y, N + P + R, N + Y + R, N + P + Y + R]
    for v in singles + boundary + looks:
        total += 1
        if not report(label(v), [trial(ctrl, hold_pose(v), t, hold=v) for t in range(TRIALS)]):
            failed.append(label(v))

    print("== 2. sinusoidal head motion, 3 starts ==")
    for amp, hz in ((2.50, 0.15), (2.50, 0.25), (1.57, 0.30), (0.50, 0.5), (0.50, 1.0), (0.50, 2.0), (0.50, 3.0)):
        seg = [(np.array([0.0, 0.0, amp * math.sin(2 * math.pi * hz * k * DT), 0.0]), 1) for k in range(400)]
        total += 1
        if not report(f"Y A={amp:.2f} f={hz:.2f}Hz", [trial(ctrl, seg, t) for t in range(3)]):
            failed.append(f"sine Y {hz:.2f}Hz")
    for j, amp in ((0, 0.40), (1, 0.50), (3, 0.30)):
        vec = np.zeros(4)
        vec[j] = amp
        seg = [(vec * math.sin(2 * math.pi * k * DT), 1) for k in range(400)]
        total += 1
        if not report(f"{LET[j]} A={amp:.2f} f=1.00Hz", [trial(ctrl, seg, t) for t in range(3)]):
            failed.append(f"sine {LET[j]}")

    print("== 3. 0.15 m/s shove the moment the head starts moving, 5 starts ==")
    for v in (Y, -Y, N, -P / 0.30 * 0.78, N + P + Y + R):
        total += 1
        if not report(label(v) + " +shove", [trial(ctrl, hold_pose(v), t, shove=0.15, hold=v) for t in range(5)]):
            failed.append(label(v) + " +shove")

    print("== 4. arbitrary command sequences ==")
    lo, hi = CLS.HEAD_SOFT_LO, CLS.HEAD_SOFT_HI
    res = []
    for t in range(4 * TRIALS):
        rng, p0 = start(ctrl, 1000 + t)
        segs, ticks = [], 0
        while ticks < int(15.0 / DT):
            tgt = None if rng.random() < 0.15 else np.array(
                [0.0 if rng.random() < 0.45 else rng.uniform(a, b) for a, b in zip(lo, hi)])
            n = int(rng.uniform(0.3, 2.0) / DT)
            segs.append((tgt, n))
            ticks += n
        m = play(ctrl, p0, segs)
        res.append(m if m is not None and release(ctrl, p0, m) else None)
    total += 1
    if not report(f"random sticks x{4 * TRIALS} x15s", res):
        failed.append("random sticks")
    for name, vecs in (("all4 -> release N -> release rest", (N + P + Y + R, P + Y + R)),
                       ("P+Y+R -> N back -> release", (P + Y + R, N + P + Y + R)),
                       ("Y -> N -> P -> release Y -> rest", (Y, N + Y, N + P + Y, N + P)),
                       ("N -> +Y+R -> release N -> rest", (N, N + Y + R, Y + R)),
                       ("N+P -> R -> Y -> release", (N + P, N + P + R, N + P + Y + R))):
        res = []
        for t in range(3):
            _, p0 = start(ctrl, 2000 + t)
            m = play(ctrl, p0, [(v, 180) for v in vecs])
            res.append(m if m is not None and release(ctrl, p0, m) else None)
        total += 1
        if not report(name, res):
            failed.append(name)

    print("== 5. contract ==")
    def check(name, cond, info=""):
        nonlocal total
        total += 1
        if not cond:
            failed.append(name)
        print(f"{'PASS' if cond else 'FAIL'} {name:34s} | {info}")

    # (a) standing-only: a velocity command sent together with a head command must not move the duck
    rng, p0 = start(ctrl, 0)
    m = play(ctrl, p0, [(Y, 150)])
    resample = ctrl.data.qpos[:2].copy()
    for _ in range(150):
        ctrl.step(0.20, 0.0, 0.0, head_cmd=Y)
    drift = float(np.hypot(*(ctrl.data.qpos[:2] - resample)))
    check("interlock: vx=0.20 + head stands", m is not None and drift < 0.03 and ctrl.state == "WALK",
          f"drift {drift*1000:.1f}mm over 3 s")
    release(ctrl, p0, m)

    # (b) soft limits: targets beyond the software limits are clipped
    start(ctrl, 1)
    play(ctrl, p0, [(np.array([-1.0, 0.60, 3.0, 0.9]), 170)])
    want = np.array([-0.34, 0.30, 2.50, 0.50])
    check("soft limits clip [-1,0.6,3,0.9]", bool(np.allclose(ctrl.head_cmd, want, atol=1e-9)),
          f"head_cmd {np.round(ctrl.head_cmd, 3)}")
    release(ctrl, p0, m)

    # (c) ramp time: yaw runs at HEAD_SLEW, a neck tilted back at HEAD_SLEW_SLOW (the limiter picks
    #     up from the policy's own head offset, a few hundredths off HOME, hence the wide bounds)
    for vec, lo_ticks, hi_ticks, name in ((Y, 82, 90, "yaw 2.5 rad ~1.67 s"),
                                          (N, 67, 74, "neck 1.1 rad ~1.47 s (slow)")):
        start(ctrl, 2)
        ticks = 0
        while ticks < 400 and np.abs(ctrl.head_cmd - vec).max() > 1e-9:
            ctrl.step(0.0, 0.0, 0.0, head_cmd=vec)
            ticks += 1
        check(name, lo_ticks <= ticks <= hi_ticks, f"{ticks} ticks = {ticks*DT:.2f} s")
        release(ctrl, p0, m)

    # (d) head commands are ignored outside WALK; the first one after WALK re-entry latches on
    #     from the applied head target instead of stepping
    ctrl.reset_prone()
    for _ in range(10):
        ctrl.step(0.0, 0.0, 0.0, head_cmd=Y)
    ignored = ctrl.state != "WALK" and not ctrl.head_active and abs(float(ctrl.prev_target[7])) < 0.6
    k = 0
    while ctrl.state != "WALK" and k < 360:
        ctrl.step(0.0, 0.0, 0.0)
        k += 1
    off_after_reentry = ctrl.state == "WALK" and not ctrl.head_active
    p0 = ctrl.data.qpos[:2].copy()
    m = play(ctrl, p0, [(Y, 95)])
    check("head cmd ignored outside WALK", ignored and k > 10, f"re-entered WALK after {k} ticks")
    check("head control off after WALK re-entry", off_after_reentry and ok(m),
          f"limiter_step_max={m['step']:.3f}" if m else "left WALK")
    if ctrl.head_active:
        release(ctrl, p0, m)

    # (e) web controller: full stick in head mode maps onto the controller's soft limits
    try:
        from web_teleop.web_controller import WebController
    except ImportError:
        try:
            sys.path.insert(0, str(Path(S.ROOT) / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime"))
            from mini_bdx_runtime.web_controller import WebController
        except ImportError:
            WebController = None
    if WebController is None:
        print("SKIP web controller range (web_controller not present)")
        total -= 1
    else:
        web = WebController(host="127.0.0.1", port=0)
        try:
            web._handle_client_json(SimpleNamespace(cid=1), json.dumps(
                {"type": "cmd", "head_mode": True, "lx": 1.0, "ly": 1.0, "rx": -1.0, "ry": 1.0}))
            cmds, *_ = web.get_last_command()
            lo, hi = CLS.HEAD_SOFT_LO, CLS.HEAD_SOFT_HI
            inside = bool(np.all(cmds[3:7] >= lo - 1e-6) and np.all(cmds[3:7] <= hi + 1e-6))
            check("web head mode inside soft limits", bool(np.all(cmds[:3] == 0.0)) and inside,
                  f"cmds {np.round(cmds, 2)}")
        finally:
            web.stop()

    print(f"\nHEAD STANDING: {total - len(failed)}/{total} passed" + (f"  FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
