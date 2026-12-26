# -*- coding: utf-8 -*-
"""Comprehensive 8-dimension audit of model_5388 before gait-polish fine-tuning."""
import math
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim_standup_and_walk import DEFAULT_WALK_ONNX, DualPolicyDuckController  # noqa: E402

ONNX = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WALK_ONNX
ctrl = DualPolicyDuckController(walk_onnx=ONNX, heading_hold=True)
m, d = ctrl.model, ctrl.data
lf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
rf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
jnames = [m.actuator(k).name for k in range(m.nu)]


def rp_deg():
    w, x, y, z = d.qpos[3:7]
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


print(f"=== FULL 8-DIMENSION AUDIT: {ONNX.name} ===\n")

# 1. Stop -> slow start in ALL 4 translational directions
print("[A. Stop -> Slow Start Dead-Zone Audit (2s stop -> 4s cmd)]")
for label, (vx, vy, wz) in [
    ("slow fwd   (+0.08)", (0.08, 0.0, 0.0)),
    ("slow fwd   (+0.11)", (0.1125, 0.0, 0.0)),
    ("slow back  (-0.08)", (-0.08, 0.0, 0.0)),
    ("slow back  (-0.11)", (-0.1125, 0.0, 0.0)),
    ("slow left  (+0.08)", (0.0, 0.08, 0.0)),
    ("slow left  (+0.12)", (0.0, 0.12, 0.0)),
    ("slow right (-0.08)", (0.0, -0.08, 0.0)),
    ("slow right (-0.12)", (0.0, -0.12, 0.0)),
]:
    ctrl.reset_standing()
    for _ in range(100):
        ctrl.step(0.15, 0.0, 0.0)
    for _ in range(100):
        ctrl.step(0.0, 0.0, 0.0)
    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    for _ in range(200):
        ctrl.step(vx, vy, wz)
    dx, dy = float(d.qpos[0]) - x0, float(d.qpos[1]) - y0
    v_eff = (dx if vx != 0 else dy) / 4.0
    v_cmd = vx if vx != 0 else vy
    ratio = v_eff / v_cmd * 100.0
    print(f"  {label:20s} | dist={dx:+.3f}m,{dy:+.3f}m | v_actual={v_eff:+.3f} m/s ({ratio:5.1f}% of cmd)")

# 2. Abrupt command reversals & hard stops
print("\n[B. Abrupt Reversals & Hard-Stop Stability]")
seqs = [
    ("fwd +0.25 -> back -0.22", [(0.25, 0, 0, 100), (-0.22, 0, 0, 150)]),
    ("back -0.22 -> fwd +0.25", [(-0.22, 0, 0, 100), (0.25, 0, 0, 150)]),
    ("left +0.18 -> right -0.18", [(0, 0.18, 0, 100), (0, -0.18, 0, 150)]),
    ("fwd +0.25 -> hard stop", [(0.25, 0, 0, 120), (0, 0, 0, 100)]),
    ("turnL +1.0 -> turnR -1.0", [(0, 0, 1.0, 100), (0, 0, -1.0, 150)]),
    ("fwd+turnL -> hard stop", [(0.20, 0, 0.8, 100), (0, 0, 0, 100)]),
]
for name, stages in seqs:
    ctrl.reset_standing()
    states = set()
    max_tilt = 0.0
    min_z = 9.0
    for vx, vy, wz, n in stages:
        for _ in range(n):
            states.add(ctrl.step(vx, vy, wz))
            r, p = rp_deg()
            max_tilt = max(max_tilt, abs(r), abs(p))
            min_z = min(min_z, float(d.qpos[2]))
    print(f"  {name:26s} | states={sorted(states)} | max_tilt={max_tilt:4.1f}° | min_z={min_z:.3f}m")

# 3. Gait phase, hopping, trunk wobble, head/neck behavior, hardware stress
print("\n[C. Gait Quality, Trunk/Head Stability & Hardware Stress (4s steady)]")
for name, (vx, vy, wz) in [
    ("stand (0,0,0)", (0.0, 0.0, 0.0)),
    ("fwd (+0.20)", (0.20, 0.0, 0.0)),
    ("back (-0.20)", (-0.20, 0.0, 0.0)),
    ("left (+0.16)", (0.0, 0.16, 0.0)),
    ("turnL (+0.80)", (0.0, 0.0, 0.80)),
]:
    ctrl.reset_standing()
    for _ in range(50):
        ctrl.step(vx, vy, wz)
    rolls, pitches, zs = [], [], []
    ds = ss_l = ss_r = flight = 0
    l_contacts, r_contacts = [], []
    tau_peaks, tau_sq, qd_peaks, da_sq = [], [], [], []
    neck_err_peaks, neck_da_sq = [], []
    lim_hits = 0
    prev_a = ctrl.last_act.copy()
    for _ in range(200):
        ctrl.step(vx, vy, wz)
        r, p = rp_deg()
        rolls.append(r); pitches.append(p); zs.append(float(d.qpos[2]))
        c = ctrl._feet_contacts()
        l_contacts.append(c[0] > 0.5); r_contacts.append(c[1] > 0.5)
        if c[0] > 0.5 and c[1] > 0.5:
            ds += 1
        elif c[0] > 0.5:
            ss_l += 1
        elif c[1] > 0.5:
            ss_r += 1
        else:
            flight += 1
        tau = np.abs(d.actuator_force[: ctrl.nu])
        tau_peaks.append(float(tau.max()))
        tau_sq.append(float(np.mean(tau ** 2)))
        qd = np.abs(d.qvel[ctrl.act_qvel])
        qd_peaks.append(float(qd.max()))
        da = ctrl.last_act - prev_a
        prev_a = ctrl.last_act.copy()
        da_sq.append(float(np.mean(da ** 2)))
        q_rel = d.qpos[ctrl.act_qpos] - ctrl.default_ctrl
        neck_err_peaks.append(float(np.max(np.abs(q_rel[5:9]))))
        neck_da_sq.append(float(np.mean(da[5:9] ** 2)))
        # count ticks where any joint is within 0.03 rad of XML hard limit
        q_cur = d.qpos[ctrl.act_qpos]
        if np.any((q_cur - ctrl.j_lo < 0.03) | (ctrl.j_hi - q_cur < 0.03)):
            lim_hits += 1
    # count step transitions
    l_steps = sum(1 for i in range(1, len(l_contacts)) if l_contacts[i] and not l_contacts[i - 1])
    r_steps = sum(1 for i in range(1, len(r_contacts)) if r_contacts[i] and not r_contacts[i - 1])
    step_hz = (l_steps + r_steps) / 8.0  # per-leg cycle Hz
    print(
        f"  {name:14s} | roll={np.mean(rolls):+4.1f}±{np.std(rolls):3.1f}° pitch={np.mean(pitches):+4.1f}±{np.std(pitches):3.1f}° "
        f"| DS={ds/2:4.1f}% L={ss_l/2:4.1f}% R={ss_r/2:4.1f}% Air2={flight/2:4.1f}% ({step_hz:.2f}Hz)\n"
        f"                 | tau_max={max(tau_peaks):.2f}Nm (rms={math.sqrt(np.mean(tau_sq)):.2f}) "
        f"| qd_max={max(qd_peaks):.2f}r/s | dAct_rms={math.sqrt(np.mean(da_sq)):.3f} "
        f"| neck_max={math.degrees(max(neck_err_peaks)):4.1f}° (dNeck={math.sqrt(np.mean(neck_da_sq)):.3f}) | lim_hits={lim_hits}/200"
    )

# 4. Delay robustness (lag = 0, 20, 40ms) & Standup -> Walk handoff
print("\n[D. Delay Robustness (0ms / 20ms / 40ms) & StandUp -> Walk Handoff]")
for lag in (0, 1, 2):
    c2 = DualPolicyDuckController(walk_onnx=ONNX, delay_ticks=lag, heading_hold=True)
    ok_list = []
    for tag, (vx, vy, wz) in [("stand", (0, 0, 0)), ("fwd", (0.25, 0, 0)), ("back", (-0.22, 0, 0)), ("left", (0, 0.18, 0)), ("turnL", (0, 0, 1.0))]:
        c2.reset_standing()
        fell = False
        for _ in range(200):
            if c2.step(vx, vy, wz) != "WALK":
                fell = True
                break
        ok_list.append(f"{tag}:{'FAIL' if fell else 'OK'}")
    print(f"  lag={lag*20:2d}ms | " + "  ".join(ok_list))

# Standup -> Walk at cmd=0 (what user sees on .bat --prone-start!)
ctrl.reset_prone()
trans_t = None
for k in range(300):
    st = ctrl.step(0.0, 0.0, 0.0)
    if st == "WALK" and trans_t is None:
        trans_t = k * 0.02
q = d.qpos[ctrl.act_qpos]
print(
    f"  Prone->StandUp->Walk(cmd=0, 6s): switched at t={trans_t}s | final state={ctrl.state} z={d.qpos[2]:.3f}m | "
    f"hip_roll L={math.degrees(q[1]):+.1f}° R={math.degrees(q[10]):+.1f}° | "
    f"hip_pitch L={math.degrees(q[2]):+.1f}° R={math.degrees(q[11]):+.1f}°"
)

# 5. Which joint hits limits (if any) during fwd +0.20
ctrl.reset_standing()
hit_counts = np.zeros(ctrl.nu, dtype=int)
for _ in range(250):
    ctrl.step(0.20, 0.0, 0.0)
    q_cur = d.qpos[ctrl.act_qpos]
    hit_counts += ((q_cur - ctrl.j_lo < 0.03) | (ctrl.j_hi - q_cur < 0.03)).astype(int)
hits = [(jnames[i], int(hit_counts[i])) for i in range(ctrl.nu) if hit_counts[i] > 0]
print(f"  Joints near hard limits during fwd +0.20 (250 ticks): {hits or 'none'}")
