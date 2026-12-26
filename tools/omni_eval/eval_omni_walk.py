# -*- coding: utf-8 -*-
import math
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
XML_DIR = ROOT / "native" / "xmls"
ONNX = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "policy_openduck_walk_omni_v11_s18_model_7600.onnx")

assets = {f: Path(r, f).read_bytes() for r, _, fs in os.walk(XML_DIR) for f in fs}
xml = (XML_DIR / "scene_standup_flat.xml").read_text(encoding="utf-8")
m = mujoco.MjModel.from_xml_string(xml, assets=assets)
m.opt.timestep = 0.002
d = mujoco.MjData(m)
sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name

home = m.keyframe("home")
home_qpos = home.qpos.copy()
def_ctrl = home.ctrl.astype(np.float64).copy()
act_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name) for k in range(m.nu)]
q_idx = [int(m.jnt_qposadr[j]) for j in act_jids]
v_idx = [int(m.jnt_dofadr[j]) for j in act_jids]
j_lo = np.array([m.jnt_range[j, 0] for j in act_jids], dtype=np.float64)
j_hi = np.array([m.jnt_range[j, 1] for j in act_jids], dtype=np.float64)
gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]

def run_cmd(vx, vy, wz, seconds=4.0):
    mujoco.mj_resetData(m, d)
    d.qpos[:] = home_qpos
    d.qpos[2] = 0.163
    d.ctrl[:] = def_ctrl
    mujoco.mj_forward(m, d)
    prev_tgt = def_ctrl.copy()
    last_act = np.zeros(14, dtype=np.float32)
    hist = []
    yaw_unw, prev_yaw = 0.0, None   # accumulated (unwrapped) yaw: a 1 rad/s turn covers 229 deg in 4 s
    # settle 0.4s at zero
    for k in range(int(seconds * 50) + 20):
        cmd = np.zeros(3, dtype=np.float32) if k < 20 else np.array([vx, vy, wz], dtype=np.float32)
        if k == 20:
            x0, y0 = float(d.qpos[0]), float(d.qpos[1])
            yaw_unw = 0.0
        rmat9 = np.zeros(9)
        mujoco.mju_quat2Mat(rmat9, d.qpos[3:7])
        pg = (rmat9.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        gyro = d.sensordata[gyro_adr:gyro_adr+3].astype(np.float32)
        q_rel = d.qpos[q_idx].astype(np.float32) - def_ctrl.astype(np.float32)
        qd = d.qvel[v_idx].astype(np.float32)
        obs = np.concatenate([gyro, pg, q_rel, qd, last_act, cmd]).reshape(1, 51)
        act = sess.run(None, {in_name: obs})[0][0].astype(np.float32)
        last_act = act
        hist.append(act)
        ea = hist[-2] if len(hist) > 1 else hist[0]  # 20ms lag
        raw_tgt = np.clip(def_ctrl + ea, j_lo, j_hi)
        tgt = np.clip(raw_tgt, prev_tgt - 0.1048, prev_tgt + 0.1048)
        prev_tgt = tgt.copy()
        d.ctrl[:] = tgt
        for _ in range(10):
            mujoco.mj_step(m, d)
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        if prev_yaw is not None:
            yaw_unw += (yaw - prev_yaw + math.pi) % (2*math.pi) - math.pi
        prev_yaw = yaw
    x1, y1 = float(d.qpos[0]), float(d.qpos[1])
    dyaw = math.degrees(yaw_unw)
    return x1 - x0, y1 - y0, dyaw, float(d.qpos[2]), float(pg[2])

print("Testing ONNX:", ONNX)
for name, (vx, vy, wz) in [
    ("stand (0,0,0)", (0.0, 0.0, 0.0)),
    ("fwd   (+0.25)", (0.25, 0.0, 0.0)),
    ("back  (-0.22)", (-0.22, 0.0, 0.0)),
    ("left  (+0.18)", (0.0, 0.18, 0.0)),
    ("right (-0.18)", (0.0, -0.18, 0.0)),
    ("turnL (+1.00)", (0.0, 0.0, 1.0)),
    ("turnR (-1.00)", (0.0, 0.0, -1.0)),
]:
    dx, dy, dyaw, hz, pgz = run_cmd(vx, vy, wz, seconds=4.0)
    ok = hz > 0.12 and pgz < -0.75
    print(f"  {name:15s} | dx={dx:+.3f}m dy={dy:+.3f}m dyaw={dyaw:+6.1f}deg | z={hz:.3f}m pg_z={pgz:+.2f} | {'PASS' if ok else 'FALL'}")
