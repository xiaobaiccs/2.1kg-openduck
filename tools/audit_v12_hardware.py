# -*- coding: utf-8 -*-
"""Portable bug-free 0ms / 20ms / 40ms hardware pre-flight audit for Open Duck Mini V2 standup ONNX."""
import argparse
import os
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort


def load_model(xml_dir: Path, enable_self_collision: bool = False):
    assets = {f: Path(r, f).read_bytes() for r, _, fs in os.walk(xml_dir) for f in fs}
    if enable_self_collision:
        rxml = (xml_dir / "open_duck_mini_v2_standup.xml").read_text(encoding="utf-8")
        rxml = rxml.replace('contype="2" conaffinity="1"', 'contype="2" conaffinity="7"')
        rxml = rxml.replace('contype="4" conaffinity="1"', 'contype="4" conaffinity="7"')
        assets["open_duck_mini_v2_standup.xml"] = rxml.encode("utf-8")
    m = mujoco.MjModel.from_xml_string(
        (xml_dir / "scene_standup_flat.xml").read_text(encoding="utf-8"), assets=assets
    )
    m.opt.timestep = 0.002
    return m


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def run_eval(
    onnx_path: str,
    xml_dir: Path,
    slew: float = 0.075,
    delay_ticks: int = 1,
    n: int = 20,
    self_coll: bool = False,
):
    m = load_model(xml_dir, enable_self_collision=self_coll)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    home = m.keyframe("home")
    act_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name) for k in range(m.nu)]
    act_qpos = [int(m.jnt_qposadr[j]) for j in act_jids]
    act_qvel = [int(m.jnt_dofadr[j]) for j in act_jids]
    j_lo = np.array([m.jnt_range[j, 0] for j in act_jids])
    j_hi = np.array([m.jnt_range[j, 1] for j in act_jids])
    gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
    up_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]
    floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    eff_scale = 0.90
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "foot_bottom_tpu" in gname or "_collision" in gname:
            m.geom_friction[g, 0] *= 0.80
    m.actuator_forcerange[:] *= eff_scale

    rng = np.random.default_rng(2026)
    passed = 0
    peak_I, hold_Is = 0.0, []
    peak_headF, peak_footF, peak_vel = 0.0, 0.0, 0.0
    lim_hits = np.zeros(14, dtype=int)
    lim_vel = np.zeros(14, dtype=float)
    max_windup = np.zeros(14, dtype=float)
    end_knees = []
    tau_stall = 3.23 * eff_scale

    for _ in range(n):
        d = mujoco.MjData(m)
        d.qpos[:] = home.qpos
        ang = float(rng.uniform(np.deg2rad(85), np.deg2rad(115)))
        roll = float(rng.uniform(-np.deg2rad(25), np.deg2rad(25)))
        yaw = float(rng.uniform(-np.pi, np.pi))
        d.qpos[3:7] = quat_mul(
            quat_mul([np.cos(0.5 * yaw), 0, 0, np.sin(0.5 * yaw)], [np.cos(0.5 * ang), 0, np.sin(0.5 * ang), 0]),
            [np.cos(0.5 * roll), np.sin(0.5 * roll), 0, 0],
        )
        d.qpos[2] = 0.22
        tuck = float(rng.uniform(0.0, 1.0))
        for idx, off in zip([2, 3, 4, 11, 12, 13], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
            d.qpos[act_qpos[idx]] = np.clip(home.ctrl[idx] + off * tuck, j_lo[idx] + 0.02, j_hi[idx] - 0.02)
        d.qpos[act_qpos[5]] = float(rng.uniform(-0.28, 0.90))
        d.qpos[act_qpos[6]] = float(rng.uniform(-0.60, 0.60))
        d.qpos[act_qpos[7]] = float(rng.uniform(-1.00, 1.00))
        d.qpos[act_qpos[8]] = float(rng.uniform(-0.35, 0.35))
        d.ctrl[:] = d.qpos[act_qpos]
        mujoco.mj_forward(m, d)
        for _ in range(300):
            mujoco.mj_step(m, d)

        enc_b = rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0), size=14)
        ir = rng.uniform(-np.deg2rad(4.0), np.deg2rad(4.0))
        ip = rng.uniform(-np.deg2rad(4.0), np.deg2rad(4.0))
        R_b = (
            np.array([[np.cos(ip), 0, np.sin(ip)], [0, 1, 0], [-np.sin(ip), 0, np.cos(ip)]])
            @ np.array([[1, 0, 0], [0, np.cos(ir), -np.sin(ir)], [0, np.sin(ir), np.cos(ir)]])
        )

        last_act = np.zeros(14, dtype=np.float32)
        act_hist = []
        prev_t = np.clip(d.qpos[act_qpos].copy(), j_lo, j_hi)
        prev_qm = d.qpos[act_qpos].copy() + enc_b
        us, zs = [], []
        cforce = np.zeros(6)
        rmat9 = np.zeros(9)

        for t in range(300):
            gyro = d.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
            mujoco.mju_quat2Mat(rmat9, d.qpos[3:7])
            pg = (R_b @ (rmat9.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]))).astype(np.float32)
            qm = d.qpos[act_qpos] + enc_b
            q_rel = (qm - home.ctrl).astype(np.float32)
            qd = ((qm - prev_qm) / 0.02 + rng.uniform(-0.15, 0.15, 14)).astype(np.float32)
            prev_qm = qm.copy()

            obs = np.concatenate([gyro, pg, q_rel, qd, last_act, np.zeros(3, dtype=np.float32)]).reshape(1, -1)
            act = sess.run(None, {in_name: obs})[0][0].astype(np.float32)
            last_act = act
            act_hist.append(act)
            ea = act_hist[-1 - delay_ticks] if len(act_hist) > delay_ticks else act_hist[0]

            raw_tgt = home.ctrl + ea
            max_windup = np.maximum(
                max_windup, np.maximum(np.maximum(0.0, raw_tgt - j_hi), np.maximum(0.0, j_lo - raw_tgt))
            )
            tgt = np.clip(np.clip(raw_tgt, j_lo, j_hi), prev_t - slew, prev_t + slew)
            tgt = np.clip(tgt, j_lo, j_hi)
            prev_t = tgt
            d.ctrl[:] = tgt

            for _ in range(10):
                qdn = d.qvel[act_qvel]
                m.actuator_forcerange[:, 0] = np.minimum(-tau_stall * np.clip(1.0 + qdn / 5.24, 0.0, 1.5), -0.05)
                m.actuator_forcerange[:, 1] = np.maximum(tau_stall * np.clip(1.0 - qdn / 5.24, 0.0, 1.5), 0.05)
                mujoco.mj_step(m, d)
                tau = d.actuator_force
                qdn = d.qvel[act_qvel]
                qn = d.qpos[act_qpos]
                peak_vel = max(peak_vel, float(np.max(np.abs(qdn))))
                peak_I = max(peak_I, float(np.sum(0.06 + 2.64 * (np.abs(tau) / 3.23))))
                at_lim = (qn <= j_lo + 0.015) | (qn >= j_hi - 0.015)
                lim_hits += at_lim.astype(int)
                lim_vel = np.maximum(lim_vel, np.where(at_lim, np.abs(qdn), 0.0))
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if c.geom1 == floor_gid or c.geom2 == floor_gid:
                        other = c.geom2 if c.geom1 == floor_gid else c.geom1
                        oname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        if "head" in oname:
                            peak_headF = max(peak_headF, float(cforce[0]))
                        elif "foot" in oname:
                            peak_footF = max(peak_footF, float(cforce[0]))

            us.append(float(d.sensordata[up_adr + 2]))
            zs.append(float(d.qpos[2]))
            if t >= 150:
                hold_Is.append(float(np.sum(0.06 + 2.64 * (np.abs(d.actuator_force) / 3.23))))

        if min(us[-100:]) > 0.85 and min(zs[-100:]) > 0.135:
            passed += 1
        end_knees.append(float(0.5 * (d.qpos[act_qpos[3]] + d.qpos[act_qpos[12]])))

    return dict(
        passed=passed,
        n=n,
        peak_I=peak_I,
        hold_I=float(np.mean(hold_Is)),
        peak_vel=peak_vel,
        headF=peak_headF,
        footF=peak_footF,
        knee_lim_pct=float(100.0 * 0.5 * (lim_hits[3] + lim_hits[12]) / (n * 3000)),
        max_hit_vel=float(np.max(lim_vel)),
        max_windup=float(np.max(max_windup)),
        end_knee=float(np.mean(end_knees)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--xml-dir", default=str(Path(__file__).resolve().parent.parent / "native" / "xmls"))
    ap.add_argument("--slew", type=float, default=0.075)
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    xml_dir = Path(args.xml_dir)
    print(f"=== Open Duck Mini V2 Hardware Pre-Flight Audit: {args.onnx} (slew={args.slew}) ===")
    for d_ticks in (0, 1, 2):
        r = run_eval(args.onnx, xml_dir, slew=args.slew, delay_ticks=d_ticks, n=args.trials, self_coll=False)
        print(
            f"  EXACT delay={d_ticks*20:2d}ms: PASS {r['passed']:2d}/{r['n']} ({100*r['passed']/r['n']:5.1f}%) | "
            f"PeakI={r['peak_I']:5.1f}A HoldI={r['hold_I']:4.2f}A | HeadF={r['headF']:5.1f}N FootF={r['footF']:5.1f}N | "
            f"PeakV={r['peak_vel']:4.2f} | KneeLim={r['knee_lim_pct']:4.1f}% HitV={r['max_hit_vel']:4.2f} | "
            f"Windup={r['max_windup']:4.2f}r | EndKnee={r['end_knee']:.3f}"
        )
    r_sc = run_eval(args.onnx, xml_dir, slew=args.slew, delay_ticks=1, n=args.trials, self_coll=True)
    print(
        f"  SELF-COLLISION ON (20ms): PASS {r_sc['passed']:2d}/{r_sc['n']} ({100*r_sc['passed']/r_sc['n']:5.1f}%) | "
        f"PeakI={r_sc['peak_I']:5.1f}A HoldI={r_sc['hold_I']:4.2f}A | HeadF={r_sc['headF']:5.1f}N"
    )


if __name__ == "__main__":
    main()
