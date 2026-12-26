# -*- coding: utf-8 -*-
"""Evaluate mjlab-trained Open Duck Mini V2 standup ONNX in native CPU MuJoCo."""
import argparse
import os
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort


def load_scene(xml_dir: Path, scene_name: str):
    assets = {}
    for r, _, fs in os.walk(xml_dir):
        for f in fs:
            assets[f] = Path(r, f).read_bytes()
    xml = (xml_dir / scene_name).read_text(encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml, assets=assets)


def eval_policy(
    onnx_path: str,
    n_prone: int = 20,
    n_stand: int = 5,
    seconds: float = 6.0,
    xml_dir_path: str = "",
    gif_path: str = "",
    slew: float = 0.075,
    delay_ticks: int = 1,
):
    xml_dir = Path(xml_dir_path) if xml_dir_path else (Path(__file__).resolve().parent.parent / "native" / "xmls")
    m = load_scene(xml_dir, "scene_standup_flat.xml")
    m.opt.timestep = 0.002
    decimation = 10

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    print(f"ONNX: {onnx_path} | input={in_name} shape={sess.get_inputs()[0].shape} | slew={slew} delay={delay_ticks*20}ms")

    home = m.keyframe("home")
    act_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name) for k in range(m.nu)]
    act_qpos = [int(m.jnt_qposadr[j]) for j in act_jids]
    act_qvel = [int(m.jnt_dofadr[j]) for j in act_jids]
    j_lo = np.array([m.jnt_range[j, 0] for j in act_jids])
    j_hi = np.array([m.jnt_range[j, 1] for j in act_jids])
    gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
    up_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]

    rng = np.random.default_rng(42)
    ticks = int(seconds / (m.opt.timestep * decimation))

    def run_one(mode: str):
        d = mujoco.MjData(m)
        d.qpos[:] = home.qpos
        if mode == "prone":
            ang = float(rng.uniform(np.deg2rad(85), np.deg2rad(115)))
            tuck = float(rng.uniform(0.0, 1.0))
            yaw = float(rng.uniform(-np.pi, np.pi))
            q_yaw = np.array([np.cos(0.5 * yaw), 0, 0, np.sin(0.5 * yaw)])
            q_pitch = np.array([np.cos(0.5 * ang), 0, np.sin(0.5 * ang), 0])
            w1, x1, y1, z1 = q_yaw
            w2, x2, y2, z2 = q_pitch
            d.qpos[3:7] = [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
            d.qpos[2] = 0.22
            for adr, off in zip([9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
                d.qpos[adr] += off * tuck
            d.ctrl[:] = d.qpos[act_qpos]
            mujoco.mj_forward(m, d)
            for _ in range(300):  # natural drop settle 0.6s
                mujoco.mj_step(m, d)
        else:
            d.qpos[2] = 0.165
            d.ctrl[:] = home.ctrl
            mujoco.mj_forward(m, d)

        last_act = np.zeros(m.nu, dtype=np.float32)
        act_hist = []
        prev_target = np.clip(d.qpos[act_qpos].copy(), j_lo, j_hi)
        cmd = np.zeros(3, dtype=np.float32)
        us, zs, peak_tau = [], [], 0.0
        for _ in range(ticks):
            gyro = d.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
            # projected_gravity = R_root^T @ [0, 0, -1] (exact match to mjlab asset.data.projected_gravity_b)
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, d.qpos[3:7])
            rmat = rmat.reshape(3, 3)
            proj_grav = (rmat.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_rel = (d.qpos[act_qpos] - home.ctrl).astype(np.float32)
            qd = d.qvel[act_qvel].astype(np.float32)
            obs = np.concatenate([gyro, proj_grav, q_rel, qd, last_act, cmd]).reshape(1, -1)
            act = sess.run(None, {in_name: obs})[0][0].astype(np.float32)
            last_act = act
            act_hist.append(act)
            ea = act_hist[-1 - delay_ticks] if len(act_hist) > delay_ticks else act_hist[0]
            raw_tgt = np.clip(home.ctrl + ea * 1.0, j_lo, j_hi)
            if slew > 0.0:
                target = np.clip(raw_tgt, prev_target - slew, prev_target + slew)
            else:
                target = raw_tgt
            prev_target = target
            d.ctrl[:] = target
            for _ in range(decimation):
                mujoco.mj_step(m, d)
                peak_tau = max(peak_tau, float(np.max(np.abs(d.actuator_force))))
            us.append(float(d.sensordata[up_adr + 2]))
            zs.append(float(d.qpos[2]))

        us = np.array(us)
        zs = np.array(zs)
        # Strict hold: last 2.0s (100 ticks) mean u > 0.85 and mean z > 0.135
        end_u = float(np.mean(us[-100:]))
        end_z = float(np.mean(zs[-100:]))
        ok = (end_u > 0.85) and (end_z > 0.135)
        return ok, float(np.max(us)), end_u, float(np.max(zs)), end_z, peak_tau

    for mode, count in [("standing", n_stand), ("prone", n_prone)]:
        res = [run_one(mode) for _ in range(count)]
        wins = sum(r[0] for r in res)
        print(
            f"[{mode:8s}] {wins}/{count} ({100*wins/count:.1f}%) | "
            f"mean maxU={np.mean([r[1] for r in res]):+.3f}, mean endU={np.mean([r[2] for r in res]):+.3f}, "
            f"mean maxZ={np.mean([r[3] for r in res]):.3f}m, mean endZ={np.mean([r[4] for r in res]):.3f}m, "
            f"peakTau={np.max([r[5] for r in res]):.2f}Nm"
        )

    if gif_path:
        try:
            import imageio.v2 as imageio
            os.environ.setdefault("MUJOCO_GL", "egl")
            d = mujoco.MjData(m)
            d.qpos[:] = home.qpos
            ang = np.deg2rad(100.0)
            d.qpos[3:7] = [np.cos(0.5 * ang), 0.0, np.sin(0.5 * ang), 0.0]
            d.qpos[2] = 0.22
            for adr, off in zip([9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
                d.qpos[adr] += off * 0.7
            d.ctrl[:] = d.qpos[act_qpos]
            mujoco.mj_forward(m, d)
            for _ in range(300):
                mujoco.mj_step(m, d)
            renderer = mujoco.Renderer(m, height=360, width=480)
            cam = mujoco.MjvCamera()
            cam.distance = 0.75
            cam.azimuth = 135.0
            cam.elevation = -15.0
            frames = []
            last_act = np.zeros(m.nu, dtype=np.float32)
            act_hist = []
            prev_target = np.clip(d.qpos[act_qpos].copy(), j_lo, j_hi)
            cmd = np.zeros(3, dtype=np.float32)
            for tick in range(ticks):
                gyro = d.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
                rmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rmat, d.qpos[3:7])
                rmat = rmat.reshape(3, 3)
                proj_grav = (rmat.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                q_rel = (d.qpos[act_qpos] - home.ctrl).astype(np.float32)
                qd = d.qvel[act_qvel].astype(np.float32)
                obs = np.concatenate([gyro, proj_grav, q_rel, qd, last_act, cmd]).reshape(1, -1)
                act = sess.run(None, {in_name: obs})[0][0].astype(np.float32)
                last_act = act
                act_hist.append(act)
                ea = act_hist[-1 - delay_ticks] if len(act_hist) > delay_ticks else act_hist[0]
                raw_tgt = np.clip(home.ctrl + ea * 1.0, j_lo, j_hi)
                target = np.clip(raw_tgt, prev_target - slew, prev_target + slew) if slew > 0.0 else raw_tgt
                prev_target = target
                d.ctrl[:] = target
                for _ in range(decimation):
                    mujoco.mj_step(m, d)
                if tick % 2 == 0:
                    cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), max(0.08, float(d.qpos[2]) + 0.03)]
                    renderer.update_scene(d, camera=cam)
                    frames.append(renderer.render())
            renderer.close()
            imageio.mimsave(gif_path, frames, fps=25)
            print(f"Saved GIF: {gif_path} ({len(frames)} frames)")
        except Exception as e:
            print("GIF render skipped:", e)


if __name__ == "__main__":
    _root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default=str(_root / "policy_openduck_v12d_l4.onnx"))
    p.add_argument("--prone", type=int, default=20)
    p.add_argument("--stand", type=int, default=5)
    p.add_argument("--xml-dir", default=str(_root / "native" / "xmls"))
    p.add_argument("--gif", default="")
    p.add_argument("--slew", type=float, default=0.075)
    p.add_argument("--delay", type=int, default=1)
    args = p.parse_args()
    eval_policy(
        args.onnx,
        n_prone=args.prone,
        n_stand=args.stand,
        xml_dir_path=args.xml_dir,
        gif_path=args.gif,
        slew=args.slew,
        delay_ticks=args.delay,
    )
