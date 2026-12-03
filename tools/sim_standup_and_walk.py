# -*- coding: utf-8 -*-
"""Unified Open Duck Mini V2 StandUp (v12d 51-D) + Frozen Walk (101-D) Native Controller.

State Machine (50 Hz control loop):
  - WALK (policy_23347200.onnx, 101-D obs, action_scale=0.25, slew=0.1048 rad/tick)
      -> triggers STANDUP when projected_gravity[2] > -0.70 (tilt > ~45 deg) or z < 0.11m for 3 ticks.
  - STANDUP (policy_openduck_v12d_l4.onnx, 51-D obs, action_scale=1.0, slew=0.075 rad/tick + jnt clamp)
      -> triggers WALK once projected_gravity[2] < -0.93, z > 0.145m, |gyro_xy| < 0.8 rad/s for 25 ticks (0.5s).

Usage (WSL ~/microduck_rl/.venv/bin/python):
  End-to-end verification (prone -> standup -> walk -> push-fall -> re-standup -> walk):
      python tools/sim_standup_and_walk.py --test-e2e --gif standup_to_walk_v12d.gif
  Interactive MuJoCo viewer (Ctrl + Right-Drag to push robot over):
      python tools/sim_standup_and_walk.py --viewer
"""
import argparse
import os
import pickle
import time
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML_DIR = ROOT / "native" / "xmls"
DEFAULT_PRM_PKL = ROOT / "native" / "polynomial_coefficients.pkl"
DEFAULT_STANDUP_ONNX = ROOT / "policy_openduck_v12d_l4.onnx"
DEFAULT_WALK_ONNX = ROOT / "policy_23347200.onnx"


def load_standup_scene(xml_dir: Path) -> mujoco.MjModel:
    assets = {f: Path(r, f).read_bytes() for r, _, fs in os.walk(xml_dir) for f in fs}
    xml = (xml_dir / "scene_standup_flat.xml").read_text(encoding="utf-8")
    m = mujoco.MjModel.from_xml_string(xml, assets=assets)
    m.opt.timestep = 0.002
    return m


class DualPolicyDuckController:
    """50 Hz dual-policy finite-state controller for Open Duck Mini V2."""

    STANDUP_SLEW = 0.075   # 3.75 rad/s (required by v12d deployment contract)
    WALK_SLEW = 0.1048     # 5.24 rad/s (STS3215 nominal speed limit)

    def __init__(
        self,
        standup_onnx: Path = DEFAULT_STANDUP_ONNX,
        walk_onnx: Path = DEFAULT_WALK_ONNX,
        xml_dir: Path = DEFAULT_XML_DIR,
        prm_pkl: Path = DEFAULT_PRM_PKL,
        delay_ticks: int = 1,
    ):
        self.model = load_standup_scene(xml_dir)
        self.data = mujoco.MjData(self.model)
        self.decimation = 10
        self.delay_ticks = delay_ticks

        self.standup_sess = ort.InferenceSession(str(standup_onnx), providers=["CPUExecutionProvider"])
        self.standup_in = self.standup_sess.get_inputs()[0].name
        self.walk_sess = ort.InferenceSession(str(walk_onnx), providers=["CPUExecutionProvider"])
        self.walk_in = self.walk_sess.get_inputs()[0].name

        with open(prm_pkl, "rb") as f:
            prm = pickle.load(f)
        first = prm[next(iter(prm))]
        self.nb_steps_in_period = int(first["period"] * first["fps"])

        home = self.model.keyframe("home")
        self.home_qpos = home.qpos.copy()
        self.default_ctrl = home.ctrl.astype(np.float64).copy()

        self.nu = self.model.nu
        act_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.actuator(k).name) for k in range(self.nu)]
        self.act_qpos = [int(self.model.jnt_qposadr[j]) for j in act_jids]
        self.act_qvel = [int(self.model.jnt_dofadr[j]) for j in act_jids]
        self.j_lo = np.array([self.model.jnt_range[j, 0] for j in act_jids], dtype=np.float64)
        self.j_hi = np.array([self.model.jnt_range[j, 1] for j in act_jids], dtype=np.float64)

        self.gyro_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
        self.accel_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "accelerometer")]
        self.up_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]
        self.foot1_id = self.data.body("foot_assembly").id
        self.foot2_id = self.data.body("foot_assembly_2").id
        self.floor_id = self.data.body("floor").id

        self.reset_standing()

    def _reset_buffers(self, state: str):
        self.state = state
        cur_q = np.clip(self.data.qpos[self.act_qpos].copy(), self.j_lo, self.j_hi)
        self.prev_target = cur_q.copy()
        self.walk_motor_targets = cur_q.copy()
        self.last_standup_act = np.zeros(self.nu, dtype=np.float32)
        self.standup_hist = []
        self.last_act = np.zeros(self.nu, dtype=np.float32)
        self.lla = np.zeros(self.nu, dtype=np.float32)
        self.llla = np.zeros(self.nu, dtype=np.float32)
        self.imitation_i = 0
        self.imitation_phase = np.zeros(2, dtype=np.float32)
        self.fall_ticks = 0
        self.stable_ticks = 0

    def reset_standing(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[2] = 0.165
        self.data.ctrl[:] = self.default_ctrl
        mujoco.mj_forward(self.model, self.data)
        self._reset_buffers("WALK")

    def reset_prone(self, pitch_deg: float = 100.0, roll_deg: float = 12.0, tuck: float = 0.6):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        p = np.deg2rad(pitch_deg)
        r = np.deg2rad(roll_deg)
        w1, x1, y1, z1 = np.cos(0.5 * p), 0.0, np.sin(0.5 * p), 0.0
        cr, sr = np.cos(0.5 * r), np.sin(0.5 * r)
        self.data.qpos[3:7] = [w1 * cr - x1 * sr, w1 * sr + x1 * cr, y1 * cr + z1 * sr, z1 * cr - y1 * sr]
        self.data.qpos[2] = 0.22
        for idx, off in zip([2, 3, 4, 11, 12, 13], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
            self.data.qpos[self.act_qpos[idx]] = np.clip(
                self.default_ctrl[idx] + off * tuck, self.j_lo[idx] + 0.02, self.j_hi[idx] - 0.02
            )
        self.data.ctrl[:] = self.data.qpos[self.act_qpos]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        self._reset_buffers("STANDUP")

    def _projected_gravity(self) -> np.ndarray:
        rmat9 = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat9, self.data.qpos[3:7])
        return (rmat9.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

    def _feet_contacts(self) -> np.ndarray:
        c1 = c2 = False
        for i in range(self.data.ncon):
            g1 = self.model.geom_bodyid[self.data.contact[i].geom1]
            g2 = self.model.geom_bodyid[self.data.contact[i].geom2]
            if {g1, g2} == {self.foot1_id, self.floor_id}:
                c1 = True
            elif {g1, g2} == {self.foot2_id, self.floor_id}:
                c2 = True
        return np.array([float(c1), float(c2)], dtype=np.float32)

    def step(self, vx: float = 0.15, vy: float = 0.0, wz: float = 0.0, standup_only: bool = False) -> str:
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)
        pg = self._projected_gravity()
        z = float(self.data.qpos[2])

        # State transitions
        if self.state == "WALK":
            if pg[2] > -0.70 or z < 0.11:
                self.fall_ticks += 1
            else:
                self.fall_ticks = 0
            if self.fall_ticks >= 3:
                self.state = "STANDUP"
                self.last_standup_act[:] = 0.0
                self.standup_hist.clear()
                self.stable_ticks = 0
        elif self.state == "STANDUP" and not standup_only:
            if pg[2] < -0.93 and z > 0.145 and np.max(np.abs(gyro[:2])) < 0.8:
                self.stable_ticks += 1
            else:
                self.stable_ticks = 0
            if self.stable_ticks >= 25:
                self.state = "WALK"
                self.last_act[:] = 0.0
                self.lla[:] = 0.0
                self.llla[:] = 0.0
                self.imitation_i = 0
                self.imitation_phase[:] = 0.0
                self.walk_motor_targets = self.prev_target.copy()
                self.fall_ticks = 0

        q = self.data.qpos[self.act_qpos].astype(np.float32)
        qd = self.data.qvel[self.act_qvel].astype(np.float32)

        if self.state == "STANDUP":
            obs = np.concatenate([
                gyro,
                pg,
                q - self.default_ctrl.astype(np.float32),
                qd,
                self.last_standup_act,
                np.zeros(3, dtype=np.float32),
            ]).astype(np.float32).reshape(1, -1)
            act = self.standup_sess.run(None, {self.standup_in: obs})[0][0].astype(np.float32)
            self.last_standup_act = act
            self.standup_hist.append(act)
            ea = self.standup_hist[-1 - self.delay_ticks] if len(self.standup_hist) > self.delay_ticks else self.standup_hist[0]
            raw_tgt = np.clip(self.default_ctrl + ea * 1.0, self.j_lo, self.j_hi)
            tgt = np.clip(raw_tgt, self.prev_target - self.STANDUP_SLEW, self.prev_target + self.STANDUP_SLEW)
            tgt = np.clip(tgt, self.j_lo, self.j_hi)
        else:
            self.imitation_i = (self.imitation_i + 1) % self.nb_steps_in_period
            phase = self.imitation_i / self.nb_steps_in_period * 2.0 * np.pi
            self.imitation_phase = np.array([np.cos(phase), np.sin(phase)], dtype=np.float32)
            accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3].astype(np.float32).copy()
            accel[0] += 1.3
            cmd = np.array([vx, vy, wz, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            obs = np.concatenate([
                gyro,
                accel,
                cmd,
                q - self.default_ctrl.astype(np.float32),
                qd * 0.05,
                self.last_act,
                self.lla,
                self.llla,
                self.walk_motor_targets.astype(np.float32),
                self._feet_contacts(),
                self.imitation_phase,
            ]).astype(np.float32).reshape(1, -1)
            act = self.walk_sess.run(None, {self.walk_in: obs})[0][0].astype(np.float32)
            self.llla, self.lla, self.last_act = self.lla.copy(), self.last_act.copy(), act
            raw_tgt = self.default_ctrl + act * 0.25
            tgt = np.clip(raw_tgt, self.prev_target - self.WALK_SLEW, self.prev_target + self.WALK_SLEW)
            self.walk_motor_targets = tgt.copy()

        self.prev_target = tgt.copy()
        self.data.ctrl[:] = tgt
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        return self.state


def run_e2e_test(ctrl: DualPolicyDuckController, gif_path: str = ""):
    ctrl.reset_prone(pitch_deg=102.0, roll_deg=14.0, tuck=0.65)
    frames = []
    renderer = None
    cam = None
    if gif_path:
        import imageio.v2 as imageio
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(ctrl.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.distance = 0.85
        cam.azimuth = 135.0
        cam.elevation = -18.0

    transitions = []
    prev_state = ctrl.state
    xy_at_walk1 = None
    xy_before_shove = None
    xy_at_walk2 = None

    # 18s episode (900 ticks @ 50Hz):
    #   0..~2s: Prone -> StandUp (v12d) -> switch to WALK
    #   ~2..7s: Walk forward (vx=0.15)
    #   t=350 (7.0s): Apply forward-diagonal trip impulse to knock robot down!
    #   ~7..9s: Auto detect fall -> StandUp (v12d) -> switch back to WALK
    #   ~9..18s: Continue walking
    for t in range(900):
        st = ctrl.step(vx=0.15, vy=0.0, wz=0.0)
        if st != prev_state:
            transitions.append((t * 0.02, prev_state, st, float(ctrl.data.qpos[2]), float(ctrl.data.sensordata[ctrl.up_adr + 2])))
            if st == "WALK" and xy_at_walk1 is None:
                xy_at_walk1 = ctrl.data.qpos[:2].copy()
            elif st == "WALK" and xy_at_walk1 is not None:
                xy_at_walk2 = ctrl.data.qpos[:2].copy()
            prev_state = st

        if t == 350:
            xy_before_shove = ctrl.data.qpos[:2].copy()
            ctrl.data.qvel[0] += 1.25
            ctrl.data.qvel[1] += 0.25
            ctrl.data.qvel[4] += 4.5  # forward trip torque impulse

        if renderer is not None and t % 3 == 0:
            cam.lookat[:] = [float(ctrl.data.qpos[0]), float(ctrl.data.qpos[1]), 0.14]
            renderer.update_scene(ctrl.data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        import imageio.v2 as imageio
        imageio.mimsave(gif_path, frames, fps=20, loop=0)
        print(f"Saved E2E GIF: {gif_path} ({len(frames)} frames)")

    xy_end = ctrl.data.qpos[:2].copy()
    print("=== E2E Prone -> v12d StandUp -> Walk -> Trip Fall -> Re-StandUp -> Walk ===")
    for ts, s0, s1, hz, hu in transitions:
        print(f"  t={ts:5.2f}s : {s0:7s} -> {s1:7s} (z={hz:.3f}m, u={hu:+.3f})")
    d1 = float(np.linalg.norm(xy_before_shove - xy_at_walk1)) if xy_at_walk1 is not None else 0.0
    d2 = float(np.linalg.norm(xy_end - xy_at_walk2)) if xy_at_walk2 is not None else 0.0
    print(f"  Walk leg 1 distance : {d1:.2f} m")
    print(f"  Walk leg 2 distance : {d2:.2f} m")
    print(f"  Final state         : {ctrl.state} | z={ctrl.data.qpos[2]:.3f}m | u={ctrl.data.sensordata[ctrl.up_adr+2]:+.3f}")
    assert len(transitions) >= 3 and ctrl.state == "WALK" and ctrl.data.sensordata[ctrl.up_adr + 2] > 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standup-onnx", default=str(DEFAULT_STANDUP_ONNX))
    ap.add_argument("--walk-onnx", default=str(DEFAULT_WALK_ONNX))
    ap.add_argument("--xml-dir", default=str(DEFAULT_XML_DIR))
    ap.add_argument("--prm", default=str(DEFAULT_PRM_PKL))
    ap.add_argument("--test-e2e", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--prone-start", action="store_true")
    ap.add_argument("--standup-only", action="store_true")
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--gif", default="")
    args = ap.parse_args()

    ctrl = DualPolicyDuckController(
        standup_onnx=Path(args.standup_onnx),
        walk_onnx=Path(args.walk_onnx),
        xml_dir=Path(args.xml_dir),
        prm_pkl=Path(args.prm),
    )
    if args.test_e2e:
        run_e2e_test(ctrl, gif_path=args.gif)
    elif args.viewer:
        import mujoco.viewer
        if args.prone_start or args.standup_only:
            ctrl.reset_prone()
        print("MuJoCo Viewer 已启动！提示：按住 Ctrl + 鼠标右键拖动鸭子可施加强力推倒，松手看它自动爬起！")
        with mujoco.viewer.launch_passive(ctrl.model, ctrl.data) as v:
            while v.is_running():
                t0 = time.time()
                ctrl.step(vx=args.vx, vy=args.vy, wz=args.wz, standup_only=args.standup_only)
                v.sync()
                time.sleep(max(0.0, 0.02 - (time.time() - t0)))
        os._exit(0)  # Avoid WSLg X11 atexit hang when closing viewer window


if __name__ == "__main__":
    main()
