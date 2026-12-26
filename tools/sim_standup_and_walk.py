# -*- coding: utf-8 -*-
"""Unified Open Duck Mini V2 StandUp (v12d 51-D) + Walk Native MuJoCo Controller.

Shares 100% of its 50 Hz control brain (``deploy.dual_policy_core.DualPolicyCore``) with the
Raspberry Pi hardware runner (``deploy/pi_run_duck.py``), using pure robot proprioception:
  - 5-DoF leg forward-kinematics trunk height ``estimate_trunk_z(q, pg)`` (no world qpos[2] cheat)
  - Magnetometer-free ZYX yaw-rate integration from ``(gyro, pg)`` (no world qpos[3:7] cheat)
  - FLIP (4-waypoint supine/side roll-over reflex) <-> STANDUP (v12d_l4) <-> WALK (omni_v11_s18)
  - Scripted standing head control (observation masking + dual-tier slew) + Plan A slow-turn loop
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.dual_policy_core import DualPolicyCore  # noqa: E402

DEFAULT_XML_DIR = ROOT / "native" / "xmls"
DEFAULT_PRM_PKL = ROOT / "native" / "polynomial_coefficients.pkl"
DEFAULT_STANDUP_ONNX = ROOT / "policy_openduck_v12d_l4.onnx"
DEFAULT_WALK_ONNX = ROOT / "policy_openduck_walk_omni_v11_s18_model_7600.onnx"


def load_standup_scene(xml_dir: Path) -> mujoco.MjModel:
    assets = {f: Path(r, f).read_bytes() for r, _, fs in os.walk(xml_dir) for f in fs}
    xml = (xml_dir / "scene_standup_flat.xml").read_text(encoding="utf-8")
    m = mujoco.MjModel.from_xml_string(xml, assets=assets)
    m.opt.timestep = 0.002
    return m


class DualPolicyDuckController(DualPolicyCore):
    """50 Hz MuJoCo simulation wrapper around hardware-identical ``DualPolicyCore``."""

    def __init__(
        self,
        standup_onnx: Path = DEFAULT_STANDUP_ONNX,
        walk_onnx: Path = DEFAULT_WALK_ONNX,
        xml_dir: Path = DEFAULT_XML_DIR,
        prm_pkl: Path = DEFAULT_PRM_PKL,
        delay_ticks: int = 1,
        heading_hold: bool = True,
        yaw_cmd_scale: float = None,
    ):
        self.model = load_standup_scene(xml_dir)
        self.data = mujoco.MjData(self.model)
        self.decimation = 10

        home = self.model.keyframe("home")
        self.home_qpos = home.qpos.copy()
        default_ctrl = home.ctrl.astype(np.float64).copy()

        nu = self.model.nu
        act_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.actuator(k).name)
            for k in range(nu)
        ]
        self.act_qpos = [int(self.model.jnt_qposadr[j]) for j in act_jids]
        self.act_qvel = [int(self.model.jnt_dofadr[j]) for j in act_jids]
        j_lo = np.array([self.model.jnt_range[j, 0] for j in act_jids], dtype=np.float64)
        j_hi = np.array([self.model.jnt_range[j, 1] for j in act_jids], dtype=np.float64)

        self.gyro_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
        self.accel_adr = self.model.sensor_adr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "accelerometer")
        ]
        self.up_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]
        self.foot1_id = self.data.body("foot_assembly").id
        self.foot2_id = self.data.body("foot_assembly_2").id
        self.floor_id = self.data.body("floor").id

        super().__init__(
            standup_onnx=standup_onnx,
            walk_onnx=walk_onnx,
            prm_pkl=prm_pkl,
            default_ctrl=default_ctrl,
            j_lo=j_lo,
            j_hi=j_hi,
            control_dt=self.decimation * self.model.opt.timestep,
            delay_ticks=delay_ticks,
            heading_hold=heading_hold,
            yaw_cmd_scale=yaw_cmd_scale,
        )
        self.reset_standing()

    def _reset_buffers(self, state: str):
        self._init_core_buffers(self.data.qpos[self.act_qpos], state=state)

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
        self.data.qpos[3:7] = [
            w1 * cr - x1 * sr,
            w1 * sr + x1 * cr,
            y1 * cr + z1 * sr,
            z1 * cr - y1 * sr,
        ]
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

    def step(
        self,
        vx: float = 0.15,
        vy: float = 0.0,
        wz: float = 0.0,
        standup_only: bool = False,
        head_cmd: Optional[np.ndarray] = None,
    ) -> str:
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)
        pg = self._projected_gravity()
        q = self.data.qpos[self.act_qpos].astype(np.float32)
        qd = self.data.qvel[self.act_qvel].astype(np.float32)
        accel = None
        fc = None
        if not self.walk_is_velocity:
            accel = self.data.sensordata[self.accel_adr : self.accel_adr + 3].astype(np.float32).copy()
            accel[0] += 1.3
            fc = self._feet_contacts()

        w, x, y, zq = self.data.qpos[3:7]
        yaw_6axis = math.atan2(2.0 * (w * zq + x * y), 1.0 - 2.0 * (y * y + zq * zq))

        tgt, state = self.compute_target(
            gyro=gyro,
            pg=pg,
            q=q,
            qd=qd,
            vx=vx,
            vy=vy,
            wz=wz,
            standup_only=standup_only,
            head_cmd=head_cmd,
            yaw_meas=yaw_6axis,
            feet_contacts=fc,
            accel_legacy=accel,
        )
        self.data.ctrl[:] = tgt
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        return state


def run_e2e_test(ctrl: DualPolicyDuckController, gif_path: str = ""):
    ctrl.reset_prone(pitch_deg=102.0, roll_deg=14.0, tuck=0.65)
    frames = []
    renderer = None
    cam = None
    if gif_path:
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

    for t in range(900):
        st = ctrl.step(vx=0.15, vy=0.0, wz=0.0)
        if st != prev_state:
            transitions.append(
                (t * 0.02, prev_state, st, float(ctrl.data.qpos[2]), float(ctrl.data.sensordata[ctrl.up_adr + 2]))
            )
            if st == "WALK" and xy_at_walk1 is None:
                xy_at_walk1 = ctrl.data.qpos[:2].copy()
            elif st == "WALK" and xy_at_walk1 is not None:
                xy_at_walk2 = ctrl.data.qpos[:2].copy()
            prev_state = st

        if t == 350:
            xy_before_shove = ctrl.data.qpos[:2].copy()
            ctrl.data.qvel[0] += 1.25
            ctrl.data.qvel[1] += 0.25
            ctrl.data.qvel[4] += 4.5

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
    print(
        f"  Final state         : {ctrl.state} | z={ctrl.data.qpos[2]:.3f}m | u={ctrl.data.sensordata[ctrl.up_adr+2]:+.3f}"
    )
    qw, qx, qy, qz = ctrl.data.qpos[3:7]
    roll = math.degrees(math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx)))))
    print(f"  Final trunk roll/pitch: {roll:+.1f} / {pitch:+.1f} deg")
    ok = len(transitions) >= 3 and ctrl.state == "WALK" and ctrl.data.sensordata[ctrl.up_adr + 2] > 0.90
    assert ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standup-onnx", default=str(DEFAULT_STANDUP_ONNX))
    ap.add_argument("--walk-onnx", default=str(DEFAULT_WALK_ONNX))
    ap.add_argument("--xml-dir", default=str(DEFAULT_XML_DIR))
    ap.add_argument("--prm", default=str(DEFAULT_PRM_PKL))
    ap.add_argument(
        "--no-heading-hold",
        action="store_true",
        help="Disable the heading-hold loop of the omni velocity policy (raw stick yaw rate)",
    )
    ap.add_argument(
        "--yaw-scale",
        type=float,
        default=None,
        help="Yaw-rate calibration factor applied to the stick (default: calibrated for the default policy)",
    )
    ap.add_argument("--test-e2e", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--prone-start", action="store_true")
    ap.add_argument("--supine-start", action="store_true")
    ap.add_argument("--standup-only", action="store_true")
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--gif", default="")
    ap.add_argument("--web", action="store_true", help="Enable phone/browser WebSocket teleop server")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--web-open", action="store_true", help="Also open browser preview on PC")
    args = ap.parse_args()

    ctrl = DualPolicyDuckController(
        standup_onnx=Path(args.standup_onnx),
        walk_onnx=Path(args.walk_onnx),
        xml_dir=Path(args.xml_dir),
        prm_pkl=Path(args.prm),
        heading_hold=not args.no_heading_hold,
        yaw_cmd_scale=args.yaw_scale,
    )
    if args.test_e2e:
        run_e2e_test(ctrl, gif_path=args.gif)
    elif args.viewer:
        import mujoco.viewer

        web = None
        paused = False
        standup_only = bool(args.standup_only)
        torque_on = True
        if args.web:
            try:
                from web_teleop.web_controller import WebController, get_lan_ips
            except ImportError:
                runtime_pkg = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime"
                if str(runtime_pkg) not in sys.path:
                    sys.path.insert(0, str(runtime_pkg))
                from mini_bdx_runtime.web_controller import WebController, get_lan_ips

            web = WebController(host="0.0.0.0", port=args.web_port, preview_mode=True)
            print("=" * 64)
            print("  Open Duck Mini V2 · 手机网页遥控 3D MuJoCo 仿真已启动")
            print("=" * 64)
            print(f"  本机地址 : http://127.0.0.1:{web.port}")
            for ip in get_lan_ips():
                print(f"  手机扫码/访问 : http://{ip}:{web.port}")
            print("  提示: 手机横屏推动左/右摇杆即可实时操控 3D 鸭子；点「模拟摔倒」测试自动爬起！")
            print("        点「Y 头部」切换到站姿动头（偏航 ±2.5 rad），再点一次回到行走")
            print("        点「🔊 B 音效」随机播放魔性鸭叫（可在「天线·透视」切手机/电脑/双端响）")
            print("=" * 64, flush=True)
            if args.web_open:
                import webbrowser

                webbrowser.open(f"http://127.0.0.1:{web.port}")

            pc_sounds: dict = {}
            pc_sound_paths: dict = {}
            for sdir in web.sound_dirs:
                for wav in sorted(sdir.glob("*.wav")):
                    if wav.name not in pc_sound_paths:
                        pc_sound_paths[wav.name] = wav
            try:
                import pygame

                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                for name, wav in pc_sound_paths.items():
                    pc_sounds[name] = pygame.mixer.Sound(str(wav))
                print(f"[Audio] PC 端已就绪 (pygame)，预加载 {len(pc_sounds)} 条音效", flush=True)
            except Exception:
                if sys.platform == "win32" and pc_sound_paths:
                    print(f"[Audio] PC 端已就绪 (Windows 原生音频)，发现 {len(pc_sound_paths)} 条音效", flush=True)
                else:
                    print("[Audio] PC 端音频未启用（不影响手机/浏览器端发声）", flush=True)

            def _play_pc_clip(name: str) -> None:
                snd = pc_sounds.get(name)
                if snd is not None:
                    try:
                        snd.play()
                        return
                    except Exception:
                        pass
                wav = pc_sound_paths.get(name)
                if wav is not None and sys.platform == "win32":
                    try:
                        import winsound

                        winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
                    except Exception:
                        pass
        else:
            def _play_pc_clip(name: str) -> None:
                del name

        if args.supine_start:
            ctrl.reset_prone(pitch_deg=-90.0, roll_deg=0.0, tuck=0.5)
        elif args.prone_start or standup_only:
            ctrl.reset_prone()
        print("MuJoCo Viewer 已启动！提示：按住 Ctrl + 鼠标右键拖动鸭子可施加强力推倒，松手看它自动爬起！")
        prev_sim_state = ctrl.state
        last_fall_sfx_t = -10.0
        last_stand_sfx_t = -10.0
        loop_hz_ema = 50.0
        try:
            with mujoco.viewer.launch_passive(ctrl.model, ctrl.data) as v:
                while v.is_running():
                    t0 = time.time()
                    if web is not None:
                        cmds, btns, _, _ = web.get_last_command()
                        actions = web.pop_pending_actions()
                        if "estop" in actions:
                            paused = True
                            print("[Web] E-STOP 已触发（幂等暂停）", flush=True)
                        elif "resume" in actions:
                            paused = False
                            if not torque_on:
                                torque_on = True
                                ctrl.model.actuator_gainprm[:, 0] = 13.37
                                ctrl.model.actuator_biasprm[:, 1] = -13.37
                                ctrl._reset_buffers("STANDUP")
                            print("[Web] 恢复运行", flush=True)
                        elif btns.A.triggered:
                            paused = not paused
                            if not paused and not torque_on:
                                torque_on = True
                                ctrl.model.actuator_gainprm[:, 0] = 13.37
                                ctrl.model.actuator_biasprm[:, 1] = -13.37
                                ctrl._reset_buffers("STANDUP")
                            print(f"[Web] E-STOP / 暂停 -> {paused}", flush=True)
                        if "torque_off" in actions:
                            paused = True
                            torque_on = False
                            ctrl.model.actuator_gainprm[:, 0] = 0.0
                            ctrl.model.actuator_biasprm[:, 1] = 0.0
                            print("[Web] 软卸力已触发 (Torque OFF)", flush=True)
                        if "toggle_standup_only" in actions:
                            standup_only = not standup_only
                            print(f"[Safety] 仅起立不走安全锁 -> {standup_only}", flush=True)
                        if "toggle_flip" in actions:
                            ctrl.allow_flip = not ctrl.allow_flip
                            print(f"[Safety] 仰卧翻身反射 -> {ctrl.allow_flip}", flush=True)
                        if "sim_fall" in actions:
                            paused = False
                            if not torque_on:
                                torque_on = True
                                ctrl.model.actuator_gainprm[:, 0] = 13.37
                                ctrl.model.actuator_biasprm[:, 1] = -13.37
                            ctrl.data.qvel[0] += 1.25
                            ctrl.data.qvel[1] += 0.25
                            ctrl.data.qvel[4] += 4.5
                            if t0 - last_fall_sfx_t > 1.8:
                                last_fall_sfx_t = t0
                                web.trigger_action_sound("fall")
                            print("[Web] 触发推倒测试冲量！", flush=True)
                        if "sim_stand" in actions:
                            paused = False
                            torque_on = True
                            ctrl.model.actuator_gainprm[:, 0] = 13.37
                            ctrl.model.actuator_biasprm[:, 1] = -13.37
                            ctrl.reset_standing()
                            print("[Web] 重置站立姿态", flush=True)
                        if not paused and torque_on:
                            ctrl.step(
                                vx=float(cmds[0]),
                                vy=float(cmds[1]),
                                wz=float(cmds[2]),
                                standup_only=standup_only,
                                head_cmd=(cmds[3:7].astype(np.float64) if web.head_control_mode else None),
                            )
                            if prev_sim_state == "WALK" and ctrl.state in ("STANDUP", "FLIP"):
                                if t0 - last_fall_sfx_t > 1.8:
                                    last_fall_sfx_t = t0
                                    web.trigger_action_sound("fall")
                            elif prev_sim_state in ("STANDUP", "FLIP") and ctrl.state == "WALK":
                                if t0 - last_stand_sfx_t > 1.5:
                                    last_stand_sfx_t = t0
                                    web.trigger_action_sound("standup")
                            prev_sim_state = ctrl.state
                        elif not torque_on:
                            for _ in range(ctrl.decimation):
                                mujoco.mj_step(ctrl.model, ctrl.data)
                        for wav_name in web.pop_pending_pc_sounds():
                            _play_pc_clip(wav_name)
                        w, x, y, zq = ctrl.data.qpos[3:7]
                        roll_deg = float(np.degrees(np.arctan2(2.0 * (w * x + y * zq), 1.0 - 2.0 * (x * x + y * y))))
                        pitch_deg = float(np.degrees(np.arcsin(np.clip(2.0 * (w * y - zq * x), -1.0, 1.0))))
                        u = float(ctrl.data.sensordata[ctrl.up_adr + 2])
                        web.update_telemetry(
                            state=("LIMP" if not torque_on else ("STANDUP" if ctrl.state == "FLIP" else ctrl.state)),
                            paused=paused,
                            z=round(float(ctrl.last_z_est), 3),
                            u=round(u, 3),
                            pitch_deg=round(pitch_deg, 1),
                            roll_deg=round(roll_deg, 1),
                            vx_cmd=round(float(cmds[0]), 3),
                            vy_cmd=round(float(cmds[1]), 3),
                            wz_cmd=round(float(cmds[2]), 3),
                            control_hz=round(loop_hz_ema, 1),
                            battery_v=7.95,
                            torque_on=torque_on,
                            standup_only=standup_only,
                            allow_flip=ctrl.allow_flip,
                        )
                    else:
                        ctrl.step(vx=args.vx, vy=args.vy, wz=args.wz, standup_only=standup_only)
                    v.sync()
                    time.sleep(max(0.0, 0.02 - (time.time() - t0)))
                    loop_hz_ema = 0.9 * loop_hz_ema + 0.1 * (1.0 / max(time.time() - t0, 1e-4))
        finally:
            if web is not None:
                web.stop()
        os._exit(0)


if __name__ == "__main__":
    main()
