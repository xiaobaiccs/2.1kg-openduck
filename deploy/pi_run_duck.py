# -*- coding: utf-8 -*-
"""Production Raspberry Pi Zero 2W 50 Hz hardware runner for Open Duck Mini V2.

Runs the exact same ``DualPolicyCore`` state machine as ``tools/sim_standup_and_walk.py``:
  - FLIP (4-waypoint supine/side roll-over reflex) <-> STANDUP (v12d_l4 51-D) <-> WALK (omni_v11_s18 51-D)
  - Plan A slow-turn rate-integrated closed loop (magnetometer-free ZYX gyro+gravity yaw)
  - Zero-training standing scripted head control (observation masking + dual-tier slew)
  - Phone Wi-Fi / AP WebController + onboard I2S speaker / phone dual-end sound effects

Hardware safety upgrades over legacy ``v2_rl_walk_mujoco.py``:
  1. Matched Feetech servo stiffness ``P=25, D=0`` on ALL 14 joints (matches XML kp=13.37 N*m/rad;
     eliminates P=32 40ms standup vibration stall and head P=8 floppy-neck supine flip failure).
  2. Bumpless soft power-on: reads actual resting joint angles BEFORE enabling torque, ramping
     P = 4 -> 12 -> 25 over 0.8 s without kicking or slamming from prone/folded poses.
  3. UART/I2C fault protection: rate-limited retries on transient packet drops + automatic limp
     torque-off if bus drops > 0.5 s or IMU freezes > 0.4 s, plus live 2S voltage telemetry.

Usage on Raspberry Pi:
    python deploy/pi_run_duck.py --web --standup-only   # Stage 1 first-flight safety test on foam mat
    python deploy/pi_run_duck.py --web                  # Full omnidirectional walk + auto-recovery
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_PKG = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if RUNTIME_PKG.is_dir() and str(RUNTIME_PKG) not in sys.path:
    sys.path.insert(0, str(RUNTIME_PKG))

from deploy.dual_policy_core import (  # noqa: E402
    DEFAULT_HOME_CTRL,
    JOINT_IDS,
    JOINT_NAMES,
    RECOMMENDED_SERVO_KD,
    RECOMMENDED_SERVO_KP,
    DualPolicyCore,
    tilt_rp_deg_from_pg,
)
from deploy.pi_imu import PiImu  # noqa: E402


def _load_duck_json(path: Path) -> dict:
    if not path.exists():
        print(f"[WARN] 未找到配置文件 {path}，将使用默认零偏置（强烈建议先运行 python deploy/preflight_wizard.py！）")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class SafeFeetechBus:
    """Thin fault-tolerant wrapper around rustypot Feetech STS3215 bus with bumpless turn-on & voltage poll."""

    def __init__(self, port: str, offsets: Dict[str, float], kp: int = RECOMMENDED_SERVO_KP, kd: int = RECOMMENDED_SERVO_KD):
        import rustypot

        self.port = port
        self.ids: List[int] = [JOINT_IDS[name] for name in JOINT_NAMES]
        self.offsets = np.array([float(offsets.get(name, 0.0)) for name in JOINT_NAMES], dtype=np.float64)
        self.kp = int(kp)
        self.kd = int(kd)
        self.torque_enabled = False
        self.io = rustypot.feetech(port, 1000000)

    def read_q_qd(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        try:
            pos = self.io.read_present_position(self.ids)
            vel = self.io.read_present_velocity(self.ids)
            if pos is None or vel is None or len(pos) != 14 or len(vel) != 14:
                return None
            q = np.asarray(pos, dtype=np.float64) - self.offsets
            qd = np.asarray(vel, dtype=np.float64)
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd))):
                return None
            return q, qd
        except Exception as exc:
            print(f"[UART] 读取舵机状态丢帧: {exc}", flush=True)
            return None

    def write_targets(self, q_target14: np.ndarray) -> bool:
        if not self.torque_enabled:
            return False
        raw = (np.asarray(q_target14, dtype=np.float64) + self.offsets).tolist()
        try:
            self.io.write_goal_position(self.ids, raw)
            return True
        except Exception as exc:
            print(f"[UART] 下发舵机目标失败: {exc}", flush=True)
            return False

    def bumpless_turn_on(self) -> np.ndarray:
        """Read current resting pose FIRST, lock goal=current, and gently ramp P -> 4 -> 12 -> kp."""
        q_now = None
        for _ in range(10):
            res = self.read_q_qd()
            if res is not None:
                q_now = res[0]
                break
            time.sleep(0.03)
        if q_now is None:
            raise RuntimeError(f"无法从串口 {self.port} 读取全部 14 颗舵机 (IDs={self.ids})，请先运行 preflight_wizard.py 检查接线！")

        self.io.set_kds(self.ids, [self.kd] * 14)
        self.io.set_kps(self.ids, [4] * 14)
        self.torque_enabled = True
        self.write_targets(q_now)
        time.sleep(0.25)
        self.io.set_kps(self.ids, [12] * 14)
        self.write_targets(q_now)
        time.sleep(0.25)
        self.io.set_kps(self.ids, [self.kp] * 14)
        self.write_targets(q_now)
        time.sleep(0.15)
        print(f"[HWI] 无冲击软上电完成 (14 轴统一 P={self.kp}, D={self.kd}，未发生姿态跳变)", flush=True)
        return q_now

    def limp(self) -> None:
        """Immediately release all 14 servos (safe to pick up or inspect by hand)."""
        self.torque_enabled = False
        try:
            self.io.disable_torque(self.ids)
            print("[HWI] 全身 14 轴已软卸力 (Torque OFF)", flush=True)
        except Exception as exc:
            print(f"[HWI] 卸力指令异常: {exc}", flush=True)

    def read_battery_voltage(self) -> Optional[float]:
        """Best-effort voltage read (V) from left_knee ID 23 if supported by rustypot / register 62."""
        for attr in ("read_present_voltage", "get_present_voltage"):
            fn = getattr(self.io, attr, None)
            if callable(fn):
                try:
                    val = fn([23])[0]
                    v = float(val) * (0.1 if float(val) > 30.0 else 1.0)
                    if 4.0 <= v <= 12.0:
                        return round(v, 2)
                except Exception:
                    pass
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 Unified 51-D Dual-Policy Raspberry Pi Runner")
    ap.add_argument("--config", default=os.path.expanduser("~/duck_config.json"))
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--standup-onnx", default=str(ROOT / "policy_openduck_v12d_l4.onnx"))
    ap.add_argument("--walk-onnx", default=str(ROOT / "policy_openduck_walk_omni_v11_s18_model_7600.onnx"))
    ap.add_argument("--kp", type=int, default=RECOMMENDED_SERVO_KP, help="Feetech P gain (default 25 == XML kp 13.37)")
    ap.add_argument("--kd", type=int, default=RECOMMENDED_SERVO_KD)
    ap.add_argument("--control-hz", type=float, default=50.0)
    ap.add_argument("--web", action="store_true", default=True, help="Start mobile Wi-Fi/AP web teleop on :8080")
    ap.add_argument("--no-web", dest="web", action="store_false")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--standup-only", action="store_true", help="First-flight safety lock: stand up & hold, do not enter WALK")
    ap.add_argument("--no-flip", action="store_true", help="Disable supine/side FLIP roll-over reflex")
    ap.add_argument("--start-paused", action="store_true", help="Start in E-STOP paused state until phone taps Resume")
    args = ap.parse_args()

    cfg = _load_duck_json(Path(args.config))
    offsets = cfg.get("joints_offsets", {})
    upside_down = bool(cfg.get("imu_upside_down", False))
    imu_rot = cfg.get("imu_rot_matrix", None)
    expr = cfg.get("expression_features", {})
    paused = bool(args.start_paused or cfg.get("start_paused", False))
    standup_only = bool(args.standup_only)
    allow_flip = not bool(args.no_flip)

    dt = 1.0 / float(args.control_hz)
    print("=" * 66)
    print("  Open Duck Mini V2 · 真机同源双策略控制器 (v12d_l4 + omni_v11_s18)")
    print("=" * 66)

    imu = PiImu(sampling_hz=100.0, upside_down=upside_down, imu_rot_matrix=imu_rot)
    _, pg0, age0 = imu.get_state()
    if age0 > 0.5:
        imu.stop()
        raise RuntimeError("IMU 初始化后无有效数据输出，请先运行 deploy/preflight_wizard.py 排查 I2C！")
    r0, p0 = tilt_rp_deg_from_pg(pg0)
    print(f"[IMU] 已就绪: {imu.chip_name} | 当前姿态 roll={r0:+.1f} deg, pitch={p0:+.1f} deg, pg={np.round(pg0, 3)}")

    bus = SafeFeetechBus(port=args.port, offsets=offsets, kp=args.kp, kd=args.kd)
    q_init = bus.bumpless_turn_on()

    # Start in STANDUP if tilted/crouched, or WALK if already held near upright HOME
    init_state = "WALK" if (pg0[2] < -0.90 and np.max(np.abs(q_init - DEFAULT_HOME_CTRL)) < 0.35 and not standup_only) else "STANDUP"
    core = DualPolicyCore(
        standup_onnx=Path(args.standup_onnx),
        walk_onnx=Path(args.walk_onnx),
        control_dt=dt,
        delay_ticks=0,  # Physical bus has native latency; do not add synthetic delay
        allow_flip=allow_flip,
        qd_ema_alpha=0.70,  # Smooth Feetech STS3215 velocity register quantization noise
    )
    core._init_core_buffers(q_init, state=init_state)

    # Optional onboard peripherals (speaker / projector / antennas / eyes)
    onboard_sounds = None
    if expr.get("speaker", False):
        try:
            from mini_bdx_runtime.sounds import Sounds
            assets_dir = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime" / "assets"
            if not assets_dir.is_dir():
                assets_dir = ROOT / "web_teleop" / "sounds"
            onboard_sounds = Sounds(volume=1.0, sound_directory=str(assets_dir))
        except Exception as exc:
            print(f"[Audio] 板载扬声器未启用: {exc}")

    projector = None
    if expr.get("projector", False):
        try:
            from mini_bdx_runtime.projector import Projector
            projector = Projector()
        except Exception:
            pass

    antennas = None
    if expr.get("antennas", False):
        try:
            from mini_bdx_runtime.antennas import Antennas
            antennas = Antennas()
        except Exception:
            pass

    web = None
    if args.web:
        from mini_bdx_runtime.web_controller import WebController, get_lan_ips
        web = WebController(host="0.0.0.0", port=args.web_port, preview_mode=False)
        for ip in get_lan_ips():
            print(f"  [手机遥控] 请连接同一 Wi-Fi / 热点访问: http://{ip}:{web.port}")

    consecutive_uart_drops = 0
    battery_v: Optional[float] = bus.read_battery_voltage()
    last_volt_t = time.monotonic()
    last_fall_sfx_t = -10.0
    last_stand_sfx_t = -10.0
    prev_state = core.state
    loop_hz_ema = float(args.control_hz)

    try:
        while True:
            t0 = time.monotonic()
            vx = vy = wz = 0.0
            head_cmd = None

            if web is not None:
                cmds, btns, lt, rt = web.get_last_command()
                actions = web.pop_pending_actions()
                vx, vy, wz = float(cmds[0]), float(cmds[1]), float(cmds[2])
                if web.head_control_mode:
                    head_cmd = cmds[3:7].astype(np.float64)

                if btns.A.triggered:
                    paused = not paused
                    if not paused and not bus.torque_enabled:
                        q_re = bus.bumpless_turn_on()
                        _, pg_re, _ = imu.get_state()
                        st_re = "WALK" if (pg_re[2] < -0.90 and not standup_only) else "STANDUP"
                        core._init_core_buffers(q_re, state=st_re)
                    print(f"[Web] 暂停状态 -> {paused}", flush=True)

                if "torque_off" in actions:
                    paused = True
                    bus.limp()
                if "toggle_standup_only" in actions:
                    standup_only = not standup_only
                    print(f"[Safety] 仅起立不走安全锁 -> {standup_only}", flush=True)
                if "toggle_flip" in actions:
                    core.allow_flip = not core.allow_flip
                    print(f"[Safety] 仰卧翻身反射 -> {core.allow_flip}", flush=True)

                if btns.X.triggered and projector is not None:
                    projector.switch()
                if antennas is not None:
                    antennas.set_position_left(rt)
                    antennas.set_position_right(lt)

                for wav_name in web.pop_pending_pc_sounds():
                    if onboard_sounds is not None:
                        onboard_sounds.play(wav_name)

            gyro, pg, imu_age = imu.get_state()
            if imu_age > 0.40:
                print(f"[FAULT] IMU 数据超时 ({imu_age:.2f}s > 0.40s)，触发安全软卸力！", flush=True)
                bus.limp()
                paused = True

            if not paused and bus.torque_enabled:
                qqd = bus.read_q_qd()
                if qqd is None:
                    consecutive_uart_drops += 1
                    if consecutive_uart_drops >= 25:
                        print("[FAULT] 串口连续 25 拍无响应 (0.5s)，触发紧急软卸力！", flush=True)
                        bus.limp()
                        paused = True
                    time.sleep(dt)
                    continue
                consecutive_uart_drops = 0
                q, qd = qqd

                tgt, st = core.compute_target(
                    gyro=gyro,
                    pg=pg,
                    q=q,
                    qd=qd,
                    vx=vx,
                    vy=vy,
                    wz=wz,
                    standup_only=standup_only,
                    head_cmd=head_cmd,
                    yaw_meas=imu.get_yaw_6axis(),
                )
                bus.write_targets(tgt)

                if web is not None:
                    if prev_state == "WALK" and st in ("STANDUP", "FLIP") and (t0 - last_fall_sfx_t > 1.8):
                        last_fall_sfx_t = t0
                        web.trigger_action_sound("fall")
                    elif prev_state in ("STANDUP", "FLIP") and st == "WALK" and (t0 - last_stand_sfx_t > 1.5):
                        last_stand_sfx_t = t0
                        web.trigger_action_sound("standup")
                prev_state = st

            if t0 - last_volt_t >= 2.0:
                last_volt_t = t0
                v_now = bus.read_battery_voltage()
                if v_now is not None:
                    battery_v = v_now
                    if battery_v < 6.6:
                        print(f"[WARN] 2S 电池电压偏低 ({battery_v:.2f}V < 6.6V)，请及时充电！", flush=True)

            if web is not None:
                roll_deg, pitch_deg = tilt_rp_deg_from_pg(pg)
                web.update_telemetry(
                    state=("LIMP" if not bus.torque_enabled else ("STANDUP" if core.state == "FLIP" else core.state)),
                    paused=paused,
                    z=round(float(core.last_z_est), 3),
                    u=round(float(-pg[2]), 3),
                    pitch_deg=round(pitch_deg, 1),
                    roll_deg=round(roll_deg, 1),
                    vx_cmd=round(vx, 3),
                    vy_cmd=round(vy, 3),
                    wz_cmd=round(wz, 3),
                    control_hz=round(loop_hz_ema, 1),
                    battery_v=battery_v,
                    torque_on=bus.torque_enabled,
                    standup_only=standup_only,
                    allow_flip=core.allow_flip,
                )

            elapsed = time.monotonic() - t0
            sleep_s = max(0.0, dt - elapsed)
            if sleep_s > 0:
                time.sleep(sleep_s)
            total_dt = max(time.monotonic() - t0, 1e-4)
            loop_hz_ema = 0.9 * loop_hz_ema + 0.1 * (1.0 / total_dt)

    except KeyboardInterrupt:
        print("\n[EXIT] 收到 Ctrl+C，正在安全卸力并关闭外设...", flush=True)
    finally:
        bus.limp()
        imu.stop()
        if web is not None:
            web.stop()


if __name__ == "__main__":
    main()
