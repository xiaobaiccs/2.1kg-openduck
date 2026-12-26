# -*- coding: utf-8 -*-
"""Hardened Raspberry Pi Zero 2W 50 Hz hardware runner for Open Duck Mini V2.

Runs the exact same ``DualPolicyCore`` state machine as ``tools/sim_standup_and_walk.py``:
  - FLIP (4-waypoint supine/side roll-over reflex, >=2.58 deg inward stop margin)
    <-> STANDUP (v12d_l4 51-D) <-> WALK (omni_v11_s18 51-D)
  - Plan A slow-turn rate-integrated closed loop (magnetometer-free 6-axis yaw)
  - Zero-training standing scripted head control (observation masking + dual-tier slew)
  - Phone Wi-Fi / AP WebController (25% first-flight gear default + onboard I2S speaker)

Hardware anti-burn & crash-prevention shields:
  1. Unified pure-pyserial SyncRead(56..63) bus driver (default; optional --backend rustypot):
     reads 14-axis pos + vel + load + voltage + temperature atomically in ~4.5 ms with zero
     serial-port contention.
  2. EEPROM-safe soft power-on: checks P/D/I at Torque=0 (only updates mismatches & re-locks
     Lock=1), then ramps volatile RAM Torque_Limit (addr 48) 20% -> 50% -> 100% over 0.6 s.
  3. True limp --start-paused: stays Torque OFF until phone taps Resume; E-STOP resume ALWAYS
     re-reads live q_now + pg and resets DualPolicyCore buffers (no violent kick after moving).
  4. Runtime 5-layer fault protection:
       - Thermal cutoff: any servo >= 72 C -> immediate 0 ms limp.
       - Debounced under-voltage: < 6.4 V sustained >= 1.5 s -> soft-land & limp (immune to
         0.2-1.0 s standup current pulses); idle < 6.8 V warns & locks out FLIP.
       - State-aware velocity-coupled stall cutoff: WALK (|q_err|>0.45 & |qd|<0.25 for 0.8 s)
         or STANDUP/FLIP (|q_err|>0.65 & |qd|<0.25 for 1.2 s) -> immediate limp.
       - Encoder wrap/jump guard: single-tick |dq| > 0.80 rad (e.g. head_yaw 0/4095 seam wrap)
         -> immediate limp.
       - Recovery fuse: 2 failed flip/standup rounds or 10 s stuck -> immediate limp.
  5. Damped crouch soft-landing on normal exit (Ctrl+C / SIGTERM / phone limp button) + atexit
     emergency limp hook.

Usage on Raspberry Pi:
    python deploy/pi_run_duck.py --web --standup-only --start-paused   # Safest first-flight test
    python deploy/pi_run_duck.py --web                                 # Full walk + auto-recovery
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional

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
from deploy.feetech_bus import (  # noqa: E402
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    UnifiedFeetechBus,
    default_servo_port,
)
from deploy.pi_imu import PiImu  # noqa: E402

# Runtime safety thresholds (validated against STS3215-C001 specs & 1:1 hardware twin)
THERMAL_CUTOFF_C = 65.0    # 5 C proactive margin below STS3215-C001 70 C hardware limit
LOW_VOLT_CUTOFF_V = 6.40
LOW_VOLT_SUSTAIN_S = 1.50
IDLE_LOW_VOLT_FLIP_LOCK_V = 6.80
IDLE_LOW_VOLT_SUSTAIN_S = 2.00
ENCODER_JUMP_CUTOFF_RAD = 0.80
RAW_TICK_JUMP_CUTOFF = 700  # ~61.5 deg in 20 ms: catches 12-bit 0/4095 seam wrap even when unwrapped |dq| looks tiny!
LEG_AXIS_MISSING_CUTOFF_TICKS = 8    # 0.16 s @ 50 Hz: any single leg servo missing -> immediate limp (fixes P0-01)
HEAD_AXIS_MISSING_CUTOFF_TICKS = 15  # 0.30 s @ 50 Hz: any single head/neck servo missing -> immediate limp
STALL_WALK_ERR_RAD = 0.45
STALL_WALK_TICKS = 40      # 0.80 s @ 50 Hz
STALL_STAND_ERR_RAD = 0.65
STALL_STAND_TICKS = 60     # 1.20 s @ 50 Hz
STALL_VEL_QUIET_RAD_S = 0.25
LOOP_OVERRUN_CUTOFF_S = 0.100  # Single-tick > 100 ms (< 10 Hz)
LOOP_OVERRUN_TICKS = 3         # 3 consecutive overrun ticks -> immediate limp

_FEETECH_ALARM_BITS = (
    (0x01, "电压"),
    (0x02, "传感器"),
    (0x04, "过温"),
    (0x08, "过流"),
    (0x10, "角度"),
    (0x20, "过载"),
)


def _decode_servo_alarm(err_byte: int) -> str:
    flags = [lbl for bit, lbl in _FEETECH_ALARM_BITS if (err_byte & bit)]
    return "+".join(flags) if flags else f"未知(0x{err_byte:02X})"


class _AplaySounds:
    """Zero-dependency non-blocking ALSA aplay WAV player with exact PCM volume cap (no pygame needed)."""

    def __init__(self, directory: Path, volume: float):
        self.dir = directory
        self.vol = float(np.clip(volume, 0.05, 0.85))
        self.cache_dir = Path(tempfile.gettempdir()) / f"openduck_sfx_v{int(round(self.vol * 100))}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._scaled_cache: dict[str, Path] = {}
        self._proc: Optional[subprocess.Popen] = None

    def _get_scaled_wav(self, wav_name: str) -> Optional[Path]:
        if wav_name in self._scaled_cache:
            return self._scaled_cache[wav_name]
        src = self.dir / wav_name
        if not src.is_file():
            return None
        dst = self.cache_dir / wav_name
        if not dst.is_file():
            try:
                with wave.open(str(src), "rb") as wf:
                    params = wf.getparams()
                    raw = wf.readframes(params.nframes)
                if params.sampwidth == 2:
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                    scaled = np.clip(np.round(pcm * self.vol), -32768, 32767).astype(np.int16)
                    with wave.open(str(dst), "wb") as out_wf:
                        out_wf.setparams(params)
                        out_wf.writeframes(scaled.tobytes())
                else:
                    shutil.copy2(src, dst)
            except Exception:
                dst = src
        self._scaled_cache[wav_name] = dst
        return dst

    def play(self, wav_name: str) -> None:
        p = self._get_scaled_wav(wav_name)
        if p is None:
            return
        try:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
            self._proc = subprocess.Popen(
                ["aplay", "-q", str(p)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def _load_duck_json(path: Path) -> dict:
    if not path.exists():
        print(f"[WARN] 未找到配置文件 {path}，将使用默认零偏置（强烈建议先运行 python deploy/preflight_wizard.py！）")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 Hardened 51-D Dual-Policy Raspberry Pi Runner")
    ap.add_argument("--config", default=os.path.expanduser("~/duck_config.json"))
    ap.add_argument("--port", default=default_servo_port(), help="舵机驱动板串口 (优先 /dev/ttyServo)")
    ap.add_argument("--backend", choices=("pyserial", "rustypot"), default="pyserial", help="总线驱动后端 (真机仅推荐 pyserial)")
    ap.add_argument("--allow-unsafe-rustypot", action="store_true", help="显式允许缺少电压/温度/限力矩/跨缝保护的 rustypot 调试后端")
    ap.add_argument("--standup-onnx", default=str(ROOT / "policy_openduck_v12d_l4.onnx"))
    ap.add_argument("--walk-onnx", default=str(ROOT / "policy_openduck_walk_omni_v11_s18_model_7600.onnx"))
    ap.add_argument("--kp", type=int, default=RECOMMENDED_SERVO_KP, help="Feetech P gain (default 25 == XML kp 13.37)")
    ap.add_argument("--kd", type=int, default=RECOMMENDED_SERVO_KD)
    ap.add_argument("--control-hz", type=float, default=50.0)
    ap.add_argument("--i2c-bus", type=int, default=3, help="优先使用的软件 I2C 总线号 (默认 3 -> /dev/i2c-3)")
    ap.add_argument("--web", action="store_true", default=True, help="Start mobile Wi-Fi/AP web teleop on :8080")
    ap.add_argument("--no-web", dest="web", action="store_false")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--standup-only", action="store_true", help="First-flight safety lock: stand up & hold, do not enter WALK")
    ap.add_argument("--no-flip", action="store_true", help="Disable supine/side FLIP roll-over reflex")
    ap.add_argument("--start-paused", action="store_true", help="Start completely Torque OFF until phone taps Resume")
    ap.add_argument("--speaker-volume", type=float, default=0.75, help="板载 MAX98357A 喇叭音量上限 (默认 0.75 防拉偏 5V)")
    args = ap.parse_args()

    if args.backend == "rustypot" and not args.allow_unsafe_rustypot:
        raise SystemExit(
            "[安全拒绝] rustypot 后端缺少电压/温度/报警位/RAM软上电/跨缝夹紧保护，真机默认禁用！"
            "请使用默认的 --backend pyserial（若仅做离线实验请显式加 --allow-unsafe-rustypot）。"
        )

    cfg = _load_duck_json(Path(args.config))
    offsets = cfg.get("joints_offsets", {})
    upside_down = bool(cfg.get("imu_upside_down", False))
    imu_rot = cfg.get("imu_rot_matrix", None)
    expr = cfg.get("expression_features", {})
    paused = bool(args.start_paused or cfg.get("start_paused", False))
    standup_only = bool(args.standup_only)
    allow_flip = (not bool(args.no_flip)) and (not standup_only)
    if standup_only and not args.no_flip:
        print("[Safety] --standup-only 首飞安全模式已硬锁禁用仰卧 FLIP 甩腿反射（网页不可覆盖，需退出仅起立锁才可开启）。", flush=True)

    dt = 1.0 / float(args.control_hz)
    print("=" * 72)
    print("  Open Duck Mini V2 · 真机防烧加固版双策略控制器 (v12d_l4 + omni_v11_s18)")
    print("=" * 72)

    imu = PiImu(
        sampling_hz=100.0,
        upside_down=upside_down,
        imu_rot_matrix=imu_rot,
        i2c_bus=args.i2c_bus,
    )
    _, pg0, age0 = imu.get_state()
    if age0 > 0.5:
        imu.stop()
        raise RuntimeError("IMU 初始化后无有效数据输出，请先运行 deploy/preflight_wizard.py 排查 I2C！")
    r0, p0 = tilt_rp_deg_from_pg(pg0)
    print(f"[IMU] 已就绪: {imu.chip_name} | 当前姿态 roll={r0:+.1f} deg, pitch={p0:+.1f} deg, pg={np.round(pg0, 3)}", flush=True)

    bus = UnifiedFeetechBus(
        port=args.port,
        offsets=offsets,
        kp=args.kp,
        kd=args.kd,
        backend=args.backend,
    )

    # Register hard safety hooks (SIGTERM / SIGINT / atexit)
    stop_reason = {"flag": False, "name": ""}

    def _handle_signal(signum, _frame):
        stop_reason["flag"] = True
        stop_reason["name"] = signal.Signals(signum).name

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    def _atexit_limp():
        try:
            if bus.torque_enabled:
                bus.limp(quiet=True)
        except Exception:
            pass

    atexit.register(_atexit_limp)

    # True limp --start-paused: NEVER energize motors until user explicitly taps Resume!
    if paused:
        bus.limp(quiet=True)
        if bus.pkt is not None:
            bus.detect_speed_unit_from_phase(strict=True)
        st0 = None
        for _ in range(10):
            st0 = bus.read_state(min_valid=14)
            if st0 is not None:
                break
            time.sleep(0.03)
        if st0 is None:
            bus.close()
            imu.stop()
            raise RuntimeError(f"无法读取 14 颗舵机状态 ({args.port})，请先运行 deploy/preflight_wizard.py 检查接线！")
        bus.reset_missing_counters()
        q_init = st0.q.copy()
        raw_pos_init = st0.raw_pos.copy()
        print("[HWI] --start-paused 已生效：全身 14 轴保持 Torque OFF 松弛态，等待手机点【▶ 恢复】再软上电。", flush=True)
    else:
        q_init = bus.bumpless_turn_on()
        raw_pos_init = bus._last_raw_pos.copy()

    init_state = "WALK" if (pg0[2] < -0.90 and np.max(np.abs(q_init - DEFAULT_HOME_CTRL)) < 0.35 and not standup_only) else "STANDUP"
    core = DualPolicyCore(
        standup_onnx=Path(args.standup_onnx),
        walk_onnx=Path(args.walk_onnx),
        control_dt=dt,
        delay_ticks=0,
        allow_flip=allow_flip,
        qd_ema_alpha=0.70,
        enable_recovery_fuse=True,
        max_recovery_rounds=2,
        max_recovery_sec=10.0,
        onnx_threads=1,
    )
    core._init_core_buffers(q_init, state=init_state)

    # Optional onboard peripherals (prefer zero-dependency ALSA aplay on Pi to avoid pygame build/RAM overhead)
    onboard_sounds = None
    if expr.get("speaker", False):
        vol = float(np.clip(args.speaker_volume, 0.05, 0.85))
        assets_dir = ROOT / "web_teleop" / "sounds"
        if not assets_dir.is_dir():
            assets_dir = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime" / "assets"
        if shutil.which("aplay") is not None and assets_dir.is_dir():
            onboard_sounds = _AplaySounds(assets_dir, vol)
            print(f"[Audio] 板载 MAX98357A 喇叭已就绪 (原生 ALSA aplay, volume={vol:.2f}，零 pygame 依赖)", flush=True)
        else:
            try:
                from mini_bdx_runtime.sounds import Sounds

                onboard_sounds = Sounds(volume=vol, sound_directory=str(assets_dir))
                print(f"[Audio] 板载扬声器已就绪 (mini_bdx_runtime, volume={vol:.2f})", flush=True)
            except Exception:
                try:
                    import pygame

                    pygame.mixer.init()

                    class _SimpleSounds:
                        def __init__(self, directory: Path, volume: float):
                            self.dir = directory
                            self.vol = volume

                        def play(self, wav_name: str) -> None:
                            p = self.dir / wav_name
                            if p.is_file():
                                snd = pygame.mixer.Sound(str(p))
                                snd.set_volume(self.vol)
                                snd.play()

                    onboard_sounds = _SimpleSounds(assets_dir, vol)
                    print(f"[Audio] 板载扬声器已就绪 (pygame fallback, volume={vol:.2f})", flush=True)
                except Exception as exc:
                    print(f"[Audio] 板载扬声器未启用: {exc}", flush=True)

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
        try:
            from web_teleop.web_controller import WebController, get_lan_ips
        except ImportError:
            from mini_bdx_runtime.web_controller import WebController, get_lan_ips

        web = WebController(
            host="0.0.0.0",
            port=args.web_port,
            preview_mode=False,
            default_speed_limit=0.25,  # Real hardware defaults to 25% first-flight gear
            default_audio_target=("both" if onboard_sounds is not None else "phone"),
        )
        for ip in get_lan_ips():
            print(f"  [手机遥控] 请连接同一 Wi-Fi / 热点访问: http://{ip}:{web.port}", flush=True)
        print("  [户外 AP] 若已开启热点，请访问: http://192.168.4.1:8080 (默认 🛡️25% 首飞安全挡)", flush=True)

    # Runtime telemetry & watchdog trackers
    consecutive_uart_drops = 0
    low_volt_ticks = 0
    idle_low_volt_ticks = 0
    overrun_ticks = 0
    prev_active_tick_t: Optional[float] = None
    stall_ticks = np.zeros(14, dtype=np.int32)
    q_prev_valid: Optional[np.ndarray] = q_init.copy()
    raw_pos_prev_valid: Optional[np.ndarray] = raw_pos_init.copy()
    battery_v: Optional[float] = None
    max_temp_c: Optional[float] = None
    fault_msg: str = ""
    low_batt_flip_locked = False
    last_warn_t = -10.0
    last_fall_sfx_t = -10.0
    last_stand_sfx_t = -10.0
    prev_state = core.state
    loop_hz_ema = float(args.control_hz)

    def _reset_watchdogs(q_ref: np.ndarray, raw_pos_ref: Optional[np.ndarray] = None) -> None:
        nonlocal consecutive_uart_drops, low_volt_ticks, overrun_ticks, prev_active_tick_t, q_prev_valid, raw_pos_prev_valid, fault_msg
        consecutive_uart_drops = 0
        low_volt_ticks = 0
        overrun_ticks = 0
        prev_active_tick_t = None
        stall_ticks[:] = 0
        bus.reset_missing_counters()
        q_prev_valid = q_ref.copy()
        raw_pos_prev_valid = (bus._last_raw_pos.copy() if raw_pos_ref is None else raw_pos_ref.copy())
        fault_msg = ""

    def _trigger_fault_limp(reason: str, soft_land: bool = False, pg_now: Optional[np.ndarray] = None) -> None:
        nonlocal paused, fault_msg
        fault_msg = reason
        paused = True
        print(f"[FAULT] {reason}", flush=True)
        if soft_land:
            bus.soft_land_and_limp(pg_now)
        else:
            bus.limp()

    low_volt_limit_ticks = max(10, int(round(LOW_VOLT_SUSTAIN_S * args.control_hz)))
    idle_volt_limit_ticks = max(10, int(round(IDLE_LOW_VOLT_SUSTAIN_S * args.control_hz)))
    last_idle_poll_t = 0.0

    try:
        while not stop_reason["flag"]:
            t0 = time.monotonic()
            vx = vy = wz = 0.0
            head_cmd = None
            gyro, pg, imu_age = imu.get_state()

            if web is not None:
                cmds, btns, lt, rt = web.get_last_command()
                actions = web.pop_pending_actions()
                vx, vy, wz = float(cmds[0]), float(cmds[1]), float(cmds[2])
                if web.head_control_mode:
                    head_cmd = cmds[3:7].astype(np.float64)

                if "estop" in actions or "torque_off" in actions:
                    # Strictly idempotent E-STOP / torque-off: NEVER resumes, bypasses 200 ms button debounce!
                    was_active = (not paused) or bus.torque_enabled
                    paused = True
                    fault_msg = ""
                    if was_active:
                        if "estop" in actions and float(pg[2]) < -0.85:
                            print("[Web] E-STOP 触发：机身直立，执行平衡前蹲阻尼软着陆并卸力 (Torque OFF)...", flush=True)
                            bus.soft_land_and_limp(pg)
                        elif "torque_off" in actions:
                            bus.soft_land_and_limp(pg)
                        else:
                            print("[Web] E-STOP 触发：机身倾斜/倒地，0 ms 立即全轴卸力 (Torque OFF)！", flush=True)
                            bus.limp()
                    else:
                        bus.limp(quiet=True)
                elif "resume" in actions or (btns.A.triggered and paused):
                    # Explicit owner-authenticated Resume: always re-read live 14/14 pose & reset buffers
                    if paused:
                        try:
                            if not bus.torque_enabled:
                                q_re = bus.bumpless_turn_on()
                                raw_re = bus._last_raw_pos.copy()
                            else:
                                st_re = bus.read_state(min_valid=14)
                                if st_re is None:
                                    raise RuntimeError("恢复时无法完整读取 14/14 颗舵机，拒绝带缺失轴恢复运行！")
                                q_re = st_re.q.copy()
                                raw_re = st_re.raw_pos.copy()
                            _, pg_re, _ = imu.get_state()
                            st_init = "WALK" if (pg_re[2] < -0.90 and np.max(np.abs(q_re - DEFAULT_HOME_CTRL)) < 0.35 and not standup_only) else "STANDUP"
                            core._init_core_buffers(q_re, state=st_init)
                            _reset_watchdogs(q_re, raw_re)
                            paused = False
                            print(f"[Web] 恢复运行 -> 重新对齐姿态并切入 {st_init}", flush=True)
                        except Exception as exc:
                            paused = True
                            fault_msg = f"软上电恢复失败: {exc}"
                            bus.limp()
                            print(f"[FAULT] {fault_msg}", flush=True)
                elif btns.A.triggered and not paused:
                    # Owner gamepad/button A while active also pauses & releases torque safely
                    paused = True
                    fault_msg = ""
                    if float(pg[2]) < -0.85:
                        bus.soft_land_and_limp(pg)
                    else:
                        bus.limp()
                if "toggle_standup_only" in actions:
                    standup_only = not standup_only
                    if standup_only:
                        core.allow_flip = False
                    print(f"[Safety] 仅起立不走安全锁 -> {standup_only} (allow_flip={core.allow_flip})", flush=True)
                if "toggle_flip" in actions:
                    if standup_only and not core.allow_flip:
                        print("[Safety] 当前处于【仅起立保护锁 (standup_only)】，网页禁止开启仰卧 FLIP！", flush=True)
                    elif low_batt_flip_locked and not core.allow_flip:
                        print("[Safety] 当前电量偏低 (<6.8V)，已锁定禁止开启仰卧 FLIP！", flush=True)
                    else:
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

            if imu_age > 0.40 and (not paused or bus.torque_enabled):
                _trigger_fault_limp(f"IMU 数据超时 ({imu_age:.2f}s > 0.40s)，紧急软卸力！")

            if not paused and bus.torque_enabled:
                active_gap_s = (t0 - prev_active_tick_t) if prev_active_tick_t is not None else 0.0
                prev_active_tick_t = t0

                st_bus = bus.read_state(min_valid=12)
                if st_bus is None:
                    consecutive_uart_drops += 1
                    if consecutive_uart_drops >= 25:
                        _trigger_fault_limp("串口连续 25 拍无响应 (0.5s)，紧急软卸力！")
                    time.sleep(dt)
                    continue
                consecutive_uart_drops = 0
                q, qd = st_bus.q, st_bus.qd

                if st_bus.min_voltage_v is not None:
                    battery_v = st_bus.min_voltage_v
                if st_bus.max_temp_c is not None:
                    max_temp_c = st_bus.max_temp_c

                # Guard -1: Per-axis persistent dropout cutoff (fixes P0-01 partial-axis dropout bypass!)
                missing_fault = None
                for idx in LEG_JOINT_INDICES:
                    if int(st_bus.missing_ticks[idx]) >= LEG_AXIS_MISSING_CUTOFF_TICKS:
                        missing_fault = (
                            f"承重腿轴持续掉线熔断: {JOINT_NAMES[idx]}(ID={JOINT_IDS[JOINT_NAMES[idx]]}) "
                            f"连续缺帧 {int(st_bus.missing_ticks[idx])} 拍 ({int(st_bus.missing_ticks[idx])*dt:.2f}s)！"
                        )
                        break
                if missing_fault is None:
                    for idx in HEAD_JOINT_INDICES:
                        if int(st_bus.missing_ticks[idx]) >= HEAD_AXIS_MISSING_CUTOFF_TICKS:
                            missing_fault = (
                                f"头颈轴持续掉线熔断: {JOINT_NAMES[idx]}(ID={JOINT_IDS[JOINT_NAMES[idx]]}) "
                                f"连续缺帧 {int(st_bus.missing_ticks[idx])} 拍 ({int(st_bus.missing_ticks[idx])*dt:.2f}s)！"
                            )
                            break
                if missing_fault is not None:
                    _trigger_fault_limp(missing_fault)
                    continue

                # Guard 0: Hardware servo error/alarm bit (any servo trips internal fault -> immediate 14-axis limp!)
                alarm_mask = st_bus.valid_mask & (st_bus.errors != 0)
                if np.any(alarm_mask):
                    alarm_desc = ", ".join(
                        f"{JOINT_NAMES[i]}(0x{int(st_bus.errors[i]):02X}:{_decode_servo_alarm(int(st_bus.errors[i]))})"
                        for i in np.flatnonzero(alarm_mask)
                    )
                    _trigger_fault_limp(f"舵机硬件报警位触发，全轴 0 ms 卸力防连锁过载: {alarm_desc}！")
                    continue

                # Guard 1: Proactive over-temperature cutoff (>= 65 C, 5 C below 70 C hardware limit; fresh valid axes only)
                if st_bus.max_temp_c is not None and st_bus.max_temp_c >= THERMAL_CUTOFF_C:
                    _trigger_fault_limp(
                        f"舵机过温熔断: {st_bus.max_temp_joint} 达到 {st_bus.max_temp_c:.1f}℃ >= {THERMAL_CUTOFF_C:.0f}℃！"
                    )
                    continue

                # Guard 2: Encoder wrap / sudden jump (evaluated strictly on FRESH valid_mask axes!)
                fresh_idx = np.flatnonzero(st_bus.valid_mask)
                if q_prev_valid is not None and fresh_idx.size > 0:
                    dq_jump = np.abs(q[fresh_idx] - q_prev_valid[fresh_idx])
                    k_max = int(np.argmax(dq_jump))
                    j_idx = int(fresh_idx[k_max])
                    if float(dq_jump[k_max]) > ENCODER_JUMP_CUTOFF_RAD:
                        _trigger_fault_limp(
                            f"编码器单拍异常跳变保护: {JOINT_NAMES[j_idx]} |dq|={dq_jump[k_max]:.2f} rad > {ENCODER_JUMP_CUTOFF_RAD}！"
                        )
                        continue
                if raw_pos_prev_valid is not None and fresh_idx.size > 0:
                    raw_jump = np.abs(
                        st_bus.raw_pos[fresh_idx].astype(np.int32) - raw_pos_prev_valid[fresh_idx].astype(np.int32)
                    )
                    k_rmax = int(np.argmax(raw_jump))
                    r_idx = int(fresh_idx[k_rmax])
                    if int(raw_jump[k_rmax]) > RAW_TICK_JUMP_CUTOFF:
                        _trigger_fault_limp(
                            f"编码器跨 0/4095 接缝反转防绞线保护: {JOINT_NAMES[r_idx]} raw {int(raw_pos_prev_valid[r_idx])}->{int(st_bus.raw_pos[r_idx])}！"
                        )
                        continue
                if q_prev_valid is None:
                    q_prev_valid = q.copy()
                else:
                    q_prev_valid[st_bus.valid_mask] = q[st_bus.valid_mask]
                if raw_pos_prev_valid is None:
                    raw_pos_prev_valid = st_bus.raw_pos.copy()
                else:
                    raw_pos_prev_valid[st_bus.valid_mask] = st_bus.raw_pos[st_bus.valid_mask]

                # Guard 3: Debounced under-voltage cutoff (< 6.4V sustained >= 1.5s) & idle < 6.8V FLIP lock
                if battery_v is not None:
                    if battery_v < LOW_VOLT_CUTOFF_V:
                        low_volt_ticks += 1
                        if low_volt_ticks >= low_volt_limit_ticks:
                            _trigger_fault_limp(
                                f"2S 电池持续欠压 ({battery_v:.2f}V < {LOW_VOLT_CUTOFF_V:.1f}V 持续 {LOW_VOLT_SUSTAIN_S:.1f}s)，触发软着陆保护！",
                                soft_land=True,
                                pg_now=pg,
                            )
                            continue
                    else:
                        low_volt_ticks = max(0, low_volt_ticks - 2)

                    if core.state == "WALK" and battery_v < IDLE_LOW_VOLT_FLIP_LOCK_V:
                        idle_low_volt_ticks += 1
                        if idle_low_volt_ticks >= idle_volt_limit_ticks and not low_batt_flip_locked:
                            low_batt_flip_locked = True
                            core.allow_flip = False
                            if t0 - last_warn_t > 5.0:
                                last_warn_t = t0
                                print(f"[WARN] 空闲电压偏低 ({battery_v:.2f}V < 6.8V)，已自动禁用高耗电仰卧 FLIP，请及时充电！", flush=True)
                    elif battery_v >= IDLE_LOW_VOLT_FLIP_LOCK_V + 0.15:
                        idle_low_volt_ticks = 0
                        low_batt_flip_locked = False

                # Guard 4: State-aware velocity-coupled stall watchdog (stale missing axes never decay stall_ticks!)
                q_err = np.abs(core.prev_target - q)
                err_thr = STALL_WALK_ERR_RAD if core.state == "WALK" else STALL_STAND_ERR_RAD
                tick_thr = STALL_WALK_TICKS if core.state == "WALK" else STALL_STAND_TICKS
                stalled_now = st_bus.valid_mask & (q_err > err_thr) & (np.abs(qd) < STALL_VEL_QUIET_RAD_S)
                decayed = np.where(st_bus.valid_mask, np.maximum(0, stall_ticks - 2), stall_ticks)
                stall_ticks = np.where(stalled_now, stall_ticks + 1, decayed)
                worst_idx = int(np.argmax(stall_ticks))
                if int(stall_ticks[worst_idx]) >= tick_thr:
                    _trigger_fault_limp(
                        f"舵机堵转熔断: {JOINT_NAMES[worst_idx]} 误差={q_err[worst_idx]:.2f} rad 且速度={qd[worst_idx]:.2f} rad/s 持续 {stall_ticks[worst_idx]*dt:.2f}s！"
                    )
                    continue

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

                # Guard 5: Consecutive flip/standup recovery failure fuse
                if st == "FAULT_STUCK":
                    _trigger_fault_limp(core.fault_reason or "连续翻身起立失败触发防烧熔断！")
                    continue

                # Guard 6: Non-finite (NaN/Inf) policy target guard -> never swallow or blind stall watchdog!
                if not np.all(np.isfinite(tgt)):
                    _trigger_fault_limp("策略输出非有限值 (NaN/Inf)，0 ms 紧急卸力防锁死烧舵机！")
                    continue

                if not bus.write_targets(tgt):
                    _trigger_fault_limp("舵机目标下发失败 (非有限值或串口异常)，0 ms 紧急卸力！")
                    continue

                # Guard 7: Single-tick control-loop stall/overrun watchdog (>100 ms for 3 consecutive ticks)
                tick_compute_s = time.monotonic() - t0
                worst_tick_s = max(tick_compute_s, active_gap_s)
                if worst_tick_s > LOOP_OVERRUN_CUTOFF_S:
                    overrun_ticks += 1
                    if overrun_ticks >= LOOP_OVERRUN_TICKS:
                        _trigger_fault_limp(
                            f"控制环卡顿超时 ({worst_tick_s*1000:.0f}ms > {LOOP_OVERRUN_CUTOFF_S*1000:.0f}ms 连续 {LOOP_OVERRUN_TICKS} 拍)，0 ms 卸力防失稳甩机！"
                        )
                        continue
                else:
                    overrun_ticks = 0

                if web is not None:
                    if prev_state == "WALK" and st in ("STANDUP", "FLIP") and (t0 - last_fall_sfx_t > 1.8):
                        last_fall_sfx_t = t0
                        web.trigger_action_sound("fall")
                    elif prev_state in ("STANDUP", "FLIP") and st == "WALK" and (t0 - last_stand_sfx_t > 1.5):
                        last_stand_sfx_t = t0
                        web.trigger_action_sound("standup")
                prev_state = st
            else:
                prev_active_tick_t = None
                overrun_ticks = 0
                if t0 - last_idle_poll_t >= 0.5:
                    # While paused / limp, lightly poll voltage & temperature at 2 Hz (and still enforce alarm/thermal guard if torque ON)
                    last_idle_poll_t = t0
                    st_idle = bus.read_state(min_valid=10)
                    if st_idle is not None:
                        if st_idle.min_voltage_v is not None:
                            battery_v = st_idle.min_voltage_v
                        if st_idle.max_temp_c is not None:
                            max_temp_c = st_idle.max_temp_c
                        if bus.torque_enabled:
                            idle_alarm = st_idle.valid_mask & (st_idle.errors != 0)
                            if np.any(idle_alarm):
                                alarm_desc = ", ".join(
                                    f"{JOINT_NAMES[i]}(0x{int(st_idle.errors[i]):02X}:{_decode_servo_alarm(int(st_idle.errors[i]))})"
                                    for i in np.flatnonzero(idle_alarm)
                                )
                                _trigger_fault_limp(f"暂停态舵机硬件报警，全轴 0 ms 卸力: {alarm_desc}！")
                            elif st_idle.max_temp_c is not None and st_idle.max_temp_c >= THERMAL_CUTOFF_C:
                                _trigger_fault_limp(
                                    f"暂停态过温保护: {st_idle.max_temp_joint} 达到 {st_idle.max_temp_c:.1f}℃ >= {THERMAL_CUTOFF_C:.0f}℃！"
                                )

            if web is not None:
                roll_deg, pitch_deg = tilt_rp_deg_from_pg(pg)
                ui_state = "LIMP" if not bus.torque_enabled else ("STANDUP" if core.state == "FLIP" else core.state)
                web.update_telemetry(
                    state=ui_state,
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
                    max_temp_c=max_temp_c,
                    fault_reason=fault_msg,
                    torque_on=bus.torque_enabled,
                    standup_only=standup_only,
                    allow_flip=core.allow_flip,
                    max_missing_ticks=int(np.max(bus._missing_ticks)),
                )

            elapsed = time.monotonic() - t0
            sleep_s = max(0.0, dt - elapsed)
            if sleep_s > 0:
                time.sleep(sleep_s)
            total_dt = max(time.monotonic() - t0, 1e-4)
            loop_hz_ema = 0.9 * loop_hz_ema + 0.1 * (1.0 / total_dt)

        print(f"\n[EXIT] 收到信号 {stop_reason['name']}，正在执行阻尼蹲伏软着陆并安全卸力...", flush=True)
    finally:
        try:
            _, pg_exit, _ = imu.get_state()
        except Exception:
            pg_exit = None
        if bus.torque_enabled:
            bus.soft_land_and_limp(pg_exit)
        else:
            bus.limp(quiet=True)
        bus.close()
        imu.stop()
        if web is not None:
            web.stop()


if __name__ == "__main__":
    main()
