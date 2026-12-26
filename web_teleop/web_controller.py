# -*- coding: utf-8 -*-
"""Zero-dependency Wi-Fi LAN / AP WebSocket teleoperation controller.

Drop-in companion to XBoxController for Open Duck Mini V2:
  - Exposes identical `get_last_command()` -> (last_commands[7], Buttons, left_trigger, right_trigger)
  - Runs an embedded asyncio HTTP + RFC 6455 WebSocket server on a background daemon thread
  - Enforces TCP_NODELAY for crisp joystick responsiveness and a 400 ms deadman watchdog
    that zeroes velocities automatically if the phone disconnects, locks, or switches apps.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import random
import socket
import struct
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from mini_bdx_runtime.buttons import Buttons
except ImportError:
    class _Button:
        def __init__(self) -> None:
            self.last_pressed_time = 0.0
            self.timeout = 0.2
            self.is_pressed = False
            self.triggered = False
            self.released = True

        def update(self, value: bool) -> None:
            if self.is_pressed and not value:
                self.released = True
            self.is_pressed = bool(value)
            if self.released and self.is_pressed and (time.time() - self.last_pressed_time > self.timeout):
                self.triggered = True
                self.last_pressed_time = time.time()
            else:
                self.triggered = False
            if self.is_pressed:
                self.released = False

    class Buttons:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.A = _Button()
            self.B = _Button()
            self.X = _Button()
            self.Y = _Button()
            self.LB = _Button()
            self.RB = _Button()
            self.dpad_up = _Button()
            self.dpad_down = _Button()

        def update(self, A, B, X, Y, LB, RB, dpad_up, dpad_down) -> None:
            self.A.update(A)
            self.B.update(B)
            self.X.update(X)
            self.Y.update(Y)
            self.LB.update(LB)
            self.RB.update(RB)
            self.dpad_up.update(dpad_up)
            self.dpad_down.update(dpad_down)

# Hardware velocity & head angle ranges matching omni velocity policy (-0.25..0.30 m/s)
X_RANGE = (-0.25, 0.30)
Y_RANGE = (-0.20, 0.20)
YAW_RANGE = (-1.00, 1.00)

# Head targets are absolute joint angles in rad, sent while standing only (velocities are zeroed
# in head mode). Yaw +/-2.5 rad keeps >= 12 deg to the +/-2.79 rad mechanical stop.
NECK_PITCH_RANGE = (-0.34, 1.10)
HEAD_PITCH_RANGE = (-0.78, 0.30)
HEAD_YAW_RANGE = (-2.50, 2.50)
HEAD_ROLL_RANGE = (-0.50, 0.50)

_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_DEFAULT_HTML = Path(__file__).with_name("web_teleop.html")

_DUCK_CAPTIONS: Dict[str, str] = {
    "quack_classic.wav": "嘎——！",
    "quack_double.wav": "嘎！嘎？",
    "quack_machinegun.wav": "嘎嘎嘎嘎嘎！",
    "quack_question.wav": "嗯嘎？？",
    "quack_bruh.wav": "嘎……呃",
    "quack_rubber_chicken.wav": "啊——嘎！！",
    "quack_sneeze.wav": "阿…阿…嘎啾！",
    "quack_giggle.wav": "嘿嘿嘎嘎~",
    "quack_panic.wav": "救命嘎嘎！！",
    "quack_cyber_rant.wav": "哔哩嘟噜嘎！",
    "quack_level_up.wav": "叮咚~ 嘎！",
    "quack_bonk_boing.wav": "DUANG~ 嘎！",
    "quack_dialup_duck.wav": "CPU过载…嘎？",
    "quack_dizzy_spin.wav": "咻哇~ 嘎晕",
    "beep1.wav": "BDX 哔！",
    "beep2.wav": "BDX 嘟嘟~",
    "happy1.wav": "BDX 开心 ♪",
    "happy2.wav": "BDX 嘻嘻 ♪",
    "happy3.wav": "BDX 欢呼 ♪",
    "lamp.wav": "BDX 亮灯 ♪",
    "lamp2.wav": "BDX 闪亮 ♪",
    "lamp3.wav": "BDX 灯光 ♪",
    "motor.wav": "BDX 嗡嗡~",
}
_FALL_SOUNDS = [
    "quack_panic.wav",
    "quack_rubber_chicken.wav",
    "quack_bonk_boing.wav",
    "quack_bruh.wav",
]
_STANDUP_SOUNDS = [
    "quack_level_up.wav",
    "quack_giggle.wav",
    "quack_classic.wav",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _scale_asym(norm: float, rng: Tuple[float, float]) -> float:
    n = _clamp(float(norm), -1.0, 1.0)
    return n * abs(rng[1]) if n >= 0.0 else n * abs(rng[0])


def get_lan_ips() -> list[str]:
    """Best-effort discovery of non-loopback IPv4 LAN addresses."""
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.append(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


class _WebClientSession:
    """Single connected WebSocket client."""

    def __init__(self, cid: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.cid = cid
        self.reader = reader
        self.writer = writer
        self.peer = writer.get_extra_info("peername")
        self.write_lock = asyncio.Lock()
        self.closed = False


class WebController:
    """Thread-safe drop-in replacement for XBoxController backed by WebSocket."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        watchdog_s: float = 0.45,
        telemetry_hz: float = 15.0,
        html_path: Optional[Path] = None,
        only_head_control: bool = False,
        preview_mode: bool = False,
        default_speed_limit: Optional[float] = None,
        default_audio_target: Optional[str] = None,
    ):
        self.host = host
        self.port = int(port)
        self.watchdog_s = float(watchdog_s)
        self.telemetry_hz = float(telemetry_hz)
        self.html_path = Path(html_path) if html_path else _DEFAULT_HTML
        self.only_head_control = bool(only_head_control)
        self.preview_mode = bool(preview_mode)

        self.head_control_mode = bool(only_head_control)
        self.buttons = Buttons()
        # Clear initial 200 ms button debounce even when real mini_bdx_runtime.buttons.Buttons is imported
        for _bname in ("A", "B", "X", "Y", "LB", "RB", "dpad_up", "dpad_down"):
            _bobj = getattr(self.buttons, _bname, None)
            if _bobj is not None and hasattr(_bobj, "last_pressed_time"):
                _bobj.last_pressed_time = 0.0

        self._lock = threading.Lock()
        self._last_commands = np.zeros(7, dtype=np.float32)
        self._left_trigger = 0.0
        self._right_trigger = 0.0
        # Real-hardware mode defaults to 🛡️25% first-flight gear & dual/onboard audio
        self._default_speed_limit = (
            _clamp(float(default_speed_limit), 0.25, 1.0)
            if default_speed_limit is not None
            else (0.75 if self.preview_mode else 0.25)
        )
        self._speed_limit = self._default_speed_limit
        self._default_audio_target = (
            str(default_audio_target)
            if default_audio_target in ("phone", "pc", "both")
            else ("phone" if self.preview_mode else "both")
        )

        self._held_buttons: Dict[str, bool] = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "LB": False,
            "RB": False,
            "dpad_up": False,
            "dpad_down": False,
        }
        # Latched one-shot button taps so rapid taps never vanish between 50 Hz ticks
        self._pulse_buttons: Set[str] = set()
        self._last_rx_mono = 0.0
        self._active_client_id: Optional[int] = None
        self._owner_lease_s: float = 2.0
        self._next_client_id = 1
        self._watchdog_tripped = False
        self._rx_count = 0

        self._telemetry: Dict[str, Any] = {
            "type": "telemetry",
            "state": "PAUSED" if not preview_mode else "WALK",
            "z": 0.164,
            "u": 1.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "vx_cmd": 0.0,
            "vy_cmd": 0.0,
            "wz_cmd": 0.0,
            "head_mode": self.head_control_mode,
            "speed_limit": self._speed_limit,
            "default_speed_limit": self._default_speed_limit,
            "freq_offset": 0.0,
            "paused": False,
            "projector": False,
            "preview_mode": self.preview_mode,
            "control_hz": 50.0,
            "watchdog_tripped": False,
            "audio_target": self._default_audio_target,
            "default_audio_target": self._default_audio_target,
            "sound_pool": "duck",
            "auto_sfx": True,
            "battery_v": None,
            "max_temp_c": None,
            "fault_reason": "",
            "torque_on": True,
            "standup_only": False,
            "allow_flip": True,
            "owner_client_id": None,
        }
        # Extra non-XBox hooks (e.g. preview fall trigger or explicit mode requests)
        self._pending_actions: Set[str] = set()
        self._audio_target: str = self._default_audio_target  # "phone" | "pc" | "both"
        self._sound_pool: str = "duck"     # "duck" | "all"
        self._auto_sfx: bool = True
        self._sound_catalog: List[Dict[str, str]] = []
        self._sound_paths: Dict[str, Path] = {}
        self._sound_bag: List[str] = []
        self._last_sound_name: str = ""
        self._pending_pc_sounds: List[str] = []
        self._discover_sounds()

        self._ready_evt = threading.Event()
        self._startup_err: Optional[BaseException] = None
        self._stop_req = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._clients: Dict[int, _WebClientSession] = {}

        self._thread = threading.Thread(target=self._run_server_thread, name="duck-web-ws", daemon=True)
        self._thread.start()
        self._ready_evt.wait(timeout=5.0)
        if self._startup_err is not None:
            raise RuntimeError(f"Failed to start WebController on {self.host}:{self.port}") from self._startup_err

    # ------------------------------------------------------------------
    # Public XBoxController-compatible API + Telemetry API
    # ------------------------------------------------------------------

    def get_last_command(self) -> Tuple[np.ndarray, Buttons, float, float]:
        """Non-blocking read matching XBoxController.get_last_command()."""
        now = time.monotonic()
        with self._lock:
            timed_out = self._last_rx_mono > 0.0 and (now - self._last_rx_mono) > self.watchdog_s
            if timed_out and not self._watchdog_tripped:
                self._zero_motion_locked()
                self._watchdog_tripped = True

            cmds = np.around(self._last_commands, 3).astype(np.float32)
            lt = float(self._left_trigger)
            rt = float(self._right_trigger)

            btn_states = {
                name: (self._held_buttons[name] or (name in self._pulse_buttons))
                for name in self._held_buttons
            }
            self._pulse_buttons.clear()

        self.buttons.update(
            btn_states["A"],
            btn_states["B"],
            btn_states["X"],
            btn_states["Y"],
            btn_states["LB"],
            btn_states["RB"],
            btn_states["dpad_up"],
            btn_states["dpad_down"],
        )
        return cmds, self.buttons, lt, rt

    def update_telemetry(self, **fields: Any) -> None:
        """Update robot state pushed at telemetry_hz to connected mobile HUDs."""
        with self._lock:
            self._telemetry.update(fields)
            self._telemetry["head_mode"] = self.head_control_mode
            self._telemetry["speed_limit"] = self._speed_limit
            self._telemetry["watchdog_tripped"] = self._watchdog_tripped
            self._telemetry["clients"] = len(self._clients)
            self._telemetry["owner_client_id"] = self._active_client_id
            self._telemetry["audio_target"] = self._audio_target
            self._telemetry["sound_pool"] = self._sound_pool
            self._telemetry["auto_sfx"] = self._auto_sfx

    def pop_pending_actions(self) -> Set[str]:
        """Consume optional extended actions such as 'sim_fall' or 'estop'."""
        with self._lock:
            out = set(self._pending_actions)
            self._pending_actions.clear()
            return out

    # ------------------------------------------------------------------
    # Sound Catalog, Non-Repeating Shuffle & Dual-End Event API
    # ------------------------------------------------------------------

    def _discover_sounds(self) -> None:
        base = Path(__file__).resolve().parent
        candidates = [
            base.parent / "assets",
            base / "sounds",
            base.parent / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime" / "assets",
        ]
        found: Dict[str, Path] = {}
        for directory in candidates:
            if not directory.is_dir():
                continue
            for wav in sorted(directory.glob("*.wav")):
                if wav.name not in found:
                    found[wav.name] = wav
        self._sound_paths = found
        self._sound_catalog = [
            {
                "name": name,
                "category": "duck" if name.startswith("quack_") else "bdx",
                "caption": _DUCK_CAPTIONS.get(name, f"{Path(name).stem} ♪"),
            }
            for name in sorted(found.keys())
        ]

    @property
    def sound_dirs(self) -> List[Path]:
        """Unique directories holding discovered WAV files."""
        seen: Set[Path] = set()
        dirs: List[Path] = []
        for p in self._sound_paths.values():
            parent = p.parent
            if parent not in seen:
                seen.add(parent)
                dirs.append(parent)
        return dirs

    @property
    def audio_target(self) -> str:
        with self._lock:
            return self._audio_target

    def _pick_sound_locked(self, specific: Optional[List[str]] = None) -> Optional[Dict[str, str]]:
        if not self._sound_catalog:
            return None
        if specific:
            avail = [s for s in self._sound_catalog if s["name"] in specific]
            if avail:
                choices = [s for s in avail if s["name"] != self._last_sound_name] or avail
                chosen = random.choice(choices)
                self._last_sound_name = chosen["name"]
                return chosen

        if self._sound_pool == "duck":
            pool = [s for s in self._sound_catalog if s["category"] == "duck"] or self._sound_catalog
        else:
            pool = self._sound_catalog
        pool_names = {s["name"] for s in pool}

        self._sound_bag = [n for n in self._sound_bag if n in pool_names]
        if not self._sound_bag:
            self._sound_bag = list(pool_names)
            random.shuffle(self._sound_bag)
            if len(self._sound_bag) > 1 and self._sound_bag[-1] == self._last_sound_name:
                self._sound_bag[0], self._sound_bag[-1] = self._sound_bag[-1], self._sound_bag[0]

        name = self._sound_bag.pop()
        self._last_sound_name = name
        for item in pool:
            if item["name"] == name:
                return item
        return pool[0]

    def pop_pending_pc_sounds(self) -> List[str]:
        """Return WAV filenames queued for local PC playback ('pc' or 'both' mode)."""
        with self._lock:
            out = list(self._pending_pc_sounds)
            self._pending_pc_sounds.clear()
            return out

    def trigger_action_sound(self, reason: str) -> Optional[str]:
        """Broadcast an action-linked sound (e.g. 'fall' or 'standup') to clients and PC queue."""
        specific = _FALL_SOUNDS if reason == "fall" else (_STANDUP_SOUNDS if reason == "standup" else None)
        with self._lock:
            if not self._auto_sfx:
                return None
            clip = self._pick_sound_locked(specific=specific)
            if clip is None:
                return None
            target = self._audio_target
            if target in ("pc", "both"):
                self._pending_pc_sounds.append(clip["name"])
            payload = json.dumps(
                {
                    "type": "sound_event",
                    "name": clip["name"],
                    "caption": clip["caption"],
                    "reason": reason,
                    "target": target,
                },
                separators=(",", ":"),
            )
            loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(lambda msg=payload: asyncio.create_task(self._broadcast_text(msg)))
        return clip["name"]

    def stop(self) -> None:
        self._stop_req = True
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(lambda: None)
        self._thread.join(timeout=2.0)

    def _zero_motion_locked(self) -> None:
        self._last_commands[:] = 0.0
        self._held_buttons["LB"] = False
        self._held_buttons["RB"] = False
        self._left_trigger = 0.0
        self._right_trigger = 0.0

    # ------------------------------------------------------------------
    # Message Parsing (Browser -> Duck)
    # ------------------------------------------------------------------

    def _can_control_locked(self, cid: int, now: float) -> bool:
        """Single-operator lease: prevents a second bystander browser from hijacking joysticks."""
        if self._active_client_id is None or self._active_client_id == cid:
            return True
        if self._active_client_id not in self._clients:
            return True
        return (now - self._last_rx_mono) > self._owner_lease_s

    def _handle_client_json(self, session: _WebClientSession, raw_text: str) -> Optional[str]:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            return None
        if not isinstance(msg, dict):
            return None

        mtype = msg.get("type")
        now = time.monotonic()

        if mtype == "ping":
            return json.dumps({"type": "pong", "ts": msg.get("ts", 0), "server_t": round(now, 4)})

        if mtype == "take_control":
            with self._lock:
                if self._active_client_id != session.cid:
                    self._zero_motion_locked()
                    self._active_client_id = session.cid
                    self._last_rx_mono = now
            return json.dumps({"type": "control_granted", "owner_client_id": session.cid})

        if mtype == "cmd":
            with self._lock:
                if not self._can_control_locked(session.cid, now):
                    return json.dumps({"type": "spectator", "owner_client_id": self._active_client_id})
                self._active_client_id = session.cid
                self._last_rx_mono = now
                self._watchdog_tripped = False
                self._rx_count += 1

                if "speed_limit" in msg:
                    self._speed_limit = _clamp(float(msg["speed_limit"]), 0.2, 1.0)
                if "head_mode" in msg and not self.only_head_control:
                    self.head_control_mode = bool(msg["head_mode"])

                lx = _clamp(float(msg.get("lx", 0.0)), -1.0, 1.0)
                ly = _clamp(float(msg.get("ly", 0.0)), -1.0, 1.0)
                rx = _clamp(float(msg.get("rx", 0.0)), -1.0, 1.0)
                ry = _clamp(float(msg.get("ry", 0.0)), -1.0, 1.0)

                if not self.head_control_mode:
                    # Stick convention: ly > 0 means push up (forward +vx), lx > 0 means push right
                    # Match XBoxController: +vx forward, +vy left (negate right stick x)
                    self._last_commands[0] = _scale_asym(ly * self._speed_limit, X_RANGE)
                    self._last_commands[1] = _scale_asym(-lx * self._speed_limit, Y_RANGE)
                    self._last_commands[2] = _scale_asym(-rx * self._speed_limit, YAW_RANGE)
                else:
                    self._last_commands[0] = 0.0
                    self._last_commands[1] = 0.0
                    self._last_commands[2] = 0.0
                    self._last_commands[3] = _scale_asym(ry * 0.5, NECK_PITCH_RANGE)
                    self._last_commands[4] = _scale_asym(ly, HEAD_PITCH_RANGE)
                    self._last_commands[5] = _scale_asym(-lx, HEAD_YAW_RANGE)
                    self._last_commands[6] = _scale_asym(-rx, HEAD_ROLL_RANGE)

                if "lt" in msg:
                    self._left_trigger = _clamp(float(msg["lt"]), 0.0, 1.0)
                if "rt" in msg:
                    self._right_trigger = _clamp(float(msg["rt"]), 0.0, 1.0)
                if "lb" in msg:
                    self._held_buttons["LB"] = bool(msg["lb"])

            ts = msg.get("ts")
            if ts is not None:
                return json.dumps({"type": "ack", "ts": ts})
            return None

        if mtype == "audio_cfg":
            with self._lock:
                if msg.get("audio_target") in ("phone", "pc", "both"):
                    self._audio_target = str(msg["audio_target"])
                if msg.get("sound_pool") in ("duck", "all"):
                    if msg["sound_pool"] != self._sound_pool:
                        self._sound_bag.clear()
                    self._sound_pool = str(msg["sound_pool"])
                if "auto_sfx" in msg:
                    self._auto_sfx = bool(msg["auto_sfx"])
            return None

        if mtype == "btn":
            name = str(msg.get("name", ""))
            action = str(msg.get("action", "tap"))  # tap | down | up
            sound_reply: Optional[str] = None
            # Only strictly idempotent STOP actions bypass the operator lease (never A or resume!)
            is_emergency = name in ("estop", "torque_off")
            with self._lock:
                if not is_emergency and not self._can_control_locked(session.cid, now):
                    return json.dumps({"type": "spectator", "owner_client_id": self._active_client_id})
                if not is_emergency:
                    self._active_client_id = session.cid
                    self._last_rx_mono = now
                    self._watchdog_tripped = False
                if name in self._held_buttons:
                    if action == "down":
                        self._held_buttons[name] = True
                        self._pulse_buttons.add(name)
                    elif action == "up":
                        self._held_buttons[name] = False
                    else:
                        self._pulse_buttons.add(name)
                    if name == "Y" and action in ("tap", "down") and not self.only_head_control:
                        self.head_control_mode = not self.head_control_mode
                    if name == "B" and action in ("tap", "down"):
                        clip = self._pick_sound_locked()
                        if clip is not None:
                            target = self._audio_target
                            if target in ("pc", "both"):
                                self._pending_pc_sounds.append(clip["name"])
                            sound_reply = json.dumps(
                                {
                                    "type": "sound_event",
                                    "name": clip["name"],
                                    "caption": clip["caption"],
                                    "reason": "button",
                                    "target": target,
                                },
                                separators=(",", ":"),
                            )
                elif name == "estop":
                    # Strictly idempotent E-STOP: never toggles A, never resumes, bypasses 200 ms button debounce!
                    self._zero_motion_locked()
                    self._pending_actions.discard("resume")
                    self._pending_actions.add("estop")
                elif name == "torque_off":
                    self._zero_motion_locked()
                    self._pending_actions.discard("resume")
                    self._pending_actions.add("torque_off")
                elif name == "resume":
                    if "estop" not in self._pending_actions and "torque_off" not in self._pending_actions:
                        self._pending_actions.add("resume")
                elif name in ("sim_fall", "sim_stand", "toggle_standup_only", "toggle_flip"):
                    self._pending_actions.add(name)
            return sound_reply

        return None

    # ------------------------------------------------------------------
    # Embedded asyncio HTTP + RFC 6455 WebSocket Server
    # ------------------------------------------------------------------

    def _run_server_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve(loop))
        except BaseException as exc:  # pragma: no cover - captured for caller
            self._startup_err = exc
            self._ready_evt.set()
        finally:
            loop.close()

    async def _serve(self, loop: asyncio.AbstractEventLoop) -> None:
        server = await asyncio.start_server(self._handle_tcp_client, self.host, self.port)
        # Resolve actual ephemeral port if caller passed port=0
        sockets = server.sockets or []
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        self._ready_evt.set()

        telem_task = asyncio.create_task(self._telemetry_loop())
        try:
            while not self._stop_req:
                await asyncio.sleep(0.1)
        finally:
            telem_task.cancel()
            for sess in list(self._clients.values()):
                sess.closed = True
                try:
                    sess.writer.close()
                except Exception:
                    pass
            server.close()
            await server.wait_closed()

    async def _telemetry_loop(self) -> None:
        interval = 1.0 / max(self.telemetry_hz, 1.0)
        while not self._stop_req:
            await asyncio.sleep(interval)
            if not self._clients:
                continue
            now = time.monotonic()
            with self._lock:
                timed_out = self._last_rx_mono > 0.0 and (now - self._last_rx_mono) > self.watchdog_s
                if timed_out and not self._watchdog_tripped:
                    self._zero_motion_locked()
                    self._watchdog_tripped = True
                self._telemetry["watchdog_tripped"] = self._watchdog_tripped
                self._telemetry["clients"] = len(self._clients)
                payload = json.dumps(self._telemetry, separators=(",", ":"))
            await self._broadcast_text(payload)

    async def _broadcast_text(self, text: str) -> None:
        for sess in list(self._clients.values()):
            if not sess.closed:
                await self._send_ws_text(sess, text)

    @staticmethod
    async def _send_ws_text(sess: _WebClientSession, text: str) -> None:
        data = text.encode("utf-8")
        n = len(data)
        if n < 126:
            header = struct.pack("!BB", 0x81, n)
        elif n < 65536:
            header = struct.pack("!BBH", 0x81, 126, n)
        else:
            header = struct.pack("!BBQ", 0x81, 127, n)
        try:
            async with sess.write_lock:
                if sess.closed:
                    return
                sess.writer.write(header + data)
                await sess.writer.drain()
        except Exception:
            sess.closed = True

    @staticmethod
    async def _send_ws_pong(sess: _WebClientSession, payload: bytes) -> None:
        n = len(payload)
        if n >= 126:
            return
        frame = struct.pack("!BB", 0x8A, n) + payload
        try:
            async with sess.write_lock:
                if sess.closed:
                    return
                sess.writer.write(frame)
                await sess.writer.drain()
        except Exception:
            sess.closed = True

    async def _handle_tcp_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
        except Exception:
            writer.close()
            return

        lines = raw_hdr.decode("latin-1").split("\r\n")
        if not lines:
            writer.close()
            return
        req_parts = lines[0].split(" ")
        method = req_parts[0].upper() if req_parts else "GET"
        path = req_parts[1].split("?")[0] if len(req_parts) > 1 else "/"

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
            key = headers.get("sec-websocket-key", "")
            if not key:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                await writer.drain()
                writer.close()
                return
            accept = base64.b64encode(hashlib.sha1((key + _WS_MAGIC).encode("ascii")).digest()).decode("ascii")
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            writer.write(resp.encode("ascii"))
            await writer.drain()
            await self._ws_loop(reader, writer)
            return

        if method in ("GET", "HEAD") and path in ("/", "/index.html"):
            try:
                body = self.html_path.read_bytes()
                ctype = "text/html; charset=utf-8"
                status = "200 OK"
            except OSError:
                body = b"<h1>web_teleop.html not found</h1>"
                ctype = "text/plain; charset=utf-8"
                status = "404 Not Found"
        elif method in ("GET", "HEAD") and path == "/duck_bg.webp":
            img_path = self.html_path.with_name("duck_bg.webp")
            try:
                body = img_path.read_bytes()
                ctype = "image/webp"
                status = "200 OK"
            except OSError:
                body = b"Not Found"
                ctype = "text/plain; charset=utf-8"
                status = "404 Not Found"
        elif method in ("GET", "HEAD") and path == "/sounds/list":
            with self._lock:
                payload = {
                    "sounds": self._sound_catalog,
                    "audio_target": self._audio_target,
                    "sound_pool": self._sound_pool,
                    "auto_sfx": self._auto_sfx,
                }
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            ctype = "application/json; charset=utf-8"
            status = "200 OK"
        elif method in ("GET", "HEAD") and path.startswith("/sounds/"):
            fname = urllib.parse.unquote(path[len("/sounds/") :])
            wav_path = self._sound_paths.get(Path(fname).name)
            if wav_path is not None and "/" not in fname and "\\" not in fname:
                try:
                    body = wav_path.read_bytes()
                    ctype = "audio/wav"
                    status = "200 OK"
                except OSError:
                    body = b"Not Found"
                    ctype = "text/plain; charset=utf-8"
                    status = "404 Not Found"
            else:
                body = b"Not Found"
                ctype = "text/plain; charset=utf-8"
                status = "404 Not Found"
        elif path == "/health":
            with self._lock:
                body = json.dumps({"ok": True, "clients": len(self._clients)}).encode("utf-8")
            ctype = "application/json; charset=utf-8"
            status = "200 OK"
        else:
            body = b"Not Found"
            ctype = "text/plain; charset=utf-8"
            status = "404 Not Found"

        hdr = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr + (b"" if method == "HEAD" else body))
        await writer.drain()
        writer.close()

    async def _ws_loop(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with self._lock:
            cid = self._next_client_id
            self._next_client_id += 1
            sess = _WebClientSession(cid, reader, writer)
            self._clients[cid] = sess

        try:
            with self._lock:
                init_payload = json.dumps(self._telemetry, separators=(",", ":"))
            await self._send_ws_text(sess, init_payload)

            while not self._stop_req and not sess.closed:
                hdr2 = await reader.readexactly(2)
                b1, b2 = hdr2[0], hdr2[1]
                opcode = b1 & 0x0F
                masked = bool(b2 & 0x80)
                length = b2 & 0x7F

                if length == 126:
                    length = struct.unpack("!H", await reader.readexactly(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", await reader.readexactly(8))[0]
                if length > 65536:
                    break

                mask_key = await reader.readexactly(4) if masked else b""
                payload = await reader.readexactly(length) if length else b""
                if masked and payload:
                    payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping
                    await self._send_ws_pong(sess, payload)
                    continue
                if opcode == 0x1:  # Text
                    reply = self._handle_client_json(sess, payload.decode("utf-8", errors="ignore"))
                    if reply:
                        await self._send_ws_text(sess, reply)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            sess.closed = True
            with self._lock:
                self._clients.pop(cid, None)
                if self._active_client_id == cid:
                    self._active_client_id = None
                    self._zero_motion_locked()
            try:
                writer.close()
            except Exception:
                pass
