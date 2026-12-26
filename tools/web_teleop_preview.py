# -*- coding: utf-8 -*-
"""Standalone PC + Mobile Browser UI & Feel Preview Server for Open Duck Mini V2.

Runs WebController on 0.0.0.0:8080 without touching real motors or requiring MuJoCo,
simulating 50 Hz duck attitude/telemetry (WALK <-> STANDUP) so you can inspect and tune
UI layout, dual-joystick touch feel, speed gears, E-STOP, and RTT latency directly in
PC browsers or on your phone over Wi-Fi LAN.

Usage:
    python tools/web_teleop_preview.py --open
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from web_teleop.web_controller import WebController, get_lan_ips  # noqa: E402
except ImportError:
    RUNTIME_PKG = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime"
    if str(RUNTIME_PKG) not in sys.path:
        sys.path.insert(0, str(RUNTIME_PKG))
    from mini_bdx_runtime.web_controller import WebController, get_lan_ips  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Mini V2 Web Teleop UI Preview Server")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--open", action="store_true", help="Auto-open default browser on PC")
    args = ap.parse_args()

    ctrl = WebController(host="0.0.0.0", port=args.port, preview_mode=True)
    lan_ips = get_lan_ips()

    print("=" * 64)
    print("  Open Duck Mini V2 手机网页遥控界面预览服务已启动")
    print("=" * 64)
    print(f"  电脑本机查看 : http://127.0.0.1:{ctrl.port}")
    if lan_ips:
        for ip in lan_ips:
            print(f"  手机同局域网 : http://{ip}:{ctrl.port}")
    else:
        print("  (未检测到局域网 IPv4，请用 ipconfig 查看 Wi-Fi IP)")
    print("  提示: 电脑浏览器按 F12 切手机横屏即可预览真机比例；按 Ctrl+C 退出。")
    print("=" * 64, flush=True)

    if args.open:
        webbrowser.open(f"http://127.0.0.1:{ctrl.port}")

    state = "WALK"
    paused = False
    projector = False
    freq_offset = 0.0
    fall_timer = 0.0
    gait_t = 0.0
    dt = 0.02

    try:
        while True:
            t0 = time.monotonic()
            cmds, btns, lt, rt = ctrl.get_last_command()
            actions = ctrl.pop_pending_actions()

            if "estop" in actions or "torque_off" in actions:
                paused = True
                print("[UI] E-STOP / 软卸力 -> 已暂停（幂等）", flush=True)
            elif "resume" in actions:
                paused = False
                print("[UI] 恢复运行", flush=True)
            elif btns.A.triggered:
                paused = not paused
                print(f"[UI] E-STOP / 暂停 -> {paused}", flush=True)
            if btns.X.triggered:
                projector = not projector
                print(f"[UI] 投影灯 -> {projector}", flush=True)
            if btns.B.triggered:
                print("[UI] 播放随机音效 (B)", flush=True)
            if btns.Y.triggered:
                print(f"[UI] 头部控制模式 -> {ctrl.head_control_mode}", flush=True)
            if btns.dpad_up.triggered:
                freq_offset = round(min(0.40, freq_offset + 0.05), 2)
            if btns.dpad_down.triggered:
                freq_offset = round(max(-0.40, freq_offset - 0.05), 2)

            if "sim_fall" in actions:
                state = "STANDUP"
                fall_timer = 1.25
                print("[Preview] 触发模拟摔倒 -> 切换 STANDUP", flush=True)
            if "sim_stand" in actions:
                state = "WALK"
                fall_timer = 0.0
                paused = False
                print("[Preview] 预览姿态重置 -> WALK", flush=True)

            vx, vy, wz = float(cmds[0]), float(cmds[1]), float(cmds[2])
            if paused:
                pitch_deg, roll_deg, z, u = 0.0, 0.0, 0.164, 1.0
            elif state == "STANDUP":
                fall_timer = max(0.0, fall_timer - dt)
                progress = 1.0 - (fall_timer / 1.25)
                pitch_deg = 95.0 * (1.0 - progress) ** 1.4
                roll_deg = 14.0 * math.sin(progress * math.pi)
                z = 0.053 + (0.164 - 0.053) * (progress ** 1.2)
                u = math.cos(math.radians(pitch_deg)) * math.cos(math.radians(roll_deg))
                if fall_timer <= 0.0:
                    state = "WALK"
            else:
                speed_mag = math.hypot(vx / 0.15, vy / 0.20)
                if speed_mag > 0.02 or abs(wz) > 0.02:
                    rate = 2.6 * (1.3 if btns.LB.is_pressed else 1.0 + freq_offset)
                    gait_t += dt * rate
                    roll_deg = 4.5 * math.sin(2.0 * math.pi * gait_t) * min(1.0, speed_mag + 0.3) + (-wz * 4.0)
                    pitch_deg = vx * 28.0 + 1.5 * math.cos(4.0 * math.pi * gait_t)
                    z = 0.164 - 0.006 * abs(math.sin(2.0 * math.pi * gait_t))
                else:
                    roll_deg = ctrl.head_control_mode and (float(cmds[6]) * 20.0) or 0.0
                    pitch_deg = ctrl.head_control_mode and (float(cmds[4]) * 18.0) or 0.0
                    z = 0.164
                u = math.cos(math.radians(pitch_deg)) * math.cos(math.radians(roll_deg))

            ctrl.update_telemetry(
                state=state,
                paused=paused,
                projector=projector,
                freq_offset=freq_offset,
                z=round(z, 3),
                u=round(u, 3),
                pitch_deg=round(pitch_deg, 1),
                roll_deg=round(roll_deg, 1),
                vx_cmd=round(vx, 3),
                vy_cmd=round(vy, 3),
                wz_cmd=round(wz, 3),
            )

            elapsed = time.monotonic() - t0
            time.sleep(max(0.0, dt - elapsed))
    except KeyboardInterrupt:
        print("\n正在关闭预览服务...")
    finally:
        ctrl.stop()


if __name__ == "__main__":
    main()
