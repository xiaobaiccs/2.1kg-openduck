# -*- coding: utf-8 -*-
"""Hardened Raspberry Pi IMU driver for Open Duck Mini V2 (BNO055 + BNO085/BNO08X auto-detect).

Key Pi Zero 2W reliability upgrades:
  1. Software I2C priority (dtoverlay=i2c-gpio -> /dev/i2c-3 via adafruit_extended_bus.ExtendedI2C)
     completely eliminates Raspberry Pi BCM2710A1 hardware I2C clock-stretching deadlocks with BNO055.
  2. Auto-probes BNO055 (0x28 / 0x29, IMUPLUS 6-axis magnet-free mode) AND BNO08X/BNO085
     (0x4A / 0x4B, Game Rotation Vector 6-axis magnet-free mode).
  3. Drops redundant BNO055 ``dev.gravity`` I2C read (cuts 33% I2C traffic and derives BOTH
     ``projected_gravity`` and ``yaw_6axis`` consistently from the same unit quaternion).
  4. Filters I2C dropouts, NaNs, and >35 rad/s bit-flip spikes; applies SO(3) ``imu_rot_matrix``.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np


def quat_to_rotmat(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 sensor-to-world rotation matrix."""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-6:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_projected_gravity(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Compute R_ws^T @ [0, 0, -1] = -R_ws[2, :] from sensor-to-world unit quaternion (w, x, y, z)."""
    rmat = quat_to_rotmat(w, x, y, z)
    return (-rmat[2, :]).astype(np.float32)


class PiImu:
    """Thread-safe 6-axis magnet-immune IMU reader outputting MuJoCo-aligned (gyro, projected_gravity)."""

    MAX_VALID_GYRO_RAD_S = 35.0

    def __init__(
        self,
        sampling_hz: float = 100.0,
        upside_down: bool = False,
        imu_rot_matrix: Optional[np.ndarray] = None,
        chip_preference: str = "auto",  # "auto" | "bno055" | "bno08x"
        i2c_bus: Optional[int] = 3,     # Prefer software i2c-gpio /dev/i2c-3; fallback to hw I2C
    ):
        self.sampling_hz = float(sampling_hz)
        self.upside_down = bool(upside_down)
        self.i2c_bus = i2c_bus
        self.bus_label = "hw-i2c"
        self.rot = (
            np.eye(3, dtype=np.float64)
            if imu_rot_matrix is None
            else np.asarray(imu_rot_matrix, dtype=np.float64).reshape(3, 3)
        )
        self.chip_name = "unknown"
        self._lock = threading.Lock()
        self._gyro = np.zeros(3, dtype=np.float32)
        self._pg = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._yaw_6axis: Optional[float] = None
        self._last_ok_mono = 0.0
        self._ok_count = 0
        self._drop_count = 0
        self._hz_ema = 0.0
        self._stop = False

        self._backend, self.chip_name = self._init_hardware(chip_preference)
        self._thread = threading.Thread(target=self._worker, name="pi-imu-worker", daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            if self._ok_count > 0:
                break
            time.sleep(0.01)

    def _open_i2c_bus(self) -> Any:
        # Prefer software i2c-gpio (/dev/i2c-3) via adafruit_extended_bus to avoid BCM2710A1 clock-stretch lockups
        if self.i2c_bus is not None and os.path.exists(f"/dev/i2c-{self.i2c_bus}"):
            try:
                from adafruit_extended_bus import ExtendedI2C

                i2c = ExtendedI2C(int(self.i2c_bus))
                self.bus_label = f"sw-i2c-{self.i2c_bus}"
                return i2c
            except Exception as exc:
                print(f"[IMU] 打开软件 I2C /dev/i2c-{self.i2c_bus} 失败 ({exc})，回退到默认 busio.I2C...", flush=True)

        import board
        import busio

        self.bus_label = "hw-i2c-1"
        return busio.I2C(board.SCL, board.SDA)

    def _init_hardware(self, pref: str) -> Tuple[Any, str]:
        i2c = self._open_i2c_bus()
        errors = []

        if pref in ("auto", "bno08x"):
            # Probe BNO085/BNO08X first if preferred or auto (native 400Hz DSP, no clock-stretch issue)
            for addr in (0x4A, 0x4B):
                try:
                    from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE
                    from adafruit_bno08x.i2c import BNO08X_I2C

                    dev = BNO08X_I2C(i2c, address=addr)
                    # Explicitly request 100 Hz (10000 us); default is 50000 us (20 Hz), 2.5x too slow for 50 Hz RL!
                    report_us = max(5000, int(round(1_000_000.0 / max(self.sampling_hz, 50.0))))
                    try:
                        dev.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR, report_us)
                        dev.enable_feature(BNO_REPORT_GYROSCOPE, report_us)
                    except TypeError:
                        dev.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR)
                        dev.enable_feature(BNO_REPORT_GYROSCOPE)
                    time.sleep(0.08)
                    return ("bno08x", dev), f"BNO08X@0x{addr:02X}({self.bus_label},GameQuat-6Axis,{1_000_000 // report_us}Hz)"
                except Exception as exc:
                    errors.append(f"BNO08X@0x{addr:02X}: {exc}")

        if pref in ("auto", "bno055"):
            for addr in (0x28, 0x29):
                try:
                    import adafruit_bno055

                    dev = adafruit_bno055.BNO055_I2C(i2c, address=addr)
                    # IMUPLUS_MODE = 6-axis hardware fusion (accel + gyro, magnetometer OFF!)
                    dev.mode = adafruit_bno055.CONFIG_MODE
                    time.sleep(0.05)
                    if self.upside_down:
                        dev.axis_remap = (
                            adafruit_bno055.AXIS_REMAP_Y,
                            adafruit_bno055.AXIS_REMAP_X,
                            adafruit_bno055.AXIS_REMAP_Z,
                            adafruit_bno055.AXIS_REMAP_NEGATIVE,
                            adafruit_bno055.AXIS_REMAP_NEGATIVE,
                            adafruit_bno055.AXIS_REMAP_NEGATIVE,
                        )
                    else:
                        dev.axis_remap = (
                            adafruit_bno055.AXIS_REMAP_Y,
                            adafruit_bno055.AXIS_REMAP_X,
                            adafruit_bno055.AXIS_REMAP_Z,
                            adafruit_bno055.AXIS_REMAP_NEGATIVE,
                            adafruit_bno055.AXIS_REMAP_POSITIVE,
                            adafruit_bno055.AXIS_REMAP_POSITIVE,
                        )
                    time.sleep(0.05)
                    dev.mode = adafruit_bno055.IMUPLUS_MODE
                    time.sleep(0.08)
                    return ("bno055", dev), f"BNO055@0x{addr:02X}({self.bus_label},IMUPLUS-6Axis)"
                except Exception as exc:
                    errors.append(f"BNO055@0x{addr:02X}: {exc}")

        raise RuntimeError(
            f"未能检测到 BNO085/BNO08X 或 BNO055 IMU (bus={self.bus_label})，请检查躯干端 I2C 接线与 setup_pi.sh 软件 I2C 配置: "
            + " | ".join(errors)
        )

    def _read_raw_once(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        kind, dev = self._backend
        if kind == "bno055":
            # Read ONLY gyro + quaternion (drops redundant dev.gravity -> -33% I2C load & unified frame)
            g_raw = dev.gyro
            q_raw = dev.quaternion
            if g_raw is None or q_raw is None:
                return None
            if any(v is None for v in g_raw) or any(v is None for v in q_raw):
                return None
            qw, qx, qy, qz = (float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3]))
            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn < 0.2:
                return None
            rmat_ws = quat_to_rotmat(qw, qx, qy, qz)
            gyro = np.array(g_raw, dtype=np.float64)
            return gyro, -rmat_ws[2, :], rmat_ws

        # BNO08X: game_quaternion returns (qx, qy, qz, qw) integrated at 400 Hz on DSP (magnet-free)
        q_xyzw = dev.game_quaternion
        g_raw = dev.gyro
        if q_xyzw is None or g_raw is None:
            return None
        if any(v is None for v in q_xyzw) or any(v is None for v in g_raw):
            return None
        qx, qy, qz, qw = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn < 0.2:
            return None
        rmat_ws = quat_to_rotmat(qw, qx, qy, qz)
        gyro = np.array(g_raw, dtype=np.float64)
        return gyro, -rmat_ws[2, :], rmat_ws

    def _worker(self) -> None:
        dt = 1.0 / max(self.sampling_hz, 20.0)
        while not self._stop:
            t0 = time.monotonic()
            try:
                out = self._read_raw_once()
            except Exception:
                out = None

            if out is None:
                with self._lock:
                    self._drop_count += 1
                time.sleep(0.003)
                continue

            gyro, pg, rmat_ws = out
            if (
                not np.all(np.isfinite(gyro))
                or not np.all(np.isfinite(pg))
                or not np.all(np.isfinite(rmat_ws))
                or float(np.max(np.abs(gyro))) > self.MAX_VALID_GYRO_RAD_S
                or float(np.linalg.norm(pg)) < 0.5
            ):
                with self._lock:
                    self._drop_count += 1
                time.sleep(0.003)
                continue

            pg = pg / float(np.linalg.norm(pg))
            rot_snap = self.rot
            gyro_cal = (rot_snap @ gyro).astype(np.float32)
            pg_cal = (rot_snap @ pg).astype(np.float32)
            # Body +X forward axis expressed in IMU world frame: rmat_wb[:, 0] = rmat_ws @ rot[0, :]
            fwd_w = rmat_ws @ rot_snap[0, :]
            yaw_6axis = math.atan2(float(fwd_w[1]), float(fwd_w[0]))

            now_ok = time.monotonic()
            with self._lock:
                if self._last_ok_mono > 0.0:
                    inst_dt = max(now_ok - self._last_ok_mono, 1e-4)
                    inst_hz = 1.0 / inst_dt
                    self._hz_ema = inst_hz if self._hz_ema <= 0.0 else (0.9 * self._hz_ema + 0.1 * inst_hz)
                self._gyro = gyro_cal
                self._pg = pg_cal
                self._yaw_6axis = yaw_6axis
                self._last_ok_mono = now_ok
                self._ok_count += 1

            elapsed = time.monotonic() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    def get_state(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (gyro_rad_s[3], projected_gravity[3], stale_age_seconds)."""
        now = time.monotonic()
        with self._lock:
            age = (now - self._last_ok_mono) if self._last_ok_mono > 0 else 999.0
            return self._gyro.copy(), self._pg.copy(), age

    def get_yaw_6axis(self) -> Optional[float]:
        """Return 6-axis magnet-free yaw (rad), or None if unavailable."""
        with self._lock:
            return self._yaw_6axis

    def get_raw_unrotated(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return unrotated (gyro, pg, age) prior to imu_rot_matrix (used by preflight_wizard)."""
        gyro, pg, age = self.get_state()
        inv = self.rot.T
        return (inv @ gyro).astype(np.float32), (inv @ pg).astype(np.float32), age

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "chip": self.chip_name,
                "bus": self.bus_label,
                "ok_count": self._ok_count,
                "drop_count": self._drop_count,
                "hz": round(self._hz_ema, 1),
            }

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=0.5)
