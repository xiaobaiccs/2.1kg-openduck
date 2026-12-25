# -*- coding: utf-8 -*-
"""Synthesize hilarious, duck-like & BDX-style WAV sound effects for Open Duck Mini V2.

Acoustic model inspired by:
  - celphase/duck-pond (syrinx pulse train with subharmonic period-doubling + dynamic bill formants)
  - delimitry/r2d2_sound (FM droid chirps mixed with duck vocal tract resonances)

Generates 16-bit PCM mono 44.1 kHz WAV files into both:
  - e:\duck-lab\web_teleop\sounds\                      (tracked in main git repo)
  - e:\duck-lab\Open_Duck_Mini_Runtime\mini_bdx_runtime\assets\ (auto-loaded by robot Sounds)
"""

from __future__ import annotations

import shutil
import wave
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
ROOT = Path(__file__).resolve().parent.parent
OUT_WEB_SOUNDS = ROOT / "web_teleop" / "sounds"
OUT_RUNTIME_ASSETS = ROOT / "Open_Duck_Mini_Runtime" / "mini_bdx_runtime" / "assets"


def _db_peak_biquad(fc: float, q: float, gain_db: float) -> np.ndarray:
    """Peaking EQ biquad coefficients [b0, b1, b2, a0, a1, a2] for sosfilt."""
    fc = float(np.clip(fc, 60.0, SR * 0.45))
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc / SR
    alpha = np.sin(w0) / (2.0 * max(q, 0.2))
    cosw = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cosw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _syrinx_source(
    f0_curve: np.ndarray,
    rng: np.random.Generator,
    subharmonic: float = 0.42,
    rasp: float = 0.28,
    noise_amt: float = 0.06,
    bright: float = 1.0,
) -> np.ndarray:
    """Generate biological-like duck syrinx glottal pulse train with period doubling & breath noise."""
    n = len(f0_curve)
    # Slight organic frequency jitter
    jitter = 1.0 + 0.012 * np.sin(2.0 * np.pi * 23.0 * np.arange(n) / SR)
    f0 = np.maximum(f0_curve * jitter, 45.0)
    phase_inc = f0 / SR
    phase = np.cumsum(phase_inc)

    # Half-rate subharmonic phase gives signature raspy duck "period doubling"
    sub_phase = phase * 0.5
    frac = phase % 1.0
    sub_frac = sub_phase % 1.0

    # Sharp asymmetric glottal opening-closing derivative pulse (Gaussian-derivative shape)
    width = 0.14 / max(bright, 0.5)
    c1 = 0.22
    pulse = -((frac - c1) / width) * np.exp(-0.5 * ((frac - c1) / width) ** 2)
    pulse_sub = -((sub_frac - 0.18) / (width * 1.4)) * np.exp(-0.5 * ((sub_frac - 0.18) / (width * 1.4)) ** 2)

    # Rich brassy harmonics + period-doubled odd/even asymmetry
    harmonic_buzz = (
        0.55 * np.sin(2.0 * np.pi * phase)
        + 0.35 * np.sin(4.0 * np.pi * phase + 0.3)
        + 0.22 * np.sin(6.0 * np.pi * phase + 0.7)
        + rasp * np.sin(2.0 * np.pi * phase * 1.5)
    )
    exc = pulse + subharmonic * pulse_sub + 0.35 * harmonic_buzz

    # Bandpassed turbulent breath noise
    sos_bp = butter(2, [450.0, 3800.0], btype="bandpass", fs=SR, output="sos")
    breath = sosfilt(sos_bp, rng.standard_normal(n))
    return exc + noise_amt * breath


def _apply_dynamic_formants(
    sig: np.ndarray,
    f1_curve: np.ndarray,
    f2_curve: np.ndarray,
    f3_hz: float = 2950.0,
    nasal_gain: float = 12.0,
    block_size: int = 128,
) -> np.ndarray:
    """Sweep vocal-tract formant peaking filters in 128-sample blocks with smooth overlap."""
    n = len(sig)
    # Gentle low-shelf/highpass cleanup to remove DC rumble without losing chest honk
    sos_hp = butter(2, 130.0, btype="highpass", fs=SR, output="sos")
    x = sosfilt(sos_hp, sig.astype(np.float64))

    out = np.zeros(n, dtype=np.float64)
    zi1 = np.zeros((1, 2), dtype=np.float64)
    zi2 = np.zeros((1, 2), dtype=np.float64)
    zi3 = np.zeros((1, 2), dtype=np.float64)
    sos3 = _db_peak_biquad(f3_hz, q=4.5, gain_db=nasal_gain * 0.65)

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        mid = (start + end) // 2
        sos1 = _db_peak_biquad(float(f1_curve[mid]), q=5.2, gain_db=nasal_gain + 2.0)
        sos2 = _db_peak_biquad(float(f2_curve[mid]), q=6.0, gain_db=nasal_gain)
        seg = x[start:end]
        seg, zi1 = sosfilt(sos1, seg, zi=zi1)
        seg, zi2 = sosfilt(sos2, seg, zi=zi2)
        seg, zi3 = sosfilt(sos3, seg, zi=zi3)
        out[start:end] = seg

    # Soft nasal saturation adds duck warmth and punch
    return np.tanh(out * 0.42)


def _quack_syllable(
    dur_s: float,
    f0_start: float,
    f0_peak: float,
    f0_end: float,
    rng: np.random.Generator,
    f1_range: Tuple[float, float, float] = (560.0, 1120.0, 620.0),
    f2_range: Tuple[float, float, float] = (1450.0, 2380.0, 1520.0),
    subharmonic: float = 0.46,
    rasp: float = 0.30,
    noise_amt: float = 0.06,
    bright: float = 1.0,
    vibrato_hz: float = 0.0,
    vibrato_depth: float = 0.0,
) -> np.ndarray:
    """Synthesize a single expressive duck syllable with bill open/close envelope."""
    n = max(1, int(dur_s * SR))
    t = np.linspace(0.0, 1.0, n, endpoint=False)

    # Piecewise smooth contour: quick rise to 0.28, hold/bend to end
    tail = np.maximum(0.0, (t - 0.28) / 0.72)
    f0 = np.where(
        t < 0.28,
        f0_start + (f0_peak - f0_start) * np.sin((t / 0.28) * np.pi * 0.5),
        f0_peak + (f0_end - f0_peak) * (tail ** 1.15),
    )
    if vibrato_hz > 0.0 and vibrato_depth > 0.0:
        f0 = f0 * (1.0 + vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t * dur_s))

    # Bill opening ("qu-") then closing ("-ck") formant sweep
    f1 = np.where(
        t < 0.32,
        f1_range[0] + (f1_range[1] - f1_range[0]) * (t / 0.32),
        f1_range[1] + (f1_range[2] - f1_range[1]) * ((t - 0.32) / 0.68),
    )
    f2 = np.where(
        t < 0.32,
        f2_range[0] + (f2_range[1] - f2_range[0]) * (t / 0.32),
        f2_range[1] + (f2_range[2] - f2_range[1]) * ((t - 0.32) / 0.68),
    )

    src = _syrinx_source(f0, rng, subharmonic=subharmonic, rasp=rasp, noise_amt=noise_amt, bright=bright)
    shaped = _apply_dynamic_formants(src, f1, f2)

    # Punchy attack, full belly, crisp bill-snap decay
    atk = np.minimum(1.0, t / 0.06) ** 0.7
    rel = np.minimum(1.0, (1.0 - t) / 0.16) ** 1.3
    env = atk * rel
    return shaped * env


def _sine_chirp(dur_s: float, f_curve: np.ndarray, harmonics: Tuple[float, ...] = (1.0, 0.25, 0.1)) -> np.ndarray:
    n = len(f_curve)
    phase = np.cumsum(2.0 * np.pi * f_curve / SR)
    y = np.zeros(n, dtype=np.float64)
    for idx, amp in enumerate(harmonics, start=1):
        y += amp * np.sin(idx * phase)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (1.0 - t) / 0.10)
    return y * env


def _silence(dur_s: float) -> np.ndarray:
    return np.zeros(max(1, int(dur_s * SR)), dtype=np.float64)


def _normalize_and_save(sig: np.ndarray, path: Path, peak: float = 0.84) -> float:
    sig = np.nan_to_num(sig.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # 5 ms edge fade to guarantee zero DC clicks
    fade = min(int(0.005 * SR), len(sig) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    mx = float(np.max(np.abs(sig))) if len(sig) else 1.0
    if mx > 1e-6:
        sig = sig * (peak / mx)
    pcm = np.clip(sig * 32767.0, -32767.0, 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return len(pcm) / SR


# ---------------------------------------------------------------------------
# 14 Hilarious Duck Sound Recipes
# ---------------------------------------------------------------------------

def sfx_classic(rng: np.random.Generator) -> np.ndarray:
    """灵魂单嘎：饱满鼻音，尾音略沉."""
    return _quack_syllable(0.32, 185, 245, 145, rng, subharmonic=0.52, rasp=0.34, bright=1.05)


def sfx_double(rng: np.random.Generator) -> np.ndarray:
    """质疑双连嘎：一短一扬「嘎！嘎？」."""
    q1 = _quack_syllable(0.17, 210, 265, 180, rng, subharmonic=0.45)
    q2 = _quack_syllable(0.28, 220, 270, 365, rng, f1_range=(600, 1280, 920), subharmonic=0.38)
    return np.concatenate([q1, _silence(0.07), q2])


def sfx_machinegun(rng: np.random.Generator) -> np.ndarray:
    """机关枪 7 连嘎：越叫越急，音高渐升."""
    parts = []
    durs = [0.13, 0.11, 0.10, 0.09, 0.08, 0.075, 0.16]
    pitches = [220, 235, 250, 270, 295, 325, 360]
    for i, (d, p) in enumerate(zip(durs, pitches)):
        end_p = p * (0.82 if i < len(durs) - 1 else 0.72)
        parts.append(_quack_syllable(d, p * 0.9, p * 1.12, end_p, rng, subharmonic=0.48, bright=1.1))
        if i < len(durs) - 1:
            parts.append(_silence(max(0.018, 0.045 - i * 0.005)))
    return np.concatenate(parts)


def sfx_question(rng: np.random.Generator) -> np.ndarray:
    """灵魂发问「嗯嘎？？」：搞笑滑音陡升."""
    pre = _quack_syllable(0.11, 160, 185, 175, rng, f1_range=(450, 620, 520), subharmonic=0.3) * 0.55
    ask = _quack_syllable(
        0.34, 195, 260, 480, rng,
        f1_range=(520, 1180, 1380),
        f2_range=(1350, 2400, 2650),
        subharmonic=0.36,
        vibrato_hz=18.0,
        vibrato_depth=0.03,
    )
    return np.concatenate([pre, _silence(0.03), ask])


def sfx_bruh(rng: np.random.Generator) -> np.ndarray:
    """当场泄气「嘎……呃」：高起手瞬间塌调."""
    return _quack_syllable(
        0.52, 260, 290, 92, rng,
        f1_range=(780, 950, 420),
        f2_range=(1800, 1950, 1080),
        subharmonic=0.72,
        rasp=0.52,
        bright=0.85,
        vibrato_hz=11.0,
        vibrato_depth=0.05,
    )


def sfx_rubber_chicken(rng: np.random.Generator) -> np.ndarray:
    """惨叫鸡附体：标志性尖啸断崖惨叫."""
    # 1) Quick squeaky inhale
    n_in = int(0.16 * SR)
    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    inhale_f0 = 320.0 + 440.0 * t_in ** 1.4
    inhale = _quack_syllable(
        0.16, 320, 560, 760, rng,
        f1_range=(800, 1450, 1650),
        f2_range=(1900, 2800, 3100),
        subharmonic=0.18,
        bright=1.35,
    ) * 0.65
    # 2) Dramatic collapsing rubber-chicken wail with frantic vibrato
    wail = _quack_syllable(
        0.68, 720, 640, 135, rng,
        f1_range=(1350, 1150, 560),
        f2_range=(2650, 2250, 1380),
        subharmonic=0.58,
        rasp=0.45,
        bright=1.25,
        vibrato_hz=26.0,
        vibrato_depth=0.065,
    )
    return np.concatenate([inhale, _silence(0.025), wail])


def sfx_sneeze(rng: np.random.Generator) -> np.ndarray:
    """鸭式憋喷嚏「阿…阿…嘎啾！！」."""
    ah1 = _quack_syllable(0.14, 240, 310, 290, rng, subharmonic=0.2, noise_amt=0.14) * 0.45
    ah2 = _quack_syllable(0.15, 290, 390, 370, rng, subharmonic=0.2, noise_amt=0.16) * 0.62
    # Explosive burst sneeze-quack
    n_burst = int(0.09 * SR)
    sos_n = butter(2, [900.0, 5500.0], btype="bandpass", fs=SR, output="sos")
    burst = sosfilt(sos_n, rng.standard_normal(n_burst)) * np.linspace(1.0, 0.1, n_burst)
    choo = _quack_syllable(0.25, 480, 540, 150, rng, subharmonic=0.42, bright=1.3)
    choo[:n_burst] += burst * 0.55
    return np.concatenate([ah1, _silence(0.14), ah2, _silence(0.16), choo])


def sfx_giggle(rng: np.random.Generator) -> np.ndarray:
    """贱笑偷乐「嘿嘿嘎嘎嘎~」."""
    chunks = []
    notes = [(0.085, 290), (0.085, 340), (0.085, 310), (0.085, 365), (0.14, 275)]
    for i, (d, f) in enumerate(notes):
        q = _quack_syllable(d, f * 0.9, f * 1.15, f * 0.85, rng, subharmonic=0.35, bright=1.15)
        chunks.append(q * (0.78 if i < 4 else 1.0))
        chunks.append(_silence(0.032))
    return np.concatenate(chunks)


def sfx_panic(rng: np.random.Generator) -> np.ndarray:
    """惊恐救命乱叫（摔倒联动专用）."""
    parts = []
    specs = [(0.11, 460, 540), (0.09, 580, 420), (0.10, 510, 620), (0.18, 600, 210)]
    for d, f_hi, f_end in specs:
        parts.append(
            _quack_syllable(
                d, f_hi * 0.85, f_hi, f_end, rng,
                f1_range=(950, 1450, 780),
                subharmonic=0.45,
                rasp=0.4,
                bright=1.3,
                vibrato_hz=32.0,
                vibrato_depth=0.07,
            )
        )
        parts.append(_silence(0.02))
    return np.concatenate(parts)


def sfx_cyber_rant(rng: np.random.Generator) -> np.ndarray:
    """赛博鸭疯狂吐槽（BDX/R2-D2 极速电音拌嘴 + 怒嘎）."""
    parts = []
    for i in range(6):
        dur = float(rng.uniform(0.055, 0.095))
        n = int(dur * SR)
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        f_start = float(rng.uniform(520, 1650))
        f_end = float(rng.uniform(420, 2100))
        fm = f_start + (f_end - f_start) * t + 140.0 * np.sin(2.0 * np.pi * rng.uniform(18, 42) * t)
        # Blend droid sine chirp with quick nasal duck formant
        chirp = _sine_chirp(dur, np.maximum(fm, 220.0), harmonics=(1.0, 0.3, 0.15)) * 0.7
        parts.append(chirp)
        parts.append(_silence(0.02))
    # Cap the robotic rant with an indignant quack
    parts.append(_quack_syllable(0.24, 290, 340, 175, rng, subharmonic=0.5, bright=1.2))
    return np.concatenate(parts)


def sfx_level_up(rng: np.random.Generator) -> np.ndarray:
    """得意升级「叮咚~嘎！」（爬起站稳联动专用）."""
    chime_freqs = [587.3, 784.0, 1046.5]  # D5 -> G5 -> C6 cheerful fanfare
    parts = []
    for idx, f in enumerate(chime_freqs):
        dur = 0.08 if idx < 2 else 0.13
        n = int(dur * SR)
        fc = np.full(n, f, dtype=np.float64)
        parts.append(_sine_chirp(dur, fc, harmonics=(1.0, 0.25, 0.08)) * 0.68)
        parts.append(_silence(0.015))
    proud_quack = _quack_syllable(0.22, 230, 310, 260, rng, subharmonic=0.36, bright=1.15)
    parts.append(proud_quack)
    return np.concatenate(parts)


def sfx_bonk_boing(rng: np.random.Generator) -> np.ndarray:
    """铁头功 DUANG~嘎！卡通木鱼+弹簧+懵鸭叫."""
    # Bonk wooden hollow knock
    dur_b = 0.14
    nb = int(dur_b * SR)
    tb = np.linspace(0.0, dur_b, nb, endpoint=False)
    f_bonk = 460.0 * np.exp(-16.0 * tb) + 190.0
    bonk = np.sin(np.cumsum(2.0 * np.pi * f_bonk / SR)) * np.exp(-22.0 * tb)
    # Cartoon spring boing
    dur_s = 0.26
    ns = int(dur_s * SR)
    ts = np.linspace(0.0, dur_s, ns, endpoint=False)
    f_boing = 180.0 + 340.0 * (ts / dur_s) + 95.0 * np.sin(2.0 * np.pi * 16.0 * ts)
    boing = _sine_chirp(dur_s, f_boing, harmonics=(1.0, 0.35)) * np.exp(-4.0 * ts) * 0.72
    # Confused little quack
    mini_q = _quack_syllable(0.18, 220, 255, 315, rng, subharmonic=0.4)
    return np.concatenate([bonk, boing, _silence(0.03), mini_q])


def sfx_dialup_duck(rng: np.random.Generator) -> np.ndarray:
    """大脑过载死机鸭：芯片卡顿电音 + 懵逼小嘎."""
    parts = []
    # Stuttering glitch tones
    for f in (980, 1420, 980, 620, 1850, 410):
        dur = 0.048
        n = int(dur * SR)
        tone = _sine_chirp(dur, np.full(n, float(f)), harmonics=(1.0, 0.4, 0.2)) * 0.6
        parts.append(tone)
        parts.append(_silence(0.015))
    parts.append(_silence(0.08))
    parts.append(_quack_syllable(0.16, 175, 190, 265, rng, subharmonic=0.35))
    return np.concatenate(parts)


def sfx_dizzy_spin(rng: np.random.Generator) -> np.ndarray:
    """晕头转向滑稽哨 + 醉酒嘎."""
    dur_w = 0.42
    nw = int(dur_w * SR)
    tw = np.linspace(0.0, dur_w, nw, endpoint=False)
    fw = 520.0 + 260.0 * np.sin(2.0 * np.pi * 7.5 * tw)
    wobble = _sine_chirp(dur_w, fw, harmonics=(1.0, 0.2)) * 0.65
    drunk_q = _quack_syllable(
        0.30, 230, 180, 130, rng,
        subharmonic=0.55,
        vibrato_hz=9.0,
        vibrato_depth=0.09,
    )
    return np.concatenate([wobble, _silence(0.03), drunk_q])


RECIPES: list[Tuple[str, Callable[[np.random.Generator], np.ndarray], str]] = [
    ("quack_classic.wav", sfx_classic, "嘎——！(灵魂单嘎)"),
    ("quack_double.wav", sfx_double, "嘎！嘎？"),
    ("quack_machinegun.wav", sfx_machinegun, "嘎嘎嘎嘎嘎！(机关枪)"),
    ("quack_question.wav", sfx_question, "嗯嘎？？(灵魂发问)"),
    ("quack_bruh.wav", sfx_bruh, "嘎……呃 (当场泄气)"),
    ("quack_rubber_chicken.wav", sfx_rubber_chicken, "啊——嘎！！(惨叫鸡附体)"),
    ("quack_sneeze.wav", sfx_sneeze, "阿…阿…嘎啾！！"),
    ("quack_giggle.wav", sfx_giggle, "嘿嘿嘎嘎~ (坏笑)"),
    ("quack_panic.wav", sfx_panic, "救命嘎嘎嘎！！"),
    ("quack_cyber_rant.wav", sfx_cyber_rant, "哔哩嘟噜嘎！(赛博吐槽)"),
    ("quack_level_up.wav", sfx_level_up, "叮咚~ 嘎！(得意)"),
    ("quack_bonk_boing.wav", sfx_bonk_boing, "DUANG~ 嘎！(铁头功)"),
    ("quack_dialup_duck.wav", sfx_dialup_duck, "CPU过载…嘎？"),
    ("quack_dizzy_spin.wav", sfx_dizzy_spin, "咻哇咻哇~ 嘎晕"),
]


def main() -> None:
    rng = np.random.default_rng(20261213)
    OUT_WEB_SOUNDS.mkdir(parents=True, exist_ok=True)
    OUT_RUNTIME_ASSETS.mkdir(parents=True, exist_ok=True)

    print(f"Generating {len(RECIPES)} duck WAV sound effects ({SR} Hz, 16-bit mono PCM)...")
    for fname, fn, caption in RECIPES:
        sig = fn(rng)
        dst_web = OUT_WEB_SOUNDS / fname
        dur = _normalize_and_save(sig, dst_web)
        dst_rt = OUT_RUNTIME_ASSETS / fname
        shutil.copy2(dst_web, dst_rt)
        print(f"  [OK] {fname:26s} {dur:5.2f}s  ({dst_web.stat().st_size:6d} B)  {caption}")

    print(f"\nSynced all {len(RECIPES)} files to:\n  1) {OUT_WEB_SOUNDS}\n  2) {OUT_RUNTIME_ASSETS}")


if __name__ == "__main__":
    main()
