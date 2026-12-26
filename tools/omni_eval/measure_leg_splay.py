# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sim_standup_and_walk as ssw


def measure_splay(onnx_path: str):
    ctrl = ssw.DualPolicyDuckController(walk_onnx=Path(onnx_path), heading_hold=True)
    home = np.degrees(ctrl.default_ctrl)
    print(f"\n=== {Path(onnx_path).name} ===")
    print(
        f"HOME hip_yaw(L,R)=({home[0]:+.1f}, {home[9]:+.1f}) "
        f"hip_roll(L,R)=({home[1]:+.1f}, {home[10]:+.1f})"
    )

    cases = [
        ("stand", (0.0, 0.0, 0.0)),
        ("fwd +0.15", (0.15, 0.0, 0.0)),
        ("fwd +0.25", (0.25, 0.0, 0.0)),
        ("back -0.15", (-0.15, 0.0, 0.0)),
        ("back -0.22", (-0.22, 0.0, 0.0)),
        ("left +0.18", (0.0, 0.18, 0.0)),
    ]
    for name, cmd in cases:
        ctrl.reset_standing()
        q_log = []
        pos0 = None
        for t in range(300):  # 6s
            c = (0.0, 0.0, 0.0) if t < 50 else cmd
            ctrl.step(*c)
            if t == 100:
                pos0 = ctrl.data.qpos[:2].copy()
            if t >= 100:
                q_log.append(np.degrees(ctrl.data.qpos[ctrl.act_qpos].copy()))
        q_arr = np.array(q_log)
        dx, dy = ctrl.data.qpos[0] - pos0[0], ctrl.data.qpos[1] - pos0[1]
        vx_mean, vy_mean = dx / 4.0, dy / 4.0
        # 0:L_yaw, 1:L_roll, 9:R_yaw, 10:R_roll
        ly_m, ly_mn, ly_mx = q_arr[:, 0].mean(), q_arr[:, 0].min(), q_arr[:, 0].max()
        ry_m, ry_mn, ry_mx = q_arr[:, 9].mean(), q_arr[:, 9].min(), q_arr[:, 9].max()
        lr_m, lr_mn, lr_mx = q_arr[:, 1].mean(), q_arr[:, 1].min(), q_arr[:, 1].max()
        rr_m, rr_mn, rr_mx = q_arr[:, 10].mean(), q_arr[:, 10].min(), q_arr[:, 10].max()
        print(
            f"{name:10s} | vx={vx_mean:+.3f} vy={vy_mean:+.3f} | "
            f"roll L={lr_m:+5.1f}[{lr_mn:+5.1f},{lr_mx:+5.1f}] "
            f"R={rr_m:+5.1f}[{rr_mn:+5.1f},{rr_mx:+5.1f}] | "
            f"yaw L={ly_m:+5.1f}[{ly_mn:+5.1f},{ly_mx:+5.1f}] "
            f"R={ry_m:+5.1f}[{ry_mn:+5.1f},{ry_mx:+5.1f}]"
        )

    print("-- Phone 50%/75% gear stop-to-move (3s stand -> 4s move) --")
    phone_cases = [
        ("50% fwd +0.15", (0.15, 0.0, 0.0)),
        ("75% fwd +0.225", (0.225, 0.0, 0.0)),
        ("50% back -0.125", (-0.125, 0.0, 0.0)),
        ("75% back -0.1875", (-0.1875, 0.0, 0.0)),
        ("75% left +0.15", (0.0, 0.15, 0.0)),
        ("75% right -0.15", (0.0, -0.15, 0.0)),
    ]
    for name, cmd in phone_cases:
        ctrl.reset_standing()
        for _ in range(150):  # 3s stand
            ctrl.step(0.0, 0.0, 0.0)
        p0 = ctrl.data.qpos[:2].copy()
        for _ in range(200):  # 4s move
            ctrl.step(*cmd)
        dp = ctrl.data.qpos[:2] - p0
        print(f"  {name:18s}: dx={dp[0]:+.3f}m, dy={dp[1]:+.3f}m, z={ctrl.data.qpos[2]:.3f}m")


if __name__ == "__main__":
    for p in (sys.argv[1:] or [str(ssw.DEFAULT_WALK_ONNX)]):
        measure_splay(p)
