# -*- coding: utf-8 -*-
"""Check exact joint sign conventions and quasi-static standup torque margins on open_duck_mini_v2_standup.xml."""
import os
import shutil
from pathlib import Path
import numpy as np
import mujoco


def load_scene(xml_dir: Path, scene_name: str):
    assets = {}
    for r, _, fs in os.walk(xml_dir):
        for f in fs:
            assets[f] = Path(r, f).read_bytes()
    xml = (xml_dir / scene_name).read_text(encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml, assets=assets)


def main():
    xml_dir = Path("/mnt/e/duck-lab/native/xmls")
    m = load_scene(xml_dir, "scene_standup_flat.xml")
    d = mujoco.MjData(m)
    home = m.keyframe("home")

    act_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name) for k in range(m.nu)]
    act_qpos = [int(m.jnt_qposadr[j]) for j in act_jids]
    act_qvel = [int(m.jnt_dofadr[j]) for j in act_jids]

    print("=== 1. JOINT SIGN CONVENTIONS (effect of +0.2 rad from home) ===")
    d.qpos[:] = home.qpos
    d.ctrl[:] = home.ctrl
    mujoco.mj_forward(m, d)
    base_lf = d.site("left_foot").xpos.copy()
    base_rf = d.site("right_foot").xpos.copy()
    base_hd = d.site("head").xpos.copy()

    for k in [2, 3, 4, 5, 6, 11, 12, 13]:
        name = m.actuator(k).name
        d2 = mujoco.MjData(m)
        d2.qpos[:] = home.qpos
        d2.qpos[act_qpos[k]] += 0.2
        mujoco.mj_forward(m, d2)
        dlf = (d2.site("left_foot").xpos - base_lf) * 1000
        drf = (d2.site("right_foot").xpos - base_rf) * 1000
        dhd = (d2.site("head").xpos - base_hd) * 1000
        lo, hi = m.jnt_range[act_jids[k]]
        if "left" in name:
            eff = f"dLeftFoot(mm)=[dx:{dlf[0]:+5.1f}, dy:{dlf[1]:+5.1f}, dz:{dlf[2]:+5.1f}]"
        elif "right" in name:
            eff = f"dRightFoot(mm)=[dx:{drf[0]:+5.1f}, dy:{drf[1]:+5.1f}, dz:{drf[2]:+5.1f}]"
        else:
            eff = f"dHead(mm)=[dx:{dhd[0]:+5.1f}, dy:{dhd[1]:+5.1f}, dz:{dhd[2]:+5.1f}]"
        print(f"  [{k:2d}] {name:16s} home={home.ctrl[k]:+.3f} rng=[{lo:+.2f},{hi:+.2f}]  +0.2rad => {eff}")

    print("\n=== 2. GRAVITY TORQUE AUDIT (deep squat & forward-lean standup checkpoints) ===")
    # Check static holding torque when feet are planted and robot rises from deep crouch to home
    # Use symmetric crouch offsets (respecting actual opposite signs on left vs right hip_pitch!)
    crouch_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    for c in crouch_levels:
        d2 = mujoco.MjData(m)
        d2.qpos[:] = home.qpos
        # Deepen squat: hip_pitch bends torso forward/down, knee bends more, ankle compensates
        # Based on home: L_hip=-0.63, R_hip=+0.635; L_knee=+1.368, R_knee=+1.379; L_ankle=-0.784, R_ankle=-0.796
        q_tgt = home.ctrl.copy()
        q_tgt[2] = np.clip(home.ctrl[2] - 0.50 * c, *m.jnt_range[act_jids[2]])   # L hip_pitch
        q_tgt[11] = np.clip(home.ctrl[11] + 0.50 * c, *m.jnt_range[act_jids[11]]) # R hip_pitch
        q_tgt[3] = np.clip(home.ctrl[3] + 0.20 * c, *m.jnt_range[act_jids[3]])   # L knee
        q_tgt[12] = np.clip(home.ctrl[12] + 0.20 * c, *m.jnt_range[act_jids[12]]) # R knee
        q_tgt[4] = np.clip(home.ctrl[4] - 0.30 * c, *m.jnt_range[act_jids[4]])   # L ankle
        q_tgt[13] = np.clip(home.ctrl[13] - 0.30 * c, *m.jnt_range[act_jids[13]]) # R ankle
        for k in range(m.nu):
            d2.qpos[act_qpos[k]] = q_tgt[k]
        d2.ctrl[:] = q_tgt
        mujoco.mj_forward(m, d2)
        # Drop slightly to rest on feet
        foot_z = min(d2.site("left_foot").xpos[2], d2.site("right_foot").xpos[2])
        d2.qpos[2] -= (foot_z - 0.005)
        mujoco.mj_forward(m, d2)
        for _ in range(250):
            mujoco.mj_step(m, d2)
        tau = np.abs(d2.actuator_force)
        com = d2.subtree_com[1]
        mid_f = 0.5 * (d2.site("left_foot").xpos + d2.site("right_foot").xpos)
        print(
            f"  crouch={c:.2f}: z={d2.qpos[2]:.3f}m, CoM_dx={1000*(com[0]-mid_f[0]):+5.1f}mm, "
            f"tau_hip={max(tau[2],tau[11]):.2f}Nm, tau_knee={max(tau[3],tau[12]):.2f}Nm, "
            f"tau_ankle={max(tau[4],tau[13]):.2f}Nm, tau_neck={tau[5]:.2f}Nm (limit 3.23Nm)"
        )

    print("\n=== 3. NECK PUSH-UP TORQUE AUDIT (prone chest-lift via neck_pitch) ===")
    # Start in prone_tuck0.7 on new XML, sweep neck_pitch to full +1.10 (or -0.34) to measure lifting effect!
    for neck_cmd in [-0.34, 0.0, +0.50, +1.10]:
        d2 = mujoco.MjData(m)
        d2.qpos[:] = home.qpos
        ang = 1.8
        d2.qpos[3:7] = [np.cos(ang / 2), 0.0, np.sin(ang / 2), 0.0]
        d2.qpos[2] = 0.25
        for adr, off in zip([9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
            d2.qpos[adr] += off * 0.7
        d2.ctrl[:] = d2.qpos[act_qpos]
        mujoco.mj_forward(m, d2)
        for _ in range(300):
            mujoco.mj_step(m, d2)
        z0 = float(d2.qpos[2])
        # Now command neck_pitch smoothly to neck_cmd
        peak_neck = 0.0
        for step in range(40):
            d2.ctrl[5] = neck_cmd
            for _ in range(10):
                mujoco.mj_step(m, d2)
                peak_neck = max(peak_neck, abs(float(d2.actuator_force[5])))
        up_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]
        u = float(d2.sensordata[up_adr + 2])
        print(
            f"  neck_pitch={neck_cmd:+.2f}rad: z {z0:.4f} -> {d2.qpos[2]:.4f}m (dz={1000*(d2.qpos[2]-z0):+5.1f}mm), "
            f"u={u:+.3f}, peak_neck_tau={peak_neck:.2f}Nm"
        )

    arch = Path("/mnt/e/Gemini文件/gemini生成/2026-12-02_鸭子起立物理训练")
    arch.mkdir(parents=True, exist_ok=True)
    shutil.copy2("/mnt/e/duck-lab/tools/check_joint_mechanics.py", arch / "check_joint_mechanics.py")


if __name__ == "__main__":
    main()
