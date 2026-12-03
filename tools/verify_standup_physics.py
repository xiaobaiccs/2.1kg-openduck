# -*- coding: utf-8 -*-
"""Build open_duck_mini_v2_standup.xml from open_duck_mini_v2.xml and verify physics."""
import os
import shutil
from pathlib import Path
import numpy as np
import mujoco


def build_standup_xml(xml_dir: Path) -> Path:
    src = (xml_dir / "open_duck_mini_v2.xml").read_text(encoding="utf-8")
    xml = src

    old_opt = (
        '  <option iterations="1" ls_iterations="5">\n'
        '    <flag eulerdamp="disable"/>\n'
        '  </option>'
    )
    new_opt = '  <option timestep="0.002" iterations="15" ls_iterations="10"/>'
    assert old_opt in xml, "old_opt not found"
    xml = xml.replace(old_opt, new_opt, 1)

    old_coll = (
        '      <default class="collision">\n'
        '        <!-- contype=2 conaffinity=1：与地板(1,0)接触，不与身体碰撞图元(4,1)自碰 -->\n'
        '        <geom group="3" contype="2" conaffinity="1"/>\n'
        '      </default>\n'
        '      <!-- 倒地起身用身体-地板碰撞图元（v2.7 模型级修复）：\n'
        '           原模型全身只有 2 个脚底碰撞 geom，倒地时身体直接穿过地板\n'
        '           （训练 MJX 与原生仿真同病），起身在物理上不可能。\n'
        '           仿官方 microduck_rl standup 的 FULL_COLLISION 设计：\n'
        '           contype=4 conaffinity=1 → 只与地板(1,0)碰撞，不与脚(2,1)/自身互碰；\n'
        '           condim=1 → 只提供法向支撑（无摩擦），起身推力来自法向力；\n'
        '           density=0 → 零质量，不改变任何动力学（身体有显式 inertial）。 -->\n'
        '      <default class="body_floor_collision">\n'
        '        <geom contype="4" conaffinity="1" condim="1" density="0" group="3"/>\n'
        '      </default>'
    )
    new_coll = (
        '      <default class="collision">\n'
        '        <!-- 脚底 TPU 高摩擦接触：contype=2 conaffinity=1，优先用脚底摩擦系数(priority=1) -->\n'
        '        <geom group="3" contype="2" conaffinity="1" condim="3" priority="1" friction="1.0 0.005 0.0001"/>\n'
        '      </default>\n'
        '      <!-- 高保真起立用身体-地板碰撞类：\n'
        '           contype=4 conaffinity=1 → 仅与地板(1,0)接触，避免相邻打印件虚假自碰；\n'
        '           condim=3, friction=0.4 → 真实 3D 打印 PLA/PETG 外壳摩擦（非零摩擦冰面），支持头部/前胸撑地发力；\n'
        '           priority=1 → 使用外壳自身摩擦系数；\n'
        '           density=0 → 零质量，不改变任何刚体惯性。 -->\n'
        '      <default class="body_floor_collision">\n'
        '        <geom contype="4" conaffinity="1" condim="3" priority="1" friction="0.4 0.005 0.0001" density="0" group="3"/>\n'
        '      </default>'
    )
    assert old_coll in xml, "old_coll not found"
    xml = xml.replace(old_coll, new_coll, 1)

    old_trunk = (
        '        <!-- 身体-地板碰撞：躯干下腹+上背双胶囊（沿身体横轴 y） -->\n'
        '        <geom name="trunk_belly_collision" class="body_floor_collision" type="capsule"\n'
        '          fromto="-0.019 -0.05 0.045  -0.019 0.05 0.045" size="0.029"/>\n'
        '        <geom name="trunk_back_collision" class="body_floor_collision" type="capsule"\n'
        '          fromto="-0.019 -0.05 0.095  -0.019 0.05 0.095" size="0.024"/>'
    )
    new_trunk = (
        '        <!-- 躯干高保真外壳碰撞（精确贴合 body_front/back/middle STL 凸包，消除前胸 2.9cm / 后背 10.6cm 穿模） -->\n'
        '        <geom name="trunk_front_collision" class="body_floor_collision" type="mesh"\n'
        '          pos="-0.019 0 0.0648909" quat="1 0 0 0" mesh="body_front"/>\n'
        '        <geom name="trunk_back_collision" class="body_floor_collision" type="mesh"\n'
        '          pos="-0.019 0 0.0648909" quat="1 0 0 0" mesh="body_back"/>\n'
        '        <geom name="trunk_mid_bottom_collision" class="body_floor_collision" type="mesh"\n'
        '          pos="-0.019 0 0.0648909" quat="1 0 0 0" mesh="body_middle_bottom"/>\n'
        '        <geom name="trunk_mid_top_collision" class="body_floor_collision" type="mesh"\n'
        '          pos="-0.019 0 0.0648909" quat="1 0 0 0" mesh="body_middle_top"/>'
    )
    assert old_trunk in xml, "old_trunk not found"
    xml = xml.replace(old_trunk, new_trunk, 1)

    old_head = (
        '                <!-- 身体-地板碰撞：头部球（仰倒时后脑勺撑地） -->\n'
        '                <geom name="head_collision" class="body_floor_collision" type="sphere"\n'
        '                  pos="-0.012 -0.003 -0.018" size="0.028"/>'
    )
    new_head = (
        '                <!-- 头部高保真外壳碰撞（head.stl 凸包，完整覆盖鸭嘴/前额/后脑勺，不含脆弱天线） -->\n'
        '                <geom name="head_collision" class="body_floor_collision" type="mesh"\n'
        '                  pos="-0.12906 1.92717e-17 0.06095" quat="0.707107 2.80428e-16 0.707107 5.82867e-16"\n'
        '                  mesh="head"/>'
    )
    assert old_head in xml, "old_head not found"
    xml = xml.replace(old_head, new_head, 1)

    old_lthigh = (
        '              <!-- 身体-地板碰撞：左大腿胶囊（沿大腿 -y 轴线） -->\n'
        '              <geom name="left_thigh_collision" class="body_floor_collision" type="capsule"\n'
        '                fromto="0 0 0.010  0 -0.078 0.010" size="0.016"/>'
    )
    new_lthigh = (
        '              <!-- 左大腿外壳碰撞（精确贴合 left_cache.stl） -->\n'
        '              <geom name="left_thigh_collision" class="body_floor_collision" type="mesh"\n'
        '                pos="0.01606 0.065 0.10915" quat="0.707107 -0.707107 3.33067e-16 5.76761e-16"\n'
        '                mesh="left_cache"/>'
    )
    assert old_lthigh in xml, "old_lthigh not found"
    xml = xml.replace(old_lthigh, new_lthigh, 1)

    old_rthigh = (
        '              <!-- 身体-地板碰撞：右大腿胶囊（沿大腿 +y 轴线） -->\n'
        '              <geom name="right_thigh_collision" class="body_floor_collision" type="capsule"\n'
        '                fromto="0 0 0.011  0 0.078 0.011" size="0.016"/>'
    )
    new_rthigh = (
        '              <!-- 右大腿外壳碰撞（精确贴合 right_cache.stl） -->\n'
        '              <geom name="right_thigh_collision" class="body_floor_collision" type="mesh"\n'
        '                pos="0.01606 -0.065 0.1092" quat="0.707107 0.707107 -3.33067e-16 -3.92523e-16"\n'
        '                mesh="right_cache"/>'
    )
    assert old_rthigh in xml, "old_rthigh not found"
    xml = xml.replace(old_rthigh, new_rthigh, 1)

    shin_anchor = (
        '                <inertial pos="5.01859e-06 -0.0577465 0.0181136" mass="0.07259"\n'
        '                  fullinertia="4.99575e-05 1.87273e-05 4.23932e-05 1.03817e-08 2.25175e-09 8.81049e-08"/>'
    )
    assert xml.count(shin_anchor) == 2, f"expected 2 shin anchors, got {xml.count(shin_anchor)}"
    lshin_rep = shin_anchor + (
        '\n                <!-- 左小腿碰撞盒（贴合腿连杆实测局部包围盒，防止膝/小腿穿地） -->\n'
        '                <geom name="left_shin_collision" class="body_floor_collision" type="box"\n'
        '                  pos="0 -0.0241 0.0185" size="0.0154 0.0355 0.0224"/>'
    )
    rshin_rep = shin_anchor + (
        '\n                <!-- 右小腿碰撞盒（贴合腿连杆实测局部包围盒，防止膝/小腿穿地） -->\n'
        '                <geom name="right_shin_collision" class="body_floor_collision" type="box"\n'
        '                  pos="0 -0.0241 0.0185" size="0.0154 0.0355 0.0224"/>'
    )
    xml = xml.replace(shin_anchor, lshin_rep, 1)
    idx = xml.rfind(shin_anchor)
    xml = xml[:idx] + rshin_rep + xml[idx + len(shin_anchor):]

    out_path = xml_dir / "open_duck_mini_v2_standup.xml"
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def load_scene(xml_dir: Path, scene_name: str):
    assets = {}
    for r, _, fs in os.walk(xml_dir):
        for f in fs:
            assets[f] = Path(r, f).read_bytes()
    xml = (xml_dir / scene_name).read_text(encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml, assets=assets)


def min_visual_mesh_z(m, d, exclude=("antenna",)):
    worst = ("", 999.0)
    for gid in range(m.ngeom):
        g = m.geom(gid)
        if g.type != mujoco.mjtGeom.mjGEOM_MESH or int(g.dataid[0]) < 0:
            continue
        mname = m.mesh(int(g.dataid[0])).name
        if any(s in mname for s in exclude):
            continue
        mid = int(g.dataid[0])
        vadr, vnum = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        verts = m.mesh_vert[vadr : vadr + vnum]
        pos = d.geom_xpos[gid]
        mat = d.geom_xmat[gid].reshape(3, 3)
        zmin = float((verts @ mat.T + pos)[:, 2].min())
        if zmin < worst[1]:
            worst = (mname, zmin)
    return worst


def run_drop_checks(m, label):
    print(f"\n=== DROP & PENETRATION AUDIT: {label} ===")
    home = m.keyframe("home")
    act_qpos = [
        m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name)]
        for k in range(m.nu)
    ]
    up_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]

    cases = [
        ("standing_home", [0, 1, 0], 0.0, 0.0, 0.17),
        ("prone_tuck0.7", [0, 1, 0], 1.8, 0.7, 0.25),
        ("prone_straight", [0, 1, 0], 1.7, 0.0, 0.25),
        ("side_tuck0.5", [1, 0, 0], 1.57, 0.5, 0.25),
        ("supine_straight", [0, 1, 0], -1.6, 0.0, 0.25),
    ]
    for cname, axis, ang, tuck, z0 in cases:
        d = mujoco.MjData(m)
        d.qpos[:] = home.qpos
        ax = np.asarray(axis, dtype=float)
        d.qpos[3:7] = [np.cos(ang / 2), *(ax * np.sin(ang / 2))]
        d.qpos[2] = z0
        if tuck > 0:
            for adr, off in zip([9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
                d.qpos[adr] += off * tuck
        d.ctrl[:] = d.qpos[act_qpos]
        mujoco.mj_forward(m, d)
        for _ in range(500):  # 1.0 s settle
            mujoco.mj_step(m, d)
        u = float(d.sensordata[up_adr + 2])
        wmesh, wz = min_visual_mesh_z(m, d)
        cnames = sorted({m.geom(d.contact[ci].geom2).name for ci in range(d.ncon)})
        max_pen = min((float(d.contact[ci].dist) for ci in range(d.ncon)), default=0.0)
        print(
            f"  {cname:16s}: z={d.qpos[2]:.4f} u={u:+.3f} worst_vis=({wmesh}:{wz*1000:+.1f}mm) "
            f"ncon={d.ncon:2d} max_pen={max_pen*1000:+.2f}mm geoms={cnames}"
        )


def run_torque_feasibility(m):
    print("\n=== QUASI-STATIC STANDUP TORQUE & ACTION-SCALE FEASIBILITY ===")
    home = m.keyframe("home")
    act_qpos = [
        m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator(k).name)]
        for k in range(m.nu)
    ]
    up_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "upvector")]

    # Test a simple 3-phase scripted open-loop push-up with FULL joint range vs action_scale=0.25
    # to prove physical feasibility of prone -> upright under real 3.23 N*m limits!
    for mode_name, scale_cap in [("Old cap (+/-0.25 around home)", 0.25), ("Full physical range (+/-1.0)", 1.0)]:
        d = mujoco.MjData(m)
        d.qpos[:] = home.qpos
        ang = 1.8
        d.qpos[3:7] = [np.cos(ang / 2), 0.0, np.sin(ang / 2), 0.0]
        d.qpos[2] = 0.25
        for adr, off in zip([9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]):
            d.qpos[adr] += off * 0.7
        d.ctrl[:] = d.qpos[act_qpos]
        mujoco.mj_forward(m, d)
        for _ in range(400):
            mujoco.mj_step(m, d)

        # Phase A (0-0.6s): pitch neck down to brace head/beak & tuck knees under CoM
        # Phase B (0.6-1.4s): push torso up with neck + extend hips/knees toward stand
        # Phase C (1.4-2.5s): return to home & stabilize
        q_start = d.qpos[act_qpos].copy()
        q_brace = home.ctrl.copy()
        q_brace[2] = -1.15; q_brace[11] = +1.15   # hip_pitch tucked forward
        q_brace[3] = +1.50; q_brace[12] = +1.50   # knee bent under body
        q_brace[4] = -0.30; q_brace[13] = -0.30   # ankle planted
        q_brace[5] = +0.90; q_brace[6] = -0.40    # neck_pitch forward/down to push floor

        q_push = home.ctrl.copy()
        q_push[2] = -0.85; q_push[11] = +0.85
        q_push[3] = +1.40; q_push[12] = +1.40
        q_push[4] = -0.60; q_push[13] = -0.60
        q_push[5] = -0.30; q_push[6] = +0.50      # push neck back to lift chest!

        max_u = -1.0; max_z = 0.0; peak_tau = np.zeros(m.nu)
        pmt = d.ctrl.copy()
        for step in range(150):  # 3.0 s @ 50 Hz
            t = step * 0.02
            if t < 0.6:
                a = t / 0.6
                tgt = (1 - a) * q_start + a * q_brace
            elif t < 1.3:
                a = (t - 0.6) / 0.7
                tgt = (1 - a) * q_brace + a * q_push
            else:
                a = min(1.0, (t - 1.3) / 0.7)
                tgt = (1 - a) * q_push + a * home.ctrl
            if scale_cap < 0.99:
                tgt = np.clip(tgt, home.ctrl - scale_cap, home.ctrl + scale_cap)
            # Enforce STS3215 max speed 5.24 rad/s
            tgt = np.clip(tgt, pmt - 5.24 * 0.02, pmt + 5.24 * 0.02)
            pmt = tgt.copy()
            d.ctrl[:] = tgt
            for _ in range(10):
                mujoco.mj_step(m, d)
                peak_tau = np.maximum(peak_tau, np.abs(d.actuator_force))
            u = float(d.sensordata[up_adr + 2])
            max_u = max(max_u, u); max_z = max(max_z, float(d.qpos[2]))
        print(
            f"  {mode_name:32s}: maxU={max_u:+.3f}, endU={float(d.sensordata[up_adr+2]):+.3f}, "
            f"maxZ={max_z:.3f}m, peak_leg_tau={peak_tau[[2,3,4,11,12,13]].max():.2f}Nm, "
            f"peak_neck_tau={peak_tau[5:7].max():.2f}Nm (limit 3.23Nm)"
        )


def main():
    xml_dir = Path("/mnt/e/duck-lab/native/xmls")
    out_xml = build_standup_xml(xml_dir)
    print("Built:", out_xml)

    m_old = load_scene(xml_dir, "scene_flat_terrain.xml")
    m_new = load_scene(xml_dir, "scene_standup_flat.xml")
    run_drop_checks(m_old, "OLD open_duck_mini_v2.xml (capsules, condim=1, iters=1)")
    run_drop_checks(m_new, "NEW open_duck_mini_v2_standup.xml (STL hulls, condim=3, iters=15)")
    run_torque_feasibility(m_new)

    # Incremental single-file archive (never delete directory)
    arch = Path("/mnt/e/Gemini文件/gemini生成/2026-12-02_鸭子起立物理训练")
    arch.mkdir(parents=True, exist_ok=True)
    for p in [
        out_xml,
        xml_dir / "scene_standup_flat.xml",
        Path("/mnt/e/duck-lab/sim_native.py"),
        Path("/mnt/e/duck-lab/tools/verify_standup_physics.py"),
    ]:
        if p.exists():
            shutil.copy2(p, arch / p.name)
    print("\nIncrementally archived generated files to:", arch)


if __name__ == "__main__":
    main()
