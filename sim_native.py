# -*- coding: utf-8 -*-
"""
原生环境仿真验证器（与训练环境同款物理）。

用训练仓库 playground 的 scene_flat_terrain.xml（位置执行器 kp=13.37、
力限 ±3.23 N·m、物理步长 0.002s、控制 50Hz、电机转速限制 5.24 rad/s），
观测与 mujoco_infer.py 完全一致（含加速度计 x 轴 +1.3 偏移）。

这是判定策略真实能力的"裁判环境"——sim_walk.py 的 PD 近似环境与
训练环境有差异，生存版策略在那个环境里会失灵，以本脚本的结果为准。

用法：
    行走测试      python sim_native.py --onnx policy_xxx.onnx --seconds 30 --vx 0.15
    原地转身      python sim_native.py --onnx policy_xxx.onnx --seconds 15 --wz 0.8
    起身测试      python sim_native.py --onnx policy_xxx.onnx --getup --seconds 15
    可视化观看    python sim_native.py --onnx policy_xxx.onnx --viewer
                  （--no-reset 可关闭摔倒自动扶正，用 Ctrl+拖拽推倒鸭子看它自己爬起来）
    录 GIF        python sim_native.py --onnx policy_xxx.onnx --record [--getup]
"""
import argparse
import os
import pickle
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
XMLS = os.path.join(HERE, "native", "xmls")
SCENE_XML = os.path.join(XMLS, "scene_flat_terrain.xml")
PRM_PKL = os.path.join(HERE, "native", "polynomial_coefficients.pkl")

SIM_DT = 0.002      # 与训练一致
DECIMATION = 10     # 50 Hz 控制
ACTION_SCALE = 0.25
MAX_MOTOR_VEL = 5.24  # rad/s，与训练一致


def load_model():
    if not os.path.exists(SCENE_XML):
        sys.exit(f"找不到模型文件: {SCENE_XML}")
    assets = {}
    for root, _, files in os.walk(XMLS):
        for f in files:
            with open(os.path.join(root, f), "rb") as fh:
                assets[f] = fh.read()
    with open(SCENE_XML, encoding="utf-8") as f:
        xml = f.read()
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    model.opt.timestep = SIM_DT
    return model


def quat_to_yaw(w, x, y, z):
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class NativeSim:
    def __init__(self, onnx_path, const_home_base=False):
        """const_home_base: v5.0 纯起身策略（standup.py）训练环境电机基准
        恒为 home，不做 v2.8/v2.9 survival 的倒地 home+TUCK 切换。
        测起身策略（--getup）必须置 True，否则倒地期每个动作都被叠加
        折叠偏移，策略必然失效。"""
        if not os.path.exists(onnx_path):
            sys.exit(f"找不到策略模型: {onnx_path}")
        self.const_home_base = const_home_base
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_step(self.model, self.data)

        def sensor_adr(name):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                sys.exit(f"模型中找不到传感器: {name}")
            return self.model.sensor_adr[sid]

        self.gyro_adr = sensor_adr("gyro")
        self.accel_adr = sensor_adr("accelerometer")

        self.nu = self.model.nu  # 14
        self.act_qpos_addr = []
        self.act_qvel_addr = []
        for k in range(self.nu):
            j = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.actuator(k).name
            )
            self.act_qpos_addr.append(self.model.jnt_qposadr[j])
            self.act_qvel_addr.append(self.model.jnt_dofadr[j])

        home = self.model.keyframe("home")
        self.home_qpos = home.qpos.copy()
        self.default_actuator = home.ctrl.copy()

        with open(PRM_PKL, "rb") as f:
            prm_raw = pickle.load(f)
        first = prm_raw[next(iter(prm_raw))]
        self.nb_steps_in_period = int(first["period"] * first["fps"])

        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        # 97/101 自适应：旧 97 维起身策略的 command 槽只有 3 维，
        # 行走契约是 7 维。从 ONNX 输入形状读出期望值，测试侧自动对齐。
        self.expected_obs = int(self.session.get_inputs()[0].shape[1])
        self.reset()

    # ---------- 状态 ----------

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.ctrl[:] = self.default_actuator
        mujoco.mj_forward(self.model, self.data)
        self._reset_state()

    def reset_fallen(self, angle=1.8, azimuth=0.6, tuck=0.0):
        """放倒初始化（对应训练里的摔倒开局）。

        tuck: 0~1，折叠腿系数。v2.6 起训练环境倒地出生带收腿
        （左 hip_pitch-1/knee+1.2/ankle+1，右 hip_pitch+1/knee+1.2/ankle+1，
        qpos 地址 9,10,11,18,19,20），测试侧用 tuck 复现该分布。"""
        self.reset()
        ax = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        half = angle / 2.0
        home_quat = self.home_qpos[3:7]
        # tilt = 轴角四元数；fallen = home * tilt
        t = np.array([np.cos(half), *(ax * np.sin(half))])
        w1, x1, y1, z1 = home_quat
        w2, x2, y2, z2 = t
        self.data.qpos[3:7] = [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
        self.data.qpos[2] = 0.08
        if tuck > 0.0:
            for adr, off in zip(
                [9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]
            ):
                self.data.qpos[adr] += off * tuck
        self.data.qvel[:] = 0.0
        # 落地沉降：低高度放倒出生与地板穿插，原生 MuJoCo 硬接触会把鸭子
        # 吸进地板下卡成倒挂（z≈-0.11，MJX 软接触无此问题）——历史上所有
        # --getup 数字都带了这个人造劣势。抬高后保持姿态自由跌落 0.5s，
        # 让鸭子自然落在地板上再交給策略，与训练分布（躺在地板上）一致。
        self.data.qpos[2] = 0.22
        self.data.ctrl[:] = self.data.qpos[self.act_qpos_addr]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.5 / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        self._reset_state()

    def reset_crest(self, tilt_deg, azimuth, wy, vz, tuck=0.0, wx=0.0, z=None):
        """冲顶中间态出生（v6.0，对应训练 standup.py crest 桶）。

        鸭子带倾角 tilt_deg（从直立起绕水平轴 ax(azimuth)）、高度 z（默认
        0.10~0.15 随机）、半折叠腿，带初始速度：体轴俯仰角速度 wy（沿倾倒轴，
        负=继续冲过顶/正=向回摆）+ 上升 vz。与 --getup 不同：不做落地沉降
        （本身就是运动中间态）。MuJoCo 自由关节 qvel 角速度为体轴系——倾倒轴
        在体轴系的分量等于世界系方向（绕轴旋转不改变轴向），故直接写 ax。"""
        self.reset()
        tilt = np.radians(tilt_deg)
        ax = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        half = tilt / 2.0
        home_quat = self.home_qpos[3:7]
        t = np.array([np.cos(half), *(ax * np.sin(half))])
        w1, x1, y1, z1 = home_quat
        w2, x2, y2, z2 = t
        self.data.qpos[3:7] = [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
        self.data.qpos[2] = float(z if z is not None else np.random.uniform(0.10, 0.15))
        if tuck > 0.0:
            for adr, off in zip(
                [9, 10, 11, 18, 19, 20], [-1.0, 1.2, 1.0, 1.0, 1.2, 1.0]
            ):
                self.data.qpos[adr] += off * tuck
        perp = np.array([-ax[1], ax[0], 0.0])
        self.data.qvel[:3] = [0.0, 0.0, vz]
        self.data.qvel[3:6] = wy * ax + wx * perp
        self.data.ctrl[:] = self.default_actuator
        mujoco.mj_forward(self.model, self.data)
        self._reset_state()

    def _reset_state(self):
        self.motor_targets = self.default_actuator.copy()
        self.prev_motor_targets = self.default_actuator.copy()
        self.last_action = np.zeros(self.nu)
        self.last_last_action = np.zeros(self.nu)
        self.last_last_last_action = np.zeros(self.nu)
        self.imitation_i = 0
        self.imitation_phase = np.array([0.0, 0.0])  # 与训练 reset 一致（zeros）

    # ---------- 传感器与观测（与 mujoco_infer.py 一致） ----------

    def get_gyro(self):
        return self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]

    def get_accelerometer(self):
        a = self.data.sensordata[self.accel_adr : self.accel_adr + 3].copy()
        a[0] += 1.3   # 训练环境的固有偏移，必须有
        return a

    def get_feet_contacts(self):
        foot1 = self.data.body("foot_assembly").id
        foot2 = self.data.body("foot_assembly_2").id
        floor = self.data.body("floor").id
        c1 = c2 = False
        for i in range(self.data.ncon):
            g1 = self.model.geom_bodyid[self.data.contact[i].geom1]
            g2 = self.model.geom_bodyid[self.data.contact[i].geom2]
            if {g1, g2} == {foot1, floor}:
                c1 = True
            elif {g1, g2} == {foot2, floor}:
                c2 = True
        return np.array([float(c1), float(c2)])

    def get_obs(self, commands):
        qpos = self.data.qpos[self.act_qpos_addr]
        qvel = self.data.qvel[self.act_qvel_addr]
        return np.concatenate([
            self.get_gyro(),
            self.get_accelerometer(),
            (np.asarray(commands, dtype=np.float64)[:3]
             if self.expected_obs == 97
             else np.asarray(commands, dtype=np.float64)),
            qpos - self.default_actuator,
            qvel * 0.05,
            self.last_action,
            self.last_last_action,
            self.last_last_last_action,
            self.motor_targets,
            self.get_feet_contacts(),
            self.imitation_phase,
        ]).astype(np.float32)

    def control_tick(self, commands):
        """一个控制周期（10 个物理步）。"""
        self.imitation_i = (self.imitation_i + 1) % self.nb_steps_in_period
        phase = self.imitation_i / self.nb_steps_in_period * 2 * np.pi
        self.imitation_phase = np.array([np.cos(phase), np.sin(phase)])

        obs = self.get_obs(commands)
        assert obs.shape[0] == self.expected_obs, f"观测维度错误: {obs.shape[0]} (期望 {self.expected_obs})"
        action = self.session.run(None, {"obs": obs.reshape(1, -1)})[0][0]

        self.last_last_last_action = self.last_last_action.copy()
        self.last_last_action = self.last_action.copy()
        self.last_action = action.copy()

        # v2.8/v2.9 survival 策略：电机基准随状态切换（对齐 joystick_survival.py）。
        # v5.0 起身策略（standup.py）：基准恒 home，跳过此分支。
        base = self.default_actuator.copy()
        if not self.const_home_base and self.base_uprightness() < 0.7:
            base = base + np.array(
                [0, 0, -1.0, 1.2, 1.0, 0, 0, 0, 0, 0, 1.0, 1.2, 1.0, 0]
            )
        targets = base + action * ACTION_SCALE
        max_d = MAX_MOTOR_VEL * SIM_DT * DECIMATION
        targets = np.clip(
            targets, self.prev_motor_targets - max_d, self.prev_motor_targets + max_d
        )
        self.motor_targets = targets.copy()
        self.prev_motor_targets = targets.copy()
        self.data.ctrl[:] = self.motor_targets

        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data)

    # ---------- 指标 ----------

    def base_height(self):
        return float(self.data.qpos[2])

    def base_uprightness(self):
        w, x, y, z = self.data.qpos[3:7]
        return float(1.0 - 2.0 * (x * x + y * y))

    def base_yaw(self):
        return quat_to_yaw(*self.data.qpos[3:7])

    def has_fallen(self):
        return self.base_height() < 0.11 or self.base_uprightness() < 0.5


# ---------- 测试模式 ----------


def run_headless(sim, seconds, vx, vy, wz):
    commands = [vx, vy, wz, 0.0, 0.0, 0.0, 0.0]
    total_ticks = int(seconds / (SIM_DT * DECIMATION))
    min_height = 1.0
    yaw0 = sim.base_yaw()
    fallen_at = None
    for _ in range(total_ticks):
        sim.control_tick(commands)
        min_height = min(min_height, sim.base_height())
        if sim.has_fallen() and fallen_at is None:
            fallen_at = sim.data.time
            break
    x, y = float(sim.data.qpos[0]), float(sim.data.qpos[1])
    dist = float(np.hypot(x, y))
    turned = np.degrees(abs(sim.base_yaw() - yaw0))
    print("=" * 50)
    print(f"仿真时长      : {sim.data.time:.1f} s（目标 {seconds} s）")
    print(f"最低躯干高度  : {min_height * 100:.1f} cm（站立约 17 cm）")
    print(f"水平位移      : ({x:+.2f}, {y:+.2f}) m，共 {dist:.2f} m")
    if abs(wz) > 0.01:
        print(f"转身角度      : {turned:.1f}°（指令 {np.degrees(abs(wz)) * sim.data.time:.0f}° 为满分）")
    if fallen_at is not None:
        print(f"结果          : 鸭子在 {fallen_at:.1f} 秒摔倒了 ❌")
    else:
        print("结果          : 全程稳定 ✅")
    print("=" * 50)
    return fallen_at is None


def run_getup(sim, seconds, tuck=0.0):
    commands = [0.0] * 7
    sim.reset_fallen(tuck=tuck)
    total_ticks = int(seconds / (SIM_DT * DECIMATION))
    stood_up_at = None
    upright_run = 0
    max_u = -1.0
    for _ in range(total_ticks):
        sim.control_tick(commands)
        u = sim.base_uprightness()
        max_u = max(max_u, u)
        if u > 0.85 and sim.base_height() > 0.13:
            upright_run += 1
            if upright_run >= 25 and stood_up_at is None:
                stood_up_at = sim.data.time
        else:
            upright_run = 0
    print("=" * 50)
    print(f"起身测试时长  : {sim.data.time:.1f} s（上限 {seconds} s）")
    print(f"最高直立度    : {max_u:.2f}（1.0 = 完全直立）")
    if stood_up_at is not None:
        print(f"结果          : 鸭子在 {stood_up_at:.1f} 秒时自己站了起来 ✅")
    else:
        print("结果          : 鸭子没能站起来 ❌")
    print("=" * 50)
    return stood_up_at is not None


def run_crest(sim, seconds=15.0, trials=16):
    """冲顶接管测试（v6.0）：鸭子出生在近站姿+高速俯仰（训练 crest 桶同款
    分布），测"接住高速来料并稳住"能力——sim_switch 接力实验钉死的瓶颈。

    判定：
      接住 = 出生后 3s 内达到 u>0.85 且 z>0.13 并保持 0.5s
      稳住 = 接住后直到结束不再 has_fallen（真站稳，而非冲过去又倒回）"""
    rng = np.random.default_rng(42)
    commands = [0.0] * 7
    total_ticks = int(seconds / (SIM_DT * DECIMATION))
    caught, stable = 0, 0
    max_u_all = []
    for k in range(trials):
        tilt = rng.uniform(8.0, 60.0)
        az = rng.uniform(0, 2 * np.pi)
        wy = -rng.uniform(2.0, 8.0) if rng.uniform() < 0.6 else rng.uniform(1.0, 4.0)
        vz = rng.uniform(0.0, 0.35)
        tuck = rng.uniform(0.0, 0.5)
        wx = rng.uniform(-0.5, 0.5)
        z = rng.uniform(0.10, 0.15)
        sim.reset_crest(tilt, az, wy, vz, tuck=tuck, wx=wx, z=z)
        max_u = -1.0
        caught_at = None
        upright_run = 0
        ever_fell_after = False
        for i in range(total_ticks):
            sim.control_tick(commands)
            u = sim.base_uprightness()
            max_u = max(max_u, u)
            if caught_at is None and u > 0.85 and sim.base_height() > 0.13:
                upright_run += 1
                if upright_run >= 25 and sim.data.time <= 3.0:
                    caught_at = sim.data.time
            elif u <= 0.85 or sim.base_height() <= 0.13:
                upright_run = 0
            if caught_at is not None and sim.has_fallen():
                ever_fell_after = True
        max_u_all.append(max_u)
        tag = ""
        if caught_at is not None:
            caught += 1
            if not ever_fell_after:
                stable += 1
                tag = "接住并稳住 ✅"
            else:
                tag = "接住但没稳住 ⚠️"
        else:
            tag = "没接住 ❌"
        print(f"  试验{k+1:2d}: 倾角{tilt:4.0f}° wy{wy:+5.1f} vz{vz:.2f} → "
              f"maxU {max_u:+.2f}  {tag}")
    print("=" * 50)
    print(f"冲顶接管测试: {trials} 次（出生倾角 8~60°，|wy| 2~8 rad/s，vz 0~0.35）")
    print(f"接住率        : {caught}/{trials}")
    print(f"接住并稳住    : {stable}/{trials}（{stable/trials*100:.0f}%）")
    print(f"maxU 中位     : {np.median(max_u_all):+.2f}")
    print("=" * 50)
    return stable / trials


def run_push(sim, seconds, vx, vy, wz):
    """抗推测试：周期性给 floating base 水平速度脉冲（对齐训练环境
    push 机制：v2.2 为 0.2~0.8 m/s，随机方向），统计推倒/爬起次数。"""
    commands = [vx, vy, wz, 0.0, 0.0, 0.0, 0.0]
    rng = np.random.default_rng(42)  # 固定种子，不同模型间可对比
    total_ticks = int(seconds / (SIM_DT * DECIMATION))
    next_push_t = 2.0  # 先让鸭子走稳
    pushes, knockdowns, recoveries = 0, 0, 0
    fallen, fallen_t, upright_run = False, None, 0
    events = []
    for _ in range(total_ticks):
        t = sim.data.time
        if t >= next_push_t:
            theta = rng.uniform(0, 2 * np.pi)
            mag = rng.uniform(0.2, 0.8)
            sim.data.qvel[0] += mag * np.cos(theta)
            sim.data.qvel[1] += mag * np.sin(theta)
            pushes += 1
            events.append(f"  t={t:5.1f}s  推力 {mag:.2f} m/s")
            next_push_t = t + rng.uniform(4.0, 6.0)
        sim.control_tick(commands)
        if not fallen and sim.has_fallen():
            fallen, fallen_t = True, sim.data.time
            upright_run = 0
            knockdowns += 1
            events.append(f"  t={sim.data.time:5.1f}s  被推倒！")
        elif fallen:
            if sim.base_uprightness() > 0.85 and sim.base_height() > 0.13:
                upright_run += 1
                if upright_run >= 25:  # 连续 0.5s 站稳才算恢复
                    fallen = False
                    recoveries += 1
                    events.append(
                        f"  t={sim.data.time:5.1f}s  自己爬起来了"
                        f"（倒地 {sim.data.time - fallen_t:.1f}s）"
                    )
            else:
                upright_run = 0
    held = pushes - knockdowns
    rate = (held / pushes * 100) if pushes else 0.0
    print("=" * 50)
    print(f"抗推测试时长  : {sim.data.time:.1f} s（指令 vx={vx}, wz={wz}）")
    print(f"推力事件      : {pushes} 次（0.2~0.8 m/s 随机方向）")
    print(f"被推倒        : {knockdowns} 次 / 爬起恢复: {recoveries} 次")
    for e in events:
        print(e)
    print(f"抗推率        : {rate:.0f}%（{held}/{pushes} 次扛住没倒）")
    ok = rate >= 75.0 or (knockdowns > 0 and recoveries >= knockdowns)
    print(f"结果          : {'抗推合格 ✅' if ok else '抗推不足 ❌'}")
    print("=" * 50)
    return ok


def run_viewer(sim, vx, vy, wz, auto_reset=True):
    commands = [vx, vy, wz, 0.0, 0.0, 0.0, 0.0]
    with mujoco.viewer.launch_passive(
        sim.model, sim.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        print("窗口已打开。左键旋转视角，滚轮缩放。")
        if not auto_reset:
            print("免扶正模式：可以 Ctrl+左键拖拽推倒鸭子，看它自己爬起来！")
        tick = 0
        while viewer.is_running():
            t0 = time.time()
            sim.control_tick(commands)
            tick += 1
            viewer.sync()
            time.sleep(max(0, SIM_DT * DECIMATION - (time.time() - t0)))
            if tick % 50 == 0:
                print(f"t={sim.data.time:5.1f}s  高度={sim.base_height()*100:5.1f}cm  "
                      f"直立度={sim.base_uprightness():.2f}")
            if sim.has_fallen() and auto_reset:
                print("鸭子摔倒了，自动扶正重来 ...")
                sim.reset()


def run_record(sim, seconds, vx, vy, wz, getup, out_path, tuck=0.0):
    import imageio.v2 as imageio

    commands = [0.0] * 7 if getup else [vx, vy, wz, 0.0, 0.0, 0.0, 0.0]
    if getup:
        sim.reset_fallen(tuck=tuck)
    renderer = mujoco.Renderer(sim.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    # FREE 相机 + 每帧手动 lookat 跟随躯干（TRACKING 在此环境失效，勿用）
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.75
    cam.azimuth = 130
    cam.elevation = -15

    fps = 25
    ticks = int(seconds / (SIM_DT * DECIMATION))
    frame_every = max(1, int((1.0 / fps) / (SIM_DT * DECIMATION)))
    frames = []
    for tick in range(ticks):
        sim.control_tick(commands)
        if tick % frame_every == 0:
            cam.lookat = sim.data.qpos[0:3]  # 跟随躯干
            renderer.update_scene(sim.data, camera=cam)
            frames.append(renderer.render().copy())
    renderer.close()
    imageio.mimsave(out_path, frames, duration=1 / fps, loop=0)
    print(f"saved {out_path}  ({len(frames)} frames)")


def main():
    parser = argparse.ArgumentParser(description="Open Duck Mini v2 原生环境仿真")
    parser.add_argument("--onnx", required=True, help="ONNX 策略模型路径")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--vx", type=float, default=0.15, help="前进速度指令 m/s")
    parser.add_argument("--vy", type=float, default=0.0, help="侧移速度指令 m/s")
    parser.add_argument("--wz", type=float, default=0.0, help="转身角速度指令 rad/s")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--getup", action="store_true", help="放倒开局测起身")
    parser.add_argument("--crest", action="store_true",
                        help="冲顶接管测试：近站姿+高速俯仰出生，测接稳能力")
    parser.add_argument("--trials", type=int, default=16,
                        help="--crest 的试验次数")
    parser.add_argument("--tuck", type=float, default=0.0,
                        help="起身测试的折叠腿系数 0~1（v2.6 训练分布带收腿）")
    parser.add_argument("--no-reset", action="store_true", help="viewer 摔倒不扶正")
    parser.add_argument("--record", action="store_true", help="录制 GIF")
    parser.add_argument("--push", action="store_true", help="抗推测试：周期性随机方向推鸭子")
    args = parser.parse_args()

    sim = NativeSim(args.onnx, const_home_base=args.getup or args.crest)
    print(f"策略模型: {args.onnx}（原生环境，位置执行器 + 限速"
          f"{'，基准恒 home' if args.getup or args.crest else '，倒地基准 home+TUCK'}）")

    tag = os.path.splitext(os.path.basename(args.onnx))[0]
    if args.record:
        suffix = "_getup" if args.getup else ""
        run_record(sim, max(args.seconds, 12 if args.getup else 8),
                   args.vx, args.vy, args.wz, args.getup,
                   os.path.join(HERE, f"native_{tag}{suffix}.gif"),
                   tuck=args.tuck)
    elif args.crest:
        run_crest(sim, seconds=args.seconds, trials=args.trials)
    elif args.getup:
        sys.exit(0 if run_getup(sim, args.seconds, tuck=args.tuck) else 1)
    elif args.push:
        sys.exit(0 if run_push(sim, max(args.seconds, 20), args.vx, args.vy, args.wz) else 1)
    elif args.viewer:
        run_viewer(sim, args.vx, args.vy, args.wz, auto_reset=not args.no_reset)
    else:
        sys.exit(0 if run_headless(sim, args.seconds, args.vx, args.vy, args.wz) else 1)


if __name__ == "__main__":
    main()
