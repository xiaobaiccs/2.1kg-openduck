# Open Duck Mini V2 物理高保真俯卧起立、全向高抬腿行走 & 手机遥控：训练复盘与方法总结

> 本文总结 **Open Duck Mini V2**（约 `2.107 kg`，14 路 `Feetech STS3215` 舵机，堵转 `3.23 N·m`，空载 `5.24 rad/s`）从零建立物理高保真仿真、攻克俯卧起立（`v12d_l4`）、自研 51 维全向高抬腿行走（`omni_v11_s18`）、解决慢转/歪腿/静抖/歪头并打通 **`STANDUP ↔ WALK`** 双策略状态机 + 手机网页遥控的完整历程与方法论。

---

## 📊 最终成果一览

| 验证维度 | 策略与条件 | 实测通过率 / 结果 | 关键硬件与物理指标 |
| :--- | :--- | :---: | :--- |
| **标准站立保持** | `v12d_l4`（51 维，`slew=0.075, 20ms`） | **`10/10 (100.0%)`** | `endU = +1.000`, `endZ = 0.163 m`, `peakTau = 1.93 N·m` |
| **标准俯卧起立** | `v12d_l4`（`85°~115°` 前倾，随机收腿） | **`30/30 (100.0%)`** | `endU = +1.000`, `endZ = 0.164 m`, `peakTau = 3.23 N·m` |
| **极限硬件体检（0 / 20 / 40 ms）** | 电机转速衰减 + 差分测速 + `±2°` 编码器偏置 + `±4°` IMU 偏置 + `±25°` 歪斜 + 随机歪颈 + `0.9x` 弱电 | **`20/20 (100.0%)`**（三档均满分） | `HoldI = 3.36~4.10 A` (`20ms/0ms`), `HeadF = 54.6~77.9 N`, 膝限位率 `4.4%~4.7%` |
| **开启全身 STL 自碰撞（20 ms）** | 同上极限扰动 + 全部非相邻 STL 凸包碰撞开启 | **`20/20 (100.0%)`** | `HoldI = 3.33 A`, `HeadF = 83.1 N`，无穿模卡死 |
| **全向静止站姿（`omni_v11_s18`）** | `model_7600`（51 维，`slew=0.1048, 20ms`） | **零抖正头端立** | `DS = 100.0% (0.00 Hz)`, `dAct_rms = 0.000`, `tau_max = 0.55 N·m`, 头部 `[+2.82°, -0.95°, -1.73°, -1.48°]` (`neck_max = 3.1°`) |
| **全向高抬腿与 7 向基准** | `omni_v11_s18`（进退/横移/原地转 + 停后倒退） | **`7/7 PASS`** | 高抬腿 **`19.5~26.5 mm`** (`Air2 = 0%`, `2.50~2.88 Hz`), 直行外展 `roll` `≤2°` / 外八 `yaw` `±4.6~6°`, 4 向行走 `lim_hits = 0/200`, `0/20/40 ms` 全稳 |
| **方案 A 慢转闭环 & 急反转** | `_heading_hold` (`0.00..±1.00 rad/s`) + 6 组急反转 | **全线线性闭环** | `±0.05→+0.047/-0.043`、`±0.10→+0.099/-0.099`、`±0.30→+0.298/-0.301`; 6 组急反转全稳 (`8.6°~11.3°`) |
| **双策略端到端闭环（[sim_standup_and_walk.py](tools/sim_standup_and_walk.py)）** | 俯卧 → 起立(`v12d_l4`) → 行走(`omni_v11_s18`) | **1.16 s 平滑交接** | `Prone→StandUp→Walk` 零抖正头切换（`hip_roll +2.3°/+0.2°`, `hip_pitch -53.0°/+53.0°`），并支持 Web 遥控一键「模拟摔倒」 |
| **全姿态翻身自救（路线 A）** | `FLIP`（4 航点硬件限速翻身）→ `v12d_l4` → `omni_v11` | **全姿态 `24/24` + 动态 `8/8` (`--test-e2e` 一次过)** | 仰卧(`-75°..-120°/180°`)、左/右侧卧自动左右镜像翻成俯卧(`1.50 s`)，接力 `1.16 s` 站稳续行 |
| **原版行走回归对照（[sim_native.py](sim_native.py)）** | `policy_23347200.onnx`（101 维冻结权重） | **无任何退化** | `15.0 s` 稳定行走 `1.64 m`（最低高度 `15.5 cm`） |

![俯卧起立硬件限幅稳态表现](prone_v12d_hardware.gif)
![俯卧起立-行走-推倒自动爬起闭环演示](standup_to_walk_v12d.gif)

---

## 一、从零开始的完整训练流程（6 个阶段）

### Stage 1：抛弃软接触路线，重构 1:1 物理仿真底座
- 早期基于 JAX/MJX 的训练虽然能跑高并发，但存在严重的接触求解器差异，在 MJX 内能站起的策略放到原生 CPU MuJoCo 裁判环境里几乎无法迁移。
- 因此重新在 WSL 环境基于 **`mjlab`（MuJoCo Warp GPU 物理引擎 + RSL-RL PPO）** 搭建训练流，构建 1:1 对齐真实硬件的 `open_duck_mini_v2_standup.xml`：
  - 使用完整 3D 打印件 STL 碰撞几何体，设定 `PLA` 壳体摩擦 `0.4`、`TPU` 脚底摩擦 `1.0`；
  - 精确对齐 `STS3215` 舵机参数：`kp = 13.37`、力矩限幅 `±3.23 N·m`、阻尼 `0.56`、摩擦 `0.068`、转子惯量 `0.027`；
  - 仿真步长 `0.002 s` × `decimation = 10`，控制频率 **`50 Hz`（`20 ms`/拍）**，与树莓派板载 `Open_Duck_Mini_Runtime` 完全一致。

### Stage 2：物理可行性验证（CEM 摸底可起立动作）
- 强化学习最怕“物理上根本站不起来却硬调奖励”。在跑 PPO 之前，先在原生 MuJoCo 里结合 5 阶段 **CEM（交叉熵方法）** 验证真实俯卧姿势（绕机体 `+Y` 轴前倾 `azimuth = π/2`）下的物理可达性。
- 实锤了双足鸭子的两段式物理起立机制：**先用颈部微撑（`neck ≈ -0.28 ~ -0.35`）创造腹下空间并把双脚收拢到质心正下方 → 脚踝/膝/髋同步蹬伸，把质心抬入双脚支撑面内**。

### Stage 3：本地小规模快速试错与核心引导设计（`v1 → v9`）
- 在本地确认几个关键机制后，本地短训就将俯卧起立推到了 `100%`：
  1. **状态驱动 3 阶段关键帧引导（`standup_keyframe_guide`）**：以躯干直立度 $u = 1 - 2(q_x^2 + q_y^2)$ 自动平滑插值 `Keyframe A (u≤0.35 收腿鸭嘴撑)` → `Keyframe B (u=0.72 蹬伸半蹲)` → `Keyframe C (u≥0.92 HOME 站立)`，仅给出过程软引导而不锁死自由度；
  2. **质心-双脚支撑投影奖励（`com_over_feet`）**：把躯干水平质心拉回左右脚站点中点正上方，从根本上解决“起身前冲栽倒”和“后坐倒地”；
  3. **高度/直立度门控姿态奖励（`pose_stand_legs_gated`）**：只在躯干已经抬起立正时才强力拉回 `HOME` 站姿，避免俯卧阶段被提前惩罚收腿；
  4. **51 维左右镜像对称增强（`openduck_symmetry.py`）**：严格按 Open Duck Mini V2 关节符号对观测与动作做左右对称映射，消除歪腿/劈叉起立。

### Stage 4：硬件安全极限体检倒逼物理约束加固（`v10 → v12d`）
- 能够 100% 站起来**不代表能安全上真机**。编写独立体检脚本 [audit_v12_hardware.py](tools/audit_v12_hardware.py)，模拟真机才会出现的恶劣工况（直流电机力矩随转速衰减、编码器差分测速噪声、`±2°` 舵盘齿差、`±4°` IMU 偏置、`0.9x` 弱电池、`±25°` 歪斜倒地、歪脖子、`0/20/40 ms` 通信延迟、开启全 STL 自碰撞）。
- 体检直接抓出了 6 项真机隐形杀手，在 `v12d` 中一次性全部修掉（详见第二节）。

### Stage 5：云端 L4 GPU 长训收敛（`v12d_l4`）
- 将验证过的环境与热启检查点（`model_2295.pt`）打包为 GPU 自适应工程包 [openduck_colab_bundle_v12.zip](colab_a100/openduck_colab_bundle_v12.zip) 与 [OpenDuck_V2_StandUp_v12_Colab.ipynb](colab_a100/OpenDuck_V2_StandUp_v12_Colab.ipynb)。
- 在 Google Colab **L4 GPU**（`1024` 并行环境）续训至 `4500+` 轮，综合站立评分 `standing_composite` 稳定收敛至理论上限 **`~13.0 / 15.0`**，导出最终策略 [policy_openduck_v12d_l4.onnx](policy_openduck_v12d_l4.onnx) 与体检报告 [hardware_audit_v12d.txt](docs/hardware_audit_v12d.txt)。

### Stage 6：原生裁判对拍 + 51 维同构全向行走精修 + 手机网页遥控闭环（`omni_v1 → v11_s18`）
- 在 `mjlab` 搭建同构 **51 维全向速度控制任务**（[openduck_velocity_env_cfg.py](training/openduck_velocity_env_cfg.py)），经本地 RTX 3060 累计 `7600` 轮迭代精修：
  - **`v1 → v5g`**：用纯 Yaw 核 + 0.3s 低通精细 Yaw 核 + 左右镜像对称消除行走漂移与后退/横移死区；
  - **`v6 → v8`**：用姿势门控 `stand_still` + 连续单腿抬脚奖励 `swing_foot_lift` + 低熵 `entropy_coef=0.0015` + 静止动作变化率/速度惩罚（`stand_action_rate=-8.0`, `stand_joint_vel=-0.8`），打通 **零抖静止（`DS=100%, dAct=0.000`）+ `20~27 mm` 高抬腿交替步态**；
  - **`v9 → v11`**：修复纯直行采样桶并用 `straight_leg_alignment` + `stand_head_home` 同步收窄前进/后退外撇/外八字与静止歪头问题（静止头部缩回 **`3.1°`** 以内）。
- 在 [sim_standup_and_walk.py](tools/sim_standup_and_walk.py) 中打通 `50 Hz` 双策略状态机 + 方案 A 率积分慢转闭环（`HEADING_TRACK_ZONE=0.35 rad/s`），并接入自研零依赖 WebSocket 遥控端 [web_controller.py](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_controller.py) / [web_teleop.html](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_teleop.html) 与户外 AP 切换脚本 [wifi_ap_switch.sh](Open_Duck_Mini_Runtime/scripts/wifi_ap_switch.sh)：
  - **摔倒接管（`WALK → STANDUP`）**：当 `projected_gravity[2] > -0.70`（倾角 `> ~45°`）或高度 `< 0.11 m` 持续 `3` 拍（`60 ms`），立即切换至 `v12d_l4` 起立；
  - **站稳交接（`STANDUP → WALK`）**：当 `projected_gravity[2] < -0.93`、高度 `> 0.145 m` 且 `|gyro_xy| < 0.8 rad/s` 连续保持 `25` 拍（`0.50 s`），自动切回 `omni_v11_s18` 全向行走（兼容原版 101 维 `policy_23347200.onnx`）。

---

## 二、训练中遇到的典型问题与解决记录

| 阶段 / 问题现象 | 定位到的真正根因 | 最终解决措施与验证效果 |
| :--- | :--- | :--- |
| **1. 旧模型“看起来俯卧能起，换原生引擎就趴死”** | **MJX 软接触差异 + 坐标轴误用**：前期 `reset_fallen` 随机 `azimuth` 实际在绕前后轴侧滚（形成伪俯卧）；且 MJX 软接触会掩盖身体刮擦阻力。 | 切换至与原生 CPU 高度一致的 MuJoCo Warp，所有俯卧初始化严格绕机体 **`+Y` 轴前倾 `85°~115°`**（外加 `±25°` roll 歪斜），训练完直接放进原生 CPU MuJoCo 裁判测试 `30/30` 通过。 |
| **2. 策略“仰卧躺平拿高分”（Reward Hacking）** | Open Duck Mini V2 圆头大外壳导致**仰卧时躯干质心高度 `0.154 m` 仅比直立 `0.161 m` 低 `7 mm`**！单靠 `trunk_z` 奖励会让策略仰躺骗分。 | 增加头部观测站点 `head_site_z`（直立 `0.397 m` vs 仰卧 `0.153 m`，相差 `24.4 cm`），并给高度/姿态奖励叠加直立度 $u$ 的 `smoothstep` 门控，彻底封死作弊空间。 |
| **3. 策略“跪地撑死”或“不对称劈叉”** | 站立末段姿态惩罚过早激活，导致策略不敢先屈腿收脚；缺乏镜像约束使左右腿输出严重不对称。 | 引入状态机参考 pose 引导（仅在 $u>0$ 激活）+ `com_over_feet` + `pose_stand_legs_gated` 延迟门控 + 51 维对称镜像损失，打破局部最优并把形态修直。 |
| **4. 粗糙地形初始化穿地飞天** | 地形生成器的高度偏移未正确叠加到复位 `qpos[:, 2]`，且粗糙地面易与大尺寸头壳几何体卡死。 | 改回高精度平地 `plane` 并在初始化时显式叠加 `env_origins[:, 2]`，配合全地面摩擦随机化 `(0.35, 1.4)`。 |
| **5. `v11` 虽能 100% 起立，但真机硬件体检爆出 6 大隐患** | ① 输出超过限位产生 **`+2.81 rad` 指令 Windup**（松不回来）；<br>② 膝盖 **`84%~94%`** 时间顶死 `1.57 rad` 硬限位；<br>③ 缺乏起立速度上限，抬头磕地撞击 **`175~191 N`** 且起立瞬间电流 **`27~33 A`**；<br>④ 仅测 20ms 未防 `40ms` 串口抖动；<br>⑤ XML 中 `kv=0.0` 使 `dr.pd_gains(kd_range)` 实际空转；<br>⑥ 漏掉头部质量与极端初始收腿/歪脖随机化。 | ① `HardwareJointPositionAction` 先将目标**硬裁剪到机械限位再做 `0.075 rad/tick` 速率限幅** + `action_target_bounds=-8`；<br>② `soft_joint_pos_limit_factor=0.90` + `dof_pos_limits=-12`，膝盖贴限位率从 `90%` 降至 **`4.5%`**；<br>③ 限制 `max_vz=0.35 m/s` 并加单轴机械功率(`4.2W`)/总电流(`14A`)惩罚，头部碰撞降至 **`54.6~77.9 N`**；<br>④ 训练期混入 **`25% 0ms / 55% 20ms / 20% 40ms`** 延迟；<br>⑤ 改用真实有效的 `dr.joint_damping / joint_friction / joint_armature`；<br>⑥ 把 `head_assembly` 纳入质量惯量 DR 并覆盖 `tuck (0.0, 1.0)` 与全范围随机脖颈姿态。 |
| **6. `v12d_l4` 云端出炉后 GIF 站稳出现 25 Hz 轻微高频抖动** | 追踪动作波形发现：训练时策略一直运行在 `0.075 rad/tick` 斜率限制器下，而旧版评估脚本 `eval_openduck_mjlab.py` **裸推策略输出忘了加 `0.075` 限幅**，导致 PD 环路激发出 25 Hz 极限环，电流飙到 **`24.18 A`**。 | 在评估、双策略仿真及真机指南中**强制锁死“训练-部署同款 `0.075 rad/tick` 限幅 + 限位裁剪”**。加上后 `z_ptp` 立刻从 `1.23 mm` 降至 **`0.06 mm`**，保持电流从 `24.18 A` 降至 **`2.87 A`**。 |
| **7. Win11 本地 3D 查看器 `[WARN:COPY MODE]` 灰白屏 & 环境分裂** | Win11 WSL `2.7.13.0` 缺失 `/mnt/shared_memory` 导致 WSLg OpenGL 窗口渲染失败；同时早期两代策略观测契约不同（51D vs 101D）。 | 将本地交互启动器统一切换至 Windows 原生 `Python 3.11 (mujoco 4.1.0)` 正常 60fps 渲染；随后自研 51 维 `omni_v11_s18` 实现了与 `v12d_l4` 起立完全同构的 51 维观测接口。 |
| **8. 全向行走慢转 `0.05~0.20 rad/s` 死区 & 直行偏航** | 默认角速度核把滚转/俯仰噪声混进高斯核、小指令占采样不足 `0.5%`，且转向微偏不对称。 | 在环境侧用纯 Yaw 核 + `0.3s` 滤波细核，在控制侧用**方案 A 率积分航向跟踪（`_heading_hold`）**，将 `±0.05~±0.30 rad/s` 全部拉回近 `1.00x` 线性闭环。 |
| **9. 行走高抬腿（`v7`）与静止微颤（`DS=87%`）冲突** | `entropy_coef=0.01` 将动作噪声拉高至 `std=0.36`，静止时无动作变化率抑制导致舵机微颤。 | 降熵至 **`0.0015`** 压回 `std=0.08`，并增加仅静止生效的 **`stand_action_rate=-8.0`** 与 `stand_joint_vel=-0.8`，实现 `DS=100%, dAct=0.000` 与 `25mm+` 高抬腿兼得。 |
| **10. 直行腿外撇外八 & 静止歪头 `21.7°`** | 随机 `(vx,vy,wz)` 使纯直行采样过少、梯度被屏蔽；且 `stand_pose_home` 仅检查 `_LEG_IDX` 漏掉头部 4 轴，头部 `std` 被锁在 `0.069`。 | 新增 **25% 纯直行/直退专用采样桶** + `straight_leg_alignment` 门控 + **`stand_head_home=4.5`** 局部解锁头部 `std=0.13`，静止头部斜偏缩回 `3.1°` 内且直行 `hip_roll ≤ 2°`。 |

---

## 三、可复用的机器人 RL 训练方法论总结

1. **物理同构先行（Physics-First）**：永远用**与真机部署完全同构的步长、电机刚度/阻尼、限位、碰撞体和裁判引擎**。不在软接触/简化物理上调出“虚假高分”。
2. **用几何不变性封堵 Reward Hacking**：遇到圆身/多姿态机器人时，单一 `base_z` 极易被钻空子；用**远端关键点高度（如 `head_site_z`）+ 姿态门控 + 支撑面质心投影**组合，可以彻底关闭欺骗路径。
3. **先用搜索算子验可达性，再用 RL 泛化**：面对“先收腿后撑起”等强非凸瓶颈动作，与其盲调奖励碰运气，不如先用 **CEM / 轨迹搜索** 确认动作物理存在且知道关键瓶颈姿态（如鸭嘴支撑角度），再将关键帧转为平滑状态机软引导喂给 PPO。
4. **动作契约必须训练-推理严格 1:1**：延迟分布（`0/20/40 ms`）、目标限位裁剪（防 Windup）、速率限幅（`0.075 rad/tick`）既是模型环境的一部分，也是部署时的**强制接口契约**；缺失任何一项都会引发 sim2sim / sim2real 震荡。
5. **把“硬件极限体检脚本”当成门禁**：训练分数（Return）高不等于能上机。每次调参后必须独立审计**峰值电流、稳态保持电流、头部撞击力、关节贴限位占比、多延迟鲁棒性与自碰撞**，用客观物理指标驱动迭代。

---

## 四、仓库核心文件导航

- **最终模型资产（根目录仅保留 3 个必用权重）**：
  - 俯卧起立 & 抗摔保持（51 维终版）：[policy_openduck_v12d_l4.onnx](policy_openduck_v12d_l4.onnx)
  - 全向高抬腿行走（51 维终版默认）：[policy_openduck_walk_omni_v11_s18_model_7600.onnx](policy_openduck_walk_omni_v11_s18_model_7600.onnx)
  - 原版官方行走对照（101 维基准）：[policy_23347200.onnx](policy_23347200.onnx)
- **一键仿真、网页遥控与评测工具**：
  - 双策略起立↔行走闭环 + 网页遥控查看器：[tools/sim_standup_and_walk.py](tools/sim_standup_and_walk.py) / [启动_手机网页遥控3D虚拟鸭子仿真.bat](启动_手机网页遥控3D虚拟鸭子仿真.bat)
  - 手机遥控核心后端与前端：[web_controller.py](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_controller.py)、[web_teleop.html](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_teleop.html)、[wifi_ap_switch.sh](Open_Duck_Mini_Runtime/scripts/wifi_ap_switch.sh)
  - 全向 8 维与步态核验套件：[tools/omni_eval/](tools/omni_eval)（`eval_omni_walk.py` / `audit_full_gait.py` / `diagnose_gait.py` / `check_ctrl_slow_turn.py` / `measure_leg_splay.py`）
  - 起立硬件极限体检与基准测试：[tools/audit_v12_hardware.py](tools/audit_v12_hardware.py)、[tools/eval_openduck_mjlab.py](tools/eval_openduck_mjlab.py)、[sim_native.py](sim_native.py)
- **最终训练配置与云端 `v12` 复现包**：
  - 最终版环境与对称配置：[training/](training)（`openduck_velocity_env_cfg.py` / `openduck_standup_env_cfg.py` / `openduck_symmetry.py` / `openduck_constants.py`）
  - 起立云端 `v12` 复现包：[colab_a100/openduck_colab_bundle_v12.zip](colab_a100/openduck_colab_bundle_v12.zip)、[colab_a100/OpenDuck_V2_StandUp_v12_Colab.ipynb](colab_a100/OpenDuck_V2_StandUp_v12_Colab.ipynb)
  - 归档报告与交接资料：[docs/hardware_audit_v12d.txt](docs/hardware_audit_v12d.txt)、[docs/HANDOVER_全向行走与手机遥控.md](docs/HANDOVER_全向行走与手机遥控.md)
- **真机装配与部署文档**：
  - 从零装机到上线全流程：[OpenDuckMini_v2_从零装机到双策略上机全流程指南.md](OpenDuckMini_v2_从零装机到双策略上机全流程指南.md)
  - 双策略上机接口契约：[真机部署指南_v12d起立与行走切换.md](真机部署指南_v12d起立与行走切换.md)
  - 完整 BOM 与打印采购表：[OpenDuckMini_v2_完整硬件采购与打印清单.md](OpenDuckMini_v2_完整硬件采购与打印清单.md)、[OpenDuckMini_v2_硬件采购与打印清单.xlsx](OpenDuckMini_v2_硬件采购与打印清单.xlsx)
