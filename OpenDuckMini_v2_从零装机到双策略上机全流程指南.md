# Open Duck Mini V2 从零装机到真机双策略部署全流程指南

> **适用前提**：你已备齐所有结构打印件、14 颗 `STS3215` 舵机、树莓派 Zero 2W、控制驱动板、`BNO055` IMU、2S 电池/BMS 及基础工具。  
> **目标**：完成机械与电路组装、舵机刷 ID 与零位标定、树莓派环境搭建，把 **`policy_openduck_v12d_l4.onnx`（俯卧起立 + 抗摔保持）** 与 **`policy_openduck_walk_omni_v11_s18_model_7600.onnx`（51 维同构全向高抬腿行走）** 部署到真机，并支持**手机浏览器横屏双摇杆无线遥控（含户外无网 AP 模式）**。

---

## 总览流程（按先后顺序，切勿跳步）

1. **Stage 0**：零件核对与 3D 打印件后处理（热熔螺母 & 电池平衡检查）
2. **Stage 1**：**装机前**逐颗给 14 颗 `STS3215` 烧录 ID 并归零装舵盘
3. **Stage 2**：机械组装 + 控制板 / IMU / 脚底微动开关 / 2S 电源接线
4. **Stage 3**：树莓派 Zero 2W 系统烧录、`I2C`/`udev` 配置与运行库安装
5. **Stage 4**：硬件联调三项标定（舵机检测 → `duck_config.json` 零位微调 → `BNO055` 校准与朝向核对）
6. **Stage 5**：接入 `v12d_l4` 起立 + 行走双策略控制逻辑（含 `0.075 rad/tick` 限幅护盾）
7. **Stage 6**：分步安全上电实机测试（悬空对拍 → 海绵垫纯起立 → 起立转行走）

---

## Stage 0：装机前准备与注意事项

1. **检查打印件参数**（参考 [print_guide.md](Open_Duck_Mini/docs/print_guide.md)）：
   - 足底防滑垫 `foot_bottom_tpu.stl`（×2）必须为 **TPU（40% 填充）**，其余 35 种结构件均为 **PLA（15% 填充）**。
   - **重要**：提前用烙铁将 `M3` 热熔铜螺母压入 `trunk_bottom`、`foot_bottom_pla`、`foot_top`、`leg_spacer`（双侧共 4 颗）、`head` 及 `body_middle_bottom`/`body_middle_top` 对应孔位（详见 [assembly_guide.md](Open_Duck_Mini/docs/assembly_guide.md)）。
2. **电池与保护板（关键安全提醒）**：
   - 两节锂电芯装入电池盒前，**务必用万用表测量电压一致**后再并/串联使用。
   - **务必使用 `20A ~ 30A` 持续放电规格的 2S BMS 保护板**（或等效高倍率 2S 动力输出口）。`v12d_l4` 仿真体检显示俯卧发力起立瞬间（`0 ~ 0.3s`）总电流峰值可达 **`25 ~ 27 A`**，旧资料中的 `6A` 小保护板会在起立瞬间触发过流断电！
3. **螺丝防松胶规范**：
   - 凡是**金属对金属**螺纹（如金属舵盘/铝件）均点少量 **乐泰 243 蓝色螺纹锁固剂**；
   - **严禁将乐泰胶滴在塑料件或舵机自带塑料自攻螺丝上**（会腐蚀脆化塑料）。

---

## Stage 1：装机前——逐颗给 14 颗 STS3215 设 ID 并归零（最重要！）

> **绝对不要先把舵机拧死进机身再改 ID！** 出厂新舵机默认 ID 都是 `1`，必须**每次只接 1 颗舵机**上电设置，贴上标签后再换下一颗。

### 1.1 工具准备
可在电脑（或先刷好系统的树莓派）上克隆/拷贝本工作区中的 `Open_Duck_Mini_Runtime`（`v2` 分支），通过舵机驱动板供电并插好串口线（Linux 下通常为 `/dev/ttyACM0`）。

### 1.2 14 路关节与 ID 对照表
严格按 [configure_motors.md](Open_Duck_Mini/docs/configure_motors.md) 与 [rustypot_position_hwi.py](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/rustypot_position_hwi.py) 定义分配：

| 部位 | 关节名 | 舵机 ID | 部位 | 关节名 | 舵机 ID |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **左腿** | `left_hip_yaw` | **20** | **右腿** | `right_hip_yaw` | **10** |
| **左腿** | `left_hip_roll` | **21** | **右腿** | `right_hip_roll` | **11** |
| **左腿** | `left_hip_pitch` | **22** | **右腿** | `right_hip_pitch` | **12** |
| **左腿** | `left_knee` | **23** | **右腿** | `right_knee` | **13** |
| **左腿** | `left_ankle` | **24** | **右腿** | `right_ankle` | **14** |
| **头颈** | `neck_pitch` | **30** | **头颈** | `head_yaw` | **32** |
| **头颈** | `head_pitch` | **31** | **头颈** | `head_roll` | **33** |

### 1.3 逐颗配置命令
在 `Open_Duck_Mini_Runtime/scripts/` 目录中，**每次只插 1 颗新舵机**并执行：

```bash
python configure_motor.py --port /dev/ttyACM0 --id <对应ID>
```

脚本会自动完成以下动作（可在 [configure_motor.py](Open_Duck_Mini_Runtime/scripts/configure_motor.py) 中核对）：
- 解锁 EEPROM → 设位置模式（`mode=0`）、取消内部加减速限制（`acceleration=0`, `max_acceleration=0`）、设置 `P=32, I=0, D=0`；
- 将 ID 改为目标值后**自动驱动舵机转到 `0` 位置**；
- 此时趁舵机停在零位，**立刻按组装图方向套上舵盘**并做好 ID 贴纸标记（细微齿差后面会用软件 `joints_offsets` 补偿）。

---

## Stage 2：机械组装与硬件接线

按 [assembly_guide.md](Open_Duck_Mini/docs/assembly_guide.md) 顺序总装：

1. **拼装顺序**：
   - `trunk` 髋部主框架（装轴承 + 中央舵机 + `roll_motor_bottom`）
   - 左右脚掌（`foot_bottom_tpu` + `foot_bottom_pla` + `foot_top`，注意舵机驱动板朝向与脚底微动开关压装）
   - 小腿（`leg_spacer` + `knee_to_ankle_left/right_sheet`，**先穿好脚踝舵机线再拧合夹板**）
   - 大腿（注意 `hip_pitch` 舵机朝向关系到零位方向）
   - 髋部总成对接左右腿 → 头部（装入树莓派 Zero 2W、`BNO055`、散热/耳朵等）→ 躯干外壳与电池盒。
2. **树莓派 Zero 2W 40-Pin GPIO 接线表**（摘自 [assembly_guide.md](Open_Duck_Mini/docs/assembly_guide.md#L190-L226)）：

| 模块 | 模块引脚 | 树莓派物理引脚 | GPIO 功能 | 备注 |
| :--- | :--- | :---: | :--- | :--- |
| **`BNO055` IMU** | `VIN` | Pin 1 | `3V3` | **必接，勿接 5V** |
| **`BNO055` IMU** | `GND` | Pin 9 | `GND` | 共地 |
| **`BNO055` IMU** | `SDA` / `SCL` | Pin 3 / Pin 5 | `GPIO 2` / `GPIO 3` | I2C 总线 |
| **脚底微动开关** | `Left Foot` / `Right Foot` | Pin 15 / Pin 13 | `GPIO 22` / `GPIO 27` | 另一脚接 Pin 9 (`GND`) |
| **眼睛/投影 LED** *(选配)* | 左眼 / 右眼 / 投影 `+` | Pin 16 / 18 / 22 | `GPIO 23` / `24` / `25` | 共阴极接 Pin 6 (`GND`) |
| **天线舵机** *(选配)* | 左 / 右 PWM | Pin 32 / Pin 33 | `GPIO 12` / `GPIO 13` | `5V` 接 Pin 2，`GND` 接 Pin 6 |
| **MAX98357A 功放** *(选配)* | `LRC` / `BCLK` / `DIN` | Pin 35 / 12 / 40 | `GPIO 19` / `18` / `21` | `VIN` Pin 2 (`5V`)，`GND` Pin 6 |

3. **舵机串口链路**：
   - 将左腿、右腿、头颈三路菊花链舵机线汇接到舵机驱动板，驱动板经 USB/UART 连到树莓派（默认识别为 `/dev/ttyACM0`）。

---

## Stage 3：树莓派 Zero 2W 系统与运行库配置

严格按 [Open_Duck_Mini_Runtime/README.md](Open_Duck_Mini_Runtime/README.md) 执行：

1. **烧录系统**：用 Raspberry Pi Imager 烧录 **Raspberry Pi OS Lite (64-bit)** 到 TF 卡，提前配置好 Wi-Fi（建议连手机热点或调试路由）和 SSH。
2. **基础依赖与启用 I2C**：
   ```bash
   sudo apt update && sudo apt upgrade -y
   sudo apt install -y git python3-pip python3-venv
   sudo raspi-config   # Interface Options -> I2C -> Enable
   ```
3. **降低 USB 串口延迟（必须做，否则 50 Hz 环路超时）**：
   ```bash
   echo 'SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"' | sudo tee /etc/udev/rules.d/99-usb-serial.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
4. **创建虚拟环境并安装 `Open_Duck_Mini_Runtime`**：
   将本电脑 `e:\duck-lab\Open_Duck_Mini_Runtime`（连同两个 `.onnx` 模型）拷贝到树莓派，或在树莓派克隆安装：
   ```bash
   python3 -m venv ~/duck-env
   source ~/duck-env/bin/activate
   cd ~/Open_Duck_Mini_Runtime
   pip install -e .
   ```
5. **遥控方式二选一：手机网页遥控（推荐，无需买 Xbox 手柄）或蓝牙 Xbox 手柄**：
   - **方式 A（手机局域网 / 户外热点网页遥控）**：本仓库 [Open_Duck_Mini_Runtime](Open_Duck_Mini_Runtime) 已内置 `web_controller.py`、`web_teleop.html` 与 `scripts/wifi_ap_switch.sh`。同一 Wi-Fi 下直接在手机浏览器访问 `http://<树莓派IP>:8080`；户外无路由器时在树莓派运行 `sudo bash ~/Open_Duck_Mini_Runtime/scripts/wifi_ap_switch.sh ap` 开启自带 Wi-Fi 热点。
   - **方式 B（蓝牙 Xbox 手柄，兼容保留）**：
   ```bash
   bluetoothctl
   # 进入交互后依次输入：
   scan on
   pair <手柄MAC>
   trust <手柄MAC>
   connect <手柄MAC>
   ```
   测试手柄连通：
   ```bash
   python3 ~/Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/xbox_controller.py
   ```

---

## Stage 4：硬件联调与三项标定（缺一不可）

### 4.1 生成配置文件 `~/duck_config.json`
```bash
cp ~/Open_Duck_Mini_Runtime/example_config.json ~/duck_config.json
```
按你实际装机情况修改关键字段（参照 [example_config.json](Open_Duck_Mini_Runtime/example_config.json)）：
- `"imu_upside_down"`：若 `BNO055` 芯片反贴安装则设为 `true`，否则 `false`；
- `"start_paused"`：首次上电调试**强烈建议先改成 `true`**（启动后按手柄 A 键才开始动作）；
- `"expression_features"`：未安装的选配外设（`eyes`/`projector`/`antennas`/`speaker`/`microphone`/`camera`）保持 `false`。

### 4.2 14 路舵机连通与低力矩测试
**把鸭子架空（双脚悬空，避免碰撞桌面）**后运行：
```bash
cd ~/Open_Duck_Mini_Runtime/scripts
python check_motors.py
```
确认 14 颗舵机全部在线读取位置成功，并按提示小幅度微动每路关节核对转向方向无误。

### 4.3 软零位偏置标定（补偿舵盘齿轮齿差）
```bash
cd ~/Open_Duck_Mini_Runtime/scripts
python find_soft_offsets.py
```
按脚本提示，逐关节断电后用手摆到机械设计绝对零位并回车记录 `offset`，最终将输出的 14 个 `joints_offsets` 值完整填入 `~/duck_config.json`（务必让实际姿态在 `home` 下偏差 `< 3°`）。

### 4.4 `BNO055` IMU 校准
```bash
cd ~/Open_Duck_Mini_Runtime/scripts
python calibrate_imu.py
```
按提示在空中画“8”字摇晃机器人，直到打印 `CALIBRATION DONE` 并保存 `imu_calib_data.pkl`（注意：**脚本会在当前工作目录找 `imu_calib_data.pkl`**，请确保每次启动都在同目录或拷贝一份到 `scripts/`）。

---

## Stage 5：部署 `v12d_l4` 起立 + `omni_v11_s18` 全向行走双策略

从本电脑 `e:\duck-lab\` 复制以下两个同构 51 维模型到树莓派（例如 `~/policies/`）：
- 俯卧起立 + 抗摔保持模型：`policy_openduck_v12d_l4.onnx`（51 维观测）
- **全向高抬腿行走模型（推荐默认）**：`policy_openduck_walk_omni_v11_s18_model_7600.onnx`（51 维观测，零抖正头静止 + 直腿高抬腿 + 倒退横移 + 方案 A 慢转；原版 `policy_23347200.onnx` 101 维策略保留作备选对照）

然后按 [真机部署指南_v12d起立与行走切换.md](真机部署指南_v12d起立与行走切换.md) 的三条契约修改或接入板载脚本：

1. **在 `raw_imu.py` 暴露 `BNO055` 重力向量**：
   - `BNO055` 已默认运行在 `NDOF_MODE`，在 `imu_worker()` 中补充读取 `self.imu.gravity`，单位化并校准符号，确保**鸭子正立静止时 `projected_gravity ≈ [0, 0, -1]`**，前趴时 `projected_gravity[0]` 符号与 [sim_standup_and_walk.py](tools/sim_standup_and_walk.py) 一致。
2. **双策略观测与斜率限幅契约**：
   - **`STANDUP`（`v12d_l4`）**：`51` 维观测 `[gyro(3), projected_gravity(3), q-home(14), qd*1.0(14), last_act(14), cmd=[0,0,0]]`，`action_scale = 1.0`，**每拍（`20 ms`）必须做关节硬限位裁剪 `JOINT_LO..JOINT_HI` + `0.075 rad/tick` 斜率限幅**（否则会触发 25 Hz 高频抖动导致电流飙升）。
   - **`WALK`（`omni_v11_s18_model_7600.onnx` 推荐默认）**：完全同构的 **`51` 维观测**（`[gyro(3), projected_gravity(3), q-home(14), qd*1.0(14), last_act(14), cmd=[vx, vy, _heading_hold(wz)]]`，`action_scale = 1.0`，`0.1048 rad/tick` 斜率限幅 + `JOINT_LO..JOINT_HI` 裁剪；若换回老版 `policy_23347200.onnx` 须改回 `101` 维 `qd * 0.05` 与 `action_scale = 0.25`）。
3. **50 Hz 状态机切换判据与方案 A 慢转**（直接复用 [sim_standup_and_walk.py](tools/sim_standup_and_walk.py) 验证过的值）：
   - `WALK → STANDUP`：`projected_gravity[2] > -0.70` 连续 `3` 拍（`60 ms`）；
   - `STANDUP → WALK`：`projected_gravity[2] < -0.93` 且 `max(|gyro[:2]|) < 0.8 rad/s` 连续 `25` 拍（`0.50 s`），清零 `last_act` 与 `heading_target` 后平滑切回全向行走；
   - 低速转向 `|wz| <= 0.35 rad/s` 时启用率积分 `_heading_hold` 闭环追踪航向角，消除死区。

---

## Stage 6：分阶段安全上电试跑（4 步验收，严禁一步直接放地上跑）

1. **第 1 步（只读传感器，不开电机）**：
   - 拎起鸭子分别直立、俯卧前趴、仰卧、左右歪斜，终端打印 `projected_gravity`、`gyro` 与 14 路 `q - home` 误差，确认所有方向符号与仿真完全一致。
2. **第 2 步（架空低频空跑）**：
   - 架空双手保护，运行 50 Hz 行走控制确认串口无超时报错、腿部步态左右对称、头颈无撞限位（默认全向策略 `policy_openduck_walk_omni_v11_s18_model_7600.onnx`，也可先用 `v2_rl_walk_mujoco.py --onnx_model_path ~/policies/policy_23347200.onnx` 单独验证硬件底层）。
3. **第 3 步（厚瑜伽垫 / 海绵垫测纯起立 `STANDUP`）**：
   - 暂时关闭自动切 `WALK`（只允许 `STANDUP` 状态保持站稳），把鸭子俯卧放在厚海绵垫上，手指随时准备抓提提手或断电：
   - 观察能否 `~1.2 s` 左右干脆起身并保持零抖动静止站稳；连续试跑 5 次后触摸双膝舵机外壳温度，确认无异常烫手且 2S 电源未跌压断电。
4. **第 4 步（开启 `WALK ↔ STANDUP` 全自动切换 + 手机网页遥控）**：
   - 打开双策略自动状态机，俯卧起步 → 自动起身站稳 `0.5 s` → 自动进入 `omni_v11_s18` 零抖端立，手机推摇杆测试慢转/进退/横移，再用手轻推使其歪倒，验证自动接管爬起并继续前行。
