# Open Duck Mini V2 从零装机到真机双策略部署全流程指南（防烧除雷终版）

> **适用前提**：已按最新版 [OpenDuckMini_v2_完整硬件采购与打印清单.md](OpenDuckMini_v2_完整硬件采购与打印清单.md) 备齐 14 颗 `STS3215-C001 (7.4V 1:345)`、点焊 `2S1P VTC6 (30A/60A BMS + XT30)`、迷你分电板 PDB、`5V 自动升降压`、双 `1000μF` 电容、Pi Zero 2WH + 散热片、微雪 CH343 转接板、`GY-BNO085 / BNO055` IMU 与 `42 / 44` 件 PLA+TPU 打印件。  
> **目标**：零烧板、零烧电机、零顶壳完成组装与标定，把 **`policy_openduck_v12d_l4.onnx`（俯卧起立 + 路线 A 仰卧翻身）** 与 **`policy_openduck_walk_omni_v11_s18_model_7600.onnx`（51D 全向高抬腿行走）** 部署到真机，并通过手机浏览器无线遥控（含户外 AP `http://192.168.4.1:8080`）。

---

## 总览流程（按先后顺序，切勿跳步）

1. **Stage 0**：零件/电池/配重核对与 3D 打印件埋铜螺母
2. **Stage 1**：**装机前**用免 `pypot` 脚本 [configure_servo_safe.py](deploy/configure_servo_safe.py) 逐颗刷 ID + 全套防烧 EEPROM 并归零装舵盘
3. **Stage 2**：机械组装 + **强弱电 Y 型分流接线** + **躯干装 IMU / 头部装树莓派与配重**
4. **Stage 3**：树莓派 Zero 2WH 烧录系统并运行一键除雷脚本 [setup_pi.sh](deploy/setup_pi.sh)
5. **Stage 4**：运行 **5 步防撞体检与标定巫师** [preflight_wizard.py](deploy/preflight_wizard.py)（含动态 IMU 符号 + 14 轴悬空微动核验 + 可选硬件角度限位）
6. **Stage 5**：海绵垫 `--standup-only --start-paused` 首飞验收 → 解锁全向行走与手机遥控

---

## Stage 0：装机前准备与注意事项

1. **获取 3D 打印件与官方图文装机指南（干净 `git clone` 必做）**：
   - 本仓库聚焦控制/部署代码与策略模型（`.gitignore` 不重复托管第三方机械仓库）。请先在电脑下载上游机械件仓库获取全部 44 个 STL 与高清装配图：
     ```bash
     git clone https://github.com/apirrone/Open_Duck_Mini.git
     # 打印 STL 位于 Open_Duck_Mini/print/ ；图文装配步骤见 Open_Duck_Mini/docs/assembly_guide.md
     ```
   - 核对打印件数量与材质：足底 `foot_bottom_tpu.stl`（×2）必须为 **TPU 95A（40% 填充）**；核心主体为 **40 件 PLA（15% 填充）**（合计 **42 件**；若装 `MAX98357A` 喇叭需加打 `speaker_interface.stl` + `speaker_stand.stl`，合计 **44 件**）。
   - 用 M3 热熔压头将 `M3×4×5` 铜螺母端正埋入 `trunk_bottom`、`foot_bottom_pla`、`foot_top`、`leg_spacer`（每块双侧共 4 颗）、`head` 及 `body_middle_*` 孔位。
2. **动力电池与分电铁律**：
   - 使用 **镍片点焊成品 `2S1P 索尼 VTC6`（`30A持续 / 60A脉冲 BMS` + `XT30` + `XH2.54-3P` 平衡头，内阻 `≤55 mΩ`，定制尺寸 **`≤75×40×21mm`** 适配实测 `76×41×20mm` 电池舱）**，彻底摒弃弹簧电池盒、DC5521 和 15A 船型开关。
   - **头壳配重铁律（反直觉关键项）**：若第一版未装二期相机、双 SG90 天线舵机与眼灯，头壳比训练 CAD 轻 `120~250g`，俯卧起立正常但**仰卧 `FLIP` 会因缺少大头甩摆配重而失败**！请在头壳底板内侧牢固粘贴 **`70~90g` 汽车背胶 5g 配重铁块**。
3. **乐泰 243 防松胶规范**：
   - 仅用于**金属对金属**螺纹（舵盘/铝件）；**塑料件与自攻丝严禁涂抹**（会腐蚀脆裂塑料）。

---

## Stage 1：装机前——逐颗安全刷 ID 与防烧 EEPROM（免 `pypot`！）

> **严禁先装进机身再改 ID！每次只能插 1 颗新舵机！**  
> 本仓库已提供纯 `pyserial` 安全刷机与只读核账脚本 [configure_servo_safe.py](deploy/configure_servo_safe.py)，支持**先只读导出全量寄存器（`--dump-all`）**、自带**多舵机防误刷急停保护**，一次性写入全部防烧保护寄存器并强制 **`Lock(55) = 1`** 重新上锁：
> - `P=25, D=0, I=0`（精准匹配 XML `kp=13.37`）、`Mode(33)=0`、`Homing_Offset(31)=0`（默认只读不写 `Addr 7`，避免与现行 STS Reserved 冲突）
> - `Max_Temp(13)=70℃`（软件侧提前至 **`65℃`** 主动全轴优雅卸力）、`Min_Voltage(15)=5.0V`（`≥2.5V/节` 且躲过 `5.18V` 起立瞬跌）、`Max_Voltage(14)=9.0V`（防误插 3S 烧舵机）
> - `Unloading_Condition(19)=46`（启用编码器故障 + 过温 + 过流 + 过载保护；**刻意未开 Bit0 单颗硬件欠压**以防起立瞬跌致单腿软掉，欠压由软件 `6.4V/1.5s` 全轴软着陆守护，是否改 `47` 需结合实机台架决定）、`Overload_Torque(36)=80%`、`Protection_Time(35)=1.5s`、`Protective_Torque(34)=20%`（触发后降额保命，绝不反写 90%！）、`Protection_Current(28)=500 (3.25A)`（严守官方 STS 表建议上限；`Overcurrent_Time(38)` 默认只读回显未覆写，须在 `--dump-all` 实物快照中逐颗核对）
> - 刷完自动温和转到 **`2048` 机械中心零位** 后立刻自动卸力（`Torque OFF`）；装机后补刷参数可加 `--keep-limits` 防覆盖硬件角度限位！

### 14 路关节与 ID 对照表

| 部位 | 关节名 | ID | 部位 | 关节名 | ID |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **左腿** | `left_hip_yaw` | **20** | **右腿** | `right_hip_yaw` | **10** |
| **左腿** | `left_hip_roll` | **21** | **右腿** | `right_hip_roll` | **11** |
| **左腿** | `left_hip_pitch` | **22** | **右腿** | `right_hip_pitch` | **12** |
| **左腿** | `left_knee` | **23** | **右腿** | `right_knee` | **13** |
| **左腿** | `left_ankle` | **24** | **右腿** | `right_ankle` | **14** |
| **头颈** | `neck_pitch` | **30** | **头颈** | `head_yaw` | **32** |
| **头颈** | `head_pitch` | **31** | **头颈** | `head_roll` | **33** |

### 交互式逐颗刷写命令（电脑或树莓派均可跑，只需装 `pyserial`）
```bash
# 方式 0（上电前必做！纯只读核账，零写入零上力矩，核对 Phase BIT2 速度单位/限位/电流/温度）：
python deploy/configure_servo_safe.py --dump-all --port /dev/ttyServo --json-out ~/servo_snapshot.json

# 方式 1（推荐）：交互式引导依次刷完全身 14 颗（每颗单独插拔，刷完归零立刻套舵盘+贴 ID 标签）
python deploy/configure_servo_safe.py --batch --port /dev/ttyServo   # Windows 换成 COMx

# 方式 2：单颗补刷指定关节或 ID（装机后若已刷硬件限位，请加 --keep-limits）
python deploy/configure_servo_safe.py --joint left_knee --port /dev/ttyServo --keep-limits
```

---

## Stage 2：机械组装与强弱电 Y 型分流接线

按 [assembly_guide.md](Open_Duck_Mini/docs/assembly_guide.md) 机械总装，但**严格执行以下 4 条电路与安装位置红线**：

1. **⚠️ 部件空间安装位置红线（严禁装错舱位！）**：
   - **躯干 (`trunk_assembly`) 装入**：`2S1P VTC6` 电池包、迷你 4 路分电板 PDB、`5V 自动升降压模块`、微雪 `Bus Servo Adapter (A)`、以及 **`GY-BNO085 / GY-BNO055` IMU**（⚠️ **IMU 必须固定在躯干，严禁装进可转动的头部**，否则一转头 `±143°` 策略立刻误判翻车暴冲！）。
   - **头部 (`head.stl`) 装入**：`Raspberry Pi Zero 2WH`（贴好 `14×14×5mm` 铝散热片）、`MAX98357A` 功放与 `28mm` 腔体喇叭、以及第一版 `70~90g` 3M 背胶配重铁块。
   - **跨颈线束松弛环**：躯干到头部的 3 束线（① `25~30cm` 软 OTG 数据线、② `30cm` 软硅胶 4 芯 I2C 线、③ `5V/GND` 供电线）必须紧贴 `head_yaw` 轴心盘出 **`±160°` 旋转余量环**，手动左右转头到底确认绝无拉扯！
2. **强弱电 Y 型分流（绝不让 27A 过微雪 5A 转接板！）**：
   - 电池 `XT30` → `16AWG` → **迷你分电板 PDB**（焊盘并 1 颗 `1000μF 16V` 电容）；
   - 左腿（20~24）、右腿（10~14）、头颈（30~33）三路 **`5264-3P` (`2.54mm` 间距) `20AWG` 硅胶线**的红(`VCC`)与黑(`GND`)直焊 PDB；**微雪板仅 2 个并联 5264 口**，因此将左腿/右腿的 `DATA + 细GND` 分别接入微雪板 2 个口，**头颈的 `DATA` 线与任一腿的 `DATA` 并联（或从任一腿首颗舵机空闲的第 2 个 5264 菊花链口直接引出 `DATA`）**；微雪板**跳线帽插在 `B` 位（USB 模式）**，由树莓派 USB 供电；
   - **⚠️ `5264-3P` 严禁凭左右盲焊**：中间脚固定为 `VCC (7.4V)`，制作 `DATA + GND` 信号插头前必须对照微雪板 PCB 丝印（`S/+/−`）并用万用表蜂鸣档实测通断，防止 `DATA` 与 `GND` 反接锁死总线！
   - PDB 第 4 路进 **固定输出 `5V / 3A~5A` 四开关同步自动升降压模块（Buck-Boost，严禁淘宝纯升压 `XL6019` 与 2A 弱流板）**，**⚠️ 接树莓派前必须先接 8.4V 满电用万用表实测空载输出确为 `5.00V ± 0.15V` 再焊线**！输出端并第 2 颗 `1000μF 16V` 电容，**再分两路分别给树莓派（Pin 2/4 `5V` + Pin 6 `GND`）和 `MAX98357A` 功放独立供电**（不从树莓派 Pin 2 拉功放 1A 电流！）。
3. **树莓派 Zero 2WH 40-Pin GPIO 接线表**：

| 模块 | 模块引脚 | 树莓派物理针脚 | GPIO 功能 | 备注 |
| :--- | :--- | :---: | :--- | :--- |
| **`GY-BNO085 / BNO055`（装躯干）** | `VIN` / `GND` | Pin 1 / Pin 9 | `3V3` / `GND` | 确认背面 **`PS0/PS1` 保持悬空/拉低 (I2C)**；若 `i2cdetect` 扫不到，万用表查 `3VO` 是否 `<3.0V` |
| **`GY-BNO085 / BNO055`（装躯干）** | `SDA` / `SCL` | Pin 3 / Pin 5 | `GPIO 2` / `GPIO 3` | 由 `setup_pi.sh` 托管给软件 I2C `/dev/i2c-3` |
| **微雪 CH343 转接板（装躯干）** | USB-C | 内侧 `USB` OTG 口 | `/dev/ttyServo` | 勿插外侧 `PWR IN`；**跳线帽插 `B` (USB 模式)**；仅接舵机 `DATA+GND` |
| **`MAX98357A` 功放（装头部）** | `LRC` / `BCLK` / `DIN` | Pin 35 / 12 / 40 | `GPIO 19 / 18 / 21` | `VIN/GND` 直连 5V 稳压输出端（共地） |
| *脚底开关（51D 策略免装）* | *Left / Right* | *Pin 15 / 13* | *GPIO 22 / 27* | *仅老版 101D 需要* |

---

## Stage 3：树莓派 Zero 2WH 一键环境除雷（`deploy/setup_pi.sh`）

1. 用 Raspberry Pi Imager 烧录 **Raspberry Pi OS Lite (64-bit) Bookworm** 到 32GB TF 卡，配置好 Wi-Fi 与 SSH。
2. 将本仓库拷贝到树莓派（如 `~/duck-lab`），执行**一键除雷脚本**：
   ```bash
   cd ~/duck-lab
   sudo bash deploy/setup_pi.sh
   sudo reboot
   ```
   脚本自动完成：① 在 `[all]` 段停用硬件 `i2c_arm` 并开启软件 I2C **`/dev/i2c-3` (`i2c-gpio`)**；② 禁用 Bookworm HDMI 音频抢占 (`vc4-kms-v3d,noaudio`) + 开启 `MAX98357A` I2S (`hifiberry-dac`) 并按声卡名 **`sndrpihifiberry`** 绑定 `/etc/asound.conf`；③ 写入覆盖微雪 **WCH CH343 (`1a86:55d3`)** 与 FTDI 的 `/dev/ttyServo` udev 规则并禁用 `ModemManager`；④ 锁定 CPU `performance` 1GHz + 安装 `dnsmasq-base` 与 `python3-rpi-lgpio`；⑤ 创建 `--system-site-packages` 精简 `~/duck-env`（剔除 `openai`/`pypot`/`pygame`，音频改走零依赖原生 `aplay`，锁 `numpy<2.0` + `--no-cache-dir` 彻底防 512MB RAM 编译 OOM）。
3. 重启后快速验收底层设备：
   ```bash
   ls -l /dev/ttyServo         # 应指向 ttyACM0 (CH343)
   i2cdetect -y 3              # BNO085 应见 0x4a/0x4b；BNO055 应见 0x28/0x29
   aplay -l                    # 应见 sndrpihifiberry (MAX98357A I2S)
   ```
4. **户外无路由器开启自带 Wi-Fi 热点（防 SSH 断线 SIGHUP 中断，原子拉起 `192.168.4.1`）**：
   ```bash
   sudo bash ~/duck-lab/deploy/wifi_ap_switch.sh ap
   # 手机连上 OpenDuck-V2 (密码 openduck123)，浏览器访问: http://192.168.4.1:8080
   ```

---

## Stage 4：5 步防撞体检与全量标定巫师（`deploy/preflight_wizard.py`）

```bash
source ~/duck-env/bin/activate
cd ~/duck-lab
python deploy/preflight_wizard.py --port /dev/ttyServo --config ~/duck_config.json
```

巫师依次完成 **5 步硬核安检**：
1. **Step 1**：扫描全部 14 ID + 立即 `Torque OFF` + 实测 2S 电压 / 最高温度 / `SyncRead(56..63)` 整包延迟（应 `< 7 ms`）。
2. **Step 2**：零力矩手扶 `HOME` 姿解算 14 轴 `joints_offsets`，自动标红偏差 `>23°` 的舵盘，并对 `head_yaw` 实施 **`±14° (0.25 rad)` 强制禁飞预警**（严防跨 `0/4095` 接缝绞线）。
3. **Step 3 (静态三姿 + 刷新率 + 动态正负号核验)**：自动检测 IMU 实测刷新率（须 `≥45 Hz`，已为 `BNO085` 显式设 `100 Hz` 报告间隔），手拿直立/前倾/右倾求解三维正交矩阵 `imu_rot_matrix`，随后引导做**「低头 → 右倾 → 水平左转」**，强制验证 `gyro_y/x/z` 与 `Δyaw_6axis` 100% 同向。
4. **Step 4 (14 轴悬空 `+8°` 逐轴微动人工确认)**：悬空状态下以 `28%` 柔力矩逐颗微动 `+8°`，同时验证编码器 `Δq > +4°` 并对照终端中文方向描述人工确认，**当场抓出装反 180° 或左右腿 ID 插串**！
5. **Step 5 (可选硬件角度限位 + 原子存盘)**：确认 14 轴全过关后，可选刷入外扩 `±3°` 的 EEPROM 硬件角度限位（自动拒绝跨 `0/4095` 接缝轴防锁死），选择是否启用板载喇叭，原子保存 `~/duck_config.json`。

---

## Stage 5：防烧上机与 4 步海绵垫首飞验收

```bash
source ~/duck-env/bin/activate
cd ~/duck-lab

# ① 最安全首飞启动（强推！全身 Torque OFF 松弛启动 + 仅起立不走 + 自动禁用仰卧 FLIP 甩腿 + 网页默认 🛡️25% 首飞挡）
python deploy/pi_run_duck.py --config ~/duck_config.json --port /dev/ttyServo --web --standup-only --start-paused

# ② 跑稳后全功能启动（全向高抬腿行走 + 全姿态仰卧/俯卧翻身 + 站姿动头 + 魔性外放）
python deploy/pi_run_duck.py --config ~/duck_config.json --port /dev/ttyServo --web
```

**A → B → C → D 四级分级上电安全检查表（强烈建议逐级勾选，绝不跳步直接丢地上跑）**：
- **A. 只读核账（零力矩）**：运行 `configure_servo_safe.py --dump-all --json-out ~/servo_snapshot.json` 核对 14 颗 `ID`、`Phase(18) BIT2`（全机必须一致，`pi_run_duck.py` 启动会自动校验）、`PID=25/0/0`、`ProtCurr=500`、`Unload=46`、`Lock=1`；实物整机称重与 `2.107 kg` 核对。
- **B. 电气与机械手检（断电）**：确认操作者伸手即可断开主电源（不只靠追着拔 XT30）；接 8.4V 空载 + 假负载复测 5V 模块确为 `5.00V ± 0.15V`；断电手动轻推 14 轴全行程确认无顶壳、跨颈线束转满 `±160°` 无拉扯。
- **C. 限流单轴台架 → 整机悬空**：首飞使用独立 AP + **自定义 8 位以上强密码**（`sudo bash deploy/wifi_ap_switch.sh ap OpenDuck-V2 <强密码>`），保持 `--backend pyserial --standup-only --start-paused`（网页已硬锁禁用 FLIP 且单控制者防抢控）；悬空点 `▶ 恢复控制` 验证 0.6s 丝滑建力、50Hz 稳定且无单轴缺帧报警。
- **D. 支撑下地 → 短时纯起立 → 解锁行走**：
  1. 先轻托机身在厚瑜伽垫/海绵垫上验证 `--standup-only` 俯卧起立（`~1.3~1.8s` 稳健起身），连续 3~5 次后检查顶部最高温度（软件会在 `≥65℃` 自动提前卸力）；
  2. 确认无异常后再退出 `--standup-only` 复核带配重的仰卧 `FLIP → STANDUP`（卡住超 2 轮自动熔断）；
  3. 最后以 **`🛡️25% 首飞挡`** 轻推摇杆验证直行/慢转/横移/倒退，逐步提挡；紧急时拍大红 **`■ E-STOP 卸力`**（对所有已连客户端永远最高优先级生效）立刻安全卸力。
