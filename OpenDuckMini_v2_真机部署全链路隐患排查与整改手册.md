# Open Duck Mini V2 真机部署全链路隐患排查、检验过程与整改手册

> **适用项目**：Open Duck Mini V2（`v12d_l4` 51D 俯卧起立 + 路线 A 仰卧翻身 + `omni_v11_s18_model_7600` 51D 全向高抬腿行走 + 树莓派 Zero 2W 手机网页无线遥控）  
> **文档定位**：完整记录从「初版部署方案」→「1:1 选定硬件数字孪生压降测试」→「第一轮架构交叉审查」→「第二轮固件寄存器/串口协议/物理配重深挖复核」→「动手前第三轮终审实测」→「第四轮新手开箱+红队实测」→「第五轮买件前终检 5 项兜底」全过程查出的 **45 项（27 + 13 + 5）真机致命/高危/中等隐患、实测检验过程与定版根治方案（已全部修改落盘并通过回归验证）**。

---

## 一、三轮立体式排查与检验方法论（我们是怎么把坑提前挖出来的）

为了在未焊一根线、未烧一块板之前把真机雷区全部排干净，我们采用了**「四层递进交叉检验法」**：

1. **第一层：1:1 选定硬件数字孪生闭环仿真（[sim_selected_hardware_twin.py](tools/omni_eval/sim_selected_hardware_twin.py)）**
   - 不再做泛化随机噪声，而是按拍板硬件的数据手册（`STS3215` 绕组电阻 $R=2.5\,\Omega$、力矩常数 $K_t=1.091\,\text{N}\cdot\text{m/A}$、12-bit `4096` 步位置量化、固件差分速度步进；`2S 索尼 VTC6 + 30A BMS` 整包内阻 $R_{\text{pack}}=65\,\text{m}\Omega$；`GY-BNO055` `8 ms` 片上融合滞后；`1 Mbps` 半双工串口 `1.5%` 丢包保持）在每个 **`2 ms` 物理子步**实时解算 H 桥 PWM 反电动势电流与母线动态压降 $V_{\text{bus}}(t) = V_{\text{oc}} - I_{\text{tot}}(t) R_{\text{pack}}$，并动态折减 14 轴堵转力矩上限。
   - **直接抓出**：`6.90 V` 低电仰卧起立瞬间 `26.48 A` 脉冲将母线拉低至 **`5.18 V`**（跌穿普通纯降压 `5V UBEC` 的 `5.5 V` 输入下限），以及弹簧电池盒 `250 mΩ` 高内阻直接砸穿 `4.5 V` 导致舵机集体欠压掉力矩摔机。
2. **第二层：供电拓扑与采购物料一致性交叉审计**
   - 沿着「电芯 → 电池盒/镍片 → BMS → 开关 → 分电线/转接板 → 稳压模块 → 14 颗舵机」逐级核对额定持续电流与瞬时峰值电流（`27.4 A @ 20 ms` / `30.0 A @ 2 ms`），并核查飞特电商页面的 `STS3215` 子型号（`C001 / C018 / C044 / C047`）电压-扭矩-减速比真实参数表与 3D 打印 STL 明细件数。
3. **第三层：飞特 `SMS_STS` 官方内存表与 Linux 内核驱动级复核**
   - 逐地址核对飞特 `STS3215` 官方 EPROM/SRAM 寄存器控制表（地址 `9~63`）、位编码格式（补码 vs 原码+符号位 `Sign-Magnitude`）、`Lock` 锁机制、Linux 文件描述符独占锁、树莓派 `BCM2710A1` 硬件 I2C 时钟延展缺陷与 WCH `CH343` (`cdc_acm`) udev 匹配规则。
4. **第四层：边界工况专项物理消融实验（扭矩降级 × 限位内缩 × 头重配平）**
   - 在 MuJoCo 数字孪生中针对 `TAU_NOM ∈ {3.23, 2.69, 1.91} N·m`、`margin ∈ {0°, 2.5°, 4.0°}`、`整机配重 ∈ {2.14 kg 满配头, 1.88 kg 轻装头}` 跑交叉网格测试，用真实物理数据替代主观猜测。

---

## 二、全量隐患总表与根治方案（共 4 大类 20 项）

### （一）🔴 供电链路与执行器选型雷区（4 项 —— 防烧板、防欠压重启、防买错舵机）

| 编号 | 隐患现象与触发后果 | 检查发现过程 | 定版根治办法 |
| :---: | :--- | :--- | :--- |
| **P-01** | **微雪转接板 5A 过流瓶颈 + DC5521 + 弹簧电池盒 + 15A 开关「四重小电流炸弹」**：起立峰值 `27~30A` 全走微雪板会烧断铜箔/防反二极管；弹簧电池盒把回路内阻推高至 `250 mΩ`，实测 `7.4V` 起立瞬间压降跌穿 `4.5V` 集体掉力矩摔机。 | 对比微雪 `Bus Servo Adapter (A)` 官方规格（最大 `5A`）并在 `sim_selected_hardware_twin.py` 将 `R_PACK` 设为 `0.25 Ω` 复现起立崩溃。 | **1. 强弱电 Y 型分流**：电池 `XT30` 经 `16AWG` 粗硅胶主干线直接分流给左腿/右腿/头颈三路舵机的 `VIN/GND` 及 `5V` 稳压输入；**微雪板只接三路舵机的 `DATA` 信号线 + `GND` 共地**（USB 供逻辑电），绝不走动力大电流。<br>**2. 弃用弹簧盒与 DC5521**：改用**镍片点焊成品 `2S1P 索尼 VTC6` 动力电池包（内置 `30A持续/60A脉冲均衡 BMS` + `XT30` 主口，内阻 `≤55 mΩ`）**，直接插拔 `XT30`（或配 `≥30A` 开关）通断。 |
| **P-02** | **低电量 (`6.9V`) 起立瞬态压降跌穿普通纯降压 `5V UBEC` 输入下限导致树莓派黑屏重启**。 | `1:1` 数字孪生第 1 关实测：`V_oc = 6.90V` 仰卧翻身起立时 `2ms` 峰值 `26.48A`，母线最低瞬跌至 **`5.18V`**，低于纯降压航模 UBEC 所需的 `5.5~6.0V`。 | 将纯降压 UBEC 升级为 **固定输出 `5.0V / 3A~5A` 四开关同步自动升降压稳压模块（Buck-Boost，输入 `3.5V~15V` → 恒定 `5.0V`，严禁淘宝纯升压 `XL6019` 及仅 2A 的 `TPS63070 / S18V20F5`）**，并在 `7.4V` 分电母线端与 `5V` 输出端**各并 1 颗 `1000μF 16V` 低 ESR 电解电容**；接树莓派前须先接 8.4V 满电用万用表实测空载 `5.00V ± 0.15V`。 |
| **P-03** | **`STS3215` 子型号 `C-code` 电商混标陷阱**：误买 `12V 30kg` 款（`C018/C047`）接 `7.4V` 扭矩腰斩且转速减半；**误买 `C044`（`1:191` 轻载高速款，LeRobot 主手用）扭矩比 `C001` 更弱**！官方 `7.4V 1:345` 原版 **`C001`** 额定堵转为 `19.5 kg·cm (1.91 N·m)`。 | 核查飞特官方子型号手册并在数字孪生实测 `TAU_NOM = 1.91 N·m`（`R_PACK = 55 mΩ` + `0.045 rad` 限位内缩）。 | **1.** 采购单唯一锁死 **`STS3215-C001` (`7.4V / 1:345 / 19.5 kg·cm`)**，**严禁拍 `12V` 的 `C018/C047`，也勿把 `1:191` 的 `C044` 错当高扭款**。<br>**2.** 孪生实测确认：在点焊低内阻电池包下，`C001 (1.91 N·m)` 在 `7.4V` 与 `6.9V` 下俯卧（`1.66s / 1.76s`）和仰卧（`5.34s / 5.70s`）均 **`100%` 通过**。 |
| **P-04** | **反直觉「轻头无法仰卧翻身」物理陷阱**：第一版若不装二期相机/双 SG90/眼灯，头部轻 `120~250g`，俯卧起立虽正常，但**仰卧翻身 `FLIP` 成功率骤降至 `0/2`**！ | 在数字孪生做 `1.88 kg (-250g 头重)` vs `2.14 kg (满配头重)` 对照实验当场抓出：仰卧翻身全靠 `400g` 大头侧甩 `90°` 当配重摆锤把重心拽过宽平后背！ | 若第一版不装相机/天线/眼灯，在头壳底板内侧粘贴 **`70~90g` 汽车轮胎 3M 背胶配重铁块（¥5/条，5g 一格）**，使头重对齐训练 CAD（`~400g`），仰卧翻身与全向行走质心立即 1:1 满血恢复。 |

---

### （二）🔴 飞特总线协议、寄存器与舵机防烧雷区（7 项 —— 防烧电机、防顶死外壳、防串口抢占）

| 编号 | 隐患现象与触发后果 | 检查发现过程 | 定版根治办法 |
| :---: | :--- | :--- | :--- |
| **S-01** | **双句柄抢串口冲突**：`rustypot` 已独占打开 `/dev/ttyACM0`，若再开 `pyserial` 读电压/温度，两个句柄在 Linux 下互抢内核缓冲区导致乱码丢帧与误急停。 | 复核 Linux `tty` 串口缓冲区读取机制与 `rustypot==0.1.0` 源码（未暴露电压/温度接口）。 | 新建**统一纯 `pyserial` 高速飞特驱动 `deploy/feetech_bus.py` 作为默认后端**（保留 `--backend rustypot` 兼容）：用单条 `SyncRead (0x82)` 连续原子读取地址 **`56..63`（8 字节：位置+速度+负载+电压+温度）**，单次事务约 `4.5 ms`，彻底零冲突且免编译。 |
| **S-02** | **飞特过载保护寄存器地址颠倒陷阱 + 4 项漏设生死 EEPROM + `Protection_Current=500` 满电误杀**。 | 核实飞特 `SMS_STS` 控制表与 `8.4V` 满电孪生实测（单舵机瞬时峰值达 `3.36A > 3.25A`）：地址 `34` 是触发后降额保命力矩（`20%`），`36` 才是触发阈值（`80%`），`37` 是速度环 `P`；且若出厂 `Min_Voltage(15)=60(6.0V)` 会在 `5.18V` 起立压降时自身断电，不写 `Unloading_Condition(19)=44` 保护不生效，不写 `Return_Delay(7)=0` 浪费 `7ms`。 | 新建免 `pypot` 刷机脚本 **`deploy/configure_servo_safe.py`**：解锁 `Lock(55)=0`，精确写入 `Return_Delay(7)=0`、`Max_Temp(13)=70℃`、`Max_Voltage(14)=90 (9.0V)`、`Min_Voltage(15)=45 (4.5V)`、`Max_Torque(16-17)=1000`、`Unloading_Condition(19)=44`、`P(21)=25/D(22)=0/I(23)=0`、`Protection_Current(28-29)=600 (3.90A)`、`Homing_Offset(31)=0`、`Mode(33)=0`、`Protective_Torque(34)=20%`、`Protection_Time(35)=150 (1.5s)`、`Overload_Torque(36)=80%`，写完强制 **`Lock(55)=1`** 并全量回读验证。 |
| **S-03** | **软上电带力矩写 `P` 被静默丢弃 / 反复擦写 EEPROM** + **`--start-paused` 仍无条件锁死电机憋热**。 | 审查 `pi_run_duck.py`：`write_targets` 会自动置 `Torque_Enable=1`，此后写 `P_Coefficient(21)`（EEPROM 区）会被飞特固件忽略或磨损闪存；且 `start_paused` 未跳过上电锁力。 | **1.** `--start-paused` 启动时保持全身 **`Torque OFF` 松弛态**，点网页 `▶恢复` 才软上电。<br>**2.** 开机仅读取核对 `P/I/D`，仅当不等于 `(25,0,0)` 时才在 `Torque=0` 下修一次 EEPROM；日常软上电改写纯 **RAM 寄存器 `Torque_Limit (48-49)`** 按 `200 → 500 → 1000` (`20%→50%→100%`, `0.6s`) 平滑建力，零 EEPROM 损耗！ |
| **S-04** | **原码+符号位（`Sign-Magnitude`）误当补码解码导致反转瞬间暴跳 `-32768`** + `SyncRead` 单颗丢包拖垮 `50Hz`。 | 核对 `STS3215` 协议手册：`Present_Speed (58)` 以 **`bit 15 (0x8000)`** 为正负方向位，`Present_Load (60)` 以 **`bit 10 (0x0400)`** 为方向位；且默认长超时会在单颗丢帧时卡死控制周期。 | `feetech_bus.py` 严格按 `Sign-Magnitude` 位掩码解码速度/负载；串口 `timeout` 设为 **`6.5 ms`**，每拍发包前 `reset_input_buffer()` 清残余字节，按 `0xFF 0xFF` 帧头逐颗滑动解析（单颗偶发丢帧仅沿用上拍值，绝不阻塞其余 13 颗）。 |
| **S-05** | **软件限位 `0°` 余量、`FLIP` 航点距机械死点仅 `2.27°` 易顶壳** + **硬件限位 (`9/11`) 跨 `0/4095` 接缝锁死风险**。 | 检查 `dual_policy_core.py` 航点数组与飞特单圈限位规则（`0 <= Min < Max <= 4095`，`head_yaw` 行程 `±160°` 偏置稍大即跨零点）。 | **1.** `DualPolicyCore` 运行时软限位与 `FLIP` 航点统一向内缩进 **`2.5°~3.0° (0.045 rad)`** 防顶壳（已实测俯卧/仰卧起立与全向步态 0 退化）。<br>**2.** 标定巫师提供可选刷入 EEPROM 硬件角度限位（外扩 `3°` 保险窗），但强制校验 `[raw_min, raw_max] ⊂ [35, 4060]`，跨零接缝轴自动拒绝写硬件限位并提示重装舵盘。 |
| **S-06** | **缺少运行时真堵转、过温、`head_yaw` 过零反转 `340°` 绞线与无限翻滚熔断**（且固定 `0.45 rad / 0.8s` 判据在 `C001 6.9V` 正常仰卧翻身时实测持续 `0.98s` 会误杀掉电！）。 | 审查状态机并在 1:1 孪生中实测 `C001 (1.91 N·m)` 全工况 `q_err` 持续时间：正常费力翻身时舵机持续转动，真堵转时关节基本静止（`|qd| < 0.25 rad/s`）。 | **五重运行时熔断（零误杀）**：① **分状态+速度耦合堵转**：`WALK` 态 `|q_err|>0.45 rad 且 |qd|<0.25 rad/s` 持续 `≥0.8s`、`STANDUP/FLIP` 态 `|q_err|>0.65 rad 且 |qd|<0.25 rad/s` 持续 `≥1.2s` 立即卸力；② 任一轴温度 `≥72℃` 立即卸力；③ 单帧编码器跳变 `>0.80 rad` 立即断电防 `head_yaw` 跨缝反转绞线；④ 连续翻身起立失败满 **2 轮（或 10 秒）** 触发 `FAULT_STUCK` 卸力（直立态自动清零，不误杀 `--standup-only`）；⑤ 串口/IMU 超时立即卸力。 |
| **S-07** | **低压 `<6.3V` 无防抖误杀起立脉冲** + **站立态退出瞬断力矩导致 `400g` 大头自由落体砸地板**。 | 对照数字孪生电压波形（`7.4V` 起立瞬跌 `5.62V` 持续 `~0.15s`）与物理机器人 `Park-Before-Limp` 安全规范。 | **1. 分级防抖欠压**：电压低于 `6.4V` **持续 `≥ 1.5s`** 才触发软卸力（豁免起立短脉冲）；空闲 `< 6.8V` 网页标红并自动禁 `FLIP`。<br>**2. 阻尼蹲伏软着陆**：正常 `Ctrl+C` / `SIGTERM` / 网页点 `🫳软卸力` 且当前直立时，先用 `0.4s` 屈膝蹲低重心，再将 RAM `Torque_Limit(48)` `50%→20%→0%` 缓降趴好后断电；紧急故障则 `0ms` 瞬断。 |

---

### （三）🟠 树莓派系统、IMU 驱动、标定巫师与遥控状态机雷区（5 项）

| 编号 | 隐患现象与触发后果 | 检查发现过程 | 定版根治办法 |
| :---: | :--- | :--- | :--- |
| **I-01** | **Pi Zero 2W 硬件 I2C 与 `GY-BNO055` 时钟延展（Clock Stretching）死锁 Bug** + `busio.I2C` 写死 `/dev/i2c-1` 连不上软件 I2C。 | 核查树莓派 `BCM2710A1` I2C 控制器勘误表及 CircuitPython `busio` 源码。 | `setup_pi.sh` 自动注释 `dtparam=i2c_arm=on` 并启用 **`dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=2,i2c_gpio_scl=3,i2c_gpio_delay_us=4`**；`pi_imu.py` 优先通过 `adafruit_extended_bus.ExtendedI2C(3)` 打开软件 I2C（回退默认 I2C），并砍掉冗余 `gravity` 寄存器读取（仅读 `gyro`+`quaternion`，减 `33%` 总线负载，彻底消除回退 180° 翻转）。 |
| **I-02** | **标定巫师只标了静态重力，未校验 `gyro` / `yaw_6axis` 动态旋转正负号，也查不出「舵机装反 180° / 左右 ID 插错」**。 | 复核 `preflight_wizard.py`：装反 180° 的舵机自身编码器给 `+6°` 依然回报 `+6° > 0`，纯靠软件自检存在盲区；`yaw_6axis` 若反号会让方案 A 慢转闭环变正反馈打转。 | 升级为 **5 步全检巫师**：<br>• **Step 3b 动态符号核验**：手持做「低头→右倾→水平左转」，强制实测 `gyro_y/x/z` 与 `Δyaw_6axis` 正负号 100% 匹配；<br>• **Step 4 悬空逐轴 `+8°` 点动人工确认**：自动核验编码器 `Δq > 0` 的同时，终端清晰打印该轴唯一正确的肉眼摆向（如“左小腿向后折 / 右大腿向前摆 / 鸭嘴向左转”），人工回车确认。 |
| **I-03** | **微雪 WCH `CH343` (`cdc_acm`) 套用 FTDI udev 规则 100% 失效** + **户外 AP 热点 IP 文档前后矛盾**（`192.168.4.1` vs `10.42.0.1`）。 | 检查 `wifi_ap_switch.sh`（配置为 `192.168.4.1`）与部署指南第 91 行（误写 `10.42.0.1`）及微雪 CH343 USB VID/PID (`1a86:55d3`)。 | `setup_pi.sh` 写入同时覆盖 **WCH CH343 (`ttyACM*`) 与 FTDI (`ttyUSB*`)** 的 udev 规则（绑定固定别名 `/dev/ttyServo`、`MODE="0666"`、`ENV{ID_MM_DEVICE_IGNORE}="1"` 禁 ModemManager 抢串口）；全部文档统一 AP 地址为 **`http://192.168.4.1:8080`**。 |
| **I-04** | **Pi Zero 2W (`512MB RAM`) 装 `openai`/`pypot` 易 OOM + ONNX 默认多线程争抢 4 核 + CPU 降频与刷盘日志卡顿 + 缺 I2S 声卡配置**。 | 检查 `Open_Duck_Mini_Runtime/setup.cfg`、`DualPolicyCore` `ort.InferenceSession` 初始化参数与 Bookworm 音频栈。 | **1.** 新建精简 `deploy/requirements_pi.txt`（剔除 `openai`/`pypot`，保留 `onnxruntime`、`numpy`、`pyserial`、`adafruit-circuitpython-bno055/bno08x`、`adafruit-extended-bus`、`pygame`）；<br>**2.** ONNX 显式锁单线程 `intra_op_num_threads=1, inter_op_num_threads=1`；<br>**3.** `setup_pi.sh` 锁 CPU `performance` 满频 1GHz + 配 `MAX98357A` I2S overlay 与 `/etc/asound.conf` `dmix` 软混音；主循环禁常规帧 `print`。 |
| **I-05** | **网页遥控 4 处安全漏洞**：① `E-STOP` 暂停搬动后点恢复不重置缓冲导致猛甩；② 缺 `SIGTERM` 信号卸力；③ 手机锁屏/断网无看门狗导致幽灵摇杆一直走；④ 真机默认速度 `75%` 偏快且默认只响手机不响板载喇叭。 | 逐行走查 `pi_run_duck.py`、`web_controller.py` 与 `web_teleop.html`。 | **1.** `E-STOP` 恢复时无论是否带力矩，一律重读 `q_now` + `pg` 重置 `core._init_core_buffers()`；<br>**2.** 注册 `SIGTERM`/`SIGINT`/`atexit` 安全停机；<br>**3.** 前后端加 **`0.45s` 遥控心跳看门狗（Deadman Watchdog）**，锁屏/断网自动归零速度站稳；<br>**4.** 真机模式 (`!preview_mode`) 网页默认启用 **`🛡️25% 首飞挡`** 与 **`both` 双端发声**（板载音量限幅 `0.75` 防拉偏 5V）。 |

---

### （四）🟡 采购与 3D 打印清单漏件及计数纠偏（4 项）

| 编号 | 原清单问题 | 核查结果 | 修正内容 |
| :---: | :--- | :--- | :--- |
| **B-01** | **漏列多项必用连接件 + 舵机口 `5264-3P` 误混写 `PH2.0-3P` + 缺分电板/散热片/长软跨颈线** | `PH2.0-3P`(2.0mm) 插不进 STS3215 (`5264-3P` 2.54mm)；16AWG 难直接压进 5264 端子；Pi 在头、微雪板/IMU 在躯干需 25~30cm 软线过脖颈；头壳内锁频 1GHz 需散热片；MAX98357A 3W 峰值需直接从 5V 稳压电容端取电。 | 采购单补齐并修正：① **迷你 4 路分电板 PDB (30×30mm, ≥60A)** + 双 `1000μF 16V` 电容；② 飞特 **`5264-3P` (`2.54mm`, 严禁买 `PH2.0`) `20AWG` 硅胶线**；③ **`25~30cm` 特软硅胶/FPC 弯头 Micro-USB OTG → USB-C 数据线** + `30cm` 软硅胶杜邦线；④ `M2.5` 螺丝/尼龙柱 + `14×14×5mm` Pi 铝散热片 + `5g` 背胶头壳配重块；⑤ `MAX98357A` 独立接 5V 稳压输出端。 |
| **B-02** | **3D 打印总件数写错（误写“34 件 PLA + 2 只 TPU”）** | 逐项累加第 3 节 27 种核心必打 STL：脚部 6 PLA + 2 TPU、腿部 20 PLA、躯干 7 PLA、头颈 7 PLA = **`40 件 PLA + 2 件 TPU = 42 件`**（按 34 件发代打会少 6 个腿脚零件！）。 | MD 与 Excel 全部精确修正为 **`40 件 PLA (15%填充) + 2 件 TPU (40%填充) = 核心必打 42 件`**。 |
| **B-03** | **推荐装喇叭但喇叭打印支架被归入“二期可不打”** | 装 `28mm` 腔体喇叭需要 `speaker_interface.stl` 与 `speaker_stand.stl`。 | 将 `speaker_interface.stl` ×1 与 `speaker_stand.stl` ×1 提至推荐套装必打项（含喇叭版合计 **29 种 STL / 44 件打印件**）。 |
| **B-04** | **Excel 表格序号 17 与 19 重复计入 `MAX98357A` 喇叭** | 核对 `OpenDuckMini_v2_硬件采购与打印清单.xlsx` 第 19 行与第 21 行，第 21 行二期扩展包内仍残留 `MAX98357A+喇叭` 描述。 | 第 19 行独立为 `MAX98357A + 28mm 4Ω 3W 腔体喇叭`，第 21 行纯净保留为 `SG90 天线舵机×2 + LED 眼灯 + Pi Zero CSI 相机` 二期可选外观包，预算汇总公式零重叠。 |

---

### （五）🔴 终审新增补查雷区（7 项 —— 汇总至 27 项全链路闭环）

| 编号 | 新增隐患 | 核查证据 | 已落盘根治方案 |
| :---: | :--- | :--- | :--- |
| **X-01** | **IMU 安装舱位指南写反**：原指南第 77 行误写把 `BNO055` 装进头部，但训练 XML (`open_duck_mini_v2_standup.xml`) 与 CAD 在**躯干 (`trunk_assembly`)**，装头里一转头策略立刻误判翻车。 | 核对 `open_duck_mini_v2_standup.xml` L67-L90 与 `全流程指南.md` L77。 | 全文档明确 **IMU 与微雪板装躯干、Pi 与喇叭装头部**，跨颈 3 束线改用 `25~30cm` 特软线并留 `±160°` 松弛环。 |
| **X-02** | **`STS3215-C044` 选型误标**：`C044` 实为 `7.4V 1:191` 高速轻载款，扭矩弱于原版 `C001 (1:345)`。 | 查证飞特官方子型号参数表 + 1:1 孪生验证 `C001 (1.91 N·m)` 全通过。 | 全文档与 Excel 唯一锁死 **`STS3215-C001`**，明令禁买 `C018/C047` 且勿错买 `C044`。 |
| **X-03** | **`5264-3P` 误混写 `PH2.0-3P` + 16AWG 压接困难**。 | 核实飞特与微雪端口均为 Molex `5264-3P (2.54mm)`。 | 剔除 `PH2.0` 误称，新增 **Mini 4 路 PDB + `20AWG 5264-3P` 硅胶线**，焊点牢固零压降。 |
| **X-04** | **`Pi Zero 2W` 密闭头壳散热 + `MAX98357A` 抢 Pin 2 5V + `GY-BNO085` 选型优先**。 | 锁频 1GHz 易热降频；3W 喇叭峰值近 1A 易拉偏 Pi 供电；`GY-BNO055` 紫板偶见 `0x29` 地址。 | 清单增配 `14×14×5mm` 散热片 + 优先选 `Pi Zero 2WH`；`MAX98357A` 独立接 5V 电容端；新购首推 `GY-BNO085`，`pi_imu.py` 自动扫 `0x4A/0x4B/0x28/0x29`。 |
| **X-05** | **固定 `0.45 rad/0.8s` 堵转阈值误杀 `C001 6.9V` 正常仰卧起立 + `Protection_Current=500` 满电误杀 + 4 项漏设 EEPROM**。 | 孪生实测 `C001 6.9V` 仰卧 `>0.45 rad` 持续 `0.98s`；`8.4V` 单轴峰值 `3.36A`。 | 堵转改为分状态+`|qd|<0.25` 静止耦合判据；`configure_servo_safe.py` 补全 `Return_Delay(7)=0`、`Max/Min_V(14/15)=90/45`、`Unloading(19)=44`、`ProtCurr(28)=600`。 |
| **X-06** | **仓库存在两份 `web_controller.py / web_teleop.html`**，`pi_run_duck.py` 加载的是 `Open_Duck_Mini_Runtime/.../` 而非根目录 `web_teleop/`。 | `Get-FileHash` 与 `pi_run_duck.py` 导入路径核对。 | 两份完全同步更新（真机默认 `25%` 首飞挡 + 双端外放 + 温度/故障 HUD + `pagehide` 锁屏归零）。 |
| **X-07** | **`wifi_ap_switch.sh ap` 依赖 `dnsmasq-base` + Excel 汇总公式漏算 `必买(关键避坑)` 与 `强烈推荐`**。 | 审查 `wifi_ap_switch.sh` 与 Excel 公式 `SUMIF`。 | `setup_pi.sh` 自动安装 `dnsmasq-base`；Excel 公式全面改为通配符 `SUMIF(..., "必买*")` / `"强烈推荐*"` 零漏算。 |

---

### （六）🔴 第四轮「新手从零开箱 + 红队实测」新增补查雷区（13 项 —— 累计 40 项全链路闭环）

| 编号 | 级别 | 实测抓出的真机致命/高危隐患 | 证据（源码行 / 官方手册 / 物理仿真） | 已落盘根治方案 |
| :---: | :---: | :--- | :--- | :--- |
| **R-01** | 🔴 | **微雪板仅 2 个 5264 口、USB 为跳线帽 `B` 非拨码、5264-3P 左右口诀与 CN5 原理图相反** | Waveshare 官方 Wiki & 原理图 `CN5` (`Pin1=DATA, Pin2=VCC, Pin3=GND`)。 | 文档改为以 PCB 丝印 + 万用表通断档实测为唯一准绳；明确跳线帽插 `B` 与头颈 DATA 挂接/并线方案。 |
| **R-02** | 🟠 | **点焊 2S1P VTC6 电池尺寸上限 `≤68×37×20mm` 过小买不到** | CAD 实测 `holder.stl = 76.0×41.0×20.0 mm`；两节 18650+BMS 实物 `70~75×38×21 mm`。 | 清单/Excel/指南放宽并对齐为 **`≤75×40×21 mm`**。 |
| **R-03** | 🟠 | **国产 `GY-BNO085/055` 紫板 `PS0/PS1` 焊盘与 LDO 压降排错盲区** | GY 模块手册：`PS0/PS1` 非 `0/0` 切 UART/SPI；部分 LDO 接 `3.3V→VIN` 压降过低。 | 清单/指南补全确认 `PS0/PS1` 悬空拉低与万用表测 `3VO ≥ 3.0V` 排错步骤。 |
| **R-04** | 🔴 | **`head_yaw` 跨 `0/4095` 接缝时 Guard 2 失明，触发 `359.5°` 暴力反转绞断跨颈线** | 数值复现：`offset=+0.40 rad` 碰过 `4092→5` 后 `% 2π` 解包令 `|dq|=0.019 rad` 躲过 Guard 2，下发 `4095` 反转 `359.5°`。 | ① Guard 2 增加原生 12-bit `|Δraw_pos| > 700` ticks 瞬断保护；② `write_targets` 强制裁剪 `[35, 4060]`；③ 巫师对 `head_yaw` 施 `±14°` 强制禁飞预警。 |
| **R-05** | 🟠 | **单颗舵机丢帧时 `sync_read` 连续两次阻塞 `6.5ms`，总耗时 `13ms` 挤爆 `20ms` 拍周期** | `feetech_bus.py` 固定串口 `timeout=6.5ms` 与 `deadline=9.38ms` 叠加。 | `_read_exact_packets()` 按剩余 deadline 动态限幅 `min(rem, 2ms)`，最坏阻塞锁死在 `≤9.5ms`。 |
| **R-06** | 🔴 | **`soft_land_and_limp()` 硬编码蹲伏角实测把鸭子往后掀翻，头部砸地速度反增 `+59%`** | MuJoCo 物理实测：直接断电 `|vz|=0.432 m/s`；旧版蹲伏把机身掰成 `-16.8°` 后仰砸头 `|vz|=0.686 m/s`。 | 经 MuJoCo 寻优改为平衡前蹲 + 低头收颌 + RAM 力矩缓降 (`450→250→120→50→0`)，实测稳健前倾轻落。 |
| **R-07** | 🔴 | **按大红 `E-STOP` 后仍保持 `100% Torque ON` 且跳过全部 5 重防烧护盾** | `pi_run_duck.py` 暂停分支跳出保护循环，卡死时拍 E-STOP 电机满力矩死憋。 | 大红 `E-STOP` 改为直立软着陆卸力 / 倾斜 `0ms` 瞬断 `Torque OFF`；暂停态若仍带力亦持续执行过温保护；恢复软上电捕获总线异常不崩进程。 |
| **R-08** | 🔴 | **首推的 `BNO085/BNO08X` 未传 `report_interval` 默认仅跑 `20 Hz`** | `adafruit-circuitpython-bno08x` 默认 `50000 us (20 Hz)`，慢于 50Hz 策略 2.5 倍。 | `pi_imu.py` 显式传 `report_interval=10000` (`100 Hz`)；`preflight_wizard.py` 新增实测 IMU 刷新率 `≥45 Hz` 验收。 |
| **R-09** | 🔴 | **Bookworm `vc4-kms-v3d` HDMI 占 `card 0` 令 `hw:0,0` 喇叭 100% 静音；`config.txt` 漏 `[all]`** | Bookworm 官方文档与 `setup_pi.sh` 审查。 | `setup_pi.sh` 自动加 `vc4-kms-v3d,noaudio`、`[all]` 节头与按声卡名 **`sndrpihifiberry`** 绑定 `/etc/asound.conf`。 |
| **R-10** | 🔴 | **孤立 venv + `pip install pygame` 在 512MB Pi Zero 2W 上易编译失败/OOM + NumPy 2 ABI 风险** | `setup_pi.sh` 与 `requirements_pi.txt` 审查。 | 改 `--system-site-packages` + `python3-rpi-lgpio` + `--no-cache-dir` + 锁 `numpy<2.0`；移除 `pygame`，`pi_run_duck.py` 改用原生零依赖 `aplay` + PCM 音量限幅 `0.75`。 |
| **R-11** | 🟠 | **SSH 执行 `wifi_ap_switch.sh ap` 时断网发 `SIGHUP` 杀脚本，热点卡死 `10.42.0.1`** | `nmcli device wifi hotspot` 立即断网导致后续 `modify 192.168.4.1` 未执行；缺 `band bg`。 | `trap '' HUP` + `nmcli connection add` 一次性预配 `mode ap` / `band bg` / `192.168.4.1/24` 后原子 `up`。 |
| **R-12** | 🟠 | **手机横屏隐藏故障原因且 `LIMP` 状态徽章是死代码** | `web_teleop.html` 横屏隐藏 `.pad-footer-badge` 且 `msg.paused` 覆盖了 `LIMP`。 | 新增横竖屏全可见顶部红色 `#faultBanner` 告警条，`torque_on===false` 明确显示 `LIMP · 已卸力`。 |
| **R-13** | 🔴 | **干净 `git clone` 后按指南开热点报 `No such file`，且缺 44 个打印 STL 与装配图指引** | `.gitignore` 排除 `Open_Duck_Mini/` 与 `Open_Duck_Mini_Runtime/`。 | 热点命令统一为 `deploy/wifi_ap_switch.sh ap`；清单与指南写明 `git clone https://github.com/apirrone/Open_Duck_Mini.git` 获取打印 STL 与图文。 |

---

### （七）🔴 第五轮「买件与上电前最后 5 项生死兜底」（累计 45 项全链路闭环）

| 编号 | 级别 | 致命隐患 | 已落盘根治方案 |
| :---: | :---: | :--- | :--- |
| **F-01** | 🔴 烧板 | **采购单误列淘宝常见纯升压板 `XL6019`（接 8.4V 直灌 8V 秒烧 Pi）与仅 2A 的 `TPS63070 / S18V20F5`** | 清单/Excel/指南全部删除这三个型号，锁定 **固定输出 `5.0V / 3A~5A` 四开关同步自动升降压模块**，并强制上电前接 8.4V 用万用表实测空载 `5.00V ± 0.15V`。 |
| **F-02** | 🔴 绞线 | **断电前鸭头拧在极限位时，软上电经 `q_now + offsets` 换算可能跨 `0/4095` 接缝反向狂甩 350°** | `feetech_bus.py` `bumpless_turn_on()` 与 `preflight_wizard.py` Step 4 均改为直接锁定舵机读回的原始 12-bit 刻度 `st0.raw_pos`，杜绝换算回绕。 |
| **F-03** | 🔴 烧机 | **策略偶发输出 `NaN/Inf` 时 `write_targets()` 吞错且 `prev_target=NaN` 令堵转保护永久失效** | `pi_run_duck.py` 下发前强制 `np.all(np.isfinite(tgt))` 检查 + 校验 `write_targets()` 返回值（`feetech_bus.py` 同步拦截非有限值），命中 `0ms` 瞬断卸力。 |
| **F-04** | 🔴 连锁过载 | **已读取 `st_bus.errors` 硬件报警位但未判定，单颗舵机触发保护软掉后其余 13 颗仍 100% 硬顶** | `pi_run_duck.py` Guard 0（含暂停带力态）实时检查 `valid_mask & (errors != 0)`，解码过温/过流/过载等位并立刻全轴 `0ms` 卸力。 |
| **F-05** | 🟠 甩腿/卡顿 | **`--standup-only` 首飞模式未自动禁用仰卧 `FLIP` 甩腿；缺少主循环单拍卡顿超时保护** | `--standup-only` 启动及网页开启时自动设 `allow_flip=False`；新增单拍耗时/间隔 `>100ms` 连续 3 拍 `0ms` 卸力看门狗。 |

---

### （八）🔴 第六轮「独立第三方安全审查与复审加固」（离线代码与故障注入已验证，真机须按 A→D 分级上电实测）

| 编号 | 级别 | 审查发现与实证 | 已落盘根治方案 |
| :---: | :---: | :--- | :--- |
| **K-01** | 🔴 阻断 | **1~2 颗舵机永久掉线可绕过 `min_valid=12` 总线超时，陈旧 `q/qd/temp` 污染过温/跳变/堵转保护** | `feetech_bus.py` 维护 14 轴独立 `missing_ticks` 且仅以 `valid_mask` 新鲜轴计算极值；`pi_run_duck.py` 新增 Guard -1（腿轴缺帧 `≥8` 拍 / 头颈轴 `≥15` 拍即 `0ms` 卸力），缺帧轴绝不衰减 `stall_ticks`；暂停恢复及 `soft_land_and_limp()` 均强求 `14/14`（缺帧直接 `0ms limp`）。 |
| **K-02** | 🔴 阻断 | **未读 `Phase(18) BIT2`，若实物为粗速度单位 (`0.732 RPM`) 速度会被缩小 50 倍** | `UnifiedFeetechBus.detect_speed_unit_from_phase()` 在 `Torque=0` 只读 14 轴 `addr 18` 自动适配 `1.0x / 50.0x` 比例并拒绝混批固件；`configure_servo_safe.py` 新增 `--dump-all` 纯只读快照导出（含 `Phase`、`Overcurrent_Time 38`、`Present_Current 69`）。 |
| **K-03** | 🟠 保护参数 | **`Protection_Current=600` 超 STS 官方表建议上限 `500`；软件过温 `72℃` 高于硬件 `70℃`；漏编码器卸载位；`addr 7` 在现行 STS 表为 Reserved** | `configure_servo_safe.py` 默认改为 `protect_current=500 (3.25A)`、`unloading_mask=46`（补 Bit1 编码器故障；刻意未开 Bit0 欠压硬切防瞬跌单腿软掉，且 `addr 38` 只读未覆写，两者均须在实物台架核验）、`min_v=50 (5.0V)`、默认只读不写 `addr 7` 并新增 `--keep-limits`；`pi_run_duck.py` 软件过温熔断下调至 **`65℃`**（留 5℃ 正向裕量）。 |
| **K-04** | 🟠 后端防护 | **`rustypot` 后备分支缺少电压/温度/报警/RAM 限力矩与跨缝夹紧** | `pi_run_duck.py` 默认硬拒 `--backend rustypot`（须显式传 `--allow-unsafe-rustypot` 才放行）。 |
| **K-05** | 🟠 状态锁 | **`--standup-only` 首飞模式下网页 `toggle_flip` 仍可重新打开仰卧 FLIP** | `pi_run_duck.py` 在 `standup_only=True` 时硬锁拒绝网页 `toggle_flip` 开启请求。 |
| **K-06** | 🔴 急停/租约 | **复审 F-01 & F-02：非 owner 发 `A`/二次 `estop` 可恢复运行；真机 `mini_bdx_runtime.buttons` 启动 200ms 死区吞掉首次急停** | 彻底拆分 **`estop`（全员零延迟幂等只停不启，绕开 `Buttons` 200ms 防抖）** 与 **`resume`（仅当前控制者鉴权恢复）**；租约豁免名单移除 `A`；`WebController.__init__` 同步清除所有 `buttons.*.last_pressed_time=0.0`；前端横屏按钮分态发 `estop`/`resume`，竖屏急停钮与空格永远只发 `estop`；`wifi_ap_switch.sh` 提醒自定义强密码。 |
| **K-07** | 🟡 流程与回归 | **装机指南需固化分级上电与故障注入回归测试** | 装机指南接入 A/B/C/D 四级分级上电清单；常驻测试 [tools/test_safety_fault_injection.py](tools/test_safety_fault_injection.py) 覆盖双膝掉线、`Phase BIT2`、只读快照、非 owner 拒恢复、连拍 `estop` 幂等、真机启动 0.01s 零死区急停与缺帧软着陆退化 `limp`。 |

---

## 三、整改落盘文件清单（已全部完成并同步归档）

1. **硬件驱动与防烧控制层**：[deploy/feetech_bus.py](deploy/feetech_bus.py)、[deploy/configure_servo_safe.py](deploy/configure_servo_safe.py)、[deploy/dual_policy_core.py](deploy/dual_policy_core.py)、[deploy/pi_run_duck.py](deploy/pi_run_duck.py)
2. **IMU、5 步标定巫师、树莓派环境与双份网页安全层**：[deploy/pi_imu.py](deploy/pi_imu.py)、[deploy/preflight_wizard.py](deploy/preflight_wizard.py)、[deploy/setup_pi.sh](deploy/setup_pi.sh)、[deploy/requirements_pi.txt](deploy/requirements_pi.txt)、[Open_Duck_Mini_Runtime/.../web_controller.py](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_controller.py)、[Open_Duck_Mini_Runtime/.../web_teleop.html](Open_Duck_Mini_Runtime/mini_bdx_runtime/mini_bdx_runtime/web_teleop.html)、[web_teleop/web_controller.py](web_teleop/web_controller.py)、[web_teleop/web_teleop.html](web_teleop/web_teleop.html)
3. **采购表、Excel 与装机指南**：[OpenDuckMini_v2_完整硬件采购与打印清单.md](OpenDuckMini_v2_完整硬件采购与打印清单.md)、[OpenDuckMini_v2_硬件采购与打印清单.xlsx](OpenDuckMini_v2_硬件采购与打印清单.xlsx)、[OpenDuckMini_v2_从零装机到双策略上机全流程指南.md](OpenDuckMini_v2_从零装机到双策略上机全流程指南.md)、[真机部署指南_v12d起立与行走切换.md](真机部署指南_v12d起立与行走切换.md)
