# Open Duck Mini V2 完整硬件采购与 3D 打印清单（含价格、渠道与实测避坑）

> 对应已通过 1:1 硬件数字孪生验证策略：[policy_openduck_v12d_l4.onnx](file:///e:/duck-lab/policy_openduck_v12d_l4.onnx)（51D 俯卧起立 + 路线 A 仰卧翻身）+ [policy_openduck_walk_omni_v11_s18_model_7600.onnx](file:///e:/duck-lab/policy_openduck_walk_omni_v11_s18_model_7600.onnx)（51D 全向高抬腿行走）+ [pi_run_duck.py](file:///e:/duck-lab/deploy/pi_run_duck.py)（手机网页双摇杆无线遥控 + 魔性音效）  
> 同款可编辑 Excel 表格：[OpenDuckMini_v2_硬件采购与打印清单.xlsx](file:///e:/duck-lab/OpenDuckMini_v2_硬件采购与打印清单.xlsx)

---

## 一、预算速览（国内电商参考估价）

| 配置方案 | 预计总价（RMB） | 说明 |
| :--- | :--- | :--- |
| **黄金高性价比推荐套装（手机直控+魔性音效版）** | **¥1,780 ~ ¥2,380** | **1:1 数字孪生满贯通过**：14 路 STS3215(1:345)、Pi Zero 2W、微雪驱动板、GY-BNO055、2S 索尼 VTC6 + 30A BMS + **5V 自动升降压**、MAX98357A 喇叭、全套 PLA+TPU 打印件（手机网页直控免买手柄，51D 纯本体免装脚底微动开关） |
| **极简核心必买版**（不含喇叭音效） | **¥1,760 ~ ¥2,350** | 去掉 MAX98357A + 腔体喇叭（手机端网页仍可独立发声） |
| **全套满配**（含天线眼灯相机 + 实体手柄 + 装机工具） | **¥2,150 ~ ¥3,200** | 完全体（含二期表情件、摄像头、备用手柄及电烙铁热熔工具） |

---

## 二、硬件采购明细表（含规格、参考单价、推荐渠道与避坑）

| 序号 | 类别 | 器件名称 | 规格型号 / 关键参数 | 必买等级 | 数量 | 参考单价 (¥) | 小计 (¥) | 推荐国内采购渠道与搜索关键词 | 实测避坑与装机注意事项 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | 核心执行器 | **Feetech STS3215 串口总线舵机** | `7.4V` / **`1:345` 减速比 30kg·cm 铜齿版**（堵转 `3.23 N·m`，固件统一设 `P=25, D=0`） | **必买** | 14 | 85~120 | 1,190~1,680 | **淘宝/天猫**：飞特官方旗舰店 / 机器人配件店<br>搜：`飞特 STS3215 舵机 7.4V 30kg` | 腿 10 个 + 头颈 4 个；**认准 7.4V 1:345 款（勿买 12V 款）**；装机前逐颗设好 ID，上机由 `pi_run_duck.py` 自动锁定 `P=25` |
| 2 | 主控与驱动 | **树莓派 Raspberry Pi Zero 2W** | 带 Wi-Fi/蓝牙（建议买已焊好 40pin 排针版） | **必买** | 1 | 115~180 | 115~180 | **淘宝/京东**：微雪电子、亚博智能、树莓派授权代理店 | 唯一严丝合缝塞进头壳的官方尺寸；自带 Wi-Fi 直开手机遥控驾驶舱与户外 AP 热点 |
| 3 | 主控与驱动 | **MicroSD 卡（TF 卡）** | 32GB Class10 / A1（闪迪/三星） | **必买** | 1 | 30~45 | 30~45 | **京东自营 / 天猫旗舰店**<br>搜：`闪迪 32G TF卡 A1` | 装 Raspberry Pi OS Lite (64-bit) + ONNX Runtime |
| 4 | 主控与驱动 | **串口总线舵机驱动/转接板** | **微雪 `Bus Servo Adapter (A)`**（或飞特 `FE-URT-1`） | **必买** | 1 | 38~58 | 38~58 | **淘宝**：微雪电子官方店 / 飞特官方店<br>搜：`微雪 串口总线舵机驱动板` | CH343 USB 转 `1 Mbps` 半双工串口并接外部 `7.4V` 总线电源（配 `latency_timer=1`） |
| 5 | 传感与开关 | **BNO055 / BNO085 姿态 IMU 模块** | 首选 **`GY-BNO055`**（备选 `GY-BNO08X/085`） | **必买** | 1 | 65~110 | 65~110 | **淘宝/优信电子/嘉立创**<br>搜：`GY-BNO055` 或 `GY-BNO085` | **严禁用 MPU6050 替代**；`pi_imu.py` 自动识别双芯片并强制开纯六轴抗磁模式，`VIN` 接树莓派 `3.3V` |
| 6 | 传感与开关 | **脚底微动触地开关** | `SS-10` 微动开关 | **可选(51D免装)** | 4 | 2.5~3 | 0~12 | **淘宝电子元件店**<br>搜：`SS-10 微动开关` | **当前 51 维 `v12d_l4 + omni_v11_s18` 纯靠本体正运动学，无需安装脚底开关**（省去最易断的踝部飞线！） |
| 7 | 电源与供电 | **高倍率 18650 动力电芯** | **首选 `索尼/村田 VTC6` (3000mAh 30A)** / 三星 30Q | **必买** | 2 | 25~35 | 50~70 | **淘宝/京东动力电池专营店**<br>搜：`索尼 VTC6 18650 动力电池` | **严禁用拆机或普通容量电芯**；装入电池盒前万用表实测两节压差 `< 0.05 V` |
| 8 | 电源与供电 | **2S 18650 串联电池盒** | 带 `18AWG` 粗硅胶引线（`7.4V` 输出） | **必买** | 1 | 8~15 | 8~15 | **淘宝电子辅料店**<br>搜：`2节 18650 电池盒 粗线` | 选镀金/厚铜接触弹片扎实款，降低回路内阻（控制整包内阻 `~65 mΩ`） |
| 9 | 电源与供电 | **2S 锂电池保护板（BMS）** | ⚠️ **`30A 持续（≥60A 瞬时脉冲）` 带均衡 2S 保护板** | **必买** | 1 | 15~28 | 15~28 | **淘宝电池保护板专营店**<br>搜：`2S 7.4V 30A 均衡保护板` | 1:1 孪生实测仰卧翻身起立 `20ms` 电流达 `27.4A`、`2ms` 尖峰 `30.0A`，**绝不可用 6A/10A 小保护板** |
| 10 | 电源与供电 | **5V 宽压自动升降压稳压模块** | ⚠️ **`Buck-Boost 5V / 3A~5A`（宽输入 `3.0V~15V` -> 恒定 `5.0V`）+ `1000μF 16V` 电容** | **必买(关键避坑)** | 1 | 18~35 | 18~35 | **淘宝电子模块店**<br>搜：`TPS63070 5V` / `自动升降压 5V 3A` / `S18V20F5` | **🔥 孪生实测抓出大坑**：`6.9V` 低电起立瞬间母线会压降到 **`5.18V`**！普通纯降压 `5V UBEC`（最低需 `5.5V`）会瞬间掉压导致树莓派重启，**必须用自动升降压模块**！ |
| 11 | 电源与供电 | **2S 平衡充电器 / USB-C 充电模块** | 支持 `2S (8.4V)` 平衡充（如 B3 / B6 / USB-C 2S） | **必买** | 1 | 25~45 | 25~45 | **淘宝航模店 / 电子DIY店**<br>搜：`2S 锂电池 平衡充电器` | 串联电芯必须用平衡充 |
| 12 | 电源与供电 | **开关 + XT30 + DC 座套装** | `15A+` 总开关×1 + XT30 公母×4 + DC5.5×2.1×2 | **必买** | 1 | 25~35 | 25~35 | **淘宝航模辅料店**<br>搜：`XT30 插头 带线`、`大电流船型开关` | XT30 接总线大电流供电 |
| 13 | 结构与打印 | **3D 打印外壳全套** | PLA 主体（34件, 15%填充）+ **TPU 脚底（2只, 40%填充）** | **必买** | 1 | 60~280 | 60~280 | 自打耗材仅约 ¥60；代打搜 **淘宝/闲鱼 `PLA TPU 3D打印 定制`** | ⚠️ `foot_bottom_tpu.stl` **必须用 TPU** 打印防滑，不能用 PLA |
| 14 | 结构与紧固 | **608ZZ 深沟球轴承** | `8 × 22 × 7 mm` | **必买** | 3 | 3~5 | 9~15 | **淘宝五金轴承店**<br>搜：`608ZZ 轴承` | 髋部×2 + 头部×1 |
| 15 | 结构与紧固 | **M3 热熔铜螺母 + M3 螺丝套装** | `M3×4×5` 热熔铜螺母约 100 粒 + `M3×6/8/10/12` 套装 | **必买** | 1 | 30~45 | 30~45 | **淘宝紧固件店**<br>搜：`M3 热熔螺母`、`M3 内六角螺丝套装` | 嵌入所有 PLA 螺母孔位 |
| 16 | 结构与紧固 | **乐泰 243 蓝色防松胶 + 硅胶线套管** | 乐泰 243(10ml) + 18AWG 硅胶线 + 6mm 缠绕管 | **必买** | 1 | 40~55 | 40~55 | **京东/淘宝五金店**<br>搜：`乐泰243`、`特软硅胶线 18AWG` | ⚠️ 仅涂金属对金属螺纹；**塑料与自攻丝禁用** |
| 17 | 音效外放 | **`MAX98357A` I2S 功放 + 腔体喇叭** | `MAX98357A` 模块 + `28mm 4Ω 3W` 腔体小喇叭 | **强烈推荐** | 1 | 15~25 | 15~25 | **淘宝**：优信电子 / 微雪电子<br>搜：`MAX98357A I2S`、`28mm 4欧3瓦 腔体喇叭` | 数字 I2S 直连树莓派无电流底噪，机身直接外放 14 条魔性鸭叫与摔倒/起身联动音效 |
| 18 | 遥控与交互 | **Xbox 蓝牙无线手柄** | 蓝牙版 | 可选(手机已替代) | 1 | 0~280 | 0 | 手机浏览器连 `http://<鸭子IP>:8080` 直接双摇杆控制（自带 25% 首飞挡与软卸力安全舱），无需专门买手柄 | 家里有现成手柄可留作备用 |
| 19 | 可选表情件 | **SG90 9g 舵机 + 眼灯 + CSI 相机** | 9g 小舵机×2（天线）+ LED 眼灯 + Pi Zero CSI 相机 | 可选(二期) | 1 | 90~160 | 90~160 | **淘宝**：微雪电子 / 优信电子 | 第一版跑稳起立与全向行走后再按需加装 |
| 20 | 装机工具 | **基础焊接热压工具包** | 恒温电烙铁 + **M3 热熔螺母压头** + 螺丝刀 + 剥线钳 + 万用表 | 工具(已有可省) | 1 | 90~150 | 90~150 | **淘宝五金工具店** 搜：`热熔螺母压头 M3` | 热熔压头几块钱，比直接用烙铁尖好埋十倍 |

---

## 三、3D 打印 STL 零件核对清单（[Open_Duck_Mini/print](file:///e:/duck-lab/Open_Duck_Mini/print)）

- **第一版必打（27 种 STL，合计 42 个打印件）**：
  - **脚部（8 件）**：`foot_bottom_tpu.stl` **×2（TPU，40%填充，防滑核心）**、`foot_bottom_pla.stl` ×2、`foot_side.stl` ×2、`foot_top.stl` ×2
  - **腿部（20 件）**：`knee_to_ankle_left_sheet.stl` ×4、`knee_to_ankle_right_sheet.stl` ×4、`leg_spacer.stl` ×4、`roll_motor_bottom.stl` ×2、`roll_motor_top.stl` ×2、`left_cache.stl` ×1、`right_cache.stl` ×1、`left_roll_to_pitch.stl` ×1、`right_roll_to_pitch.stl` ×1
  - **躯干（7 件）**：`trunk_bottom.stl` ×1、`trunk_top.stl` ×1、`body_front.stl` ×1、`body_middle_bottom.stl` ×1、`body_middle_top.stl` ×1、`body_back.stl` ×1、`battery_pack_lid.stl` ×1
  - **头颈（7 件，PLA 15% 填充）**：`neck_left_sheet.stl` ×1、`neck_right_sheet.stl` ×1、`head_pitch_to_yaw.stl` ×1、`head_yaw_to_roll.stl` ×1、`head_roll_mount.stl` ×1、`head_bot_sheet.stl` ×1、`head.stl` ×1
- **二期可选表情件（9 种 STL，第一版可先不打）**：`left_antenna_holder.stl`、`right_antenna_holder.stl`、`left_eye.stl`、`right_eye.stl`、`bulb.stl`、`flash_light_module.stl`、`flash_reflector_interface.stl`、`speaker_interface.stl`、`speaker_stand.stl`

---

## 四、舵机 ID 与树莓派接线速查

- **STS3215 ID（[configure_motors.md](file:///e:/duck-lab/Open_Duck_Mini/docs/configure_motors.md)）**：
  - 左腿：`20=left_hip_yaw`, `21=left_hip_roll`, `22=left_hip_pitch`, `23=left_knee`, `24=left_ankle`
  - 右腿：`10=right_hip_yaw`, `11=right_hip_roll`, `12=right_hip_pitch`, `13=right_knee`, `14=right_ankle`
  - 头颈：`30=neck_pitch`, `31=head_pitch`, `32=head_yaw`, `33=head_roll`
- **树莓派 GPIO 核心接线（[assembly_guide.md](file:///e:/duck-lab/Open_Duck_Mini/docs/assembly_guide.md)）**：
  - `BNO055`：`VIN → Pin 1 (3.3V)`、`GND → Pin 9`、`SDA → Pin 3 (GPIO 2)`、`SCL → Pin 5 (GPIO 3)`
  - `脚底开关`：`Left → Pin 15 (GPIO 22)`、`Right → Pin 13 (GPIO 27)`、`GND → Pin 9`
- **图纸直达**：[open_duck_mini_v2_wiring_diagram.png](file:///e:/duck-lab/Open_Duck_Mini/docs/open_duck_mini_v2_wiring_diagram.png) | [wiring.png](file:///e:/duck-lab/Open_Duck_Mini/docs/wiring.png)
