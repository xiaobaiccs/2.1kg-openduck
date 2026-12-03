# Open Duck Mini V2 完整硬件采购与 3D 打印清单（含价格、渠道与实测避坑）

> 对应已验证策略：[policy_openduck_v12d_l4.onnx](file:///e:/duck-lab/policy_openduck_v12d_l4.onnx)（51D 起立）+ [policy_23347200.onnx](file:///e:/duck-lab/policy_23347200.onnx)（101D 行走）  
> 同款可编辑 Excel 表格：[OpenDuckMini_v2_硬件采购与打印清单.xlsx](file:///e:/duck-lab/OpenDuckMini_v2_硬件采购与打印清单.xlsx)

---

## 一、预算速览（国内电商参考估价）

| 配置方案 | 预计总价（RMB） | 说明 |
| :--- | :--- | :--- |
| **第一版核心必买**（能走 + 能摔倒自动起立） | **¥1,807 ~ ¥2,850** | 含 14 路 STS3215、Pi Zero 2W、驱动板、BNO055、2S 电源与全套打印件（不含可选表情与工具） |
| **核心必买 + Xbox 蓝牙手柄** | **¥2,007 ~ ¥3,170** | 推荐配置，方便真机联调遥控和急停 |
| **全套满配**（含表情件 + 手柄 + 常用工具） | **¥2,213 ~ ¥3,524** | 完全体（含眼灯/喇叭/摄像头/天线/电烙铁热熔工具） |

---

## 二、硬件采购明细表（含规格、参考单价、推荐渠道与避坑）

| 序号 | 类别 | 器件名称 | 规格型号 / 关键参数 | 必买等级 | 数量 | 参考单价 (¥) | 小计 (¥) | 推荐国内采购渠道与搜索关键词 | 实测避坑与装机注意事项 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | 核心执行器 | **Feetech STS3215 串口总线舵机** | `7.4V` 版（堵转 `3.23 N·m`，配舵盘与塑料自攻丝） | **必买** | 14 | 85~120 | 1,190~1,680 | **淘宝/天猫**：飞特官方旗舰店 / 机器人配件店<br>搜：`飞特 STS3215 舵机 7.4V` | 腿 10 个 + 头颈 4 个；**先买 1 个+驱动板测通再批量下单**；装机前逐个用 `configure_motor.py` 写 ID 和回零 |
| 2 | 主控与驱动 | **树莓派 Raspberry Pi Zero 2W** | 带 Wi-Fi/蓝牙（建议已焊好 40pin 排针） | **必买** | 1 | 180~280 | 180~280 | **淘宝/京东**：微雪电子、亚博智能、树莓派授权代理店 | 勿换冷门兼容开发板，避免运行时库踩坑 |
| 3 | 主控与驱动 | **MicroSD 卡（TF 卡）** | 32GB Class10 / A1（闪迪/三星） | **必买** | 1 | 30~45 | 30~45 | **京东自营 / 天猫旗舰店**<br>搜：`闪迪 32G TF卡` | 装 Raspberry Pi OS + ONNX Runtime |
| 4 | 主控与驱动 | **串口总线舵机驱动/转接板** | 微雪 Bus Servo Adapter (A) 或 飞特 FE-URT-1 | **必买** | 1 | 45~65 | 45~65 | **淘宝**：微雪电子官方店 / 飞特官方店<br>搜：`微雪 串口总线舵机驱动板` 或 `FE-URT-1` | 负责 Pi Zero USB 转半双工串口并接外部 `7.4V` 总线电源 |
| 5 | 传感与开关 | **BNO055 9轴 IMU 模块** | `GY-BNO055`（I2C，含片上 NDOF 融合） | **必买** | 1 | 55~120 | 55~120 | **淘宝/优信电子/嘉立创**<br>搜：`GY-BNO055 九轴姿态模块` | 不可用 MPU6050 替代；国产替代约 ¥55-75，原装约 ¥120；上机需核对直立输出 `[0,0,-1]` |
| 6 | 传感与开关 | **脚底微动触地开关** | `SS-10` 微动开关 | **必买** | 4 | 2.5~3 | 10~12 | **淘宝电子元件店 / 优信电子**<br>搜：`SS-10 微动开关` | 左右脚底各装 2 个，接 GPIO 22 / 27 |
| 7 | 电源与供电 | **高倍率 18650 动力电芯** | 三星 30Q / 索尼 VTC6 / 亿纬 25P（同批买） | **必买** | 2 | 25~35 | 50~70 | **淘宝/京东动力电池专营店**<br>搜：`三星 30Q 18650 动力电池` | **严禁用拆机电芯**；装入电池盒前实测两节压差 `< 0.05 V` |
| 8 | 电源与供电 | **2S 18650 串联电池盒** | 带粗硅胶引线（`7.4V` 输出） | **必买** | 1 | 8~15 | 8~15 | **淘宝电子辅料店**<br>搜：`2节 18650 电池盒 粗线` | 选接触弹片扎实款，减少大电流发热 |
| 9 | 电源与供电 | **2S 锂电池保护板（BMS）** | ⚠️ **建议 `20A~30A` 带均衡 2S 保护板** | **必买** | 1 | 15~28 | 15~28 | **淘宝电池保护板专营店**<br>搜：`2S 7.4V 20A 均衡保护板` | `v12d` 实测起立瞬间 `0.3s` 峰值脉冲 `25~27A`，**别买旧清单 6A 小保护板**以免站一半过流断电 |
| 10 | 电源与供电 | **5V 大电流 UBEC 降压模块** | `7.4V -> 5V / 8A`（航模级稳压） | **必买** | 1 | 35~60 | 35~60 | **淘宝航模配件店**<br>搜：`好盈 5V 8A UBEC` | 单独给树莓派供 5V，隔离舵机瞬间大电流压降 |
| 11 | 电源与供电 | **2S 平衡充电器 / USB-C 充电模块** | 支持 `2S (8.4V)` 平衡充（如 B3 / B6 / USB-C 2S） | **必买** | 1 | 25~45 | 25~45 | **淘宝航模店 / 电子DIY店**<br>搜：`2S 锂电池 平衡充电器` | 串联电芯必须用平衡充 |
| 12 | 电源与供电 | **开关 + XT30 + DC 座套装** | `15A+` 总开关×1 + XT30 公母×4 + DC5.5×2.1×2 | **必买** | 1 | 25~35 | 25~35 | **淘宝航模辅料店**<br>搜：`XT30 插头 带线`、`大电流船型开关` | XT30 接总线大电流供电 |
| 13 | 结构与打印 | **3D 打印外壳全套** | PLA 主体（34件, 15%填充）+ **TPU 脚底（2只, 40%填充）** | **必买** | 1 | 60~280 | 60~280 | 自打耗材仅约 ¥60；代打搜 **淘宝/闲鱼 `PLA TPU 3D打印 定制`** | ⚠️ `foot_bottom_tpu.stl` **必须用 TPU** 打印防滑，不能用 PLA |
| 14 | 结构与紧固 | **608ZZ 深沟球轴承** | `8 × 22 × 7 mm` | **必买** | 3 | 3~5 | 9~15 | **淘宝五金轴承店**<br>搜：`608ZZ 轴承` | 髋部×2 + 头部×1 |
| 15 | 结构与紧固 | **M3 热熔铜螺母 + M3 螺丝套装** | `M3×4×5` 热熔铜螺母约 100 粒 + `M3×6/8/10/12` 套装 | **必买** | 1 | 30~45 | 30~45 | **淘宝紧固件店**<br>搜：`M3 热熔螺母`、`M3 内六角螺丝套装` | 嵌入所有 PLA 螺母孔位 |
| 16 | 结构与紧固 | **乐泰 243 蓝色防松胶 + 硅胶线套管** | 乐泰 243(10ml) + 18AWG 硅胶线 + 6mm 缠绕管 | **必买** | 1 | 40~55 | 40~55 | **京东/淘宝五金店**<br>搜：`乐泰243`、`特软硅胶线 18AWG` | ⚠️ 仅涂金属对金属螺纹；**塑料与自攻丝禁用** |
| 17 | 遥控与交互 | **Xbox 蓝牙无线手柄** | 蓝牙版 | **强烈建议** | 1 | 200~320 | 200~320 | **京东自营 / 微软旗舰店**（家里已有省 ¥0） | 控制行走/转向/暂停 |
| 18 | 可选表情件 | **SG90 9g 舵机** | 9g 小舵机（驱动两根天线） | 可选(二期) | 2 | 8~12 | 16~24 | **淘宝电子店** 搜：`SG90 9g 舵机` | 第一版起立走路可先不装，防摔机压坏天线 |
| 19 | 可选表情件 | **摄像头 + MAX98357A 功放喇叭 + 眼灯** | Pi Zero CSI 相机 + I2S 功放喇叭 + LED | 可选(二期) | 1 | 100~180 | 100~180 | **淘宝**：微雪电子 / 优信电子 | 第一版跑稳后再加装 |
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
