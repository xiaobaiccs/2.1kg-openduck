# 2.1kg-openduck

**Open Duck Mini V2 机器鸭全套强化学习训练与无线遥控方案**——已实现**双策略同构闭环 + 手机局域网/AP 液态玻璃网页遥控**：

- **俯卧起立 & 摔倒自恢复（51 维 `v12d_l4`）**：[policy_openduck_v12d_l4.onnx](policy_openduck_v12d_l4.onnx)（极限硬件体检 `20/20`、全身自碰撞 `20/20`、`~1.2 s` 稳态零抖爬起）
- **全向高抬腿行走（51 维 `omni_v11_s18`）**：[policy_openduck_walk_omni_v11_s18_model_7600.onnx](policy_openduck_walk_omni_v11_s18_model_7600.onnx)（`DS=100%` 零抖正头静止、`20~27 mm` 清晰交替高抬腿、前进/后退直腿对齐、左右横移、停后直接倒退、`0/20/40 ms` 延迟稳健 + 方案 A 精准慢转闭环）
- **原版官方基准对照（101 维冻结权重）**：[policy_23347200.onnx](policy_23347200.onnx)
- **站姿动头（免训练）**：网页遥控点「Y 头部」即可站着摇头 `±2.5 rad`（`±143°`）、低头/抬头、歪头；观测遮罩 + 分档限速接入 `tools/sim_standup_and_walk.py`，回归测试 `head_stand_test.py` `63/63`，详见[真机部署指南](真机部署指南_v12d起立与行走切换.md)第七节

![俯卧起立-行走-推倒自动爬起闭环演示](standup_to_walk_v12d.gif)

## 一键体验（Windows 电脑 2 步运行 3D 仿真）

无需独立显卡、无需 CUDA、无需安装 PyTorch，只要有 **Python 3.9 ~ 3.12**：

1. **首次安装依赖（只需一次）**：双击 [一键安装仿真依赖.bat](一键安装仿真依赖.bat)（或终端执行 `pip install mujoco onnxruntime numpy`）
2. **启动 3D 仿真与遥控**：
   - **手机/电脑网页遥控 3D 物理仿真（推荐）**：双击 [启动_手机网页遥控3D虚拟鸭子仿真.bat](启动_手机网页遥控3D虚拟鸭子仿真.bat)，自动弹出 3D MuJoCo 窗口并在电脑浏览器打开遥控器（同一 Wi-Fi 手机也可访问终端打印的局域网地址）；点「Y 头部」可站着摇头/低头抬头，点「💥 模拟摔倒」或按住 `Ctrl + 鼠标右键` 拖动鸭子可看它自动翻身爬起
   - **选定硬件 1:1 数字孪生 3D 自动巡演**：双击 [启动_选定硬件1比1数字孪生3D巡演.bat](启动_选定硬件1比1数字孪生3D巡演.bat)，自动依次演示俯卧起立、仰卧翻身、全向行走与抗推恢复
   - **俯卧起立 ↔ 自动行走互动测试**：双击 [启动_鸭子俯卧起立与行走互动仿真.bat](启动_鸭子俯卧起立与行走互动仿真.bat)
   - **纯电脑浏览器预览遥控 UI（免 3D）**：双击 [启动_手机网页遥控界面预览.bat](启动_手机网页遥控界面预览.bat)

## 文档导航

- 训练进展总日志：[鸭子训练进度.md](鸭子训练进度.md)
- 训练复盘与方法论总结：[README_训练复盘与方法总结.md](README_训练复盘与方法总结.md)
- 从零装机到双策略 + 手机遥控上线全流程：[OpenDuckMini_v2_从零装机到双策略上机全流程指南.md](OpenDuckMini_v2_从零装机到双策略上机全流程指南.md)
- 双策略 50 Hz 控制契约与真机部署规范：[真机部署指南_v12d起立与行走切换.md](真机部署指南_v12d起立与行走切换.md)
- 完整硬件 BOM 与 3D 打印清单：[OpenDuckMini_v2_完整硬件采购与打印清单.md](OpenDuckMini_v2_完整硬件采购与打印清单.md) / [Excel 表格](OpenDuckMini_v2_硬件采购与打印清单.xlsx)

## 上游项目

本项目建立在以下开源项目之上：

- [apirrone/Open_Duck_Mini](https://github.com/apirrone/Open_Duck_Mini)：硬件设计与参考资料
- [apirrone/Open_Duck_Mini_Runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime)：树莓派板载运行时（已集成 `web_controller.py` / `web_teleop.html` / `wifi_ap_switch.sh`）
- [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)：`mjlab` + MuJoCo Warp 训练框架底座
