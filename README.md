# 2.1kg-openduck

官方没有训练的我训练出来了

Open Duck Mini V2 机器鸭的强化学习训练成果：俯卧起立 / 摔倒自恢复策略 `v12d_l4`，以及它和行走策略之间的切换。

完整内容（训练流程、踩坑复盘、方法论、文件导航）请看 **[README_训练复盘与方法总结.md](README_训练复盘与方法总结.md)**。

![俯卧起立-行走-推倒自动爬起闭环演示](standup_to_walk_v12d.gif)

## 上游项目

本项目建立在以下开源项目之上，它们不包含在本仓库里，需要时请自行克隆：

- [apirrone/Open_Duck_Mini](https://github.com/apirrone/Open_Duck_Mini)：硬件与原版行走策略
- [apirrone/Open_Duck_Mini_Runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime)：树莓派上的运行时
- [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)：训练环境的基础
