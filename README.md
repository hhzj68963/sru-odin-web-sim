# SRU × Odin1 · 端到端无图导航 Web 控制台

一个**纯浏览器运行**的端到端（End-to-End）无图导航模拟器与 Web 端无人机器人控制台，忠实复现留行科技（ManifoldTech）开源项目 [SRU-Odin](https://github.com/ManifoldTechLtd/SRU-Odin) 的核心算法数据流，让你在没有 ROS / Isaac Sim / Odin1 硬件的环境下也能直观理解、测试和遥控"无图无 GPS 端到端导航"。

## 一句话理解

传统导航依赖「建图 → 定位 → 全局规划 → 局部避障」的级联管线；SRU 用一个神经网络**直接从深度图 + 目标方向回归出速度指令**（`cmd_vel`），不需要占据栅格地图、不需要 SLAM、不需要 GPS，并用**循环记忆**记住历史障碍位置，实现长距离无图导航。本项目把这套机制搬到了浏览器里。

## 快速开始

直接双击 `index.html` 用浏览器打开即可（无需安装任何依赖、无需后端）。

- 点击 **▶ 开始** 运行端到端自动导航
- 在场地任意处**点击设置目标点 (Goal)**
- 切换到 **🎮 手动遥控** 后用 `W/A/S/D` 或方向键控制机器人（空格暂停、`R` 重置）
- 顶部可切换 3 个场景、调整仿真速度、开关深度射线与轨迹显示

## 在线演示

打开仓库 GitHub Pages 或本地 `index.html` 即可运行，纯静态、零依赖。

## 与开源项目的对应关系

数据管线与张量接口严格对齐 `SRU-Odin/Deployment`（见 `Prompt/PORTING_GUIDE.md` 与 `model.py`）：

| 环节 | 原始项目 (ROS1 + ONNX) | 本 Web 复现 |
|------|------------------------|-------------|
| 传感器 | Odin1 深度相机 `32FC1`，裁剪 [0.25,10]m，缩放 (40,64) | 64 条 360° 深度射线，同样裁剪 [0.25,10]m |
| 深度编码 | `vae_encoder.onnx`: (1,1,40,64) → mu (64,5,8) = 2560 维 | 确定性 VAE-like 编码 → 2560 维 latent |
| 观察向量 | `obs` 2576 维 = 16 本体状态 + 2560 深度特征 | 完全一致（见 `sru-policy.js: buildObservation`）|
| 循环记忆 | LSTM-SRU，h/c 各 512 维，1 层，跨帧保持 | 一致的门控循环记忆（含 64 通道空间记忆痕迹）|
| 控制频率 | 5 Hz | 5 Hz（`CONTROL_DT = 0.2s`）|
| 动作输出 | `cmd_vel = tanh(raw_action) × policy_scale[0.6,0.3,0.6]` | 完全一致 |
| 到达阈值 | 0.75 m | 0.75 m |
| 脱困策略 | Odin-Nav-Stack 的 stuck-escape | 位置检测 + 朝空旷侧脱困 |

> **说明**：原项目的 ONNX 权重（`vae_encoder.onnx` ~21MB、`nav_policy.onnx` ~7MB）因许可证未随仓库开源，需在 Isaac Sim 4.5 中训练后导出。本模拟器用一个**结构化的确定性策略**实现相同的计算图与行为（VFH 风格间隙选择 + 循环记忆平滑 + 卡死脱困），使闭环在浏览器中可运行。若日后拿到 ONNX 权重，只需在 `SRUPolicy.predict()` 处替换为 `onnxruntime-web` 推理，其余数据流无需改动。

## 项目结构

```
sru-odin-web-sim/
├── index.html           # 控制台界面
├── css/style.css        # 深色技术风格 UI
└── js/
    ├── sru-policy.js    # SRU 策略核心：2576 维观察 / 2560 深度编码 / 512 循环记忆 / tanh×scale
    ├── simulator.js     # 2D 无图环境：深度射线、全向运动学、碰撞、3 个场景、动态障碍
    └── app.js           # 渲染、Web 控制、遥测面板、主循环
```

## 验证

- 3 个场景（障碍走廊 / 杂乱障碍场 / 仓储货架）各运行 3 次全部成功到达目标
- 张量契约：raw action ∈ (-1,1)，cmd_vel 在 policy_scale 限幅内
- JS 语法与 DOM 引用检查全部通过

## 算法来源与许可

- **SRU 论文**：*Spatially-Enhanced Recurrent Memory for Long-Range Mapless Navigation via End-to-End Reinforcement Learning*，IJRR 2025，DOI: 10.1177/02783649251401926
- **部署代码**：[ManifoldTechLtd/SRU-Odin](https://github.com/ManifoldTechLtd/SRU-Odin)（MIT）；其上游训练/仿真代码遵循原作者团队许可
- 本项目为教学与验证用途的 Web 复现。