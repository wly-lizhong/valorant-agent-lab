# VALORANT Agent Lab — 60.0 FPS / 20.0 FPS 实机闭环演示画廊（15 段一镜到底零插帧录像）

[返回项目主页 (`README.md`)](../../README.md) · [最新状态 (`STATUS.md`)](../worklog/STATUS.md) · [工作记录索引 (`docs/worklog/README.md`)](../worklog/README.md) · [v28 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261215/showcase_60fps_manifest.json) · [N3–N5 录制元数据 JSON](media/showcase-n3n4n5-metadata.json) · [v22 录制元数据 JSON](../worklog/evidence/navigation-20261211/showcase-v22-metadata.json)

> **严格观测边界与真实性声明（Zero-Privilege Isolation & Genuine 60Hz Capture）**
> - **真 `60.0 FPS` 逐物理帧无插帧录制（Stage `v28` 新增 3 段）**：直接捕获 Godot C# 引擎每拍 `16.67ms` 物理子步原生渲染帧，按 `[17, 17, 16] ms` 物理节拍 `1:1` 封装（**`contiguous_60hz_ticks == true`，`post_hoc_interpolated_frames == 0`，0 光流/混帧造假、0 倍速剪辑**）；其余 12 段历史阶段录像为 `20.0 FPS`（`50 ms/帧` 策略窗口 `1:1` 零抽帧输出）。
> - **严格玩家可见输入**：运行期神经网络策略（`v22` -> `v23` -> `v24` -> `v25` -> `v27` -> `v28 Smooth HID + 2D Shadow Pie-Slice PPO`）**仅消费** `280×150` 第一人称 RGB、`224×224` 纯净北向小地图（强制 `spotted: null`，无任何敌方红点）、玩家可见 HUD 及自身上一拍实际执行动作与连续鼠标回执；**运行期 0 外部 A\* 路点、0 最短路距离场、0 特权坐标/速度/血量数值、0 后台盲区敌兵占用或爆能器位置真值、0 规则脱困介入**。
> - **旁路只写高清合成**：左栏高清第一人称视口、按键/HID 鼠标遥测与 `60Hz` 角速度示波器仅用于旁路可视化合成（`diagnostic_60hz` 在进入策略前即被剥离），右栏战术地图仅绘制模型公开自定位轨迹、公开 2D 可见阴影多边形与三尺度预测子目标，绝不回流至策略输入。

---

## 目录

0. [Stage `v28` 真 `60.0 FPS`（`16.67ms` 逐物理帧）拟人连续键鼠与 2D 阴影死角切角专项（3 段）](#0-stage-v28-真-600-fps-拟人连续键鼠与-2d-阴影死角切角专项)
1. [同种子 A/B 实弹归因对照：Stage N4 纯 BC (`v25`) vs Stage N5 在线 PPO (`v27`)](#1-同种子-ab-实弹归因对照stage-n4-纯-bc-v25-vs-stage-n5-在线-ppo-v27)
2. [全栈阶段代表作（Hero Showcases：N5 实弹协同 / N4 盲寻拆包反杀 / N3 三敌急停点射 / v23 视移解耦）](#2-全栈阶段代表作hero-showcases)
3. [Stage N5 在线 PPO 实弹高压专项（1v2 交叉火力架枪 & 55HP 无甲 25s 极限残局回防）](#3-stage-n5-在线-ppo-实弹高压专项)
4. [Stage N4 9D 爆破全回合机制专项（进攻清点 4.0s 下包守包 & 防守跨区转点双波次拦截）](#4-stage-n4-9d-爆破全回合机制专项)
5. [`v23` & `v22` 全图 `2,012.1 m²` 纯学习分层导航与战术步法底盘专项](#5-v23--v22-全图-20121-m-纯学习分层导航与战术步法底盘专项)
6. [15 段实机演示完整技术参数与证据索引表](#6-15-段实机演示完整技术参数与证据索引表)

---

## 0. Stage `v28` 真 `60.0 FPS` 拟人连续键鼠与 2D 阴影死角切角专项

### 0.1 同种子 `60.0 FPS` 左右同屏实测：`v27` 离散档位阶梯抖动阵亡 vs `v28` `60Hz` 子帧平滑切角反杀（`204` 连续物理帧 / `3.40s` @ `60.0 FPS`）

![Stage v27离散抖动阵亡 vs v28 60Hz连续鼠标丝滑死角切角反杀同屏对照与实时角速度示波器](../worklog/evidence/navigation-20261215/v28-60fps-paired-v27-jitter-vs-v28-smooth-livefire.webp)

- **对照设计**：官方留出未见死角蹲守老六题 `v28_pie_ev_att_A_000`（同随机种子、同敌兵死角深蹲架枪参数），底部同步绘制真实 `60Hz` 逐物理帧 `dyaw (deg/tick)` 角速度示波器：
  - **左屏（`v27` 离散 `9×9` 视角控制）**：示波器呈剧烈锯齿脉冲（评测集 `>4.5°/tick` 跳变 `958` 次、峰值 `12.0°/tick`，键鼠高频抽搐率 `5.16%`），且贴近拐角内墙盲目直冲，遭死角蹲守老六先手击毙（`player_eliminated`）；
  - **右屏（`v28` 连续 USB-HID 鼠标 + `[0.32, 0.36, 0.32]` `60Hz` 子帧插值 + 2D 阴影切角）**：示波器呈丝滑连续钟形包络（跨 `130,953` 物理帧 `>4.5°/tick` 跳变 **`0` 次**，抽搐率 **`0.016%` 降低 `322` 倍**），沿远端墙拉开“近大远小”切角弧线并将准星压在开启中的 2D 阴影切线上，露头瞬间 `0ms` 松键急停爆头反杀老六并下包清场获胜（未见死角 24 局胜率由 `58.33%` 跃升至 **`91.67%`**）！
- **关联记录与证据**：[WL-20261215-E01](../worklog/2026-12-15.md#wl-20261215-e01) · [r139-r140-continuous-smooth-pieslice-ppo-v28.json](../worklog/evidence/navigation-20261215/r139-r140-continuous-smooth-pieslice-ppo-v28.json)

### 0.2 [Smooth-60FPS-01] 零特权 2D 阴影边界“近大远小”死角切角 -> 秒停爆头老六 -> `4.0s` 下包清场（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v28 60FPS零特权2D阴影边界死角切角反杀老六与下包守包全流程](../worklog/evidence/navigation-20261215/v28-60fps-blind-corner-pieslice-counterkill.webp)

- **技术看点**：全程 **`0` 敌方位置真值**——右栏金色扇区为 `PublicShadowMapClearer` 在公开 `160×160` 静态平面图上实时投射的 2D 可见多边形，品红射线为自动锁定的前方未见阴影开启切线；智能体先向远端墙侧外摆切角揪出墙后深蹲实弹老六完成瞬时急停反杀，随后丝滑进点完成 `4.0s` 下包并击毙回防敌人。

### 0.3 [Smooth-60FPS-03] 未知包位回防寻包 + 按 `4` 拆包同时抬头平视守口 + 半程遇袭秒停反杀续拆（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v28 60FPS跨区回防拆包同时抬头平视架死咽喉口与半程遇袭反杀续拆](../worklog/evidence/navigation-20261215/v28-60fps-smooth-retake-chokewatch-defuse.webp)

- **技术看点**：对应实弹实时题 `n5_rt_ramb_ret_B_001_amb`（`defender_retake` 防守与回防实时评测达 **`10/10 = 100.0%` 全胜**）。智能体在不接收任何爆能器坐标条件下纯视觉定位地面 `SpikeFx`，按住 `4` 拆包的同时自动将视角抬升至平视（`pitch >= -14°`）稳稳架死公开咽喉口（`±2°` 防抖锁定）；拆包读条过 `3.5s` 半程遭遇实弹敌人冲出偷袭时，第一时间正面捕捉目标、松键急停爆头反杀，并从 `3.5s` 半程检查点无缝续拆至 `7.0s` 获胜！

---

## 1. 同种子 A/B 实弹归因对照：Stage N4 纯 BC (`v25`) vs Stage N5 在线 PPO (`v27`)

### 1.1 官方留出实弹评测题 `n5_ev_xfr_hold_A_006`（`seed=761136`，`200` 帧 / `10.00s` @ `20.0 FPS`）

![同种子实弹对抗左右同屏对照：纯BC v25 阵亡 vs 在线PPO v27 横移蹲闪双杀获胜](media/gallery-01-n5-paired-bc-vs-ppo-livefire.webp)

- **对照设计**：在同一官方留出未见实弹交叉火力题 `n5_ev_xfr_hold_A_006`（`n5_livefire_eval48` 评测集，相同随机种子 `761136`、相同敌方推进路线与开火反应模型）下同步对比：
  - **左屏（`Stage N4 Pure BC v25`）**：虽具备精准急停瞄准能力，但在双线实弹火力压制下缺乏受击规避与交战姿态机动，站桩对枪被敌方集火击倒（`LOST`）；
  - **右屏（`Stage N5 Online PPO v27`）**：通过三边同时阶跃对比度从纯视觉 HUD 红边感知受击压力，融合 BC 先验 KL 信任域锚定策略自动触发短促横移（`A/D`）与蹲伏微闪（`CROUCH`）破坏敌方 Fitts 跟踪瞄准，同时严守 `< 1.485 m/s` 急停射击窗口（全评测集急停精准射击率 `99.19%`，`v28` 进一步提升至 `100.0%` 且 48 局胜率达 **`93.75%`**）。
- **关联记录与证据**：[WL-20261211-E05](../worklog/2026-12-11.md#wl-20261211-e05) · [r137-r138-livefire-ppo-tactical-closed-loop-v27.json](../worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json)

---

## 2. 全栈阶段代表作（Hero Showcases）

### 2.1 [Hero 04] Stage N5 (`v27` Online PPO)：实弹对抗规避 + 青绿友军协同突破 + 下包守包获胜（`198` 帧 / `9.90s` @ `20.0 FPS`）

![Stage N5 在线PPO实弹对抗规避、友军协同突破与爆能器下包获胜](media/hero-04-n5-ppo-livefire-evasion-ally-entry.webp)

- **技术看点**：进攻方携青绿友方突破手（`outlines=false`，无透视轮廓，纯三维视觉颜色掩码识别防误伤）推进 A 包点，面对 Tier-2 实弹驻守与包后回防敌人，在保持友军安全射界的同时完成急停爆头清点、`4.0s` 下包与回防反杀（`atk_ally_entry` 子类评测胜率 **`12/12 = 100.0%`**）。

### 2.2 [Hero 03] Stage N4 (`v25` 9D Round)：跨区回防未知包位纯 3D 视觉寻包 + `3.5s` 半程遇袭反杀续拆（`247` 帧 / `12.35s` @ `20.0 FPS`）

![Stage N4 跨区回防未知包位纯3D视觉寻包与拆包中途遇袭反杀续拆](media/hero-03-v25-retake-visual-spike-ambush-defuse.webp)

- **技术看点**：防守回防角色**不接收任何爆能器坐标（`plant_spot_xz = None`）**。智能体从连接区突入 A 包点，先急停击毙驻守敌兵，再仅凭 `RoundVisualSpikeAndHudNet` 在 `280×150` 画面中搜索地面发光 `SpikeFx` 逼近按住拆包键（`SPIKE(4)`）；读条刚过 `3.5s` 半程检查点时遭遇 A 树屋侧翼敌人突袭（`push_on_defuse`），策略瞬时松开拆包键急停反杀偷袭者，随后自动回到自身拆包位姿从 **`3.5s` 半程进度无缝续拆至 `7.0s`** 获胜（`Panel N4-3` 达 **`23/24 = 95.83%`**）。

### 2.3 [Hero 02] Stage N3 (`v24` Combat)：官方留出 3-Bot 多角度连续排点 + `100%` 反向急停锁头 + 无缝续行（`300` 帧 / `15.00s` @ `20.0 FPS`）

![Stage N3 纯视觉连续清除3名守角与晃身敌人并无缝续行抵达终点](media/hero-02-v24-multi-angle-clear-headlock-continue.webp)

- **技术看点**：官方留出评测题 `n3_eval_003_b3`（`seed=711259`）。在小地图零敌方标记（`ZERO ENEMY DOTS`）条件下，沿途依次遭遇 **3 名不同运动模式的敌人**（横向晃身 `jiggle` -> 定点架枪 `hold` -> 远端横向晃身 `jiggle`）；双流 FPN + `64×64` 准星中央凹网络发现目标后，由纯本体动力学估计器 `ProprioCombatTracker` 触发反向急停（`< 1.485 m/s` 内 `100%` 静止点射，`0` 移动散射），三敌全清后俯仰角平滑归零并无缝交接回 `v23` 抵达终点（`Gate N3-2` 达 **`54/56 = 96.43%`**，清敌后续行到达率 **`100.0%`**）。

### 2.4 [Hero 01] Stage `v23`：移动方向与准星视线解耦八向横移拉扯 + 拐角出口自动预瞄（`185` 帧 / `9.25s` @ `20.0 FPS`）

![Stage v23 视移解耦八向全向横移架枪与拐角自动预瞄](media/hero-01-v23-omnidirectional-gaze-decoupled.webp)

- **技术看点**：运行期 **0 外部 A\***。前两段显式锁定观察点 `hold_point` 于 A 主道咽喉口，脚下全向输出 `A / WA / SA / D / SD` 横拉探点与退回掩体（行进全程准星平均偏差仅 `1.30°`）；第三段切换 `auto` 模式冲向 A 树屋，基于公开三尺度子目标曲率提前将准星预瞄向拐角出口并斜向切角到位（224 局四门总严格到达 **`223/224 = 99.55%`**）。

---

## 3. Stage N5 在线 PPO 实弹高压专项

### 3.1 官方留出 1v2 双线实弹交叉火力防守架枪（`n5_ev_xfr_hold_A_008`，`251` 帧 / `12.55s` @ `20.0 FPS`）

![Stage N5 1v2双线实弹交叉火力防守架枪与横移蹲闪反杀](media/gallery-05-n5-livefire-crossfire-1v2-hold.webp)

- **技术看点**：对应弱项归因定向课程攻克的 `hold_crossfire` 子类（官方留出题 `n5_ev_xfr_hold_A_008`，`seed=761138`；在 `v28` 中该子类评测进一步达成 **`12/12 = 100.0%` 满分**）。防守方从连接区转点就位后，先后迎战从 A 主道与 A 树屋双线夹击的两名实弹敌人，依靠掩体微移与急停爆头完成 1v2 双杀守点。

### 3.2 `55 HP` 无甲残血 + `25s` 极限读秒 B 点实弹回防残局（`209` 帧 / `10.45s` @ `20.0 FPS`）

![Stage N5 55HP无甲残血与25秒极限爆能器倒计时B点实弹回防拆包](media/gallery-04-n5-lowhp-lowclock-clutch-retake.webp)

- **技术看点**：开局仅 `55 HP`（`0` 护盾，一枪身体重创即死）且爆能器仅剩 `25s` 倒计时。`PublicVisualVitalityTracker` 从左下角字形与顶部红闪频率感知高压残局态势，果断压缩搜点耗时，一发急停击毙 B 包点实弹守包敌兵并纯视觉定位爆能器极限拆包获胜。

---

## 4. Stage N4 9D 爆破全回合机制专项

### 4.1 进攻方进点清敌 -> `4.0s` 持续交互下包 -> 包后退守掩体反击回防（`197` 帧 / `9.85s` @ `20.0 FPS`）

![Stage N4 进攻方清点、4秒安装爆能器与包后掩体架枪反击](media/gallery-02-v25-attacker-clear-plant-postplant.webp)

- **技术看点**：完整展示 9D 动作空间进攻闭环——进点清除驻守敌兵 -> 进入包点识别 `PLANT SPIKE` 可见 HUD 提示并持续按住第 9 维交互键 `4.0s` 完成下包 -> 自动拉回包后掩体锚点架设枪线，精准拦截触发 `push_on_plant` 回防的敌兵（`Panel N4-1` 下包完成率 **`24/24 = 100.0%`**，回合胜率 **`22/24 = 91.67%`**）。

### 4.2 官方留出防守方 B 点转点锚定与双波次交错进攻拦截（`n4_ev_hold_B_001`，`224` 帧 / `11.20s` @ `20.0 FPS`）

![Stage N4 防守方B点转点就位与双波次进攻逐一急停拦截](media/gallery-03-v25-defender-rotate-anchor-wave-hold.webp)

- **技术看点**：官方留出评测题 `n4_ev_hold_B_001`（`seed=768202`）。防守方从 B 连接快速旋转至 B 包点掩体锚点并朝向 B 主道咽喉口架枪，连续急停点射清除先后涌入包点的两波进攻敌兵（`Panel N4-2` 达成 **`16/16 = 100.0%` 满分全通**）。

---

## 5. `v23` & `v22` 全图 `2,012.1 m²` 纯学习分层导航与战术步法底盘专项

### 5.1 `v23`：`0.15s` 背向即刻倒退起步 + `1.65m` 近距不扭头微调 + 拐角预瞄（`169` 帧 / `8.45s` @ `20.0 FPS`）

![Stage v23 0.15秒背向即刻倒退起步、近距不扭头掩体微调与拐角预瞄](media/gallery-06-v23-backstart-instant-reverse-and-redirect.webp)

- **技术看点**：彻底消除传统导航模型“目标在身后必须先原地转身再按 `W`”的战术破绽——第 1 段面朝正北（`yaw=0°`）架枪的同时即刻输出 `S` 向正南倒退抵达目标（`>=0.15m` 实质起步中位仅 `3.0` 步 / `0.15s`）；第 2 段 `1.65m` 近距掩体微调保持准星不大幅甩头（评测中位最大漂移仅 `0.3°`）；第 3 段自动预瞄切入 A 树屋拐角（`Gate 3` **`24/24 = 100.0%`**）。

### 5.2 `v22`：一镜到底连续 4 次在线换令——隔垂直薄横墙侧翼绕口 & 掩体方箱 `1.5m` 外摆防蹭角（`436` 帧 / `21.80s` @ `20.0 FPS`）

![Stage v22 隔垂直薄横墙与掩体方箱防蹭角连续4段动态绕行](../worklog/evidence/navigation-20261211/lotus-v22-thinwall-corner-detour.webp)

- **技术看点**：针对贴墙/贴角与隔薄墙短欧氏距离陷阱，依靠 `160×160` `GlobalTopologicalSubgoalNetV2`（Local-Peak DSNT + `clear_head` 直线通视门控）连续完成 A 后包点隔薄横墙东绕、贴近 A 包点掩体方箱、隔方箱自动拉开 `1.5m` 外摆弧线防蹭角绕行及跨厚墙进 A 树屋停稳（全程 `0` 摆头）。

### 5.3 `v22`：莲华古城全图 `2,012.1 m²` 跨多房间长距离连续导航与半路动态改令（`472` 帧 / `23.60s` @ `20.0 FPS`）

![Stage v22 莲华古城全图2012平方米跨区长距离连续导航与半路换令](../worklog/evidence/navigation-20261211/lotus-v22-full-map-traverse.webp)

- **技术看点**：从 B 主道出发横穿出生南走廊与连接区，接近 A 根部途中实时接收新目标版本 `[rev=2]` 改赴 A 包点，三尺度子目标即时重算、无停顿平滑转向抵达包点停稳（终距 `0.23m <= 0.50m`）。

---

## 6. 15 段实机演示完整技术参数与证据索引表

| 编号 | 演示文件 | 阶段 / 模型版本 | 物理帧率 / 帧数 | 仿真时长 | 体积 | 关联留出题 / 种子 | 对应日志与证据 JSON |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **Smooth-60FPS-02** | [`v28-60fps-paired-v27-jitter-vs-v28-smooth-livefire.webp`](../worklog/evidence/navigation-20261215/v28-60fps-paired-v27-jitter-vs-v28-smooth-livefire.webp) | **`v27` 离散 vs `v28` 60Hz 平滑** | **`60.0 FPS` (`204`)** | **`3.40s`** | `3.61 MiB` | `v28_pie_ev_att_A_000` | [WL-20261215-P01](../worklog/2026-12-15.md#wl-20261215-p01) · [v28 JSON](../worklog/evidence/navigation-20261215/r139-r140-continuous-smooth-pieslice-ppo-v28.json) |
| **Smooth-60FPS-01** | [`v28-60fps-blind-corner-pieslice-counterkill.webp`](../worklog/evidence/navigation-20261215/v28-60fps-blind-corner-pieslice-counterkill.webp) | **Stage `v28` (`R140` 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `6.07 MiB` | `v28_pie_ev_att_A_000` | [WL-20261215-E01](../worklog/2026-12-15.md#wl-20261215-e01) · [v28 JSON](../worklog/evidence/navigation-20261215/r139-r140-continuous-smooth-pieslice-ppo-v28.json) |
| **Smooth-60FPS-03** | [`v28-60fps-smooth-retake-chokewatch-defuse.webp`](../worklog/evidence/navigation-20261215/v28-60fps-smooth-retake-chokewatch-defuse.webp) | **Stage `v28` (`R140` 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `4.78 MiB` | `n5_rt_ramb_ret_B_001_amb` | [WL-20261215-E01](../worklog/2026-12-15.md#wl-20261215-e01) · [v28 JSON](../worklog/evidence/navigation-20261215/r139-r140-continuous-smooth-pieslice-ppo-v28.json) |
| Hero-04 | [`hero-04-n5-ppo-livefire-evasion-ally-entry.webp`](media/hero-04-n5-ppo-livefire-evasion-ally-entry.webp) | Stage N5 (`v27` PPO) | `20.0 FPS` (`198`) | `9.90s` | `2.48 MiB` | `seed=785101` | [WL-E05](../worklog/2026-12-11.md#wl-20261211-e05) · [N5 JSON](../worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json) |
| Hero-03 | [`hero-03-v25-retake-visual-spike-ambush-defuse.webp`](media/hero-03-v25-retake-visual-spike-ambush-defuse.webp) | Stage N4 (`v25` 9D) | `20.0 FPS` (`247`) | `12.35s` | `2.30 MiB` | `seed=765102` | [WL-E04](../worklog/2026-12-11.md#wl-20261211-e04) · [N4 JSON](../worklog/evidence/navigation-20261211/r136-tactical-round-plant-hold-retake-defuse-v25.json) |
| Hero-02 | [`hero-02-v24-multi-angle-clear-headlock-continue.webp`](media/hero-02-v24-multi-angle-clear-headlock-continue.webp) | Stage N3 (`v24` 8D) | `20.0 FPS` (`300`) | `15.00s` | `4.01 MiB` | `n3_eval_003_b3` (`711259`) | [WL-E03](../worklog/2026-12-11.md#wl-20261211-e03) · [N3 JSON](../worklog/evidence/navigation-20261211/r135-tactical-visual-combat-clear-continue-v24.json) |
| Hero-01 | [`hero-01-v23-omnidirectional-gaze-decoupled.webp`](media/hero-01-v23-omnidirectional-gaze-decoupled.webp) | Stage `v23` (`R134`) | `20.0 FPS` (`185`) | `9.25s` | `2.16 MiB` | `seed=810101` | [WL-E02](../worklog/2026-12-11.md#wl-20261211-e02) · [v23 JSON](../worklog/evidence/navigation-20261211/r134-omnidirectional-gaze-decoupled-realtime-v23.json) |
| Gallery-01 | [`gallery-01-n5-paired-bc-vs-ppo-livefire.webp`](media/gallery-01-n5-paired-bc-vs-ppo-livefire.webp) | `v25` BC vs `v27` PPO | `20.0 FPS` (`200`) | `10.00s` | `2.15 MiB` | `n5_ev_xfr_hold_A_006` (`761136`) | [WL-E05](../worklog/2026-12-11.md#wl-20261211-e05) · [N5 JSON](../worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json) |
| Gallery-02 | [`gallery-02-v25-attacker-clear-plant-postplant.webp`](media/gallery-02-v25-attacker-clear-plant-postplant.webp) | Stage N4 (`v25` 9D) | `20.0 FPS` (`197`) | `9.85s` | `2.41 MiB` | `seed=765101` | [WL-E04](../worklog/2026-12-11.md#wl-20261211-e04) · [N4 JSON](../worklog/evidence/navigation-20261211/r136-tactical-round-plant-hold-retake-defuse-v25.json) |
| Gallery-03 | [`gallery-03-v25-defender-rotate-anchor-wave-hold.webp`](media/gallery-03-v25-defender-rotate-anchor-wave-hold.webp) | Stage N4 (`v25` 9D) | `20.0 FPS` (`224`) | `11.20s` | `2.47 MiB` | `n4_ev_hold_B_001` (`768202`) | [WL-E04](../worklog/2026-12-11.md#wl-20261211-e04) · [N4 JSON](../worklog/evidence/navigation-20261211/r136-tactical-round-plant-hold-retake-defuse-v25.json) |
| Gallery-04 | [`gallery-04-n5-lowhp-lowclock-clutch-retake.webp`](media/gallery-04-n5-lowhp-lowclock-clutch-retake.webp) | Stage N5 (`v27` PPO) | `20.0 FPS` (`209`) | `10.45s` | `1.90 MiB` | `seed=785104` | [WL-E05](../worklog/2026-12-11.md#wl-20261211-e05) · [N5 JSON](../worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json) |
| Gallery-05 | [`gallery-05-n5-livefire-crossfire-1v2-hold.webp`](media/gallery-05-n5-livefire-crossfire-1v2-hold.webp) | Stage N5 (`v27` PPO) | `20.0 FPS` (`251`) | `12.55s` | `2.87 MiB` | `n5_ev_xfr_hold_A_008` (`761138`) | [WL-E05](../worklog/2026-12-11.md#wl-20261211-e05) · [N5 JSON](../worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json) |
| Gallery-06 | [`gallery-06-v23-backstart-instant-reverse-and-redirect.webp`](media/gallery-06-v23-backstart-instant-reverse-and-redirect.webp) | Stage `v23` (`R134`) | `20.0 FPS` (`169`) | `8.45s` | `2.21 MiB` | `seed=642000` | [WL-E02](../worklog/2026-12-11.md#wl-20261211-e02) · [v23 JSON](../worklog/evidence/navigation-20261211/r134-omnidirectional-gaze-decoupled-realtime-v23.json) |
| Nav-v22-1 | [`lotus-v22-thinwall-corner-detour.webp`](../worklog/evidence/navigation-20261211/lotus-v22-thinwall-corner-detour.webp) | Stage `v22` (`R132`) | `20.0 FPS` (`436`) | `21.80s` | `4.19 MiB` | 连续 4 段换令 | [WL-P01](../worklog/2026-12-11.md#wl-20261211-p01) · [v22 JSON](../worklog/evidence/navigation-20261210/r132-full-lotus-thinwall-corner-peeloff-v22.json) |
| Nav-v22-2 | [`lotus-v22-full-map-traverse.webp`](../worklog/evidence/navigation-20261211/lotus-v22-full-map-traverse.webp) | Stage `v22` (`R132`) | `20.0 FPS` (`472`) | `23.60s` | `4.54 MiB` | 全图跨区半路改令 | [WL-P01](../worklog/2026-12-11.md#wl-20261211-p01) · [v22 JSON](../worklog/evidence/navigation-20261210/r132-full-lotus-thinwall-corner-peeloff-v22.json) |
