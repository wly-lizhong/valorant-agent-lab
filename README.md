# VALORANT Agent Lab — 纯视觉零真值全栈战术 FPS 具身智能体

**在 `CA-VAL-AIM`（Godot 4 + .NET 8）莲华古城（Lotus，`2,012.1 m²` 真实三维碰撞与弹道物理）上从零构建的端到端分层视觉战术智能体：运行期严格仅消费人类玩家可见的 `280×150` 第一人称 RGB、`224×224` 零敌标北向小地图、可见 HUD 与自身上一拍已执行动作回执（`0` 外部 A\* 路点、`0` 后台特权坐标/速度/血量/爆能器位置真值、`0` 规则脱困介入），完整打通“全图视移解耦八向步法 -> 纯视觉急停锁头清点续行 -> 9D 攻防下包/架枪/盲寻拆包 -> 8 并发引擎在线 PPO 实弹对抗与 `20Hz` 实时闭环控制”。**

[**浏览全部 12 段 `20.0 FPS` 一镜到底实机闭环演示画廊（含同种子纯 BC vs 在线 PPO 左右同屏实弹对照） ->**](docs/showcase/README.md) · [最新核查状态 (`STATUS.md`)](docs/worklog/STATUS.md) · [完整实验日志索引 (`R01–R138`)](docs/worklog/README.md) · [2026-12-11 收官记录](docs/worklog/2026-12-11.md)

> **分支边界说明（Windows 采集与兼容开发分支 `windows-recorder`）**：本分支保留原有 Windows 原生示范采集入口（`start_windows.cmd`）与默认规则 A 小地图导航入口（`start_map_navigation.cmd`）不变，同步全阶段技术概览、12 段 `20.0 FPS` 实机闭环动态 `.webp` 演示画廊、共享工作记录与小型脱敏证据 JSON。`v22–v27` 全栈战术神经网络策略、C# 战术回合叠加层与单元测试完整发布于独立研发分支 [`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211) / [`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)（固定源码快照 [`2974233`](https://github.com/wly-lizhong/valorant-agent-lab/tree/2974233469978669c9febcc9926a28508c2d8569)）。

---

## 1. 核心能力与里程碑一眼总览

| 战术能力层级 | 代表模型 / 轮次 | 核心观测与控制机制（全程 0 特权真值） | 独立留出评测硬门成绩 | `20Hz / 50ms` 真实实时表现 |
| --- | --- | --- | --- | --- |
| **Stage N5：实弹活靶对抗 + 友军协同 + 在线 PPO** | [`v27` (`R138`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v26_ppo.py) | 三边阶跃 HUD 受击感知 + 青绿友军掩码 + BC-KL 信任域锚定 8 引擎在线 PPO + 单窗在途动作 Smith 预测补偿 | **48 局实弹胜率 `89.58%`**（较纯 BC `+14.58%`）、存活率 **`91.67%`**、**`K/D = 19.00`**（`3.03×` 基线）、N4 回归 **`23/24 (95.83%)`** | **`5/8 (62.50%)`** vs 纯 BC `0/8`，中位 **`19.98 Hz`**，`0` 审计错误 |
| **Stage N4：9D 全回合清点下包 / 架枪 / 盲寻拆包** | [`v25` (`R136`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v25.py) | 9D 动作空间解锁交互键 + `RoundVisualSpikeAndHudNet` 纯 3D 视觉寻包（回防 `plant_spot=None`）+ `3.5s` 半程遇袭反杀续拆 | **64 局锁步三角色 `61/64 (95.31%)`**（进攻下包守包 `22/24`、防守架枪 **`16/16 满分`**、跨区盲寻回防拆包 **`23/24`**） | **`8/9 (88.89%)`** @ **`19.81 Hz`**，`0` 假完成，`0` 审计错误 |
| **Stage N3：排点移动 + 纯视觉急停点射 + 续行** | [`v24` (`R135`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v24.py) | 双流 `75×140` FPN + `64×64` 准星中央凹锁敌网络 + 纯本体速度积分 `ProprioCombatTracker` 反向急停门控 | **114 局总达标 `112/114 (98.25%)`**：纯导航 `50/50`（`0` 误开火）、56 局 1–3 Bot 清点 **`54/56 (96.43%)`**、**急停精准射击 `100.0%`**、清敌续行 **`100.0%`** | **`8/8 (100.0%)`** @ **`19.93 Hz`**，`1` 发爆头秒杀，`0` 误开火 |
| **全向步法底盘：移动方向与准星视线解耦** | [`v23` (`R134`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v23.py) | 双意图 `LookSpec` + 36 维旋转协变特征 + 三姿态（直道全向起步 / 拐角出口预瞄 / 架枪八向走位） | **224 局总严格到达 `223/224 (99.55%)`**：160 局 7 面板回归 **`160/160 满分`**、`NAV-07` **`31/32`**（行进准星误差 **`1.30°`**）、背向 `0.15s` 即刻起步 **`24/24`** | **`8/8 (100.0%)`** @ **`19.89 Hz`**，推理 P95 **`32.47 ms`** |
| **全图拓扑基础：防蹭角与隔薄墙三尺度导航** | [`v22` (`R132`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v22.py) | `79,676` 格贴墙单层自定位掩码 + `160×160` 局部峰值三尺度子目标网络 `GlobalTopologicalSubgoalNetV2` + `clear_head` | **160 局 7 面板 `156/160 (97.50%)`**（薄墙贴角专项 `23/24`、全图跨区 `31/32`、两张用户贴角卡死截图原位正反向 **`4/4`**） | 锁步验证（实时由 `v23` 统一晋升） |

---

## 2. 主页精选 `20.0 FPS` 一镜到底实机闭环演示（50ms 逐拍无抽帧）

> 以下四段代表作与[扩展演示画廊（共 12 段 `.webp`）](docs/showcase/README.md)均按 `20.0 FPS`（`50 ms/帧` 仿真步长 `1:1` 原速无抽帧）实机闭环录制：左栏为 `960×540` 旁路合成第一人称画面与实时按键遥测，右栏为模型基于 `224×224` 零敌标小地图的公开自定位轨迹、三尺度预测子目标与视线锥。

### 2.1 [Stage N5 在线 PPO (`v27`)] 实弹活靶规避对枪 + 青绿友军协同突破 + 下包守包获胜（`9.90s`）

![Stage N5 在线PPO实弹对抗规避、友军协同突破与爆能器下包获胜](docs/showcase/media/hero-04-n5-ppo-livefire-evasion-ally-entry.webp)

*▲ 面对 Tier-2 实弹回击守军与包后回防敌人，智能体通过纯三维视觉青绿掩码识别突破队友防友伤（`atk_ally_entry` 评测 `12/12 = 100%`），融合受击红边感知与横移急停爆头清点，完成 `4.0s` 下包并反杀回防赢下回合。同种子纯 BC vs 在线 PPO 左右同屏实弹生死对照见 [画廊第 1 节](docs/showcase/README.md#1-同种子-ab-实弹归因对照stage-n4-纯-bc-v25-vs-stage-n5-在线-ppo-v27)。*

### 2.2 [Stage N4 9D 全回合 (`v25`)] 跨区回防未知包位纯 3D 视觉寻包 + `3.5s` 半程遇袭反杀续拆（`12.35s`）

![Stage N4 跨区回防未知包位纯3D视觉寻包与拆包中途遇袭反杀续拆](docs/showcase/media/hero-03-v25-retake-visual-spike-ambush-defuse.webp)

*▲ 严格不提供任何爆能器坐标（`plant_spot_xz = None`）：回防智能体进点急停击毙驻守敌兵后，仅凭第一人称画面搜索地面发光 `SpikeFx` 按住交互键拆包；读条刚过 `3.5s` 半程检查点时遭遇树屋侧翼突袭，瞬时松键急停反杀偷袭者，随后自动回到自身拆包站位从 `3.5s` 半程无缝续拆至 `7.0s` 获胜（`Panel N4-3` `23/24 = 95.83%`）。*

### 2.3 [Stage N3 纯视觉排点 (`v24`)] 官方留出 3-Bot 多角度连续排点 + `100%` 反向急停锁头 + 无缝续行（`15.00s`）

![Stage N3 纯视觉连续清除3名守角与晃身敌人并无缝续行抵达终点](docs/showcase/media/hero-02-v24-multi-angle-clear-headlock-continue.webp)

*▲ 官方留出评测题 `n3_eval_003_b3`（小地图零敌标）：沿途连续遭遇横向晃身（`jiggle`）、定点架枪（`hold`）与远端晃身共 3 名敌兵，每次均先触发纯本体反向急停（`< 1.485 m/s` 精准阈值内射击占比 `100.0%`）爆头清除，清敌后俯仰角自动归平并无缝交接导航抵达终点。*

### 2.4 [Stage `v23` 视移解耦底盘] 架枪锁定咽喉口八向横拉探点 + 拐角出口自动预瞄切角（`9.25s`）

![Stage v23 视移解耦八向全向横移架枪与拐角自动预瞄](docs/showcase/media/hero-01-v23-omnidirectional-gaze-decoupled.webp)

*▲ 运行期 `0` 外部 A\*：前两段将准星持续钉死在 A 主道咽喉口（`hold_point`，行进全程平均准星误差仅 `1.30°`），脚下独立输出 `A / WA / SA / D / SD` 八向横移探点与退回掩体；第三段切换 `auto` 模式利用公开三尺度子目标曲率提前预瞄 A 树屋拐角出口切角到位。*

> **更多实机动态演示**：包括 **官方留出题同种子 `v25` 纯 BC（阵亡）vs `v27` 在线 PPO（双杀获胜）左右同屏对照**、`1v2` 双线实弹交叉火力架枪、`55HP` 无甲 + `25s` 极限读秒残局回防、进攻全流程下包守包、防守转点双波次拦截、`0.15s` 背向即刻倒退起步，以及 `v22` 隔垂直薄横墙/掩体方箱外摆与全图长距离半路换令，请点击查看 **[`docs/showcase/README.md`（完整 12 段高清 WebP 画廊）](docs/showcase/README.md)**。

---

## 3. 全栈零真值分层系统架构

```mermaid
flowchart TD
    subgraph PUB["严格公开玩家输入边界 (0 后台坐标 / 0 速度真值 / 0 敌方红点 / 0 爆能器坐标)"]
        RGB["280x150 第一人称 RGB + 玩家可见 HUD"]
        MM["224x224 北向纯净小地图 (spotted = null)"]
        PREV["自身上一拍已执行 9D 动作回执 + 公开回合意图"]
    end

    subgraph SPATIAL["高层空间自定位与三尺度子目标层 (0 运行期 A*)"]
        LOC["GPU 预计算小地图自定位器 (< 1 ms 掩码归一化互相关 + 720 向箭头 IoU)"]
        SUB["160x160 GlobalTopologicalSubgoalNetV2 (1.5m / 4.0m / 8.0m 局部峰值 DSNT + clear_head)"]
    end

    subgraph CHASSIS["v23 视移解耦全向战术步法底盘"]
        LOOK["双意图 LookSpec 解析器 (直道全向起步 / 拐角出口预瞄 / 架枪八向走位)"]
        NAV23["ConvLSTM + 36 维旋转协变双意图控制头 + 0.4586m LearnedParking"]
    end

    subgraph PERCEPT["v24 / v25 纯视觉交战与爆破回合感知层"]
        COMBAT["VisualCombatControllerNet (75x140 7通道 FPN + 64x64 准星中央凹 + GRU160)"]
        PROPRIO["ProprioCombatTracker (纯本体动作积分速度估计 + 反向急停门控 + 单窗在途 Smith 预测)"]
        ROUND["RoundVisualSpikeAndHudNet (3D 地面发光 SpikeFx 检测 + 可见读条/提示 HUD 识别)"]
    end

    subgraph RL["Stage N5 在线 PPO 实弹对抗决策层 (v26 / v27)"]
        VITAL["PublicVisualVitalityTracker (三边同时阶跃受击红边检测 + 残血/极限读秒 + 青绿友军防误伤掩码)"]
        PPO["TacticalDuelActorCriticNet (356 维公开状态残差 Actor-Critic + v25 BC 先验选择性 KL 信任域)"]
    end

    ACT["9D 离散-连续复合动作输出: forward(3), strafe(3), mod(3), yaw(9), pitch(9), jump(2), fire(2), reload(2), interact(2)"]

    MM --> LOC --> SUB
    SUB --> LOOK --> NAV23
    RGB --> COMBAT
    RGB --> ROUND
    RGB --> VITAL
    PREV --> PROPRIO
    PREV --> NAV23
    COMBAT --> PROPRIO
    NAV23 --> PPO
    PROPRIO --> PPO
    ROUND --> PPO
    VITAL --> PPO
    PPO --> ACT
```

### 严格信息隔离与防作弊工程红线

1. **物理级小地图净空**：C# 战术叠加层 [`TacticalGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/engine/overlay/TacticalGameplayMode.cs) 强制向小地图渲染器传入 `spotted: null`；实测正前方 `6m` 站立敌方 Bot 与空房间的小地图逐像素最大差值 `max_pixel_diff == 0`。
2. **未知包位纯视觉回防**：防守方跨区回防（`defender_retake`）任务中 `plant_spot_xz` 恒为 `None`，策略必须在抵达包点后通过第一人称三维视觉主动巡检并定位地面 `SpikeFx` 发光实体。
3. **纯本体动力学急停与受击感知**：策略不读取引擎 `velocity`、`hp` 或 `damage_taken` 数值；急停时机完全由 `ProprioCombatTracker` 对自身历史执行动作做阻尼动力学积分判定，受击压力由 HUD 边缘与内侧 `3px` 的三边同时阶跃对比度提取（对莲华古城赤陶暖色砂岩墙面保持 `0.0` 误触发）。
4. **反奖励作弊硬门审计（Anti-Reward-Hacking Gate）**：在线 PPO 晋升除考核回合胜率、存活率与 `K/D` 外，同时强制要求 **急停精准射击占比 `>= 85%`（实测 `99.19%`）**、**Stage N4 非开火三角色回归 `>= 88%`（实测 `95.83%`）** 与 **`0` 假完成**，杜绝“边跑边扫射碰运气”或“放弃拆下包刷存活率”的策略退化。

---

## 4. 全阶段量化评测基准与可复现证据链

| 阶段 / 检查点身份 | 评测面板与样本规模 | 核心量化结果 | 实时吞吐 / 延迟与动作质量审计 | 研发日志与脱敏证据 JSON |
| --- | --- | --- | --- | --- |
| **`R130` (`v20-v17`)**<br/>单区连续目标纯学习导航通关 | `old-train16` + `new-train48` + 留出 `dev16`（共 80 局） | `old` **`16/16`** · `new` **`48/48`**（保 R54 `42/42`）· `dev` **`15/16 (93.75%)`**（保 `e40` `13/13`） | 最长停顿 `0.80s <= 3.0s`，最大转角 `308.0° <= 360°`，`0` 假到达，`0` 规则介入 | [WL-20261210-E03](docs/worklog/2026-12-10.md#wl-20261210-e03) · [R01–R130 总结](docs/research/navigation-direct-goal-r130-summary-20261210.md) · [证据 JSON](docs/worklog/evidence/navigation-20261210/r130-stat-turn-head0-straight-cruise-antiphase-gate-v20-v17.json) |
| **`v21` (`R131`) -> `v22` (`R132`)**<br/>全图 `2,012.1 m²` 防摆头与薄墙外摆 | 7 套全图与薄墙贴角三维闭环面板（共 160 局） | **`156/160 = 97.50%`**（走廊与跨厚墙 104 局 `max_lr_flips=0`，薄墙拐角 `23/24`，全图跨区 `31/32`） | `1.5m` 外摆子目标中位误差 `0.179m`，`clear_head` 通视门控准确率 `100.0%`，`0` 假到达 | [WL-20261210-E04](docs/worklog/2026-12-10.md#wl-20261210-e04) · [WL-20261210-E05](docs/worklog/2026-12-10.md#wl-20261210-e05) · [证据 JSON](docs/worklog/evidence/navigation-20261210/r132-full-lotus-thinwall-corner-peeloff-v22.json) |
| **`v23` (`R134`)**<br/>视移解耦全向八方战术步法底盘 | 160 局回归 + `NAV-07` 32 局 + 拐角预瞄/背向起步 24 局 + 实时 8 局（共 224 局） | **总严格到达 `223/224 = 99.55%`**（160 局回归 **`160/160`**、`NAV-07` **`31/32`**、拐角/背向 **`24/24`**、实时 **`8/8`**） | 行进平均准星偏差 **`1.30°`**，非 `W` 八向步法占比 **`99.0%`**，背向起步中位 **`0.15s`**；实时 **`19.89 Hz`**、推理 P50/P95 **`23.20 / 32.47 ms`** | [WL-20261211-E01](docs/worklog/2026-12-11.md#wl-20261211-e01) · [WL-20261211-E02](docs/worklog/2026-12-11.md#wl-20261211-e02) · [证据 JSON](docs/worklog/evidence/navigation-20261211/r134-omnidirectional-gaze-decoupled-realtime-v23.json) |
| **Stage N3：`v24` (`R135`)**<br/>全图排点 + 纯视觉急停点射 + 续行 | 纯导航回归 50 局 + 多路线 1–3 Bot 清点 56 局 + 实时 8 局（共 114 局） | **总达标 `112/114 = 98.25%`**（纯导航 **`50/50`**、未见清点续行 **`54/56 = 96.43%`**、击毙 `109/112` Bot、实时 **`8/8`**） | 急停精准射击 **`198/198 = 100.0%`**，全清敌局续行到达 **`54/54 = 100.0%`**，空区误开火 **`0` 发**；实时 **`19.93 Hz`**，`0` 审计错误 | [WL-20261211-E03](docs/worklog/2026-12-11.md#wl-20261211-e03) · [证据 JSON](docs/worklog/evidence/navigation-20261211/r135-tactical-visual-combat-clear-continue-v24.json) |
| **Stage N4：`v25` (`R136`)**<br/>9D 攻防清点下包 / 架枪 / 盲寻拆包 | 进攻下包守包 24 局 + 防守转点架枪 16 局 + 跨区回防盲寻拆包 24 局 + 实时 9 局（共 73 局） | **总达标 `69/73 = 94.52%`**（进攻 `22/24`［下包 `24/24`］、防守 **`16/16 满分`**、回防盲寻拆包 **`23/24 = 95.83%`**、实时 **`8/9 = 88.89%`**） | `RoundVisualSpikeAndHudNet` 爆能器视觉识别率 `98.4%`、HUD 识别率 `100.0%`；9D 实时 **`19.81 Hz`**，`0` 假完成，`0` 审计错误 | [WL-20261211-E04](docs/worklog/2026-12-11.md#wl-20261211-e04) · [证据 JSON](docs/worklog/evidence/navigation-20261211/r136-tactical-round-plant-hold-retake-defuse-v25.json) |
| **Stage N5：`v27` (`R137–R138`)**<br/>实弹对抗 + 友军协同 + 8 引擎在线 PPO | 未见实弹对抗 48 局配对 A/B + N4 回归 24 局 + 实弹实时 8 局（共 80 局 + 48 局基线对照） | **实弹 48 局胜率 `43/48 = 89.58%`**（友军突破 **`12/12`**、残血读秒 **`11/12`**、实弹偷袭回防 **`11/12`**、交叉火力 `9/12`），N4 回归 **`23/24 = 95.83%`** | 存活率 **`91.67%`**，**`K/D = 19.00` (`76/4`)**，急停精准射击 **`99.19%`**；实弹实时 **`5/8 (62.50%)`** @ **`19.98 Hz`**，`0` 审计错误 | [WL-20261211-E05](docs/worklog/2026-12-11.md#wl-20261211-e05) · [证据 JSON](docs/worklog/evidence/navigation-20261211/r137-r138-livefire-ppo-tactical-closed-loop-v27.json) |

### Stage N5 同种子配对实弹进化消融表（`n5_livefire_eval48` + `n5_livefire_realtime8`）

| 对比策略版本 | 48 局实弹胜率 | 48 局存活率 | 总击杀 / 阵亡 (`K/D`) | 场均承受伤害 | 急停精准射击率 | `20Hz` 实弹实时胜率 (`rt8`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v25` 纯行为克隆基线（Stage N4 Pure BC） | `36/48 (75.00%)` | `37/48 (77.08%)` | `69 / 11 (6.273)` | `27.2 HP` | `99.14%` | `0/8 (0.00%)` |
| `v26` 首轮 8 引擎在线 PPO（`R137`，8 轮 × 16 局） | `41/48 (85.42%)` | `42/48 (87.50%)` | `74 / 6 (12.333)` | `18.6 HP` | `99.16%` | — |
| **`v27` 弱项归因定向课程在线 PPO（`R138`，晋升模型）** | **`43/48 (89.58%)`** | **`44/48 (91.67%)`** | **`76 / 4 (19.000)`** | **`15.4 HP`** | **`99.19%`** | **`5/8 (62.50%) @ 19.98 Hz`** |

---

## 5. 六大核心算法与系统工程突破（R01–R138 实证沉淀）

1. **终端死区掩码隔离与自回归多头梯度解耦（`R98–R130`）**
   - **问题归因**：到达圈内（`<= 0.4586m`，已由 `LearnedParking` 独立接管）残留的 `20,696` 个终端 `NOOP` 停车帧通过共享表示与 KL 蒸馏反向外溢至 `[0.46m, 1.85m]` 进近包络，引发 `0.5009m` 处差 `0.9 mm` 早停及转向残差 `1 <-> 7` 猎振。
   - **工程解法**：严格按非终端监督掩码对齐进近 `Head 0`，并将静止转身保护与直行巡航反相极限环门控正交隔离（[`goal_forward_yaw_residual.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/goal_forward_yaw_residual.py)），在零接触 `dev` 轨迹前提下一次打通 80 局锁步分级门。
2. **`160×160` 局部峰值三尺度子目标网络替代运行期 A\*（`v21–v22`，`R131–R132`）**
   - **问题归因**：传统全局 Soft-Argmax（DSNT）在面对包点对称方箱或垂直薄横墙的双模态绕行热图时，会将左右两条合法路径求期望平均到箱体/墙体正中央导致撞墙死锁。
   - **工程解法**：构建 `5×5` 邻域局部峰值窗口 DSNT + 直线无碰撞通视头 `clear_head`（准确率 `99.98%`）+ 短弦高绕行率硬样本分层挖掘，使 `1.5m` 外摆子目标在全图 `2,012.1 m²` 留出集上的中位误差压缩至 **`0.158m`**，彻底摆脱运行期图搜索。
3. **显式双意图 `LookSpec` 根治视移耦合多模态坍缩（`v23`，`R133–R134`）**
   - **问题归因**：纯巡航数据训练的策略隐式假设“移动方向 == 准星方向”，在架枪横拉、掩体退步或拐角预瞄时会产生严重动作平均或先原地转身再起步的战术硬直。
   - **工程解法**：将归一化移动子目标与公开视线意图 `LookSpec` 解耦编码为 36 维旋转协变双意图特征（含 `1x/2x` 八向谐波与视移夹角），配合滞回稳定八向 `WASD` 分解，实现 **`99.0%` 非 `W` 八向机动下 `1.30°` 准星锁定精度**与 **`0.15s` 背向即刻起步**。
4. **纯本体反向急停与未知包位纯 3D 视觉寻包续拆（`v24–v25`，`R135–R136`）**
   - **问题归因**：《无畏契约》步枪移动射击存在巨大弹道散布惩罚，且 `HFov=103°` 平视时 `< 2.37m` 地面爆能器会落出视口下缘导致贴身丢目标。
   - **工程解法**：`ProprioCombatTracker` 仅凭自身历史动作积分估计水平速度并输出反向急停制动指令，达成 **`198/198 = 100.0%` 静止精准射击**；回防近点自适应维持 `-13° ~ -19°` 俯仰视场，兼顾贴身爆能器视觉追踪与前方突袭敌兵头胸视野，并在遇袭反杀后回到自身记忆拆包位按 `3.5s` 半程检查点续拆。
5. **BC 先验选择性 KL 信任域与弱项课程多引擎在线 PPO（`v26–v27`，`R137–R138`）**
   - **问题归因**：在复杂多阶段长视界战术回合中直接运行无约束 PPO 极易遗忘拆下包交互与急停纪律；单进程渲染采样吞吐又会严重拖慢策略迭代。
   - **工程解法**：在单张云端 V100 上并行驱动 **8 个独立 GPU Xorg/Godot 渲染实例**采样实弹对抗轨迹，对 `TacticalDuelActorCriticNet` 施加针对 `v25` 战术先验的选择性 KL 信任域正则（`β = 0.06 -> 0.08`），并在首轮 `R137` 后自动定位最弱子类 `hold_crossfire` 执行 5 轮定向课程强化，将实弹 `K/D` 提升 **`3.03` 倍（`6.27 -> 19.00`）** 且保持 Stage N4 回归 `95.83%` 不退步。
6. **`20Hz` 单窗超前实时回路的在途动作 Smith 预测补偿与 `< 1 ms` GPU 预计算自定位（`Gate N5-3`）**
   - **问题归因**：在 `sequence-realtime-v1` 实时协议中，动作调度面向下一未来窗口 `[T+3, T+6)`，而当前观测 `obs(T)` 尚未渲染在途窗口 `[T, T+3)` 的视角旋转，导致连续瞄准指令双倍叠加（`2.0×` 增益），准星在敌头左右 `+4° <-> -4°` 持续极限环振荡（配对 `v25` 纯 BC 实弹实时胜率 `0/8`）；同时 CPU 滑窗模板自定位在交战全图搜索时峰值耗时达 `160 ms` 引发漏帧。
   - **工程解法**：① 引入零特权 **单窗在途动作 Smith 预测器**，从 `combat_net` 连续亚度级瞄准角中精确扣除 `_last_submitted_act9` 的在途偏航/俯仰增量并预演 `0.05s` 本体速度；② 构建 **`_CudaPrecomputedMinimapLocalizer`**，预计算全图静态掩码方差分母并以单次 GPU `F.conv2d` 将每帧自定位耗时从 `17–160 ms` 压缩至 **`< 1 ms`**，使实弹实时采样频率稳定在 **`19.98 Hz`**、胜率从 `0/8` 跃升至 **`5/8 (62.50%)`** 且 `0` 审计错误。

---

## 6. 仓库分支地图、关键源码索引与快速验证

### 6.1 多分支职责矩阵（严格遵守 `AGENTS.md`）

| 分支名称 | 分支职责与包含内容 | 默认运行入口边界 |
| --- | --- | --- |
| [`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211)<br/>[`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210) | **全栈纯学习导航与战术闭环源码分支**：包含 `v22 -> v23 -> v24(N3) -> v25(N4) -> v26/v27(N5 PPO)` 全部 PyTorch 策略与实时客户端、C# 战术回合/实弹叠加层、评测配置、可移植交互预览脚本与自包含单元测试 | 可移植预览入口 `scripts/preview_tactical_ppo_v26.py`（权重按需通过 `VALAB_PREVIEW_DIR` 挂载，不入 Git） |
| [`main`](https://github.com/wly-lizhong/valorant-agent-lab/tree/main) | **GitHub 默认主页与共享证据分支**：提供技术作品集主页、`docs/showcase/` 12 段 `20.0 FPS` 实机演示画廊、`docs/worklog/` 完整实验记录与脱敏证据 JSON | 保留原有基础环境源码不变 |
| [`windows-recorder`](https://github.com/wly-lizhong/valorant-agent-lab/tree/windows-recorder) | **Windows 原生录制与兼容试玩分支**：提供真人示范/纠错接管录制器与规则 A 兼容导航入口，同步共享演示画廊与工作记录 | `start_windows.cmd` 录制器与 `start_map_navigation.cmd` 默认规则 A 保持不变 |

### 6.2 核心源码与单测文件直达

- **神经网络策略与实时控制栈**：
  - Stage N5 在线 PPO + 三边阶跃生存感知 + 单窗 Smith 预测 + GPU `<1ms` 自定位：[`src/valorant_lab/navigation/hierarchical_v26_ppo.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v26_ppo.py)
  - Stage N4 9D 爆能器/HUD 双流视觉回合策略与 9D 实时审计客户端：[`src/valorant_lab/navigation/hierarchical_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v25.py)
  - Stage N3 双流 FPN/中央凹纯视觉锁敌与纯本体反向急停控制器：[`src/valorant_lab/navigation/hierarchical_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v24.py)
  - Stage `v23` 显式双意图 `LookSpec` 视移解耦全向八方步法底盘：[`src/valorant_lab/navigation/hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v23.py)
  - Stage `v22` 全图 `160×160` 局部峰值三尺度子目标分层导航：[`src/valorant_lab/navigation/hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/src/valorant_lab/navigation/hierarchical_v22.py)
- **Godot C# 战术回合与实弹对抗引擎叠加层**：
  - 爆能器 `4.0s` 安装 / `7.0s (3.5s 半程)` 拆包、实弹活靶 Fitts 瞄准射击、青绿友军推进与零敌标小地图隔离：[`engine/overlay/TacticalGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/engine/overlay/TacticalGameplayMode.cs)
  - 玩家可见回合倒计时、拆下包进度条与受击红边渐变 HUD：[`engine/overlay/PlayerHud.cs`](engine/overlay/PlayerHud.cs)
- **可移植本机交互预览启动器与自包含单元测试**：
  - 交互预览（支持 `--check-ui` / `--smoke-step`）：[`scripts/preview_tactical_ppo_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/scripts/preview_tactical_ppo_v26.py) · [`scripts/preview_tactical_round_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/scripts/preview_tactical_round_v25.py) · [`scripts/preview_tactical_combat_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/scripts/preview_tactical_combat_v24.py) · [`scripts/preview_hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/scripts/preview_hierarchical_v23.py)
  - 无外部 `.pt` 权重依赖的架构、反赤陶墙误报、急停门控与检查点往返单元测试：[`tests/test_tactical_v23_to_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/tests/test_tactical_v23_to_v26.py) · [`tests/test_navigation_hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/2974233469978669c9febcc9926a28508c2d8569/tests/test_navigation_hierarchical_v22.py)

### 6.3 快速运行自包含架构单元测试与交互预览

```bash
# 1. 检出完整战术闭环研发分支并运行自包含单元测试（无需下载大型 .pt 权重即可在 CPU 上秒级验证全部契约与网络往返）
git clone -b wly_tactical_closed_loop_20261211 https://github.com/wly-lizhong/valorant-agent-lab.git
cd valorant-agent-lab
python -m pytest tests/test_navigation_hierarchical_v22.py tests/test_tactical_v23_to_v26.py -q

# 2. 在已配置模型检查点目录（VALAB_PREVIEW_DIR）与 Godot 引擎的机器上启动 Stage N5 实弹对抗交互预览
python scripts/preview_tactical_ppo_v26.py --check-ui
python scripts/preview_tactical_ppo_v26.py
```

- **算力与存储分工规范**：遵循 [`AGENTS.md`](AGENTS.md) 与 [服务器资源约定](docs/server-resources.md)，多进程渲染采样、模型训练、全量三维闭环评估与高清 `.webp` 合成均在 Linux V100 云服务器隔离目录执行；低配 Windows 本机仅承担轻量单测、原生窗口交互预览与人工示范采集。

---

<details>
<summary><strong>展开查看 Windows 原生示范采集、Ubuntu 云端环境准备与早期阶段文档归档（2026-11 至 2026-12-07）</strong></summary>

### Windows 原生示范采集与规则 A 默认兼容入口

基于 [CA-VAL-AIM](https://github.com/Pyromesis/CA-VAL-AIM) v2.15.0 的视觉 FPS 智能体训练项目，使用莲华古城（Lotus）真实地图资源，运行独立训练器无需安装官方 VALORANT。

- **Windows 原生选关与纠错录制**：克隆 `windows-recorder` 分支后双击 `start_windows.cmd`（首次自动准备项目内 Godot、.NET、地图与 Python 依赖），详见 [Windows 本机采集指南](docs/windows-capture.md)、[真人示范录制操作规范](docs/recording-operation-standard.md) 与 [真实失败状态接管](docs/failure-takeover.md)。
- **Windows 默认小地图导航兼容入口**：`start_map_navigation.cmd` 默认保持规则导航 A 作为诊断与兼容基线，详见 [小地图导航说明](docs/navigation-minimap.md) 与 [能力接口正本](docs/navigation-to-gameplay-contract.md)。
- **Ubuntu 云服务器准备与图形渲染检查**：
  ```bash
  git clone -b windows-recorder https://github.com/wly-lizhong/valorant-agent-lab.git
  cd valorant-agent-lab
  bash scripts/setup_ubuntu.sh
  source .venv/bin/activate
  python scripts/assets.py install --archive assets/lotus-assets.zip \
    --sha256 479c756ee440f91dbaad8f9da649c7f671a0b3271605d33159d96971706d0727
  python scripts/bootstrap.py --maps-dir assets/maps-data-v2.15.0 --skip-build
  bash scripts/setup_cloud.sh
  pip install -r requirements-train.txt
  bash scripts/run_linux.sh doctor
  ```
- **历史阶段研究与架构文档索引**：
  - [第一阶段使用手册](docs/stage1-guide.md) · [云端工作流](docs/cloud-workflow.md) · [矩池云操作指南](docs/matpool.md) · [服务器资源与本机空间](docs/server-resources.md)
  - [连续视觉策略 BC](docs/sequence-policy.md) · [混合课程与失败诊断](docs/mixed-training-workflow.md) · [有界训练流程](docs/bounded-training-cycle.md) · [验证记录](docs/validation.md)
  - [导航到完整对局能力契约](docs/navigation-to-gameplay-contract.md) · [导航阶段计划](docs/navigation-stage-plan.md) · [R01–R130 纯学习导航阶段总结](docs/research/navigation-direct-goal-r130-summary-20261210.md)
  - [2026-12-06 历史资产归档](docs/artifacts/2026-12-06-model-archive.md) · [CS:GO 与具身智能参考](docs/research/reference-projects.md) · [系统设计](docs/research/system-design.md) · [数据与评估规范](docs/research/data-training-evaluation.md)

</details>
