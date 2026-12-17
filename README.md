# VALORANT Agent Lab — 纯视觉零真值全栈战术 FPS 具身智能体（零外部指令 BO24 整场自动模拟赛）

**在 `CA-VAL-AIM`（Godot 4 + .NET 8）莲华古城（Lotus，`2,012.1 m²` 真实三维碰撞与弹道物理）上从零构建的端到端分层视觉战术智能体：运行期彻底取消任何外部任务指令注入（`external_round_task_intent_injected == 0`），严格仅消费人类玩家可见的 `280×150` 第一人称 RGB（含可见赛事计分板/经济买枪 HUD）、`224×224` 零敌标北向友军小地图与自身上一拍已执行 10D 动作/连续鼠标回执（`0` 外部角色/包点指派、`0` 外部 A\* 路点、`0` 后台特权坐标/速度/血量/信用点/盲区敌兵/爆能器位置真值、`0` 规则脱困介入），完整打通“全图视移解耦八向步法 -> 纯视觉急停锁头清点续行 -> 9D 攻防下包/架枪/盲寻拆包 -> 8 并发引擎在线 PPO 实弹对抗 -> 拟人连续 USB-HID 键鼠 `60Hz` 子帧平滑与 2D 阴影死角切角 -> Stage `v29` 零外部指令 BO24（13 胜制 + 第 12 局半场自动换边 + `12:12` 加时）`3v3` 多武器经济整场自动模拟赛（16 场 BO24 `100%` 全胜、`1,508` 发实弹 `0` 友伤）”。**

[**浏览全部 18 段真 `60.0 FPS` / `20.0 FPS` 一镜到底零插帧实机演示画廊 ->**](docs/showcase/README.md) · [最新核查状态 (`STATUS.md`)](docs/worklog/STATUS.md) · [完整实验日志索引 (`R01–R141`)](docs/worklog/README.md) · [2026-12-15/17 `v29` BO24 整场自动赛记录](docs/worklog/2026-12-15.md#wl-20261215-e02)

> **分支边界说明（Windows 采集与兼容开发分支 `windows-recorder`）**：本分支保留原有 Windows 原生示范采集入口（`start_windows.cmd`）与默认规则 A 小地图导航入口（`start_map_navigation.cmd`）不变，同步全阶段技术概览、18 段真 `60.0 FPS` / `20.0 FPS` 实机闭环动态 `.webp` 演示画廊、共享工作记录与小型脱敏证据 JSON。`v22–v29` 全栈战术与零外部指令 BO24 整场自动赛神经网络策略、C# BO24 赛事经济与 `60Hz` 子帧平滑叠加层与单元测试完整发布于独立研发分支 [`wly_tactical_match_v29_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_match_v29_20261215) / [`wly_tactical_smooth_v28_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_smooth_v28_20261215) / [`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211) / [`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)（固定源码快照 [`15e0c68`](https://github.com/wly-lizhong/valorant-agent-lab/tree/15e0c6879e251d783c775aa00cbe1930b3b7c05e)）。

---

## 1. 核心能力与里程碑一眼总览

| 战术能力层级 | 代表模型 / 轮次 | 核心观测与控制机制（全程 0 特权真值） | 独立留出评测硬门成绩 | `20Hz` 实时控制与 `60Hz` 丝滑度 |
| --- | --- | --- | --- | --- |
| **Stage `v29`：零外部指令 BO24（13胜 + 半场换边）`3v3` 多武器经济整场自动模拟赛** | [`v29` (`R141`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v29_match.py) | **`0` 外部 `RoundTaskIntent` 注入** + 7子视窗×10头 `AutonomousMatchHudNet` + 无盲区友军小地图提取原位填灰 + 四层零友伤护盾 + 7模态 `AutonomousMatchCommanderNet` + 10D 存活保枪/四武器射速自适应 | **16 场 BO24 锦标赛 `16/16 (100.0%)` 全胜**（回合 `208/281 = 74.02%`，进攻 `80.13%`）、**`166,911` 帧 HUD `99.75%`**、**`337` 局买枪 `100%` 合规**、小队拾包接管 **`15/16 (93.75%)`**、小地图伤亡跨区回防 **`15/16 (93.75%)`**、**`1,508` 发实弹 `0` 友伤** | **跨 `538,860` 个 `60Hz` 子帧 `>4.5°` 跳变 `0` 次**、抽搐率 **`0.0473%`**、急停精准 **`99.80%`**；`20Hz` 原速连续 R12->R13 半场换边 **`8/8 (100%)`** @ **`19.91 Hz`** |
| **Stage `v28`：拟人连续 HID 键鼠 `60Hz` 平滑底盘 + 2D 阴影死角切角 PPO** | [`v28` (`R139–R140`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v28_smooth.py) | 连续 `(dyaw, dpitch)` + Sigma-Delta USB-HID 计数 + C# `[0.32,0.36,0.32]` `60Hz` 子帧插值 + 本体运动学定位滤波 + 公开平面图 2D 阴影“近大远小”切角与拆包平视守口 | **N5 实弹 48 局 `45/48 (93.75%)`**（友军突破 `12/12`、交叉火力 `12/12`）、**死角老六 24 局 `22/24 (91.67%)`**（较 `v27` **`+33.34%`**）、N4 回归 **`23/24 (95.83%)`** | **抽搐率 `0.016%`（降 `322×`）**，`60Hz` `>4.5°` 跳变 **`0/130,953`**；实弹实时 **`13/16 (81.25%)`** @ **`19.98 Hz`**（防守/回防 `10/10`），推理 P95 **`29.41 ms`** |
| **Stage N5：实弹活靶对抗 + 友军协同 + 在线 PPO** | [`v27` (`R138`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v26_ppo.py) | 三边阶跃 HUD 受击感知 + 青绿友军掩码 + BC-KL 信任域锚定 8 引擎在线 PPO + 单窗在途动作 Smith 预测补偿 | **48 局实弹胜率 `89.58%`**（较纯 BC `+14.58%`）、存活率 **`91.67%`**、**`K/D = 19.00`**（`3.03×` 基线）、N4 回归 **`23/24 (95.83%)`** | **`5/8 (62.50%)`** vs 纯 BC `0/8`，中位 **`19.98 Hz`**，`0` 审计错误 |
| **Stage N4：9D 全回合清点下包 / 架枪 / 盲寻拆包** | [`v25` (`R136`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v25.py) | 9D 动作空间解锁交互键 + `RoundVisualSpikeAndHudNet` 纯 3D 视觉寻包（回防 `plant_spot=None`）+ `3.5s` 半程遇袭反杀续拆 | **64 局锁步三角色 `61/64 (95.31%)`**（进攻下包守包 `22/24`、防守架枪 **`16/16 满分`**、跨区盲寻回防拆包 **`23/24`**） | **`8/9 (88.89%)`** @ **`19.81 Hz`**，`0` 假完成，`0` 审计错误 |
| **Stage N3：排点移动 + 纯视觉急停点射 + 续行** | [`v24` (`R135`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v24.py) | 双流 `75×140` FPN + `64×64` 准星中央凹锁敌网络 + 纯本体速度积分 `ProprioCombatTracker` 反向急停门控 | **114 局总达标 `112/114 (98.25%)`**：纯导航 `50/50`（`0` 误开火）、56 局 1–3 Bot 清点 **`54/56 (96.43%)`**、**急停精准射击 `100.0%`**、清敌续行 **`100.0%`** | **`8/8 (100.0%)`** @ **`19.93 Hz`**，`1` 发爆头秒杀，`0` 误开火 |
| **全向步法底盘：移动方向与准星视线解耦** | [`v23` (`R134`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v23.py) | 双意图 `LookSpec` + 36 维旋转协变特征 + 三姿态（直道全向起步 / 拐角出口预瞄 / 架枪八向走位） | **224 局总严格到达 `223/224 (99.55%)`**：160 局 7 面板回归 **`160/160 满分`**、`NAV-07` **`31/32`**（行进准星误差 **`1.30°`**）、背向 `0.15s` 即刻起步 **`24/24`** | **`8/8 (100.0%)`** @ **`19.89 Hz`**，推理 P95 **`32.47 ms`** |
| **全图拓扑基础：防蹭角与隔薄墙三尺度导航** | [`v22` (`R132`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v22.py) | `79,676` 格贴墙单层自定位掩码 + `160×160` 局部峰值三尺度子目标网络 `GlobalTopologicalSubgoalNetV2` + `clear_head` | **160 局 7 面板 `156/160 (97.50%)`**（薄墙贴角专项 `23/24`、全图跨区 `31/32`、两张用户贴角卡死截图原位正反向 **`4/4`**） | 锁步验证（实时由 `v23` 统一晋升） |

---

## 2. 主页精选真 `60.0 FPS`（`16.67ms` 逐物理帧零插帧）& `20.0 FPS` 实机闭环演示

> **真物理帧率声明**：下方 `2.1–2.5` 五段 `v29` / `v28` 实机演示均在 Godot C# 引擎每拍 `16.67ms` 物理子步末尾直接捕获 `1:1` 原生帧（**`60.0 FPS`，`contiguous_60hz_ticks == true`，`0` 事后插帧**）；`2.6–2.7` 及[完整 18 段演示画廊](docs/showcase/README.md)其余历史阶段录像按 `20.0 FPS`（`50 ms/帧`）逐拍录制。Stage `v29` 运行期 `0` 外部任务指令注入，仅消费玩家可见屏幕与零敌标友军小地图。

### 2.1 [真 `60.0 FPS` `v29` BO24 半场自动换边] 一镜到底第 12 局防守收官 -> 半场自动互换（`DEF -> ATK`）-> 第 13 局 `$800` 手枪局轻甲突破（`9.00s` / `540` 连续物理帧）

![Stage v29 60FPS一镜到底第12局防守收官至第13局半场自动攻防互换与800信用点手枪局轻甲突破](docs/worklog/evidence/navigation-20261215/v29-60fps-halftime-sideswap-r12-to-r13-pistol-entry.webp)

*▲ 全程 `0` 外部任务指令注入（`seed=969504`）：第 12 局防守结算后引擎自动触发半场攻防互换并重置 `$800` 手枪局；`AutonomousMatchHudNet` 纯视觉感知阵营翼板由 `DEF` 翻转为 `ATK` 与 `BUY PHASE` 横幅，自动清空旧回合空间/位姿记忆、购入 `Light Shield ($400)` 并持 `Classic` 随队突破（16 场 BO24 **`16/16 = 100.0%` 全胜**，`20Hz` 原速半场换边 **`8/8 = 100.0%`**）。*

### 2.2 [真 `60.0 FPS` `v29` 小地图伤亡自主跨区回防] 捕捉异侧队友阵亡蓝紫 `×` -> 自主横穿连接区回防 -> 急停清点与纯 3D 视觉寻包拆包（`9.00s` / `540` 连续物理帧）

![Stage v29 60FPS零外部指令防守小地图队友阵亡驱动自主跨区回防与纯3D视觉寻包拆包获胜](docs/worklog/evidence/navigation-20261215/v29-60fps-minimap-casualty-autonomous-crossmap-retake.webp)

*▲ 无任何外部包点或角色指令（`seed=959482`）：驻防 A 区期间通过 `PublicMinimapTeamTracker` 在零敌标小地图上识别 B 点队友阵亡蓝紫 `×` 与 `SPIKE PLANTED` 横幅，自主切入 `DEF_RETAKE` 横穿连接区突入 B 点，急停爆头清除守包敌兵（全部 `353` 回合 `1,508` 发实弹 **`0` 友伤**），再纯视觉锁定地面 `SpikeFx` 平视守口完成 `7.0s` 拆包（专项胜率 **`15/16 = 93.75%`**）。*

### 2.3 [真 `60.0 FPS` `v29` 半起翻盘与存活保枪] `$2350` 自主购入 `Spectre + 轻甲` 翻盘 -> 跨入下局 `BuyPhase` 保留存活武器零废买（`8.50s` / `510` 连续物理帧）

![Stage v29 60FPS跨回合2350半起Spectre冲锋枪短点翻盘与下一回合存活保留武器零重复购买](docs/worklog/evidence/navigation-20261215/v29-60fps-economy-vandal-save-and-spectre-force-turnaround.webp)

*▲ 一镜到底跨越第 4 -> 5 局（`seed=939262`）：`$2350` 半起局纯视觉读取信用点自主购入 `Spectre ($1600) + Light Shield ($400)` 以 4 连发静止短点（`Spectre` 急停精准率 **`288/288 = 100.0%`**）赢下回合；进入下一局 `BuyPhase` 后识别手中存活保留武器与护甲，严格输出 `BUY=NONE` 零浪费重买（`337` 回合经济买枪合规率 **`100.00%`**）。*

### 2.4 [真 `60.0 FPS` 同种子对照] `v27` 离散档位阶梯抖动阵亡 vs `v28` `60Hz` 拟人连续鼠标死角切角反杀（`3.40s` / `204` 连续物理帧）

![Stage v27离散抖动阵亡 vs v28 60Hz连续鼠标丝滑死角切角反杀同屏对照与实时角速度示波器](docs/worklog/evidence/navigation-20261215/v28-60fps-paired-v27-jitter-vs-v28-smooth-livefire.webp)

*▲ 同一留出死角蹲守老六题 `v28_pie_ev_att_A_000` + 底部实时 `60Hz dyaw` 角速度示波器：左屏 `v27` 离散 `9×9` 偏航呈锯齿脉冲且贴内墙冒进被击毙；右屏 `v28` 依托 `[0.32, 0.36, 0.32]` `60Hz` 子帧插值（`>4.5°` 跳变 **`0` 次**、抽搐率 **`0.016%` 降低 `322` 倍**）沿远端墙“近大远小”丝滑切角，露头即停爆头反杀老六（未见死角 24 局胜率 `58.33% -> 91.67%`）。*

### 2.5 [真 `60.0 FPS` `v28` 零特权阴影切角] 2D 阴影边界“近大远小”主动搜角 -> 秒停爆头老六 -> `4.0s` 下包清场（`9.00s` / `540` 连续物理帧）

![Stage v28 60FPS零特权2D阴影边界死角切角反杀老六与下包守包全流程](docs/worklog/evidence/navigation-20261215/v28-60fps-blind-corner-pieslice-counterkill.webp)

*▲ 全程 `0` 敌方位置真值：右栏金色扇区为 `PublicShadowMapClearer` 在公开 `160×160` 静态平面图上实时投射的 2D 可见多边形，品红射线为开启中的未见阴影前沿切线；智能体外摆拉开切角半径揪出墙后深蹲实弹老六瞬时急停击毙，随后平滑进点下包并反杀回防敌军。*

### 2.6 [Stage N3 纯视觉排点 (`v24`)] 官方留出 3-Bot 多角度连续排点 + `100%` 反向急停锁头 + 无缝续行（`15.00s` @ `20.0 FPS`）

![Stage N3 纯视觉连续清除3名守角与晃身敌人并无缝续行抵达终点](docs/showcase/media/hero-02-v24-multi-angle-clear-headlock-continue.webp)

*▲ 官方留出评测题 `n3_eval_003_b3`（小地图零敌标）：沿途连续遭遇横向晃身（`jiggle`）、定点架枪（`hold`）与远端晃身共 3 名敌兵，每次均先触发纯本体反向急停（`< 1.485 m/s` 精准阈值内射击占比 `100.0%`）爆头清除，清敌后俯仰角自动归平并无缝交接导航抵达终点。*

### 2.7 [Stage `v23` 视移解耦底盘] 架枪锁定咽喉口八向横拉探点 + 拐角出口自动预瞄切角（`9.25s` @ `20.0 FPS`）

![Stage v23 视移解耦八向全向横移架枪与拐角自动预瞄](docs/showcase/media/hero-01-v23-omnidirectional-gaze-decoupled.webp)

*▲ 运行期 `0` 外部 A\*：前两段将准星持续钉死在 A 主道咽喉口（`hold_point`，行进全程平均准星误差仅 `1.30°`），脚下独立输出 `A / WA / SA / D / SD` 八向横移探点与退回掩体；第三段切换 `auto` 模式利用公开三尺度子目标曲率提前预瞄 A 树屋拐角出口切角到位。*

> **更多实机动态演示**：包括 **`v28` `60FPS` 拆包同时抬头平视架死咽喉口反杀续拆**、**同种子 `v25` 纯 BC vs `v27` 在线 PPO 实弹同屏对照**、Stage N5 青绿友军突破与 `1v2` 双线交叉火力架枪、`55HP` 无甲 + `25s` 极限读秒残局回防、Stage N4 跨区盲寻续拆及 `v22` 隔薄横墙外摆与全图长距换令，请点击查看 **[`docs/showcase/README.md`（完整 18 段高清 WebP 画廊）](docs/showcase/README.md)**。

---

## 3. 全栈零真值分层系统架构

```mermaid
flowchart TD
    subgraph PUB["严格公开玩家输入边界 (0 外部任务指令注入 / 0 后台坐标 / 0 速度与经济真值 / 0 敌方红点)"]
        RGB["280x150 第一人称 RGB + 可见 BO24 赛事计分板/经济买枪 HUD"]
        MM["224x224 北向友军小地图 (敌方 spotted = null 零红点)"]
        PREV["自身上一拍已执行 10D 动作与连续 look_deg 回执"]
    end

    subgraph CMD["v29 零外部指令整场赛事感知与自主战术指挥层"]
        HUDNET["AutonomousMatchHudNet (7 视窗 × 10 头纯视觉阵营/阶段/经济/存活/枪械/爆能器识别, 99.75%)"]
        TEAM["PublicMinimapTeamTracker (友军青点/橙环/蓝紫阵亡×/金包提取 + 2px 地板灰原位修复 + 半场换边记忆重置)"]
        MAC["AutonomousMatchCommanderNet (7 模态自主攻防/拾包接管/跨区回防指挥 + 10D 存活保枪滚动投票买枪)"]
    end

    subgraph SPATIAL["高层空间滤波与零特权 2D 阴影切角层 (0 运行期 A*)"]
        LOC["融合 GPU 小地图自定位 + KinematicMinimapPoseFilter (0 单帧 >0.45m 跳变)"]
        SUB["160x160 GlobalTopologicalSubgoalNetV2 (1.5m / 4.0m / 8.0m 局部峰值 DSNT + clear_head)"]
        SHAD["PublicShadowMapClearer (公开平面图 2D 视线多边形 + 近大远小远墙外摆 + 门廊唇口切线保持)"]
    end

    subgraph CHASSIS["v23 视移解耦全向步法 + HumanInputStabilizer 防抽搐包络"]
        LOOK["双意图 LookSpec 解析器 (直道全向起步 / 阴影死角切角 / 拆包平视守口)"]
        NAV23["ConvLSTM + 36 维旋转协变双意图控制头 + 150ms/250ms 保持与 0ms 松键急停"]
    end

    subgraph PERCEPT["v24 / v25 纯视觉交战与爆破回合感知层 (FP32 TorchScript 融合)"]
        COMBAT["VisualCombatControllerNet (75x140 7通道 FPN + 64x64 准星中央凹 + GRU160)"]
        PROPRIO["ProprioCombatTracker (纯本体动作积分速度估计 + 反向急停门控 + 在途连续视角 Smith 预测)"]
        ROUND["RoundVisualSpikeAndHudNet (3D 地面发光 SpikeFx 寻包/拾包 + 可见读条/提示 HUD 识别)"]
    end

    subgraph RL["Stage N5 / v28 / v29 四层零友伤多武器射速控制与连续 USB-HID 60Hz 子帧输出层"]
        VITAL["PublicVisualVitalityTracker + 四层零友伤护盾 (3D Z-buffer 祖母绿包络 + 2D 小地图射界锥, 1508 发 0 友伤)"]
        PPO["TacticalDuelActorCriticNetV28 (364 维公开状态残差 Actor-Critic + 四类武器脉冲/短点射速自适应)"]
        HID["ContinuousHIDMouseController (Sigma-Delta USB-HID mouse_dx/dy + C# [0.32,0.36,0.32] 60Hz 子帧插值 + 10D 买枪输出)"]
    end

    RGB --> HUDNET --> MAC
    MM --> TEAM --> LOC --> SUB --> SHAD --> LOOK --> NAV23
    TEAM --> MAC
    MAC --> SUB
    MAC --> LOOK
    RGB --> COMBAT --> PROPRIO
    RGB --> ROUND
    RGB --> VITAL
    TEAM --> VITAL
    PREV --> PROPRIO
    PREV --> LOC
    PREV --> NAV23
    NAV23 --> PPO
    PROPRIO --> PPO
    ROUND --> PPO
    VITAL --> PPO
    SHAD --> PPO
    MAC --> HID
    PPO --> HID
```

### 严格信息隔离与防作弊工程红线

1. **零外部任务指令注入与物理级小地图敌标净空**：Stage `v29` 运行期彻底移除外部 `RoundTaskIntent`（`external_round_task_intent_injected == 0`），攻防身份、半场第 13 局换边、买枪配装、跟随突破/拾取掉落爆能器与异侧跨区回防 `100%` 由屏幕像素自主推导；C# [`FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/FullMatchGameplayMode.cs) 与 [`TacticalGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/TacticalGameplayMode.cs) 强制对敌方传入 `spotted: null`，`PublicShadowMapClearer` **仅读取公开 `160×160` 静态地图地板掩码**计算几何视线遮挡前沿。
2. **未知包位纯视觉回防、掉落包接管与四层零友伤纪律**：跨区回防与队友阵亡掉包接管均不接收任何 `spike_world_pos` 真值，策略仅凭小地图公开友军伤亡/金包图标与第一人称 3D `SpikeFx` 自主寻包；融合 3D Z-buffer 祖母绿友军全身包络与 2D 小地图无条件射界锥，在 `353` 个 `3v3` 实弹回合、`1,508` 发击发中达成 **`0` 友军误伤**。
3. **纯本体动力学急停、定位滤波与受击感知**：策略不读取引擎 `velocity`、`position`、`hp`、`credits` 或 `damage_taken` 数值；急停时机与小地图运动学滤波完全由 `ProprioCombatTracker` 对自身历史动作做阻尼动力学积分驱动，受击压力由 HUD 边缘三边同时阶跃对比度提取（对赤陶砂岩墙面 `0.0` 误报）。
4. **反奖励作弊与拟人平滑硬门审计**：除考核整场 BO24 胜率外，同步强制审计 **高频抽搐率 `<= 0.10%`（`v29` 实测 `0.0473%`、`v28` 实测 `0.016%`）**、**`60Hz` 单帧视角跳变 `> 4.5°` 为 `0`（`v29` 实测 `0 / 538,860`）**、**经济买枪合规率 `100.0%`（`337/337`）**、**四武器急停精准射击占比 `99.80%`** 与 **`0` 友军误伤**。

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
| **Stage `v28` (`R139–R140`)**<br/>拟人连续 HID 键鼠 `60Hz` 平滑 + 2D 阴影死角切角 PPO | 盲区老六 24 局配对 A/B + N5 实弹 48 局 + N4 24 局 + 导航 82 局 + 实弹实时 16 局（共 194 局 + 24 局配对基线） | **N5 实弹 `45/48 = 93.75%`**（友军突破 **`12/12`**、交叉火力 **`12/12`**）、**盲区老六 `22/24 = 91.67%`**（vs `v27` `14/24 = 58.33%`）、N4 `23/24`、导航 `80/82`（减速复核 `81/82`） | **抽搐率 `0.016%`（降 `322×`）**，`60Hz` `>4.5°` 跳变 **`0/130,953`**（峰值 `4.32°`），定位 `>0.45m` 跳变 **`0`**，急停精准射击 **`100.0%`**；实弹实时 **`13/16 (81.25%)`** @ **`19.98 Hz`** / P95 **`29.41 ms`** | [WL-20261215-E01](docs/worklog/2026-12-15.md#wl-20261215-e01) · [证据 JSON](docs/worklog/evidence/navigation-20261215/r139-r140-continuous-smooth-pieslice-ppo-v28.json) |
| **Stage `v29` (`R141_v29`)**<br/>零外部指令 BO24（13胜 + 半场换边）`3v3` 多武器经济整场自动赛 | 16 场完整 BO24（281 回合）+ 32 局小队接管/小地图跨区回防 + 盲区老六 24 局 + `20Hz` 原速半场换边 8 组（共 353 回合，`0` 任务注入） | **BO24 整场胜率 `16/16 = 100.0%`**（回合 `208/281 = 74.02%`，进攻 `80.13%`）、半场换边 **`16/16`**、小队拾包接管 **`15/16 (93.75%)`**、小地图伤亡跨区回防 **`15/16 (93.75%)`**、盲区老六保留 **`22/24 (91.67%)`** | **`166,911` 帧 HUD 识别 `99.75%`**，**`337` 局经济买枪 `100%` 合规**（`133` 局保枪 `0` 重买），四武器急停精准 **`99.80%` (`1,505/1,508`)**，**`0` 友军误伤**；`538,860` 个 `60Hz` 子帧 `>4.5°` 跳变 **`0`**（抽搐率 **`0.0473%`**），`20Hz` 实时半场换边 **`8/8 (100%)`** @ **`19.91 Hz`** | [WL-20261215-E02](docs/worklog/2026-12-15.md#wl-20261215-e02) · [WL-20261215-P02](docs/worklog/2026-12-15.md#wl-20261215-p02) · [证据 JSON](docs/worklog/evidence/navigation-20261215/r141-autonomous-bo24-full-match-v29.json) |

### Stage N4 -> N5 -> `v28` 同分布实弹对抗与 `60Hz` 操控丝滑度进化总表

| 对比策略版本 | N5 48 局实弹胜率 | 未见死角老六 24 局胜率 | 键鼠高频抽搐率 | `60Hz` 单帧 `>4.5°` 跳变 | 急停精准射击率 | `20Hz` 实弹实时胜率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v25` 纯行为克隆基线（Stage N4 Pure BC） | `36/48 (75.00%)` | — | — | — | `99.14%` | `0/8 (0.00%)` |
| `v27` 离散 9×9 在线 PPO（Stage N5 `R138`） | `43/48 (89.58%)` | `14/24 (58.33%)` | `5.160%` | `958 / 16,047`（峰值 `12.0°`） | `99.19%` | `5/8 (62.50%)` |
| **`v28` 连续 HID `60Hz` 平滑 + 2D 阴影切角 PPO（`R140`）** | **`45/48 (93.75%)`** | **`22/24 (91.67%)`** | **`0.016%`（降 `322×`）** | **`0 / 130,953`（峰值 `4.32°`）** | **`100.00%`** | **`13/16 (81.25%) @ P95 29.4ms`** |

---

## 5. 八大核心算法与系统工程突破（R01–R141 实证沉淀）

1. **终端死区掩码隔离与自回归多头梯度解耦（`R98–R130`）**
   - **问题归因**：到达圈内（`<= 0.4586m`）残留的 `20,696` 个终端 `NOOP` 停车帧通过共享表示反向外溢至进近包络，引发 `0.5009m` 处早停及转向残差猎振。
   - **工程解法**：严格按非终端监督掩码对齐进近 `Head 0`，并将静止转身保护与直行巡航反相极限环门控正交隔离（[`goal_forward_yaw_residual.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/goal_forward_yaw_residual.py)），零接触 `dev` 一次打通 80 局锁步分级门。
2. **`160×160` 局部峰值三尺度子目标网络替代运行期 A\*（`v21–v22`，`R131–R132`）**
   - **问题归因**：全局 Soft-Argmax（DSNT）在包点对称方箱或垂直薄横墙的双模态绕行热图上会将左右路径平均到障碍正中央导致撞墙死锁。
   - **工程解法**：构建 `5×5` 邻域局部峰值窗口 DSNT + 直线通视头 `clear_head`（准确率 `99.98%`）+ 短弦高绕行率硬样本挖掘，使 `1.5m` 外摆子目标全图留出中位误差压缩至 **`0.158m`**。
3. **显式双意图 `LookSpec` 根治视移耦合多模态坍缩（`v23`，`R133–R134`）**
   - **问题归因**：纯巡航数据隐式假设“移动方向 == 准星方向”，在架枪横拉或掩体退步时产生动作平均或原地转身硬直。
   - **工程解法**：将移动子目标与公开视线意图 `LookSpec` 解耦编码为 36 维旋转协变特征，实现 **`99.0%` 非 `W` 八向机动下 `1.30°` 准星锁定精度**与 **`0.15s` 背向即刻起步**。
4. **纯本体反向急停与未知包位纯 3D 视觉寻包续拆（`v24–v25`，`R135–R136`）**
   - **问题归因**：步枪移动射击存在巨大弹道散布惩罚，且 `HFov=103°` 平视时 `< 2.37m` 地面爆能器会落出视口下缘。
   - **工程解法**：`ProprioCombatTracker` 仅凭自身历史动作积分估计速度并输出反向急停制动指令；回防近点自适应俯仰追踪地面 `SpikeFx`，遇袭反杀后按 `3.5s` 半程检查点续拆。
5. **BC 先验选择性 KL 信任域与弱项课程多引擎在线 PPO（`v26–v27`，`R137–R138`）**
   - **问题归因**：长视界多阶段回合中无约束 PPO 易遗忘拆下包交互与急停纪律。
   - **工程解法**：单张 V100 并行驱动 **8 个独立 GPU Godot 实例**采样实弹对抗轨迹，施加针对 `v25` 先验的选择性 KL 信任域正则与弱项定向课程，在保住 Stage N4 `95.83%` 的同时大幅拉升实弹对抗胜率与 `K/D`。
6. **`20Hz` 单窗超前实时回路的在途动作 Smith 预测补偿与 FP32 TorchScript 融合加速（`v27–v28`）**
   - **问题归因**：`sequence-realtime-v1` 中 `obs(T)` 尚未渲染在途窗口 `[T, T+3)` 的旋转，未补偿会导致瞄准增益翻倍振荡；Python 逐层调度又会推高 `P95` 延迟。
   - **工程解法**：单窗 Smith 预测器精确扣除在途 `executed_look_deg`，配合预热后外层 `torch.jit.trace`（误差 `7.6e-6`）与融合单次 GPU SGEMV 自定位（`~2.1ms`），将实弹实时推理 `P95` 压至 **`29.41 ms`**、胜率提升至 **`13/16 (81.25%)`**。
7. **拟人连续 USB-HID `60Hz` 最小加加速度子帧插值与零特权 2D 阴影边界盲区切角（`v28`，`R139–R140`）**
   - **问题归因**：离散 `9×9` 视角档位在 `60Hz` 原生画面上呈阶梯跳帧，`20Hz` 无约束键鼠切换引发 `5.16%` 抽搐，且拐角贴内墙直冲极易被死角老六架死。
   - **工程解法**：C# 引擎按 `[0.32, 0.36, 0.32]` 在 `3` 个 `16.67ms` 物理 Tick 内平滑插值连续视角并同步生成 Sigma-Delta USB-HID `(mouse_dx, mouse_dy)`；`HumanInputStabilizer` 以 `150ms/250ms` 保持窗口结合 `0ms` 松键归中急停将抽搐率压缩 **`322` 倍至 `0.016%`**；`PublicShadowMapClearer` 在公开平面图上投射 2D 视线阴影多边形驱动“近大远小”外摆切角与拆包平视守口，将未见死角老六胜率从 `58.33%` 拉升至 **`91.67%`**。
8. **零外部指令 BO24 整场纯屏幕 HUD/友军小地图状态推断与四层零友伤多武器协同架构（`v29`，`R141`）**
   - **问题归因**：真实整场 BO24 对局无任何外部脚本告知攻防身份、第 13 局半场换边、信用点买枪预算或敌方主攻包点，且小地图渲染友军青点/阵亡标记会污染模板自定位，多队友同向冲锋与包后驻守更极易发生走火友伤。
   - **工程解法**：构建 7 子视窗 × 10 头 `AutonomousMatchHudNet`（`166,911` 在线帧准确率 **`99.75%`**）驱动跨回合/半场记忆自动重锚定与 `337/337`（`100%`）零废买存活保枪经济决策；`PublicMinimapTeamTracker` 先无盲区提取友军青点/橙环/蓝紫阵亡 `×`/金包再做 `2px` 地板灰原位修复，自主触发掉落包拾取接管、非共线大夹角（`107°–131°`）交叉火力守包与异侧跨区回防；结合 3D Z-buffer 祖母绿全身包络与 2D 小地图无条件射界锥四层护盾，在 **16 场 BO24 `16/16 (100%)` 全胜**与 **`1,508` 发四类武器实弹击发**中实现 **`0` 友军误伤**。

---

## 6. 仓库分支地图、关键源码索引与快速验证

### 6.1 多分支职责矩阵（严格遵守 `AGENTS.md`）

| 分支名称 | 分支职责与包含内容 | 默认运行入口边界 |
| --- | --- | --- |
| [`wly_tactical_match_v29_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_match_v29_20261215)<br/>[`wly_tactical_smooth_v28_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_smooth_v28_20261215)<br/>[`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211)<br/>[`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210) | **全栈纯学习导航、战术闭环与零外部指令 BO24 整场自动赛源码分支**：包含 `v22 -> v23 -> v24(N3) -> v25(N4) -> v26/v27(N5 PPO) -> v28(60Hz Smooth HID + 2D Shadow Pie-Slice) -> v29(Zero-Intent BO24 Full-Match)` 全部 PyTorch 策略与实时客户端、C# BO24 赛事经济与 `60Hz` 子帧平滑叠加层、评测配置、可移植交互预览脚本与自包含单元测试 | 可移植预览入口 `scripts/preview_tactical_match_v29.py`（权重按需通过 `VALAB_PREVIEW_DIR` 挂载，不入 Git） |
| [`main`](https://github.com/wly-lizhong/valorant-agent-lab/tree/main) | **GitHub 默认主页与共享证据分支**：提供技术作品集主页（置顶 Stage `v29` 零外部指令 BO24 真 `60.0 FPS` 逐物理帧 `.webp` 实机演示）、`docs/showcase/` 18 段演示画廊、`docs/worklog/` 完整实验记录与脱敏证据 JSON | 保留原有基础环境源码不变 |
| [`windows-recorder`](https://github.com/wly-lizhong/valorant-agent-lab/tree/windows-recorder) | **Windows 原生录制与兼容试玩分支**：提供真人示范/纠错接管录制器与规则 A 兼容导航入口，同步共享 18 段 `60.0 FPS` 演示画廊与工作记录 | `start_windows.cmd` 录制器与 `start_map_navigation.cmd` 默认规则 A 保持不变 |

### 6.2 核心源码与单测文件直达

- **神经网络策略与实时控制栈**：
  - Stage `v29` 零外部指令 BO24 赛事 HUD 十头识别、无盲区友军小地图提取原位填灰、四层零友伤护盾、7模态自主指挥与 10D 多武器经济整场策略：[`src/valorant_lab/navigation/hierarchical_v29_match.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v29_match.py)
  - Stage `v28` 拟人连续 USB-HID 鼠标控制、运动学定位滤波、防抽搐包络、零特权 2D 阴影死角切角与 364D 在线 PPO：[`src/valorant_lab/navigation/hierarchical_v28_smooth.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v28_smooth.py)
  - Stage N5 在线 PPO + 三边阶跃生存感知 + 单窗 Smith 预测 + GPU `<1ms` 自定位：[`src/valorant_lab/navigation/hierarchical_v26_ppo.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v26_ppo.py)
  - Stage N4 9D 爆能器/HUD 双流视觉回合策略与 9D 实时审计客户端：[`src/valorant_lab/navigation/hierarchical_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v25.py)
  - Stage N3 双流 FPN/中央凹纯视觉锁敌与纯本体反向急停控制器：[`src/valorant_lab/navigation/hierarchical_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v24.py)
  - Stage `v23` 显式双意图 `LookSpec` 视移解耦全向八方步法底盘：[`src/valorant_lab/navigation/hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v23.py)
  - Stage `v22` 全图 `160×160` 局部峰值三尺度子目标分层导航：[`src/valorant_lab/navigation/hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/src/valorant_lab/navigation/hierarchical_v22.py)
- **Godot C# BO24 整场赛事经济、`60Hz` 子帧平滑与实弹对抗引擎叠加层**：
  - BO24（13胜制 + 第12局半场自动换边 + `12:12` 加时）信用点经济、10D 买枪商店、四类武器弹道与 `3v3` 小队战术状态机：[`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/FullMatchGameplayMode.cs) · [`engine/overlay/AgentBridge.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/AgentBridge.cs)
  - `[0.32, 0.36, 0.32]` `60Hz` 子帧连续视角插值、爆能器 `4.0s` 安装 / `7.0s (3.5s 半程)` 拆包、实弹活靶、青绿友军推进与零敌标小地图隔离：[`engine/overlay/TacticalGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/TacticalGameplayMode.cs) · [`engine/overlay/RealtimeActionSchedule.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/RealtimeActionSchedule.cs) · [`engine/overlay/AgentBridge.Navigation.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/AgentBridge.Navigation.cs) · [`engine/overlay/AgentBridge.Realtime.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/AgentBridge.Realtime.cs) · [`engine/overlay/GameSession.AgentLab.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/GameSession.AgentLab.cs)
  - 玩家可见 BO24 计分板/阵营翼板/信用点买枪栏、回合倒计时、拆下包进度条与受击红边渐变 HUD：[`engine/overlay/PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/engine/overlay/PlayerHud.cs)
- **可移植本机交互预览启动器、云端评测管线与自包含单元测试**：
  - 交互预览（支持 `--check-ui` / `--smoke-step`）：[`scripts/preview_tactical_match_v29.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_tactical_match_v29.py) · [`scripts/preview_tactical_smooth_v28.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_tactical_smooth_v28.py) · [`scripts/preview_tactical_ppo_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_tactical_ppo_v26.py) · [`scripts/preview_tactical_round_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_tactical_round_v25.py) · [`scripts/preview_tactical_combat_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_tactical_combat_v24.py) · [`scripts/preview_hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/preview_hierarchical_v23.py)
  - Stage `v29` 16 并发 V100 训练/四门闭环评测与真 `60.0 FPS` 实机录制管线：[`scripts/v29_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/v29_pipeline_cloud.py) · [`scripts/record_v29_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/scripts/record_v29_60fps_showcase_cloud.py)
  - 无外部 `.pt` 权重依赖的零特权观测隔离、友军小地图提取填灰、存活保枪经济投票、半场自动换边重置、`60Hz` 连续 HID 鼠标封顶与全栈网络往返单元测试：[`tests/test_tactical_v29_match.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/tests/test_tactical_v29_match.py) · [`tests/test_tactical_v28_smooth.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/tests/test_tactical_v28_smooth.py) · [`tests/test_tactical_v23_to_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/tests/test_tactical_v23_to_v26.py) · [`tests/test_navigation_hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/15e0c6879e251d783c775aa00cbe1930b3b7c05e/tests/test_navigation_hierarchical_v22.py)

### 6.3 快速运行自包含架构单元测试与交互预览

```bash
# 1. 检出完整 BO24 自动模拟赛研发分支并运行自包含单元测试（无需下载大型 .pt 权重即可在 CPU 上秒级验证全部契约与网络往返）
git clone -b wly_tactical_match_v29_20261215 https://github.com/wly-lizhong/valorant-agent-lab.git
cd valorant-agent-lab
python -m pytest tests/test_navigation_hierarchical_v22.py tests/test_tactical_v23_to_v26.py tests/test_tactical_v28_smooth.py tests/test_tactical_v29_match.py -q

# 2. 在已配置模型检查点目录（VALAB_PREVIEW_DIR）与 Godot 引擎的机器上启动 Stage v29 零外部指令 BO24 整场自动赛交互预览
python scripts/preview_tactical_match_v29.py --check-ui
python scripts/preview_tactical_match_v29.py
```

- **算力与存储分工规范**：遵循 [`AGENTS.md`](AGENTS.md) 与 [服务器资源约定](docs/server-resources.md)，多进程渲染采样、模型训练、全量三维闭环评估与真 `60.0 FPS` `.webp` 采集均在 Linux V100 云服务器隔离目录执行；低配 Windows 本机仅承担轻量单测、原生窗口交互预览与人工示范采集。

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
