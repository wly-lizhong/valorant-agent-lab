# VALORANT Agent Lab — 纯视觉零真值全栈战术 FPS 具身智能体（单一权重零图号四图三维泛化、三包点 `Haven`、三层战术道具与脊髓背闪 BO24 自动赛）

**在 `CA-VAL-AIM v2.15.0`（Godot 4 + .NET 8）四张真实三维碰撞地图（`Lotus` 莲华古城旋转石门 + `Ascent` 亚海悬城 `±4.75m` 跨层高台/深坑 + `Bind` 源工重镇水烟房 `0.55m` 窗台单向跃降 + `Haven` 隐世修所经典 `A / B / C` 三包点）上从零构建的端到端分层视觉战术智能体：以同一份单一统一权重 `checkpoint-tactical-multimap-3d-v31.pt` 统御全部四图，运行期彻底取消任何外部地图编号与任务指令注入（`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0`），严格仅消费人类玩家可见的 `280×150` 第一人称 RGB（含可见赛事计分板、`C/Q/E` 技能充能栏与 3D 视口飞来敌闪/烟/火）、`224×224` 零敌标北向友军小地图（四图实机 `spotted=null` `max_pixel_diff == 0`）与自身上一拍已执行 `11D` 动作/连续鼠标回执（`0` 外部图号/角色/包点指派、`0` 外部 A\* 路点、`0` 后台特权坐标/速度/血量/信用点/技能余量/盲区敌兵/爆能器位置真值、`0` 规则脱困介入），完整打通“全图视移解耦八向步法 -> 纯视觉急停锁头清点续行 -> 9D 攻防下包/架枪/盲寻拆包 -> 8 并发引擎在线 PPO 实弹对抗 -> 拟人连续 USB-HID 键鼠 `60Hz` 子帧平滑与阴影切角 -> Stage `v29` 零外部指令 BO24 多武器经济整场自动赛 -> Stage `v30` 三层战术道具（`C` 烟 / `E` 曲球闪 / `Q` 火球）与 `180ms` 脊髓级视觉背闪 -> Stage `v31` 单一统一权重四图三维泛化 BO24 自动赛（`156/156 = 100.00%` 纯屏幕第 0 帧识图、64 局四图三维导航 `98.44%`［俯仰误差 `2.202°`、旋转门 `4/4`、窗台蹲跳 `6/6`、`Haven` 三包点转点 `6/6`］、48 局四图三维道具挑战 `91.67%`［防闪 `100%`、`339` 次施放 `0` 友伤/`0` 友闪/`0` 自闪/`0` 友火］、16 场四图完整 BO24 `93.75%`、四图 `20Hz` 原速实时 `8/8 = 100.00%`）”。**

[**浏览全部 26 段真 `60.0 FPS` / `20.0 FPS` 一镜到底零插帧实机演示画廊 ->**](docs/showcase/README.md) · [**Stage `v31` 单权重四图三维架构专著 ->**](docs/research/v31-multimap-3d-elevation-architecture-20261220.md) · [Stage `v30` 三层战术道具专著](docs/research/v30-three-layer-utility-architecture-20261217.md) · [最新核查状态 (`STATUS.md`)](docs/worklog/STATUS.md) · [完整实验日志索引 (`R01–R149`)](docs/worklog/README.md) · [2026-12-20 `v31` 六门全通记录](docs/worklog/2026-12-20.md#wl-20261220-e01)

> **分支边界说明（Windows 采集与兼容开发分支 `windows-recorder`）**：本分支保留原有 Windows 原生示范采集入口（`start_windows.cmd`）与默认规则 A 小地图导航入口（`start_map_navigation.cmd`）不变，同步全阶段技术概览、Stage `v31` 单权重四图三维与 Stage `v30` 三层战术道具架构专著、26 段真 `60.0 FPS` / `20.0 FPS` 实机闭环动态 `.webp` 演示画廊、共享工作记录与小型脱敏证据 JSON。`v22–v31` 全栈战术、单一统一权重四图三维泛化（`Lotus + Ascent + Bind + 三包点 Haven`）、三层道具/脊髓背闪与零外部指令 BO24 整场自动赛神经网络策略、C# 四图三维与 `60Hz` 子帧平滑叠加层与单元测试完整发布于独立研发分支 [`wly_tactical_multimap_v31_20261220`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_multimap_v31_20261220) / [`wly_tactical_utility_v30_20261217`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_utility_v30_20261217) / [`wly_tactical_match_v29_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_match_v29_20261215) / [`wly_tactical_smooth_v28_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_smooth_v28_20261215) / [`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211) / [`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)（固定源码快照 [`0481c00`](https://github.com/wly-lizhong/valorant-agent-lab/tree/0481c00c3b04c2fd6172e5437a371a49056485af)）。

---

## 1. 核心能力与里程碑一眼总览

| 战术能力层级 | 代表模型 / 轮次 | 核心观测与控制机制（全程 0 特权真值） | 独立留出评测硬门成绩 | `20Hz` 实时控制与 `60Hz` 丝滑度 |
| --- | --- | --- | --- | --- |
| **Stage `v31`：单一统一权重零图号四图三维泛化（`Lotus + Ascent + Bind + 三包点 Haven [A/B/C]`）BO24 自动赛** | [`v31` (`R143–R149`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v31_multimap.py) | **`0` `map_id` / `0` 任务注入 / `0` 运行期 A\*** + `AutonomousMapRecognitionNet` & `0.18ms` 2D RFFT 四底图定位 + `72D` `-1e9` `Site C` 硬掩码宏观大脑 + 条件三维 `UniversalMapConditionedSubgoalNet`（`0.2873m`）+ 三维射线爆头线预瞄 + 窗台蹲跳稳枪/旋转门穿门微控 + 双轨零遗忘 `multimap_combat_net`（三维瞄准中位 `0.271°`） | **纯屏幕第 0 帧及全帧识图 `156/156 (100.00%)`**、**64 局未见四图三维导航 `63/64 (98.44%)`**（俯仰误差 **`2.202°`**、旋转门 **`4/4`**、`Bind` 跳窗 **`6/6`**、`Haven` 三包点转点 **`6/6`**）、**48 局四图三维挑战 `44/48 (91.67%)`**（防闪 **`9/9 = 100%`**、`339` 次施放 **`0` 友伤/`0` 友火/`0` 自火/`0` 友闪/`0` 自闪/`0` 抓Timing死**）、**16 场四图 BO24 `15/16 (93.75%)`**（半场换边 `16/16`、`350` 局经济 `100%`、`24.1万` 帧 HUD `99.913%`）、**`Lotus` 零遗忘 `18/20 (90.0%)`** | **跨 `731,280` 个 `60Hz` 子帧非闪避 `>4.5°` 跳变 `0` / 背闪 `>14.0°` 跳变 `0`**、抽搐率 **`0.0373%`**、急停精准 **`96.59%`**；**四图 `20Hz` 原速实时 `8/8 (100.0%)` 满分全通** @ **`19.86 Hz`**（`0` 审计错误） |
| **Stage `v30`：三层战术道具（`C`烟/`E`拐弯闪/`Q`火球）+ 脊髓级视觉背闪 BO24 自动赛** | [`v30` (`R142`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v30_utility.py) | **`0` 任务注入** + 8视窗×14头 `AutonomousUtilityMatchHudNet` + 3D色度正交敌闪检测 + **L1 武器优先余钱买道具大脑** + **L2 三道硬几何零误伤门** + **L3 `0.30s` 切枪横拉微控 & `180ms` P0 脊髓背闪旁路** | **48 局未见配对挑战 `46/48 (95.83%)`**（较同种子 `v29` `62.50%` **净增 `+33.33%`**，包后火球 **`12/12`**、敌闪反杀 **`12/12`**、**背闪免白 `12/12 = 100%`**）、**16 场 BO24 `16/16 (100%)` 全胜**（回合 `79.39%`、防守 `78.79%`）、**`303` 次施放 `0` 友闪/`0` 自闪/`0` 友火/`0` 抓Timing死**、**`310` 局经济 `100%` 合规**、**`148,015` 帧 14 头 HUD `99.974%`** | **跨 `446,823` 个 `60Hz` 子帧非闪避 `>4.5°` 跳变 `0` / 背闪 `>14.0°` 跳变 `0`**、抽搐率 **`0.0518%`**、急停精准 **`99.76%`**；`20Hz` 原速实时 **`7/8 (87.5%)`** @ **`19.81 Hz`**（`0` 审计错误） |
| **Stage `v29`：零外部指令 BO24（13胜 + 半场换边）`3v3` 多武器经济整场自动模拟赛** | [`v29` (`R141`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v29_match.py) | **`0` 外部 `RoundTaskIntent` 注入** + 7子视窗×10头 `AutonomousMatchHudNet` + 无盲区友军小地图提取原位填灰 + 四层零友伤护盾 + 7模态 `AutonomousMatchCommanderNet` + 10D 存活保枪/四武器射速自适应 | **16 场 BO24 锦标赛 `16/16 (100.0%)` 全胜**（回合 `208/281 = 74.02%`，进攻 `80.13%`）、**`166,911` 帧 HUD `99.75%`**、**`337` 局买枪 `100%` 合规**、小队拾包接管 **`15/16 (93.75%)`**、小地图伤亡跨区回防 **`15/16 (93.75%)`**、**`1,508` 发实弹 `0` 友伤** | **跨 `538,860` 个 `60Hz` 子帧 `>4.5°` 跳变 `0` 次**、抽搐率 **`0.0473%`**、急停精准 **`99.80%`**；`20Hz` 原速连续 R12->R13 半场换边 **`8/8 (100%)`** @ **`19.91 Hz`** |
| **Stage `v28`：拟人连续 HID 键鼠 `60Hz` 平滑底盘 + 2D 阴影死角切角 PPO** | [`v28` (`R139–R140`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v28_smooth.py) | 连续 `(dyaw, dpitch)` + Sigma-Delta USB-HID 计数 + C# `[0.32,0.36,0.32]` `60Hz` 子帧插值 + 本体运动学定位滤波 + 公开平面图 2D 阴影“近大远小”切角与拆包平视守口 | **N5 实弹 48 局 `45/48 (93.75%)`**（友军突破 `12/12`、交叉火力 `12/12`）、**死角老六 24 局 `22/24 (91.67%)`**（较 `v27` **`+33.34%`**）、N4 回归 **`23/24 (95.83%)`** | **抽搐率 `0.016%`（降 `322×`）**，`60Hz` `>4.5°` 跳变 **`0/130,953`**；实弹实时 **`13/16 (81.25%)`** @ **`19.98 Hz`**（防守/回防 `10/10`），推理 P95 **`29.41 ms`** |
| **Stage N5：实弹活靶对抗 + 友军协同 + 在线 PPO** | [`v27` (`R138`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v26_ppo.py) | 三边阶跃 HUD 受击感知 + 青绿友军掩码 + BC-KL 信任域锚定 8 引擎在线 PPO + 单窗在途动作 Smith 预测补偿 | **48 局实弹胜率 `89.58%`**（较纯 BC `+14.58%`）、存活率 **`91.67%`**、**`K/D = 19.00`**（`3.03×` 基线）、N4 回归 **`23/24 (95.83%)`** | **`5/8 (62.50%)`** vs 纯 BC `0/8`，中位 **`19.98 Hz`**，`0` 审计错误 |
| **Stage N4：9D 全回合清点下包 / 架枪 / 盲寻拆包** | [`v25` (`R136`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v25.py) | 9D 动作空间解锁交互键 + `RoundVisualSpikeAndHudNet` 纯 3D 视觉寻包（回防 `plant_spot=None`）+ `3.5s` 半程遇袭反杀续拆 | **64 局锁步三角色 `61/64 (95.31%)`**（进攻下包守包 `22/24`、防守架枪 **`16/16 满分`**、跨区盲寻回防拆包 **`23/24`**） | **`8/9 (88.89%)`** @ **`19.81 Hz`**，`0` 假完成，`0` 审计错误 |
| **Stage N3：排点移动 + 纯视觉急停点射 + 续行** | [`v24` (`R135`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v24.py) | 双流 `75×140` FPN + `64×64` 准星中央凹锁敌网络 + 纯本体速度积分 `ProprioCombatTracker` 反向急停门控 | **114 局总达标 `112/114 (98.25%)`**：纯导航 `50/50`（`0` 误开火）、56 局 1–3 Bot 清点 **`54/56 (96.43%)`**、**急停精准射击 `100.0%`**、清敌续行 **`100.0%`** | **`8/8 (100.0%)`** @ **`19.93 Hz`**，`1` 发爆头秒杀，`0` 误开火 |
| **全向步法底盘：移动方向与准星视线解耦** | [`v23` (`R134`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v23.py) | 双意图 `LookSpec` + 36 维旋转协变特征 + 三姿态（直道全向起步 / 拐角出口预瞄 / 架枪八向走位） | **224 局总严格到达 `223/224 (99.55%)`**：160 局 7 面板回归 **`160/160 满分`**、`NAV-07` **`31/32`**（行进准星误差 **`1.30°`**）、背向 `0.15s` 即刻起步 **`24/24`** | **`8/8 (100.0%)`** @ **`19.89 Hz`**，推理 P95 **`32.47 ms`** |
| **全图拓扑基础：防蹭角与隔薄墙三尺度导航** | [`v22` (`R132`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v22.py) | `79,676` 格贴墙单层自定位掩码 + `160×160` 局部峰值三尺度子目标网络 `GlobalTopologicalSubgoalNetV2` + `clear_head` | **160 局 7 面板 `156/160 (97.50%)`**（薄墙贴角专项 `23/24`、全图跨区 `31/32`、两张用户贴角卡死截图原位正反向 **`4/4`**） | 锁步验证（实时由 `v23` 统一晋升） |

---

## 2. 主页精选真 `60.0 FPS`（`16.67ms` 逐物理帧零插帧）& `20.0 FPS` 实机闭环演示

> **真物理帧率声明**：下方 `2.1–2.10` 及画廊共 **14 段** `v31` / `v30` / `v29` / `v28` 实机演示均在 Godot C# 引擎每拍 `16.67ms` 物理子步末尾直接捕获 `1:1` 原生帧（**`60.0 FPS`，`contiguous_60hz_ticks == true`，`0` 事后插帧**）；[完整 26 段演示画廊](docs/showcase/README.md)其余 12 段历史阶段录像按 `20.0 FPS`（`50 ms/帧`）逐拍录制。Stage `v31` 由**同一份单一统一权重**在 `external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0` 下跨四张真实 3D 地图闭环运行。

### 2.1 [真 `60.0 FPS` `v31` `Ascent` 三维高台封烟与仰角预瞄] 第 `0` 帧纯屏幕识图 -> `+4.25m A Heaven` 高台三维体积烟（`C`）-> 仰角三维爆头线预瞄急停占点（`5.40s` / `324` 连续物理帧）

![Stage v31 Ascent 60FPS 第0帧纯屏幕识图与+4.25m A Heaven高台三维封烟及仰角爆头线预瞄占点](docs/worklog/evidence/navigation-20261220/v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp)

*▲ 全程 `0` 外部 `map_id` 与任务指令注入（`seed=1030481`）：第 `0` 帧 `0.18ms` 2D RFFT 四底图频域定位器 `100%` 纯屏幕识别 `ascent`，掩体后向 `+4.25m A Heaven` 制高点投掷三维体积烟（`C`），沿三维高度场 $H_{\text{pub}}(x, z)$ 射线视界自动抬升仰角锁定三维爆头线（64 局四图三维导航首帧俯仰误差均值仅 **`2.202° <= 4.0°`**）并急停清点占领 A 包点！*

### 2.2 [真 `60.0 FPS` `v31` `Bind` 水烟房窗台蹲跳空降] `B Hookah (+2.40m)` 自主 `0.55m` 窗台蹲跳翻越 -> 空降 `+0.40m B Site` + `0.25s` 落地稳枪俯角清点（`8.25s` / `495` 连续物理帧）

![Stage v31 Bind 60FPS B Hookah +2.40m水烟房0.55m窗台自主蹲跳翻越空降+0.40m B包点与落地稳枪清点](docs/worklog/evidence/navigation-20261220/v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp)

*▲ 同一统一权重纯屏幕识别 `bind`（`seed=1011073`，运行期 `0` 次 A\*）：`UniversalMapConditionedSubgoalNet` 的 `jump_ledge_head` 感知 `0.55m` 窗台后由 `JumpLedgeSillMicroCoordinator` 驱动 `W + Jump + Crouch-Tuck` 跃出窗洞空降 `+0.40m B Site`，严守 `0.25s` 落地散布恢复锁后俯角爆头清点（`Bind` 跳窗 **`6/6 = 100%`**、挑战 **`12/12 = 100%`**、BO24 **`4/4 = 100%`**）！*

### 2.3 [真 `60.0 FPS` `v31` `Haven` 经典三包点自主博弈] 纯屏幕自动解锁 **`A / B / C` 三包点**三维雷达与 `Site C` 跨区战术道具残局清剿（`8.50s` / `510` 连续物理帧）

![Stage v31 Haven 60FPS 纯屏幕解锁经典A/B/C三包点雷达与Site C跨区战术道具残局博弈](docs/worklog/evidence/navigation-20261220/v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp)

*▲ 同一统一权重第 `0` 帧纯屏幕识别 `haven`（`seed=1031332`）并自动置位 `site_C_valid = 1` 解锁 `MultimapMacroCommanderNet` 的 `Site C` 战略槽位（二包点地图严格施加 `-1e9` 硬掩码零幻觉），实时维护 `A / B / C` 三包点高度阴影雷达并赢下 `Site C` 战术道具残局（`Haven` 三包点转点 **`6/6 = 100%`**、BO24 **`4/4 = 100%` 全胜**）！*

### 2.4 [真 `60.0 FPS` `v31` 双联屏机关与半场换边] 左屏 `Lotus` 旋转石门按钮激活（`act[8]=1`）穿门取包 + 右屏多图 BO24 `R12 -> R13` 半场自动换边（`6.70s` / `402` 连续物理帧）

![Stage v31 60FPS双联屏：左屏Lotus自主按按钮开启旋转石门穿门取包 + 右屏多图BO24第12至13局半场自动换边与余钱买道具](docs/worklog/evidence/navigation-20261220/v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp)

*▲ 左右双屏均为连续 `60Hz` 原生渲染帧：左屏自主抵近 `Lotus` 旋转石门开关输出 `act[8]=1`、等待门翼净空并穿门拾取封闭石室掉落金包（**`4/4 = 100%`**）；右屏在 `Ascent` BO24 跨越第 12 -> 13 局自动识别攻防互换并执行武器优先商店配装（16 场四图 BO24 半场换边 **`16/16 = 100%`**，`350/350` 局经济 **`100%` 合规**）！*

### 2.5 [真 `60.0 FPS` 同种子对照] `v29` 纯枪法直视敌闪全白阵亡 vs `v30` `180ms` 脊髓级 `60Hz` 甩头背闪免白瞬回爆头反杀（`3.00s` / `180` 连续物理帧）

![Stage v29纯枪法直视敌方FlashOrb全白阵亡 vs Stage v30脊髓级180ms 60Hz丝滑甩头背闪免白并瞬回预瞄爆头反杀](docs/worklog/evidence/navigation-20261217/v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp)

*▲ 同一留出敌闪突脸挑战种子（`seed=972116`）：左屏 `v29` 正面直视拐角飞出的冰青色 `FlashOrb` 被 `BlindOverlay` 全白致盲 `1.65s` 遭大拉击毙；右屏 `v30` 从 `280×150` 纯像素捕捉闪光球后绕过 L1/L2 直接触发第三层 P0 脊髓旁路，`200ms` 内按 `[0.32, 0.36, 0.32]` `60Hz` 丝滑转开 `136°`（单子帧 `<=12.24° <=14°`，`0` 外挂瞬移）达成 `Dodged` 零白屏，爆后瞬回预瞄角静止一发爆头反杀（敌闪突脸 **免全白率 `100.0%`**）！*

### 2.6 [真 `60.0 FPS` `v30` 三层协同进攻突破] 掩体后 `C` 封烟隔绝远端交叉火力 -> `E` 拐弯曲球闪致盲死角老六 -> `0.30s` 瞬切步枪同步横拉爆头下包（`9.00s` / `540` 连续物理帧）

![Stage v30 60FPS掩体后投掷C战术烟隔绝交叉火力与E曲球闪瞬爆致盲死角老六同步横拉清点下包](docs/worklog/evidence/navigation-20261217/v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp)

*▲ 全程 `0` 外部任务指令注入（`seed=971403`）：掩体后先投 `C` 相位体积烟（`4.1m` 球体）切断包点远端交叉枪线，再经 L2 `Gate L2-B/C` 实体墙厚校验零自闪向门后 `90°` 盲区投入 `E` 曲球闪，L3 微控制器在 `0.30s` 内极速重拔 `Vandal` 并在 `0.60s` 爆闪瞬间同步驱动横移键大拉爆头被闪白老六进点下包。*

### 2.7 [真 `60.0 FPS` `v30` 包后烈焰火球拒止强拆] 掩体后精确高抛 `Q` 火球覆盖爆能器（`3.40m` / `48 HP/s`）灼烧逼退双人强拆 + 静止急停收割（`8.05s` / `483` 连续物理帧）

![Stage v30 60FPS包后守包掩体后精确高抛Q烈焰火球覆盖爆能器地面灼烧逼退双人强拆并急停收割](docs/worklog/evidence/navigation-20261217/v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp)

*▲ 未见包后双人掩护强拆挑战（`seed=971744`）：L2 `Gate L2-B` 在公开地图上反解过肩高抛三维重力弹道，L3 前 `0.25s` 随动锁角跨越引擎 `0.22s` 出手前摇使 `HotHands` 火球正中爆能器展开熔岩火圈，不露身逼退并灼烧强拆敌兵（跨全评测 **`TeamMollyDamage = 0.0, SelfMollyDamage = 0.0`**）。*

### 2.8 [真 `60.0 FPS` `v29` 小地图伤亡自主跨区回防] 捕捉异侧队友阵亡蓝紫 `×` -> 自主横穿连接区回防 -> 急停清点与纯 3D 视觉寻包拆包（`9.00s` / `540` 连续物理帧）

![Stage v29 60FPS零外部指令防守小地图队友阵亡驱动自主跨区回防与纯3D视觉寻包拆包获胜](docs/worklog/evidence/navigation-20261215/v29-60fps-minimap-casualty-autonomous-crossmap-retake.webp)

*▲ 无任何外部包点或角色指令（`seed=959482`）：驻防 A 区期间通过 `PublicMinimapTeamTracker` 在零敌标小地图上识别 B 点队友阵亡蓝紫 `×` 与 `SPIKE PLANTED` 横幅，自主切入 `DEF_RETAKE` 横穿连接区突入 B 点，急停爆头清除守包敌兵并纯视觉锁定地面 `SpikeFx` 平视守口完成 `7.0s` 拆包。*

### 2.9 [真 `60.0 FPS` 同种子对照] `v27` 离散档位阶梯抖动阵亡 vs `v28` `60Hz` 拟人连续鼠标死角切角反杀（`3.40s` / `204` 连续物理帧）

![Stage v27离散抖动阵亡 vs v28 60Hz连续鼠标丝滑死角切角反杀同屏对照与实时角速度示波器](docs/worklog/evidence/navigation-20261215/v28-60fps-paired-v27-jitter-vs-v28-smooth-livefire.webp)

*▲ 同一留出死角蹲守老六题 `v28_pie_ev_att_A_000` + 底部实时 `60Hz dyaw` 角速度示波器：左屏 `v27` 离散 `9×9` 偏航呈锯齿脉冲且贴内墙冒进被击毙；右屏 `v28` 依托 `[0.32, 0.36, 0.32]` `60Hz` 子帧插值（`>4.5°` 跳变 **`0` 次**、抽搐率 **`0.016%` 降低 `322` 倍**）沿远端墙“近大远小”丝滑切角，露头即停爆头反杀老六。*

### 2.10 [真 `60.0 FPS` `v28` 零特权阴影切角] 2D 阴影边界“近大远小”主动搜角 -> 秒停爆头老六 -> `4.0s` 下包清场（`9.00s` / `540` 连续物理帧）

![Stage v28 60FPS零特权2D阴影边界死角切角反杀老六与下包守包全流程](docs/worklog/evidence/navigation-20261215/v28-60fps-blind-corner-pieslice-counterkill.webp)

*▲ 全程 `0` 敌方位置真值：右栏金色扇区为 `PublicShadowMapClearer` 在公开 `160×160` 静态平面图上实时投射的 2D 可见多边形，品红射线为开启中的未见阴影前沿切线；智能体外摆拉开切角半径揪出墙后深蹲实弹老六瞬时急停击毙，随后平滑进点下包并反杀回防敌军。*

> **更多实机动态演示**：包括 **`v30` / `v29` `60FPS` BO24 半场自动换边与 `$2350` `Spectre` 半起翻盘保枪**、**`v28` `60FPS` 拆包同时抬头平视架死咽喉口反杀续拆**、**Stage N3 连续 3-Bot 急停点射续行**、**Stage `v23` 视移解耦八向横移**、**同种子 `v25` 纯 BC vs `v27` 在线 PPO 实弹同屏对照**、Stage N5 友军突破与 `1v2` 交叉火力、Stage N4 跨区盲寻续拆及 `v22` 隔薄横墙外摆与全图长距换令，请点击查看 **[`docs/showcase/README.md`（完整 26 段高清 WebP 画廊）](docs/showcase/README.md)**。

---

## 3. 全栈零真值三层分级控制与单权重四图三维架构（详见 [`v31` 四图三维专著](docs/research/v31-multimap-3d-elevation-architecture-20261220.md) · [`v30` 三层道具专著](docs/research/v30-three-layer-utility-architecture-20261217.md)）

```mermaid
flowchart TD
    subgraph BASE0["底座 0 · 共享纯屏幕感知与本体状态底座 (0 特权真值 / 0 外部任务指令 / 敌点 spotted=null, max_pixel_diff == 0)"]
        RGB["280x150 第一人称 RGB 画面<br/>(顶部计分板 + 3D 视口 [20:130,:] + 底部 C/Q/E 技能栏 [134:148,82:124])"]
        MM["224x224 仅友军北向小地图<br/>(敌方强制 spotted=null 零红点)"]
        PREV["自身上一拍已执行 11D 动作与 60Hz look_deg 回执"]

        HUD14["AutonomousUtilityMatchHudNet<br/>(8 独立子视窗 × 14 头纯像素解码: 14.8万在线帧 99.974%, 4技能头 100%)"]
        VIS3D["FirstPersonVisualUtilityDetector + VisualUtilityPerceptionNet<br/>(3D 色度正交: 冰青敌闪 FlashOrb / 紫灰体积烟 / 赤红熔岩火圈 / 绯红敌轮廓)"]
        TEAM["PublicMinimapTeamTracker + KinematicMinimapPoseFilter<br/>(友军青点/橙环/蓝紫阵亡×/金包提取 + 2px 填灰 + <2.1ms GPU 自定位滤波)"]
        PROP["ProprioCombatTrackerV28 + RoundVisualSpikeAndHudNet<br/>(纯本体动力学急停积分 + 单窗 Smith 预测补偿 + 纯 3D SpikeFx 寻包)"]
    end

    subgraph L1["第一层 (顶层 · 秒/事件级) · 宏观战略大脑 Layer1MacroStrategyBrain"]
        ECON["武器优先 + 余钱买道具商店策略<br/>compute_optimal_v30_economy_and_utility_buy (310/310 局 100% 合规)"]
        CMDNET["MacroUtilityCommanderNet (60D Actor-Critic)<br/>跨区转点/回防 · 随队拾包接管 · 存活保枪 · 7 类高层技能触发意图 (WHEN & WHICH)"]
    end

    subgraph L2["第二层 (中层 · 200–500ms 空间几何级) · 空间、视线与投掷安全规划层 Layer2SpatialLineupSafetyPlanner"]
        TOPO["GlobalTopologicalSubgoalNetV2 (0 运行期 A*) + PublicShadowMapClearer (2D 阴影近大远小切角)"]
        G2A["硬门 Gate L2-A · 掩体安全与交火否决门 (视野见敌/受击/拆下包立即否决 -> 0/303 裸露抓Timing死)"]
        G2B["硬门 Gate L2-B · 公开平面图 3D 弹道与 50 束左右曲球轨迹求解器 (相位烟俯仰 + 高抛火球 + 拐角闪弧线)"]
        G2C["硬门 Gate L2-C · 零友闪 / 零自闪 / 零友火硬安全门 (实体墙厚校验 + 友军通视/前冲外推否决 -> 0 误伤)"]
    end

    subgraph L3["第三层 (底层 · 20Hz->60Hz 毫秒运动与本能反射级) · 运动连招与脊髓反射底盘 Layer3MotorAndReflexChassis"]
        REFLEX["脊髓级反射控制器 ② · VisualAntiFlashReflexController (最高抢占优先级 P0, 150–200ms)<br/>纯视觉捕捉敌方 FlashOrb -> 绕过 L1/L2 直接抢占 -> 60Hz [0.32,0.36,0.32] 丝滑甩头 136° 背闪免白 -> 爆后瞬回爆头"]
        COMBO["肌肉记忆连招微控制器 ① · UtilityComboMicroController (~0.85–1.15s)<br/>掩体急停瞄点 -> 单帧投掷+0.25s前摇随动锁角 -> 0.30s瞬切步枪 -> 0.60s闪爆同步横拉 (遇敌探头 0ms 紧急中断!)"]
        RIFLE["全向步法与四层零友伤急停射击底盘<br/>v23 视移解耦八向步法 + HumanInputStabilizer + 四层零友伤护盾 + TacticalDuelActorCriticNetV28 + C# 60Hz HID 输出"]
    end

    ACT11["11D 离散动作向量 (3,3,3,9,9,2,2,2,2, 9买枪/买技能, 5手持/投掷技能) + 连续 60Hz look_deg"]

    RGB --> HUD14
    RGB --> VIS3D
    RGB --> PROP
    MM --> TEAM
    PREV --> PROP
    PREV --> TEAM

    HUD14 --> ECON
    HUD14 --> CMDNET
    TEAM --> CMDNET
    VIS3D --> CMDNET

    CMDNET --> TOPO
    CMDNET --> G2A --> G2B --> G2C

    VIS3D ==>|"P0 毫秒级脊髓旁路抢占!"| REFLEX
    G2C -->|"SafeUtilityLineupPlan"| COMBO
    TOPO --> RIFLE
    PROP --> RIFLE
    ECON --> ACT11
    REFLEX ==> ACT11
    COMBO --> ACT11
    RIFLE --> ACT11
```

| 架构层级 | 时间尺度 / 优先级 | 核心职责边界 | 对应源码类（[`hierarchical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v30_utility.py)） |
| --- | --- | --- | --- |
| **底座 0：共享纯屏幕感知与本体底座** | 每拍 `50ms`（`< 1.8ms` 融合推理） | 8 独立子视窗 × 14 头赛事/技能 HUD 解码、3D 视口冰青敌闪/烟/火色度正交检测、零敌标友军小地图追踪原位填灰、纯本体运动学滤波与速度积分 | `AutonomousUtilityMatchHudNet` · `FirstPersonVisualUtilityDetector` · `PublicMinimapTeamTracker` · `KinematicMinimapPoseFilter` |
| **第一层（顶层）：宏观战略大脑** | 秒 / 事件级（`BuyPhase` + `>= 0.8s` 技能间隔） | 跨区转点/回防/拾包接管战略调度、**武器优先 + 余钱买道具经济学**（`C=$150, Q=$200, 2nd E=$250`）、7 类高层技能触发意图（`WHEN & WHICH`） | `Layer1MacroStrategyBrain` · `MacroUtilityCommanderNet` · `compute_optimal_v30_economy_and_utility_buy` |
| **第二层（中层）：空间与三道硬安全规划层** | `200–500ms` 空间几何级（`< 0.2ms`） | 三尺度拓扑子目标与 2D 阴影“近大远小”切角；对所有技能请求依次执行 **`Gate L2-A`（防裸露抓 Timing）、`Gate L2-B`（公开地图三维弹道与 50 束曲球弧线求解）、`Gate L2-C`（零友闪/零自闪/零友火硬否决）** | `Layer2SpatialLineupSafetyPlanner` · `SafeUtilityLineupPlan` · `GlobalTopologicalSubgoalNetV2` · `PublicShadowMapClearer` |
| **第三层（底层）：运动连招与脊髓反射底盘** | `20Hz` 决策 -> C# `60Hz`（`16.67ms` 子帧） | **P0 脊髓旁路**：敌闪突脸 `150–200ms` 绕过 L1/L2 丝滑甩头 `136°` 背闪免白并瞬回爆头；**P1 连招微控**：掩体瞄点 -> `0.25s` 前摇锁角投掷 -> `0.30s` 拔枪 -> `0.60s` 闪爆横拉；**P2 步枪底盘**：八向步法、急停点射与四层零友伤护盾 | `VisualAntiFlashReflexController` · `UtilityComboMicroController` · `ContinuousHIDMouseController` · `HumanInputStabilizer` |

### 严格信息隔离与防作弊工程红线

1. **零外部任务指令注入与物理级小地图敌标净空**：Stage `v30` / `v29` 运行期彻底移除外部 `RoundTaskIntent`（`external_round_task_intent_injected == 0`），攻防身份、第 13 局半场换边、武器+技能配装、跟随突破/拾取掉落爆能器、异侧跨区回防、三技能投掷与敌闪规避 `100%` 由屏幕像素自主推导；C# [`FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.cs) 强制对敌方传入 `spotted: null`（实机敌兵贴脸晃身 12 帧小地图 `max_pixel_diff == 0`）。
2. **零友伤、零友闪、零自闪、零友火与零裸露抓 Timing 纪律**：`Layer2SpatialLineupSafetyPlanner` 通过三道硬安全几何门配合四层零友伤枪口护盾，在 `v30` 全评测 **`303` 次技能施放与 `1,228` 发实弹射击中达成 `0` 友军误伤、`0.0` 友/自火球灼烧、`0` 友/自曲球全白、`0` 裸露切道具阵亡**。
3. **纯本体动力学急停、定位滤波与色度正交视觉感知**：策略不读取引擎 `velocity`、`position`、`hp`、`credits`、`smoke_charges` 或敌方 `FlashOrb` 坐标；急停时机与小地图运动学滤波完全由 `ProprioCombatTracker` 对自身历史动作积分驱动，敌方突脸闪光球完全从 `280×150` 第一人称视口提取。
4. **反奖励作弊与拟人 `60Hz` 平滑硬门审计**：同步强制审计 **高频抽搐率 `<= 0.10%`（`v30` 实测 `0.0518%`、`v29` `0.0473%`、`v28` `0.016%`）**、**`60Hz` 非闪避单子帧转角 `> 4.5°` 为 `0`（`v30` `0 / 446,823`）**、**脊髓背闪手腕单子帧转角 `> 14.0°` 为 `0`（峰值 `12.24°`，彻底杜绝 `180°` 外挂式瞬移）**、**经济合规率 `100.0%`（`310/310`）** 与 **急停精准射击率 `99.76%`**。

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
| **Stage `v30` (`R142_v30`)**<br/>三层战术道具（`C`烟/`E`拐弯闪/`Q`火球）+ `180ms` 脊髓级视觉背闪 BO24 自动赛 | 48 局未见战术道具与敌闪同种子 `v30` vs `v29` 配对消融 + 16 场完整 BO24（262 回合）+ `20Hz` 原速实时 8 组（全程 `0` 任务注入，`spotted=null`） | **48 局未见挑战 `46/48 = 95.83%`**（vs 同种子 `v29` `30/48 = 62.50%`，**净增 `+33.33%`**：包后火球 **`12/12`**、敌闪反杀 **`12/12`**、**背闪免白 `12/12 = 100%`**）；**16 场 BO24 `16/16 = 100.0%` 全胜**（回合 **`208/262 = 79.39%`**、防守 **`78.79% [+12.39%]`**、半场换边 **`16/16`**） | **`148,015` 帧 14 头 HUD `99.974%`**（4 技能头 **`100%`**），**`310/310` 局经济 `100%` 合规**，**`303` 次施放 `0` 友闪/`0` 自闪/`0` 友火/`0` 自火/`0` 抓Timing阵亡**，急停精准 **`99.76%` (`1,225/1,228`)**，`0` 友伤；`446,823` 个 `60Hz` 子帧非闪避 `>4.5°` 跳变 **`0`** / 背闪 `>14.0°` 跳变 **`0`**（抽搐率 **`0.0518%`**），`20Hz` 实时 **`7/8 (87.5%)`** @ **`19.81 Hz`** | [架构专著](docs/research/v30-three-layer-utility-architecture-20261217.md) · [WL-20261217-E01](docs/worklog/2026-12-17.md#wl-20261217-e01) · [证据 JSON](docs/worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json) |
| **Stage `v31` (`R143–R149_v31`)**<br/>单一统一权重零图号四图三维泛化（`Lotus + Ascent + Bind + 三包点 Haven [A/B/C]`）BO24 自动赛 | 64 局未见四图三维导航/俯仰预瞄/跳窗/三包点转点/旋转门 + 48 局四图三维道具与敌闪挑战 + 16 场四图完整 BO24（282 回合）+ 20 局 `Lotus` 零遗忘回归 + 8 组四图 `20Hz` 原速实时（共 `156` 场，`0` `map_id` / `0` 任务注入 / `0` A\*） | **第 0 帧及全帧纯屏幕四图识图 `156/156 = 100.00%`**；**64 局三维导航 `63/64 = 98.44%`**（俯仰误差 **`2.202°`**、旋转门 **`4/4`**、`Bind` 跳窗 **`6/6`**、`Haven` 三包点转点 **`6/6`**）；**48 局四图挑战 `44/48 = 91.67%`**（防闪 **`9/9 = 100%`**）；**16 场四图 BO24 `15/16 = 93.75%`**（`Lotus 4/4`、`Ascent 3/4`、`Bind 4/4`、`Haven 4/4`，半场换边 **`16/16`**）；**`Lotus` 零遗忘 `18/20 = 90.00%`** | **`241,311` 帧 14 头 HUD `99.913%`**，**`350/350` 局经济 `100%` 合规**，**`339` 次施放 `0` 友伤/`0` 友闪/`0` 自闪/`0` 友火/`0` 自火/`0` 抓Timing阵亡**，急停精准 **`96.59%` (`1,445/1,496`)**；`731,280` 个 `60Hz` 子帧抽搐率 **`0.0373%`**、越界跳变 **`0`**，**四图 `20Hz` 原速实时 `8/8 (100.0%)` 满分** @ **`19.86 Hz`** | [四图三维专著](docs/research/v31-multimap-3d-elevation-architecture-20261220.md) · [WL-20261220-E01](docs/worklog/2026-12-20.md#wl-20261220-e01) · [证据 JSON](docs/worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json) |

### Stage `v31` 单一统一权重跨四张真实 3D 地图（含经典 `A / B / C` 三包点 `Haven`）分地图闭环成绩总表

| 地图（包点拓扑 / 关键三维地形） | 纯屏幕第 0 帧识图 | 未见三维导航 (`Gate V31-2`) | 未见三维道具与防闪挑战 (`Gate V31-3`) | 完整 `3v3` BO24 整场胜率 (`Gate V31-4`) | `20Hz` 原速实时 (`Gate V31-6`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`Lotus`（`A/B` · 旋转石门 `RevolvingDoor`）** | **`100.0%`** | **`16/16 (100.0%)`** · 石门取包 **`4/4`** | **`11/12 (91.67%)`** | **`4/4 (100.0%)`** (`13:4, 13:8, 13:2, 13:3`) | **`2/2 (100.0%)`** |
| **`Ascent`（`A/B` · `+4.25m Heaven` / `-4.75m B-Pit`）** | **`100.0%`** | **`16/16 (100.0%)`** · 跨 `9.00m` 高差 | **`11/12 (91.67%)`** | **`3/4 (75.0%)`** (`10:13, 13:2, 13:9, 13:11`) | **`2/2 (100.0%)`** |
| **`Bind`（`A/B` · `+2.40m Hookah -> 0.55m` 窗台单向跃降）** | **`100.0%`** | **`15/16 (93.75%)`** · 跳窗 **`6/6`** | **`12/12 (100.0%)`** | **`4/4 (100.0%)`** (`13:1, 13:3, 13:1, 13:1`) | **`2/2 (100.0%)`** |
| **`Haven`（经典 `A / B / C` 三包点 · `1-1-1` 布防与三区转点）** | **`100.0%`** | **`16/16 (100.0%)`** · 三区转点 **`6/6`** | **`10/12 (83.33%)`** | **`4/4 (100.0%)`** (`13:5, 13:8, 13:5, 13:1`) | **`2/2 (100.0%)`** |
| **单一统一权重四图总计（`R149_v31`）** | **`156/156 (100.00%)`** | **`63/64 (98.44%)`** · 俯仰 **`2.202°`** | **`44/48 (91.67%)`** · 防闪 **`9/9`** · **`0` 误伤** | **`15/16 (93.75%)`** · 半场 **`16/16`** · 经济 **`100%`** | **`8/8 (100.0%)` @ `19.86 Hz`** |

### Stage `v29`（纯枪法 `10D`）vs Stage `v30`（三层战术道具 + 脊髓视觉背闪 `11D`）48 局未见高压场景同种子配对消融总表

| 对比策略版本 | 48 局未见挑战总胜率 | 正交交叉火力 `crossfire` | `90°` 深死角老六 `deep_corner` | 包后双人强拆 `postplant_rush` | 敌闪突脸大拉 `enemy_flash` | 敌闪免全白率 (`Dodged`) | 友/自误闪 & 友/自误烧 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v29` 纯枪法 BO24 基线（`10D`, `R141`） | `30/48 (62.50%)` | `11/12 (91.67%)` | `9/12 (75.00%)` | `6/12 (50.00%)` | `4/12 (33.33%)` | `3/12 (25.00%)` | — |
| **`v30` 三层战术道具 + 脊髓背闪（`11D`, `R142`）** | **`46/48 (95.83%, +33.33%)`** | **`11/12 (91.67%)`** | **`11/12 (91.67%, +16.67%)`** | **`12/12 (100.0%, +50.00%)`** | **`12/12 (100.0%, +66.67%)`** | **`12/12 (100.0%, +75.00%)`** | **`0 / 303 (0.00%)`** |

### Stage N4 -> N5 -> `v28` 同分布实弹对抗与 `60Hz` 操控丝滑度进化总表

| 对比策略版本 | N5 48 局实弹胜率 | 未见死角老六 24 局胜率 | 键鼠高频抽搐率 | `60Hz` 单帧 `>4.5°` 跳变 | 急停精准射击率 | `20Hz` 实弹实时胜率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v25` 纯行为克隆基线（Stage N4 Pure BC） | `36/48 (75.00%)` | — | — | — | `99.14%` | `0/8 (0.00%)` |
| `v27` 离散 9×9 在线 PPO（Stage N5 `R138`） | `43/48 (89.58%)` | `14/24 (58.33%)` | `5.160%` | `958 / 16,047`（峰值 `12.0°`） | `99.19%` | `5/8 (62.50%)` |
| **`v28` 连续 HID `60Hz` 平滑 + 2D 阴影切角 PPO（`R140`）** | **`45/48 (93.75%)`** | **`22/24 (91.67%)`** | **`0.016%`（降 `322×`）** | **`0 / 130,953`（峰值 `4.32°`）** | **`100.00%`** | **`13/16 (81.25%) @ P95 29.4ms`** |

---

## 5. 十大核心算法与系统工程突破（R01–R149 实证沉淀）

1. **终端死区掩码隔离与自回归多头梯度解耦（`R98–R130`）**
   - **问题归因**：到达圈内（`<= 0.4586m`）残留的 `20,696` 个终端 `NOOP` 停车帧通过共享表示反向外溢至进近包络，引发 `0.5009m` 处早停及转向残差猎振。
   - **工程解法**：严格按非终端监督掩码对齐进近 `Head 0`，并将静止转身保护与直行巡航反相极限环门控正交隔离（[`goal_forward_yaw_residual.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/goal_forward_yaw_residual.py)），零接触 `dev` 一次打通 80 局锁步分级门。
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
9. **三层战术道具（`C` 烟雾 / `E` 拐弯闪 / `Q` 烈焰火球）零误伤安全几何规划与 `150–200ms` 脊髓级视觉背闪旁路架构（`v30`，`R142`）**
   - **问题归因**：纯步枪模型在正交双线交叉火力、`90°` 深死角老六、包后双人掩护强拆与敌方突脸闪光球大拉四大高压场景中存在物理级天花板；但直接把技能动作交给单层端到端网络极易引发裸露枪线切道具暴毙、闪白队友/自己、烧伤友军与买道具挤占主战步枪预算。
   - **工程解法**：构建与[架构专著](docs/research/v30-three-layer-utility-architecture-20261217.md) `1:1` 同构的“底座 0（14 头赛事/技能 HUD `99.974%` + 3D 色度正交敌闪检测）+ 第一层（武器优先余钱买道具 `310/310 = 100%` 合规 + 7 类高层技能意图）+ 第二层（`Gate L2-A` 掩体防抓 Timing + `Gate L2-B` 公开地图高抛弹道与 50 束左右曲球弧线求解 + `Gate L2-C` 实体墙厚与友军前冲外推零友闪/零自闪/零友火硬否决）+ 第三层（`0.25s` 前摇锁角与 `0.30s` 瞬切步枪爆闪横拉微控制器 ① + 绕过 L1/L2 的 `200ms` `60Hz` `136°` 手腕甩头背闪免白瞬回反杀脊髓旁路 ②）”，在 **48 局未见配对挑战将胜率从 `v29` 的 `62.50%` 拉升至 `95.83%`（`+33.33%`，背闪免白 `100%`、包后火球 `12/12`）**，并在 **16 场 BO24 `16/16 (100%)` 全胜与 `303` 次技能施放中达成 `0` 友闪、`0` 自闪、`0` 友火、`0` 裸露切道具阵亡**。
10. **单一统一权重零图号四图真实 3D 高低差、三包点掩码与双轨零遗忘泛化架构（`v31`，`R143–R149`）**
    - **问题归因**：从单图 `Lotus` 走向多图真实三维空间时同时面临五大鸿沟：① 零外部 `map_id` 下 `218×218` 空域 `im2col` 互相关耗时 `9.43ms` 挤爆 `20Hz` 预算；② 二包点与 `Haven` 三包点（`A/B/C`）动作空间维度异构；③ `±4.75m` 跨层高差、单向跳窗（`Bind B Hookah 0.55m` 窗台）与旋转石门（`Lotus RevolvingDoor`）几何耦合；④ 下沉深坑（`Ascent B -4.75m`）胸墙遮挡底座露出上半视口细长 `SpikeFx` 冰青冲天光柱引发伪敌闪自旋，以及开放窗洞曲球 `0.78s` 前摇+引信自闪；⑤ 跨四图红毯/高仰俯角重训视觉交战头极易破坏已锁定的 `Lotus` 急停手感。
    - **工程解法**：构建与[`v31` 四图三维架构专著](docs/research/v31-multimap-3d-elevation-architecture-20261220.md) `1:1` 同构的单权重架构——以 2D 实数 FFT（`_fft_cross_corr_2d`）将 `218×218` 核匹配从 `9.43ms` 压至 **`0.18ms`**（`156/156 = 100.00%` 第 0 帧识图）；以 10 通道条件化 `UniversalMapConditionedSubgoalNet`（有向测地线攀爬 $\le +1.25\,\text{m}$、空降不限，四图中位误差 **`0.2873m`**，运行期 `0` 次 A\*）配合射线视界三维爆头线预瞄（误差 **`2.202°`**）、`JumpLedgeSillMicroCoordinator`（`0.25s` 落地稳枪锁）与 `RevolvingDoorPassThroughCoordinator`（`4/4` 穿门取包）打通四图三维机动；在 `72D` `MultimapMacroCommanderNet` 中施加 `site_C_valid == 0 -> -1e9` 硬掩码无缝兼容二/三包点；以 `0.78s` 曲球 `88°` 背转护盾、顶缘/纵横比 `SpikeFx` 冲天光柱剔除与枪管正中心 `±10px` 无条件禁火锁实现全评测 `0` 友伤/`0` 误闪/`0` 伪闪自旋；保持 `model.combat_net` `100%` 冻结并精调专用四图三维 `multimap_combat_net`（`val_recall@0.72 = 98.87%`、难负例误报 **`0.00%`**、三维瞄准中位 **`0.271°`**），一次性打穿 `Gate V31-1` 至 `Gate V31-6` 全部六道硬门（含四图 `20Hz` 原速实时 **`8/8 = 100.00%`** 与 `Lotus` 零遗忘 **`18/20 = 90.00%`**）。

---

## 6. 仓库分支地图、关键源码索引与快速验证

### 6.1 多分支职责矩阵（严格遵守 `AGENTS.md`）

| 分支名称 | 分支职责与包含内容 | 默认运行入口边界 |
| --- | --- | --- |
| [`wly_tactical_multimap_v31_20261220`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_multimap_v31_20261220)<br/>[`wly_tactical_utility_v30_20261217`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_utility_v30_20261217)<br/>[`wly_tactical_match_v29_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_match_v29_20261215)<br/>[`wly_tactical_smooth_v28_20261215`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_smooth_v28_20261215)<br/>[`wly_tactical_closed_loop_20261211`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_tactical_closed_loop_20261211)<br/>[`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210) | **全栈纯学习导航、单一统一权重四图三维泛化（`Lotus + Ascent + Bind + 三包点 Haven`）、三层战术道具、脊髓级视觉背闪与零外部指令 BO24 整场自动赛源码分支**：包含 `v22 -> v23 -> v24(N3) -> v25(N4) -> v26/v27(N5 PPO) -> v28(60Hz Smooth HID + 2D Shadow Pie-Slice) -> v29(Zero-Intent BO24 Full-Match) -> v30(3-Layer Tactical Utility + Spinal Anti-Flash Reflex BO24) -> v31(Single-Checkpoint 4-Map 3D Elevation & 3-Site Haven BO24)` 全部 PyTorch 策略与实时客户端、C# 四图三维 BO24 赛事经济/`11D` 三技能/旋转石门与敌闪叠加层、公开四图静态高度张量、可移植四图交互预览脚本与自包含单元测试 | 可移植四图预览入口 `scripts/preview_tactical_multimap_v31.py`（`.pt` 权重与 `.glb`/`collision.json` 按需挂载，不入 Git） |
| [`main`](https://github.com/wly-lizhong/valorant-agent-lab/tree/main) | **GitHub 默认主页与共享证据分支**：提供技术作品集主页（置顶 Stage `v31` 单一统一权重四图三维真 `60.0 FPS` 逐物理帧 `.webp` 实机演示）、`docs/research/` 架构专著、`docs/showcase/` 26 段演示画廊、`docs/worklog/` 完整实验记录与脱敏证据 JSON | 保留原有基础环境源码不变 |
| [`windows-recorder`](https://github.com/wly-lizhong/valorant-agent-lab/tree/windows-recorder) | **Windows 原生录制与兼容试玩分支**：提供真人示范/纠错接管录制器与规则 A 兼容导航入口，同步共享 `v31` / `v30` 架构专著、26 段 `60.0 FPS` 演示画廊与工作记录 | `start_windows.cmd` 录制器与 `start_map_navigation.cmd` 默认规则 A 保持不变 |

### 6.2 核心源码与单测文件直达

- **神经网络策略与实时控制栈**：
  - Stage `v31` 单一统一权重零图号纯屏幕四图识图、`0.18ms` 2D RFFT 四底图定位、条件三维 `UniversalMapConditionedSubgoalNet`（`0` 运行期 A\*）、`72D` `A/B/[C]` 硬掩码宏观大脑、射线视界三维爆头线预瞄、窗台蹲跳/旋转门微控与双轨零遗忘 `multimap_combat_net` 策略：[`src/valorant_lab/navigation/hierarchical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v31_multimap.py) · [四图三维架构专著](docs/research/v31-multimap-3d-elevation-architecture-20261220.md)
  - Stage `v30` 共享纯屏幕 14 头 HUD/3D 色度正交敌闪感知底座（含下沉深坑 `SpikeFx` 冲天光柱抑制）、L1 武器优先余钱买道具战略大脑、L2 三道硬几何零误伤门、L3 `0.78s` 曲球防自闪背转与 `180ms` P0 脊髓级视觉背闪 `11D` 整场策略：[`src/valorant_lab/navigation/hierarchical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v30_utility.py) · [三层道具架构专著](docs/research/v30-three-layer-utility-architecture-20261217.md)
  - Stage `v29` 零外部指令 BO24 赛事 HUD 十头识别、无盲区友军小地图提取原位填灰、四层零友伤护盾、7模态自主指挥与 10D 多武器经济整场策略：[`src/valorant_lab/navigation/hierarchical_v29_match.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v29_match.py)
  - Stage `v28` 拟人连续 USB-HID 鼠标控制、运动学定位滤波、防抽搐包络、零特权 2D 阴影死角切角与 364D 在线 PPO：[`src/valorant_lab/navigation/hierarchical_v28_smooth.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v28_smooth.py)
  - Stage N5 在线 PPO + 三边阶跃生存感知 + 单窗 Smith 预测 + GPU `<1ms` 自定位：[`src/valorant_lab/navigation/hierarchical_v26_ppo.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v26_ppo.py)
  - Stage N4 9D 爆能器/HUD 双流视觉回合策略与 9D 实时审计客户端：[`src/valorant_lab/navigation/hierarchical_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v25.py)
  - Stage N3 双流 FPN/中央凹纯视觉锁敌与纯本体反向急停控制器：[`src/valorant_lab/navigation/hierarchical_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v24.py)
  - Stage `v23` 显式双意图 `LookSpec` 视移解耦全向八方步法底盘：[`src/valorant_lab/navigation/hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v23.py)
  - Stage `v22` 全图 `160×160` 局部峰值三尺度子目标分层导航：[`src/valorant_lab/navigation/hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v22.py)
- **Godot C# 四图三维 BO24 整场赛事经济、`11D` 三技能与敌闪反制、`60Hz` 子帧平滑与实弹对抗引擎叠加层（`CA-VAL-AIM v2.15.0` 原生底座锁定）**：
  - 四图三维出生点/包点（含 `Haven A/B/C` 三包点）、跨层高差导航审计、`Bind B Hookah` 跳窗与 `Lotus RevolvingDoor` 旋转石门物理穿门审计：[`engine/overlay/FullMatchGameplayMode.MultiMap.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.MultiMap.cs) · [`nav-assets/NOTICE.md`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/nav-assets/NOTICE.md)
  - 固定英雄三技能（`C` 体积烟 / `E` 左右曲球闪 / `Q` 烈焰火球）真实三维弹道与误伤审计、敌方拐角冰青 `FlashOrb` 反制与 `11D` 商店协议：[`engine/overlay/FullMatchGameplayMode.Utility.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.Utility.cs) · [`configs/tactical_utility_match_v1.json`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/configs/tactical_utility_match_v1.json)
  - BO24（13胜制 + 第12局半场自动换边 + `12:12` 加时）信用点经济、买枪商店、四类武器弹道与 `3v3` 小队战术状态机：[`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.cs) · [`engine/overlay/AgentBridge.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/AgentBridge.cs)
  - `[0.32, 0.36, 0.32]` `60Hz` 子帧连续视角插值、确定性视觉时钟、爆能器 `4.0s` 安装 / `7.0s (3.5s 半程)` 拆包、实弹活靶、青绿友军推进与零敌标小地图隔离：[`engine/overlay/TacticalGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/TacticalGameplayMode.cs) · [`engine/overlay/RealtimeActionSchedule.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/RealtimeActionSchedule.cs) · [`engine/overlay/AgentBridge.Navigation.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/AgentBridge.Navigation.cs) · [`engine/overlay/AgentBridge.Realtime.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/AgentBridge.Realtime.cs) · [`engine/overlay/GameSession.AgentLab.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/GameSession.AgentLab.cs)
  - 玩家可见 BO24 计分板/阵营翼板/信用点买枪栏、底部 `C/Q/E` 技能充能与品红手持施法栏、回合倒计时、拆下包进度条与受击红边渐变 HUD：[`engine/overlay/PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/PlayerHud.cs)
- **可移植本机交互预览启动器、云端评测管线与自包含单元测试**：
  - 交互预览（支持 `--check-ui` / `--smoke-step`）：[`scripts/preview_tactical_multimap_v31.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_multimap_v31.py) · [`scripts/preview_tactical_utility_v30.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_utility_v30.py) · [`scripts/preview_tactical_match_v29.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_match_v29.py) · [`scripts/preview_tactical_smooth_v28.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_smooth_v28.py) · [`scripts/preview_tactical_ppo_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_ppo_v26.py) · [`scripts/preview_tactical_round_v25.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_round_v25.py) · [`scripts/preview_tactical_combat_v24.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_combat_v24.py) · [`scripts/preview_hierarchical_v23.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_hierarchical_v23.py)
  - Stage `v31` / `v30` / `v29` V100 训练、六门闭环评测与真 `60.0 FPS` 实机录制管线：[`scripts/v31_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/v31_pipeline_cloud.py) · [`scripts/record_v31_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/record_v31_60fps_showcase_cloud.py) · [`scripts/v30_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/v30_pipeline_cloud.py) · [`scripts/record_v30_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/record_v30_60fps_showcase_cloud.py) · [`scripts/v29_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/v29_pipeline_cloud.py) · [`scripts/record_v29_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/record_v29_60fps_showcase_cloud.py)
  - 无外部 `.pt` 权重依赖的零图号/零任务反射签名隔离、二包点 `-1e9` `Site C` 硬掩码、三维爆头线俯仰预瞄、窗台蹲跳稳枪/旋转门状态机、三层安全几何门（`Gate L2-A/B/C`）、武器优先买道具经济、脊髓级 `60Hz` 背闪手腕封顶与全栈网络往返单元测试（共 28 项）：[`tests/test_tactical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v31_multimap.py) · [`tests/test_tactical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v30_utility.py) · [`tests/test_tactical_v29_match.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v29_match.py) · [`tests/test_tactical_v28_smooth.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v28_smooth.py) · [`tests/test_tactical_v23_to_v26.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v23_to_v26.py) · [`tests/test_navigation_hierarchical_v22.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_navigation_hierarchical_v22.py)

### 6.3 快速运行自包含架构单元测试与四图三维交互预览

```bash
# 1. 检出完整 Stage v31 单一统一权重四图三维泛化 BO24 研发分支并运行自包含单元测试（无需下载大型 .pt 权重即可在 CPU 上秒级验证全部契约与网络往返）
git clone -b wly_tactical_multimap_v31_20261220 https://github.com/wly-lizhong/valorant-agent-lab.git
cd valorant-agent-lab
python -m pytest tests/test_navigation_hierarchical_v22.py tests/test_tactical_v23_to_v26.py tests/test_tactical_v28_smooth.py tests/test_tactical_v29_match.py tests/test_tactical_v30_utility.py tests/test_tactical_v31_multimap.py -q

# 2. 在已配置模型检查点目录（VALAB_PREVIEW_DIR）与 Godot 引擎的机器上启动 Stage v31 四图三维（Lotus / Ascent / Bind / Haven [A/B/C]）交互预览
python scripts/preview_tactical_multimap_v31.py --check-ui
python scripts/preview_tactical_multimap_v31.py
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
