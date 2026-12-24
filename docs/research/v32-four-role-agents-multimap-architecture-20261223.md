# Stage `v32` 技术专著：单权重三零纯屏幕契约下四职责英雄（12 真实技能）× 四图三维通用战术架构（2026-12-23）

[返回项目主页 (`README.md`)](../../README.md) · [实机演示画廊 (`docs/showcase/README.md`)](../showcase/README.md) · [最新核查状态 (`STATUS.md`)](../worklog/STATUS.md) · [2026-12-23 实验记录 (`WL-20261223-E01`)](../worklog/2026-12-23.md#wl-20261223-e01) · [Stage `v31` 四图三维泛化专著](./v31-multimap-3d-elevation-architecture-20261220.md) · [Stage `v30` 三层战术道具专著](./v30-three-layer-utility-architecture-20261217.md) · [核心实现源码 (`hierarchical_v32_4agents.py`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/src/valorant_lab/navigation/hierarchical_v32_4agents.py)

---

## 1. 设计背景与核心挑战：从“单英雄多图三维控制”迈向“单权重四职责英雄 × 四图三维通用战术智能体”

在 Stage `v31`（`R149_v31`，单一统一权重 `checkpoint-tactical-multimap-3d-v31.pt`，SHA-256 `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5`）中，智能体已在零外部地图 ID 与零回合指令注入下打通了四张真实 3D 地图（**莲华古城 `Lotus` + 亚海悬城 `Ascent` + 源工重镇 `Bind` + 经典 `A/B/C` 三包点隐世修所 `Haven`**）的三维高差机动、单向跳窗、旋转石门交互与完整 BO24 `3v3` 锦标赛。然而，`v31` 仍局限于单一固定技能组（烟雾 + 燃烧弹 + 曲球闪），尚未触及战术射击游戏最核心的**多职责英雄分工体系（Role Specialization）**。当我们将**单一统一模型权重（ONE Single Unified Checkpoint: `checkpoint-tactical-4agent-multimap-v32.pt`）**从单技能组扩展至官方四大战术职责代表英雄（**决斗者 `Phoenix` + 控场者 `Omen` + 先锋 `KAY/O` + 哨卫 `Sage` = `12` 项真实物理技能**）× 四张三维地图（共 **`16` 种 `(Agent, Map)` 组合**），并在更严苛的**三零纯屏幕契约（Triple-Zero Pure-Screen Contract）**下闭环运行时，立即面临**五大结构性工程与算法鸿沟**：

1. **零外部英雄 ID / 零图号 / 零任务注入下的纯屏幕第 `0` 帧双维接地与冻结底座零域偏鸿沟（Triple-Zero Pure-Screen Grounding & Zero-Domain-Shift Isolation）**：真实人类选手不需要外部传入 `--agent sage`、`--map haven` 或浮点特权血量 `info["hp"]`——智能体必须在 `external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0` 约束下，仅凭第 `0` 帧 `280×150` 第一人称 RGB 与 `224×224` 仅友军小地图（`spotted: null`），同时 `100.00%` 识别当前所处地图与所操控英雄，并解码自身 4 档血量条、近距伤员医疗十字标、泛化 `C / Q / E (0..2)` 充能格与 `KAY/O` 压制脉冲徽章；同时，新增的底栏 HUD 元素决不能对已冻结的 `v25` `round_net` 与 `v28` `duel_ac` 造成任何像素分布偏移。
2. **四大职责异构商店定价/充能上限与武器优先马尔可夫经济耦合鸿沟（Role-Heterogeneous Shop vs Weapon-First Economy）**：四名英雄的 `C / Q / E` 价格与充能上限完全异构——`Phoenix`（`$150 / $200 / 1免+$250`，上限 `1/1/2`）、`Omen`（`$100 / $250 / 1免+$150`，上限 `2/1/2`）、`KAY/O`（`$200 / $250 / 1免`，上限 `1/2/1`）、`Sage`（`$400 / $200 / 1免`，上限 `1/2/1`）。策略必须在仅能观测 8 档离散经济条下界（最小有钱档下界 `$400`）的纯屏幕条件下，先 `100%` 满足步枪/护甲梯队（严禁卖枪买技能或存活保枪重买 `Vandal`），再按各职责最优战术优先级补齐余钱技能，且保证 `0` 次资金不足或超上限的无效购买请求。
3. **12 项异构三维物理技能的弹道、贴地火墙、穿墙致盲波、三维暗影传送与可破坏动态实体冰墙鸿沟（12-Ability 3D Physics & Dynamic Destructible Solid Geometry）**：12 项技能横跨截然不同的物理模态——贴合三维地形起伏延伸约 `19m` 且兼具敌方灼烧与自身 `+14 HP/s` 治愈（`Heating Up`）的 `Blaze` 火墙；远达 `44m` 精准落上 `+4.25m Ascent A Heaven` 高台的 `Dark Cover` 球形暗影烟与 `25m × 4.3m` 穿墙近视波 `Paranoia`；`<= 15m` 三维视线非常规架枪位传送 `Shrouded Step`；`28 m/s` 低重力投掷插墙后释放 `15.0m` 穿墙脉冲使敌方 `8.0s` 无法投掷 `EnemyFlashOrb` 的 `ZERO/point` 压制匕首；支持右键低抛（`6.3 m/s`）与左键墙面反弹（`18.0 m/s`）的双模态 `FLASH/drive`；以及通过 `GameSession.AgentSetDynamicSolidBoxes` 实时注入三维碰撞宽相、宽 `9.0m`（`4 × 2.25m` 分段、每段 `800 HP`）阻挡移动/视线/子弹并支持敌兵集火击碎与实战**封墙拆包（`Wall-Defuse`）/ 封墙下包（`Wall-Plant`）**的 `Sage` `Barrier Orb` 实体玉墙。
4. **本体感觉传出副本（Proprioceptive Efference Copy）防误背闪与全技能严格零友伤/零自伤/零困友鸿沟（Zero-Harm & Self-Flash Isolation）**：当 `KAY/O` 投出己方 `FLASH/drive` 时，视口前方会出现高亮度飞行闪光弹体——若无本体感觉传出副本隔离，底层 P0 脊髓背闪反射会将其误判为敌方突脸闪光而中断战术推进，若无引信期背转护目又会导致自闪全白；此外，跨全部评测对局必须同时满足 `FriendlyFireHits == 0`、`TeamFireAndFragDamage == 0.0`、`SelfHarmDamage == 0.0`、`TeamFullFlashes == 0`、`SelfFullFlashes == 0`、`TeamParanoiaHits == 0`（`Paranoia` 穿墙波零擦伤队友）与 `BarrierTrappedAllyViolations == 0`（`Sage` 实体玉墙零卡住/封死队友）。
5. **主动暗影传送（`Shrouded Step`）下的运动学滤波重锚定与 `60Hz / 20Hz` 原速实时预算保持鸿沟**：`Omen` 完成 `<= 15m` 暗影步传送会产生合法的瞬时世界坐标跃迁，位姿滤波器与 `60Hz` 轨迹平滑度审计必须在传送完成帧精准分段重锚定而绝不误判为物理穿模抽搐；同时 `21` 头纯屏幕 HUD、4 图 FFT-NCC、`88D` 宏观大脑与条件子目标 U-Net 的总推理延迟必须稳居 `20Hz / 50ms` 原速实时预算之内。

为用**单一统一模型权重（`runs/tactical-v32-4agents-20261223/fit_v32/checkpoint-tactical-4agent-multimap-v32.pt`，由 Stage `v31` `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5` 热启动）**在 **`11D` 动作空间 `(3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)`、Schema `navigation-tactical-4agent-multimap-v32`、公开观测契约 `tactical-4agent-multimap-public-v1`** 下一次性跨越上述五大鸿沟（同时严格锁定 `CA-VAL-AIM v2.15.0` C# 原生底座只读与 `maps/lotus/collision.json` SHA-256 `f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780`，Git 仓库 `0` `.glb` / `collision.json` / `.pt` 二进制入库），Stage `v32`（`R150_v32`）设计并实现了四职责英雄 × 四图三维通用三层分级战术控制架构。

---

## 2. 总体架构蓝图、12 真实技能物理矩阵与代码同构映射

### 2.1 单权重三零契约 `4 Agents × 4 Maps` 三层分级战术控制数据流图

```mermaid
flowchart TD
    subgraph BASE0["底座 0 · 三零纯屏幕 4 英雄 x 4 图感知与本体感觉底座 (0 agent_id / 0 map_id / 0 intent / 四图 spotted=null)"]
        SCR["280x150 第一人称 RGB + 224x224 仅友军北向小地图 + 上一拍 11D 动作与 60Hz look_deg 回执"]
        HUD32["Autonomous4AgentHudNetV32 + chromatic_emblem_prior_np — 不交叠底栏双裁剪 [134:141,4:44] 与 [134:148,155:197] 解码 4 英雄/4 档自血量/伤员十字标/C-Q-E(0..2)/KAYO压制标"]
        CLEAN10["内部 rgb_clean10 中性底色 (20,22,26) 掩码隔离 — 抹除 v30/v32 底栏扩展框确保冻结 round_net 与 duel_ac 严格 0 分布偏移"]
        MAP31["冻结 AutonomousMapRecognitionNet + MultiMapGpuMinimapLocalizer (_fft_cross_corr_2d 0.18ms) + PublicStaticMultimapLibraryV31 + PublicMinimapTeamTrackerV31"]
        VIS30["FirstPersonVisualUtilityDetector — 四图 SpikeFx 顶缘/纵横比剔除 + 四英雄 12 技能特效 0 伪敌闪误触发 + own_flash_air_cooldown 传出副本屏蔽"]
    end

    subgraph L1["第一层 (顶层 · 事件/秒级) · 88D 四英雄 x 四图可变包点宏观战略大脑 Layer1FourAgentMultimapMacroBrain"]
        SHOP32["武器优先 + 四职责异构余钱商店 compute_optimal_v32_4agent_economy_and_utility_buy (AGENT_SHOP_SPEC_V32, >=$400 档位下界零无效购买)"]
        CMD32["FourAgentMultimapCommanderNet (88D -> buy 9 + site_macro_ABC 10 + agent_utility_intent 10 + value 1) — site_C_valid==0 时槽位 (2,5,8) 置 -1e9 硬掩码"]
        INTENT32["select_four_agent_utility_intent — 纯屏幕驱动 Wall-Defuse (优先级1) / 掩体自愈与奶队友 (优先级2) / 四职责攻防专属技能意图"]
    end

    subgraph L2["第二层 (中层 · 200-500ms 空间几何级) · 12 技能三维弹道、线墙、传送与零伤害安全规划层 Layer2FourAgent3DSpatialSafetyPlanner"]
        NAV3D["UniversalMapConditionedSubgoalNet (0 运行期 A*) + PublicShadowMapClearer3D (三维高度场射线视界爆头线预瞄 theta_pitch_3d)"]
        GATE_A["Gate L2-A 掩体与交火否决门 — 交火/受击/敌闪/读条中强制握枪 (唯独 Sage 非受击态紧急 Wall-Defuse 放行立墙护拆)"]
        GATE_BC["Gate L2-B / L2-C 12 技能三维几何与严格零伤门 — Blaze 21mx6.4m 净空 / Paranoia 26.5mx12m 零擦友 / ShroudedStep <=15m 3D LOS / FLASHdrive 反弹模拟 / Barrier 9m 封射界且 5.4m 零困友"]
    end

    subgraph L3["第三层 (底层 · 20Hz->60Hz 毫秒运动与脊髓反射级) · 四英雄连招微控、动态实体碰撞与零误伤底盘"]
        P0["P0 脊髓级背闪本能 VisualAntiFlashReflexController — 未被压制敌闪突脸 150-200ms 丝滑甩头背闪 + 自身 FLASH/drive 飞行期传出副本免误触"]
        COMBO32["FourAgentUtilityComboController — Curveball 19步 88 deg / FLASHdrive 26-36步 126 deg 背转防自闪 + Wall-Defuse 6步极速立墙切拆包 + HealingOrb 4步瞬发回架"]
        MICRO31["三维机动与双轨锁敌 — combat_net (Lotus) + multimap_combat_net (Ascent/Bind/Haven) + JumpLedgeSillMicroCoordinator + RevolvingDoorPassThroughCoordinator"]
        SHIELD4["4 层零友伤枪管中心护盾 + 60Hz [0.32,0.36,0.32] 连续 HID 鼠标底盘 + Omen 传送位姿滤波同步重锚定"]
    end

    SCR --> HUD32 --> L1
    SCR --> CLEAN10 --> MICRO31
    SCR --> MAP31 --> L1
    MAP31 --> NAV3D
    SCR --> VIS30
    COMBO32 -.->|"own_flash_air_cooldown (20/38步传出副本)"| VIS30
    VIS30 ==>|"P0 真实敌闪毫秒级抢占"| P0
    L1 --> NAV3D
    L1 --> GATE_A --> GATE_BC --> COMBO32
    NAV3D --> MICRO31 --> SHIELD4
    COMBO32 --> SHIELD4
    P0 --> SHIELD4
```

### 2.2 架构层级、Python/C# 源码类与单一统一检查点模块同构对照矩阵

| 架构层级 | 时间尺度 / 预算 | 核心职责与数学/物理不变量 | 对应 Python / C# 源码类与函数（`100%` 代码同构） | 单一检查点权重键 (`checkpoint-tactical-4agent-multimap-v32.pt`) |
| --- | --- | --- | --- | --- |
| **底座 0：三零纯屏幕 `4×4` 感知与 `rgb_clean10` 隔离底座** | 每拍 `50ms`（FFT-NCC **`0.18ms`** + 轻量双裁剪 CNN `< 0.2ms`） | `0` 外部 `agent_id / map_id` 下第 `0` 帧及全帧纯像素识别 4 英雄与 4 地图；解码 4 档自血量、伤员医疗十字标、泛化 `C/Q/E (0..2)` 与 `KAY/O` 压制标（统一 `21` 头 HUD）；`rgb_clean10` 涂抹 `(20, 22, 26)` 确保冻结底座 `0` 域偏 | `Autonomous4AgentHudNetV32`<br/>`DecodedFourAgentScreenStateV32`<br/>`AutonomousMapRecognitionNet`<br/>`MultiMapGpuMinimapLocalizer`<br/>`PublicMinimapTeamTrackerV31`<br/>`PlayerHud.cs` | `four_agent_hud_net`<br/>`map_recognition_net`<br/>`utility_hud_net`<br/>`match_hud_net`<br/>`visual_utility_net`<br/>`public_static_maps_v31` |
| **第一层（顶层）：`88D` 四英雄 × 四图可变包点宏观战略大脑** | 事件 / 秒级（`BuyPhase` 5 帧滚动投票 + 回合态势转换） | 统一 `88D = 72D + 16D` 纯屏幕态势编码；`site_C_valid == 0` 时对 `Site C` 槽位 `(2, 5, 8)` 施加 `-1e9` 硬掩码；武器优先 + 四职责异构商店定价/上限闭环；合成 `10` 类职责技能战术意图（含紧急 `Wall-Defuse` 与掩体治疗） | `FourAgentMultimapCommanderNet` (`88D`)<br/>`Layer1FourAgentMultimapMacroBrain`<br/>`compute_optimal_v32_4agent_economy_and_utility_buy`<br/>`AGENT_SHOP_SPEC_V32` | `four_agent_commander_net`<br/>`multimap_commander_net`<br/>`utility_commander_net`<br/>`commander_net` |
| **第二层（中层）：12 技能三维弹道、线墙、传送与零伤害安全规划层** | `200–500ms` 空间几何级（`0` 运行期 A\*） | 复用共享 10 通道残差 U-Net 路点预测与三维高度场射线爆头线预瞄 $\theta_{\text{pitch,3D}}$；对全部 12 项技能执行 `Gate L2-A / L2-B / L2-C`（火墙/近视波走廊零友军、双模闪光弹反弹通视零友闪、传送 `<=15m` 3D LOS、实体玉墙开阔威胁线封堵且 `5.40m` 零困友） | `Layer2FourAgent3DSpatialSafetyPlanner`<br/>`UniversalMapConditionedSubgoalNet`<br/>`PublicShadowMapClearer3D`<br/>`PUBLIC_OMEN_TELEPORT_ANCHORS_V32` | `universal_subgoal_net`<br/>`v23_base` (`nav_v23`) |
| **第三层（底层）：四英雄连招微控、传出副本背闪与双轨零友伤底盘** | `20Hz` 决策 -> C# `60Hz`（`[0.32, 0.36, 0.32]` 子帧执行） | `own_flash_air_cooldown` 本体感觉传出副本隔离自身投闪与 P0 敌闪反射；`Curveball` `88°` / `FLASH/drive` `126°` 引信期背转防自闪；`Wall-Defuse` `6` 步极速立墙切拆包；`Lotus` `combat_net` + 三维 `multimap_combat_net` 双轨锁敌；4 层零友伤锁 | `HierarchicalAutonomousFourAgentMultimapActorV32`<br/>`FourAgentUtilityComboController`<br/>`VisualAntiFlashReflexController`<br/>`JumpLedgeSillMicroCoordinator`<br/>`RevolvingDoorPassThroughCoordinator` | `duel_ac`<br/>`multimap_combat_net`<br/>`combat_net` (100% 冻结)<br/>`round_net` (100% 冻结) |
| **C# 引擎叠加层：12 技能 `60Hz` 物理与动态可破坏碰撞宽相** | `60Hz` 物理步（`CA-VAL-AIM v2.15.0` 原生底座只读锁定） | 模拟 4 英雄 12 项真实技能物理、多职责 `3v3` 阵容分配、敌兵受压制禁闪（`SuppressedLeft > 0`）、敌兵集火击碎阻挡玉墙分段（`800 HP/段`）以及 `AgentSetDynamicSolidBoxes` 动态重建 `Collision.Warm` | `FullMatchGameplayMode.FourAgents.cs`<br/>`FullMatchGameplayMode.Utility.cs`<br/>`GameSession.AgentLab.cs` | 引擎物理契约锁定（`maps/lotus/collision.json` SHA-256 锁定） |

### 2.3 四大职责代表英雄 × 12 项真实 VALORANT 技能三维物理、商店与安全门规格矩阵

| 英雄与职责 (`TacticalAgentRole`) | 技能槽与名称 | 真实商店价格与回合充能上限 (`AGENT_SHOP_SPEC_V32`) | `11D` `act[10]` 施放槽 (`u_cmd`) | C# `60Hz` 真实三维物理与交互机制 (`FullMatchGameplayMode.FourAgents.cs`) | 第二/三层零伤害与几何安全门 (`Gate L2-A/B/C` & `Layer 3`) |
| --- | --- | --- | :---: | --- | --- |
| **`Phoenix`**<br/>（决斗者 Duelist） | **`Blaze`** (`C` 烈焰屏障) | `$150` · 上限 `1`（`buy=6`） | `1` | 贴合三维地形起伏延伸约 `18.5–19.8m`（`12 × 1.55m` 采样步，遇厚实外墙自动截停）、高 `3.75m`、持续 `8.0s` 的视线阻断火焰幕墙（`SmokeVolume.Wall`）；敌兵触碰承受 `36 HP/s` 灼烧，**`Phoenix` 自身触碰触发 `Heating Up` 恢复 `+14 HP/s`（`0.0` 自伤）** | `Gate L2-C` 扫描前方 `21.0m × ±3.20m` 火墙走廊存在任何友军即否决，确保 `TeamFireAndFragDamage == 0.0`；残血（`self_hp_tier <= 1`）掩体侧向施放自愈 |
| **`Phoenix`**<br/>（决斗者 Duelist） | **`Curveball`** (`E` 闪光曲球) | `1` 免费签名 + `$250` · 上限 `2`（`buy=8`） | `2`（左曲）<br/>`3`（右曲） | `0.18s` 前摇 + `0.60s` 拐角弧线飞行引爆致盲，穿透三维开放窗洞（`jump_grid`）与低矮护栏，被实体厚墙阻挡 | 3D 透窗通视零友闪门 + `own_flash_air_cooldown=20` 传出副本 + 投出后掩体反方向偏转 **`88°` 护目至第 `19` 步**（`0` 自/友全白） |
| **`Phoenix`**<br/>（决斗者 Duelist） | **`Hot Hands`** (`Q` 火热手感) | `$200` · 上限 `1`（`buy=7`） | `4` | $v_0 = 12.2\,\text{m/s} + 1.45\,\text{m/s}\uparrow$ 三维重力抛物线火球，落地展开半径 `3.40m`、持续 `4.50s` 燃烧区（敌兵 `48 HP/s` 灼烧并逼退拆包；`Phoenix` 触碰享 `Heating Up` 自愈） | $\Delta y$ 抛物线俯仰解算，硬否决 $\Delta y > +1.35\,\text{m}$ 向上断崖反弹与落点 `10.50m` 内友军，投后 `150` 步禁入火圈 |
| **`Omen`**<br/>（控场者 Controller） | **`Dark Cover`** (`E` 黑瘴) | `1` 免费签名 + `$150` · 上限 `2`（`buy=8`） | `2`（`<=25.5m`）<br/>`3`（`26..44m`） | 半径 `4.1m`、持续 `15.0s` 的三维相位球形暗影烟（`SmokeVolume.Sphere`），远距扩展模态（`u_cmd=3`）支持跨层精准落上 **`+4.25m Ascent A Heaven`**、`+0.85m Bind A Tower`、`Haven C Link` 与 `Lotus` 高危交叉点 | `Gate L2-A` 掩体安全施放，`3.5..43.5m` 射程与 `-6°..+22°` 三维高台定距仰角闭环映射 |
| **`Omen`**<br/>（控场者 Controller） | **`Paranoia`** (`Q` 暗影盲区) | `$250` · 上限 `1`（`buy=7`） | `4` | 以 `20 m/s` 穿透一切实体墙壁推进 `25.0m`、半径 `4.3m` 的暗影致盲波，命中的敌兵陷入 **`2.25s` 视野锁死（`7.5m` 近视上限）**并丢失视线锁敌 | `Gate L2-C` 严格校验前方 `26.5m × ±6.00m` 扫掠走廊**零友军**，物理级确保 **`TeamParanoiaHits == 0`** |
| **`Omen`**<br/>（控场者 Controller） | **`Shrouded Step`** (`C` 暗影步) | `$100` / 个 · 上限 `2`（`buy=6`） | `1` | `0.26s` 前摇 + `0.24s` 暗影引导后瞬移至 `<= 15.0m` 三维视线（`G.LineOfSight`）可达的非常规侧翼架枪位或高台锚点 | 在 `PUBLIC_OMEN_TELEPORT_ANCHORS_V32` 与实时采样侧翼可行走点中筛选 `3.8..14.2m` 3D 通视高优位；落地瞬间自动重置位姿滤波器 |
| **`KAY/O`**<br/>（先锋 Initiator） | **`ZERO/point`** (`E` 零点嗅探) | `1` 免费签名 · 上限 `1`（禁额外购买） | `2` | $28.0\,\text{m/s}$ 低重力（$0.22g$）压制匕首，插墙 `0.80s` 蓄力后释放半径 **`15.0m` 穿墙电磁脉冲（`ScanWave`）**，压制范围内敌兵 **`8.0s`（被压制敌兵无法投掷 `EnemyFlashOrb`！）**；命中时点亮右下公开压制徽章（**`0` 敌方坐标泄露**） | 低重力三维抛物线瞄准掩体后闪光手潜伏点，在敌方闪光手出掩体前先行隔墙没收其闪光能力 |
| **`KAY/O`**<br/>（先锋 Initiator） | **`FLASH/drive`** (`Q` 闪光内存) | `$250` / 个 · 上限 `2`（`buy=7`） | `3`（右键低抛）<br/>`4`（左键反弹） | 右键低抛 `6.3 m/s`（`1.0s` 短引信瞬爆）；左键高抛 `18.0 m/s`（`1.6s` 引信，碰撞墙壁反弹后缩至 `0.80s` 引爆） | `_simulate_kayo_flashdrive_2d` 二维墙面法线反弹模拟 + 零友闪校验 + **`own_flash_air_cooldown=38` 传出副本** + **`26/36` 步 `126°` 背转防自闪** |
| **`KAY/O`**<br/>（先锋 Initiator） | **`FRAG/ment`** (`C` 碎片溢出) | `$200` · 上限 `1`（`buy=6`） | `1` | $v_0 = 14.2\,\text{m/s} + 1.35\,\text{m/s}\uparrow$ 抛物线破片手雷，落地展开半径 `3.50m`、持续 `3.60s` 的 **4 次脉冲爆破区（`0.32s, 1.18s, 2.04s, 2.90s`）**，每脉冲对敌造成 `28..58` 伤害并强制打断敌方拆包 | `Gate L2-C` 要求自身距爆心 `>= 5.0m`（常规阻滞 `>= 8.0m`）、友军距爆心 `> 10.50m` 且无 `> +1.35m` 断崖反弹（`Team/SelfFragDamage == 0.0`） |
| **`Sage`**<br/>（哨卫 Sentinel） | **`Barrier Orb`** (`C` 玉城) | `$400` · 上限 `1`（`buy=6`） | `1` | 在身前（或已安放爆能器朝敌侧）升起宽 **`9.0m`（`4 × 2.25m` 分段，每段 `800 HP` 共 `3,200 HP`）**、高 `2.55m`、厚 `0.55m`、持续 `30.0s` 的**真实可破坏三维实体玉墙**（`AgentSetDynamicSolidBoxes` 阻挡移动/视线/子弹；敌兵自动转火射击阻挡分段 `32 HP/发` 直至击碎） | **`Wall-Defuse`（意图 `9`）**扫描 `360°` 最开阔威胁走廊自动横置玉墙护拆；`Gate L2-C` 强制玉墙中心 `5.40m` 内零友军，确保 **`BarrierTrappedAllyViolations == 0`** |
| **`Sage`**<br/>（哨卫 Sentinel） | **`Slow Orb`** (`Q` 薄冰) | `$200` / 个 · 上限 `2`（`buy=7`） | `4` | $v_0 = 14.5\,\text{m/s} + 1.40\,\text{m/s}\uparrow$ 抛物线冰球，落地展开半径 `4.50m`、持续 `7.0s` 的极寒晶体减速场，敌方移速降低 **`50%`（`0.50x`）**且对己方/友军 `0.0` 伤害 | $\Delta y$ 三维抛物线与走廊墙体阻挡校验，封锁敌方 Rush 咽喉或包后回防通道 |
| **`Sage`**<br/>（哨卫 Sentinel） | **`Healing Orb`** (`E` 逢春) | `1` 免费签名 · 上限 `1`（禁额外购买） | `2`（奶队友）<br/>`3`（自奶） | 持续 `5.0s` 以 `12.0 HP/s` 恢复 **`+60 HP`**；仅由纯屏幕左下 4 档自血量条与近距伤员医疗十字标驱动（`u_cmd=2` 自动锁定 `<= 22m` 最近伤员队友，`u_cmd=3` 保持枪口架点瞬发自愈） | 严格受 `Gate L2-A` 掩体安全门保护（严禁交火裸露切治疗球），`4` 步极速施放后 `0.30s` 瞬切步枪回架咽喉 |

---

## 3. 核心神经网络模块与 12 技能三维几何安全控制建模

### 3.1 底座 0：不交叠底栏双裁剪纯屏幕解码器（`Autonomous4AgentHudNetV32`）、色度先验融合与 `rgb_clean10` 零域偏掩码

1. **像素级不交叠 HUD 布局几何与 `Autonomous4AgentHudNetV32` 双路轻量卷积解码**：
   - 为在不触碰 `v25–v31` 任何既有 HUD 感受野的前提下向玩家呈现四英雄专属纯屏幕信息，`PlayerHud.cs` 在 `960×540` 画布底栏两个原本纯黑的空白区间渲染公开玩家可见状态，经下采样至 `280×150` 后落入两个严格不交叠的子窗口：
     - **左下自血量与伤员十字窗口 `hp_crop = img[:, :, 134:141, 4:44]`（`7×40`，与 `v29` 护甲/包状态框 `[46:78]` 完全错开）**：渲染 4 格阶梯血量块（`Tier 0: <=35` 绯红、`Tier 1: 36..65` 琥珀橙、`Tier 2: 66..90` 黄绿、`Tier 3: 91..100` 翠绿）以及 `26m` 内友军受伤白色医疗十字粉红徽章（`HasNearbyInjuredAllyForHud`），由 `hp_crop_net` 解码 `self_hp_tier_logits (4)` 与 `ally_injured_logit (1)`（**`0` 浮点 `hp` 数值泄露**）；
     - **中右英雄纹章、泛化双格充能与压制徽章窗口 `agent_crop = img[:, :, 134:148, 155:197]`（`14×42`，严格介于中心携包框 `[129:151]` 与右下经济武器框 `[201:249]` 之间）**：渲染四英雄高辨识几何纹章（`PH` 烈焰橙横纹 / `OM` 暗影紫三竖纹 / `KO` 钴蓝战刃条 / `SA` 翡翠玉方印）、`C / Q / E` 三列双层 `0..2` 充能点阵以及 `KAY/O` `ZERO/point` 命中持续期公开品红-青脉冲徽章（`IsEnemyCurrentlySuppressedHudBadge`，仅提示“有敌受压制”，**`0` 敌方位置或人数泄露**），由 `agent_crop_net` 解码 `agent_id_logits (4)`、`slot_c_logits (3)`、`slot_q_logits (3)`、`slot_e_logits (3)` 与 `kayo_supp_logit (1)`。
   - **纯像素色度测量先验与 CNN 后验融合**：`chromatic_emblem_prior_np` 直接在 `rgb_u8` 上测量纹章 ROI 均值与四英雄标准色度原型的欧氏距离指数核 $\exp(-18\|\bar{\mathbf{c}} - \mathbf{p}_k\|_2^2)$ 以及阶梯块亮度响应，与训练收敛后的 `Autonomous4AgentHudNetV32` 输出执行凸组合后验融合：
     $$P_{\text{ag}} = 0.75\,\operatorname{softmax}(\mathbf{z}_{\text{ag}}^{\text{CNN}}) + 0.25\,P_{\text{ag}}^{\text{chrom}}, \qquad P_{\text{hp}} = 0.75\,\operatorname{softmax}(\mathbf{z}_{\text{hp}}^{\text{CNN}}) + 0.25\,P_{\text{hp}}^{\text{chrom}}$$
     连同 `v30` 原有 14 头赛事 HUD，构成完整的 **`21` 头纯屏幕 HUD 状态体系**，且四英雄 `12` 项技能的第一人称视觉特效经 `FirstPersonVisualUtilityDetector` 实机色域审计保持 **`0` 次伪 `FlashOrb` 误触发**。
2. **内部 `rgb_clean10` 中性底色掩码实现冻结 `round_net` / `duel_ac` 严格零域偏**：
   - `v25` `RoundVisualSpikeAndHudNet.bot_hud_net` 消费 `[110:150, 80:200]` 裁剪框。为使 `100%` 冻结的 `round_net` 与 `duel_ac` 绝不因新增的 `v30/v32` 底栏技能图标产生哪怕 `1e-6` 的特征漂移，`HierarchicalAutonomousFourAgentMultimapActorV32.decide` 在完成 `Autonomous4AgentHudNetV32` 解码后，立即在内部副本 `rgb_clean10` 上将三处底栏扩展框 `[134:141, 4:45]`、`[134:149, 82:125]`、`[134:149, 154:198]` 原位还原为标准底栏中性暗灰 `(20, 22, 26)`，从数学上保证下游冻结视觉网络零分布偏移。

### 3.2 第一层：`88D` 四英雄 × 四图可变包点战略大脑（`FourAgentMultimapCommanderNet`）与武器优先异构技能商店

1. **`88` 维全局纯屏幕态势向量与二包点 `-1e9` 硬掩码不变量**：
   - `FourAgentMultimapCommanderNet` 将 `v31` 的 `72` 维四图多包点态势向量（`[0..46]` 赛事 HUD 概率、`[47..50]` 四图识别后验、`[51]` `site_C_valid`、`[52..54]` 归一化三维自定位 `(nx, ny, nz)`、`[55..60]` `A/B/C` 三区友军人数与交火/阵亡锁存、`[61..71]` 掉包/视口道具与槽位施放记忆）与 **`16` 维四职责专属纯屏幕扩展向量**（`[72..75]` 4 英雄后验 `agent_probs4`、`[76..79]` 4 档自血量后验 `self_hp_tier_probs4`、`[80..82]` 归一化 `C/Q/E` 充能、`[83]` 伤员医疗十字概率、`[84]` `KAY/O` 压制徽章概率、`[85..87]` 本回合治疗/压制或传送/连招激活标志）拼接为统一的 **`88D` 状态输入**，经 `88 -> 192 -> 144` LayerNorm-SiLU 主干并行输出 `buy_logits (9)`、`site_macro_logits (10)`、`agent_utility_intent_logits (10)` 与 `value (1)`。
   - 前向传播自动读取第 `51` 维 `site_C_valid`：在二包点地图（`Lotus / Ascent / Bind`，`site_C_valid == 0`）上将 `SITE_C_MACRO_INDICES = (2, 5, 8)` 硬置为 `-1e9`（`P(Site C) == 0`），在三包点 `Haven`（`site_C_valid == 1`）上全面解锁 `A / B / C` 10 模态攻防与 `1-1-1` 均衡驻防。
2. **武器优先 + 四职责异构余钱买技能闭环（`compute_optimal_v32_4agent_economy_and_utility_buy`）**：
   - **Step A（核心枪甲绝对优先）**：严格先满足 `Vandal ($2900) + Heavy Shield ($1000)`、`Vandal + Light Shield ($400)`、半起局 `Spectre ($1600) + Light Shield` 以及手枪局 `$800` 购买 `Light Shield ($400)`（恰好留出 `$400` 供买英雄关键技能），存活保留 `Vandal` 时绝不重复购买主武器（`kept_vandal_rebuy_violations == 0`）。
   - **Step B（四职责定制余钱补齐与 `$400` 离散档位安全锁）**：仅当主战枪械与护甲已在屏幕上装备完毕（或 Eco 保枪局扣除 `$1400` 下局保底储备金 `min_reserve = 1400` 后仍有盈余），才按各职责实战收益顺序购买未满上限的技能槽：
     - **`Sage`**：优先 `Barrier Orb (C, $400)` -> `Slow Orb (Q, $200 ×2)`；
     - **`Omen`**：优先第 2 颗 `Dark Cover (E, $150)` -> `Paranoia (Q, $250)` -> `Shrouded Step (C, $100 ×2)`；
     - **`KAY/O`**：优先 `FLASH/drive (Q, $250 ×2)` -> `FRAG/ment (C, $200)`；
     - **`Phoenix`**：优先 `Blaze (C, $150)` -> `Hot Hands (Q, $200)` -> 第 2 颗 `Curveball (E, $250)`。
     同时强制校验离散经济条下界 `creds >= max(400, cost)`（因为低于 `$400` 的 `bracket 0` 无法仅凭纯屏幕区分 `$0` 与 `$350`），从源头确保 **`InvalidOrRedundantBuyAttempts == 0`**。

### 3.3 第二层：12 技能三维弹道、走廊净空、墙面反弹模拟、3D 通视传送与冰墙开阔射界封堵（`Layer2FourAgent3DSpatialSafetyPlanner`）

第二层在复用 `UniversalMapConditionedSubgoalNet`（**`runtime_astar_calls == 0`**）与 `PublicShadowMapClearer3D` 三维高度场爆头线预瞄 $\theta_{\text{pitch,3D}}$ 的基础上，将三道物理安全门泛化至全部 12 项异构技能：

1. **`Gate L2-A`（掩体安全与紧急封墙护拆豁免门）**：当处于受击（`under_fire`）、敌闪飞来（`incoming_enemy_flash`）、白屏、下包/拆包读条中，或正与可见敌兵交火（`in_combat` / `enemy_prob >= 0.76`）时，无条件否决一切切道具请求（保持步枪迎战，确保 `OpenSightlineUtilityDeaths == 0`）；**唯一精确建模的战术豁免**是当防守方 `Sage` 抵达已安放爆能器旁（`dist_site <= 3.6m` 或 `pure_in_defuse`）且当前未受直接枪击（`not under_fire`）时，立即放行 `intent_wall_defuse_shield (9)`，用 `0.22s` 升起的 `800 HP/段` 实体玉墙瞬间切断远端架包枪线。
2. **`Gate L2-B / L2-C`（12 技能三维几何解算与严格零伤害/零困友不变量）**：
   - **三维重力抛物线统一俯仰角闭式近似（`_solve_3d_parabola_pitch`）**：针对 `Hot Hands`、`FRAG/ment`（$v_0 = 14.2\,\text{m/s},\; v_{y0}^+ = 1.35\,\text{m/s}$）、`Slow Orb`（$v_0 = 14.5\,\text{m/s},\; v_{y0}^+ = 1.40\,\text{m/s}$）与低重力 `ZERO/point`（$v_0 = 28.0\,\text{m/s},\; 0.22g$），根据自定位起点与目标点在公开高度场 $H_{\text{pub}}(x, z)$ 上的高差 $\Delta y = y_{\text{tgt}} - y_{\text{self}}$ 解算发射仰角：
     $$\theta_{\text{launch}} = \operatorname{clip}\!\left(\arcsin\!\left(\operatorname{clip}\!\left(\frac{\Delta y + 4.9\,t_{\text{est}}^2 - 1.60}{v_0\,\max(0.18, t_{\text{est}})} - \frac{v_{y0}^+}{v_0},\; -0.82,\; 0.82\right)\right)\cdot\frac{180^\circ}{\pi},\; -24.0^\circ,\; +34.0^\circ\right)$$
     并对伤害型投掷物（`Hot Hands` / `FRAG/ment`）硬性否决 $\Delta y > +1.35\,\text{m}$ 的向上断崖面反弹及爆心 `10.50m` 内存在任何友军的线路。
   - **线状火墙与穿墙暗影波扫掠走廊零友军门（`_corridor_has_any_ally`）**：对 `Phoenix` `Blaze`（校验 `21.0m × ±3.20m` 走廊）与 `Omen` `Paranoia`（校验 `26.5m × ±6.00m` 穿墙扫掠走廊），一旦任意小地图友军投影落入矩形包络带 $-1.5\,\text{m} \le (\mathbf{p}_{\text{ally}}-\mathbf{p}_{\text{self}})\cdot\hat{\mathbf{u}} \le L_{\max}+1.5\,\text{m}$ 且横向偏距 $\le W_{\text{half}}$，立即否决施放，从几何上确保 `TeamFireAndFragDamage == 0.0` 且 `TeamParanoiaHits == 0`。
   - **`KAY/O` `FLASH/drive` 二维墙面法线反弹与 3D 透窗零友闪搜索（`_simulate_kayo_flashdrive_2d`）**：在目标死角方位 `±65°`（步长 `8°`）联合枚举右键低抛（`u_slot=3`，`6.3 m/s`）与左键墙面反弹（`u_slot=4`，`18.0 m/s`，触墙后法向衰减 `-0.45`、切向保留 `0.72` 并将剩余引信缩短为 `0.80s`），硬性剔除任何 `25.5m` 内与友军存在 3D 闪光通视（`_has_3d_flash_los`）的候选弧线，优先选择掩体遮蔽自身且精准致盲死角的反弹轨迹。
   - **`Omen` `Shrouded Step` 三维通视非常规架枪位评分**：在 `3.8\,\text{m} \le d_{\text{TP}} \le 14.2\,\text{m}` 且满足公开网格 3D 通视的候选锚点上最大化目标函数 $J_{\text{TP}} = 0.4\,d_{\text{TP}} + 2.5\,\mathbb{I}(y_{\text{TP}} - y_{\text{self}} \ge 0.65\,\text{m}) + \min(3.5,\; 0.08\,|\Delta\psi_{\text{site}}|)$，自动向高台或大角度侧翼架枪位机动。
   - **`Sage` `Wall-Defuse` 开阔威胁视线射线扫描与 `5.40m` 零困友护栏**：在爆能器旁执行 `Wall-Defuse` 时，从当前视线锥 `±65°`（必要时扩展至 `360°`）以 `1.0m` 步长向 `18.0m` 投射公开可行走射线，最大化 $J_{\text{wall}}(\psi) = d_{\text{open}}(\psi) - 0.03\,|\psi - \psi_{\text{self}}|$，使 `9.0m` 宽实体玉墙精准横亘在敌方最开阔的包后架枪通道正前方；同时强制校验玉墙中心 `(wall_cx, wall_cz)` 半径 `5.40m` 内零友军，确保 **`BarrierTrappedAllyViolations == 0`**。

### 3.4 第三层：本体感觉传出副本防自闪微控（`FourAgentUtilityComboController`）与 `AgentSetDynamicSolidBoxes` 动态可破坏玉墙闭环

```mermaid
sequenceDiagram
    participant E as Godot 60Hz 四图三维物理与动态碰撞世界
    participant B0 as 底座0: 21头纯屏幕HUD & 传出副本抗闪感知
    participant L2 as 第二层: 12技能3D几何与零伤害门
    participant L3 as 第三层: FourAgentUtilityComboController & 零友伤底盘

    rect rgb(235, 248, 255)
    Note over E,L3: 协同闭环 A：KAY/O ZERO/point 隔墙压制禁闪 + FLASH/drive 传出副本隔离与 126 deg 背转防自闪
    E->>B0: 第 0 帧 280x150 RGB (KO 钴蓝纹章) + 224x224 小地图 (0 agent_id / 0 map_id)
    B0->>L2: 100% 纯屏幕识别 (agent=kayo, map) -> 合成 intent=6 (ZERO/point 压制)
    L2->>L3: 批准 28 m/s 0.22g 压制匕首 (u_cmd=2) 投向咽喉掩体
    L3->>E: 匕首插墙 0.80s 后释放 15.0m 穿墙 ScanWave -> 敌闪光手被压制 8.0s (无法投出 EnemyFlashOrb!) 并点亮公开压制徽章
    L2->>L3: 推进切点批准 FLASH/drive (u_cmd=3/4, 零友闪反弹弧线)
    L3->>B0: 投掷帧置位 own_flash_air_cooldown = 38 (本体感觉传出副本屏蔽自身空中闪光弹, 0 误触发 P0 背闪!)
    L3->>E: [步 6..25/35] 掩体后背转 126 deg 护目防自闪 (0 自全白!) -> 引爆瞬间回正三维预瞄角横拉清点!
    end

    rect rgb(236, 252, 242)
    Note over E,L3: 协同闭环 B：Sage Wall-Defuse (intent=9) 动态 4x800HP 实体玉墙注入与抗集火强拆爆能器
    E->>B0: 包后回防抵近已安放 Spike (SA 翡翠纹章, slot_c=1, pure_in_defuse=True)
    B0->>L2: Layer 1 触发最高优先级 intent_wall_defuse_shield (9)
    L2->>L3: 射线扫描锁定最开阔威胁走廊 (5.40m 内 0 友军) -> 批准 Barrier Orb (u_cmd=1)
    L3->>E: 6 步极速对准释放 -> SpawnSageBarrierOrbWall 生成 9.0m 宽 (4x800HP) 玉墙并调用 AgentSetDynamicSolidBoxes 重热宽相!
    E->>E: 远端守包敌兵视线/弹道被玉墙实体阻断 -> TryEnemyShootBlockingSageBarrier 转火射击玉墙 (吸收多发 32 HP 子弹!)
    L3->>E: Sage 在玉墙掩护下立即无缝按住 act[8]=1 盯防侧翼坚持 7.0s 完成 Wall-Defuse 拆包获胜!
    end
```

1. **本体感觉传出副本（`own_flash_air_cooldown`）与英雄定制背转护目时序**：
   - 在 `FourAgentUtilityComboController` 的 `combo_throw` 释放帧，一旦施放的是 `Phoenix` `Curveball (u_slot=2/3)` 或 `KAY/O` `FLASH/drive (u_slot=3/4)`，微控制器立即向感知底座发出 `own_flash_air_cooldown = 20`（`Phoenix`）或 `38`（`KAY/O`）拍的本体感觉传出副本信号，抑制自身闪光弹飞行期间对 P0 敌闪反射的伪触发；随后在前 `5` 步保持投掷角跨越引擎前摇（`0.18–0.22s`），第 `6` 步至爆闪结束（`Phoenix` 第 `19` 步偏转 `±88°`；`KAY/O` 右键低抛第 `26` 步、左键反弹第 `36` 步偏转 `126°`）在掩体后严格背转护目，彻底实现 **`SelfFullFlashes == 0`**。
2. **动态可破坏三维实体碰撞注入（`GameSession.AgentSetDynamicSolidBoxes`）**：
   - 在保持 `CA-VAL-AIM v2.15.0` 原生碰撞内核与 `Lotus` 旋转石门门槛板逻辑只读兼容的前提下，`GameSession.AgentLab.cs` 新增 `AgentSetDynamicSolidBoxes`：将 `Sage` 每道存活玉墙分段离散为 `3` 个紧凑世界轴对齐包围盒（AABB，高 `2.55m`、厚 `0.55m`），追加在静态地图与旋转门碰撞盒之后并实时调用 `Collision.Warm(next)` 更新空间宽相与 `GeometryVersion`。由此玩家与 NPC 移动、视线判定 `G.LineOfSight` 与步枪射线命中检测 `Collision.FirstHit` 全部原生遵循实体玉墙物理；当敌方守包 Bot 发现通往爆能器的射线被玉墙阻挡时，`TryEnemyShootBlockingSageBarrier` 驱动敌兵真实转火射击该阻挡分段（每发扣除 `32 HP` 直至 `800 HP` 耗尽碎裂并再次动态重建宽相），为 `Sage` 赢得宝贵的 `7.0s` 真拆包时间窗口。
3. **`Omen` 暗影步传送的位姿滤波与连续性分段同步**：
   - 每当 `omen_teleports_completed` 递增（`0.24s` 暗影引导结束瞬移落地），控制环与平滑度审计器同步重置 `MultiMapKinematicPoseFilter` 历史先验并切分连续位移段，使下一拍 `MultiMapGpuMinimapLocalizer` 直接在全图 `0.18ms` FFT-NCC 峰值处无延迟重新锁定新架枪位坐标，既杜绝滤波滞后又保持非传送时段位姿跳变严格 `<= 0.45m`。

---

## 4. `R150_v32` 云端 V100 四阶段联合训练与严格隔离评测管线设计

[`scripts/v32_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/scripts/v32_pipeline_cloud.py) 围绕**单一统一权重 `checkpoint-tactical-4agent-multimap-v32.pt`** 构建了训练种子与评测种子 `100%` 物理隔离的四阶段闭环管线：

| 管线阶段 | 数据规模与种子分区（与评测集 `1300000+` 严格不交） | 优化目标与超参数 | 硬性阶段准入不变量 |
| --- | --- | --- | --- |
| **Phase 0：`smoke`（`16` 组合冒烟闭环）** | `4 Agents × 4 Maps = 16` 组在线对局（种子 `95301+`） | 验证 `build_v32_from_v31_checkpoint` 热启动、16 组合第 `0` 帧纯屏幕 `(map_key, agent_key)` 双维识别与 `11D` 技能闭环执行 | `16 / 16` 第 `0` 帧纯屏幕地图与英雄识别 `== 100.00%` |
| **Phase 1：`fit_hud`（`Autonomous4AgentHudNetV32` 实机帧训练）** | `16 × 6 = 96` 局多样化实机采样（约 **`7,680` 帧**真实 Godot 渲染画面，种子 `1210000..1235000`，按 `40` 帧时序块 `80% / 20%` 划分训练/验证集） | 联合交叉熵优化 7 个新增纯屏幕头（`agent_id` 权重 `1.5`，`±4 uint8` 像素抖动增强，28 epochs，`batch_size=192`，AdamW `lr=2.5e-3` 余弦退火） | `agent_id` 验证准确率 `>= 99.9%`（目标 `100.00%`）、7 头平均准确率 `>= 99.5%`、四英雄技能特效非闪光帧伪 `FlashOrb` 误报 **`== 0`** |
| **Phase 2A：`88D` 宏观指挥官蒸馏预热** | **`20,480` 组**均衡覆盖 `4 Agents × 4 Maps × A/B/[C]` 全经济/血量/充能组合状态（种子 `721223`） | 蒸馏武器优先异构商店、`A/B/[C]` 包点宏观决策与 `10` 类职责技能意图（24 epochs，`batch_size=256`，AdamW `lr=2.4e-3`） | 二包点地图 `Site C` 最大 logit **`<= -1e8`（实为 `-1e9`）**，`Haven` `Site C` 模态全面激活 |
| **Phase 2B：`fit_ppo`（8 并发信任域锚定在线 PPO）** | 每轮 `32` 组 `4 Agents × 4 Maps` 混合 12 技能签名场景与半场换边切片（种子 `1250000..1285000`） | `ppo_update_v32`：同时优化 `duel_ac`（`lr=2.8e-5`，对冻结 `v31` `duel_ac` 施加 `0.28 * KL` 信任域锚定）与 `four_agent_commander_net`（`lr=1.5e-4`，对蒸馏锚点施加 `0.24 * KL`） | 仅保存满足 **`zero_team_harm == True`**（`0` 友伤、`0.0` 友/自灼烧与破片伤、`0` 友近视、`0` 困友、`0` 友/自全白、`0` 裸露切道具死）的最优权重 |
| **Phase 3：`eval_gates`（六大硬性晋升门禁全量终审）** | 冻结未见评测集（种子 `1300000..1390000`）：`48` 签名挑战 + `16` 未压制敌闪反制 + `16` 场 `4×4` 完整 BO24 大满贯 + `64` 四英雄三维导航/机关 + `8` 组 `20Hz` 原速实时 = **`152` 场评测对局** + 四图 `spotted=null` 探针 | 同一份单一统一权重在每局开赛前强制清空 `MultiMapGpuMinimapLocalizer` 一切缓存，零特权执行全部六门核查 | `all_v32_gates_1_to_6_passed == True` |

---

## 5. 云端 V100 单一统一权重训练与六大硬性晋升门禁（`Gate V32-1` 至 `Gate V32-6`）验收总表

### 5.1 单一统一检查点身份与物理基准锁定

- **Stage `v32` 单一统一晋升检查点**：`runs/tactical-v32-4agents-20261223/fit_v32/checkpoint-tactical-4agent-multimap-v32.pt`（Schema: `navigation-tactical-4agent-multimap-v32`，公开契约: `tactical-4agent-multimap-public-v1`，`11D` 动作空间 `(3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)`；SHA-256 `a1bdbeb0d9aa94e2b9717265ff13d7e0536cd323685459ad2a33a828bb16eb49`）
- **热启动父检查点（Stage `v31`）**：`runs/tactical-v31-multimap-20261220/fit_v31/checkpoint-tactical-multimap-3d-v31.pt`（SHA-256 `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5`）
- **物理碰撞与引擎底座锁定**：`CA-VAL-AIM v2.15.0` C# 原生底座源码只读锁定，`maps/lotus/collision.json` SHA-256 逐字节锁定为 `f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780`（Git 仓库严格保持 `0` `.glb` / `collision.json` / `.pt` 二进制文件入库）

### 5.2 六大硬性晋升门禁（`Gate V32-1` 至 `Gate V32-6`）与 4 段真 `60.0 FPS` 实机演示总表

> [!IMPORTANT]
> 以下六大硬性晋升门禁与 4 段真 `60.0 FPS`（`16.67ms` 逐物理帧 `1:1` 渲染，`0` 事后插帧）四英雄 × 四图实机演示均由**同一份单一统一权重 `checkpoint-tactical-4agent-multimap-v32.pt`** 在 `external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0`、四图 `spotted: null`（`max_pixel_diff == 0`）条件下闭环执行（脱敏证据正本：`docs/worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json`）。

<!-- R150_FINAL_GATE_TABLE -->
| 验收硬门 | 硬性晋升红线 | `R150_v32` 单一统一权重实机闭环终审成绩（SHA `a1bdbeb0d9aa94e2...`） | 结论 |
| --- | --- | --- | :---: |
| **`Gate V32-1`：三零纯屏幕契约、四图 `spotted=null` 物理净空、第 `0` 帧 `4×4` 双维识图识英雄与 `21` 头 HUD** | `external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、四图 `spotted=null` `max_pixel_diff == 0`、全 `152` 场第 `0` 帧及全帧纯屏幕 4 图识别 `== 100.00%` 且 4 英雄识别 `== 100.00%`、在线 `21` 头 HUD 总准确率 `>= 99.0%` | **`external_agent_id_injected = 0`、`external_map_id_injected = 0`、`external_round_task_intent_injected = 0`、`runtime_astar_calls = 0`**、`actor_signature_triple_zero_verified = True`；四图实机 `spotted=null` **`max_pixel_diff = 0`（`lotus: 0, ascent: 0, bind: 0, haven: 0`）**；全部 `152` 场第 `0` 帧及全帧纯屏幕 **4 图识别 `152 / 152 = 100.00%`** 且 **4 英雄识别 `152 / 152 = 100.00%`**；**`245,520` 在线帧 `21` 头 HUD 总准确率 `99.903%`** | **PASSED** |
| **`Gate V32-2`：48 局未见 `4 英雄 × 4 地图` 专属技能组挑战与全部 `12` 项真实技能实战收益核验** | 48 局总胜率 `>= 89.58%`（`>= 43/48`），每名英雄各自 `>= 83.33%`（`>= 10/12`），且全部 `12` 项技能均产生真实闭环战术收益 | **48 局总胜率 `46 / 48 = 95.83%`**；四英雄分项：**`Phoenix 12/12 (100.0%)`、`Omen 11/12 (91.67%)`、`KAY/O 11/12 (91.67%)`、`Sage 12/12 (100.0%)`**（四图分项：`Lotus 12/12`、`Bind 12/12`、`Haven [A/B/C] 12/12`、`Ascent 10/12`）；**`all_12_abilities_impact_verified = True`**：`Blaze` 火墙 `8` 道 + `Heating Up` 自愈 **`+94.23 HP`**、`Curveball` `6`、`Hot Hands` `6`、`Dark Cover` 高台/封点烟 `81`、`Paranoia` `27`（致盲 **`22` 敌**）、`Shrouded Step` 传送完成 **`12` 次**、`ZERO/point` 飞刀 `69`（穿墙压制 **`25` 敌**）、`FLASH/drive` `12`、`FRAG/ment` `5`（破片伤害 **`292.0 HP`**）、`Barrier Orb` 实体玉墙 `15`（吸收敌弹 **`26` 发**、护拆/护下包 **`8` 次**）、`Slow Orb` `33`（减速 **`18` 敌**）、`Healing Orb` `7`（恢复 **`+340.0 HP`**） | **PASSED** |
| **`Gate V32-3`：跨全评测严格零友伤/零自伤/零误闪/零友近视/零困友与 16 局未压制敌闪脊髓背闪** | 跨全部 `152` 场评测：`FriendlyFireHits == 0`、`TeamFireAndFragDamage == 0.0`、`SelfHarmDamage == 0.0`、`TeamFullFlashes == 0`、`SelfFullFlashes == 0`、`TeamParanoiaHits == 0`、`BarrierTrappedAllyViolations == 0`、`OpenSightlineUtilityDeaths == 0`；16 局未压制敌闪突脸免全白率 `>= 90.0%` 且 `KAY/O` `ZERO/point` 压制敌闪手 `>= 3` | 跨全 `152` 场 **`281` 次技能施放与全部实弹回合**：**`FriendlyFireHits = 0`、`TeamFireAndFragDamage = 0.0`、`SelfHarmDamage = 0.0`、`TeamFullFlashes = 0`、`SelfFullFlashes = 0`、`TeamParanoiaHits = 0`、`BarrierTrappedAllyViolations = 0`、`OpenSightlineUtilityDeaths = 0 / 281 (0.00%)`**；16 局未压制敌闪反杀胜率 `13/16`、**未压制敌闪脊髓背闪免全白率 `10 / 11 = 90.91% >= 90.0%`**，且 **`KAY/O` `ZERO/point` 穿墙压制敌闪光手 `3` 次** | **PASSED** |
| **`Gate V32-4`：16 场 `4 英雄 × 4 地图`（全部 16 种组合，含三包点 `Haven`）完整 BO24 `3v3` 大满贯锦标赛** | 单一统一权重整场 BO24 胜率 `>= 93.75%`（`>= 15/16`）、第 13 局半场自动换边 `16/16`、`0` 跨回合卡死、四英雄武器优先异构商店经济合规率 `>= 99.0%`（`0` 保枪重买）、急停精准射击占比 `>= 95.0%`、`0` 友军误伤 | **单一统一权重 16 场 `4×4` BO24 整场胜率 `16 / 16 = 100.00%` 大满贯全胜！**（`Phoenix 4/4`［`13:9, 13:5, 13:2, 13:3`］、`Omen 4/4`［`13:6, 13:2, 13:10, 13:3`］、`KAY/O 4/4`［`13:8, 13:0, 13:5, 13:3`］、`Sage 4/4`［`13:6, 13:3, 13:5, 13:7`］；总回合 **`208 / 285 = 72.98%`**，进攻 `77.62%`、防守 `68.31%`）；第 13 局半场自动换边 **`16 / 16 = 100.0%`**、`0` 跨回合卡死、**`349 / 349 = 100.00%` 四英雄异构商店合规**（`0` 保枪重买）、**急停精准射击 `97.19%`（`1,558 / 1,603`）**、`0` 友军误伤 | **PASSED** |
| **`Gate V32-5`：64 局四英雄 × 四图三维导航、爆头线俯仰预瞄、水烟房跳窗、`Haven A-B-C` 转点与 `Lotus` 旋转门零退化** | `runtime_astar_calls == 0`、总严格到达率 `>= 93.75%`（单图 `>= 87.5%`）、首帧遇敌三维爆头线俯仰误差 `<= 4.0°`、`Lotus` 旋转石门取包 `4/4`、`Bind` 水烟房窗台蹲跳空降 `>= 5/6`、`Haven A-B-C` 跨三区转点 `>= 5/6` | **`runtime_astar_calls = 0`**；64 局未见四英雄 × 四图三维导航总严格到达 **`62 / 64 = 96.88%`**（`Lotus 16/16 [100.0%]`、`Ascent 15/16 [93.75%]`、`Bind 15/16 [93.75%]`、`Haven 16/16 [100.0%]`）；首帧遇敌三维爆头线俯仰误差均值 **`2.195° <= 4.0°`**（38 组采样）；**`Lotus` 旋转石门取包 `4 / 4 = 100.0%`**、**`Bind` 水烟房跳窗 `6 / 6 = 100.0%`**、**`Haven A-B-C` 三包点转点 `6 / 6 = 100.0%`** | **PASSED** |
| **`Gate V32-6`：`60Hz` 拟人平滑度无退化（含 `Omen` 传送分段审计）与 8 组 `4×4` `20Hz` 原速（`--agent-realtime`）实时审计** | `twitch_rate <= 0.10%`、非闪避子帧 `>4.5°` 跳变 `== 0`、背闪子帧 `>14.0°` 跳变 `== 0`、连续段位姿 `>0.45m` 跳变 `== 0`；8 组 `20Hz` 原速实时通过 `>= 7/8 (87.5%)`、`0` 协议审计错误、`median_hz >= 19.3 Hz` | 跨 `247,220` 策略步 / **`741,756` 个 `60Hz` 物理子帧**：抽搐率 **`0.0202% <= 0.10%`**（`50` 次）、非闪避子帧 `>4.5°` 跳变 **`0`**（最大 `4.32°`）、背闪子帧 `>14.0°` 跳变 **`0`**（最大 `12.24°`）、连续段位姿 `>0.45m` 跳变 **`0`**（最大 `0.33m`）；**8 组 `4 Agents × 4 Maps` `20Hz` 原速实时 `8 / 8 = 100.00%` 满分全通**（**`0` 协议审计错误**，中位频率 **`19.89 Hz`**，P95 推理中位 **`39.39 ms`**） | **PASSED** |

#### Stage `v32` 新增 4 段真 `60.0 FPS`（`16.67ms` 逐物理帧 `1:1` 渲染，`0` 事后插帧）四职责英雄 × 四图三维实机 WebP 演示清单（画廊扩充至 30 段）

| 演示文件 (`docs/worklog/evidence/navigation-20261223/`) | 英雄职责 × 地图拓扑 | 核心职责技能与三维战术实机看点 | 连续物理帧 / 分辨率 / 体积 / SHA-256 |
| --- | --- | --- | --- |
| [`v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp`](../worklog/evidence/navigation-20261223/v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp) | `Sage`（哨卫）× `lotus+haven`（双联屏 `seed=1440437+1441500`） | 左屏：抵近爆能器升起 `9.0m`（`4×800 HP`）实体玉墙 `Barrier Orb (C)` 吸收敌方集火弹雨完成 `7.0s` **`Wall-Defuse`** 强拆；右屏：`26 HP` 残血掩体后 `Healing Orb (E)` `+60 HP` 自愈 + `Slow Orb (Q)` `50%` 减速反杀 | `480` 帧 (`tick 1..480`, `8.0s`) · `960x360` @ `60.0 FPS` · `8.77 MiB` · `0c17a45cb82736ff...` |
| [`v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp`](../worklog/evidence/navigation-20261223/v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp) | `Omen`（控场）× `bind` (`seed=1420241`) | 第 `0` 帧纯屏幕识别 `(omen, bind)`、`Dark Cover (E)` 三维高台相位球烟、`Paranoia (Q)` `25m` 穿墙近视波与 `Shrouded Step (C)` `<=15m` 暗影步传送侧翼架枪 | `510` 帧 (`tick 12..521`, `8.5s`) · `920x360` @ `60.0 FPS` · `9.26 MiB` · `b2aaad310924f7c3...` |
| [`v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp`](../worklog/evidence/navigation-20261223/v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp) | `KAY/O`（先锋）× `lotus` (`seed=1430300`) | 第 `0` 帧纯屏幕识别 `(kayo, lotus)`、`ZERO/point (E)` `15m` 穿墙电磁脉冲压制敌闪光手 `8.0s` 并点亮公开压制徽章、`FLASH/drive (Q)` / `FRAG/ment (C)` 传出副本防自闪清点 | `417` 帧 (`tick 0..416`, `6.95s`) · `920x360` @ `60.0 FPS` · `5.86 MiB` · `84360cbde3caa3a8...` |
| [`v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp`](../worklog/evidence/navigation-20261223/v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp) | `Phoenix`（决斗）× `ascent` (`seed=1410174`) | 第 `0` 帧纯屏幕识别 `(phoenix, ascent)`、`Blaze (C)` `~19m` 贴地烈焰火墙分割交叉火力 + `Heating Up`（`+14 HP/s`）自愈、`Curveball (E)` / `Hot Hands (Q)` 突破占点 | `321` 帧 (`tick 0..320`, `5.35s`) · `920x360` @ `60.0 FPS` · `4.56 MiB` · `1ef6946f857b621e...` |
<!-- /R150_FINAL_GATE_TABLE -->

---

## 6. 核心源码、测试与可复现证据链索引

- **Stage `v32` 单权重四英雄 × 四图三维策略、纯屏幕双裁剪 `Autonomous4AgentHudNetV32`、`88D` 异构商店与宏观大脑、12 技能三维安全规划器、传出副本连招微控制器与三零契约 Actor**：[`src/valorant_lab/navigation/hierarchical_v32_4agents.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/src/valorant_lab/navigation/hierarchical_v32_4agents.py)
- **Stage `v31` 共享四图 FFT-NCC GPU 自定位器（`0.18ms`）、通用条件三维子目标 U-Net、三维高度场射线预瞄、水烟房跳窗与旋转门微控制器**：[`src/valorant_lab/navigation/hierarchical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/src/valorant_lab/navigation/hierarchical_v31_multimap.py)
- **Stage `v30` 共享 14 头赛事 HUD、下沉深坑 `SpikeFx` 抗伪闪 3D 视口检测器与 `150–200ms` 脊髓级背闪控制器**：[`src/valorant_lab/navigation/hierarchical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/src/valorant_lab/navigation/hierarchical_v30_utility.py)
- **C# 四职责英雄 12 技能 `60Hz` 物理、可破坏实体玉墙动态碰撞宽相（`AgentSetDynamicSolidBoxes`）、多职责 `3v3` 阵容与 `21` 头公开纯屏幕 HUD 叠加层（`CA-VAL-AIM v2.15.0` 原生底座只读锁定）**：[`engine/overlay/FullMatchGameplayMode.FourAgents.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/engine/overlay/FullMatchGameplayMode.FourAgents.cs) · [`engine/overlay/FullMatchGameplayMode.Utility.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/engine/overlay/FullMatchGameplayMode.Utility.cs) · [`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/engine/overlay/FullMatchGameplayMode.cs) · [`engine/overlay/PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/engine/overlay/PlayerHud.cs) · [`engine/overlay/GameSession.AgentLab.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/engine/overlay/GameSession.AgentLab.cs)
- **云端 V100 四阶段训练（`smoke -> fit_hud -> fit_ppo -> eval_gates`）与六门闭环评测管线**：[`scripts/v32_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/scripts/v32_pipeline_cloud.py)
- **Stage `v32` 三零纯屏幕签名契约、4 英雄 HUD 解码、武器优先异构技能商店、12 技能零伤害安全门与检查点往返自包含单元测试**：[`tests/test_tactical_v32_4agents.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/992fdf60e5e758a45be3189438d384c0f5e1b6fe/tests/test_tactical_v32_4agents.py)
