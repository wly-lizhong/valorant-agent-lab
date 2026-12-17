# Stage `v30` 技术专著：共享纯屏幕感知底座与三层战术道具及脊髓级背闪控制架构（2026-12-17）

[返回项目主页 (`README.md`)](../../README.md) · [22 段 60FPS/20FPS 实机演示画廊 (`docs/showcase/README.md`)](../showcase/README.md) · [最新核查状态 (`STATUS.md`)](../worklog/STATUS.md) · [2026-12-17 实验记录 (`WL-20261217-E01`)](../worklog/2026-12-17.md#wl-20261217-e01) · [核心实现源码 (`hierarchical_v30_utility.py`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/src/valorant_lab/navigation/hierarchical_v30_utility.py)

---

## 1. 设计背景与核心挑战：为何纯枪法模型无法跨越“战术道具博弈”鸿沟？

在 Stage `v29`（`R141`）中，智能体已经在**零外部任务指令注入（`external_round_task_intent_injected == 0`）**与**零后台特权真值（`spotted: null`）**的严格约束下，打通了 BO24（13 胜制 + 第 12 局半场自动攻防换边）`3v3` 四类武器经济整场自动模拟赛。然而，在真实战术 FPS（VALORANT / CS2）的高压对局中，**纯步枪对枪（Pure Gunplay）存在四个物理级战术天花板**：

1. **双线正交交叉火力死局（Orthogonal Crossfire Trap）**：当进攻方突破 A 主道（`x ≈ -14.2, z ≈ 8.8`）或 B 主道（`x ≈ -56.6, z ≈ 19.2`）咽喉门廊时，包点近端立柱与远端后点同时架设 `90°–105°` 大夹角双步枪交叉枪线。任何人类或智能体都不可能在同一物理时刻同时瞄准两个正交方向——**唯有先在掩体后投掷战术烟雾（`C` · `SmokeVolume`）切断远端枪线，才能将 `1v2` 必死交叉火力拆解为两次干净的 `1v1` 单挑**。
2. **90° 深死角重装蹲守（Deep Blind-Corner Camper）**：即使依靠 `v28` 的 2D 阴影“近大远小”切角，面对紧贴门廊内侧 `90°` 盲区死角预瞄爆头线的重甲蹲守敌兵，干拉切角仍面临极高的先手受击风险——**必须利用左右拐弯闪光弹（`E` · `Curveball`）绕过门框在死角瞬爆致盲，并在 `0.60s` 爆闪瞬间同步提枪横拉收割**。
3. **包后残局双人强拆（Post-Plant Stick-Defuse Rush）**：`1v2` 包后守包残局中，若两名满甲防守兵一人架枪掩护、一人强行按住爆能器拆包，守包方一旦被迫拉出掩体对枪极易被补枪交换——**在掩体后利用精确高抛弹道投掷烈焰火球（`Q` · `HotHands` Molly，$h_0 = 1.62\,\text{m}$、初速 $12.2\,\text{m/s} + 1.45\,\text{m/s}$ 上扬分量）覆盖爆能器地面（`3.40m` 半径、`48.0 HP/s` 持续灼烧），即可在不暴露枪线的前提下逼退或烧死强拆敌兵**。
4. **敌方突脸闪光反制（Incoming Enemy `FlashOrb` Counter-Play）**：当敌方突破手从拐角抛出 `0.65s` 引信的高亮闪光球并同步大拉（Wide-Swing）时，若像 `v29` 那样直视前方，将被 `BlindOverlay` 全白致盲 `1.65s` 丧失一切视野——**必须在纯视觉捕捉到空中闪光球的 `150–200ms` 黄金窗口内触发“脊髓级本能甩头背闪”，待身后爆闪瞬间丝滑回正准星完成爆头反杀**。

同时，引入技能道具也会立即带来四大致命负作用风险：**① 裸露枪线切道具被抓 Timing 暴毙；② 闪光弹闪白队友或闪白自己；③ 燃烧弹烧伤进点/守包友军；④ 买枪阶段贪买技能导致买不起主战步枪或护甲**。

为一次性根治上述博弈难题并实现“零误伤、零裸露切道具暴毙、零买枪降级”，Stage `v30` 设计并实现了与代码严格一一对应的 **“共享纯屏幕感知底座 + 三层分级控制与脊髓反射架构（Shared Pure-Screen Perception Base + 3-Layer Tactical Control & Spinal Reflex Architecture）”**。

---

## 2. 总体架构蓝图与代码同构映射

### 2.1 全栈三层控制与脊髓旁路反射数据流图

```mermaid
flowchart TD
    subgraph BASE0["底座 0 · 共享纯屏幕感知与本体状态底座 (0 特权真值 / 0 外部任务指令 / 敌点 spotted=null)"]
        RGB["280x150 第一人称 RGB 画面<br/>(顶部计分板 + 3D 视口 [20:130,:] + 底部 C/Q/E 技能栏 [134:148,82:124])"]
        MM["224x224 仅友军北向小地图<br/>(敌方强制 spotted=null, max_pixel_diff == 0)"]
        PREV["自身上一拍已执行 11D 动作与 60Hz look_deg 回执"]

        HUD14["AutonomousUtilityMatchHudNet<br/>(8 独立子视窗 × 14 头纯像素解码: 阵营/阶段/经济/枪甲/存活/C·Q·E充能/手持态)"]
        VIS3D["FirstPersonVisualUtilityDetector + VisualUtilityPerceptionNet<br/>(3D 视口冰青敌闪 FlashOrb / 紫灰体积烟 SmokeFx / 熔岩火圈 Molly / 绯红敌轮廓)"]
        TEAM["PublicMinimapTeamTracker + KinematicMinimapPoseFilter<br/>(友军青点/交火橙环/阵亡×/金包提取 + 2px 原位填灰 + <2.1ms GPU 自定位滤波)"]
        PROP["ProprioCombatTrackerV28<br/>(纯本体动作动力学速度/俯仰积分 + 单窗在途动作 Smith 预测补偿)"]
    end

    subgraph L1["第一层 (顶层 · 秒/事件级) · 宏观战略大脑 Layer1MacroStrategyBrain"]
        ECON["武器优先 + 余钱买道具商店策略<br/>compute_optimal_v30_economy_and_utility_buy (绝不牺牲主战步枪/护甲)"]
        CMDNET["MacroUtilityCommanderNet (60D Actor-Critic)<br/>跨区转点/回防 · 随队拾包接管 · 残局保枪 · 7 类高层技能触发意图 (WHEN & WHICH)"]
    end

    subgraph L2["第二层 (中层 · 200–500ms 空间几何级) · 空间、视线与投掷安全规划层 Layer2SpatialLineupSafetyPlanner"]
        TOPO["GlobalTopologicalSubgoalNetV2 (0 运行期 A*) + PublicShadowMapClearer (2D 阴影近大远小切角)"]
        G2A["硬门 Gate L2-A · 掩体安全与交火否决门<br/>(视野见敌/受击/拆下包中立即否决切道具 -> 0 裸露抓 Timing 阵亡)"]
        G2B["硬门 Gate L2-B · 公开平面图 3D 弹道与左右曲球轨迹求解器<br/>(相位烟俯仰定距 3.5..26m + v=12.2m/s 火球高抛弹道 + 左/右 Curveball 0.60s 拐角弧线仿真)"]
        G2C["硬门 Gate L2-C · 零友闪 / 零自闪 / 零友火硬安全门<br/>(实体墙厚>=2..10格阻断自闪 + 23.5m友军通视与前冲外推否决; 火球落点8.50m内有友军即否决)"]
    end

    subgraph L3["第三层 (底层 · 20Hz->60Hz 毫秒运动与本能反射级) · 运动连招与脊髓反射底盘 Layer3MotorAndReflexChassis"]
        REFLEX["脊髓级反射控制器 ② · VisualAntiFlashReflexController (最高抢占优先级 P0, 150–200ms)<br/>纯视觉捕捉敌方 FlashOrb -> 绕过 L1/L2 直接接管 -> 60Hz [0.32,0.36,0.32] 丝滑甩头 >130° 背闪免白 -> 爆后瞬回预瞄"]
        COMBO["肌肉记忆连招微控制器 ① · UtilityComboMicroController (~0.85–1.15s)<br/>掩体急停平滑瞄点 -> 1 帧投掷 -> 0.30s 极速切回主战步枪 -> 0.60s 闪爆同步八向横拉爆头 (遇敌探头 0ms 紧急中断!)"]
        RIFLE["全向步法与四层零友伤急停射击底盘<br/>v23 视移解耦八向步法 + HumanInputStabilizer + TacticalDuelActorCriticNetV28 + C# 60Hz 子帧连续 HID 输出"]
    end

    ACT11["11D 离散动作向量 (3,3,3,9,9,2,2,2,2, 9买枪/买技能, 5手持/投掷技能) + 连续 60Hz look_deg"]

    RGB --> HUD14
    RGB --> VIS3D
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

### 2.2 架构层级、代码类与运行节拍同构对照矩阵

| 架构层级 | 时间尺度 / 优先级 | 核心职责边界 | 对应源码类 / 函数（`100%` 同构） | 输出接口契约 |
| --- | --- | --- | --- | --- |
| **底座 0：共享纯屏幕感知与本体底座** | 每拍 `50ms`（`20Hz` 同步解码，TorchScript 融合 `< 1.8ms`） | 严格从 `280×150` RGB、`224×224` 零敌标友军小地图与自身历史动作回执提取 14 头赛事/技能 HUD、3D 视口敌闪/烟/火特征、友军分布与连续本体位姿 | `AutonomousUtilityMatchHudNet`<br/>`FirstPersonVisualUtilityDetector`<br/>`VisualUtilityPerceptionNet`<br/>`PublicMinimapTeamTracker`<br/>`KinematicMinimapPoseFilter`<br/>`ProprioCombatTrackerV28` | `DecodedUtilityMatchScreenState`（47 维概率）+ `VisualFieldUtilityState` + `pose(x,z,yaw)` |
| **第一层（顶层）：宏观战略大脑** | 事件 / 秒级（`>= 1.2s` 技能意图冷却 + `BuyPhase` 滚动投票） | 决定**去哪转点/回防/保枪**、**买什么枪甲与余钱道具**，以及**何时（WHEN）请求哪一类（WHICH）高层战术技能意图**；不直接操作逐帧鼠标瞄点 | `Layer1MacroStrategyBrain`<br/>`MacroUtilityCommanderNet` (`60D`)<br/>`compute_optimal_v30_economy_and_utility_buy` | `buy_cmd ∈ [0..8]`<br/>`macro_mode ∈ [0..6]`<br/>`utility_intent ∈ [0..6]` |
| **第二层（中层）：空间、视线与投掷安全规划层** | `200–500ms` 空间几何级（耗时 `< 0.2ms`） | 统筹三尺度拓扑子目标与 2D 阴影“近大远小”切角；对顶层每一项技能请求执行 **`Gate L2-A`（掩体防抓 Timing）、`Gate L2-B`（公开地图弹道/曲球弧线求解）、`Gate L2-C`（零友闪/零自闪/零友火硬否决）** | `Layer2SpatialLineupSafetyPlanner`<br/>`SafeUtilityLineupPlan`<br/>`GlobalTopologicalSubgoalNetV2`<br/>`PublicShadowMapClearer` | `SafeUtilityLineupPlan`（批准标志、否决原因、投掷槽位、精确 `(yaw, pitch)`、爆闪后横拉方向与预瞄点） |
| **第三层（底层）：运动连招与脊髓反射执行底盘** | `20Hz` 决策 -> C# `60Hz`（`16.67ms` `[0.32, 0.36, 0.32]` 子帧执行） | **P0 脊髓反射**：敌闪突脸 `150–200ms` 绕过 L1/L2 丝滑甩头背闪免白并回正；**P1 连招微控**：`~1.0s` 掩体瞄点 -> 投掷 -> `0.30s` 瞬切步枪 -> `0.60s` 闪爆横拉；**P2 常规底盘**：八向视移解耦、反向急停爆头与四层零友伤护盾 | `VisualAntiFlashReflexController`<br/>`UtilityComboMicroController`<br/>`ContinuousHIDMouseController`<br/>`HumanInputStabilizer`<br/>`TacticalDuelActorCriticNetV28` | `11D` 动作 `(fwd, stf, mod, y_b, p_b, jmp, fire, rld, use, buy_9, util_5)` + `look_deg` |

---

## 3. 底座 0：零特权纯屏幕感知与色度正交设计

### 3.1 8 独立子视窗 × 14 头赛事与技能 HUD 解码器（`AutonomousUtilityMatchHudNet`）

为在不破坏 `v29` 已收敛的 10 头赛事计分板/枪甲识别精度的前提下无缝扩展技能栏感知，[`PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/engine/overlay/PlayerHud.cs) 在底部武器栏左侧空白区（原生 `960×540` 坐标 `x=288..420, y=484..528`，对应 `280×150` 策略输入图像严格无重叠子视窗 **`img[:, :, 134:148, 82:124]`**）绘制固定英雄三技能 HUD：

- **`C` 战术烟雾槽**（`0..1` 充能）：满充能高亮青蓝卡片 vs 耗尽暗灰底板；
- **`Q` 烈焰火球槽**（`0..1` 充能）：满充能炽橙卡片 vs 耗尽暗灰底板；
- **`E` 曲球闪光双格槽**（`0..2` 充能）：双联太阳金充能灯条（每回合固定免费恢复 `1` 格签名闪，商店可额外购入第 `2` 格）；
- **品红手持施法指示条（`ability_in_hand`）**：切出技能至脱手前亮起品红顶栏，驱动纯视觉手持武器/技能闭环确认。

`AutonomousUtilityMatchHudNet` 完整冻结继承 `v29` 的 7 个基础子视窗（`base_hud`），仅独立训练第 8 子视窗卷积头 `util_crop_net`，在实机 Godot 验证集上 4 个新增技能 HUD 头达到 **`100.00%`（`1.00000`）分类准确率**，完全消除技能余量误判导致的空按或废买。

### 3.2 第一人称 3D 视口色度正交与敌闪检测（`FirstPersonVisualUtilityDetector` + `VisualUtilityPerceptionNet`）

在 `280×150` 分辨率下，莲华古城（Lotus）拥有高亮度天际线、暖黄砂岩墙面与多种技能特效。我们在引擎渲染与视觉检测两侧采用了严格的**物理色度空间正交设计（Chromatic Orthogonality）**：

- **我方 `C` 战术烟雾（`TacticalSmokeLook`）**：柔和紫灰石板色（`RGB ≈ 146, 138, 192`），球体半径 `4.1m`、持续 `15.0s`、穿烟可视阈值 `SeeThrough = 1.5m`，物理阻断 `G.LineOfSight`；
- **我方 `E` 左右曲球闪（`Curveball`）**：暖橙琥珀光球（`RGB = 255, 150, 50`），`0.60s` 引信、`~80°` 弯曲；且己方投闪瞬间启动 `self_flash_air_cooldown`，绝不误触发自身背闪；
- **我方 `Q` 烈焰火球（`HotHands`）**：赤红熔岩燃烧圆盘与脉冲火环（`R >= 215, B <= 42`），半径 `3.40m`、持续 `4.50s`、`48.0 HP/s`；
- **敌方拐角突脸闪光球（Enemy `FlashOrb`）**：高动态冰青色核心 + 紧凑电青色加性光晕（核心 `R >= 165, G >= 228, B >= 240`，局部光晕 `B >= 204, G >= 170, B - R >= 48`，水平跨度约束 `col_span <= 145` 彻底免疫天空横幅与爆闪后全屏白光 `BlindOverlay`）。

---

## 4. 第一层（顶层）：宏观战略大脑与“武器优先 + 余钱买道具”经济学

`Layer1MacroStrategyBrain` 与 `MacroUtilityCommanderNet`（`60` 维输入：融合 47 维纯屏幕 HUD 概率、小地图双区友军人数/交火/阵亡锁存、掉落爆能器标志与本回合已投技能记忆）负责两项顶层战略决策：

### 4.1 铁律一：武器优先 + 余钱买道具商店策略（`compute_optimal_v30_economy_and_utility_buy`）

买枪阶段（`buy_phase`，动作第 10 维扩展至 `9` 档：`0=不买, 1=半甲, 2=全甲, 3=正义, 4=骇灵, 5=狂徒, 6=买烟C($150), 7=买火Q($200), 8=买第二颗闪E($250)`）严格遵循职业比赛经济铁律：

1. **枪甲绝对优先（Step A）**：优先满足最优主战武器与护甲层级（`>= $3900` 满起 `Vandal + 重甲`；`$3300..$3899` 购入 `Vandal + 半甲` 且绝不为买道具降级步枪；`$2000..$3299` 半起 `Spectre + 半甲`；`$800` 手枪局先买 `$400` 半甲；上局存活保留 `Vandal` 严格 `0` 重复购枪）。
2. **安全余钱补齐道具（Step B）**：仅当屏幕 HUD 确认主战武器与目标护甲均已装备到位后，才按战术性价比依次购入 **`C` 战术烟（`$150`） -> `Q` 烈焰火球（`$200`） -> 第 2 颗 `E` 曲球闪（`$250`）**；若处于低经济存钱局（Eco Save，`< $2000` 非强起局），强制锁定 `>= $1400` 下局满起保底准备金，绝不掏空下局买枪预算。

### 4.2 七类高层技能触发意图（`UTILITY_INTENT_NAMES`）

顶层只决定 **“当前战局是否需要某类战术技能支援”**，不介入底层几何瞄点：

| 意图索引与名称 | 触发阵营与阶段 | 战术目的 |
| --- | --- | --- |
| `0: intent_none` | 默认 / 交火中 / 冷却期 | 保持主战步枪架枪与机动 |
| `1: intent_smoke_crossfire` | 进攻方 · `round_active`（距目标 `4.5–25.8m`） | 进点前提前封死包点远端正交交叉枪线，孤立近点 `1v1` |
| `2: intent_curveball_entry` | 进攻方 · `round_active`（单人 `ally_alive <= 1` 咽喉掩体后集结区） | 向门廊后方 `90°` 死角口袋投入拐弯瞬爆闪并同步提枪大拉（杜绝多人同冲挤撞误闪） |
| `3: intent_molly_postplant` | 进攻方 · `post_plant`（单人残局 `ally_alive <= 1` 掩体架守） | 向爆能器安放区投掷烈焰火球，灼烧/逼退强拆敌兵且零巡逻友军误伤风险 |
| `4: intent_smoke_choke_or_defuse` | 防守方 · `round_active` 驻防或 `post_plant` 回防 | 驻防时封锁主道入口拖延进攻；回防时封死远端守包交叉火力掩护拆包 |
| `5: intent_molly_stall` | 防守方 · `round_active`（开阔包点锚点无门楣遮挡区） | 从开阔包点锚点高抛燃烧主道外侧集结走廊阻滞敌方 Rush（零拱门门楣反弹自伤） |
| `6: intent_curveball_retake` | 防守方 · `post_plant` 回防预留槽位 | 面向包点死角架枪守包者的回防反清曲球意图槽（常规 `3v3` 回防优先采用 `C` 封烟拆包以确保零友闪） |

---

## 5. 第二层（中层）：三道硬几何与零误伤安全规划门（`Layer2SpatialLineupSafetyPlanner`）

顶层发出的任何 `intent_idx > 0` 请求，必须依次穿过第二层的**三道硬安全与弹道几何门**，任何一道不满足立即硬否决（`approved = False`）并维持步枪戒备：

### 5.1 `Gate L2-A`：掩体安全与实时威胁一票否决门（`0` 裸露切道具被抓 Timing）

只要满足以下任一实时威胁条件，第二层立即返回 `gate_l2a_live_threat_keep_rifle` 拒绝切出技能：
- 视觉锁敌网络检测到敌兵（`in_combat == True` 或 `enemy_prob >= 0.30`）；
- 3D 视口存在敌方绯红轮廓像素（`enemy_crimson_pixels >= 3`）；
- HUD 边缘感知到正在受击（`under_fire == True`）；
- 3D 视口出现敌方突脸闪光球或处于爆闪白屏期；
- 正在按住 `4` 键执行下包或拆包读条。

### 5.2 `Gate L2-B`：公开平面图 3D 弹道与左右曲球 2D 弧线求解器（`0` 特权坐标）

仅依托公开静态莲华古城可行走平面图（`160×160` / `0.40m` 栅格）与自身小地图滤波位姿 $(x_s, z_s, \psi_s)$ 求解精确投掷参数：

1. **`C` 相位战术烟雾（`utility_slot = 1`）俯仰定距反解**：
   引擎中控制器战术烟按玩家物理视线水平朝向 $\hat{\mathbf{h}}(\psi)$ 与俯仰角 $\theta_{\text{pitch}}$ 投射落点距离 $R(\theta_{\text{pitch}}) = \operatorname{clip}(11.0 + 1.25\,\theta_{\text{pitch}}, 3.5, 26.0)\,\text{m}$。对公开交叉火力封烟锚点 $(x_t, z_t)$（距自身 $D$、出手点前移 $0.45\,\text{m}$）：
   $$\psi_{\text{lineup}} = \operatorname{atan2}(x_t - x_s, -(z_t - z_s)), \qquad \theta_{\text{lineup}} = \operatorname{clip}\!\left(\frac{\max(3.5, D - 0.45) - 11.0}{1.25},\; -6.0^\circ,\; +12.0^\circ\right)$$
2. **`Q` 烈焰火球（`utility_slot = 4`）三维高抛重力弹道精确反解**：
   火球从过肩高抛点（离地高度 $h_0 = 1.62\,\text{m}$，前移 $0.45\,\text{m}$）以速度向量 $\mathbf{v}_0 = 12.2\,\hat{\mathbf{d}}(\psi, \theta) + (0, 1.45, 0)\,\text{m/s}$、重力加速度 $g = 9.8\,\text{m/s}^2$ 射出，并在飞行走廊内通过 `_grid_los_2d` 校验无近墙反弹风险。令水平飞行时间 $t \approx \max(2.0, D - 0.45)/11.95$，由落点高度归零方程 $h_0 + (12.2 \sin\theta + 1.45)\,t - \tfrac{1}{2} g t^2 = 0$ 直接解得精确俯仰角：
   $$v_{y,\text{req}} = \frac{4.9\,t^2 - 1.62}{\max(0.18, t)} - 1.45, \qquad \theta_{\text{lineup}} = \operatorname{clip}\!\left(\arcsin\!\left(\operatorname{clip}\!\left(\frac{v_{y,\text{req}}}{12.2},\; -0.78,\; 0.78\right)\right),\; -22.0^\circ,\; +32.0^\circ\right)$$
   这使得近距包后拒止火球自动精确下压正中爆能器中心，中远距外廊阻滞火球平滑高抛越过门框精准铺火。
3. **`E` 左右拐弯曲球闪（`utility_slot ∈ {2=左曲, 3=右曲}`）双侧扇区轨迹仿真**：
   在公开 2D 墙体栅格上对左曲（`side = -1`）与右曲（`side = +1`）、共 `2 × 25 = 50` 条候选发射偏航角（`base_yaw ± 84°`，步长 `7°`）显式积分原生 `Curveball` 微分运动方程（$v = 15.0\,\text{m/s}$，直飞段 $0.08\,\text{s}$，角速度 $\omega = 2.8\,\text{rad/s}$，引信 $0.60\,\text{s}$），耗时 `< 0.15ms` 选出绕过门框深入 `90°` 死角口袋且覆盖面积最大的最优曲球弧线。

### 5.3 `Gate L2-C`：零友闪 / 零自闪 / 零友火硬安全否决门

- **零自闪实体墙厚否决（Zero-Self-Flash）**：通过 `_grid_wall_cells_2d` 统计投掷者 `self_xz` / 出手点 `sim_origin` 与 `0.60s` 预测爆点 `pop_xz` 连线穿过的非可行走实体墙格数——进点曲球强制要求 `>= 2` 格实体墙遮挡且必须在门廊唇口外安全集结区（A 点 `z >= 9.4m`、B 点 `z >= 20.6m`）出手，彻底杜绝贴近拱门门楣反弹自闪或露头切闪；
- **零友闪与前冲外推否决（Zero-Team-Flash）**：遍历 `PublicMinimapTeamTracker` 追踪到的全部存活友军世界坐标，若任一 `23.5m` 内友军当前位置（或向包点方向前冲 `2.2m / 4.5m` 外推轨迹点）与预测爆点 `pop_xz` 存在 2D 通视或距离 `<= 6.2m`，立即硬否决闪光投掷；
- **零友火与零自伤硬否决（Zero-Team/Self-Molly）**：火球燃烧半径为 `3.40m`；硬性要求落点距自身 `>= 3.65m`，包后拒止火仅在单人残局（`ally_alive <= 1`）启用，且外廊阻滞火要求距**任何存活友军 `> 8.50m`（预留 `5.10m` 友军巡逻冲刺安全缓冲带）**，从物理几何根源上保证 `TeamMollyDamage == 0.0`。

---

## 6. 第三层（底层）：`60Hz` 肌肉记忆连招与 `150–200ms` 脊髓级视觉背闪本能

### 6.1 跨层垂直联动与脊髓抢占时序图

```mermaid
sequenceDiagram
    participant W as Godot 60Hz 3D世界 & HUD
    participant B0 as 底座0: 纯屏幕感知底座
    participant L1 as 第一层: 宏观战略大脑
    participant L2 as 第二层: 空间与三道安全门
    participant L3 as 第三层: 60Hz连招与脊髓反射底盘

    rect rgb(235, 248, 255)
    Note over W,L3: 场景 A：自顶向下协同 —— 掩体后拐弯闪 + 0.30s 极速切枪 + 0.60s 闪爆横拉爆头
    W->>B0: 280x150 RGB (E充能=2, 无敌轮廓) + 224x224 友军小地图
    B0->>L1: 咽喉掩体后集结态, 敌存活>0
    L1->>L2: 请求 intent_curveball_entry (E)
    L2->>L2: Gate L2-A(无交火通过) -> L2-B(右曲球绕门框仿真) -> L2-C(无自闪/无友闪通过!)
    L2->>L3: 批准 SafeUtilityLineupPlan (slot=3右曲, yaw=+7.2°, swing=右拉D出右侧门廊)
    L3->>W: [0.00–0.20s] combo_align (掩体后急停 + <=12°/窗平滑对准瞄点; 若敌露头 0ms 中断回步枪!)
    L3->>W: [0.25–0.50s] combo_throw + 0.25s 出手随动锁角 (跨越 0.22s 前摇确保弹道零漂移) -> 自动 0.30s 重拔 Vandal
    L3->>W: [0.60–0.85s] 曲球在墙后死角瞬爆致盲老六 1.5s! L3 同步 D键大拉出门廊 + 0ms 松键急停爆头!
    end

    rect rgb(255, 242, 238)
    Note over W,L3: 场景 B：自底向上脊髓级抢占 —— 敌方拐角突脸闪光球 180ms 丝滑甩头背闪免白反杀
    W->>B0: 敌兵从拐角抛出冰青色 FlashOrb (0.65s 引信)! 280x150 视口出现 HDR 白青核心+电青光晕 (x=188, +17.6°)
    B0==>>L3: incoming_enemy_flash = True! 直接触发 P0 脊髓旁路 (绕过 L1 与 L2!)
    L3->>W: [0–200ms / 4窗×3子帧] reflex_whip_away: C# [0.32,0.36,0.32] 60Hz 钟形手腕甩头 -136° (单子帧 <=12.24° <=14°, 0瞬移!)
    W-->>L3: 0.65s 敌闪在智能体脑后炸开 -> BlindModel 判定 Eccentricity > 1.0 (Dodged! 致盲强度 0.01, 0白屏!)
    L3->>W: [650–850ms] reflex_snap_back: 60Hz 丝滑甩回原保存预瞄角 (误差 <=1.5°), 静止急停一发爆头反杀大拉敌兵!
    end
```

### 6.2 肌肉记忆连招微控制器 ①（`UtilityComboMicroController`）

1. **`combo_align`（掩体后平滑瞄点，`1–6` 步）**：脚下通过 `HumanInputStabilizer` 保持静止（`(0, 0)`），由 `ContinuousHIDMouseController` 以 `<= 12.0°/窗`（`60Hz` 单子帧 `<= 4.32°`）丝滑对齐 `SafeUtilityLineupPlan` 给出的 `(lineup_yaw, lineup_pitch)`。**在此期间只要视口出现任何敌兵探头，微控制器在 `0ms` 内立即调用 `abort_to_rifle()` 放弃切道具并交还步枪开火控制权**。
2. **`combo_throw`（单帧瞬时脱手，`1` 步）**：发出 `1` 拍 `utility_slot ∈ {1, 2, 3, 4}`，引擎完成投掷后**自动在 `0.30s` 内重拔主战步枪**（早于 `Curveball` 的 `0.60s` 爆闪时刻整整 `0.30s`！）。
3. **`combo_reequip_swing`（`0.25s` 随动锁角、瞬切步枪与爆闪同步横拉，`5–16` 步）**：发出 `utility_slot = 0`（`gun_ready`）的同时，在前 `5` 步（`0.25s`）严格保持 `(lineup_yaw, lineup_pitch)` 跨越引擎 `0.22s` 投掷前摇随动窗口确保烟/火落点零俯仰漂移，随后将准星平视拉回 `post_flash_preaim_xz`；若投出的是进攻门廊曲球闪，待 `0.30s` 步枪重拔就绪与 `0.60s` 曲球在门框后方爆闪瞬间驱动对应横移键（右门框右曲球右拉 `D` / 左门框左曲球左拉 `A`）大拉出掩体，一旦捕捉到被闪白敌兵立即移交步枪交战控制器急停爆头！

### 6.3 脊髓级视觉背闪反射控制器 ②（`VisualAntiFlashReflexController`）

模仿职业选手看到闪光弹飞出拐角时的肌肉本能手腕甩动（Wrist Flick），同时严守**拟人 `60Hz` 连续物理角速度边界（绝无单帧 `180°` 外挂式瞬移）**：

- **`reflex_whip_away`（`4` 个策略窗 = `200ms` = `12` 个 `16.67ms` 物理子帧）**：朝闪光球屏幕偏角的反方向（最短逃逸角路径）每窗输出 `34.0°` 连续手腕转动，由 C# 引擎按 `[0.32, 0.36, 0.32]` 钟形平滑分配至 3 个 `60Hz` 物理 Tick（单物理子帧峰值仅 **`12.24° <= 14.0°`**），`200ms` 内累计平滑转开 **`136.0°`**，使 `BlindModel` 偏心率远超视场边界达成 `BlindGrade.Dodged`（免除全白）；
- **`reflex_hold_pop`（保持背向直至 `0.65s` 引信引爆）**：维持背闪姿态并利用 `0ms` 松键平稳制动；
- **`reflex_snap_back`（`4` 个策略窗 = `200ms`）**：敌闪在脑后爆开瞬间，按精确反向积分角 `60Hz` 丝滑甩回闪前预瞄方位（残余角度误差 `<= 1.5°`、俯仰归平 `0°`），此时主战步枪处于完全静止精准态，正面迎击刚拉出拐角的敌方突破手完成反杀！

---

## 7. Stage `v30`（`R142_v30`）五道硬性晋升验收门与同种子配对消融实证

<!-- V30_EVAL_METRICS_START -->
### 7.1 五道硬性晋升验收门（`Gate V30-1` 至 `Gate V30-5`）实测总表（`all_v30_gates_1_to_5_passed == True`）

- **晋升检查点**：`checkpoint-tactical-utility-match-lotus-v30.pt`（`41.24 MiB`，SHA256 `b7166698b4265348a103477a0bd63335dd6c916155d3493435a4390f2066739b`，锚定自 `v29` SHA256 `92be60e7ba65231bcbfeaaf19fa53669e4ee80dba8c2b5b6512cd5dc8e4b25e7`）
- **脱敏证据正本**：[`docs/worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json`](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json)

| 验收硬门 | 硬性晋升红线 | `R142_v30` 实机闭环实测成绩 | 结论 |
| --- | --- | --- | :---: |
| **`Gate V30-1`：零特权契约、零外部任务指令与小地图敌标物理净空** | `external_round_task_intent_injected == 0`、`0` 特权字段读取、实机敌兵贴脸晃身 `spotted=null` 小地图 `max_pixel_diff == 0` | **`external_round_task_intent_injected = 0`**、`actor_signature_zero_intent_verified = True`、实机 12 帧敌兵贴脸晃身 **`minimap_enemy_spotted_max_pixel_diff = 0`** | **PASSED** |
| **`Gate V30-2`：零友伤 / 零友闪 / 零自闪 / 零友火与武器优先经济纪律** | `TeamMollyDamage == 0.0`、`FriendlyFireHits == 0`、`(TeamFullFlashes + SelfFullFlashes)/Flashes <= 1.0%`、裸露切道具阵亡率 `<= 1.0%`、买枪买技能合规 `>= 99.0%`、14 头 HUD `>= 99.0%` | **`TeamMollyDamage = 0.0`**、**`SelfMollyDamage = 0.0`**、**`FriendlyFireHits = 0`**、**`TeamFullFlashes = 0` & `SelfFullFlashes = 0`（`0 / 27 = 0.000%`）**、**裸露切道具阵亡 `0 / 303 = 0.000%`**、**`310 / 310 = 100.00%` 经济合规**（`0` 保枪重买违规）、**`148,015` 在线帧 14 头 HUD 总准确率 `99.974%`**（4 个技能 HUD 头全 **`100.00%`**） | **PASSED** |
| **`Gate V30-3`：48 局未见战术道具与敌闪同种子 `v30` vs `v29` 配对消融** | `v30` 胜率 `>= 88.0%`、较同种子纯枪法 `v29` 净提升 `>= +10.0%`、`enemy_flash_push` 视觉背闪免全白率 `>= 85.0%` | **`v30` 胜率 `46 / 48 = 95.83%`** vs 同种子 `v29` `30 / 48 = 62.50%`（**净提升 `+33.33%`**！）；敌闪突脸 12 局 **脊髓背闪免全白率 `12 / 12 = 100.00%`**（`0` 全白 vs `v29` `9/12` 全白、免全白率仅 `25.00%`） | **PASSED** |
| **`Gate V30-4`：16 场完整 BO24（13胜 + 半场换边）`3v3` 全技能自动赛** | 整场胜率 `>= 93.75%`、第 13 局半场换边 `16/16`、攻防双侧自然施放烟/闪/火、急停精准射击 `>= 95.0%` | **16 场 BO24 `16 / 16 = 100.00%` 全胜夺冠**（总回合 **`208 / 262 = 79.39%`**：进攻 `104/130 = 80.00%`、防守 **`104/132 = 78.79%` 较 `v29` 暴涨 `+12.39%`**）、半场换边 **`16 / 16`**、自然施放 **烟 `207` / 闪 `3`（致盲敌 `2`） / 火 `23`（烧退敌 `12`）**（攻 `114` + 防 `119`）并 **实机背闪躲过敌闪 `62` 次**、急停精准 **`1,225 / 1,228 = 99.76%`** | **PASSED** |
| **`Gate V30-5`：`60Hz` 拟人平滑无退化（含背闪手腕封顶）与 `20Hz` 原速实时审计** | `twitch_rate <= 0.10%`、非闪避子帧 `>4.5°` 跳变 `== 0`、背闪子帧 `>14.0°` 跳变 `== 0`、位姿 `>0.45m` 跳变 `== 0`、`20Hz` 原速实时 `>= 7/8 (87.5%)` 且 `0` 审计错误 | 跨 `148,762` 策略步 / `446,823` 个 `60Hz` 物理子帧：**抽搐率 `0.0518%`（`77 / 148,762`）**、非闪避 `>4.5°` **`0` 次**（最大 `4.32°`）、背闪手腕甩动 `>14.0°` **`0` 次**（最大 `12.24°`）、位姿 `>0.45m` **`0` 次**（最大 `0.33m`）；`20Hz` 原速实时 **`7 / 8 = 87.50%`**（`0` 审计错误，中位 **`19.81 Hz`**，推理 `P95 = 44.36 ms`） | **PASSED** |

### 7.2 48 局未见高压战术道具与敌闪挑战：同种子配对 `v29`（纯枪法） vs `v30`（三层战术道具 + 脊髓背闪）分项消融表

| 未见高压战术专项（每类 12 局，A/B 双包点同种子严格配对） | `v29` 纯枪法基线 (`10D`) | **`v30` 三层道具 + 脊髓背闪 (`11D`)** | 净胜率增益 (`v30 - v29`) | 核心战术因果机制 |
| --- | ---: | ---: | ---: | --- |
| `crossfire_heavy`（包点正交双步枪交叉火力架死咽喉） | `11 / 12 (91.67%)` | **`11 / 12 (91.67%)`** | `+0.00%` | 掩体后提前投掷 `C` 相位体积烟（`4.1m` 球体）物理切断远端 CT 交叉枪线，稳定拆解 `1v1` |
| `deep_corner_heavy`（门廊内侧 `90°` 盲区重甲老六蹲守） | `9 / 12 (75.00%)` | **`11 / 12 (91.67%)`** | **`+16.67%`** | `Gate L2-B/C` 求解门后零自闪 `E` 曲球闪瞬爆致盲死角老六 + `0.30s` 拔枪同步 `D` 键大拉收割 |
| `postplant_rush_defuse`（包后 `1v2` 双人掩护强拆爆能器） | `6 / 12 (50.00%)` | **`12 / 12 (100.00%)`** | **`+50.00%`** | 掩体后高抛 `Q` 烈焰火球（`3.40m` / `48 HP/s`）精准覆盖爆能器地面，不露身逼退/灼烧强拆兵 |
| `enemy_flash_push`（敌方突破手拐角抛闪突脸大拉） | `4 / 12 (33.33%)`<br/>（`9/12` 被全白 `1.65s`） | **`12 / 12 (100.00%)`**<br/>（**`12/12` 背闪免白，`0` 全白**） | **`+66.67%`** | 纯视觉捕捉冰青 `FlashOrb` 触发 P0 脊髓旁路：`200ms` `60Hz` 丝滑转开 `136°` 免白 -> 爆后瞬回爆头反杀 |
| **48 局未见挑战汇总** | **`30 / 48 (62.50%)`** | **`46 / 48 (95.83%)`** | **`+33.33%`** | **`0` 友闪、`0` 自闪、`0` 友火、`0` 自火、`0` 裸露切道具阵亡** |
<!-- V30_EVAL_METRICS_END -->

---

## 8. 核心源码、测试与可复现证据链索引

- **Stage `v30` 三层策略、14 头 HUD 网络、3D 视口敌闪检测、三道安全几何门与 `11D` 实时客户端**：[`src/valorant_lab/navigation/hierarchical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/src/valorant_lab/navigation/hierarchical_v30_utility.py)
- **C# `11D` 固定英雄三技能物理、敌方拐角 `FlashOrb` 反制与确定性 `60Hz` 视觉时钟叠加层**：[`engine/overlay/FullMatchGameplayMode.Utility.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/engine/overlay/FullMatchGameplayMode.Utility.cs) · [`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/engine/overlay/FullMatchGameplayMode.cs) · [`engine/overlay/PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/engine/overlay/PlayerHud.cs) · [`engine/overlay/GameSession.AgentLab.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/engine/overlay/GameSession.AgentLab.cs) · [`configs/tactical_utility_match_v1.json`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/configs/tactical_utility_match_v1.json)
- **云端 16 并发 V100 训练、五门闭环评估与真 `60.0 FPS` 逐物理帧 `.webp` 录制管线**：[`scripts/v30_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/scripts/v30_pipeline_cloud.py) · [`scripts/record_v30_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/scripts/record_v30_60fps_showcase_cloud.py)
- **Windows 本机可移植交互预览与自包含单元测试**：[`scripts/preview_tactical_utility_v30.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/scripts/preview_tactical_utility_v30.py) · [`tests/test_tactical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/c149f4ae8a336010dfb8131b8f84845a1961e211/tests/test_tactical_v30_utility.py)
