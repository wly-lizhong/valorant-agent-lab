# Stage `v33` 技术专著：单权重四零纯感官契约下三维双耳 HRTF 听觉感知、`Shift` 静步潜行纪律、`ConvGRU` 时空信念记忆与 `1v1` 假拆心理博弈架构（2026-12-25）

[返回项目主页 (`README.md`)](../../README.md) · [实机演示画廊 (`docs/showcase/README.md`)](../showcase/README.md) · [最新核查状态 (`STATUS.md`)](../worklog/STATUS.md) · [2026-12-25 实验记录 (`WL-20261225-E01`)](../worklog/2026-12-25.md#wl-20261225-e01) · [Stage `v32` 四职责英雄 × 四图专著](./v32-four-role-agents-multimap-architecture-20261223.md) · [Stage `v31` 四图三维泛化专著](./v31-multimap-3d-elevation-architecture-20261220.md) · [核心实现源码 (`hierarchical_v33_audio_belief.py`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/src/valorant_lab/navigation/hierarchical_v33_audio_belief.py)

---

## 1. 设计背景与核心挑战：从“纯视觉瞬时反应”迈向“四零纯感官视听融合、静步潜行与部分可观测时空信念博弈”

在 Stage `v32`（`R150_v32`，单一统一权重 `checkpoint-tactical-4agent-multimap-v32.pt`，SHA-256 `a1bdbeb0d9aa94e2b9717265ff13d7e0536cd323685459ad2a33a828bb16eb49`）中，智能体已在三零纯屏幕契约下用同一套参数统御官方四大职责代表英雄（**决斗者 `Phoenix` + 控场者 `Omen` + 先锋 `KAY/O` + 哨卫 `Sage` = `12` 项真实物理技能**）× 四张三维地图（**`Lotus + Ascent + Bind + 三包点 Haven [A/B/C]` = `16` 种组合**），取得 16 场 `4×4` BO24 `16/16 = 100.00%` 全胜大满贯。然而，`v32` 本质上仍是**纯视觉“耳聋”智能体（Visually-Grounded but Acoustically-Deaf Agent）**——既听不到一墙之隔的奔跑脚步、高台跳落、烟内枪声与拆包首帧高频敲击音（`"plink"`），也不理解人类高分段战术射击最核心的**声学隐蔽纪律（`Shift` 静步潜行）**与**跨数秒静默遮挡期的概率空间信念维持（POMDP Spatial Belief Tracking）**。

当我们将环境升级至具备对称双耳听觉的战术级对手（**`EnemyTier = 3`**：零透视听声预瞄未静步脚步、包后全掩体死藏听拆包音按快/慢双节奏拉枪、回防全程 `Shift` 静步摸点），并要求**单一统一模型权重（ONE Single Unified Checkpoint: `checkpoint-tactical-audio-belief-v33.pt`）**在更严苛的**四零纯感官契约（Quad-Zero Pure-Sensory Contract: `tactical-audio-belief-public-v1`）**下闭环博弈时，立即面临**五大结构性物理、感知与博弈鸿沟**：

1. **严格“零声学透视”边界与 `360°` 前后翻转 / 穿墙衍射谱纠缠鸿沟（Zero-Acoustic-Wallhack Boundary & Front-Back vs Wall-Occlusion Spectral Entanglement）**：如果引擎向策略直接返回声源世界坐标 `(x, y, z)`、精确欧氏距离 `d` 或发声者实体 ID，本质上等于变相“声学外挂透视（Acoustic Wallhack）”，完全违背纯感官原则；智能体必须与戴立体声耳机的人类选手一样，仅接收第一人称双耳包络张量 `binaural_audio`（形状 `(2, 8, 3)`，Schema `binaural-ear-envelope-v1`），且当视野外敌兵静止、下蹲或 `Shift` 静步（`Speed <= 3.05 m/s`）时必须满足严格物理静默不变量 `silent_enemy_max_audio_diff == 0.0`。更深层的心理声学难题在于：仅靠双耳强度差（ILD）会产生经典的**圆锥混淆（Cone of Confusion，前方 $+\phi$ 与后方 $180^\circ-\phi$ 的 $\sin\phi$ 完全相等）**；若简单用高频衰减区分后方声源，又会与**穿墙衍射低通滤波**发生不可逆的频谱混淆（隔墙正前方声源会被误判为无遮挡正后方声源）！
2. **短暂声学脉冲消失后 `3–6s` 静默期的记忆蒸发与三维烟墙视线遮挡鸿沟（Belief Evaporation Across `3–6s` Silent Occlusions & 3D Visual Space Carving）**：高水平敌人在暴露一声脚步、水烟房跳落音或换弹/技能音效后，往往立刻切入 `Shift` 静步或卡在掩体死角静默架枪长达 `3–6s`。无状态反应式网络在声音停息的下一拍（`50ms` 后）即彻底遗忘威胁；而朴素的时间指数衰减热力图既不懂敌人沿可行走走廊以 `4.4 m/s` 机动扩散的拓扑边界，也无法利用第一人称 `103°` 水平视场角（HFov）执行精确的三维**视觉空间雕刻（Visual Space Carving）**——视线必须在实体墙壁、`Dark Cover` 球烟、`Blaze` 火墙与 `Sage` 实体玉墙表面严格截停，清空已目视排净的开阔区，同时保留烟后与掩体死角内尚未排清的概率质量。
3. **`Shift` 静步潜行声学隐蔽与回合读秒预算超时的对立统一鸿沟（Stealth Acoustic Discipline vs Hard Clock-Budget Guarantee）**：面对 `EnemyTier = 3` 在 `32.5m` 内听到奔跑脚步即提前 `0.17s` 架死爆头线的听觉伏击，盲目全程奔跑（`Speed > 3.05 m/s`）会导致极高迎头暴毙率；反之，若在转点、捡拾掉落爆能器或包后极限回防时过度贪恋 `Shift` 静步（移速降低约 `45%`），又会导致来不及完成 `4.0s` 下包或 `7.0s` 拆包而输掉回合。系统必须从动力学与时间预算上严格保证 **`ShiftWalkTimeoutLosses == 0`**。
4. **残局 `1v1` 包后心理博弈（`Fake-Defuse` 假拆骗拉 vs 全掩体 `Audio-Hold` 听音拉枪）鸿沟（`1v1` Post-Plant Psychological Game Theory）**：在 `1v1` 残局中：
   - **防守回防方（Retake）**：`EnemyTier = 3` 攻方下包后完全缩在实体掩体后（`0` 开阔视线暴露），直到听见 `SpikeDefuseTap` 首帧高频 `"plink"` 才按 `75%` 快拉（`0.38–0.65s`）或 `25%` 耐心慢拉（`1.05–1.38s`）闪身击杀低头拆包者。回防智能体若直接按死 `7.0s` 真拆必被拉出秒杀，必须学会**点按 `0.40s` 假拆发声诱敌 -> 秒松手切回 `Vandal` 急停对准信念切线预瞄 `1.75s` -> 击毙被引出的守包敌兵后再完成 `7.0s` 真拆**；
   - **进攻守包方（Post-Plant Clutch）**：`EnemyTier = 3` 防守方全程 `IsShiftWalking = true` 零脚步静步摸近包点，传统不断探头看包的守包方式极易被静步摸到的敌人提前架死；进攻智能体必须学会**全掩体死藏零暴露（`Audio-Hold`），纯靠双耳捕捉 `SpikeDefuseTap` `"plink"` 瞬间闪身预瞄爆能器一击毙敌**。
5. **烟雾/火墙全盲遮挡下的声源定位急停穿烟压制与绝对零友伤红线鸿沟（Blind Smoke Gunfire Suppression Under Strict Zero-Friendly-Fire）**：当敌兵在 `Omen` `Dark Cover` 球烟内或 `Phoenix` `Blaze` 火墙后开火（`Gunfire` `55.0m`）时，屏幕像素完全不可见目标；智能体需凭双耳方位与距离环在静止急停态实施短点射穿烟反制，但穿透不透明烟雾的子弹绝不允许擦伤烟后或侧翼推进的任何友军（跨全评测严格维持 **`FriendlyFireHits == 0`**），同时新增双耳 CNN 与二维 `ConvGRU` 后的全栈推理耗时仍须稳居 `20Hz / 50ms` 原速实时预算之内。

为用**单一统一模型权重（`runs/tactical-v33-audio-belief-20261225/fit_v33/checkpoint-tactical-audio-belief-v33.pt`，由 Stage `v32` `a1bdbeb0d9aa94e2b9717265ff13d7e0536cd323685459ad2a33a828bb16eb49` 无损热启动）**在 **`11D` 动作空间 `(3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)`、Schema `navigation-tactical-audio-belief-v33`、公开感官契约 `tactical-audio-belief-public-v1`** 下一次性跨越上述五大鸿沟（并预先按全席位对称接口 `ComputeBinauralAudioForSeat` 构建 C# 声学物理层，为下一阶段 Stage `v34` 多智能体自博弈联赛直接铺平底座），Stage `v33`（`R151_v33`）设计并实现了四层视听融合与时空信念记忆战术架构。

---

## 2. 总体架构蓝图、四零纯感官契约与代码同构映射

### 2.1 四零纯感官契约（Quad-Zero Pure-Sensory Contract: `tactical-audio-belief-public-v1`）

> [!IMPORTANT]
> Stage `v33` 将 `v32` 的“三零纯屏幕契约”严格推广至视听双模态的**四零纯感官不变量（Quad-Zero Pure-Sensory Invariants）**，在每一物理帧与策略拍同时强制执行以下硬边界：
> 1. **`external_agent_id_injected == 0`**：零外部英雄身份注入，4 职责英雄（`Phoenix / Omen / KAY/O / Sage`）第 `0` 帧及全帧 `100%` 由纯屏幕底栏纹章解码；
> 2. **`external_map_id_injected == 0`**：零外部地图编号注入，4 张三维地图（`Lotus / Ascent / Bind / Haven`）第 `0` 帧及全帧 `100%` 由纯屏幕与 `0.18ms` 2D RFFT 小地图互相关解码；
> 3. **`external_round_task_intent_injected == 0` & `runtime_astar_calls == 0`**：零外部回合意图指令注入、零运行期 A\* 寻路、四图小地图严格 `spotted: null`（实机敌兵贴脸晃身 `max_pixel_diff == 0`）；
> 4. **零声学透视不变量（Zero-Acoustic-Wallhack Invariant）**：C# [`FullMatchGameplayMode.Audio.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.Audio.cs) 的对称接口 `ComputeBinauralAudioForSeat(int listenerSeatId, Vector3 listenerEye, float listenerYawDeg, ...)` **仅输出听者第一人称左右耳包络 `binaural_audio`（形状 `(2, 8, 3)`，Schema `binaural-ear-envelope-v1`）**——**`0` 世界坐标 `(x, y, z)`、`0` 真值距离标量、`0` 声源实体 ID 泄露**；且当视野外敌兵静止、下蹲或 `Shift` 静步（`Speed <= 3.05 m/s`）时，双耳张量与无敌空场逐元素严格一致（**`silent_enemy_max_audio_diff == 0.0`**）。

### 2.2 单权重四零纯感官 `4 Agents × 4 Maps` 四层视听信念战术控制数据流图

```mermaid
flowchart TD
    subgraph BASE0["底座 0 · 四零纯感官视听感知与 ConvGRU 时空信念记忆底座 (0 agent_id / 0 map_id / 0 intent / 0 acoustic_wallhack)"]
        SENS["PublicAudioBeliefObservationV33 — 280x150 RGB + 224x224 仅友军小地图 (spotted=null) + (2,8,3) 双耳包络 binaural_audio + 本体动作回执"]
        VIS32["冻结 v31/v32 纯屏幕感知栈 — AutonomousMapRecognitionNet + 0.18ms FFT-NCC 自定位 + Autonomous4AgentHudNetV32 (21头 HUD) + rgb_clean10 零域偏掩码"]
        AUD33["BinauralAudioPerceptionNetV33 — (B,2,8,3) + ILD 对比度 (L-R)/(L+R+eps) + 子帧差分 dt -> event(7) / sector(12x30deg) / dist(4) / occ(1) / audio_emb(32)"]
        BEL33["TemporalSpatialBeliefMemoryV33 — ConvGRUCell2d(8->16, k=3) 维护 40x40 信念网格 Bt 与隐态 ht (上采样 160x160): 4.4m/s 可行走马尔可夫扩散 + 103deg 3D 射线视觉雕刻 (遇墙/烟/火墙/玉墙截停) + 双耳扇环投影 (2.8m 友军掩码剔除)"]
    end

    subgraph L1["第一层 (顶层 · 事件/秒级) · 108D 四英雄 x 四图宏观战略与五模态战术姿态大脑"]
        CMD33["AudioBeliefMacroCommanderNetV33 (108D = 88D_v32 + 20D_audio_belief) -> buy(9) + site_macro_ABC(10, -1e9 Site-C 掩码) + agent_utility_intent(10) + tactical_posture(5) + value(1)"]
        POST5["五模态战术姿态 tactical_posture(5): normal_pace / shift_stealth_walk / fake_defuse_bait / audio_cover_hold / smoke_audio_suppress"]
    end

    subgraph L2["第二层 (中层 · 200-500ms 空间几何级) · 信念峰值道具清角、声学三维预瞄与五门零友伤穿烟压制规划器"]
        PLAN33["Layer2AudioBelief3DSpatialPlannerV33 — 继承 UniversalMapConditionedSubgoalNet (0 A*) + 12 技能 Gate L2-A/B/C 零伤害硬门"]
        FLUSH["3-6s 静默死角信念峰值道具驱离 — 锁定 ConvGRU Bt 高置信盲区口袋投射 FRAG/ment / Hot Hands / Paranoia / ZERO/point / 闪光清点"]
        PREAIM["声学-信念三维爆头线预瞄覆盖 + plan_safe_smoke_suppression_burst (5道零友伤急停穿烟短点射安全门)"]
    end

    subgraph L3["第三层 (底层 · 20Hz->60Hz 毫秒运动与心理博弈微控级) · 静步纪律、假拆骗拉、听音藏掩体与零误伤底盘"]
        STEALTH["StealthDisciplineCoordinatorV33 — <=30m 未惊动威胁区自动 act[2]=1 Shift 静步 + 硬时钟预算与 friendly_spike_dropped 冲刺强覆盖 (ShiftWalkTimeoutLosses==0)"]
        FAKE["FakeDefuseBaitMicroControllerV33 — 0.40s 点包触发 plink -> 秒切 Vandal 急停架死信念切线 1.75s 反杀快/慢拉敌兵 -> 7.0s 真拆到底"]
        HOLD["AudioCueCoverHoldCoordinatorV33 — 包后 100% 实体掩体死藏零暴露 -> 捕捉 SpikeDefuseTap plink 瞬间闪身预瞄击杀静步回防敌"]
        CHASSIS["P0 传出副本背闪本能 + FourAgentUtilityComboController + 双轨锁敌 (duel_ac) + 4 层零友伤枪管锁 + 60Hz [0.32,0.36,0.32] 连续 HID 底盘"]
    end

    SENS --> VIS32 --> BEL33
    SENS --> AUD33 --> BEL33
    VIS32 --> CMD33
    AUD33 --> CMD33
    BEL33 --> CMD33 --> POST5
    POST5 --> PLAN33
    BEL33 --> PLAN33
    AUD33 --> PLAN33
    PLAN33 --> FLUSH & PREAIM
    POST5 --> STEALTH & FAKE & HOLD
    FLUSH & PREAIM --> CHASSIS
    STEALTH & FAKE & HOLD --> CHASSIS
```

### 2.3 架构层级、Python/C# 源码类与单一统一检查点模块同构对照矩阵

| 架构层级 | 时间尺度 / 预算 | 核心职责与数学/物理不变量 | 对应 Python / C# 源码类与函数（`100%` 代码同构） | 单一检查点权重键 (`checkpoint-tactical-audio-belief-v33.pt`) |
| --- | --- | --- | --- | --- |
| **C# `60Hz` 对称双耳 HRTF 声学引擎与 `EnemyTier = 3` 听觉对手** | `60Hz` 物理步（每 `50ms` 聚合 `3` 个子帧，预留全席位对称调用供 `v34` 自博弈直接复用） | 模拟 6 类战术声源（`FootstepRun / HighDropLand / Gunfire / SpikePlantCue / SpikeDefuseTap / UtilityOrDoorCue`）；Rayleigh 头影 ILD + Blauert `f=6` 耳廓凹槽前后解耦 + 穿墙 `-6dB` 低通；`Speed <= 3.05 m/s` 严格 `0.0` 脚步辐射（`silent_enemy_max_audio_diff == 0.0`）；`EnemyTier = 3` 对称零透视听音预瞄、死藏听拆包快/慢双节奏拉枪与静步回防 | `FullMatchGameplayMode.Audio.cs`<br/>`ComputeBinauralAudioForSeat`<br/>`TacticalSoundKind` | 引擎物理契约锁定（`CA-VAL-AIM v2.15.0` 原生只读 + `Lotus` 碰撞 SHA 锁定） |
| **底座 0A：纯感官双耳听觉感知网络** | 每拍 `50ms`（轻量 1D/2D 频时卷积 `< 0.25ms`） | 输入 `(B, 2, 8, 3)` 双耳包络，显式构造归一化 ILD 对比度 `(L-R)/(L+R+eps)` 与子帧时序差分 $\Delta_t$；并行解码 7 类声源事件、12 个 `30°` 自我中心方位扇区、4 档距离环、穿墙遮挡概率与 `32D` 声学嵌入 | `PublicAudioBeliefObservationV33`<br/>`public_audio_belief_from_response`<br/>`BinauralAudioPerceptionNetV33` | `binaural_audio_net`<br/>+ 冻结 `v31/v32` `four_agent_hud_net` / `map_recognition_net` / `round_net` |
| **底座 0B：`ConvGRU` 拓扑时空信念记忆** | 每拍 `50ms`（`40×40` 网格卷积门控循环 + `160×160` 上采样 `< 0.45ms`） | `ConvGRUCell2d(in_ch=8, hid_ch=16, kernel_size=3)` 持续维护概率信念场 $B_t$ 与隐态 $\mathbf{h}_t$：`4.4 m/s` 可行走马尔可夫走廊扩散（跨越 `3–6s` 静默遮挡）+ `103°` HFov 三维射线扇视觉空间雕刻（遇墙/烟/火墙/玉墙严格截停）+ 双耳扇环投影（`2.8m` 友军小地图排斥掩码） | `TemporalSpatialBeliefMemoryV33`<br/>`ConvGRUCell2d` | `spatial_belief_memory` (`ConvGRUCell2d` + readout 校准头) |
| **第一层（顶层）：`108D` 宏观战略与五模态战术姿态大脑** | 事件 / 秒级（`BuyPhase` + 潜行/残局博弈态切换） | `108D = 88D_v32 + 20D_audio_belief`；保持二包点 `Site C` `-1e9` 硬掩码与武器优先异构技能商店；输出 `buy(9)`、`site_macro_ABC(10)`、`agent_utility_intent(10)`、**`tactical_posture(5)`** 与 `value(1)` | `AudioBeliefMacroCommanderNetV33` (`108D`) | `audio_belief_commander_net`<br/>`four_agent_commander_net` |
| **第二层（中层）：信念峰值清角与五门零友伤穿烟压制层** | `200–500ms` 空间几何级（`0` 运行期 A\*） | 针对 `3–6s` 静默遮挡高信念口袋调度 12 技能驱离；未见敌前按双耳/信念峰值覆盖三维爆头线预瞄角；`plan_safe_smoke_suppression_burst` 通过 5 道零友伤安全门执行静止急停穿烟短点射 | `Layer2AudioBelief3DSpatialPlannerV33`<br/>`plan_safe_smoke_suppression_burst` | `universal_subgoal_net`<br/>`v23_base` |
| **第三层（底层）：`Shift` 静步纪律、`1v1` 假拆/藏掩体微控与零误伤底盘** | `20Hz` 决策 -> C# `60Hz`（`[0.32, 0.36, 0.32]` 最小加加速度插值） | `<= 30m` 静步潜行 + 时钟预算与掉包冲刺硬覆盖（`ShiftWalkTimeoutLosses == 0`）；`0.40s` 点包假拆 -> `1.75s` 信念切线急停架枪 -> `7.0s` 真拆；全掩体听 `plink` 闪身守包；4 层零友伤护盾 | `StealthDisciplineCoordinatorV33`<br/>`FakeDefuseBaitMicroControllerV33`<br/>`AudioCueCoverHoldCoordinatorV33`<br/>`HierarchicalAutonomousAudioBeliefActorV33` | `duel_ac`<br/>`multimap_combat_net`<br/>`combat_net` (100% 冻结) |

---

## 3. C# `60Hz` 对称双耳 HRTF 心理声学物理引擎与 `EnemyTier = 3` 听觉战术对手（`FullMatchGameplayMode.Audio.cs`）

### 3.1 六类真实 VALORANT 战术声学事件物理规格矩阵（`TacticalSoundKind`）

在保持 `CA-VAL-AIM v2.15.0` 原生底座只读与 `maps/lotus/collision.json` SHA-256（`f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780`）逐字节锁定的前提下，[`engine/overlay/FullMatchGameplayMode.Audio.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.Audio.cs) 在 `60Hz` 物理主循环中为场上所有活动席位对称建模了 **6 类战术声学事件（`TacticalSoundKind`）**，其可听半径、频谱包络基底 $\mathbf{S}_k \in \mathbb{R}_+^8$ 与静音物理触发条件严格对齐 VALORANT 竞技声学规范：

| 枚举序号与名称 (`TacticalSoundKind`) | 最大可听半径 $R_{\max}$ | 主导频段特征（`8` 频带 $f \in \{0,\dots,7\}$） | C# `60Hz` 物理触发条件与严格静音不变量 | 核心战术博弈意义 |
| --- | :---: | --- | --- | --- |
| **1. `FootstepRun`**<br/>（奔跑脚步声） | **`32.5m`** | 中低频步态冲击（$f=1..4$ 主导，$f=5..6$ 地面擦音） | 仅在水平移速 `Speed > 3.05 m/s` 且未按静步/下蹲时辐射；**当 `Shift` 静步（`act[2]==1`）、下蹲（`act[2]==2`）或 `Speed <= 3.05 m/s` 时辐射幅值严格为 `0.0`**；友军脚步按 VALORANT HRTF 混音标准衰减 **`-15dB`（`0.18x`）** | 区分莽撞冲锋与 `Shift` 静步摸点；`EnemyTier = 3` 听见奔跑脚步即提前 `0.17s` 预瞄爆头线 |
| **2. `HighDropLand`**<br/>（高处跳落重踏音） | **`32.5m`** | 低频重击瞬态脉冲（$f=0..3$ 强峰值） | 垂直下落高差 **`>= 0.85m`** 着陆瞬间强制触发（即使落地瞬间按住 `Shift` 亦不可消音，如 `Bind B Hookah` 水烟房跳窗空降或 `Ascent A Heaven` 跳下包点） | 精准暴露敌人从三维高台空降切入包点的时刻与方位 |
| **3. `Gunfire`**<br/>（武器开火枪声） | **`55.0m`** | 全频段高能瞬态宽带爆裂（$f=1..7$ 强能量） | 任何步枪/冲锋枪/手枪击发帧触发，**包含在 `SmokeVolume`（`Dark Cover` 球烟）内部或 `Phoenix` `Blaze` 火墙后盲射开火** | 支撑“听声辨位急停穿烟反制（Smoke Gunfire Suppression）”与跨半图交火态势感知 |
| **4. `SpikePlantCue`**<br/>（爆能器安放按键音） | **`34.0m`** | 中高频电子键盘激活与读条脉冲音（$f=4..6$） | 进攻方按住 `act[8]==1` 启动 `4.0s` 下包首帧及读条周期触发 | 向防守回防方暴露包点内具体下包方位（默认位 vs 开阔位）并启动回防倒计时 |
| **5. `SpikeDefuseTap`**<br/>（拆包触碰 `"plink"` 与半程高谐波音） | **`34.0m`** | 极清脆高频金属瞬态 **`"plink"`**（$f=5..7$ 尖锐能量峰） | **防守方触碰 `act[8]==1` 的第 `1` 个物理帧立即辐射**——哪怕仅点按 **`0.35s` 的 `Fake-Defuse` 假拆**也会完整发出 `"plink"`！达 `3.5s` 半程检查点时叠加高阶谐波提示音 | 构成残局 `1v1` 假拆骗拉（`Fake-Defuse Bait`）与全掩体听音守包（`Audio-Hold`）的双向博弈锚点 |
| **6. `UtilityOrDoorCue`**<br/>（技能施放与旋转石门轰鸣） | **`36.0m`** | 中频相位/电磁脉冲（$f=3..6$）或低频石门摩擦轰鸣（$f=0..2$） | 12 项技能投掷/脉冲释放瞬间，以及 `Lotus` `RevolvingDoor` 按钮激活后 `180°` 旋转期间持续石门轰鸣 | 提前预警侧翼 `Lotus` 石门绕后、敌闪前摇或暗影传送落点 |

### 3.2 对称第一人称双耳 HRTF 合成方程与“前后耳廓凹槽 $\perp$ 穿墙衍射低通”正交解耦定理

为在 **`0` 声源坐标泄露**下让神经网络仅凭 `(2, 8, 3)` 耳机包络即可同时无二义地解算 **`360°` 全向方位角（消除前后圆锥混淆）**、**距离档位**与**是否隔墙遮挡**，`ComputeBinauralAudioForSeat(int listenerSeatId, Vector3 listenerEye, float listenerYawDeg, ...)` 在每个 `60Hz` 子帧 $\tau \in \{0, 1, 2\}$ 对半径 $d < R_{\max}$ 内的有效声源执行四步心理声学变换：

1. **平方反比 + 平滑截断距离衰减 $A_{\text{dist}}(d, R_{\max})$ 与人类方位感知微抖动**：
   设听者双耳中心三维位置为 $\mathbf{p}_L$、水平朝向角为 $\psi_L$，声源三维位置为 $\mathbf{p}_S$，欧氏距离 $d = \|\mathbf{p}_S - \mathbf{p}_L\|_2$。当 $d \ge R_{\max}$ 时 $A_{\text{dist}}(d, R_{\max}) \equiv 0$；当 $d < R_{\max}$ 时采用近场正则化平方反比与余弦滚降截断乘积：
   $$A_{\text{dist}}(d, R_{\max}) = \frac{1}{1 + (d / d_0)^2}\cdot\left(1 - \left(\frac{d}{R_{\max}}\right)^2\right)^2, \qquad d < R_{\max}$$
   对非零声源事件，叠加符合人类双耳最小可觉差（MAA）的有界方位角微抖动 $\tilde{\phi} = \phi_{\text{rel}} + \epsilon_{\text{aud}}$，其中 $|\epsilon_{\text{aud}}| \le 2.5^\circ$（$\tilde{\phi}=0^\circ$ 为正前方，$+90^\circ$ 为正右方，$\pm 180^\circ$ 为正后方）；**在无有声事件的子帧严格零噪声注入（$\epsilon_{\text{aud}} \equiv 0$），从数学上保证 `silent_enemy_max_audio_diff == 0.0`**。

2. **频率相关 Rayleigh 球形头影双耳强度差（Frequency-Dependent Head-Shadow ILD）**：
   高频声波波长短于人头直径，产生显著头影遮蔽；低频声波绕射人头，双耳幅度趋近相等。对第 $f \in \{0, \dots, 7\}$ 频带，左右耳头影增益因子定义为：
   $$G_L(f, \tilde{\phi}) = 1 - \alpha_f \sin\tilde{\phi}, \qquad G_R(f, \tilde{\phi}) = 1 + \alpha_f \sin\tilde{\phi}, \qquad \alpha_f = 0.28 + 0.44\,\frac{f}{7}$$
   其中 $\tilde{\phi} > 0$（声源在右侧）时右耳增益增强、左耳受头影衰减，高频段（$f=7, \alpha_7 = 0.72$）左右耳能量比可达 $6.15 : 1$（约 $15.8\,\text{dB}$），赋予模型极高的横向方位角分辨率。

3. **Blauert 耳廓腔共振凹槽（Pinna Concha Notch）与穿墙衍射低通的谱正交设计**：
   > [!TIP]
   > **为什么后方声源不能简单建模为宽带高频衰减？** 因为当正前方敌人隔着一堵墙奔跑时，墙体衍射同样会削弱高频能量！为使 **$360^\circ$ 前后半球消歧**与**穿墙遮挡检测**在 8 频带空间完全正交，`FullMatchGameplayMode.Audio.cs` 引入真实人类外耳廓心理声学（Blauert Directional Bands）：
   > - **后方半球声源（$\cos\tilde{\phi} < 0$）**：外耳廓甲腔干涉在**窄带 $f = 6$** 处产生特征谱凹槽（Pinna Concha Spectral Notch），而最高频带 $f = 7$ 不受单调滚降压制；
   > - **前方半球声源（$\cos\tilde{\phi} > 0$）**：外耳廓收集效应在**临场感频带 $f = 4$** 处产生正向共振增益（Frontal Presence Boost）；
   > - **穿墙衍射遮挡（$\neg\text{LOS}_{3\text{D}}(\mathbf{p}_L, \mathbf{p}_S)$）**：当听者与声源间三维碰撞射线被实体墙体阻断时，施加随频率单调线性递减的衍射低通滤波器（约 `-6dB` 高频滚降）：
   >   $$W_{\text{occ}}(f) = \begin{cases} 1.0, & \text{若 } \text{LOS}_{3\text{D}}(\mathbf{p}_L, \mathbf{p}_S) = \text{True}, \\ 0.72 - 0.30\,\dfrac{f}{7}, & \text{若被实体墙阻隔 } (\neg\text{LOS}_{3\text{D}}). \end{cases}$$

   综合单声源在第 $c \in \{L, R\}$ 耳、频带 $f$、子帧 $\tau$ 的能量贡献并对多声源线性叠加非线性压缩后，得到公开观测包络 $E_c(f, \tau)$：
   $$E_c(f, \tau) = \tanh\!\left(\sum_{m \in \mathcal{M}_\tau} \gamma_{\text{team}}(m)\, S_{k_m}(f)\, A_{\text{dist}}(d_m, R_{\max,k_m})\, G_c(f, \tilde{\phi}_m)\, P_{\text{pinna}}(f, \cos\tilde{\phi}_m)\, W_{\text{occ},m}(f)\right) \in [0, 1)$$
   其中 $\gamma_{\text{team}}(m) = 0.18$（当 $m$ 为友军脚步 `-15dB`）或 $1.0$（敌方声源及全局交互声源）。由于 $P_{\text{pinna}}(f, \cos\tilde{\phi})$ 的非单调局部凹槽/峰值特征向量 `[0, 0, 0, 0, +boost, 0, -notch, 0]` 与 $W_{\text{occ}}(f)$ 的单调斜坡向量在 $\mathbb{R}^8$ 频谱空间线性无关，下游 `BinauralAudioPerceptionNetV33` 可以同时精确分离“隔墙正前方”与“无遮挡正后方”。

### 3.3 `EnemyTier = 3`：对称零透视听觉战术对手行为状态机

为真实检验智能体的潜行纪律与残局心理博弈能力，C# 引擎新增 **`EnemyTier = 3`（Auditory-Tactical Opponent）**，该对手严格遵循与玩家完全对称的零透视感官约束（无任何全图坐标外挂）：
1. **奔跑脚步声源走廊预瞄伏击（Footstep Pre-Aim Ambush）**：一旦玩家或进攻方在 `<= 32.5m` 范围内未按 `Shift` 奔跑发出 `FootstepRun`，`EnemyTier = 3` 立即将枪口锁定在声音传来的走廊切线爆头高度，并在目标闪出拐角时以 **`0.17s`** 职业级预瞄反应瞬间开火（而对全程 `Shift` 静步摸近的目标仅具备常规未预瞄反应时间）。
2. **包后全掩体死藏与双节奏听拆包拉枪（Disciplined Post-Plant Cover Tuck & Dual-Tempo Swing）**：当 `EnemyTier = 3` 处于守包残局时，会完全缩入包点紧邻的实体掩体后（对爆能器保持 **`0` 持续开阔视线暴露**，彻底免疫常规远端直架清点）；一旦听见 `34.0m` 内传来 `SpikeDefuseTap` 首帧 `"plink"`，按混合策略博弈分布执行拉枪：
   - **`75%` 概率快速闪身（Fast Peek，`0.38–0.65s` 延迟）**：直接惩罚真拆不松手的莽撞回防者；
   - **`25%` 概率纪律性慢拉（Disciplined Delayed Peek，`1.05–1.38s` 延迟）**：专门反制仅架枪 `< 0.8s` 就急于二次低头拆包的浅层假拆者，倒逼智能体建立完整的 **`1.75s`** 信念切线急停架枪窗口。
3. **包后回防全程 `Shift` 静步摸点（Silent Retake Approach）**：当 `EnemyTier = 3` 作为防守方执行残局回防时，进入包点 `32.5m` 警戒圈后自动开启 `IsShiftWalking = true`（`Speed <= 3.05 m/s`，**`0.0` 脚步声辐射**），直至摸到爆能器旁按下拆包键发出第一声 `SpikeDefuseTap` `"plink"`，从而彻底淘汰依赖“听回防脚步声再探头”的低阶守包策略。

---

## 4. Python 四层视听融合与时空信念记忆神经网络建模（`hierarchical_v33_audio_belief.py`）

### 4.1 底座 0A：纯感官双耳频时感知网络（`BinauralAudioPerceptionNetV33`）

[`src/valorant_lab/navigation/hierarchical_v33_audio_belief.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/src/valorant_lab/navigation/hierarchical_v33_audio_belief.py) 中的 `PublicAudioBeliefObservationV33`（由 `public_audio_belief_from_response` 严格过滤构造）拒绝任何非公开字段，仅向 `BinauralAudioPerceptionNetV33` 馈入当前 `50ms` 窗口内的双耳包络张量 $\mathbf{E} \in \mathbb{R}^{B \times 2 \times 8 \times 3}$。网络在输入层显式构造**物理归纳偏置特征通道**：
$$C_{\text{ILD}}(f, \tau) = \frac{E_L(f, \tau) - E_R(f, \tau)}{E_L(f, \tau) + E_R(f, \tau) + 10^{-5}}, \qquad \Delta_t E_c(f, \tau) = E_c(f, \tau) - E_c(f, \max(0, \tau - 1))$$
将左耳包络 $E_L$、右耳包络 $E_R$、归一化双耳强度差对比度 $C_{\text{ILD}}$、双耳总能量和 $E_L + E_R$ 及子帧一阶瞬态差分 $\Delta_t E_{L,R}$（精准捕捉 `SpikeDefuseTap` `"plink"` 与 `Gunfire` 在 `16.67ms` 子帧内的陡峭前沿）拼接为频时特征张量，经二维频时残差卷积主干提取 **`32` 维声学表征 `audio_emb (32)`**，并并行驱动 4 个结构化心理声学解码头：
- **`event_logits (7)`**：`0: Silence` + 6 类 `TacticalSoundKind` 后验分布；
- **`sector_logits (12)`**：以听者当前朝向 $\psi_{\text{self}}$ 为零基准的自我中心 $360^\circ$ 方位角划分（每扇区 $30^\circ$）；
- **`dist_logits (4)`**：离散声源距离环（近距贴身 `[0, 9m)` / 中近距交火 `[9, 20m)` / 中远距警戒 `[20, 34m)` / 远距枪声 `[34, 55m]`）；
- **`occ_logit (1)`**：基于高频滚降斜率与耳廓凹槽正交特征判别声源是否处于隔墙非通视状态（$P_{\text{occ}} = \sigma(\text{occ\_logit})$）。

### 4.2 底座 0B：`ConvGRU` 拓扑时空信念记忆（`TemporalSpatialBeliefMemoryV33`）与三维视觉空间雕刻

为解决敌人在暴露短暂声响后切入 `3–6s` 静默潜行期的**部分可观测状态估计（POMDP Belief Filtering）**问题，`TemporalSpatialBeliefMemoryV33` 在当前识别出的地图可行走拓扑网格 $W_{\text{map}} \in \{0, 1\}^{40 \times 40}$（并同步上采样对齐至 `160×160` 高清导航分辨率）上维护循环隐状态 $\mathbf{h}_t \in \mathbb{R}^{16 \times 40 \times 40}$ 与归一化敌方存在信念热力图 $B_t \in [0, 1]^{40 \times 40}$：

1. **沿可行走走廊的马尔可夫拓扑扩散算子（Walkable Markov Corridor Diffusion）**：
   在每拍 $\Delta t = 0.05\,\text{s}$ 开始时，上一拍信念质量 $B_{t-1}$ 仅向四邻域/八邻域可行走栅格按最大战术机动速度 $v_{\text{diff}} = 4.4\,\text{m/s}$ 执行各向同性马尔可夫传播，被实体墙阻隔的不可行走栅格强制置零并重归一化局部通量：
   $$\tilde{B}_t = W_{\text{map}} \odot \Big((1 - \lambda_{\text{diff}})\,B_{t-1} + \lambda_{\text{diff}}\,\mathcal{K}_{3\times 3}^{\text{walk}}(B_{t-1})\Big)$$
   这使得一名在 `Ascent A Main` 或 `Bind B Hookah` 发出脚步后突然静步 `3–6s` 的敌人，其概率质量会真实地沿着可绕后走廊分岔向前推进，而绝不会穿墙泄漏或原地蒸发。

2. **`103°` HFov 三维高度场射线扇视觉空间雕刻（3D Ray-Fan Visual Space Carving）**：
   利用 `0.18ms` FFT-NCC 锁定的玩家三维视点 $(x_t, y_t + h_{\text{eye}}, z_t)$ 与朝向 $\psi_t$，在 VALORANT 标准 **`103°` 水平视场角**内投射密集三维射线扇。每条射线一旦碰到以下任一遮挡体即**立即截停**：
   - 公开地图三维高度场实体墙壁与高台断崖；
   - 当前活跃的球形烟雾体积 `SmokeVolume.Sphere`（如 `Omen` `Dark Cover`）；
   - 当前活跃的线状火焰幕墙 `SmokeVolume.Wall`（`Phoenix` `Blaze`）；
   - 当前存活的 `Sage` `Barrier Orb` 可破坏实体玉墙分段。

   射线自由穿过的无遮挡可见空域生成雕刻掩码 $M_{\text{carve},t}(u, v) \in [0, 1]$（若当前帧视觉检测器未在该扇区观测到敌兵，则将该扇区已目视排净区域的先验信念压零 $(1 - M_{\text{carve},t})\tilde{B}_t$；若直接目视锁敌，则在视线射线交点注入尖锐视觉观测峰），而**烟雾后方、火墙后方与拐角阴影死角内的信念质量得到 `100%` 完好保留**！

3. **带 `2.8m` 友军小地图排斥掩码的双耳声学扇环投影与 `ConvGRUCell2d` 循环更新**：
   当 `BinauralAudioPerceptionNetV33` 检测到非静默声源（$1 - P(\text{Silence}) > \tau_{\text{aud}}$）时，将自我中心 `12` 扇区后验 $P(\text{sector})$ 与 `4` 档距离环后验 $P(\text{dist})$ 旋转变换至世界北向坐标系，并与隔墙相容性掩码（$P_{\text{occ}}$ 高时抑制直视空域、增强隔墙走廊栅格）相乘得到声学似然场 $L_{\text{aud},t}(u, v)$；同时利用 `PublicMinimapTeamTrackerV31` 追踪的友军小地图坐标 $\mathcal{A}_t = \{\mathbf{p}_1^{\text{ally}}, \mathbf{p}_2^{\text{ally}}\}$ 施加 **`2.8m` 友军排斥掩码**，彻底滤除友军 `-15dB` 脚步或友军交火对敌情信念场的干扰：
   $$\hat{L}_{\text{aud},t}(\mathbf{x}) = L_{\text{aud},t}(\mathbf{x}) \cdot W_{\text{map}}(\mathbf{x}) \cdot \prod_{j \in \mathcal{A}_t} \mathbb{I}\!\left(\|\mathbf{x} - \mathbf{p}_j^{\text{ally}}\|_2 > 2.8\,\text{m}\right)$$
   最终将 `[扩散先验` $\tilde{B}_t$, `视觉雕刻掩码` $M_{\text{carve},t}$, `视觉观测峰` $O_{\text{vis},t}$, `声学似然场` $\hat{L}_{\text{aud},t}$, `可行走拓扑` $W_{\text{map}}$, `自我中心位置高斯核`, `包点掩码`, `友军掩码]` 共 **`8` 个空间通道**送入 **`ConvGRUCell2d(in_ch=8, hid_ch=16, kernel_size=3)`**：
   $$\mathbf{h}_t = \operatorname{ConvGRUCell2d}\!\left(\mathbf{X}_t \in \mathbb{R}^{B \times 8 \times 40 \times 40},\; \mathbf{h}_{t-1} \in \mathbb{R}^{B \times 16 \times 40 \times 40}\right), \qquad B_t = W_{\text{map}} \odot \sigma\!\left(\operatorname{Conv}_{1\times 1}(\mathbf{h}_t)\right)$$
   再经双线性上采样与高清可行走网格掩码校准输出 `160×160` 连续空间信念图 $B_t^{\text{160}}$，供第一层宏观指挥官、第二层信念峰值道具清角与第三层假拆预瞄切线实时查询。

### 4.3 第一层：`108D` 视听信念宏观指挥官（`AudioBeliefMacroCommanderNetV33`）与五模态战术姿态

`AudioBeliefMacroCommanderNetV33` 在完全继承 `v32` 的 `88D` 纯屏幕四英雄 × 四图状态向量、武器优先四职责异构商店（`compute_optimal_v32_4agent_economy_and_utility_buy`）以及二包点地图 `Site C` 槽位 `(2, 5, 8)` 置 `-1e9` 硬掩码的基础上，拼接 **`20` 维双耳听觉与 `ConvGRU` 时空信念摘要特征**（7 类声学事件后验、最大信念峰值强度 $\max B_t$、`30m` 警戒圈内未目视威胁质量、信念分布方位熵、距上次有声线索经过秒数 $\Delta t_{\text{silent}}$、已安放爆能器 `6m` 邻域信念密度、烟内敌方开火标志 `smoke_gunfire_detected`、当前回合剩余时间宽裕度等），形成统一的 **`108D` 全局态势输入**，并行输出 5 组策略与价值头：
1. **`buy_logits (9)`**：武器优先 + 四职责异构余钱技能商店决策；
2. **`site_macro_ABC (10)`**：四图可变包点（`A / B / [C]`）进攻、转点、驻防与回防宏观路由；
3. **`agent_utility_intent (10)`**：四英雄 12 技能战术意图（含紧急 `Sage Wall-Defuse` 与掩体自奶/奶队友）；
4. **`tactical_posture (5)`（Stage `v33` 新增核心战术姿态头）**：
   - `0: normal_pace`（常规全速推进/转点与标准阴影切角排点）；
   - `1: shift_stealth_walk`（`<= 30m` 抵近未惊动高信念区或绕后侧翼时启动 `Shift` 零脚步声潜行）；
   - `2: fake_defuse_bait`（残局回防面对掩体死藏敌兵时启动 `0.40s` 点包假拆骗拉博弈）；
   - `3: audio_cover_hold`（残局包后守包面对静步回防敌兵时启动 `100%` 实体掩体死藏听 `"plink"` 闪身博弈）；
   - `4: smoke_audio_suppress`（烟雾/火墙后捕捉到敌方 `Gunfire` 时启动五门零友伤急停穿烟短点射压制）；
5. **`value (1)`**：供信任域锚定在线 PPO 训练使用的状态价值估计 $V_\phi(\mathbf{s}_{108\text{D}})$。

### 4.4 第二层：静默遮挡信念峰值道具清角与五门零友伤急停穿烟压制（`Layer2AudioBelief3DSpatialPlannerV33`）

`Layer2AudioBelief3DSpatialPlannerV33` 在保留 `UniversalMapConditionedSubgoalNet`（**`runtime_astar_calls == 0`**）与 12 技能 `Gate L2-A/B/C` 零伤害安全门的同时，将 `ConvGRU` 信念场 $B_t^{\text{160}}$ 与双耳定位直接转化为三项三维空间几何能力：

1. **`3–6s` 静默死角信念峰值道具驱离（Belief-Peak Utility Flushing）**：
   当敌兵在死角发出声响后静默潜伏 `3–6s`，屏幕没有任何敌人像素，但 `ConvGRU` 信念网格在该未雕刻口袋内保持显著局部极大值 $\mathbf{x}^* = \arg\max_{\mathbf{x} \in \Omega_{\text{occ}}} B_t^{\text{160}}(\mathbf{x}) \ge \tau_{\text{flush}}$ 时，第二层自动将英雄驱离/压制技能（`KAY/O` `FRAG/ment` 破片雷与 `ZERO/point` 压制刀、`Phoenix` `Hot Hands` 火球与 `Curveball` 曲球闪、`Omen` `Paranoia` `25m` 穿墙近视波、`Sage` `Slow Orb` 减速冰球）的三维落点精确锚定至信念峰值 $\mathbf{x}^*$（经 `_solve_3d_parabola_pitch` 与 `Gate L2-C` 友军净空校验），实现如同职业选手般的“先听音记位、隔数秒仍精准一颗雷/一发穿墙盲区逼出死角老六”。
2. **声学-信念三维爆头线预瞄覆盖（Acoustic 3D Pre-Aim Override）**：
   在尚未目视接敌的机动阶段，一旦 `32.5m` 内出现高置信敌方声源或前方拐角外存在主导信念峰，自动将 `PublicShadowMapClearer3D` 的默认几何切角视线覆盖指向该声学/信念威胁走廊切点，并按该走廊公开高度场高差实时解算三维爆头线俯仰角 $\theta_{\text{pitch,3D}}$。
3. **五门零友伤急停穿烟短点射求解器（`plan_safe_smoke_suppression_burst`）**：
   当 `tactical_posture == smoke_audio_suppress` 激活时，绝不允许盲目移动扫射或误伤烟后队友，必须**同时通过全部 5 道安全门**才放行 `3–4` 发受控急停点射：
   - **Gate S-1（烟/火墙遮挡枪声双模态确认门）**：`BinauralAudioPerceptionNetV33` 检出高置信 `Gunfire`（或贴烟紧邻强敌声线索），且声源扇区射线上确实存在活跃不透明 `SmokeVolume`（`Dark Cover` / `Blaze`）阻挡直接视觉锁敌；
   - **Gate S-2（完全静止急停精准门）**：玩家当前水平速度已完成反向急停（`Speed <= 0.35 m/s` 且当拍移动指令置静止），确保步枪首发散布归零，维持全评测急停精准射击率 `>= 95%`；
   - **Gate S-3（穿烟全射程走廊零友军硬门）**：沿拟射击三维射线向烟内及烟后延伸 `55.0m`，校验 `±3.20m` 横向安全带与 `±8.5°` 锥角内无任何小地图友军投影，物理级锁死 **`FriendlyFireHits == 0`**；
   - **Gate S-4（短点射弹道控枪与弹药储备门）**：单次穿烟压制严格限制为 `3–4` 发短点射并强制插入后坐力复位冷却，且弹匣余弹 `>= 8` 发，杜绝打空弹匣在敌人出烟瞬间换弹暴毙；
   - **Gate S-5（自身掩体边缘与零敌闪突脸保护门）**：处于受敌闪突脸（P0 背闪优先）或自身多方向交叉裸露受击态时立即中止穿烟盲射。

### 4.5 第三层：`Shift` 静步纪律时钟保护与 `1v1` 假拆/藏掩体心理博弈微控制器

```mermaid
sequenceDiagram
    participant E as Godot 60Hz 双耳 HRTF 物理世界 & EnemyTier=3 听觉对手
    participant B0 as 底座0: BinauralAudioNet & ConvGRU 信念网格 Bt
    participant L12 as 第一/二层: 108D 姿态大脑 & 3D 信念几何层
    participant L3 as 第三层: Stealth / FakeDefuse / AudioHold 微控制器

    rect rgb(235, 248, 255)
    Note over E,L3: 博弈闭环 A：防守 1v1 回防 — Shift 静步摸近 + 0.40s 假拆骗拉 (Fake-Defuse Bait) 反杀死藏敌兵
    E->>B0: EnemyTier=3 下包后缩入实体掩体死藏 (0 开阔 LOS, 0 脚步辐射 -> silent_enemy_max_audio_diff == 0.0)
    B0->>L12: ConvGRU 维持包点紧邻掩体口袋信念峰 Bt; 时钟预算充裕 -> posture = shift_stealth_walk (1)
    L3->>E: StealthDisciplineCoordinatorV33 保持 act[2]=1 Shift 静步 (Speed <= 3.05m/s, 0 脚步暴露) 摸至 Spike 旁
    L12->>L3: 抵近 Spike 且周边掩体存在未排清信念质量 -> 切换 posture = fake_defuse_bait (2)
    L3->>E: [阶段1: 0.40s 点包] 按下 act[8]=1 仅 8 拍 -> 第 1 帧故意辐射 34.0m SpikeDefuseTap 高频 "plink"!
    L3->>E: [阶段2: 1.75s 急停预瞄] 立即松开 act[8]=0 瞬切 Vandal, 静止急停锁死 ConvGRU 最高信念掩体切线!
    E->>L3: EnemyTier=3 听见 "plink" 后按 0.38-0.65s(快拉) 或 1.05-1.38s(慢拉) 闪出掩体!
    L3->>E: 敌兵撞上已架好的三维爆头线准星被瞬间击毙 -> [阶段3: 7.0s 真拆] 无缝按住 act[8]=1 拆包获胜!
    end

    rect rgb(236, 252, 242)
    Note over E,L3: 博弈闭环 B：进攻 1v1 守包 — 100% 全掩体死藏 (Audio-Hold) 听音辨位闪身瞬秒静步回防敌
    E->>B0: 我方下包完成; EnemyTier=3 防守方全程 IsShiftWalking=true 零脚步摸向包点
    B0->>L12: ConvGRU 沿回防走廊以 4.4m/s 扩散潜在威胁带 -> posture = audio_cover_hold (3)
    L3->>E: AudioCueCoverHoldCoordinatorV33 收入 100% 实体掩体后静止待命 (0 探头暴露, 敌静步摸点无法抓到我方身位!)
    E->>B0: 敌兵摸至 Spike 按下拆包第 1 帧 -> ComputeBinauralAudioForSeat 传入 (2,8,3) SpikeDefuseTap "plink" 包络!
    B0->>L3: BinauralAudioPerceptionNetV33 毫秒级检出 P(SpikeDefuseTap) 峰值并锁定包位扇区
    L3->>E: 立即解除掩体潜伏, 全速闪身横拉急停预瞄 Spike 将正在低头拆包的敌兵一击爆头!
    end
```

1. **`StealthDisciplineCoordinatorV33`（`Shift` 静步潜行与零超时硬时钟预算覆盖）**：
   - 当智能体距离 `ConvGRU` 未惊动信念区或敌方驻防包点 `<= 30.0m`、当前未爆发正面目视交火且 `tactical_posture == shift_stealth_walk` 时，底层控制器将移动速度槽置为 **`act[2] == 1`（`Shift` 静步，`Speed <= 3.05 m/s`）**，使自身 `FootstepRun` 声辐射严格降为 `0.0`，彻底瓦解 `EnemyTier = 3` 的 `0.17s` 听音预瞄伏击。
   - **零静步超时数学保障（Hard Clock-Budget & Dropped-Spike Sprint Override）**：设当前距目标（包点下包位或已安放爆能器）的拓扑路径估计距离为 $d_{\text{topo}}$，全速奔跑速度 $v_{\text{run}} \approx 5.40\,\text{m/s}$，静步速度 $v_{\text{walk}} \approx 2.98\,\text{m/s}$，读条动作为 $T_{\text{act}} \in \{4.0\,\text{s}\text{ (下包)}, 7.0\,\text{s}\text{ (拆包)}\}$，安全交火清点裕度为 $T_{\text{buf}}$（进攻 `11.5s` / 包后回防 `8.5s`）。一旦回合或爆能器剩余时间 $T_{\text{rem}}$ 触发硬不等式：
     $$T_{\text{rem}} < \frac{d_{\text{topo}}}{v_{\text{walk}}} + T_{\text{act}} + T_{\text{buf}} \quad \lor \quad \text{friendly\_spike\_dropped} = \text{True}$$
     协调器**无条件立即解除 `Shift` 静步切回全速冲刺（`act[2] == 0`）**，从控制律层面严格保证 **`ShiftWalkTimeoutLosses == 0`**。

2. **`FakeDefuseBaitMicroControllerV33`（三阶段 `0.40s -> 1.75s -> 7.0s` 假拆骗拉状态机）**：
   - 仅在爆能器剩余爆炸时间充裕（$T_{\text{spike\_rem}} \ge 11.5\,\text{s}$，足以容纳 `0.40s + 1.75s` 博弈加 `7.0s` 全拆余量；若剩余时间迫近 `<= 8.8s` 则直接强拆到底或配合 `Sage Wall-Defuse`）且周边掩体存在未雕刻信念质量时触发：
     - **Phase 1（`0.40s / 8 ticks` 诱饵敲击）**：对准爆能器按下 `act[8] == 1` 持续 `0.40s`，在第 `1` 物理帧精准触发 `34.0m` `SpikeDefuseTap` `"plink"` 声波；
     - **Phase 2（`1.75s / 35 ticks` 信念切线静止架枪）**：第 `9` 拍立刻释放 `act[8] == 0` 瞬切 `Vandal` 主武器，执行零移速急停并将准星死死钉在 `ConvGRU` 信念峰值对应的掩体暴露切线爆头高度。由于 **`1.75s > 1.38s`**，该窗口同时完整覆盖 `EnemyTier = 3` 的 `75%` 快拉（`0.38–0.65s`）与 `25%` 纪律性慢拉（`1.05–1.38s`）全分布支持域！
     - **Phase 3（击杀确认后 `7.0s` 真拆到底）**：一旦在架枪期内击毙闪出的守包敌兵（或 `1.75s` 满窗确认无近距活敌），立即无缝切入 `7.0s`（或 `3.5s` 半程检查点续拆）真拆赢得残局。

3. **`AudioCueCoverHoldCoordinatorV33`（包后全掩体零暴露听音闪身控制器）**：
   - 当己方完成下包进入残局守包且未目视敌兵时，驱动角色退入对爆能器具有单步闪身切线、但对远端回防走廊完全零通视的 `100%` 实体掩体后静止潜伏（既不发出任何脚步声暴露自身藏身位，也不给静步回防敌兵任何直架偷人机会）；双耳持续监听 `BinauralAudioPerceptionNetV33`，一旦捕获 `P(SpikeDefuseTap)` 脉冲越过阈值（或近距莽撞敌脚步逼近掩体死线），在当拍（`< 50ms`）立即触发横拉闪身急停预瞄爆能器完成击杀。

---

## 5. `R151_v33` 云端 V100 五阶段联合训练与严格隔离六门评测管线设计

[`scripts/v33_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/scripts/v33_pipeline_cloud.py) 围绕**单一统一权重 `checkpoint-tactical-audio-belief-v33.pt`** 构建了从 Stage `v32` 无损热启动、训练与评测种子 `100%` 物理不交的闭环训练与终审管线：

| 管线阶段 | 数据规模与隔离种子分区（与未见评测集严格不交） | 优化目标与核心机制 | 硬性阶段准入不变量 |
| --- | --- | --- | --- |
| **Phase 0：`smoke`（四零契约与零声学透视冒烟）** | `4 Agents × 4 Maps = 16` 组在线对局 + 静默敌兵声学差分探针 | 验证从 Stage `v32` `a1bdbeb0d9aa94e2...` 无损加载全部 `21` 头视觉/4 图/12 技能模块、反射审计四零接口签名与对称 `(2, 8, 3)` HRTF 包络生成 | `16 / 16` 第 `0` 帧纯屏幕识图识英雄 `== 100.00%` 且 `silent_enemy_max_audio_diff == 0.0` |
| **Phase 1：`fit_audio_belief`（双耳听觉感知与 `ConvGRU` 时空信念训练）** | 多图多英雄 `EnemyTier = 3` 实机声学交互序列（含 6 类声源、前后半球、隔墙遮挡、`3–6s` 静默走廊机动、烟雾/火墙/玉墙遮挡与友军 `-15dB` 混音，按时序块隔离训练/验证集） | 多任务监督优化 `BinauralAudioPerceptionNetV33`（`event_logits(7)`, `sector_logits(12)`, `dist_logits(4)`, `occ_logit(1)`）与 `TemporalSpatialBeliefMemoryV33`（`ConvGRUCell2d` 在 `3–6s` 静默遮挡期的敌方拓扑信念召回率与已雕刻可见空域零假阳性损失） | 6 类声源事件与前后半球消歧高精度收敛；`3–6s` 静默期信念峰值准确追踪走廊拓扑且友军 `2.8m` 邻域零伪信念污染 |
| **Phase 2A：`108D` 视听信念指挥官蒸馏预热** | 均衡覆盖 `4 Agents × 4 Maps × A/B/[C]` 全经济/技能充能/声学态势/残局时钟组合状态集 | 蒸馏武器优先异构商店、`A/B/[C]` 包点路由、10 类职责技能意图与 **5 类 `tactical_posture`**（`normal_pace / shift_stealth_walk / fake_defuse_bait / audio_cover_hold / smoke_audio_suppress`） | 二包点地图 `Site C` 最大 logit **`<= -1e8`（实为 `-1e9`）**；时钟紧迫与掉包态 `100%` 抑制静步姿态 |
| **Phase 2B：`fit_ppo`（8 并发信任域锚定对抗 `EnemyTier = 3` 在线 PPO）** | 8 并发硬件加速 Godot 实机采样 `4×4` 混合听觉博弈切片（潜行侧翼、静默老六清角、`1v1` 假拆反杀、`1v1` 听音藏掩体、穿烟反制与 BO24 半场换边） | 在 **`100%` 冻结 `v32` 视觉感知、12 技能规划与步枪交战头（`duel_ac` / `multimap_combat_net` / `combat_net`）** 基础上在线优化 `audio_belief_commander_net`，严防遗忘任何四英雄 12 技能、急停手感与 `60Hz` 平滑度 | 仅晋升满足 **`zero_team_harm == True`** 且 **`ShiftWalkTimeoutLosses == 0`** 的最优单一权重 |
| **Phase 3：`eval_gates`（六大硬性晋升门禁全量终审 + 4 段真 `60.0 FPS` 实机录制）** | 冻结未见评测种子分区：四零契约/零声学透视探针 + `EnemyTier = 3` 五维听觉战术挑战集 + 零误伤/背闪审计 + `16` 场 `4×4` 完整 BO24 大满贯 + `64` 局四图三维导航/机关回归 + `8` 组 `20Hz` 原速实时审计 | 同一份单一统一权重 `checkpoint-tactical-audio-belief-v33.pt` 在每局开赛前强制清空全部地图定位器与 `ConvGRU` 隐状态 $\mathbf{h}_0 \equiv \mathbf{0}$，零特权闭环执行全部六门核查与 [`record_v33_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/scripts/record_v33_60fps_showcase_cloud.py) 逐物理帧录制 | `all_v33_gates_1_to_6_passed == True` |

---

## 6. 云端 V100 单一统一权重训练与六大硬性晋升门禁（`Gate V33-1` 至 `Gate V33-6`）验收总表

### 6.1 单一统一检查点身份与物理基准锁定

- **Stage `v33` 单一统一目标检查点**：`runs/tactical-v33-audio-belief-20261225/fit_v33/checkpoint-tactical-audio-belief-v33.pt`（SHA-256 `8fbbbfb625676632f012cede10d0ad411280e34e0cee1a99a295dde423971924`，Schema: `navigation-tactical-audio-belief-v33`，公开感官契约: `tactical-audio-belief-public-v1`，双耳声学包络契约: `binaural-ear-envelope-v1`，`11D` 动作空间 `(3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)`）
- **热启动父检查点（Stage `v32`）**：`runs/tactical-v32-4agents-20261223/fit_v32/checkpoint-tactical-4agent-multimap-v32.pt`（SHA-256 `a1bdbeb0d9aa94e2b9717265ff13d7e0536cd323685459ad2a33a828bb16eb49`）
- **物理碰撞与引擎底座锁定**：`CA-VAL-AIM v2.15.0` C# 原生底座源码只读锁定，`maps/lotus/collision.json` SHA-256 逐字节锁定为 `f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780`（Git 仓库严格保持 `0` `.glb` / `collision.json` / `.pt` 二进制文件入库）

### 6.2 六大硬性晋升门禁（`Gate V33-1` 至 `Gate V33-6`）与 4 段真 `60.0 FPS` 实机演示总表

> [!NOTE]
> 以下六大硬性晋升门禁与 4 段真 `60.0 FPS`（`16.67ms` 逐物理帧 `1:1` 渲染，`0` 事后插帧）视听信念博弈实机演示均由**同一份单一统一权重 `checkpoint-tactical-audio-belief-v33.pt`** 在四零纯感官契约（`external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`zero_acoustic_wallhack_verified == True`、`silent_enemy_max_audio_diff == 0.0`、`runtime_astar_calls == 0`、四图 `spotted: null` `max_pixel_diff == 0`）下对抗 `EnemyTier = 3` 听觉战术对手闭环执行（脱敏证据正本：`docs/worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json`）。

<!-- R151_FINAL_GATE_TABLE -->
| 验收硬门 | 硬性晋升红线 | `R151_v33` 单一统一权重实机闭环终审成绩 | 结论 |
| --- | --- | --- | :---: |
| **`Gate V33-1`：四零纯感官契约、零声学透视（`silent_enemy_max_audio_diff == 0.0`）、四图 `spotted=null`、第 `0` 帧 `4×4` 双维识别与双耳 HRTF 感知** | `external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`zero_acoustic_wallhack_verified == True`（仅 `(2,8,3)` 包络，`0` 坐标/距离/ID）、视野外静止/蹲/静步敌兵 `silent_enemy_max_audio_diff == 0.0`、四图 `spotted=null` `max_pixel_diff == 0`、全评测第 `0` 帧纯屏幕 4 图与 4 英雄识别 `== 100.00%`、`21` 头 HUD `>= 99.0%`、双耳声学事件与方位感知 `>= 94.0%` | 四零接口签名反射核验通过；四图 `spotted=null` `max_pixel_diff = 0`（四图全 `0`）；四图视野外静默/下蹲/`Shift` 敌兵 **`silent_enemy_max_audio_diff = 0.0`**；全评测 **`216/216 = 100.00%`** 第 `0` 帧及全帧纯屏幕 4 图识别 + **`216/216 = 100.00%`** 4 英雄识别；**`270,057`** 在线帧 `21` 头 HUD **`99.793%`**；留出双耳 7 类声源事件分类 **`100.00%`**、12 扇区（`30°`）方位准确率 **`100.00%`**（方位角平均绝对误差 **`1.583°`**） | **PASSED** |
| **`Gate V33-2`：对抗 `EnemyTier = 3` 的 64 局未见 `4×4` 视听信念与心理博弈残局（同种子配对 `v33` vs 耳聋 `v32` 消融）** | `v33` 总胜率 `>= 89.06% (57/64)`、较同种子配对耳聋 `v32` 净增 `>= +20.0%`、四大分面板均 `>= 13/16 (81.25%)`，且假拆点包 `>= 6`、诱敌拉枪 `>= 6`、听音守包击杀 `>= 6`、穿烟压制击杀 `>= 4` | **`v33 = 59/64 (92.19%)`** vs 同种子配对耳聋 `v32 = 32/64 (50.00%)`，**净胜率跃升 `+42.19%`**（救回 `28` 局）：① `stealth_flank_vs_audio_alert_t3` **`13/16 (81.25%)`** vs `8/16`（`+31.25%`）；② `postplant_1v1_fake_defuse_and_audio_hold` **`16/16 (100.0%)`** vs `5/16`（`+68.75%`）；③ `blind_audio_preaim_drop_door_and_smoke_fire` **`14/16 (87.50%)`** vs `5/16`（`+56.25%`）；④ `temporal_occlusion_belief_tracking_3to6s` **`16/16 (100.0%)`** vs `14/16`（`+12.50%`）；实机 `Shift` 静步 `47,237` 拍、未惊动潜行击杀 **`83`**、假拆点包 **`58`** 次、诱出死藏敌 **`6`** 次（假拆反杀 `6`）、听 `"plink"` 守包击杀 **`19`** 次、穿烟压制击杀 **`17`** 次 | **PASSED** |
| **`Gate V33-3`：跨全评测严格零静步超时（`ShiftWalkTimeoutLosses == 0`）、零友伤（含穿烟盲射 `0` 友伤）、12 技能全零误伤与未压制敌闪脊髓背闪** | 跨全部评测对局：`ShiftWalkTimeoutLosses == 0`、`FriendlyFireHits == 0`（含全部 `plan_safe_smoke_suppression_burst` 穿烟点射）、`TeamFireAndFragDamage == 0.0`、`SelfHarmDamage == 0.0`、`TeamFullFlashes == 0`、`SelfFullFlashes == 0`、`TeamParanoiaHits == 0`、`BarrierTrappedAllyViolations == 0`、`OpenSightlineUtilityDeaths == 0`；16 局未压制敌闪免全白率 `>= 90.0%` | 跨全 `216` 场对局 `ShiftWalkTimeoutLosses = 0`、`FriendlyFireHits = 0`（含全部穿烟点射）、`TeamFireAndFragDamage = 0.0`、`SelfHarmDamage = 0.0`、`TeamFullFlashes = 0`、`SelfFullFlashes = 0`、`TeamParanoiaHits = 0`、`BarrierTrappedAllyViolations = 0`、`OpenSightlineUtilityDeaths = 0`；16 局 Tier-3 未压制敌闪突脸威胁闪 `12 >= 10` 次、背闪躲过 `11` 次，免全白率 **`11/12 = 91.67% >= 90.0%`** | **PASSED** |
| **`Gate V33-4`：16 场 `4 英雄 × 4 地图`（全部 16 组合，含三包点 `Haven`）对抗 `EnemyTier = 3` 完整 BO24 `3v3` 大满贯锦标赛** | 单一统一权重整场 BO24 胜率 `>= 93.75%`（`>= 15/16`）、第 13 局半场自动换边 `16/16`、`0` 跨回合卡死、四职责武器优先异构商店合规率 `>= 99.0%`（`0` 保枪重买）、急停精准射击占比 `>= 95.0%`、`0` 友军误伤、12 项技能协同闭环无退化 | **`16/16 = 100.00%` 大满贯全胜夺冠**（`Phoenix / Omen / KAY/O / Sage` 全 `4/4`、`Lotus / Ascent / Bind / Haven` 全 `4/4`，含 `Ascent Sage 14:12` 与 `Haven Phoenix 14:12` 加时胜；总回合 `210/312 = 67.31%`，进攻 `69.57%`、防守 `64.90%`）；第 13 局半场换边空间合规 **`16/16 = 100.0%`**，`0` 跨回合卡死；**`440/440 = 100.00%`** 异构商店经济合规（`0` 保枪重买）；急停精准射击 **`96.95%`（`2,196/2,265`）**，`0` 友伤 | **PASSED** |
| **`Gate V33-5`：`v32` 48 局 `4×4` 12 技能签名挑战与 64 局四图三维导航/高度场爆头线预瞄/水烟房跳窗/`Haven A-B-C`/`Lotus` 旋转石门零退化** | 48 局签名技能挑战 `>= 91.67% (44/48)`（每英雄 `>= 10/12`）；64 局三维导航 `runtime_astar_calls == 0`、总严格到达率 `>= 93.75%`、首帧三维爆头线俯仰误差 `<= 4.0°`、旋转石门 `4/4`、跳窗 `>= 5/6`、`Haven A-B-C` `>= 5/6` | 48 局四英雄签名技能挑战达 **`47/48 = 97.92%`**（`Phoenix 12/12`、`Omen 12/12`、`KAY/O 12/12`、`Sage 11/12`，较 `v32` `46/48` 再升 `+2.09%`）；64 局四图三维导航严格到达 **`63/64 = 98.44%`**（首帧三维爆头线俯仰误差均值 **`2.006° <= 4.0°`**，`Lotus` 石门 **`4/4`**、`Bind` 水烟房跳窗 **`6/6`**、`Haven A-B-C` 三区转点 **`6/6`**） | **PASSED** |
| **`Gate V33-6`：`60Hz` 拟人平滑度无退化与 8 组 `4×4` `20Hz` 原速（`--agent-realtime`，含双耳 CNN + `ConvGRU` 更新）实时审计** | `twitch_rate <= 0.10%`、非闪避子帧 `>4.5°` 跳变 `== 0`、背闪子帧 `>14.0°` 跳变 `== 0`、连续段位姿 `>0.45m` 跳变 `== 0`；8 组 `20Hz` 原速实时通过 `>= 7/8 (87.5%)`、`0` 协议审计错误、`median_hz >= 19.3 Hz` | 跨 `270,127` 策略步 / **`810,501`** 个 `60Hz` 物理子帧抽搐率 **`0.0267% <= 0.10%`**（`72` 次）、非闪避子帧 `>4.5°` `0`（最大 `4.32°`）、背闪子帧 `>14.0°` `0`（最大 `12.24°`）、连续段位姿 `>0.45m` `0`（最大 `0.33m`）；8 组 `4×4` `20Hz` 原速实时 **`8/8 = 100.00%` 满分全通**（`0` 审计错误，中位 **`19.91 Hz`**，P95 推理耗时 `43.38 ms`） | **PASSED** |

#### Stage `v33` 新增 4 段真 `60.0 FPS`（`16.67ms` 逐物理帧 `1:1` 渲染，`0` 事后插帧）双耳听觉、潜行与时空信念博弈实机 WebP 演示清单

| 演示文件 (`docs/worklog/evidence/navigation-20261225/`) | 英雄职责 × 地图拓扑 | 核心视听信念与残局心理博弈实机看点 | 连续物理帧 / 分辨率 / 体积 / SHA-256 |
| --- | --- | --- | --- |
| [`v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp`](../worklog/evidence/navigation-20261225/v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp) | `KAY/O`（先锋）@ `Bind`（`seed=1710174`） | **`1v1` `Fake-Defuse` 假拆骗拉反杀**：抵近爆能器 `0.40s` 点包发出高频 `"plink"` -> 秒松手切回 `Vandal` 静止架死掩体暴露切线，一发爆头被引出拉枪的 `EnemyTier = 3` 守包敌 -> 无缝衔接 `7.0s` 真拆获胜 | `520` 连续物理帧 (`tick 40..559`, `8.67s` @ `60.0 FPS`) / `920x360` / `7.56 MiB` / `fcb33273f259746276023f35d6e73783ce14c16a376e30ea88833b6c2650a35f` |
| [`v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp`](../worklog/evidence/navigation-20261225/v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp) | `Phoenix`（决斗者）@ `Bind`（同种子双联屏 `paired_seed=1720282`） | **同种子 A/B 潜行声学对照**：左屏耳聋 `v32` 全速奔跑辐射 `32.5m` `FootstepRun` 惊动 `EnemyTier = 3` 遭 `0.17s` 听音预瞄秒杀；右屏 `v33` 全程 `act[2]==1` `0dB` `Shift` 静步摸后背刺未惊动守军并占领包点 | `480` 连续物理帧 (`tick 1..480`, `8.00s` @ `60.0 FPS`) / `960x360` / `9.80 MiB` / `b48a28d505ef796f60ad6665477ed6facb73a6bb2eb359bc548c8e846231b9ac` |
| [`v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp`](../worklog/evidence/navigation-20261225/v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp) | `KAY/O`（先锋）@ `Ascent`（`seed=1730300`） | **`1v1` 包后全掩体 `Audio-Cue Cover Hold` 听音穿烟守包**：下包后静默潜伏掩体零暴露 -> 对手在浓烟内全程静步摸包 -> 双耳捕捉首帧 `SpikeDefuseTap` `"plink"` 瞬间锁定 `1.58°` 声学射线穿烟击毙拆包者 | `234` 连续物理帧 (`tick 0..233`, `3.90s` @ `60.0 FPS`) / `920x360` / `3.23 MiB` / `34b520cca1c6a70b1b1bf20bf21fef745f8b169b29d7f2717ad2f1c50f73df41` |
| [`v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp`](../worklog/evidence/navigation-20261225/v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp) | `Sage`（哨卫）@ `Ascent`（`seed=1740401`） | **`ConvGRU` `160×160` 时空信念热力图追踪 + 五门零友伤双耳穿烟反制**：右栏实时可视化 `ConvGRU` 信念峰值与双耳方位罗盘，捕捉不透明烟幕后敌方开火声源并在静止急停态短点射穿烟击杀（`0` 友伤） | `282` 连续物理帧 (`tick 0..281`, `4.70s` @ `60.0 FPS`) / `920x360` / `4.43 MiB` / `0e05f543f501f72f8e5f11f6d09f713747cb2feef36879b0f9140f4f67845543` |
<!-- /R151_FINAL_GATE_TABLE -->

---

## 7. 官方锁定五阶段总体演进路线图（`v33 -> v37`，严格因果推进顺序 `2 -> 1 -> 4 -> 3 -> 5`）

随着 Stage `v32` 在固定 C# 规则 Bot 对手面前触及 `16/16 = 100.00%` BO24 胜率天花板，项目正式锁定从 Stage `v33` 通往 Stage `v37` 的**五阶段总体科研演进路线图（Master Roadmap `v33 -> v37`，按底层能力因果依赖严格执行方向顺序 `2 -> 1 -> 4 -> 3 -> 5`）**。

### 7.1 五阶段因果依赖拓扑与演进架构图（Order `2 -> 1 -> 4 -> 3 -> 5`）

```mermaid
flowchart LR
    V33["Stage v33 (方向 2 · 当前阶段)<br/>3D 双耳 HRTF + Shift 静步纪律<br/>+ ConvGRU 时空信念记忆 + 1v1 假拆博弈<br/>(预置全席位对称 ComputeBinauralAudioForSeat)"]
    V34["Stage v34 (方向 1 · 下一阶段)<br/>多智能体自博弈联赛<br/>Multi-Agent League Self-Play<br/>(全席位纯感官策略 / 协同破玉墙 / 双拉补枪)"]
    V35["Stage v35 (方向 4)<br/>四英雄 X 终极技能 + Operator 狙击威慑<br/>+ 终极点数/能量球与 Eco 捡枪保枪生态"]
    V36["Stage v36 (方向 3)<br/>去硬编码通用空间智能<br/>Tactical Affordance U-Net<br/>+ 100% Zero-Shot 未见新 3D 地图盲测 BO24"]
    V37["Stage v37 (方向 5)<br/>双流中央凹视觉 Foveated Vision<br/>+ 40m+ 亚像素锁头 + Spray Transfer<br/>+ Jiggle Peek 晃身骗枪微操极限"]

    V33 ==>|"提供全席位对称双耳感官<br/>与 POMDP 记忆底座"| V34
    V34 ==>|"在真实博弈对手生态上<br/>注入高杠杆大招与重狙经济"| V35
    V35 ==>|"将完备 16+ 技能与枪械空间经验<br/>蒸馏为零字典几何可供性场"| V36
    V36 ==>|"在任意零样本三维地图上<br/>推向人类职业级视觉微操上限"| V37
```

> [!IMPORTANT]
> **为什么必须严格锁定 `2 -> 1 -> 4 -> 3 -> 5` 的推进次序而不可倒置？**
> 1. **先 `v33`（方向 2：双耳听觉 + 静步 + `ConvGRU` 信念）再 `v34`（方向 1：多智能体自博弈联赛）**：如果在智能体仍是“耳聋 + 无遮挡记忆”的状态下直接开启自博弈（`v34`），自博弈双方永远不可能涌现出静音默认控图（Silent Default）、声东击西假打（Audio Fake）、假拆骗拉或听音补枪等真正的 VALORANT 战术博弈——自博弈只会退化为纯粹的见面拼枪速。正因如此，Stage `v33` 专门在 C# 底层一次性预先建好了按席位完全对称的 `ComputeBinauralAudioForSeat(int listenerSeatId, ...)`，使 `v34` 开启全席位神经网络自博弈时每个席位开箱即拥有零透视第一人称立体声耳机与 `ConvGRU` 记忆！
> 2. **先 `v34`（方向 1：自博弈联赛）再 `v35`（方向 4：`X` 终极技能 + `$4700` `Operator` 大狙 + 保枪/捡枪生态）**：`Phoenix` `Run It Back`、`Omen` `From the Shadows`、`KAY/O` `NULL/cmd`、`Sage` `Resurrection` 四大终极技能以及一击致命的 `$4700` `Operator` 狙击枪具有极强战略威慑与经济博弈属性（例如残局 `1v3` 保下 `$4700` 大狙而非盲目送死、Eco 局击杀起枪敌兵后拾取地面掉落 `Vandal / Operator` 翻盘、用烟/闪/晃身针对敌方架点大狙），这些高阶生态只有在 `v34` 建立起对称智能对手博弈压迫力之后才能产生有意义的纳什均衡，而非单方面碾压脚本 Bot。
> 3. **先完备战术动作集（`v33–v35`）再 `v36`（方向 3：`Tactical Affordance U-Net` 去硬编码与 `100%` Zero-Shot 未见地图盲测）**：唯有当烟雾封锁、暗影步高台锚点、大狙长廊架点与声学掩体点在多智能体对抗中充分展现出通用几何共性后，用端到端 `Tactical Affordance U-Net` 彻底替换手工每图坐标锚点字典（`PUBLIC_OMEN_TELEPORT_ANCHORS` / 预设烟位表），并在训练期从未见过的全新三维地图上执行 **`100%` Zero-Shot BO24 盲测**，才能学到真正跨拓扑泛化的三维战术可供性（Geometric Tactical Affordance）。
> 4. **最后 `v37`（方向 5：双流 `Foveated Vision` 中央凹高分视觉 + 亚像素远距锁头 + 多目标 `Spray Transfer` 压枪转移 + `Jiggle Peek` 晃身骗枪）**：在宏观博弈、完整经济/大招体系与零样本空间泛化全部收敛稳固后，再解封高分辨率中央准星裁剪双流视觉与高维连续压枪转移微操，避免过早引入高带宽像素细节干扰高层 POMDP 战略与多智能体信用分配。

### 7.2 官方锁定五阶段（`v33 -> v37`）核心技术规格与里程碑对照总表

| 路线图阶段与方向编号 | 核心突破命题 | 关键引擎物理与神经网络架构创新 | 核心突破指标与硬性验收里程碑 |
| --- | --- | --- | --- |
| **Stage `v33`**<br/>（**方向 2 · 当前阶段**） | **3D 双耳 HRTF 听觉、`Shift` 静步纪律、`ConvGRU` 时空信念记忆与 `1v1` 假拆心理博弈** | 对称零透视 `ComputeBinauralAudioForSeat` `(2,8,3)` HRTF（Rayleigh ILD + Blauert 耳廓凹槽 $\perp$ 穿墙低通）；`BinauralAudioPerceptionNetV33`；`TemporalSpatialBeliefMemoryV33`（`ConvGRUCell2d` `4.4 m/s` 拓扑扩散 + `103°` 3D 射线视觉空间雕刻 + `2.8m` 友军排斥）；`StealthDisciplineCoordinatorV33`；`Fake-Defuse` / `Audio-Hold` / 五门零友伤穿烟压制 | 四零纯感官契约 `silent_enemy_max_audio_diff == 0.0`；`ShiftWalkTimeoutLosses == 0`；对抗 `EnemyTier = 3` 打穿 `Gate V33-1..6` 全部六门（含 16 场 `4×4` BO24 大满贯与 `1v1` 假拆/听音守包闭环） |
| **Stage `v34`**<br/>（**方向 1 · 下一阶段**） | **多智能体自博弈联赛（Multi-Agent League Self-Play）——打破单 AI 打脚本 Bot 的 `100%` 胜率天花板** | 全席位（攻防全部 `3v3` 席位）同时运行四零纯感官神经网络策略（直接调用 `v33` 预建的对称 `ComputeBinauralAudioForSeat` 与独立小地图/RGB 渲染）；PFSP（优先虚拟自博弈）历史检查点联盟防循环克制；去中心化纯感官小队协同 | 涌现出人类级多智能体协同战术：**多枪线集火快速击碎敌方 `Sage` `800 HP/段` 实体玉墙**、**遭敌方 `KAY/O` 压制 `8.0s` 期间自动切换交叉枪线存活反打**、**全队 `Shift` 静步默认控图与声学假打（Silent Default & Fake）**、**同步双拉补枪（Double-Swing Trade）**；跨代 Elo 严格单调跃升 |
| **Stage `v35`**<br/>（**方向 4**） | **四英雄 `X` 终极技能（Ultimates）+ `$4700` `Operator` 狙击枪博弈 + 捡枪/保枪完整经济生态** | 实现四大职责 `X` 大招真实物理与终极点数/地图能量球（Ultimate Orbs）争夺：`Phoenix` **`Run It Back`（再火一回分身复活锚点）**、`Omen` **`From the Shadows`（暗影全图传送与取消博弈）**、`KAY/O` **`NULL/cmd`（全范围脉冲压制与倒地救援态）**、`Sage` **`Resurrection`（掩体/封墙复活阵亡队友）**；新增 `$4700` **`Operator`** 开镜高倍威慑与烟/闪/跳看反狙；Eco 局地面主战步枪/大狙视觉拾取（Scavenging）与劣势残局保枪（Rifle Save） | 自博弈联赛中习得大招点数规划（抢球/下包拆包攒点）、`Sage` 封玉墙安全拉人逆转人数劣势、针对敌方 `Operator` 封烟致盲过点以及残局胜率极低时理性保下 `$2900/$4700` 重武器赢得下一局经济雪球 |
| **Stage `v36`**<br/>（**方向 3**） | **去硬编码空间智能（De-Hardcoding Spatial Intelligence）与 `100%` Zero-Shot 未见地图盲测** | 构建端到端 **`Tactical Affordance U-Net`**，直接从公开可行走拓扑与三维高度场实时预测连续**封烟扼要度场、三维高台传送可供性场、掩体藏身/架枪切线场与清角危险度场**，**`100%` 删除一切按图名索引的烟位/传送点/掩体手工坐标字典**；扩充全新三维地图并设立严格物理隔离的未见测试地图 | 在训练与调参阶段 `0` 次接触过的**全新三维地图上执行 `100%` Zero-Shot BO24 盲测锦标赛**，零手工锚点自主生成封烟、高台暗影步传送、清角预瞄与包后布防并高胜率夺冠 |
| **Stage `v37`**<br/>（**方向 5**） | **双流中央凹视觉（Dual-Stream `Foveated Vision`）与极限射击/身法微操** | 在 `280×150` 全局周边视野流旁并行引入**准星中心高分辨率原始像素裁剪流（Foveal High-Res Crop）**；连续精细后坐力补偿与多目标 **`Spray Transfer`（连发压枪跨目标转移）**；拐角毫秒级 **`Jiggle Peek`（急停晃身探肩骗狙/骗枪获取视野与声学信息）** | `40m+` 超远距离高台/长廊仅露像素级头线目标的首发亚像素锁头命中率跃升；近距离 `1v2` 同屏双敌突脸无需停火复位即可平滑压枪转移双杀；对架点 `Operator` 成功实施 `Jiggle Peek` 骗出空枪后反杀，同时严守 `60Hz` 拟人平滑度与 `20Hz` 实时预算 |

---

## 8. 核心源码、测试与可复现证据链索引

- **Stage `v33` 单权重四零纯感官策略、双耳 `BinauralAudioPerceptionNetV33`、`ConvGRUCell2d` `TemporalSpatialBeliefMemoryV33`、`108D` 五姿态宏观大脑、五门零友伤穿烟压制规划器、`Shift` 静步纪律时钟保护、`1v1` 假拆/藏掩体微控制器与四零契约 Actor**：[`src/valorant_lab/navigation/hierarchical_v33_audio_belief.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/src/valorant_lab/navigation/hierarchical_v33_audio_belief.py)
- **Stage `v32` 共享四职责英雄 `Autonomous4AgentHudNetV32`（`21` 头纯屏幕 HUD）、`rgb_clean10` 零域偏掩码、武器优先异构技能商店、12 技能三维几何安全门与传出副本防自闪微控制器**：[`src/valorant_lab/navigation/hierarchical_v32_4agents.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/src/valorant_lab/navigation/hierarchical_v32_4agents.py)
- **Stage `v31` 共享四图 `0.18ms` FFT-NCC GPU 自定位器、条件三维子目标 U-Net、三维高度场射线预瞄、水烟房跳窗与旋转门微控制器**：[`src/valorant_lab/navigation/hierarchical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/src/valorant_lab/navigation/hierarchical_v31_multimap.py)
- **C# `60Hz` 对称双耳 HRTF 声学引擎（`ComputeBinauralAudioForSeat`，6 类 `TacticalSoundKind`，Rayleigh ILD + Blauert 耳廓凹槽 + 穿墙衍射低通）与 `EnemyTier = 3` 零透视听觉战术对手叠加层（`CA-VAL-AIM v2.15.0` 原生底座只读锁定）**：[`engine/overlay/FullMatchGameplayMode.Audio.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.Audio.cs) · [`engine/overlay/FullMatchGameplayMode.FourAgents.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.FourAgents.cs) · [`engine/overlay/FullMatchGameplayMode.Utility.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.Utility.cs) · [`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/engine/overlay/FullMatchGameplayMode.cs)
- **云端 V100 五阶段联合训练与六门闭环终审管线（`R151_v33`）及真 `60.0 FPS` 逐物理帧无插帧 WebP 演示录制器**：[`scripts/v33_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/scripts/v33_pipeline_cloud.py) · [`scripts/record_v33_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/scripts/record_v33_60fps_showcase_cloud.py)
- **本机跨平台可移植 `4 Maps × 4 Agents` 双耳声学与 `ConvGRU` 信念热力图实时可视化交互预览器**：[`scripts/preview_tactical_audio_belief_v33.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/scripts/preview_tactical_audio_belief_v33.py)
- **Stage `v33` 四零纯感官反射签名契约、零声学透视静默不变量、双耳感知网络、`ConvGRU` 拓扑扩散与三维视觉空间雕刻、`Shift` 时钟预算覆盖、`Fake-Defuse` 状态机、五门零友伤穿烟压制与统一检查点往返自包含单元测试**：[`tests/test_tactical_v33_audio_belief.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/e34b9aaad96cd564d027f59b604336dbeaa0e500/tests/test_tactical_v33_audio_belief.py)
