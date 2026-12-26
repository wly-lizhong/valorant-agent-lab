# VALORANT Agent Lab — 60.0 FPS / 20.0 FPS 实机闭环演示画廊（34 段一镜到底零插帧录像）

[返回项目主页 (`README.md`)](../../README.md) · [v33 双耳听觉与信念架构专著（含 `v33 -> v37` 总路线图）](../research/v33-binaural-audio-stealth-and-spatial-belief-memory-20261225.md) · [v32 四职责英雄×四图架构专著](../research/v32-four-role-agents-multimap-architecture-20261223.md) · [v31 四图三维架构专著](../research/v31-multimap-3d-elevation-architecture-20261220.md) · [v30 三层架构专著](../research/v30-three-layer-utility-architecture-20261217.md) · [最新状态 (`STATUS.md`)](../worklog/STATUS.md) · [工作记录索引 (`docs/worklog/README.md`)](../worklog/README.md) · [v33 双耳听觉 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261225/showcase_v33_60fps_manifest.json) · [v32 四英雄 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261223/showcase_v32_60fps_manifest.json) · [v31 四图 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261220/showcase_v31_60fps_manifest.json) · [v30 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261217/showcase_v30_60fps_manifest.json) · [v29 BO24 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261215/showcase_v29_60fps_manifest.json) · [v28 60FPS 录制清单 JSON](../worklog/evidence/navigation-20261215/showcase_60fps_manifest.json) · [N3–N5 录制元数据 JSON](media/showcase-n3n4n5-metadata.json) · [v22 录制元数据 JSON](../worklog/evidence/navigation-20261211/showcase-v22-metadata.json)

> **严格观测边界与真实性声明（Quad-Zero Pure-Sensory & Zero-Acoustic-Wallhack Isolation, Genuine 60Hz Capture）**
> - **真 `60.0 FPS` 逐物理帧无插帧录制（Stage `v33` 4 段 + Stage `v32` 4 段 + Stage `v31` 4 段 + Stage `v30` 4 段 + Stage `v29` 3 段 + Stage `v28` 3 段，共 22 段）**：直接捕获 Godot C# 引擎每拍 `16.67ms` 物理子步原生渲染帧，按 `[17, 17, 16] ms` 物理节拍 `1:1` 封装（**`contiguous_60hz_ticks == true`，`post_hoc_interpolated_frames == 0`，0 光流/混帧造假、0 倍速剪辑**）；其余 12 段历史阶段录像为 `20.0 FPS`（`50 ms/帧` 策略窗口 `1:1` 零抽帧输出）。
> - **单一统一权重、四零纯感官契约（零英雄 ID / 零图号 / 零任务注入 / 零声学透视）与严格玩家感官输入**：Stage `v33`（`HierarchicalAutonomousAudioBeliefActorV33`）以**同一份单一统一检查点 `checkpoint-tactical-audio-belief-v33.pt`** 同时统御四大职责代表英雄（`Phoenix / Omen / KAY/O / Sage` = 12 技能）× 四张真实 3D 地图（`Lotus / Ascent / Bind / Haven [A/B/C]` = 16 组合）对抗听觉反应式 **`EnemyTier = 3`** 对手，严格满足 **`external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0`、`silent_enemy_max_audio_diff == 0.0`**——运行期仅消费 `280×150` 第一人称 RGB、`224×224` 零敌标北向友军小地图（`spotted: null`，`max_pixel_diff == 0`）、对称第一人称 `(2, 8, 3)` 立体声双耳耳机能量包络 `binaural_audio`（`0` 声源坐标、`0` 真值距离、`0` 发声者 ID）及自身上一拍执行动作回执。
> - **旁路只写高清合成**：左栏高清第一人称视口、按键/HID 鼠标遥测与 `60Hz` 角速度示波器仅用于旁路可视化合成（`diagnostic_60hz` 在进入策略前即被剥离），右栏视听信念大脑面板仅绘制底座 0 纯感官双识别、双耳方位罗盘、`ConvGRU` `160×160` 空间信念热力图与三维高度阴影地图，绝不回流至策略输入。

---

## 目录

- **000000.** [Stage `v33` 真 `60.0 FPS` 单一统一权重四零纯感官 3D 双耳 HRTF 听觉、`Shift` 静步潜行与 `ConvGRU` 时空信念博弈专项（4 段：`1v1` `Fake-Defuse` `0.40s` 点包骗拉急停反杀真拆 / 同种子耳聋 `v32` 奔跑被伏击 vs `v33` `0dB` `Shift` 静步绕后双联屏 / `1v1` 包后全掩体听 `"plink"` 穿烟反杀 / `ConvGRU` `160×160` 信念热力图追踪 + 五门零友伤双耳穿烟击杀）](#000000-stage-v33-真-600-fps-单一统一权重四零纯感官-3d-双耳听觉潜行与-convgru-时空信念博弈专项)
- **00000.** [Stage `v32` 真 `60.0 FPS` 单一统一权重三零契约四职责英雄（`Phoenix / Omen / KAY/O / Sage` = 12 技能）× 四图三维泛化专项（4 段：`Sage` 双联屏 `4×800 HP` 实心玉墙抗弹 `Wall-Defuse` 强拆 + 残血自愈减速球 / `Omen` 三维高台黑幕烟 + 穿墙暗魇致盲 + 暗步传送 / `KAY/O` 零点飞刀 `15m` 穿墙压制禁闪 + 闪存弹清点 / `Phoenix` `19m` 贴地火墙分割枪线 + `Heating Up` 浴火自愈突破）](#00000-stage-v32-真-600-fps-单一统一权重四职责英雄--四图三维泛化专项)
- **0000.** [Stage `v31` 真 `60.0 FPS` 单一统一权重零图号四图三维泛化专项（4 段：`Ascent` `+4.25m Heaven` 高台三维烟与仰角预瞄 / `Bind` 水烟房 `0.55m` 窗台蹲跳空降 / `Haven` 经典 `A/B/C` 三包点战术执行 / `Lotus` 旋转石门按钮穿门取包 + 多图 BO24 半场换边双联屏）](#0000-stage-v31-真-600-fps-单一统一权重零图号四图三维泛化专项)
- **000.** [Stage `v30` 真 `60.0 FPS` 三层战术道具（`C` 烟雾 / `E` 拐弯闪 / `Q` 烈焰火球）与 `150–200ms` 脊髓级视觉背闪专项（4 段：同种子 `v29` 全白 vs `v30` 背闪反杀 / 封烟+曲球闪横拉下包 / 包后火球拒止强拆 / BO24 半场武器优先+余钱买道具）](#000-stage-v30-真-600-fps-三层战术道具与脊髓级视觉背闪专项)
- **00.** [Stage `v29` 真 `60.0 FPS` 零外部指令 BO24 跨回合自动模拟赛专项（3 段：半场换边 / 小地图伤亡跨区回防 / 半起翻盘保枪）](#00-stage-v29-真-600-fps-零外部指令-bo24-跨回合自动模拟赛专项)
- **0.** [Stage `v28` 真 `60.0 FPS`（`16.67ms` 逐物理帧）拟人连续键鼠与 2D 阴影死角切角专项（3 段）](#0-stage-v28-真-600-fps-拟人连续键鼠与-2d-阴影死角切角专项)
- **1.** [同种子 A/B 实弹归因对照：Stage N4 纯 BC (`v25`) vs Stage N5 在线 PPO (`v27`)](#1-同种子-ab-实弹归因对照stage-n4-纯-bc-v25-vs-stage-n5-在线-ppo-v27)
- **2.** [全栈阶段代表作（Hero Showcases：N5 实弹协同 / N4 盲寻拆包反杀 / N3 三敌急停点射 / v23 视移解耦）](#2-全栈阶段代表作hero-showcases)
- **3.** [Stage N5 在线 PPO 实弹高压专项（1v2 交叉火力架枪 & 55HP 无甲 25s 极限残局回防）](#3-stage-n5-在线-ppo-实弹高压专项)
- **4.** [Stage N4 9D 爆破全回合机制专项（进攻清点 4.0s 下包守包 & 防守跨区转点双波次拦截）](#4-stage-n4-9d-爆破全回合机制专项)
- **5.** [`v23` & `v22` 全图 `2,012.1 m²` 纯学习分层导航与战术步法底盘专项](#5-v23--v22-全图-20121-m-纯学习分层导航与战术步法底盘专项)
- **6.** [34 段实机演示完整技术参数与证据索引表](#6-34-段实机演示完整技术参数与证据索引表)

---

## 000000. Stage `v33` 真 `60.0 FPS` 单一统一权重四零纯感官 3D 双耳听觉、潜行与 `ConvGRU` 时空信念博弈专项

### 000000.1 [AudioBelief-60FPS-01] `1v1` `Fake-Defuse` 假拆骗拉心理博弈（`KAY/O @ Bind`）：`0.40s` 点包触发 `"plink"` -> 秒切 `Vandal` 急停架死掩体暴露切线一发爆头被引出的 `EnemyTier = 3` 守包敌 -> `7.0s` 真拆获胜（`520` 连续物理帧 / `8.67s` @ `60.0 FPS`）

![Stage v33 60FPS 1v1 Fake-Defuse 假拆骗拉心理博弈：0.40s点包触发Plink诱出掩体后死藏EnemyTier=3守包敌并急停爆头后完成真拆](../worklog/evidence/navigation-20261225/v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp)

- **技术看点**：由**单一统一权重 `checkpoint-tactical-audio-belief-v33.pt`**（SHA-256 `8fbbbfb625676632f012cede10d0ad411280e34e0cee1a99a295dde423971924`）在四零纯感官契约下驱动（`KAY/O @ bind`，`seed=1710174`，连续 `60Hz` 物理帧 `tick 40..559`，`920×360`）。`EnemyTier = 3` 攻方下包后完全死藏于 `A-Short` 拐角掩体后（对爆能器保持 `0` 开阔视线暴露），专等听见拆包声闪出秒杀低头拆包者；`FakeDefuseBaitMicroControllerV33` 抵近爆能器仅按下 `act[8]=1` 持续 `0.40s` 精准辐射第 `1` 帧高频 `"plink"`，随即瞬松交互键拔出 `Vandal` 零移速静止预瞄掩体切线爆头线，在守包敌兵受诱闪出瞬间一发爆头将其击毙，无缝切入 `7.0s` 真拆赢得残局（该 `1v1` 假拆+听音守包专项 **`v33` 达成 `16/16 = 100.0%` 满分全胜**，较同种子耳聋 `v32` `5/16 = 31.25%` **净增 `+68.75%`**）！
- **关联记录与证据**：[v33 双耳听觉与信念专著](../research/v33-binaural-audio-stealth-and-spatial-belief-memory-20261225.md) · [WL-20261225-E01](../worklog/2026-12-25.md#wl-20261225-e01) · [r151-binaural-audio-belief-bo24-v33.json](../worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json)

### 000000.2 [AudioBelief-60FPS-02] 同种子 `60.0 FPS` 左右同屏消融：耳聋 `v32` 奔跑脚步惊动 `EnemyTier = 3` 遭 `0.17s` 听音预瞄秒杀 vs `v33` 全程 `0dB` `Shift` 静步潜行绕后背刺占点（`480` 连续物理帧 / `8.00s` @ `60.0 FPS`）

![Stage v33 60FPS 同种子左右双联屏对照：左屏耳聋v32全速奔跑暴露脚步遭Tier-3听音预瞄秒杀 vs 右屏v33全程0dB Shift静步绕后背刺获胜](../worklog/evidence/navigation-20261225/v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp)

- **对照设计**：同一未见潜行绕后挑战种子（`Phoenix @ bind`，`paired_seed=1720282`，连续 `60Hz` 物理帧 `tick 1..480`，`960×360` 双联屏）：
  - **左屏（耳聋 `v32` 基线）**：无声学隐蔽意识，全程 `Speed > 3.05 m/s` 奔跑辐射 `32.5m` `FootstepRun` 声波，隔墙惊动背身驻守的 `EnemyTier = 3`，后者提前转头架死走廊切线以 `0.17s` 预瞄反应将 `v32` 迎头秒杀；
  - **右屏（`v33` `StealthDisciplineCoordinatorV33`）**：在 `<= 33.5m` 警戒圈内且硬时钟预算充裕条件下全程保持 `act[2]==1` `Shift` 静步（`0.0` 脚步辐射，`silent_enemy_max_audio_diff == 0.0`），并遵循“未排清包点死角前绝不提前跪地发声下包”的静默清点纪律，悄无声息摸到守军背后急停背刺获胜（跨全评测 **`ShiftWalkTimeoutLosses == 0`**，未惊动潜行击杀 **`83` 次**）！

### 000000.3 [AudioBelief-60FPS-03] `1v1` 包后全掩体 `Audio-Cue Cover Hold` 听音穿烟守包（`KAY/O @ Ascent`）：零暴露静默潜伏 -> 双耳捕捉浓烟内首帧 `SpikeDefuseTap` `"plink"` 瞬间穿烟反杀（`234` 连续物理帧 / `3.90s` @ `60.0 FPS`）

![Stage v33 60FPS 1v1包后全掩体Audio-Cue Cover Hold：静默潜伏零暴露捕捉浓烟内拆包首帧Plink声学射线瞬间穿烟击杀](../worklog/evidence/navigation-20261225/v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp)

- **技术看点**：同一统一权重驱动（`KAY/O @ ascent`，`seed=1730300`，连续 `60Hz` 物理帧 `tick 0..233`，`920×360`）。回防 `EnemyTier = 3` 在浓烟掩护下全程 `IsShiftWalking = true` 零脚步静步摸包；`AudioCueCoverHoldCoordinatorV33` 严守静默纪律不盲目探头送枪线，待 `BinauralAudioPerceptionNetV33`（留出集方位误差仅 **`1.583°`**）从 `(2, 8, 3)` 耳机包络捕获 `5–9 kHz` `SpikeDefuseTap` `"plink"` 首帧瞬态前沿后，当拍（`< 50ms`）锁定跪姿拆包者胸头高度（`y_spk + 0.94m`）静止短点射穿烟击毙拆包敌兵（全评测听音守包击杀 **`19` 次**）！

### 000000.4 [AudioBelief-60FPS-04] `ConvGRU` `160×160` 时空信念热力图追踪 + 五门零友伤双耳听声辨位急停穿烟反制（`Sage @ Ascent`，`282` 连续物理帧 / `4.70s` @ `60.0 FPS`）

![Stage v33 60FPS ConvGRU 160x160时空信念热力图与双耳方位罗盘实时追踪及五门零友伤静止急停穿烟击杀](../worklog/evidence/navigation-20261225/v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp)

- **技术看点**：同一统一权重驱动（`Sage @ ascent`，`seed=1740401`，连续 `60Hz` 物理帧 `tick 0..281`，`920×360`）。开局角色偏离烟幕方向 `85°`（耳聋 `v32` 完全看不到烟后枪手）；当敌兵在不透明咽喉球烟后开火时，右栏实时展示 `360°` 双耳声学罗盘与 `TemporalSpatialBeliefMemoryV33`（`ConvGRUCell2d` + `103°` 遇烟截停三维视觉空间雕刻）在烟后可行走走廊生成的琥珀-绯红信念热力峰，`Layer2AudioBelief3DSpatialPlannerV33.plan_safe_smoke_suppression_burst` 经五道零友伤硬门校验后驱动角色丝滑转身、静止急停两连发短点射穿烟击毙烟后敌兵（全评测穿烟击杀 **`17` 次**，跨全 `216` 场对局 **`FriendlyFireHits == 0`**）！

---

## 00000. Stage `v32` 真 `60.0 FPS` 单一统一权重四职责英雄 × 四图三维泛化专项

### 00000.1 [FourAgent-60FPS-01] `Sage`（哨卫 · 双联屏 `60.0 FPS`）：左屏 `4×800 HP` 实心碰撞玉墙抗集火 **`Wall-Defuse`** 强拆 + 右屏 `26 HP` 危急掩体 `Healing Orb` 自愈与 `Slow Orb` 减速反杀（`480` 连续物理帧 / `8.0s` @ `60.0 FPS`）

![Stage v32 Sage 60FPS 双联屏：左屏4x800HP实心碰撞玉墙抗弹Wall-Defuse强拆 + 右屏26HP残血掩体治疗球自愈与减速球反杀](../worklog/evidence/navigation-20261223/v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp)

- **技术看点**：由**单一统一权重 `checkpoint-tactical-4agent-multimap-v32.pt`** 在 `external_agent_id_injected == 0`、`external_map_id_injected == 0`、`external_round_task_intent_injected == 0` 下驱动（双联屏 `960×360` 连续 `60Hz` 物理帧 `tick 1..480`）：
  - **左屏（`Wall-Defuse`，`lotus`，`seed=1440437`）**：第 `0` 帧 `Autonomous4AgentHudNetV32` 纯屏幕识别翡翠纹章 `SA` 与地图拓扑，抵近已安放爆能器瞬间触发最高优先级 `intent_wall_defuse_shield (9)`，经 `5.40m` 零困友几何硬门升起 `9.0m` 宽（`4×800 HP`）实体碰撞玉墙 `Barrier Orb (C)`（实时调用 `GameSession.AgentSetDynamicSolidBoxes` 重建三维碰撞宽相），正面阻断并吸收守包敌兵步枪弹雨，无缝按住 `act[8]=1` 完成 `7.0s` 强拆；
  - **右屏（残血自愈与减速控场，`haven`，`seed=1441500`）**：左下纯像素血量条识别 `26 HP` 红血危急态，退入安全掩体释放 `Healing Orb (E)` 持续恢复 `+60 HP` 至 `86 HP`，并投出 `Slow Orb (Q)` `50%` 冰晶减速场锁死推进走廊反杀清场（评测 `Sage` 签名挑战 **`12/12 = 100.0%`**、BO24 **`4/4 = 100.0%`**，`0` 困友违规）！
- **关联记录与证据**：[v32 四英雄×四图架构专著](../research/v32-four-role-agents-multimap-architecture-20261223.md) · [WL-20261223-E01](../worklog/2026-12-23.md#wl-20261223-e01) · [r150-four-role-agents-multimap-bo24-v32.json](../worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json)

### 00000.2 [FourAgent-60FPS-02] `Omen`（控场者）：第 `0` 帧纯屏幕双识别 + 三维高台 `Dark Cover (E)` 球烟 + `25m` 穿墙 `Paranoia (Q)` 近视波 + `Shrouded Step (C)` 暗影步传送（`510` 连续物理帧 / `8.5s` @ `60.0 FPS`）

![Stage v32 Omen 60FPS 第0帧纯屏幕双识别与三维高台黑幕球烟、25m穿墙暗魇近视波及15m暗影步传送](../worklog/evidence/navigation-20261223/v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp)

- **技术看点**：同一统一权重第 `0` 帧纯屏幕识别暗紫纹章 `(omen, bind)`（`seed=1420241`，连续物理帧 `tick 12..521`，`920x360`）。进攻展开阶段依次施放 `Dark Cover (E)` 三维相位暗影球烟隔绝高台视线、经 `26.5m × ±6.0m` 零友近视走廊硬门推出 `Paranoia (Q)` `25m` 穿墙近视波剥夺掩体后敌兵视野（全评测 **`TeamParanoiaHits = 0`**），并通过 `Shrouded Step (C)` `<= 15m` 3D LOS 暗影步瞬移至侧翼架枪点、落地瞬间同步重置 `MultiMapKinematicPoseFilter` 无滞后锁定新位姿（评测 `Omen` 签名挑战 **`11/12 = 91.67%`**、BO24 **`4/4 = 100.0%`**）！

### 00000.3 [FourAgent-60FPS-03] `KAY/O`（先锋）：`ZERO/point (E)` 压制飞刀 `15m` 穿墙电磁脉冲没收敌闪能力 + `FLASH/drive (Q)` 传出副本防自闪突入（`417` 连续物理帧 / `6.95s` @ `60.0 FPS`）

![Stage v32 KAYO 60FPS 零点压制飞刀15m穿墙脉冲封禁敌方闪光8秒与闪存弹传出副本防自闪清点](../worklog/evidence/navigation-20261223/v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp)

- **技术看点**：同一统一权重第 `0` 帧纯屏幕识别钴蓝纹章 `(kayo, lotus)`（`seed=1430300`，连续物理帧 `tick 0..416`，`920x360`）。向包点咽喉掩体投出 `28 m/s` `ZERO/point (E)` 压制匕首，插墙 `0.80s` 蓄力后释放 `15.0m` 穿墙 `ScanWave` 压制敌方闪光手长达 `8.0s`（直接没收其投掷 `EnemyFlashOrb` 能力并点亮底栏公开压制徽章 `[SUPP!]`），随即衔接 `FLASH/drive (Q)` + `own_flash_air_cooldown = 38` 传出副本与 `126°` 背转护目零自闪横拉清点（评测 `KAY/O` 穿墙压制 **`25` 名敌兵**、签名挑战 **`11/12 = 91.67%`**、BO24 **`4/4 = 100.0%`**，`SelfFullFlashes = 0`）！

### 00000.4 [FourAgent-60FPS-04] `Phoenix`（决斗者）：`~19m` 贴地 `Blaze (C)` 烈焰火墙分割交叉枪线 + `Heating Up`（`+14 HP/s`）浴火自愈与 `Curveball (E)` 突破（`321` 连续物理帧 / `5.35s` @ `60.0 FPS`）

![Stage v32 Phoenix 60FPS 19m贴地烈焰火墙分割包点交叉枪线与Heating Up浴火自愈及曲球闪突入](../worklog/evidence/navigation-20261223/v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp)

- **技术看点**：同一统一权重第 `0` 帧纯屏幕识别烈焰橙纹章 `(phoenix, ascent)`（`seed=1410174`，连续物理帧 `tick 0..320`，`920x360`）。针对开局半血状态，经 `21.0m × ±3.20m` 零友灼烧走廊硬门拉出贴地随地形起伏的 `Blaze (C)` 烈焰火墙切断包点交叉火力，同时贴靠火墙安全暖区沐浴 `Heating Up`（`+14 HP/s`）持续回血，配合 `Curveball (E)` / `Hot Hands (Q)` 完成决斗者突破下包（评测 `Phoenix` 签名挑战 **`12/12 = 100.0%`**、BO24 **`4/4 = 100.0%`**，`TeamFireAndFragDamage = 0.0`）！

---

## 0000. Stage `v31` 真 `60.0 FPS` 单一统一权重零图号四图三维泛化专项

### 0000.1 [MultiMap-60FPS-01] `Ascent`（亚海悬城）：第 `0` 帧纯屏幕识图 + `+4.25m A Heaven` 高台三维体积烟（`C`）+ 仰角三维爆头线预瞄与急停进点（`324` 连续物理帧 / `5.40s` @ `60.0 FPS`）

![Stage v31 Ascent 60FPS 第0帧纯屏幕识图与+4.25m A Heaven高台三维封烟及仰角爆头线预瞄占点](../worklog/evidence/navigation-20261220/v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp)

- **技术看点**：由**单一统一权重 `checkpoint-tactical-multimap-3d-v31.pt`** 在 `external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0` 条件下驱动（`seed=1030481`，连续物理帧 `tick 0..323`，`920×360`）。第 `0` 帧 `AutonomousMapRecognitionNet` + `0.18ms` 2D RFFT 四底图定位器 `100%` 纯屏幕识别 `ascent [A/B]`；突破 `+0.20m A Main -> +1.20m A Site` 前，L2 三维弹道规划器向 `+4.25m A Heaven` 高台投出三维相位体积烟（`C`）封锁制高点交叉枪线，`PublicShadowMapClearer3D` 沿高度场 $H_{\text{pub}}(x, z)$ 射线视界自动抬升仰角锁定三维爆头线 $\theta_{\text{pitch,3D}} = \operatorname{atan2}(\Delta y, d_{\text{horiz}})$ 并静止急停肃清包点（未见 64 局四图三维导航首帧俯仰误差均值仅 **`2.202° <= 4.0°`**）！
- **关联记录与证据**：[v31 四图三维架构专著](../research/v31-multimap-3d-elevation-architecture-20261220.md) · [WL-20261220-E01](../worklog/2026-12-20.md#wl-20261220-e01) · [r149-multimap-3d-elevation-bo24-v31.json](../worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json)

### 0000.2 [MultiMap-60FPS-02] `Bind`（源工重镇）：`B Hookah (+2.40m)` 自主 `0.55m` 窗台蹲跳翻越空降 `+0.40m B Site` + `0.25s` 落地稳枪俯角清点（`495` 连续物理帧 / `8.25s` @ `60.0 FPS`）

![Stage v31 Bind 60FPS B Hookah +2.40m水烟房0.55m窗台自主蹲跳翻越空降+0.40m B包点与落地稳枪清点](../worklog/evidence/navigation-20261220/v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp)

- **技术看点**：同一统一权重纯屏幕识别 `bind`（`seed=1011073`，连续物理帧 `tick 0..494`，`920×360`）。`UniversalMapConditionedSubgoalNet`（运行期 `0` 次 A\*）通过 `jump_ledge_head` 感知前方 `B Hookah (+2.40m)` `0.55m` 高窗台，触发 L3 `JumpLedgeSillMicroCoordinator` 执行 `W + Jump + Crouch-Tuck` 丝滑跃出窗框空降 `+0.40m B Site`，严守 `0.25s`（5 拍）落地弹道散布恢复锁杜绝空中乱扫，落地瞬间锁定俯角爆头清点（`Bind` 水烟房跳窗专项 **`6/6 = 100.0%`**，48 局挑战 `Bind` 分项 **`12/12 = 100.0%`**，BO24 `Bind` **`4/4 = 100.0%`**）！

### 0000.3 [MultiMap-60FPS-03] `Haven`（隐世修所）：纯屏幕自动解锁经典 **`A / B / C` 三包点**拓扑与 `Site C` 跨区战术道具博弈（`510` 连续物理帧 / `8.50s` @ `60.0 FPS`）

![Stage v31 Haven 60FPS 纯屏幕解锁经典A/B/C三包点雷达与Site C跨区战术道具残局博弈](../worklog/evidence/navigation-20261220/v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp)

- **技术看点**：同一统一权重第 `0` 帧纯屏幕识别 `haven`（`seed=1031332`，连续物理帧 `tick 0..509`，`920×360`），自动将 `site_C_valid` 置 `1` 解锁 `MultimapMacroCommanderNet`（`72D`）中的 `Site C` 战略槽位（在二包点地图上严格施加 `-1e9` 硬掩码杜绝幻觉），右栏实时渲染 `A / B / C` 三包点三维高度阴影雷达，完整执行 `Site C` 长廊战术道具投掷与包后残局清剿（`Haven A-B-C` 跨三区转点 **`6/6 = 100.0%`**，BO24 `Haven` **`4/4 = 100.0%` 全胜**）！

### 0000.4 [MultiMap-60FPS-04] 双联屏 `60.0 FPS`：`Lotus` 旋转石门按钮激活（`act[8]=1`）穿门取包 + 多图 BO24 `R12 -> R13` 半场自动换边与余钱买道具（`402` 连续物理帧 / `6.70s` @ `60.0 FPS`）

![Stage v31 60FPS双联屏：左屏Lotus自主按按钮开启旋转石门穿门取包 + 右屏多图BO24第12至13局半场自动换边与余钱买道具](../worklog/evidence/navigation-20261220/v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp)

- **技术看点**：左右双屏均为 `1:1` 连续 `60Hz` 原生渲染物理帧（`tick 1..402`，`960×360`，`0` 插帧）：
  - **左屏（`Lotus` `RevolvingDoor` 机关交互，`seed=1010000`）**：`RevolvingDoorPassThroughCoordinator` 抵近石门开关坐标输出交互脉冲 `act[8]=1` 触发旋转石盘，保持门翼净空等待开启窗口后丝滑穿门拾取封闭石室内的掉落爆能器（评测 **`4/4 = 100.0%`**）；
  - **右屏（`Ascent` BO24 `R12 -> R13` 半场换边，`seed=1070047`）**：跨越第 12 -> 13 局自动识别攻防阵营翻转、清空旧半场空间位姿记忆并严格执行 `$800` 手枪局武器优先配装（16 场四图 BO24 半场换边 **`16/16 = 100.0%`**，`350/350` 局经济 **`100.0%` 合规**）。

---

## 000. Stage `v30` 真 `60.0 FPS` 三层战术道具与脊髓级视觉背闪专项

### 000.1 [Utility-60FPS-01] 同种子 `60.0 FPS` 左右同屏消融：`v29` 纯枪法直视敌闪全白阵亡 vs `v30` `180ms` 脊髓级甩头背闪免白瞬回爆头反杀（`180` 连续物理帧 / `3.00s` @ `60.0 FPS`）

![Stage v29纯枪法直视敌方FlashOrb全白阵亡 vs Stage v30脊髓级180ms 60Hz丝滑甩头背闪免白并瞬回预瞄爆头反杀](../worklog/evidence/navigation-20261217/v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp)

- **对照设计**：同一未见敌闪突脸挑战种子（`seed=972116`，连续物理帧 `tick 1..180`，`960×360`），敌方突破手从拐角抛出 `0.65s` 引信冰青色 `FlashOrb` 并同步横拉（Wide-Swing）：
  - **左屏（`v29` `10D` 纯枪法基线）**：无敌闪视觉旁路反射，正面直视爆闪被 `BlindOverlay` 全白致盲 `1.65s` 丧失视野被击毙（12 局配对题 `9/12` 被全白，胜率仅 `4/12 = 33.33%`）；
  - **右屏（`v30` 第三层 P0 脊髓旁路 `VisualAntiFlashReflexController`）**：底座 0 从 `280×150` 像素捕捉空中冰青闪光球后绕过 L1/L2 直接抢占底盘，按 `[0.32, 0.36, 0.32]` `60Hz` 钟形手腕曲线在 `200ms` 内丝滑转开 `136°`（单物理子帧峰值 `12.24° <= 14.0°`，零外挂瞬移）达成 `BlindGrade.Dodged`（致盲 `0.00`，`0` 白屏），爆后 `200ms` 丝滑甩回原预瞄角静止一发爆头反杀突破手（12 局配对题 **`12/12 = 100.0%` 免全白 & `12/12 = 100.0%` 全胜，净增 `+66.67%`**）！
- **关联记录与证据**：[三层架构专著](../research/v30-three-layer-utility-architecture-20261217.md) · [WL-20261217-E01](../worklog/2026-12-17.md#wl-20261217-e01) · [r142-three-layer-utility-antiflash-bo24-v30.json](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json)

### 000.2 [Utility-60FPS-02] 三层协同进攻突破：掩体后 `C` 封烟切断远端交叉枪线 -> `E` 拐弯曲球闪致盲 `90°` 死角老六 -> `0.30s` 瞬切步枪同步横拉爆头下包（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v30 60FPS掩体后投掷C战术烟隔绝交叉火力与E曲球闪瞬爆致盲死角老六同步横拉清点下包](../worklog/evidence/navigation-20261217/v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp)

- **技术看点**：全程 **`0` 外部任务指令注入**（`seed=971403`，连续物理帧 `tick 9..548`，`920×360`）。进攻咽喉前先由 L1 触发 `intent_smoke_crossfire`，L2 `Gate L2-B` 反解俯仰定距角在掩体后投出 `4.1m` 体积烟切断包点远端交叉火力；随后在门廊唇口外安全集结区经 `Gate L2-C` 实体墙厚校验零自闪投出 `E` 曲球闪，L3 `UtilityComboMicroController` 在 `0.30s` 内极速重拔 `Vandal` 并在 `0.60s` 墙后爆闪瞬间同步驱动横移键大拉出门廊，秒停爆头被致盲的死角重甲老六并进点完成 `4.0s` 下包（跨全评测 `303` 次技能施放达成 **`0` 友闪、`0` 自闪、`0` 裸露切道具阵亡**）！

### 000.3 [Utility-60FPS-03] 包后单人残局 `Q` 烈焰火球（`HotHands`）高抛覆盖爆能器拒止双人强拆 + 静止急停收割（`483` 连续物理帧 / `8.05s` @ `60.0 FPS`）

![Stage v30 60FPS包后守包掩体后精确高抛Q烈焰火球覆盖爆能器地面灼烧逼退双人强拆并急停收割](../worklog/evidence/navigation-20261217/v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp)

- **技术看点**：未见包后双人掩护强拆挑战（`seed=971744`，连续物理帧 `tick 0..482`，`920×360`）。L2 `Gate L2-B` 仅凭自身小地图滤波位姿与公开爆能器安放区反解过肩高抛三维重力弹道（$h_0=1.62\,\text{m},\,v=12.2\,\text{m/s}+1.45\,\text{m/s}$），L3 前 `0.25s` 随动锁角跨越引擎 `0.22s` 出手前摇使火球正中爆能器展开 `3.40m` 半径、`48.0 HP/s` 熔岩燃烧区，不露枪线即逼退并灼烧强拆敌兵，随后静止急停点射收割残局（该专项 `v30` 达成 **`12/12 = 100.0%` 满分全胜**，较同种子纯枪法 `v29` `6/12 = 50.0%` **净提升 `+50.00%`**，且跨全评测 **`TeamMollyDamage = 0.0, SelfMollyDamage = 0.0`**）！

### 000.4 [Utility-60FPS-04] 一镜到底 BO24 半场自动换边与“武器优先 + 余钱买道具”全技能经济闭环（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v30 60FPS一镜到底BO24第12至13局半场自动换边与武器优先余钱补购技能HUD闭环](../worklog/evidence/navigation-20261217/v30-60fps-bo24-halftime-utility-economy-turnaround.webp)

- **技术看点**：一镜到底跨越 BO24 第 12 -> 13 局半场自动换边（`seed=991047`，连续物理帧 `tick 2305..2844`，`920×360`）。右栏实时展示底座 0 14 头赛事与 `C/Q/E` 技能 HUD 纯视觉解码（在线 `148,015` 帧总准确率 **`99.974%`**，4 个技能头 **`100.00%`**）：半场换边重置 `$800` 手枪局后，L1 `compute_optimal_v30_economy_and_utility_buy` 先确保主战护甲/武器到位，再用安全余钱补购战术烟雾，绝不牺牲枪甲层级（`310/310` 局经济合规 **`100.00%`**，16 场完整 BO24 **`16/16 = 100.00%` 全胜**）！

---

## 00. Stage `v29` 真 `60.0 FPS` 零外部指令 BO24 跨回合自动模拟赛专项

### 00.1 [Match-60FPS-01] 一镜到底跨越第 12 -> 13 局半场自动攻防互换（`DEF -> ATK`）与 `$800` 手枪局轻甲协同突破（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v29 60FPS一镜到底第12局防守收官至第13局半场自动攻防互换与800信用点手枪局轻甲突破](../worklog/evidence/navigation-20261215/v29-60fps-halftime-sideswap-r12-to-r13-pistol-entry.webp)

- **技术看点**：全程 **`0` 外部任务指令注入**（`seed=969504`，连续物理帧 `tick 327..866`）。上半场第 12 局防守收官结算后，C# `FullMatchGameplayMode` 自动触发半场攻防互换并将双方经济重置为 `$800` 手枪局；`AutonomousMatchHudNet` 纯视觉捕捉计分板阵营翼板由 `DEF` 翻转为 `ATK` 及 `BUY PHASE` 横幅上升沿，自动清空旧回合空间记忆与出生点位姿滤波器，通过 `3–5` 帧多数投票自主购入 `Light Shield ($400)`，随即持 `Classic` 半自动手枪（上升沿单发脉冲点射）跟随持包友军发起下半场首局进攻突破（16 场完整 BO24 锦标赛 **`16/16 = 100.0%` 全胜**、半场换边合规率 **`100.0%`**、`20Hz` 原速实时半场换边 **`8/8 = 100.0%`**）！
- **关联记录与证据**：[WL-20261215-E02](../worklog/2026-12-15.md#wl-20261215-e02) · [WL-20261215-P02](../worklog/2026-12-15.md#wl-20261215-p02) · [r141-autonomous-bo24-full-match-v29.json](../worklog/evidence/navigation-20261215/r141-autonomous-bo24-full-match-v29.json)

### 00.2 [Match-60FPS-02] 小地图异侧队友阵亡蓝紫 `×` 驱动自主跨区回防 + 急停清点 + 纯 3D 视觉寻包平视拆包（`540` 连续物理帧 / `9.00s` @ `60.0 FPS`）

![Stage v29 60FPS零外部指令防守小地图队友阵亡驱动自主跨区回防与纯3D视觉寻包拆包获胜](../worklog/evidence/navigation-20261215/v29-60fps-minimap-casualty-autonomous-crossmap-retake.webp)

- **技术看点**：全程 **`0` 外部角色或包点指派**（`seed=959482`，连续物理帧 `tick 1647..2186`）。开局智能体根据友军青点分布自动反扎堆驻防 A 区；当 B 点驻防队友交火阵亡时，`PublicMinimapTeamTracker` 在零敌标小地图上即时识别 B 包点蓝紫阵亡 `×` 标记（提取后膨胀 `2px` 原位填灰送入 `v28` 定位器），配合顶部 `SPIKE PLANTED` 视觉横幅自主将高层战术模态切换为 `DEF_RETAKE` 疾驰横穿连接区回防 B 点，急停爆头清除守包敌兵（跨全部 `353` 回合 `1,508` 发实弹 **`0` 友军误伤**），再纯视觉锁定地面 `SpikeFx` 平视守口完成 `7.0s` 拆包逆转（未见小地图跨区回防专项 **`15/16 = 93.75%`**）！

### 00.3 [Match-60FPS-03] `$2350` 半起局自主购入 `Spectre + 轻甲` 翻盘 -> 跨入下局 `BuyPhase` 存活保枪零废买（`510` 连续物理帧 / `8.50s` @ `60.0 FPS`）

![Stage v29 60FPS跨回合2350半起Spectre冲锋枪短点翻盘与下一回合存活保留武器零重复购买](../worklog/evidence/navigation-20261215/v29-60fps-economy-vandal-save-and-spectre-force-turnaround.webp)

- **技术看点**：一镜到底跨越第 4 -> 5 局结算与买枪窗口（`seed=939262`，连续物理帧 `tick 1707..2216`）。第 4 局仅 `$2350` 经济时，`AutonomousMatchCommanderNet` 纯视觉读取信用点刻度自主执行 `Spectre ($1600) + Light Shield ($400)` 半起配装，以 4 连发静止短点射（`Spectre` 实测急停精准率 **`288/288 = 100.0%`**）赢下回合；不间断进入第 5 局 `BuyPhase` 后，HUD 网络识别手中已保留存活武器与护甲，严格输出 `BUY=NONE` 杜绝任何冗余重买（评测 `337` 回合买枪合规率 **`100.00%`**，`133` 局存活保留 `Vandal` **`0` 违规重买**）。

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

## 6. 34 段实机演示完整技术参数与证据索引表

| 编号 | 演示文件 | 阶段 / 模型版本 | 物理帧率 / 帧数 | 仿真时长 | 体积 | 关联留出题 / 种子 | 对应日志与证据 JSON |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **AudioBelief-60FPS-01** | [`v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp`](../worklog/evidence/navigation-20261225/v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp) | **Stage `v33` (`R151` Fake-Defuse 60Hz)** | **`60.0 FPS` (`520`)** | **`8.67s`** | `7.56 MiB` | `KAY/O@bind` 假拆骗拉 (`1710174`) | [WL-20261225-P01](../worklog/2026-12-25.md#wl-20261225-p01) · [v33 JSON](../worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json) |
| **AudioBelief-60FPS-02** | [`v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp`](../worklog/evidence/navigation-20261225/v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp) | **同种子 `v32` 奔跑 vs `v33` Shift 静步** | **`60.0 FPS` (`480`)** | **`8.00s`** | `9.80 MiB` | `Phoenix@bind` 静步绕后 (`1720282`) | [WL-20261225-P01](../worklog/2026-12-25.md#wl-20261225-p01) · [v33 JSON](../worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json) |
| **AudioBelief-60FPS-03** | [`v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp`](../worklog/evidence/navigation-20261225/v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp) | **Stage `v33` (`R151` Audio-Hold 60Hz)** | **`60.0 FPS` (`234`)** | **`3.90s`** | `3.23 MiB` | `KAY/O@ascent` 听 Plink 守包 (`1730300`) | [WL-20261225-P01](../worklog/2026-12-25.md#wl-20261225-p01) · [v33 JSON](../worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json) |
| **AudioBelief-60FPS-04** | [`v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp`](../worklog/evidence/navigation-20261225/v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp) | **Stage `v33` (`R151` ConvGRU+Smoke 60Hz)** | **`60.0 FPS` (`282`)** | **`4.70s`** | `4.43 MiB` | `Sage@ascent` 信念+穿烟 (`1740401`) | [WL-20261225-P01](../worklog/2026-12-25.md#wl-20261225-p01) · [v33 JSON](../worklog/evidence/navigation-20261225/r151-binaural-audio-belief-bo24-v33.json) |
| **FourAgent-60FPS-01** | [`v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp`](../worklog/evidence/navigation-20261223/v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp) | **Stage `v32` (`R150` Sage Dual 60Hz)** | **`60.0 FPS` (`480`)** | **`8.0s`** | `8.77 MiB` | `Sage` 玉墙强拆 (`1440437`) + 自愈 (`1441500`) | [WL-20261223-P01](../worklog/2026-12-23.md#wl-20261223-p01) · [v32 JSON](../worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json) |
| **FourAgent-60FPS-02** | [`v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp`](../worklog/evidence/navigation-20261223/v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp) | **Stage `v32` (`R150` Omen 3D 60Hz)** | **`60.0 FPS` (`510`)** | **`8.5s`** | `9.26 MiB` | `Omen@bind` 烟+暗魇+传送 (`1420241`) | [WL-20261223-P01](../worklog/2026-12-23.md#wl-20261223-p01) · [v32 JSON](../worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json) |
| **FourAgent-60FPS-03** | [`v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp`](../worklog/evidence/navigation-20261223/v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp) | **Stage `v32` (`R150` KAY/O 60Hz)** | **`60.0 FPS` (`417`)** | **`6.95s`** | `5.86 MiB` | `KAY/O@lotus` 飞刀压制+闪 (`1430300`) | [WL-20261223-P01](../worklog/2026-12-23.md#wl-20261223-p01) · [v32 JSON](../worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json) |
| **FourAgent-60FPS-04** | [`v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp`](../worklog/evidence/navigation-20261223/v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp) | **Stage `v32` (`R150` Phoenix 60Hz)** | **`60.0 FPS` (`321`)** | **`5.35s`** | `4.56 MiB` | `Phoenix@ascent` 火墙+自愈 (`1410174`) | [WL-20261223-P01](../worklog/2026-12-23.md#wl-20261223-p01) · [v32 JSON](../worklog/evidence/navigation-20261223/r150-four-role-agents-multimap-bo24-v32.json) |
| **MultiMap-60FPS-01** | [`v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp`](../worklog/evidence/navigation-20261220/v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp) | **Stage `v31` (`R149` 4-Map 3D 60Hz)** | **`60.0 FPS` (`324`)** | **`5.40s`** | `4.19 MiB` | `Ascent` `+4.25m Heaven` (`1030481`) | [WL-20261220-P01](../worklog/2026-12-20.md#wl-20261220-p01) · [v31 JSON](../worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json) |
| **MultiMap-60FPS-02** | [`v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp`](../worklog/evidence/navigation-20261220/v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp) | **Stage `v31` (`R149` 4-Map 3D 60Hz)** | **`60.0 FPS` (`495`)** | **`8.25s`** | `7.44 MiB` | `Bind` `B Hookah` 跳窗 (`1011073`) | [WL-20261220-P01](../worklog/2026-12-20.md#wl-20261220-p01) · [v31 JSON](../worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json) |
| **MultiMap-60FPS-03** | [`v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp`](../worklog/evidence/navigation-20261220/v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp) | **Stage `v31` (`R149` 3-Site Haven 60Hz)** | **`60.0 FPS` (`510`)** | **`8.50s`** | `7.16 MiB` | `Haven` `A/B/C` 三包点 (`1031332`) | [WL-20261220-P01](../worklog/2026-12-20.md#wl-20261220-p01) · [v31 JSON](../worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json) |
| **MultiMap-60FPS-04** | [`v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp`](../worklog/evidence/navigation-20261220/v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp) | **Stage `v31` (`R149` Dual 60Hz)** | **`60.0 FPS` (`402`)** | **`6.70s`** | `6.42 MiB` | `Lotus` 石门 (`1010000`) + 半场 (`1070047`) | [WL-20261220-P01](../worklog/2026-12-20.md#wl-20261220-p01) · [v31 JSON](../worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json) |
| **Utility-60FPS-01** | [`v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp`](../worklog/evidence/navigation-20261217/v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp) | **同种子 `v29` 全白 vs `v30` 脊髓背闪** | **`60.0 FPS` (`180`)** | **`3.00s`** | `2.96 MiB` | `enemy_flash_push` (`972116`) | [WL-20261217-P01](../worklog/2026-12-17.md#wl-20261217-p01) · [v30 JSON](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json) |
| **Utility-60FPS-02** | [`v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp`](../worklog/evidence/navigation-20261217/v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp) | **Stage `v30` (`R142` 3-Layer 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `6.25 MiB` | `deep_corner_heavy` (`971403`) | [WL-20261217-E01](../worklog/2026-12-17.md#wl-20261217-e01) · [v30 JSON](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json) |
| **Utility-60FPS-03** | [`v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp`](../worklog/evidence/navigation-20261217/v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp) | **Stage `v30` (`R142` 3-Layer 60Hz)** | **`60.0 FPS` (`483`)** | **`8.05s`** | `4.86 MiB` | `postplant_rush_defuse` (`971744`) | [WL-20261217-E01](../worklog/2026-12-17.md#wl-20261217-e01) · [v30 JSON](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json) |
| **Utility-60FPS-04** | [`v30-60fps-bo24-halftime-utility-economy-turnaround.webp`](../worklog/evidence/navigation-20261217/v30-60fps-bo24-halftime-utility-economy-turnaround.webp) | **Stage `v30` (`R142` BO24 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `7.29 MiB` | `R12->R13` 武器+道具商店 (`991047`) | [WL-20261217-P01](../worklog/2026-12-17.md#wl-20261217-p01) · [v30 JSON](../worklog/evidence/navigation-20261217/r142-three-layer-utility-antiflash-bo24-v30.json) |
| **Match-60FPS-01** | [`v29-60fps-halftime-sideswap-r12-to-r13-pistol-entry.webp`](../worklog/evidence/navigation-20261215/v29-60fps-halftime-sideswap-r12-to-r13-pistol-entry.webp) | **Stage `v29` (`R141` BO24 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `8.66 MiB` | `R12->R13` 半场换边 (`969504`) | [WL-20261215-P02](../worklog/2026-12-15.md#wl-20261215-p02) · [v29 JSON](../worklog/evidence/navigation-20261215/r141-autonomous-bo24-full-match-v29.json) |
| **Match-60FPS-02** | [`v29-60fps-minimap-casualty-autonomous-crossmap-retake.webp`](../worklog/evidence/navigation-20261215/v29-60fps-minimap-casualty-autonomous-crossmap-retake.webp) | **Stage `v29` (`R141` BO24 60Hz)** | **`60.0 FPS` (`540`)** | **`9.00s`** | `4.00 MiB` | 小地图伤亡跨区回防 (`959482`) | [WL-20261215-E02](../worklog/2026-12-15.md#wl-20261215-e02) · [v29 JSON](../worklog/evidence/navigation-20261215/r141-autonomous-bo24-full-match-v29.json) |
| **Match-60FPS-03** | [`v29-60fps-economy-vandal-save-and-spectre-force-turnaround.webp`](../worklog/evidence/navigation-20261215/v29-60fps-economy-vandal-save-and-spectre-force-turnaround.webp) | **Stage `v29` (`R141` BO24 60Hz)** | **`60.0 FPS` (`510`)** | **`8.50s`** | `6.36 MiB` | `$2350` 半起翻盘保枪 (`939262`) | [WL-20261215-E02](../worklog/2026-12-15.md#wl-20261215-e02) · [v29 JSON](../worklog/evidence/navigation-20261215/r141-autonomous-bo24-full-match-v29.json) |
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
