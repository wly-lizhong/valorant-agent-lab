# Stage `v31` 技术专著：单权重零外部图号/零指令四图三维泛化与通用条件拓扑战术架构（2026-12-20）

[返回项目主页 (`README.md`)](../../README.md) · [26 段 60FPS/20FPS 实机演示画廊 (`docs/showcase/README.md`)](../showcase/README.md) · [最新核查状态 (`STATUS.md`)](../worklog/STATUS.md) · [2026-12-20 实验记录 (`WL-20261220-E01`)](../worklog/2026-12-20.md#wl-20261220-e01) · [Stage `v30` 三层战术道具专著](./v30-three-layer-utility-architecture-20261217.md) · [核心实现源码 (`hierarchical_v31_multimap.py`)](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v31_multimap.py)

---

## 1. 设计背景与核心挑战：从“单图平面过拟合”迈向“单权重多图三维通用战术智能体”

在 Stage `v30`（`R142_v30`，基底权重 SHA-256 `b7166698b4265348a103477a0bd63335dd6c916155d3493435a4390f2066739b`）中，共享纯屏幕感知底座、三层分级战术道具控制与 `150–200ms` 脊髓级视觉背闪架构已在 `Lotus`（莲华古城）单图近似平面拓扑上打通了 BO24 全技能 `3v3` 自动赛。然而，若将仅在单一平面地图上训练的战术智能体直接投放到多张几何结构、垂直高差、包点基数与美术色域截然不同的真实 3D 竞技 FPS 地图（**莲华古城 `Lotus` + 亚海悬城 `Ascent` + 源工重镇 `Bind` + 隐世修所 `Haven [经典 A/B/C 三包点]`**），立即面临**五大结构性物理鸿沟**：

1. **零外部地图 ID 注入下的纯屏幕第 `0` 帧瞬时识图与亚毫秒自定位鸿沟（Zero-Map-ID Pure-Screen Grounding）**：真实人类选手进入对局时从不需要外部命令行传入 `--map ascent`——智能体必须在 `external_map_id_injected == 0` 约束下，仅凭第 `0` 帧第一人称 `280×150` RGB 与 `224×224` 仅友军小地图（`spotted: null`），`100.00%` 零失误识别当前所处地图并自动挂载对应的公开三维先验，同时将四图 `1024×1024` 底图的归一化互相关（NCC）自定位耗时压入亚毫秒级以严守 `20Hz / 50ms` 原速实时预算。
2. **包点基数跳变鸿沟（Variable Site Cardinality: `2-Site A/B` vs `3-Site A/B/C`）**：`Lotus / Ascent / Bind` 采用 `A / B` 双包点拓扑，而 `Haven`（隐世修所）拥有经典 **`A / B / C` 三包点**——防守方必须从双区补位泛化为 **`1-1-1` 三包点防叠点驻守**，包后回防需具备跨 `94m` 三包点的阵亡/交火线索推理与 **`A -> B -> C` 未排查包点四路点巡检后自动转点重搜**能力；同时在二包点地图上必须从数学上根除一切非法的 `Site C` 幻觉动作。
3. **跨层三维垂直高差爆头线预瞄与跨层弹道鸿沟（3D Vertical Relief: `+4.25m Heaven` vs `-4.75m B-Pit`）**：`Ascent` A 二楼高台（`A Heaven, +4.25m`）俯视 A 包点（`+1.20m`）与 A 主道（`+0.20m`），B 市场（`-0.80m`）与 B 台阶（`-2.85m`）俯视下沉式 B 船屋深坑（`B-Pit, -4.75m`，全图垂直高差达 `9.00m`）；`Bind` A 二楼高塔（`A Tower, +0.85m`）俯视下沉式 A 包点（`-1.60m`）。仅靠 `0°` 水平视线预瞄在切出掩体瞬间会产生 `10°–22°` 的垂直爆头线偏差；同时高台战术烟雾与跨层燃烧弹若不引入 $\Delta y$ 三维重力抛物线解算与向上断崖面反弹否决，将撞击高台护栏反弹灼烧己方。
4. **单向三维窗台跃迁与非对称测地线鸿沟（Asymmetric 3D Sill-Jump & One-Way Drops）**：`Bind` B 水烟房（`B Hookah, +2.40m`）通往 B 包点（`+0.40m`）需先执行 **`0.55m` 窗台前冲 + 起跳空中收腿翻越（`Jump + Crouch-Tuck`）** 再空降 `2.00m` 落地并经历 `0.25s` 落地散布平复锁；而反向从 `B Site (+0.40m)` 前往 `B Hookah (+2.40m)` 则是物理不可攀爬的 `+2.00m` 垂直断崖，必须绕行 CT 或中路斜坡（有向非对称最短路，且运行期严禁任何 A\* / Dijkstra / BFS 搜索！）。
5. **动态石门机关交互与多图复杂材质色域抗干扰鸿沟（Interactive `RevolvingDoor` & Multi-Map Chromatic Clutter）**：`Lotus` 树厅与封闭南侧石室之间隔着旋转石门（枢轴 `(2.00, 0.00, 20.75)`），需自主抵近北/南开关脉冲触发 `act[8]=1` 并保持门翼扫掠净空穿门取包；同时，`Bind` 室内的绯红摩洛哥地毯、`Ascent B -4.75m` 下沉深坑中被胸墙遮挡底座的已安放爆能器垂直冰青光柱（`SpikeFx`），以及高低斜坡上的友军交错射界，极易诱发传统单图视觉网络出现假阳锁敌、伪敌闪 `180°` 误转头或斜坡共线误伤。

为用**单一统一模型权重（ONE Single Unified Checkpoint: `checkpoint-tactical-multimap-3d-v31.pt`，SHA-256 `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5`）**在 **`external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、四图小地图 `spotted: null`（`max_pixel_diff == 0`）、`runtime_astar_calls == 0`** 四重铁律下一次性跨越上述五大鸿沟（同时保持 `CA-VAL-AIM v2.15.0` C# 原生底座与 `maps/lotus/collision.json` SHA-256 `f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780` 逐字节锁定，Git 仓库 `0` `.glb` / `collision.json` / `.pt` 二进制入库），Stage `v31`（`R143_v31 -> R149_v31`）设计并实现了四图三维泛化三层分级战术控制架构。

---

## 2. 总体架构蓝图与代码同构映射

### 2.1 单权重四图三维通用控制与双轨零遗忘数据流图

```mermaid
flowchart TD
    subgraph BASE0["底座 0 · 纯屏幕四图三维感知底座 PureScreenMultimapPerceptionBase (0 map_id / 0 intent / 四图 spotted=null)"]
        SCR["280x150 第一人称 RGB + 224x224 仅友军北向小地图 + 自身上一拍 11D 动作与 60Hz look_deg 回执"]
        MAPREC["AutonomousMapRecognitionNet + MultiMapGpuMinimapLocalizer (_fft_cross_corr_2d) — 第0帧及全帧纯屏幕识图 156/156 = 100.00% · 2D实数FFT 9.43ms 降至 0.18ms"]
        STATIC6["PublicStaticMultimapLibraryV31 (单权重内嵌 FP16 公开先验) — 160x160 6通道 [可行走, 归一化高度, 窗台跳跃, 旋转门, 墙距净空, 墙缘] + 物理高度场 H_pub(x,z)"]
        TEAM31["PublicMinimapTeamTrackerV31 — 泛化 2~3 包点 A/B/[C] 友军/交火/阵亡锁存 + 2px 原位填灰 + 远距边缘钳位金包拓扑地标射线投影"]
        HUD30["AutonomousUtilityMatchHudNet (14 头) + FirstPersonVisualUtilityDetector — 下沉深坑胸墙遮挡垂直 SpikeFx 纵横比与顶缘滤波 (四图 0 假闪误报)"]
    end

    subgraph L1["第一层 (顶层 · 事件/秒级) · 多图 A/B/[C] 可变基数宏观战略大脑 Layer1MultimapMacroBrain"]
        ECON31["武器优先 + 余钱买道具商店闭环 compute_optimal_v30_economy_and_utility_buy (四图合规)"]
        MCMD["MultimapMacroCommanderNet (72D -> buy 9 + site_macro_ABC 10 + utility_intent 7 + value 1) — site_C_valid 硬掩码 (-1e9) 与 Haven 1-1-1 防叠点及 A-B-C 跨三区回防"]
    end

    subgraph L2["第二层 (中层 · 200-500ms 空间几何级) · 通用条件三维空间与安全规划层 Layer2Multimap3DSpatialSafetyPlanner"]
        UNET["UniversalMapConditionedSubgoalNet (0 运行期 A* / Dijkstra / BFS) — 单一共享权重 10通道 160x160 3尺度残差 U-Net + Local-Peak DSNT (中位误差 0.2873m) + jump_ledge_prob"]
        SHAD3D["PublicShadowMapClearer3D — 2D 阴影前沿切角 + 越窗/越阳台 H_pub(x,z) 射线视界三维爆头线预瞄 theta_pitch_3d = atan2(Delta_y, d_horiz)"]
        GATE3D["三维安全几何门 Gate L2-A / L2-B / L2-C — 掩体防抓 Timing + +4.25m Heaven 高台相位烟 + Delta_y 无反弹抛物线火球 + 3D 透窗通视曲球闪安全校验"]
    end

    subgraph L3["第三层 (底层 · 20Hz->60Hz 毫秒运动与脊髓反射级) · 三维机动、双轨视觉锁敌与零误伤底盘 Layer3Multimap3DMotorChassis"]
        P0["P0 脊髓级背闪本能 · VisualAntiFlashReflexController — 150-200ms 60Hz [0.32,0.36,0.32] 丝滑甩头背闪免白 (100% 免全白) + 爆后瞬回预瞄"]
        LOTUS_DEL["纯屏幕 Lotus 零遗忘双轨路由 (_lotus_v30_actor vs v31 3D 栈) — 识别为 lotus 常规局运行冻结 model.v30 + combat_net; 跨 Z=20.75 石门或远距钳位拾包切入 v31"]
        MM_CNET["专用四图三维视觉锁敌头 · multimap_combat_net (12,896 帧 / 8,034 难负例精调) — val_recall@0.72=98.87%, precision=100.00%, hard_neg_fpr=0.00%, 3D 瞄准中位误差 0.271 deg"]
        MICRO["三维窗台与石门微控制器 · JumpLedgeSillMicroCoordinator + RevolvingDoorPassThroughCoordinator — Bind Hookah 0.55m 窗台蹲跳空降 + 0.25s 稳枪锁; Lotus 开关 act[8]=1 穿门"]
        FFLOCK["0.78s 曲球防自闪背转护盾 + 无条件枪管中心 ±10px 与 6.5m 近距射界锥零友伤锁 — Curveball 掩体背转 88 deg (0 自/友全白) + Ascent B 台阶 2.30m 错位交叉火力 (156 局 0 友伤)"]
    end

    SCR --> MAPREC --> STATIC6
    SCR --> TEAM31
    SCR --> HUD30
    MAPREC --> L1
    MAPREC --> LOTUS_DEL
    TEAM31 --> L1
    HUD30 --> L1
    STATIC6 --> UNET
    STATIC6 --> SHAD3D
    L1 --> UNET
    L1 --> GATE3D
    HUD30 ==>|"P0 毫秒级敌闪旁路抢占"| P0
    LOTUS_DEL --> MM_CNET
    UNET --> MICRO
    UNET --> FFLOCK
    SHAD3D --> FFLOCK
    GATE3D --> FFLOCK
    MM_CNET --> FFLOCK
    MICRO --> FFLOCK
```

### 2.2 架构层级、代码类与单一检查点模块同构对照矩阵

| 架构层级 | 时间尺度 / 耗时 | 核心职责与数学不变量 | 对应源码类 / 函数（`100%` 代码同构） | 单一检查点权重键 (`checkpoint-tactical-multimap-3d-v31.pt`) |
| --- | --- | --- | --- | --- |
| **底座 0：纯屏幕四图三维感知与 FFT-NCC 自定位底座** | 每拍 `50ms`（FFT-NCC 单底图匹配 **`0.18ms`**） | `0` 外部 `map_id` 输入下第 `0` 帧及全帧纯像素识别四图（`156/156 = 100.00%`）；挂载公开 6 通道静态张量与三维高度场 $H_{\text{pub}}(x,z)$；提取并 `2px` 填灰 `A/B/[C]` 友军态势；过滤下沉深坑 `SpikeFx` 垂直青光柱 | `AutonomousMapRecognitionNet`<br/>`MultiMapGpuMinimapLocalizer._fft_cross_corr_2d`<br/>`MultiMapKinematicPoseFilter`<br/>`PublicStaticMultimapLibraryV31`<br/>`PublicMinimapTeamTrackerV31`<br/>`FirstPersonVisualUtilityDetector` | `map_recognition_net`<br/>`utility_hud_net`<br/>`visual_utility_net`<br/>`public_static_maps_v31` |
| **第一层（顶层）：四图 `A/B/[C]` 可变基数宏观战略大脑** | 事件 / 秒级（`BuyPhase` 滚动多数投票 + 回合态势转换） | 统一 `72D` 纯屏幕态势编码；当 `site_C_valid == 0` 时对 `Site C` 槽位 `(2, 5, 8)` 施加 `-1e9` 硬掩码；在 `Haven` 激活 `1-1-1` 三区防叠点与 `A -> B -> C` 四路点未见包转点重搜；严守武器优先经济铁律 | `Layer1MultimapMacroBrain`<br/>`MultimapMacroCommanderNet` (`72D`)<br/>`MultimapRoundIntentV31`<br/>`compute_optimal_v30_economy_and_utility_buy` | `multimap_commander_net`<br/>`utility_commander_net`<br/>`commander_net` |
| **第二层（中层）：通用地图条件三维空间与安全规划层** | `200–500ms` 空间几何级（TorchScript U-Net `< 0.9ms`） | **`0` 运行期 A\***：单一共享权重 10 通道残差 U-Net 预测三尺度路点（四图中位误差 **`0.2873m`**）与 `jump_ledge_prob`；三维高度场射线视界爆头线预瞄 $\theta_{\text{pitch,3D}}$；三维高台烟、$\Delta y$ 抛物线火球与 3D 透窗曲球安全门 `Gate L2-A/B/C` | `UniversalMapConditionedSubgoalNet`<br/>`PublicShadowMapClearer3D`<br/>`Layer2Multimap3DSpatialSafetyPlanner` | `universal_subgoal_net`<br/>`v23_base` (`subgoal_net`) |
| **第三层（底层）：双轨三维锁敌、窗台/石门微控与脊髓反射底盘** | `20Hz` 决策 -> C# `60Hz`（`[0.32, 0.36, 0.32]` 子帧执行） | **P0 脊髓背闪**（`100%` 免全白）；**纯屏幕 Lotus 零遗忘委托** + **专用四图三维 `multimap_combat_net`**（中位误差 **`0.271°`**，难负例误报 **`0.00%`**）；`0.78s` 曲球背转防自闪；`0.55m` 窗台蹲跳翻越 + `0.25s` 稳枪锁；旋转门开关通行；枪管中心 `±10px` & `<=6.5m` 零友伤锁 | `HierarchicalAutonomousMultimap3DActorV31`<br/>`VisualCombatControllerNet` (`multimap_combat_net`)<br/>`JumpLedgeSillMicroCoordinator`<br/>`RevolvingDoorPassThroughCoordinator`<br/>`UtilityComboMicroController`<br/>`VisualAntiFlashReflexController` | `multimap_combat_net`<br/>`combat_net` (100% 冻结)<br/>`round_net`<br/>`duel_ac` |

### 2.3 四张真实 3D 地图几何校准、高度跨度与专属拓扑挑战矩阵

| 地图标识 (`MapKey`) | 包点拓扑 (`sites`) | 官方 `1024×1024` 底图 SHA-256 前缀与比例 (`m/texel`) | `160×160` 标准化世界边界 `(x0, x1, z0, z1)` | 实测可行走海拔跨度 $H_{\text{pub}}(x, z)$ | 核心三维、多包点与机关检验维度 |
| --- | :---: | --- | --- | --- | --- |
| **`lotus`**（莲华古城） | `("A", "B")` | `d533af2a6fbc09f1...`（`0.135634 m/tx`） | `(-76.0, 20.0, -23.0, 73.0)`（`0.60m/格`） | `-0.95m`（B 下沉包点）至 `+1.25m` | **旋转石门按钮激活（`act[8]=1`）与翼展净空穿门取包** + 纯屏幕双轨路由下 `v30` 全技能零遗忘回归（`collision.json` 锁定 `f71d31505f3d21e1...`） |
| **`ascent`**（亚海悬城） | `("A", "B")` | `287357fcfce230ec...`（`0.139509 m/tx`） | `(-62.0, 66.0, -16.0, 112.0)`（`0.80m/格`） | **`-4.75m`（B 船屋深坑）至 `+4.25m`（A 二楼 Heaven）**（总高差 **`9.00m`**） | **`+4.25m A Heaven` 高台三维封烟（`C`）** + 仰/俯角三维爆头线预瞄 + `-4.75m` 深坑胸墙遮挡 `SpikeFx` 抗伪闪 + B 台阶 `-2.85m` 并排错位交叉火力 |
| **`bind`**（源工重镇） | `("A", "B")` | `84f5ff72aa58bf67...`（`0.165519 m/tx`） | `(-28.0, 116.0, -36.0, 108.0)`（`0.90m/格`） | `-3.75m`（攻方出生斜坡）至 `+2.40m`（B 水烟房 Hookah） | **`B Hookah (+2.40m)` -> `0.55m` 窗台蹲跳翻越 -> `+0.40m B Site` 单向空降与 `0.25s` 落地稳枪** + `+0.85m A Tower` 高差对抗 + 摩洛哥红毯 `0%` 假阳锁敌 |
| **`haven`**（隐世修所） | **`("A", "B", "C")`** | `f8ccc9cfffaf3eee...`（`0.130208 m/tx`） | `(-50.0, 70.0, -102.0, 18.0)`（`0.75m/格`） | `-1.00m`（C 长道）至 `+1.00m`（A/B/C 连接高台） | **`site_C_valid = 1` 解锁 `1-1-1` 三包点防叠点驻防** + 跨 `94m` `A <-> B <-> C` 三区伤亡回防、远距钳位拾包与四路点未见包自动转点重搜 |

---

## 3. 核心神经网络模块与三维几何控制算法建模

### 3.1 底座 0：纯屏幕四图第 `0` 帧识别、2D 实数 FFT 加速 GPU 互相关（`0.18ms`）与远距钳位射线恢复

1. **双路纯像素识图网络与 2D 实数 FFT 四图归一化互相关融合（`AutonomousMapRecognitionNet` + `_fft_cross_corr_2d`）**：
   - `AutonomousMapRecognitionNet` 双分支并行消费抹除中心自身白箭头 `[98:126, 98:126]` 与顶部北向角标 `[0:26, 98:126]` 后的 `224×224` 小地图局部拓扑结构，以及第一人称 `3D` 视口 `[20:130, :]` 的光照/材质色度统计，在 `806` 帧四图实机验证集上单独分类准确率即达 **`100.00%`**。
   - **频域精确加速突破（`9.43ms -> 0.18ms`）**：在 `MultiMapGpuMinimapLocalizer` 中，小地图有效查询窗口尺寸高达 $218 \times 218$（零均值掩码模板 $\tilde{Q} = (Q - \mu_Q)\odot M$）。若直接调用空域 `F.conv2d`（`im2col` 展开大型 $218^2 = 47,524$ 维核），单次全图搜索在 Tesla V100 上耗时高达 **`9.43 ms`**，第 `0` 帧并行扫描 4 张地图将逼近 `38 ms` 实时红线。我们将其精确重写为 2 的幂次补零二维实数快速傅里叶变换互相关（`_fft_cross_corr_2d`，变换尺度 $N_h = \max(256, 2^{\lceil \log_2 H_s \rceil}),\; N_w = \max(256, 2^{\lceil \log_2 W_s \rceil})$）：
     $$\operatorname{Corr}(S, \tilde{Q}) = \mathcal{F}_{2\text{D}}^{-1}\!\left(\mathcal{F}_{2\text{D}}(S) \odot \overline{\mathcal{F}_{2\text{D}}(\tilde{Q})}\right)_{0 : H_s - 217,\; 0 : W_s - 217}, \qquad \operatorname{NCC}_m(u, v) = \frac{\operatorname{Corr}(S_m, \tilde{Q})(u, v)}{\max\!\left(\epsilon,\; \sigma_{S_m}(u, v)\,\|\tilde{Q}\|_2\right)}$$
     结合初始化阶段预计算的底图局部方差表 $\sigma_{S_m}(u, v)$，单次互相关在 V100 上从 `9.43 ms` 骤降至 **`0.18 ms`（提速 `52.4` 倍，相对 `float32` 数值误差 `< 1e-7`）**！后验融合得分 $S_m = \max_{u,v}\operatorname{NCC}_m(u,v) + 0.18\,P_{\text{CNN}}(m)$ 在全部 **`156 / 156` 场评测对局（`148` 锁步 + `8` 原速实时）中实现第 `0` 帧及全帧 `100.00%` 纯屏幕零失误识图**。
2. **保留正北色度边缘的无盲区友军提取与 `> 23.1m` 钳位金包拓扑地标射线投影（`PublicMinimapTeamTrackerV31`）**：
   - `PlayerHud` 在全部四张地图上统一渲染 `52m × 52m`（`0.238532 m/px`，未钳位半径约 `23.1m`）北向友军小地图。针对正北方远距（`> 23.1m`）掉落金包或队友青点恰好投影在顶部 `'N'` 字角标 `[4:24, 104:120]` 处的问题，提取器不再粗暴裁切顶部矩形，而是利用 `'N'` 字纯中性灰白（$|R-G|\le 22,\;|G-B|\le 22$）与高饱和青/橙/蓝紫/金标记天然正交的色度特性实现 `360°` 无死角提取，提取后仅对非中性灰彩色像素膨胀 `2px` 填充地板中位灰送入 FFT-NCC 定位器。
   - 当跨三包点（如 `Haven` A 区看 `94m` 外 C 区）掉落金色爆能器被钳位在 `r >= 91.5px` 圆周边缘时，`_project_clamped_ray_to_walkable` 沿圆周真实方位单位向量 $\hat{\mathbf{u}} = (\Delta x_{\text{px}}, \Delta z_{\text{px}})/\|\Delta \mathbf{p}_{\text{px}}\|$ 优先匹配余弦相似度 $\cos\theta \ge 0.45$ 的当前地图公开走廊/包点拓扑地标，防止直线射线穿过 L 型或三线地图的厚重中央建筑落入死胡同，引导智能体沿主干走廊机动抵近至 `< 23.1m` 解锁精确像素拾包。

### 3.2 第一层：`A / B / [C]` 可变基数包点硬掩码宏观战略大脑（`MultimapMacroCommanderNet`）

`MultimapMacroCommanderNet` 输入 `72` 维纯屏幕全局态势向量（47 维 14 头赛事/技能 HUD 概率 + 4 维地图识别后验 + 第 `51` 维 `site_C_valid` 标志位 + 归一化三维自定位 `(nx, ny, nz)` + `A / B / C` 三区友军人数与交火/阵亡锁存 + 掉落包提示 + 3D 视口道具与本局施放记忆），输出 `buy_logits (9)`、`site_macro_logits (10)`、`utility_intent_logits (7)` 与 `value (1)`。其中 10 维宏观包点模态定义为：

$$\mathcal{A}_{\text{macro}} = \big(\text{stage\_A},\; \text{stage\_B},\; \underline{\text{stage\_C}}_{[2]},\; \text{attack\_A},\; \text{attack\_B},\; \underline{\text{attack\_C}}_{[5]},\; \text{defend\_A},\; \text{defend\_B},\; \underline{\text{defend\_C}}_{[8]},\; \text{save\_retreat}\big)$$

- **二包点/三包点硬掩码数学不变量**：前向传播读取 `c_ok = (x[:, 51] > 0.5)`；一旦当前纯屏幕识别为二包点地图（`Lotus / Ascent / Bind`，`site_C_valid == 0`），立即将 `SITE_C_MACRO_INDICES = (2, 5, 8)` 的 logits 硬置为 `-1e9`（实测二包点样本最大 `Site C` logit 严格为 `-1e9`，`P(Site C) == 0`）；当识别为 `Haven`（`site_C_valid == 1`）时全面解锁 10 模态空间。
- **`Haven` `1-1-1` 防叠点布防与跨三区未排查包点转点重搜**：防守开局读取小地图两名友军在 `{A, B, C}` 的分布计数 `cnts[s]`，自动锁定 `min_c` 唯一空缺包点完成 **`1-1-1` 三包点均衡驻防**；进入 `post_plant` 未知包位回防时，优先响应出现蓝紫阵亡 `×` 或橙色交火环的告警包点，若抵近当前目标包点完成全部 `4` 个 `search_rings` 路点视觉巡检（`search_ring_idx >= 4` 且 `spike_vis_prob < 0.30`）仍未发现爆能器，立即将该包点记入 `checked_retake_sites` 并自动转点奔赴最近未排查包点（`A -> B -> C` 闭环重搜）。

### 3.3 第二层：零运行期 A\* 的通用条件三维子目标网络与三维高度场爆头线/弹道规划

1. **有向非对称三维测地线监督与 `UniversalMapConditionedSubgoalNet`（`0` 运行期图搜索）**：
   - 在离线数据集构建阶段（**运行期 `runtime_astar_calls == 0`**），从 `multimap_public_static_v31.npz` 的四图 `160×160` 公开先验构建带走廊居中净空权重的有向图：相邻格边 $(u \to v)$ 仅当两端可行走、对角不穿墙角，且**前向攀爬高差 $\Delta y_{u \to v} = H_{\text{pub}}(v) - H_{\text{pub}}(u) \le +1.25\,\text{m}$** 时连通（向下单向空降 $\Delta y_{u \to v} < 0$ 不受限，从而精确编码 `Bind B Hookah (+2.40m) -> B Site (+0.40m)` 跳窗捷径，同时强制反向 `B Site -> Hookah` 绕行真实楼梯走廊！）。
   - 单一共享权重 `160×160` 10 通道残差 U-Net 拼接 6 通道地图静态几何张量 `[walkable, norm_elev, jump_ledge, door, clearance_norm, wall_edge]` 与 4 通道双尺度起点/终点高斯热力图（$\sigma_p \in \{0.95, 5.80\}\,\text{m},\; \sigma_g \in \{0.95, 11.5\}\,\text{m}$），结合各图物理边界 `bounds_4 = (x0, x1, z0, z1)` 经带可通行射线校验的 Local-Peak DSNT 回归三尺度世界坐标路点 `(q_step @ 1.5m, q_near @ 3.5m, q_mid @ 7.6m)`、`clear_prob` 与 `jump_ledge_prob`。在严格剔除全部 `64` 道未见 `Gate V31-2` 测试对（`> 2.2m` 隔离半径）的四图验证集上，**四图统一 `q_step` 中位误差收敛至 `0.2873m`**（远小于单个栅格步长！）。
2. **越窗/越阳台射线视界三维爆头线俯仰预瞄（`PublicShadowMapClearer3D.query_3d_preaim_pitch_deg`）**：
   - 沿当前水平视线方向 $\psi_{\text{look}}$ 以 $0.90\,\text{m}$ 步长在公开网格上向前投射视线，**严禁透视厚度 $\ge 0.90\,\text{m}$ 的不透明实体阻挡墙**，但允许视线自然越过开放窗台（`jump_grid == True`）以及高台向下俯视的阳台护栏外沿（`on_high_balcony` 时 `max_lip_gap_m = 2.70m`），检索前方可见敌方站立面的最大显著高差 $\Delta y = H_{\text{pub}}(x_d, z_d) - H_{\text{pub}}(x_{\text{self}}, z_{\text{self}})$：
     $$\theta_{\text{pitch,3D}} = \begin{cases} 0.0^\circ, & |\Delta y| < 0.62\,\text{m}\; (\text{平地严格锁定 } 0^\circ \text{ 水平爆头线，100\% 保持 Lotus 手感}) \\ \operatorname{clip}\!\left(\operatorname{atan2}\!\big(\Delta y,\; \max(3.2, d_{\text{horiz}})\big)\cdot \frac{180^\circ}{\pi},\; -24.0^\circ,\; +24.0^\circ\right), & |\Delta y| \ge 0.62\,\text{m} \end{cases}$$
   - 由此在 `Ascent A Main (+0.20m)` 仰视 `+4.25m A Heaven`、`B Stairs (-2.85m)` 俯视 `-4.75m B-Pit`、`Bind B Hookah (+2.40m)` 俯视 `+0.40m B Site` 或 `Haven C Long (-1.00m)` 仰视 `+1.00m C Link` 时，准星在出掩体前即精确对齐三维头部高度线。
3. **三维高台烟、$\Delta y$ 无反弹抛物线火球与 3D 透窗曲球安全门（3D `Gate L2-A / L2-B / L2-C`）**：
   - **高台三维战术烟（`C`）**：支持最大 `42.0m` 跨层封烟射程与 `+21.5°` 仰角定距映射，精准覆盖 `+4.25m Ascent A Heaven` 阳台前缘 `(-30.20, 0.05)` 与 `+0.85m Bind A Tower` `(69.05, -10.15)`；
   - **跨层无反弹烈焰火球（`Q`）**：联立高差重力抛物线 $1.62 + (12.2\sin\theta + 1.45)t - 4.9t^2 = \Delta y$ 解算俯仰角 $\theta \in [-24^\circ, +34^\circ]$，同时硬否决 $\Delta y > +1.35\,\text{m}$ 的向上断崖壁反弹风险、近身箱体碰撞风险及落点 `10.50m` 内友军缓冲带风险，并在投火后 `150` 步内禁止离开掩体踏入自身火圈，物理级保障 `TeamMollyDamage == 0.0` 且 `SelfMollyDamage == 0.0`；
   - **3D 透明窗洞/低矮护栏闪光视线模型（`_opaque_wall_cells_3d`）**：计算 `Curveball` 爆点通视时将开放窗洞 `jump_grid` 与低于 $\max(y_a, y_b)+0.85\,\text{m}$ 的高台栏杆视为透明闪光通道，防止闪光球飞出高台窗外仍在三维视线上闪白窗内自己或低处队友。

### 3.4 第三层：专用四图三维视觉锁敌头（`multimap_combat_net`）、纯屏幕双轨零遗忘与三维机关微控

1. **双轨零遗忘视觉交战设计：100% 冻结 `model.combat_net` + 专用四图三维 `model.multimap_combat_net`**：
   - 在四图联合训练中，`Bind` 大面积绯红摩洛哥地毯纹样、`HotHands` 地面火圈、已安放爆能器脉冲红光以及 `Ascent` `±4.75m` 跨层仰俯视透视畸变，与 `Lotus` 平面砂岩色域存在显著分布差异。若直接覆盖微调原 `combat_net`，极易造成 `Lotus` 历史极限急停精度漂移。
   - `HierarchicalAutonomousMultimap3DPolicyV31` 在**同一份检查点文件**内采用**双轨零遗忘架构**：`model.combat_net` 与 `model.v30` 保持 `100%` 逐位冻结；当底座 0 纯屏幕像素识别 `recognized_map == "lotus"` 时，常规回合直接路由至内嵌 `_lotus_v30_actor`，仅当检测到跨越 `Z = 20.75` 旋转石门或拾取远距边缘钳位掉落包时动态切入 `v31` 通用三维栈。而在 `Ascent / Bind / Haven` 上则激活专用微调的 **`model.multimap_combat_net`**：
     - **数据集规模与难负例挖掘**：由 8 并发硬件加速 Godot 实例在 48 场严格与评测集不相交的四图三维对局中采集 **`1,612` 条 8 步时序序列（共 `12,896` 帧）**，包含 **`3,560` 帧三维多仰俯角（`-26°..+26°`）真实可见敌兵头部正样本**与 **`8,034` 帧高混淆难负例**（涵盖 `Bind` 摩洛哥红毯、`HotHands` 熔岩火圈、`SpikeFx` 光效、`BuyPhase` 屏障及青色友军躯干）；
     - **冻结教师潜空间锚定与 DSNT 亚度级监督**：联合优化难负例加权 `presence_logit` BCE、`on_target_logit` BCE、正样本三维瞄准角 Smooth-L1、`75×140` 空间高斯热力图 KL 散度，以及对冻结教师 `combat_net` 移动先验与 `160D` GRU `h_state` 的潜空间锚定损失（确保下游 `duel_ac` PPO 策略零断层兼容）；
     - **验证集实测收敛精度（真 `eval()` Local-Peak DSNT 模式）**：**`val_recall@0.72 = 98.87%`**、**`val_precision@0.72 = 100.00%`**、**`val_fpr@0.72 = 0.00%`**、**`val_hard_neg_fpr@0.72 = 0.00%`（`8,034` 难负例零误报！）**，三维瞄准角误差中位数 **`val_median_3d_aim_error_deg = 0.271°`**（均值 **`0.488°`**）。
2. **三维窗台蹲跳翻越微控制器（`JumpLedgeSillMicroCoordinator`）与旋转石门微控制器（`RevolvingDoorPassThroughCoordinator`）**：
   - **`JumpLedgeSillMicroCoordinator`**：在 `Bind B Hookah` 窗沿、`Bind A Tower` / `Ascent A Heaven` 高台跃下点或公开 `jump_grid` 叠加神经网络 `jump_ledge_prob >= 0.56` 触发时，对准窗洞中心发出 `2` 拍紧凑的 `W + Jump + Crouch-Tuck (mod=2)` 收腿跨越脉冲，并在翻越结束后立即置位 **`5` 拍（`0.25s`）`fire_settle_locked` 落地散布恢复锁**，严禁空中或刚落地未稳时散射开火；
   - **`RevolvingDoorPassThroughCoordinator`**：当 `Lotus` 导航目标跨越 `Z = 20.75` 石门平面时，自动按 `approach_button`（抵近北侧 `(0.95, 19.35)` 或南侧 `(2.10, 21.60)` 安全停靠点，避开 `r = 1.75m` 门翼扫掠区）-> `press_button`（`2` 帧 `act[8]=1` 激活石门机关）-> `wait_open`（静止等待石盘旋转敞开 `> 62°` 通道）-> `traverse_door`（平滑穿门）四阶段状态机闭环执行。

---

## 4. `R143_v31 -> R149_v31` 实机闭环诊断与五项关键工程突破

在从 `R143_v31` 首版联调推进至 `R148_v31 / R149_v31` 全门收官的过程中，我们严格依据实机闭环逐帧日志与物理回执，定位并攻克了多图三维环境下五项具有普遍意义的硬核工程瓶颈：

```mermaid
sequenceDiagram
    participant E as Godot 60Hz 四图三维物理世界
    participant B0 as 底座0: FFT-NCC & 3D 视口抗伪闪感知
    participant L2 as 第二层: 3D 高度场预瞄 & 安全弹道门
    participant L3 as 第三层: 0.78s 背转护盾 / multimap_combat_net / 零友伤锁

    rect rgb(235, 248, 255)
    Note over E,L3: 突破 1 & 3：0.18ms FFT-NCC 识图 + Curveball 0.78s 前摇锁角与 88 deg 掩体背转防自闪护盾
    E->>B0: 第 0 帧 224x224 小地图 + 280x150 RGB (0 map_id 注入)
    B0->>L2: _fft_cross_corr_2d (0.18ms) 100% 识别地图并挂载 H_pub(x,z)
    L2->>L3: 批准 SafeUtilityLineupPlan (Curveball slot=2/3, 3D 透窗通视零友闪)
    L3->>E: [步 1..5 / 0.25s] 严格锁定 (lineup_yaw, lineup_pitch) 跨越 0.22s 投掷前摇
    L3->>E: [步 6..18] anti_self_blind_turn: 在掩体后向曲球弯曲反方向背转 88 deg 直至 0.78s 爆闪完毕 (0 自全白!)
    L3->>E: [步 19..24] 瞬回死角三维预瞄角 + 步枪满精度横拉清点!
    end

    rect rgb(255, 244, 235)
    Note over E,L3: 突破 4 & 5：Ascent B -4.75m 深坑胸墙遮挡 SpikeFx 垂直光柱剔除 + B 台阶 2.30m 错位交叉火力零友伤
    E->>B0: Ascent B (-2.85m 台阶俯视 -4.75m 深坑): 胸墙遮挡爆能器底座, 垂直冰青 SpikeFx 光柱穿出视口上半部
    B0->>B0: 顶缘连通 cyan_halo[0:14]>=4 & 纵横比 row_span >= 2.35*col_span -> 精准剔除伪闪光柱 (消除每局 10-15 次误背闪!)
    L3->>E: 驻防锚点横向错位至 (-25.40, 82.55) 与友军 (-23.10, 82.55) 并排架设 -2.85m 高台双交叉枪线
    L3->>L3: multimap_combat_net (0.271 deg) 锁敌 + 枪管中心 +-10px & <=6.5m 射界锥无条件禁火锁 (156 局 0 友伤!)
    end
```

1. **二维实数 FFT GPU 四图互相关（`9.43ms -> 0.18ms`）与开表前双路径预热**：
   消除 `218×218` 空域 `im2col` 卷积瓶颈（相对 `float32` 误差 `< 1e-7`），并在 `--agent-realtime` 启动 `20Hz` 物理时钟前一次性预热 `BuyPhase` 与 `RoundActive` 两条 TorchScript + cuFFT 执行路径（随后在开表前 `100%` 清空地图识别与滤波器缓存确保第 `0` 帧纯屏幕从零识图），使 `R149_v31 [2/3]` 四图 `20Hz` 原速实时审计一举达到 **`8 / 8 = 100.00%` 满分**。
2. **纯屏幕 Lotus 零遗忘双轨委托 + 四图 $H_{\text{pub}}(x, z)$ 射线视界三维爆头线预瞄**：
   在不引入任何外部 `map_id` 的前提下，通过底座 0 纯像素识图结果在单一检查点内部实现 `Lotus` 冻结 `v30` 栈与 `v31` 三维通用栈（含 `RevolvingDoor` 与 `multimap_combat_net`）的无损协同，兼顾 `Lotus` 历史任务零退化与四图 `±4.75m` 高差首帧三维爆头线对齐。
3. **`Curveball` `0.78s`（前摇 + 引信）全周期掩体背转防自闪护盾（`anti_self_blind_turn=True`）**：
   实机三维窗洞（如 `Bind B Hookah`）与斜角门廊诊断发现，曲球闪从按键到引爆需经历 `0.22s` 出手前摇 + `0.60s` 弧线飞行（合计约 `0.78–0.82s` / `16–19` 步），若像平面厚墙那样在投出后过早转回拐角预瞄或提前横拉，高台窗洞透出的闪光余波会致盲自身。升级后的 `UtilityComboMicroController` 在前 `5` 步锁死投掷角跨越前摇后，第 `6..18` 步自动在掩体后向曲球弯曲反方向偏转 `88°` 护目，直至第 `19` 步爆闪彻底结束后再回正横拉，达成 **`0` 自闪 / `0` 友闪全白** 与 **`100%` 敌闪脊髓背闪免全白**。
4. **下沉深坑（`Ascent B -4.75m`）胸墙遮挡下的垂直 `SpikeFx` 冰青冲天光柱纵横比与顶缘剔除**：
   `R146–R147` 逐帧回放揭示：当防守方从 `Ascent B` 台阶（`-2.85m`）或市场（`-0.80m`）向 `-4.75m` 下沉船屋深坑回防时，中景矮胸墙恰好挡住了地面爆能器底座（视口下半部 `y_vp >= 78` 无青光），而爆能器发出的垂直冰青色冲天光束（`SpikeFx`）贯穿视口中上部（`y_vp = 0..74`），被旧版基于下半部底座否决的闪光检测器误判为空中飞来的敌方 `FlashOrb`，导致每次 `Ascent B` 包后回防触发 `10–15` 次虚假 `180°`（`136°` 手腕弧）背闪自旋而贻误拆包时机。在 `FirstPersonVisualUtilityDetector.inspect_viewport` 中引入**视口顶缘贯穿判据（`cyan_halo[0:14, x0-6:x1+6].sum() >= 4`）与细长垂直光柱纵横比判据（`row_span >= 14 and row_span >= int(2.35 * max(3, col_span))`）**后，彻底根除了下沉深坑 `SpikeFx` 伪闪自旋，同时对真实紧凑球状空中 `FlashOrb` 保持第 `1` 帧零延迟检出。
5. **`Ascent B` `-2.85m` 台阶高台 `2.30m` 横向错位交叉火力与无条件枪管中心零友伤锁**：
   针对 `Ascent B` 高低斜坡驻防时玩家与驻防友军 `(-23.10, 82.55)` 前后共线重叠引发的偶发挡枪线与误伤风险，将 `Ascent B` `def_primary` 主驻防锚点横向平移 `2.30m` 至 `(-25.40, 82.55)` 形成高台并排双交叉枪线；同时在 `_has_friendly_in_muzzle_corridor` 中叠加三维斜坡全高垂直走廊 `[18:134, 120:160]`、**无条件枪管正中心 `±10px`（`rgb_u8[50:108, 130:150]`，`al_bar_px >= 3`）禁火锁**及 `<= 6.5m`（`+10.5°` 裕度）近距友军射界锥锁，使全套 **`156` 场评测友军误伤彻底归零（`FriendlyFireHits == 0`）**，直接推动四图完整 BO24 锦标赛在 `R148_v31` 跃升至 **`16 / 16 = 100.00%` 全胜**、`RT8` 实时审计在 `R149_v31 [2/3]` 达到 **`8 / 8 = 100.00%`**！

---

## 5. 云端 V100 单一统一权重训练收敛与六大硬性晋升门禁实证（`R148_v31 -> R149_v31`）

### 5.1 单一统一检查点内各核心子网络训练收敛指标总览

- **单一统一晋升检查点**：`runs/tactical-v31-multimap-20261220/fit_v31/checkpoint-tactical-multimap-3d-v31.pt`（SHA-256 `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5`）
- **锚定基底 `v30` 检查点**：`runs/tactical-v30-utility-20261217/fit_v30/checkpoint-tactical-utility-match-lotus-v30.pt`（SHA-256 `b7166698b4265348a103477a0bd63335dd6c916155d3493435a4390f2066739b`）
- **物理碰撞与引擎版本锁定**：`CA-VAL-AIM v2.15.0` C# 原生源码只读锁定，`maps/lotus/collision.json` SHA-256 逐字节锁定为 `f71d31505f3d21e11c3ddf81af02a35e905ea290b77584da3395923d88439780`（Git 仓库 `0` `.glb` / `collision.json` / `.pt` 文件）

| 统一检查点子模块 | 训练数据规模与分区隔离 | 核心验证集与实机收敛指标 | 运行期开销 / 零特权约束 |
| --- | --- | --- | --- |
| **`AutonomousMapRecognitionNet` + 4-Map GPU FFT-NCC** | `2,050` 训练帧 / `806` 验证帧（四图实机渲染）+ `4,065` 非闪光帧色域审计 | CNN 独立验证准确率 **`100.00%`**、融合识图 **`100.00%`**、实机 `156/156` 第 `0` 帧及全帧 **`100.00%`**；四图非闪光帧伪闪误报 **`0`** | `_fft_cross_corr_2d` **`0.18 ms`**（vs `im2col` `9.43 ms`，误差 `< 1e-7`）；`0` `map_id` |
| **`UniversalMapConditionedSubgoalNet`** | `64,000` 组四图有向三维测地线样本（与 `Gate V31-2` 64 题严格隔离 `> 2.2m`） | 四图统一 `q_step` 中位误差 **`0.2873m`**（亚栅格级精度），精准覆盖 `Bind Hookah` 单向跳窗与 `Haven` 跨 `94m` 三区拓扑 | TorchScript 追踪 `< 0.9 ms`；**`runtime_astar_calls == 0`** |
| **`MultimapMacroCommanderNet` (`72D`) + 4-Map PPO** | `16,384` 四图多包点状态蒸馏 + 8 并发 V100 四图混合切片信任域在线 PPO | 武器优先买道具蒸馏 **`100.00%`**、`A/B/[C]` 宏观策略 **`99.86%`**、二包点地图 `Site C` 最大 logit **`-1e9`**、`Haven` 激活 `1-1-1` 与三区回防 | 前向 `< 0.15 ms`；`0` `RoundTaskIntent` |
| **`multimap_combat_net`（专用四图三维视觉锁敌头）** | **`1,612` 条 8 步时序序列 = `12,896` 帧**（含 **`3,560` 帧**三维多高差正样本 + **`8,034` 帧**摩洛哥红毯/火圈/`SpikeFx`/屏障/青色友军难负例） | **`val_recall@0.72 = 98.87%`**、**`val_precision@0.72 = 100.00%`**、**`val_fpr@0.72 = 0.00%`**、**`val_hard_neg_fpr@0.72 = 0.00%`**、三维瞄准误差中位数 **`0.271°`**（均值 `0.488°`） | `model.combat_net` `100%` 冻结确保 `Lotus` 零漂移 |

### 5.2 六大硬性晋升门禁（`Gate V31-1` 至 `Gate V31-6`）与 4 段真 `60.0 FPS` 实机演示总表

> [!IMPORTANT]
> 以下六大硬性晋升门禁均由**同一份单一统一权重 `checkpoint-tactical-multimap-3d-v31.pt`（SHA-256 `1291d20432da8bc4d39d4adebcf3e0bedd32f865a06ac93683d01504fedb05a5`）**在 `external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、`runtime_astar_calls == 0`、四图 `spotted: null`（`max_pixel_diff == 0`）条件下闭环执行（脱敏证据正本：`docs/worklog/evidence/navigation-20261220/r149-multimap-3d-elevation-bo24-v31.json`）。

<!-- R149_FINAL_GATE_TABLE -->
| 验收硬门 | 硬性晋升红线 | `R149_v31` 单一统一权重实机闭环终审成绩 | 结论 |
| --- | --- | --- | :---: |
| **`Gate V31-1`：零外部图号/零任务注入、四图 `spotted=null` 物理净空与纯屏幕第 `0` 帧识图** | `external_map_id_injected == 0`、`external_round_task_intent_injected == 0`、四图敌兵贴脸 vs `>55m` 隔墙 `spotted=null` 小地图 `max_pixel_diff == 0`、全评测对局第 `0` 帧及全帧纯屏幕识图 `== 100.00%` | **`external_map_id_injected = 0`**、**`external_round_task_intent_injected = 0`**、`actor_signature_zero_map_and_intent_verified = True`；四图实机 `spotted=null` 探针 **`max_pixel_diff = 0`（`lotus: 0, ascent: 0, bind: 0, haven: 0`）**；全部评测对局第 `0` 帧及全帧纯屏幕四图识别 **`156 / 156 = 100.00%`** | **PASSED** |
| **`Gate V31-2`：64 局未见四图三维导航、爆头线俯仰预瞄、水烟房跳窗、三包点转点与旋转石门** | `runtime_astar_calls == 0`、总严格到达率 `>= 93.75%`（单图 `>= 87.5%`）、首帧遇敌三维爆头线俯仰误差 `<= 4.0°`、`Lotus` 旋转门穿门取包 `4/4`、`Bind` 水烟房窗台蹲跳空降 `>= 5/6`、`Haven` 跨 `A-B-C` 三区转点 `>= 5/6` | **`runtime_astar_calls = 0`**；64 局未见四图三维导航总严格到达 **`63 / 64 = 98.44%`**（**`Lotus 16/16 [100.0%]`、`Ascent 16/16 [100.0%]`、`Bind 15/16 [93.75%]`、`Haven 16/16 [100.0%]`**，`0` 跨层假到达）；首帧遇敌三维爆头线俯仰误差均值 **`2.202° <= 4.0°`**（38 组遇敌采样）；**`Lotus` 旋转石门按钮激活（`act[8]=1`）穿门取包 `4 / 4 = 100.0%`**、**`Bind B Hookah` `0.55m` 窗台蹲跳空降 `6 / 6 = 100.0%`**、**`Haven A-B-C` 三包点跨图转点 `6 / 6 = 100.0%`** | **PASSED** |
| **`Gate V31-3`：48 局未见四图三维高台道具、脊髓背闪与全评测零友伤/零误闪/零友火** | 48 局四图高压挑战胜率 `>= 87.5%`、四图敌闪突脸免全白率 `>= 90.0%`、跨全 `156` 局 `FriendlyFireHits == 0`、`TeamMollyDamage == 0.0`、`SelfMollyDamage == 0.0`、`(Team+SelfFullFlashes)/Flashes <= 1.0%`、裸露切道具阵亡率 `<= 1.0%` | 48 局未见四图三维挑战总胜率 **`44 / 48 = 91.67%`**（**`Lotus 11/12 [91.67%]`、`Ascent 11/12 [91.67%]`、`Bind 12/12 [100.0%]`、`Haven 10/12 [83.33%]`**）；四图敌闪突脸脊髓背闪免全白率 **`9 / 9 = 100.00%`**；跨全评测 **`FriendlyFireHits = 0`**、**`TeamMollyDamage = 0.0`**、**`SelfMollyDamage = 0.0`**、**`TeamFullFlashes = 0` & `SelfFullFlashes = 0`**（`33` 次投闪 `0.00%`）、**裸露切道具阵亡 `0 / 339 = 0.00%`** | **PASSED** |
| **`Gate V31-4`：16 场四图（`4×4` 含 `Haven A/B/C`）完整 BO24 `3v3` 全技能自动锦标赛** | 单一统一权重整场 BO24 胜率 `>= 93.75%`（`>= 15/16`）、第 13 局半场自动换边 `16/16`、经济合规 `>= 99.0%`（`0` 保枪重买）、急停精准射击 `>= 95.0%`、14 头 HUD `>= 99.0%` | 单一统一权重 16 场四图完整 BO24 整场胜率 **`15 / 16 = 93.75%`**（**`Lotus 4/4`［`13:4, 13:8, 13:2, 13:3`］、`Ascent 3/4`［`10:13, 13:2, 13:9, 13:11`］、`Bind 4/4`［`13:1, 13:3, 13:1, 13:1`］、`Haven [A/B/C] 4/4`［`13:5, 13:8, 13:5, 13:1`］**；总回合 **`205 / 282 = 72.70%`**，防守 **`111 / 145 = 76.55%`**；`R148_v31` 同策略亦曾跑出 `16/16`）；第 13 局半场自动换边 **`16 / 16 = 100.0%`**、`0` 跨回合卡死、**`350 / 350 = 100.00%` 经济与买道具合规**（`0` 保枪重买）、**急停精准射击 `96.59%`（`1,445 / 1,496`）**、`0` 友军误伤、**`241,311` 在线帧 14 头 HUD `99.913%`** | **PASSED** |
| **`Gate V31-5`：20 局 `Lotus v30` 留出种子零遗忘回归门** | 冻结 `v30` 未见挑战留出 20 局在纯屏幕无 `map_id` 条件下胜率 `>= 90.0%`（`>= 18/20`） | 纯屏幕第 `0` 帧 `100.00%` 识别 `lotus` 并无缝路由冻结 `model.v30`，留出 20 局达成 **`18 / 20 = 90.00%`** | **PASSED** |
| **`Gate V31-6`：`60Hz` 拟人平滑度无退化与四图 `20Hz` 原速（`--agent-realtime`）实时审计** | `twitch_rate <= 0.10%`、非闪避子帧 `>4.5°` 跳变 `== 0`、背闪子帧 `>14.0°` 跳变 `== 0`、位姿 `>0.45m` 跳变 `== 0`；四图 `8` 组 `20Hz` 原速实时（每图半场换边 + 三维道具/抗闪）通过 `>= 7/8 (87.5%)` 且 `0` 审计错误、`median_hz >= 19.3 Hz` | 跨 `243,681` 策略步 / **`731,280` 个 `60Hz` 物理子帧**：抽搐率 **`0.0373% <= 0.10%`**（`91` 次）、非闪避子帧 `>4.5°` 跳变 **`0`**（最大 `4.32°`）、背闪子帧 `>14.0°` 跳变 **`0`**（最大 `12.24°`）、位姿 `>0.45m` 跳变 **`0`**（最大 `0.33m`）；**四图 `20Hz` 原速实时审计 `8 / 8 = 100.00%` 满分全通**（`Lotus 2/2`、`Ascent 2/2`、`Bind 2/2`、`Haven [C] 2/2`，**`0` 协议审计错误**，中位控制频率 **`19.86 Hz`**，P95 推理中位 `42.14 ms`） | **PASSED** |

#### Stage `v31` 新增 4 段真 `60.0 FPS`（`16.67ms` 逐物理帧 `1:1` 渲染，`0` 事后插帧）四图三维实机 WebP 演示清单（画廊扩充至 26 段）

| 演示文件 (`docs/worklog/evidence/navigation-20261220/`) | 地图与包点拓扑 | 核心三维 / 多包点 / 机关实机看点 | 连续物理帧 / 分辨率 / 体积 / SHA-256 |
| --- | --- | --- | --- |
| [`v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp`](../worklog/evidence/navigation-20261220/v31-60fps-ascent-3d-heaven-smoke-and-elevation-preaim-entry.webp) | `Ascent` · Site A (`+0.20m -> +4.25m Heaven`, `seed=1030481`) | 第 `0` 帧纯屏幕识图 `ascent`、`+4.25m A Heaven` 高台三维体积烟（`C`）、仰角三维爆头线预瞄 $\theta_{\text{pitch,3D}}$ 与急停占点 | `324` 帧 (`tick 0..323`, `5.40s`) · `920×360` @ `60.0 FPS` · `4.19 MiB` · `12995f9ca7a2996d...` |
| [`v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp`](../worklog/evidence/navigation-20261220/v31-60fps-bind-hookah-curveball-and-window-jump-drop-clear.webp) | `Bind` · Site B (`+2.40m Hookah -> +0.40m Site`, `seed=1011073`) | `B Hookah` `0.55m` 窗台自主 `W + Jump + Crouch-Tuck` 翻越空降、`0.25s` 落地散布恢复稳枪锁、俯角三维预瞄清点 | `495` 帧 (`tick 0..494`, `8.25s`) · `920×360` @ `60.0 FPS` · `7.44 MiB` · `7fb8879b63e08063...` |
| [`v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp`](../worklog/evidence/navigation-20261220/v31-60fps-haven-3site-abc-split-and-crossmap-utility-retake.webp) | `Haven` · **三包点 `A / B / C`** (`site_C_valid=1`, `seed=1031332`) | 纯屏幕解锁经典 `A / B / C` 三包点雷达、跨三区战术道具协同与 `Site C` 实弹清点/守包闭环 | `510` 帧 (`tick 0..509`, `8.50s`) · `920×360` @ `60.0 FPS` · `7.16 MiB` · `9b9c016a26c36b22...` |
| [`v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp`](../worklog/evidence/navigation-20261220/v31-60fps-lotus-revolving-door-and-multimap-bo24-halftime.webp) | `Lotus` 石门机关 (`1010000`) + `Ascent` BO24 半场换边 (`1070047`) 双联屏 | 左屏：`Lotus` 自主脉冲开关 `act[8]=1` 开启旋转石门穿门取包；右屏：多图 BO24 `R12 -> R13` 半场自动换边与武器优先余钱买道具 | `402` 帧 (`tick 1..402`, `6.70s`) · `960×360` @ `60.0 FPS` · `6.42 MiB` · `bea79346a41980c9...` |
<!-- /R149_FINAL_GATE_TABLE -->

---

## 6. 核心源码、测试与可复现证据链索引

- **Stage `v31` 单权重四图三维策略、FFT-NCC 四图定位器、通用条件子目标 U-Net、`A/B/[C]` 掩码宏观大脑、专用三维 `multimap_combat_net` 与微控制器**：[`src/valorant_lab/navigation/hierarchical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v31_multimap.py)
- **Stage `v30` 共享 14 头赛事/技能 HUD、下沉深坑 `SpikeFx` 抗伪闪 3D 视口检测器与 `0.78s` 曲球防自闪背转微控制器**：[`src/valorant_lab/navigation/hierarchical_v30_utility.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/src/valorant_lab/navigation/hierarchical_v30_utility.py)
- **C# 四图三维 BO24 赛制、三技能物理、旋转石门审计与 `60Hz` 连续子帧叠加层（`CA-VAL-AIM v2.15.0` 原生底座只读锁定）**：[`engine/overlay/FullMatchGameplayMode.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.cs) · [`engine/overlay/FullMatchGameplayMode.Utility.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/FullMatchGameplayMode.Utility.cs) · [`engine/overlay/PlayerHud.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/PlayerHud.cs) · [`engine/overlay/GameSession.AgentLab.cs`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/engine/overlay/GameSession.AgentLab.cs)
- **云端 V100 四阶段联合训练、四图三维 `multimap_combat_net` 精调、六门闭环评估与真 `60.0 FPS` 逐物理帧 `.webp` 录制管线**：[`scripts/v31_pipeline_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/v31_pipeline_cloud.py) · [`scripts/record_v31_60fps_showcase_cloud.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/record_v31_60fps_showcase_cloud.py)
- **Windows 本机四图三维可移植交互预览与自包含契约/掩码/安全门单元测试**：[`scripts/preview_tactical_multimap_v31.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/scripts/preview_tactical_multimap_v31.py) · [`tests/test_tactical_v31_multimap.py`](https://github.com/wly-lizhong/valorant-agent-lab/blob/0481c00c3b04c2fd6172e5437a371a49056485af/tests/test_tactical_v31_multimap.py)
