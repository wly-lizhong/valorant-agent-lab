<!-- NAV-DOCS-20261207-P03 -->
**2026-12-07 阅读边界：** 本文记录现有规则A/路点候选B入口及旧批次能力，不是新目标已完成的证明。当前要求见[学习导航与完整对局接口](navigation-to-gameplay-contract.md)、[阶段安排](navigation-stage-plan.md)。端点30/30与到达后换目标不能覆盖半路换令，[E07](worklog/2026-12-07.md#wl-20261207-e07)已有反例；本次没有复验或改变运行入口。任意合法起终点、独立模型成绩及未来组合能力仍按新方案分别验收。

---

# 画面与普通小地图导航

这是独立 CA-VAL-AIM v2.15.0 环境中的新导航入口。模型不读取后台实时坐标；定位来自普通小地图像素，路线来自已知静态地图，执行仍为真实离散键鼠动作。暂不包含敌人、开火、技能、跳跃和门操作。

## 当前实际能力

中文入口默认是**规则控制器 A**，使用已验收的 A 区六目标v5图（已补分支间短连接）。学习控制器 B 为独立候选，未自动替换 A。

| 目标 | 区域与限制 | 证据 |
|---|---|---|
| A 根部 | 原合法起点和已测通路附近 | v2 24/24、v3 扩展24/24 |
| A 根部转弯前 | 主道内停止区域 | 同上 |
| A 通道转角 | 转弯中心线 | 同上 |
| A 入口 | 通道地面 | 同上 |
| A 包点前侧 | 包点前地面，非任意包点位置 | v3独立24题覆盖 |
| A 树屋西侧 | 已测地面，不含上层、门或跳跃 | v3独立24题覆盖 |
| B 主道 | A根部↔B主道；独立16/16，修复后16/16锁步+4/4实时 | 可选独立入口，非全区默认 |
| B 包点、C区、攻守出生区全覆盖 | 未验收，不可选 | B包点保守图不连通；当前C碰撞范围缺失 |

这些成绩不代表从全图任意位置都可到达。离开已核验通路、版本不匹配或定位无效时会停止并说明原因，不能跨墙吸附或传送。

B 的同条件24题：目标编码修正后13/24，第一轮真实状态纠正后20/24，第二轮22/24；最后一轮有成功局异常停顿3.95秒，未通过完整晋升门。两次有界聚合均已结束，见[带时间戳状态](worklog/STATUS.md)。A成功不算B学会。公共定位失效保护/恢复次数仍计入B指标。

## 12月7日：点位之间不再固定绕A根部

旧v3图只保存根部到各点的分支，导致树屋↔包点绕65.39m。新v5补齐实走验证的短连接，规划约18.64m；42次边审核、30目标对和本机连续三段通过。关闭旧窗口后重新打开入口生效。仅新开局从根部出发，到达后直接更换目的地，不要取消重开；当前观察/位置会保留。每目标最多60模拟秒，整次试玩最多20模拟分钟，训练/评估预算未改变。详见[修复报告](research/navigation-shortcuts-20261207.md)。

## Windows 最简操作

在这份新源码的目录双击 `start_navigation.cmd` → 选目的地 → 保留“兼容试玩（可能慢放）” → “开始 / 更换目标”。可以暂停、继续、取消；结束显示到达或失败原因。调试路线不画进策略画面。

当前这台电脑的项目根目录还提供 `start_map_navigation.cmd`，它只转到导航开发工作区，不覆盖旧 `start_windows.cmd` 录制入口。启动后不需要手动切换游戏菜单、加载模型或录制示范。该根目录桥接入口依赖本机尚未发布的开发工作区，不能把它单独拷到另一台电脑当安装包。

可选A↔B主道：双击 `start_navigation_ab.cmd`（本机项目根目录桥接为 `start_map_navigation_ab.cmd`）。两个目的地分别是A根部和B主道；只使用已核查通路、同样为规则A，不加载学习权重。这个入口不包含B包点或C。12月7日本机兼容模式已测A→B一局；B→A的实时证据仍来自云端，不能混称本机双向实测。

首次运行会检查并复用本项目已有地图、Godot/.NET和Python环境，在当前工作区按源码指纹建立隔离引擎。再次运行复用相同构建；不会复制地图、下载模型或覆盖原录制引擎。普通小地图图片也纳入指纹与校验。

**12月7日更新：本机隔离引擎已经构建，兼容模式真实3局全部到达，0假到达。** 覆盖转弯、返回A根部、A→B主道；同一运行代码的暂停、继续、换目标、取消检查通过。私有cv2依赖不升级旧录制环境。源码仍未推送。

本机Intel UHD 730实测独立观察约10–12Hz，兼容模式会减慢游戏墙钟速度；60Hz物理、20Hz动作和每模拟秒移速不变。这是明确的锁步试玩，**不算实时运行通过**，不能作为实时BC数据。真实实时模式两次检查严重漏期，暂不建议选择。50ms完整链路目标仍未通过。

中文界面已通过程序构造检查；桌面肉眼验收因用户按Esc停止电脑控制而未完成，不能称已经核对所有显示效果。首次构建峰值约679MiB并保留1GiB余量；12月6日磁盘不足是历史事实，12月7日空间检查已解除此阻塞，没有清理用户原始资料。

兼容试玩结束后，小型日志、控制回执及抽帧回放保存在这份源码的 `runs/navigation-preview/时间戳/`。暂停不推进游戏；换目标前实际执行中性松键窗；已到达后可直接选下一个目的地。关闭窗口会先释放操作。若曾打开“界面预览”窗口，请关闭它，再使用上述正式试玩入口；预览模式本身不启动游戏。

先做只读检查：

```powershell
python scripts/start_navigation.py --plan-only
```

建议使用启动脚本，它自动加入项目私有cv2路径；不要为此升级共享Python/NumPy/Torch。维护者也可先只准备依赖与引擎：

```powershell
python scripts/start_navigation.py --prepare-only
```

普通上游引擎没有本轮HUD/执行回执，不能直接当导航版。此工作区使用 `local.windows.json`，旧录制目录与配置保持不变。

## 云端评估和训练

先复用既有云端渲染环境，配置 `VALAB_DATA_ROOT`、`VALAB_RUN_ROOT`、`VALAB_CACHE_ROOT`、`VALAB_TMP_ROOT` 与私有 `local.json`。须使用导航兼容引擎和真实地图，不允许软件画面假冒NVIDIA验收。

```bash
python scripts/navigation_evaluate.py --root . --panel configs/navigation_g2_v2_24.json --graph configs/navigation_graph_lotus_a_v2.json --output "$VALAB_RUN_ROOT/a-regression" --seconds 900
python scripts/navigation_realtime_evaluate.py --root . --panel configs/navigation_realtime_expanded3.json --graph configs/navigation_graph_lotus_a_v3.json --output "$VALAB_RUN_ROOT/a-realtime" --seconds 240 --record-replay
python scripts/train_navigation.py --help
```

每次输出使用新目录，固定源码/引擎/地图/配置/模型/数据SHA。训练配置 `configs/navigation_bc_goal_v2.json`：冻结RGB编码器，复用B003视觉与ConvLSTM，训练新小地图/目标融合/导航头及低学习率记忆层。每批最多20个有效epoch、4000更新、5400秒，先到即停；原12开发题每2epoch评估，连续3次无收益停止。开发集选检查点，24题回归与新封存面板独立。

有效epoch按批准专家帧计算。前缀是实际模型轨迹，只供重建循环状态；中性交接不监督，只有质量通过的规则/真人后缀进入动作标签。旧144train/18validation不改分区，不给旧录像事后补画小地图。本阶段最多两次状态聚合，失败不无限加数据/epoch。

## 已知时序与部署限制

- 同一960×540真实渲染帧先裁原生224×224小地图，再缩主RGB为280×150；主图参与可见运动判断和B的视觉记忆。
- A↔B主道修复后实时4/4，首动作0.30–0.70秒、到达16.70–17.65秒、最长停顿0.6秒；16/4均为修复后回归，不冒充新封存。
- A六目标实时3/3；A/B原三题各3/3，但另一个已知坏例A4.2秒完成、B约35秒仍停住。坏例全部保留。
- 独立观察约18.7–20Hz；采样到动作生效P95约66.5–69.8ms。现有提前一窗执行仍不满足50ms整链目标，不能仅凭前向耗时宣称流畅。
- 实际tick历史与角增量逐项保留；部分执行用显式null加真实tick事实表示，规则A可用，旧学习器拒绝，不能伪造NOOP或专家标签。相对鼠标总量只消费一次；取消/reset使旧动作失效。定位等待、停车与恢复时间不从耗时中删除。旧实时评估有wall+5秒容错导致30秒设定跑到35秒，已新增模拟tick独立上限；旧结果如实保留。
- 云端CPU4线程单模型80帧P95=28.84ms、动作与1线程一致；未含定位/渲染，不能保证低配Windows20Hz。
- 严格成功：正确区域/高度且停稳至少0.5秒。策略用可见估计作决定，独立评分用真值查假到达；不会放大半径换成绩。

详细证据与失败路径见[当天记录](worklog/2026-12-06.md)、[实验摘要](worklog/evidence/navigation-20261206/progress-evidence-v3.json)。完整模型和轨迹留云端，本机只保留代码、小摘要及少量回放。

## 复现命令与实验状态

以下用于已准备好私有路径和导航引擎的云端隔离目录。`output`必须新建，不覆盖旧结果；本轮训练与两次聚合已经结算，这些命令不代表再次执行授权。

```bash
# 可选A↔B主道，只跑已有回归任务，不动模型
python scripts/navigation_realtime_evaluate.py \
  --root . --graph configs/navigation_graph_lotus_ab_verified_v4.json \
  --panel configs/navigation_ab_realtime_confirmation4.json \
  --output "$VALAB_RUN_ROOT/ab-review-new" --seconds 300 --record-replay

# 冻结参数后可使用的BC接口；PARENT/MANIFEST/SOURCE_ID需核验，不能猜最新文件
python scripts/train_navigation.py \
  --root . --manifest "$MANIFEST" --parent "$PARENT" \
  --config configs/navigation_bc_goal_v2.json \
  --dev-panel configs/navigation_dev_panel.json \
  --source-identity "$SOURCE_ID" --device cuda \
  --output "$VALAB_RUN_ROOT/nav-bc-new" \
  --feature-cache "$VALAB_CACHE_ROOT/nav-bc-new"
```

末轮模型在云端实验相对目录`navigation-minimap-20261206/nav024-BC/checkpoint-e18-u0576.pt`，SHA `0643a0aad473c5d2c6ee403bb460a80559868384602ad81e1a5680897298745a`；仅保留候选，不是默认部署。完整结果目录名与哈希见证据摘要，归档尚未公开。最终受审源码与训练时冻结源码分开记录，不能用当前未提交目录替换已冻结实验身份。
