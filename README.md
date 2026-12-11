**2026-12-11 莲华古城全图 `2,012 m²` 纯学习分层导航与防蹭角/隔薄墙外摆升级（`v22` / R132，`156/160 = 97.5%`）：** [2026-12-11发布记录](docs/worklog/2026-12-11.md#wl-20261211-p01) · [v22研发与160局闭环记录](docs/worklog/2026-12-10.md#wl-20261210-e05) · [当前状态](docs/worklog/STATUS.md) · [v22证据JSON](docs/worklog/evidence/navigation-20261210/r132-full-lotus-thinwall-corner-peeloff-v22.json) · [v22分层策略源码](src/valorant_lab/navigation/hierarchical_v22.py) · [全图双点交互预览脚本](scripts/preview_hierarchical_v22.py)。

在完全不消费外部 A\* 路点、不输入最短路距离场、零规则救援的模型独立口径下，将纯学习连续目标导航从 A 走廊单区扩展至莲华古城全图单层连通可站立区域（**`2,012.1 m²`**），通过 `79,676` 格贴墙自定位识别掩码、`160×160` 三尺度局部峰值子目标网络 `GlobalTopologicalSubgoalNetV2`（`1.5m` 外摆点中位误差 `0.179m`，直线通视门控准确率 `100.0%`）与贴角退步横移脱困训练，根治原地左右摆头、贴墙失明、短欧氏跨薄墙短路与双侧对称穿箱平均；7 套三维实机闭环面板总计 **`156 / 160`（97.5%，0 假到达）**，其中薄墙贴角专项 `thinwall_corner_eval24` **23/24（95.8%）**、全图跨区留出 `full_lotus_eval32` **31/32（96.9%）**、`old-train16` **16/16**、`in_corridor_random20` **20/20**、`repro_crosswall4` **4/4**（`new-train48` 为 `47/48`，Windows 默认入口仍保持规则 A 不变）。

**实机 20.0 FPS（50ms 逐拍锁步无抽帧）一镜到底闭环演示：**

![隔垂直薄横墙与掩体方箱防蹭角连续4段动态绕行](docs/worklog/evidence/navigation-20261211/lotus-v22-thinwall-corner-detour.webp)

*▲ 演示 1（一镜到底连续 4 次在线换目标）：① A 后包点隔垂直薄横墙自动向东侧翼绕口 → ② 动态换令贴近 A 包点默认掩体方箱 → ③ 隔方箱换令自动向南拉开 `1.5m` 外摆弧线防蹭角绕箱 → ④ 跨厚墙绕北侧门口直入 A 树屋停稳。*

![莲华古城全图2012m²跨多房间连续导航与半路动态换令](docs/worklog/evidence/navigation-20261211/lotus-v22-full-map-traverse.webp)

*▲ 演示 2（全图 `2,012 m²` 跨区长距离连续导航 + 半路动态改令）：从 B 主道出发穿过出生南走廊与连接区，在接近 A 根部途中实时改令 `[rev=2]` 转赴 A 包点，三尺度子目标即时重算并无停顿穿过 A 入口精准停稳（终距 `0.23m`）。*

---

**2026-12-10 纯学习连续目标导航锁步全分级门通关（R130 / `v20-v17`，`gate_passed = True`）：** [阶段总结与八条核心经验](docs/research/navigation-direct-goal-r130-summary-20261210.md) · [2026-12-10工作记录](docs/worklog/2026-12-10.md) · [当前状态](docs/worklog/STATUS.md) · [通关证据JSON](docs/worklog/evidence/navigation-20261210/r130-stat-turn-head0-straight-cruise-antiphase-gate-v20-v17.json) · [核心门控源码](src/valorant_lab/navigation/goal_forward_yaw_residual.py)。

本分支（`wly_navigation_direct_goal_20261210`）为**纯学习导航移动能力独立研发分支**，包含 `R01–R130` 完整导航源码、脚本、配置、42 项通过单测与工作记录。`R130` 在完全不消费外部 A\* 路点或规则代走的模型独立口径下，达成 7 组机制探针全满分、`old-train` **16/16**（`0.75s`、`321.5°`）、`new-train` **48/48**（保 R54 `42/42`、`1.50s`）、独立留出 `dev` **15/16**（保 `e40` `13/13`、`0.80s`、`308.0°`、0 假到达 / 0 规则介入）。重型 `.pt` 权重按资源规范保留在云服务器；Windows 本机默认入口在完成 20Hz 原速实时、封存确认及小地图双点 UI 升级前仍保持规则 A。下方旧进展按各自日期阅读。

---

**2026-12-07 连续目标首批已实际执行（本地未发布）：** 任务接口、教师采集、独立BC与锁步/原速评估已完成一轮；候选0/16未晋升，默认Windows仍规则A/v5。当前无本批作业，不需要补录。[结果/局限](docs/research/navigation-direct-goal-n1-20261207.md) · [E09](docs/worklog/2026-12-07.md#wl-20261207-e09) · [最后核查](docs/worklog/STATUS.md)。以下按原日期保留历史。

---

<!-- NAV-DOCS-20261207-P03 -->
**2026-12-07 导航阶段设计更新（本地，尚未实现验收）：** 当前目标是从合法当前位置到任意可达目标，并为后续战斗、下包、守点、跟随和回防保留任务与动作接口。入口：[当前总方案](docs/navigation-to-gameplay-contract.md) · [实施与验收顺序](docs/navigation-stage-plan.md) · [风险自审](docs/research/navigation-stage-review-20261207.md) · [记录P03](docs/worklog/2026-12-07.md#wl-20261207-p03)。旧A/v5为规则工具，B依赖路点且未晋升；下方规则试玩成绩不代表新目标已完成。此次只更新文档，没有启动训练或推送GitHub。

以下按原日期保留历史状态；实际实现与设计要求请分开阅读。

---

**导航绕路修复（12月7日，本地）：** A侧六目标不再固定绕回A根部；树屋↔包点规划65.39→18.64m，30目标对及本机连续三段通过。重开本机导航入口使用新版，仍为规则A兼容试玩。见[报告](docs/research/navigation-shortcuts-20261207.md)。

**导航本机试玩（2026-12-07，本地未发布）：** 规则A的兼容模式已测3/3；可以选目的地、暂停、改目标和取消，低配机可能慢放。真实实时与50ms整链仍未过，B未晋升。见[操作说明](docs/navigation-minimap.md)、[工程报告](docs/research/navigation-windows-engineering-20261207.md)、[最后核查](docs/worklog/STATUS.md)。根目录桥接与导航工作区源码不同，旧录制器不变。

**导航新任务（2026-12-06，本地未发布）：** 已实现正常小地图定位、静态走廊规划和目标条件ConvLSTM。规则A六目标独立24/24；B经过两轮纠正为22/24，但仍有长停顿，未晋升。A↔B主道修复后16/16锁步、4/4实时，新增独立可选入口；50ms整链与实际Windows仍待。见[运行入口](docs/navigation-minimap.md)、[实测报告](docs/research/navigation-20261206/implementation-results.md)、[当前状态](docs/worklog/STATUS.md)。

**2026-12-06历史资产已归档：** [25份权重、源码快照与数据清单](docs/artifacts/2026-12-06-model-archive.md) · [当前状态](docs/worklog/STATUS.md)。为更换训练目标/框架保留可复用材料；无新训练、无模型晋升、无默认部署变更。以下为此前路线的历史记录。

# VALORANT Agent Lab

**当前进展（2026-12-06）：** [这几天的成果、失败与下一步](docs/worklog/2026-12-01-to-2026-12-05-summary.md) · [最后核查状态](docs/worklog/STATUS.md)。N01–N03已合格并学习，无需重录；目前无训练，等待本机N04一条。最新K仅有局部改善，未晋升；第一阶段尚未完成。

本次同步文档和小型证据，保留两分支各自源码。最新训练/实时改动、上传修复源码及N04入口/题包没有一并发布；N04仅可在已准备好的维护者本机使用。后续历史快照中的“当前”“运行中”“未收到”按日期理解。

**历史录制发布（2026-12-05，WL25；N01现已完成）：** 使用本 `windows-recorder` 分支，双击 `start_navigation_correction.cmd`。固定题包随代码提供，先自动重放约8秒，再按Enter接管、正常走到终点。无敌人、不用开枪，旧合格题不用重录。[逐步操作](docs/navigation-stall-correction.md) · [另一台Windows电脑的AI安装提示词](docs/n01-windows-ai-setup-prompt.md) · [当前状态](docs/worklog/STATUS.md)。

本次发布录制入口及相关研究记录；实验学习器/实时管线的其他未发布改动没有一并上线。没有新模型效果结论，不启动云端训练。下方旧安排按其历史日期阅读。

**当前本机安排（12-03 WL22，未推送）：** B003状态覆盖入口已安装，18条训练＋6条独立验证，其中6条真实失败接管。双击`start_b003_coverage.cmd`先试T01；逐题操作见[本轮说明](docs/b003-coverage-recording.md)。新开发基线19/48、旧课程10/12，候选微调尚未开始；待合格覆盖后作同预算A/B。下方其他批次描述均按历史日期阅读。

**2026-12-03 WL04（本地待发布）：** 真实失败接管入口已完成 Linux / Windows 两题重放核验；现在只需 C01、C02 各一条真人纠正，旧8条训练＋4条验证不用重录。[录制步骤与文件位置](docs/source-plan-takeover.md)、[最新证据与限制](docs/worklog/2026-12-03.md#wl-20261203-04)。当前没有新模型改善结论，下面“尚未训练”等是带日期的历史快照。

**本地WL30（尚未推送）：** 正式12条录制审核通过；新协议评分与完成状态核查已修复，79项服务器检查和8项真实重放通过。实时漏期1.082%仍未过原1%门，尚未启动新训练；详见[结果与待办](docs/worklog/2026-12-02-source-plan-adaptation-report.md)。以下为历史发布快照。

**新版连续操作录制（WL29）：** 使用本 `windows-recorder` 分支，双击 `start_source_plan_recording.cmd`，自动准备后选择12道中文短任务（8训练＋4独立验证）。[新电脑安装与跨电脑续录](docs/source-plan-recording.md#另一台-windows-电脑如何开始)、[逐题操作](docs/source-plan-recording.md#本批只录-8-条训练4-条独立验证)。旧六条QA不用重录；此发布不表示模型实时执行门已通过。

**历史录制安排（12-02 WL28）：** 先完成8条训练＋4条独立验证。中文入口、逐题操作和保存/上传步骤见[录制说明](docs/source-plan-recording.md)。先T01确认成功，再录其余题；旧六条QA无需重录。实时执行门仍待修复，不自动开始训练。以下旧发布/暂停描述按各自日期阅读。

**本地开发进展（WL26，尚未推送）：** 六条真人技术片已上传并完成24次云端回放，原始复现6/6通过；派生动作仍有转向累计误差和点射多枪，正式录制扩充与学习暂不开始。接管前缀和验收漏检已修复，不需要重录这六条。见[回放报告](docs/worklog/2026-12-02-source-human-replay-report.md)与[当前状态](docs/worklog/STATUS.md)。

**2026-12-02 发布快照：** `windows-recorder` 现包含独立时序 BC 学习器、服务器资源管理入口，以及截至 WL-20261202-20 的实验记录。48 条训练示范和 12 条独立验证已审核，当前不要求重新录制。正常视角下起步、转向、交战和击杀后继续移动仍是优先目标，第一阶段尚未完成。见[当前状态](docs/worklog/STATUS.md)与[本次发布记录](docs/worklog/2026-12-02.md#wl-20261202-20)。

服务器实例磁盘作为近期主工作盘，网盘只存关键备份；重型测试、模型和特征留服务器，本机负责录制和小型结果查看。见[资源说明](docs/server-resources.md)。本次 GitHub 同步不恢复到期训练或更新云端服务。

基于 [CA-VAL-AIM](https://github.com/Pyromesis/CA-VAL-AIM) 的视觉 FPS 智能体训练项目，使用莲华古城（Lotus）真实地图资源。运行独立训练器不需要安装官方 VALORANT。

**当前版本提供第一阶段的环境和学习工具：沿路线移动 → 处理可见敌人 → 必要时换弹 → 继续到达目的地。尚未提供训练成熟、能流畅参战的模型。** 工程验证、学习效果和实时性能分别报告，见[验证记录](docs/validation.md)。

**开发交接：先看[当前状态](docs/worklog/STATUS.md)与[开发/实验工作记录](docs/worklog/README.md)。** 记录每次发现、改动原因、验证结果和下一步，并区分已推送代码、本地待同步修改与云端实验的最后观测。新增工作按[模板](docs/worklog/TEMPLATE.md)留记录；GitHub 只展示已推送的版本，不实时镜像本机或训练日志。

**近期优先级（12-01 更新）：** 先做好正常视角下的起步、转向、发现可见敌人后瞄准开火、击杀后停火并继续到终点；刻意以60°仰视开局的恢复专项后移。正常上下瞄准与视角稳定检查继续保留，主任务发生的朝天/朝地失败仍需记录；既有课程与历史成绩保留，见[范围调整记录](docs/worklog/2026-12-01.md#wl-20261201-18)。

**已实现主线：[连续视觉策略 BC](docs/sequence-policy.md)。** 空间 EfficientNet＋单层 ConvLSTM、连续轨迹与自回归动作头；比较 ImageNet 初始化与 CS:GO 视觉/记忆迁移，首轮不使用 PPO。源模型转换和有界实验已执行，最新效果与失败见[夜间交接](docs/worklog/2026-12-02-sequence-cycle-handoff.md)。[完整 CS:GO 动作头方案](output/doc/technical-design.md)的G0/G1及G2录制工程已在隔离工作区实现，G3学习待做，不能与当前时序BC学习器混为一谈。[短试录说明](docs/sequence-recording.md)继续保留。

**已实现：** [真实失败状态接管与小步 BC](docs/failure-takeover.md)。Windows 按完整动作前缀重放、验真、暂停后真人接管；自动前缀只作为画面历史。[22 道真实失败纠错题](docs/takeover-batch-20261201.md)及真人纠正已通过[数据审核](docs/worklog/2026-12-01.md#wl-20261201-14)。用户后续授权的 **51 条旧示范＋22 条纠正、128 更新 BC** 已完成，用时约 16 分钟；三模型开发比较已完成：同组 64 局原模型 43、BC64 为 36、BC128 为 43；局部接敌改善伴随旧课程和继续移动退步，两个候选均未采用，见 [WL15 完整结果](docs/worklog/2026-12-01.md#wl-20261201-15)。接管实现已发布，原 65k 模型保留作历史基线；候选未获采用。

工作记录同时提供在 `main` 与 `windows-recorder`。两者源码版本不同；本轮 `windows-recorder` 发布实现，`main` 仅共享工作记录与相关文档。当前 Windows 本机录制与新训练工具位于 `windows-recorder`，历史实验记录中的“已发布”需结合其明确列出的分支和提交阅读。

**0.4 开发分支 `windows-recorder`：Windows 本机选关、原生窗口录制，Linux 云端训练。** 引擎与地图锁定 CA-VAL-AIM v2.15.0；网络只在交换纠错题和完成的示范时使用，不参与本机游戏控制。双击 `start_windows.cmd` 打开中文入口；两端通过 GitHub Release 附件交换数据，导入时校验与去重。详见 [Windows 本机采集指南](docs/windows-capture.md)。需要本机能运行游戏，尚不承诺所有低配电脑的帧率与鼠标手感。

原浏览器示范台和云端实时试玩继续保留，见[云端指南](docs/cloud-workflow.md)与[中文选关实时试玩](docs/desktop-trial.md)。云端试玩不录制训练数据。下载 Windows 分支不会自动更新现有云端服务，也不会把旧 v2.11 示范/权重混入新训练。

## 第一阶段现在能做什么

| 能力 | 当前实现 |
| --- | --- |
| 正式任务 | Lotus A Root 到 A 入口的一段约 20 米路线；多个无可见标记的路线检查点；固定 Vandal |
| 交战 | 复用上游 Bot 的模型、命中、伤害、遮挡与回击；固定位置的弱对手；混入无敌人回合 |
| 完成判定 | 当前课程到达终点并击杀本回合生成的敌人；中途点只作引导，击杀不会单独结束任务 |
| 观察 | 256×144 第一人称 RGB；基础 HP、护盾、弹药及换弹 HUD；最近 4 帧 |
| 操作 | 移动、静步/蹲伏、跳跃、开火、换弹；水平/垂直最小非零视角增量 0.25° |
| 人工数据 | Windows 中文选关与原生采集；动作前 RGB、实际执行动作、场景/种子与诊断；成功确认、卡顿淘汰与重放 |
| 数据交换 | GitHub Release 题包/示范附件；哈希校验、版本检查、去重、训练/验证隔离；不将录像写进 Git 历史 |
| 云端运行 | 无桌面 NVIDIA Xorg 启动、OpenGL 与实际引擎设备检查；SSH 隧道连接浏览器 |
| 学习 | BC、PPO 与训练示范复习；单课程/混合课程等预算对照；检查点恢复和结果汇总 |
| 纠错 | 只从训练分区生成去重题目；开发/验证/最终验收不转为训练示范；旧开发题只读保留 |
| 诊断 | 可选事件关键帧、动作概率、击杀后恢复移动时间线和离线中文检查页 |
| 时钟 | 训练使用精确步进；独立实时评估让世界在推理期间继续运行，报告超时、丢时与按键释放 |

旧策略只读取画面；新时序策略额外读取人类同样知道的固定目的地ID与上一实际执行动作，并在回合内保留循环记忆。坐标、敌人数量、路线进度等后台字段只用于评分、诊断与测试，不进入学习模型。尚未验证多路线目标导航或战术能力。

`configs/lotus_navigation.json` 中约 4 米的青色立柱任务继续保留为环境自检。**`smoke` 默认用它；`train`、`record`、`bc-train`、`evaluate` 默认用正式移动交战配置。** 旧版导航模型不能直接加载到新动作协议。

## 推荐使用顺序

1. 在云端准备地图和引擎，核验 GPU 图形渲染，完成自检、机制检查。
2. 在 Windows 本机试采少量路线/射击示范，检查手感、画面/动作对齐与重放，再上传附件。
3. Linux 导入示范并训练 BC，独立评估整段任务；Windows 只承担本机游戏与录制，不训练模型。
4. 新主线先比较纯时序BC和两种初始化；失败队列保留，短试录通过后才扩充数据。本轮不启动PPO。
5. 在实际目标硬件上做实时评估，随后扩展跟队、守点和爆破回合。

详细操作见[第一阶段使用手册](docs/stage1-guide.md)。

## Windows 本机录制

安装 Python 3.10–3.13 和 Git 后，克隆 `windows-recorder` 分支，双击根目录的 `start_windows.cmd`。首次自动准备项目内的 Godot、.NET、地图和 Python 依赖，无需安装官方游戏或 CUDA。

中文窗口中选择课程 → “开始本机录制” → 游戏内按 Enter。完成后 Enter 确认保存，Esc 放弃返回。“下载云端纠错题”和“上传成功示范”需要 GitHub CLI 已登录。完整的服务器发题、Windows 录制、Linux 收取与训练命令见 [跨平台工作流](docs/windows-capture.md)。

当前课程共用 A Root → A 入口训练区这条路线，新增“补录 · 近距有敌”和“补录 · 近距无人”从中段开始；“变化编号”微调初始条件，不是关卡号。游戏旁边的独立路线示意窗口提供方向、位置和绿色终点，不进入训练 RGB。新课程不要求逐个踩中中途检查点，射击课程仍需处理目标。

**录之前先读[真人示范录制操作规范](docs/recording-operation-standard.md)**：七门课的动作顺序、完成条件、保留／重录标准及上传步骤均已列明。本批“停稳射击”要求先实际移动再停稳射击；“近距有敌”开局出现目标可以直接处理，不强制先按 W。

此前 12 条补录已完成上传并用于实验，目前不要求再次整批录制。后续只按训练分区生成的具体纠错题补录；[12 条清单](docs/next-capture-batch.md)、[首批安排](docs/first-batch-training.md)和[第二批说明](docs/targeted-demonstrations.md)保留作历史参考。

**下一轮工程与实验流程见[混合课程与失败诊断](docs/mixed-training-workflow.md)**：同一父模型比较单课程与四类混合课程，自动保存、评估和汇总；失败后保留证据，有绝对截止时间与次数上限。是否改善游戏能力必须看实际评估，工具完成不等于第一阶段达标。

当前的逐示范诊断、16k/32k/64k 检查点评估与固定截止交接见[有界训练流程](docs/bounded-training-cycle.md)。普通服务器脚本运行不代表 AI 定时检查已开启。

**换电脑录制请使用 `windows-recorder` 分支**，按[另一台电脑更新步骤](docs/windows-capture.md#另一台电脑更新本次补录版本)准备，再运行 `start_windows.cmd`。已有模型在射击和后续移动上仍不稳定，尚未达到第一阶段目标，补录关卡可用不等于模型学会游戏；见[实测结果](docs/bc-learning-repair.md)。

## Ubuntu 服务器准备

首次试玩推荐[一键启动](docs/one-click.md)。克隆完整仓库后，在 Ubuntu 云服务器中执行：

```bash
bash scripts/start_cloud.sh
```

它完成依赖安装、地图校验、引擎构建、GPU 显示、自检和网页启动，随后打印朋友电脑所需的 SSH 隧道命令与登录方式。以后重启使用同一条命令；不会自动开始长训练。以下保留分步安装方式。

目标为 Ubuntu 22.04/24.04 x86_64 + NVIDIA。仓库包含约 74 MB 的 Lotus 地图包，无需 Git LFS；地图归属见[资源说明](assets/NOTICE.md)。

当前训练平台已确定为矩池云，先按[矩池云首次启动与验收](docs/matpool.md)确认镜像、网盘挂载和 GPU 图形能力。标准 Linux 镜像通常运行在容器中；能使用 CUDA 尚不能证明能渲染游戏，具体实例仍待实机检查。

```bash
git clone -b windows-recorder https://github.com/wly-lizhong/valorant-agent-lab.git
cd valorant-agent-lab
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
python scripts/assets.py install --archive assets/lotus-assets.zip \
  --sha256 479c756ee440f91dbaad8f9da649c7f671a0b3271605d33159d96971706d0727
python scripts/bootstrap.py --maps-dir assets/maps-data-v2.15.0 --skip-build
bash scripts/setup_cloud.sh
```

接着按[云端指南第 3 节](docs/cloud-workflow.md#3-启动-gpu-图形会话)准备 GPU 显示，运行 `bash scripts/run_cloud.sh smoke`。启动器会检查真实渲染设备；普通账号可用 sudo 单独启动显示服务。

按[服务器说明](docs/server.md)安装 PyTorch 2.8.0 的 CPU/CUDA 版本，再安装训练依赖：

```bash
pip install -r requirements-train.txt
bash scripts/run_linux.sh doctor
```

无桌面服务器可以训练。**离线 BC 只读取示范数据，无需启动游戏；PPO 和游戏评估仍需渲染进程。** `run_linux.sh` 在没有 `DISPLAY` 时使用 Xvfb + 软件渲染，这是兼容回退，不代表已启用 NVIDIA 图形加速。不要用 Godot `--headless` 生成视觉观察。

## 浏览器录制与云端学习

GPU 显示通过检查后，在云端启动：

```bash
bash scripts/run_cloud.sh web --queue runs/corrections
```

本地建立 SSH 隧道后打开 `http://127.0.0.1:8765`，输入云端 `runs/web/access-token` 文件中的口令。选择课程或纠错题，点击“加载场景”→“开始操作并录制”，成功后确认提交。切走窗口、断线或超时会停止并排除本段。完整命令见[连接与操作步骤](docs/cloud-workflow.md#4-浏览器连接先使用-ssh-隧道)。

可选桌面录制器供已有显示器和图形环境的机器使用：

```bash
pip install -e '.[collect]'
valorant-lab record --episodes 5 --split train
valorant-lab record --episodes 2 --split validation
```

窗口内按 Space 开始；WASD 移动、鼠标瞄准、左键开火、R 换弹、Shift 静步、Ctrl 蹲、Space 跳跃。回合成功后按 S 确认保存，R 重试；Esc 放弃当前示范。失败、失焦或未完成的记录不会自动成为正确示范。

云端录制的数据可直接交给学习器；Windows 本机示范先用 `python -m valorant_lab.exchange pull --kind demos --directory runs/demonstrations` 导入，再执行：

```bash
valorant-lab bc-train --data runs/demonstrations --device cuda
bash scripts/run_cloud.sh evaluate --model runs/bc/best.zip \
  --split dev --output runs/bc-evaluation
bash scripts/run_cloud.sh evaluate --model runs/bc/best.zip \
  --split train --queue runs/corrections --output runs/bc-training-diagnostics
valorant-lab queue --queue runs/corrections
```

示范数量仅是命令示例，不是达到能力目标所需的数据量承诺。首批先确认采集和学习有效，再扩大规模。CPU 训练将 `--device cuda` 改为 `--device cpu`。

## 强化学习与实时评估

```bash
bash scripts/run_cloud.sh train --device cuda --init-bc runs/bc/best.zip
bash scripts/run_cloud.sh train --device cuda \
  --resume runs/ppo-movement-combat/latest.zip --steps 100000
bash scripts/run_cloud.sh evaluate --model runs/ppo-movement-combat/latest.zip \
  --split test --realtime --output runs/realtime-test
```

PPO 默认每 25,000 步做 3 个开发回合评估，不生成可训练的纠错题；评估会暂时占用训练时间和一个额外渲染进程。可用 `--eval-every` 调整，设为 0 关闭。需要发题时另跑 `evaluate --split train --queue ...`。train、validation、dev、test 四个种子分区均受录制、导入和训练加载校验。

`--steps` 为追加采样步数，PPO 会按完整 rollout 向上取整。保存模型旁边的同名 `.json`，其中包含动作语义、观察、任务和来源信息；迁移服务器时需要与 `.zip` 一起复制。低离线损失不等于游戏通过，步进模式成功也不等于实时通过。

## 后续计划与研究

| 阶段 | 目标 | 状态 |
| --- | --- | --- |
| 1A 基础移动交战 | 走路线、观察、停稳射击、换弹、恢复行进 | 环境、采集、训练与评估工具已接入；真人数据及模型能力验收待进行 |
| 1B 跟队与守点 | 可见队友跟随、跟丢恢复、固定岗位守点 | 待实现 |
| 1C 基础爆破回合 | 携包、安装、守包、回防、拆除、简化多人回合 | 待实现 |

浏览器步进示范台已实现，原速视频串流与实际云端手感仍需后续验证。任意时刻场景快照、声音输入、图像目标导航、长期记忆、技能和外接键鼠仍未实现。完整官方客户端机制校准、模型量化和低配部署优化继续按后续阶段推进。

- [Windows 本机采集与数据交换](docs/windows-capture.md)：原生选关、人工做题、GitHub 附件、Linux 导入、版本边界。
- [第一阶段使用手册](docs/stage1-guide.md)：课程、录制、重放、BC/PPO、纠错、原速验收。
- [云端工作流](docs/cloud-workflow.md)：低配开发端、无桌面 Linux、GPU 渲染与远程人工入口的分工及缺口。
- [矩池云操作指南](docs/matpool.md)：持久化目录、实例图形验收、带平台端口的 SSH 隧道和换机恢复。
- [服务器资源与本机空间](docs/server-resources.md)：重型测试入口、2 GiB中转预算、小型回传及持久归档边界。
- [目标、状态与路线图](docs/research/project-status-and-roadmap.md)：工作包、能力门槛与后续安排。
- [人工纠错与训练路线](docs/research/human-correction-plan.md)：DAgger/DART、规则协作、云端分工、选型理由。
- [CS:GO 与具身智能参考](docs/research/reference-projects.md)、[系统设计](docs/research/system-design.md)、[数据与评估规范](docs/research/data-training-evaluation.md)、[决策记录](docs/research/decisions.md)。
- [教学手册](docs/research/beginner-guide.md)、[来源及评论台账](docs/research/teaching-source-ledger.md)、[训练任务卡](docs/research/training-task-cards.md)。

## 开发与验证

修改前阅读[仓库协作约定](AGENTS.md)。代码、训练配方、数据筛选或结论变化时，同时补充[工作记录](docs/worklog/README.md)，在提交说明中引用记录 ID；只有明确要求同步时才推送。

下面的完整测试在服务器执行，先按[资源说明](docs/server-resources.md)配置四个目录；Windows本机只做录制与指定轻量检查。不要在本机直接运行会生成大量模型检查点的完整pytest。

```bash
pip install -e '.[test,web]'
python scripts/resource_run.py --server --pytest --expected-peak-mib 16000 --timeout 1800 -- python -m pytest -q
python scripts/bootstrap.py
bash scripts/run_linux.sh smoke
```

地图机制的完整集成检查使用 `scripts/validate_stage1.py`，见[验证记录](docs/validation.md)。其中的测试控制器读取坐标来检查环境，数据明确标为 `script_test`，普通 BC 命令会拒绝将它冒充真人示范。

源码在 `engine/overlay/` 与 `src/valorant_lab/`；上游版本由 `dependencies.lock.json` 固定。`external/`、`.tools/`、本机配置、示范、日志和权重不提交 Git。GitHub Actions 模板在 `ci/checks.yml`，尚未启用；功能验证结果以实际记录为准。


### 本地新增实验入口：完整源策略 G0/G1

[完整源策略运行与证据](docs/full-source-g0g1.md)记录独立52输出、23×15源分类、平均16Hz执行器、受控距离诊断与工程门。此入口不替换既有Windows录制格式，当前验证状态以[WL21](docs/worklog/2026-12-02.md#wl-20261202-21)为准；本批零学习更新，不能视为模型能力已达标。


**WL27连续动作表示（隔离工作区，未发布）：** [本批结果](docs/worklog/2026-12-02-source-plan-report.md)记录微调转角与逐tick按键的真实改善及实时漏期失败；[新录制说明](docs/source-plan-recording.md)和[有界学习入口](docs/source-plan-learning.md)已准备。根工作区源码没有被整支覆盖，不能仅有文档就视为已安装新入口；真实学习0次，正式批量录制与能力比较待工程门和试录验收。
