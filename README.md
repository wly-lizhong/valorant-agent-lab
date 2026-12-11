**2026-12-11 莲华古城全图 `2,012 m²` 纯学习分层导航与防蹭角/隔薄墙外摆升级（`v22` / R132，`156/160 = 97.5%`）：** [2026-12-11发布记录](docs/worklog/2026-12-11.md#wl-20261211-p01) · [v22研发与160局闭环记录](docs/worklog/2026-12-10.md#wl-20261210-e05) · [当前状态](docs/worklog/STATUS.md) · [v22证据JSON](docs/worklog/evidence/navigation-20261210/r132-full-lotus-thinwall-corner-peeloff-v22.json) · [导航独立研发分支 `wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)（[固定提交快照 `efd395e`](https://github.com/wly-lizhong/valorant-agent-lab/tree/efd395e0b55573e6e114f180c317f0523cacc28c)）。

在完全不消费外部 A\* 路点、不输入最短路距离场、零规则救援的模型独立口径下，将纯学习连续目标导航从 A 走廊单区扩展至莲华古城全图单层连通可站立区域（**`2,012.1 m²`**），通过 `79,676` 格贴墙自定位识别掩码、`160×160` 三尺度局部峰值子目标网络 `GlobalTopologicalSubgoalNetV2`（`1.5m` 外摆点中位误差 `0.179m`，直线通视门控准确率 `100.0%`）与贴角退步横移脱困训练，根治原地左右摆头、贴墙失明、短欧氏跨薄墙短路与双侧对称穿箱平均；7 套三维实机闭环面板总计 **`156 / 160`（97.5%，0 假到达）**，其中薄墙贴角专项 `thinwall_corner_eval24` **23/24（95.8%）**、全图跨区留出 `full_lotus_eval32` **31/32（96.9%）**、`old-train16` **16/16**、`in_corridor_random20` **20/20**、`repro_crosswall4` **4/4**（`new-train48` 为 `47/48`）。本主分支仅同步项目主页动态展示、共享工作记录与小型证据，保留本分支原有代码与默认规则 A 入口不变；新版纯学习导航源码与交互预览脚本位于 [`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/efd395e0b55573e6e114f180c317f0523cacc28c)。

**实机 20.0 FPS（50ms 逐拍锁步无抽帧）一镜到底闭环演示：**

![隔垂直薄横墙与掩体方箱防蹭角连续4段动态绕行](docs/worklog/evidence/navigation-20261211/lotus-v22-thinwall-corner-detour.webp)

*▲ 演示 1（一镜到底连续 4 次在线换目标）：① A 后包点隔垂直薄横墙自动向东侧翼绕口 → ② 动态换令贴近 A 包点默认掩体方箱 → ③ 隔方箱换令自动向南拉开 `1.5m` 外摆弧线防蹭角绕箱 → ④ 跨厚墙绕北侧门口直入 A 树屋停稳。*

![莲华古城全图2012m²跨多房间连续导航与半路动态换令](docs/worklog/evidence/navigation-20261211/lotus-v22-full-map-traverse.webp)

*▲ 演示 2（全图 `2,012 m²` 跨区长距离连续导航 + 半路动态改令）：从 B 主道出发穿过出生南走廊与连接区，在接近 A 根部途中实时改令 `[rev=2]` 转赴 A 包点，三尺度子目标即时重算并无停顿穿过 A 入口精准停稳（终距 `0.23m`）。*

---

**2026-12-10 纯学习连续目标导航锁步全分级门通关与阶段总结（R130 / `v20-v17`，`gate_passed = True`）：** [R01–R130阶段总结与八条核心经验](docs/research/navigation-direct-goal-r130-summary-20261210.md) · [2026-12-10工作记录](docs/worklog/2026-12-10.md) · [当前状态](docs/worklog/STATUS.md) · [通关证据JSON](docs/worklog/evidence/navigation-20261210/r130-stat-turn-head0-straight-cruise-antiphase-gate-v20-v17.json) · [导航独立研发分支 `wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)（[固定提交快照 `e86b180`](https://github.com/wly-lizhong/valorant-agent-lab/tree/e86b180651410187a5018008e6a6861c86c3d989)）。

纯学习导航模型 `R130` 在完全不消费外部 A\* 路点或规则救援的模型独立口径下，达成 7 组机制探针全满分、`old-train` **16/16**（`0.75s`、`321.5°`）、`new-train` **48/48**（保 R54 `42/42`、`1.50s`）、独立留出 `dev` **15/16**（保 `e40` `13/13`、`0.80s`、`308.0°`、0 假到达 / 0 规则介入）。本次在主分支仅同步共享工作记录、阶段总结与小型证据 JSON，保留本分支原有代码与运行说明不变；新版纯学习导航完整源码、脚本与 42 项单测位于独立分支 [`wly_navigation_direct_goal_20261210`](https://github.com/wly-lizhong/valorant-agent-lab/tree/wly_navigation_direct_goal_20261210)。下方旧进展按各自日期阅读。

**2026-12-07 日志与分析更新：** [工作记录](docs/worklog/2026-12-07.md) · [当前状态](docs/worklog/STATUS.md) · [导航方案与首批结果](docs/research/navigation-20261206/README.md) · [独立复核](docs/research/navigation-batch-review-20261207.md) · [Windows工程结果](docs/research/navigation-windows-engineering-20261207.md)。

本次只同步文档、小型证据和3份短回放，保留本分支原有代码。新版导航源码/启动器/依赖及模型未随本次发布；文中的“本机可试玩”指维护者已有环境。Windows兼容3/3为慢放，真实实时仍未通过；规则A与冻结B+公共恢复的成绩分别记录，B未晋升。下方旧进展按各自日期阅读。

**2026-12-06历史资产已归档：** [25份权重、源码快照与数据清单](docs/artifacts/2026-12-06-model-archive.md) · [当前状态](docs/worklog/STATUS.md)。为更换训练目标/框架保留可复用材料；无新训练、无模型晋升、无默认部署变更。以下为此前路线的历史记录。

# VALORANT Agent Lab

**当前进展（2026-12-06）：** [这几天的成果、失败与下一步](docs/worklog/2026-12-01-to-2026-12-05-summary.md) · [最后核查状态](docs/worklog/STATUS.md)。N01–N03已合格并学习，无需重录；目前无训练，等待本机N04一条。最新K仅有局部改善，未晋升；第一阶段尚未完成。

本次同步文档和小型证据，保留两分支各自源码。最新训练/实时改动、上传修复源码及N04入口/题包没有一并发布；N04仅可在已准备好的维护者本机使用。后续历史快照中的“当前”“运行中”“未收到”按日期理解。

**当前录制任务（2026-12-05）：只补N01一条。** 代码和固定题包已发布在[windows-recorder固定提交](https://github.com/wly-lizhong/valorant-agent-lab/tree/def8a8b81e84b6b13f3e26940138939b41b9e3e5)，入口 `start_navigation_correction.cmd`。[操作说明](docs/navigation-stall-correction.md) · [另一台电脑AI安装提示词](docs/n01-windows-ai-setup-prompt.md) · [最新记录](docs/worklog/STATUS.md)。

本main分支仅共享工作记录和文档，保留原有源码；不要从main启动N01。已有合格题不用重录；本次未开始新训练，也没有新模型效果结论。下方内容为历史发布快照。

**2026-12-02 新版录制已具备发布条件（WL29）：** 最新连续操作录制与工程实现位于[windows-recorder的固定提交](https://github.com/wly-lizhong/valorant-agent-lab/tree/4453df35ea0acad2fc149523fddc5c53bdadcda1)。本main分支只共享工作记录、研究和使用文档，保留原有运行代码。其他Windows电脑请拉取windows-recorder后双击`start_source_plan_recording.cmd`。

本批为8条训练＋4条独立验证：走转、左/右近距瞄准、行走接敌后继续到终点。旧六条QA无需重录；实时模型执行门仍有未通过项，第一阶段尚未完成。本次发布不启动训练或更新服务器。

## 最新记录与使用入口

- [新电脑安装、逐题操作与跨电脑续录](docs/source-plan-recording.md)、[当前状态](docs/worklog/STATUS.md)、[本次记录WL29](docs/worklog/2026-12-02.md#wl-20261202-29)。
- [连续动作表示与执行](docs/source-plan-v2.md)、[WL27结果与限制](docs/worklog/2026-12-02-source-plan-report.md)、[待执行有界学习](docs/source-plan-learning.md)。
- [工作记录索引](docs/worklog/README.md)、[完整源策略方案](output/doc/technical-design.md)、[资源分工](docs/server-resources.md)。

下文保留本分支原有环境说明；新实现和最近实验以以上入口及其明确源码身份为准。

基于 [CA-VAL-AIM](https://github.com/Pyromesis/CA-VAL-AIM) 的视觉 FPS 智能体训练项目，使用莲华古城（Lotus）真实地图资源。运行独立训练器不需要安装官方 VALORANT。

**当前版本提供第一阶段的环境和学习工具：沿路线移动 → 处理可见敌人 → 必要时换弹 → 继续到达目的地。尚未提供训练成熟、能流畅参战的模型。** 工程验证、学习效果和实时性能分别报告，见[验证记录](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/validation.md)。

**开发交接：先看[当前状态](docs/worklog/STATUS.md)与[开发/实验工作记录](docs/worklog/README.md)。** 记录每次发现、改动原因、验证结果和下一步，并区分已推送代码、本地待同步修改与云端实验的最后观测。新增工作按[模板](docs/worklog/TEMPLATE.md)留记录；GitHub 只展示已推送的版本，不实时镜像本机或训练日志。

当前学习诊断、固定时限和检查点曲线见[有界训练流程](docs/bounded-training-cycle.md)。新增运行工具在 `windows-recorder`，本分支只同步说明与工作记录。

工作记录同时提供在 `main` 与 `windows-recorder`。两者源码版本不同；本轮文档同步不改变运行代码。当前 Windows 本机录制与新训练工具位于 `windows-recorder`，历史实验记录中的“已发布”需结合其明确列出的分支和提交阅读。

**0.3 版提供中文浏览器示范台，并新增独立的中文选关实时试玩入口。** 本地低配、无 GPU 电脑用于写代码、SSH 和浏览器操作；地图渲染、示范保存、训练与评估放在无桌面 Linux 云端。示范台使用逐帧确认的 PNG 通道；实时试玩使用连续运行的游戏、VNC 画面与独立相对鼠标输入，目前不录制训练数据。云端 V100 已验证实际渲染、中文选关直达 Lotus、转向、开枪与返回选关；这不代表已验证长期低延迟或训练效果。见[示范采集指南](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/cloud-workflow.md)与[中文选关实时试玩](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/desktop-trial.md)。

## 第一阶段现在能做什么

| 能力 | 当前实现 |
| --- | --- |
| 正式任务 | Lotus A Root 到 A 入口的一段约 20 米路线；多个无可见标记的路线检查点；固定 Vandal |
| 交战 | 复用上游 Bot 的模型、命中、伤害、遮挡与回击；固定位置的弱对手；混入无敌人回合 |
| 完成判定 | 经过路线检查点、击杀本回合生成的敌人，并回到/到达终点；击杀不会单独结束任务 |
| 观察 | 256×144 第一人称 RGB；基础 HP、护盾、弹药及换弹 HUD；最近 4 帧 |
| 操作 | 移动、静步/蹲伏、跳跃、开火、换弹；水平/垂直最小非零视角增量 0.25° |
| 人工数据 | 中文浏览器示范台与可选本地窗口；画面/动作绑定、场景/种子、时间和诊断记录；确认保存与重放 |
| 云端运行 | 无桌面 NVIDIA Xorg 启动、OpenGL 与实际引擎设备检查；SSH 隧道连接浏览器 |
| 学习 | 离线行为克隆（BC）；BC 权重初始化 PPO；PPO 存档与恢复；模型与数据的控制契约检查 |
| 纠错 | 开发评估自动生成去重题目；按原种子从回合起点重做；示范通过与模型复测通过分别记录 |
| 时钟 | 训练使用精确步进；独立实时评估让世界在推理期间继续运行，报告超时、丢时与按键释放 |

策略只读取画面。坐标、敌人数量、路线进度等后台字段只用于评分、诊断与测试，不进入学习模型。首版任务固定，模型尚未接入图像目标导航、长期路线记忆或战术状态机。

`configs/lotus_navigation.json` 中约 4 米的青色立柱任务继续保留为环境自检。**`smoke` 默认用它；`train`、`record`、`bc-train`、`evaluate` 默认用正式移动交战配置。** 旧版导航模型不能直接加载到新动作协议。

## 推荐使用顺序

1. 在云端准备地图和引擎，核验 GPU 图形渲染，完成自检、机制检查。
2. 通过浏览器示范台试采少量路线/射击示范，检查手感、画面/动作对齐与重放。
3. 在云端训练 BC，独立评估整段任务；本地电脑不承担训练器渲染或模型训练。
4. 按失败队列补课，混合正常示范重新训练；再比较 PPO 微调收益。
5. 在实际目标硬件上做实时评估，随后扩展跟队、守点和爆破回合。

详细操作见[第一阶段使用手册](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/stage1-guide.md)。

## Ubuntu 服务器准备

首次试玩推荐[一键启动](docs/one-click.md)。克隆完整仓库后，在 Ubuntu 云服务器中执行：

```bash
bash scripts/start_cloud.sh
```

它完成依赖安装、地图校验、引擎构建、GPU 显示、自检和网页启动，随后打印朋友电脑所需的 SSH 隧道命令与登录方式。以后重启使用同一条命令；不会自动开始长训练。以下保留分步安装方式。

目标为 Ubuntu 22.04/24.04 x86_64 + NVIDIA。仓库包含约 74 MB 的 Lotus 地图包，无需 Git LFS；地图归属见[资源说明](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/assets/NOTICE.md)。

当前训练平台已确定为矩池云，先按[矩池云首次启动与验收](docs/matpool.md)确认镜像、网盘挂载和 GPU 图形能力。标准 Linux 镜像通常运行在容器中；能使用 CUDA 尚不能证明能渲染游戏，具体实例仍待实机检查。

```bash
git clone https://github.com/wly-lizhong/valorant-agent-lab.git
cd valorant-agent-lab
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
python scripts/assets.py install --archive assets/lotus-assets.zip \
  --sha256 309ae815598e3180e626eac0fbb693555abce65740e877fb3e40e0530d3746a2
python scripts/bootstrap.py --maps-dir assets/maps-data --skip-build
bash scripts/setup_cloud.sh
```

接着按[云端指南第 3 节](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/cloud-workflow.md#3-启动-gpu-图形会话)准备 GPU 显示，运行 `bash scripts/run_cloud.sh smoke`。启动器会检查真实渲染设备；普通账号可用 sudo 单独启动显示服务。

按[服务器说明](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/server.md)安装 PyTorch 2.8.0 的 CPU/CUDA 版本，再安装训练依赖：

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

本地建立 SSH 隧道后打开 `http://127.0.0.1:8765`，输入云端 `runs/web/access-token` 文件中的口令。选择课程或纠错题，点击“加载场景”→“开始操作并录制”，成功后确认提交。切走窗口、断线或超时会停止并排除本段。完整命令见[连接与操作步骤](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/cloud-workflow.md#4-浏览器连接先使用-ssh-隧道)。

可选桌面录制器供已有显示器和图形环境的机器使用：

```bash
pip install -e '.[collect]'
valorant-lab record --episodes 5 --split train
valorant-lab record --episodes 2 --split validation
```

窗口内按 Space 开始；WASD 移动、鼠标瞄准、左键开火、R 换弹、Shift 静步、Ctrl 蹲、Space 跳跃。回合成功后按 S 确认保存，R 重试；Esc 放弃当前示范。失败、失焦或未完成的记录不会自动成为正确示范。

云端录制的数据可直接交给学习器；若在另一台合适机器采集，需复制整个 `runs/demonstrations/` 到训练实例，再执行：

```bash
valorant-lab bc-train --data runs/demonstrations --device cuda
bash scripts/run_cloud.sh evaluate --model runs/bc/best.zip \
  --queue runs/corrections --output runs/bc-evaluation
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

PPO 默认每 25,000 步做 3 个开发回合评估，并把代表性失败放入本次训练目录的 `corrections/`；评估会暂时占用训练时间和一个额外渲染进程。可用 `--eval-every` 调整，设为 0 关闭。正式测试集不生成纠错题。

`--steps` 为追加采样步数，PPO 会按完整 rollout 向上取整。保存模型旁边的同名 `.json`，其中包含动作语义、观察、任务和来源信息；迁移服务器时需要与 `.zip` 一起复制。低离线损失不等于游戏通过，步进模式成功也不等于实时通过。

## 后续计划与研究

| 阶段 | 目标 | 状态 |
| --- | --- | --- |
| 1A 基础移动交战 | 走路线、观察、停稳射击、换弹、恢复行进 | 环境、采集、训练与评估工具已接入；真人数据及模型能力验收待进行 |
| 1B 跟队与守点 | 可见队友跟随、跟丢恢复、固定岗位守点 | 待实现 |
| 1C 基础爆破回合 | 携包、安装、守包、回防、拆除、简化多人回合 | 待实现 |

浏览器步进示范台已实现，原速视频串流与实际云端手感仍需后续验证。任意时刻场景快照、声音输入、图像目标导航、长期记忆、技能和外接键鼠仍未实现。完整官方客户端机制校准、模型量化和低配部署优化继续按后续阶段推进。

- [第一阶段使用手册](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/stage1-guide.md)：课程、录制、重放、BC/PPO、纠错、原速验收。
- [云端工作流](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/cloud-workflow.md)：低配开发端、无桌面 Linux、GPU 渲染与远程人工入口的分工及缺口。
- [矩池云操作指南](docs/matpool.md)：持久化目录、实例图形验收、带平台端口的 SSH 隧道和换机恢复。
- [目标、状态与路线图](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/research/project-status-and-roadmap.md)：工作包、能力门槛与后续安排。
- [人工纠错与训练路线](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/research/human-correction-plan.md)：DAgger/DART、规则协作、云端分工、选型理由。
- [CS:GO 与具身智能参考](docs/research/reference-projects.md)、[系统设计](docs/research/system-design.md)、[数据与评估规范](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/research/data-training-evaluation.md)、[决策记录](docs/research/decisions.md)。
- [教学手册](docs/research/beginner-guide.md)、[来源及评论台账](docs/research/teaching-source-ledger.md)、[训练任务卡](docs/research/training-task-cards.md)。

## 开发与验证

修改前阅读[仓库协作约定](AGENTS.md)。代码、训练配方、数据筛选或结论变化时，同时补充[工作记录](docs/worklog/README.md)，在提交说明中引用记录 ID；只有明确要求同步时才推送。

```bash
pip install -e '.[test,web]'
python -m pytest -q
python scripts/bootstrap.py
bash scripts/run_linux.sh smoke
```

地图机制的完整集成检查使用 `scripts/validate_stage1.py`，见[验证记录](https://github.com/wly-lizhong/valorant-agent-lab/blob/c3967b23e35ac5d598328a7c1bd03fe7a9887ab1/docs/validation.md)。其中的测试控制器读取坐标来检查环境，数据明确标为 `script_test`，普通 BC 命令会拒绝将它冒充真人示范。

源码在 `engine/overlay/` 与 `src/valorant_lab/`；上游版本由 `dependencies.lock.json` 固定。`external/`、`.tools/`、本机配置、示范、日志和权重不提交 Git。GitHub Actions 模板在 `ci/checks.yml`，尚未启用；功能验证结果以实际记录为准。
