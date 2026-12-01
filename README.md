# VALORANT Agent Lab

**12-01 当前录制批次已更新：** 使用 `windows-recorder` 分支，双击 `start_recording_batch.cmd` 自动准备/更新本机引擎，录48条训练题；独立验证12条用 `start_recording_validation.cmd`。已包含Enter后约1–2秒画面/鼠标准备修复。换电脑续录见[操作与进度迁移](docs/recording-batch-20261201.md#换电脑继续录制)，本机录像不会随git拉取搬运。

本轮仅发布录制链路和[WL16–22工作记录](docs/worklog/2026-12-01.md#wl-20261201-22)；独立时序学习器实现和新训练命令仍在维护者本地。旧主线说明中的“准备中”是此前快照，最近学习结果见[当前状态](docs/worklog/STATUS.md)。未部署云端或启动训练。

基于 [CA-VAL-AIM](https://github.com/Pyromesis/CA-VAL-AIM) 的视觉 FPS 智能体训练项目，使用莲华古城（Lotus）真实地图资源。运行独立训练器不需要安装官方 VALORANT。

**当前版本提供第一阶段的环境和学习工具：沿路线移动 → 处理可见敌人 → 必要时换弹 → 继续到达目的地。尚未提供训练成熟、能流畅参战的模型。** 工程验证、学习效果和实时性能分别报告，见[验证记录](docs/validation.md)。

**开发交接：先看[当前状态](docs/worklog/STATUS.md)与[开发/实验工作记录](docs/worklog/README.md)。** 记录每次发现、改动原因、验证结果和下一步，并区分已推送代码、本地待同步修改与云端实验的最后观测。新增工作按[模板](docs/worklog/TEMPLATE.md)留记录；GitHub 只展示已推送的版本，不实时镜像本机或训练日志。

**本地新增：** [真实失败状态接管与小步 BC](docs/failure-takeover.md)。Windows 按完整动作前缀重放、验真、暂停后真人接管；自动前缀只作为画面历史。[22 道真实失败纠错题](docs/takeover-batch-20261201.md)及真人纠正已通过[数据审核](docs/worklog/2026-12-01.md#wl-20261201-14)。用户后续授权的 **51 条旧示范＋22 条纠正、128 更新 BC** 已完成，用时约 16 分钟；三模型开发比较已完成：同组 64 局原模型 43、BC64 为 36、BC128 为 43；局部接敌改善伴随旧课程和继续移动退步，两个候选均未采用，见 [WL15 完整结果](docs/worklog/2026-12-01.md#wl-20261201-15)。本仓库快照包含上述实现和结果，保留原 65k 基线，未恢复旧长期训练目标。

工作记录同时提供在 `main` 与 `windows-recorder`。两者源码版本不同；本轮文档同步不改变运行代码。当前 Windows 本机录制与新训练工具位于 `windows-recorder`，历史实验记录中的“已发布”需结合其明确列出的分支和提交阅读。

**0.4 开发分支 `windows-recorder`：Windows 本机选关、原生窗口录制，Linux 云端训练。** 引擎与地图锁定 CA-VAL-AIM v2.15.0；网络只在交换纠错题和完成的示范时使用，不参与本机游戏控制。双击 `start_windows.cmd` 打开中文入口；两端通过 GitHub Release 附件交换数据，导入时校验与去重。详见 [Windows 本机采集指南](docs/windows-capture.md)。需要本机能运行游戏，尚不承诺所有低配电脑的帧率与鼠标手感。

原浏览器示范台和云端实时试玩继续保留，见[云端指南](docs/cloud-workflow.md)与[中文选关实时试玩](docs/desktop-trial.md)。云端试玩不录制训练数据。下载 Windows 分支不会自动更新现有云端服务，也不会把旧 v2.11 示范/权重混入新训练。

## 新主线与调研依据

已选定“预训练空间视觉＋ConvLSTM＋连续示范＋时序BC”，首轮比较CS:GO和ImageNet初始化。参见[重建方案](docs/sequence-policy-rebuild.md)、[选型证据](docs/research/sequence-policy-decision-2026-12-01.md)和[实施提示词](docs/sequence-policy-implementation-prompt.md)。**这些是待验证的设计：本次快照只包含源模型下载准备脚本，尚无完整新策略或新训练成绩。**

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

策略只读取画面。坐标、敌人数量、路线进度等后台字段只用于评分、诊断与测试，不进入学习模型。首版任务固定，模型尚未接入图像目标导航、长期路线记忆或战术状态机。

`configs/lotus_navigation.json` 中约 4 米的青色立柱任务继续保留为环境自检。**`smoke` 默认用它；`train`、`record`、`bc-train`、`evaluate` 默认用正式移动交战配置。** 旧版导航模型不能直接加载到新动作协议。

## 推荐使用顺序

1. 在云端准备地图和引擎，核验 GPU 图形渲染，完成自检、机制检查。
2. 在 Windows 本机试采少量路线/射击示范，检查手感、画面/动作对齐与重放，再上传附件。
3. Linux 导入示范并训练 BC，独立评估整段任务；Windows 只承担本机游戏与录制，不训练模型。
4. 按失败队列补课，混合正常示范重新训练；再比较 PPO 微调收益。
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
- [目标、状态与路线图](docs/research/project-status-and-roadmap.md)：工作包、能力门槛与后续安排。
- [人工纠错与训练路线](docs/research/human-correction-plan.md)：DAgger/DART、规则协作、云端分工、选型理由。
- [CS:GO 与具身智能参考](docs/research/reference-projects.md)、[系统设计](docs/research/system-design.md)、[数据与评估规范](docs/research/data-training-evaluation.md)、[决策记录](docs/research/decisions.md)。
- [教学手册](docs/research/beginner-guide.md)、[来源及评论台账](docs/research/teaching-source-ledger.md)、[训练任务卡](docs/research/training-task-cards.md)。

## 开发与验证

修改前阅读[仓库协作约定](AGENTS.md)。代码、训练配方、数据筛选或结论变化时，同时补充[工作记录](docs/worklog/README.md)，在提交说明中引用记录 ID；只有明确要求同步时才推送。

```bash
pip install -e '.[test,web]'
python -m pytest -q
python scripts/bootstrap.py
bash scripts/run_linux.sh smoke
```

地图机制的完整集成检查使用 `scripts/validate_stage1.py`，见[验证记录](docs/validation.md)。其中的测试控制器读取坐标来检查环境，数据明确标为 `script_test`，普通 BC 命令会拒绝将它冒充真人示范。

源码在 `engine/overlay/` 与 `src/valorant_lab/`；上游版本由 `dependencies.lock.json` 固定。`external/`、`.tools/`、本机配置、示范、日志和权重不提交 Git。GitHub Actions 模板在 `ci/checks.yml`，尚未启用；功能验证结果以实际记录为准。
