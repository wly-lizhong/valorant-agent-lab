# 连续视觉策略：实现与可复现入口

> 发布状态：本页学习器和运行命令已进入 `windows-recorder`；在 `main` 阅读时请使用该实现分支。最新实验和局限见[夜间交接](worklog/2026-12-02-sequence-cycle-handoff.md)。完整源动作头迁移仍是[后续方案](../output/doc/technical-design.md)，尚未实施。

本轮以独立 PyTorch BC 取代旧模型反复小步微调作为新主线；不加入 PPO。旧65k和所有数据、评估规则保留，工程实现见[WL16](worklog/2026-12-01.md#wl-20261201-16)，最近学习结果见[WL17](worklog/2026-12-01.md#wl-20261201-17)。工程通过、训练轨迹拟合、开发集闭环和实时性能是不同验收。

## 近期范围：先完成正常视角的移动与交战

按用户12-01调整，下一轮优先使用已有常规路线、无人及接敌轨迹，解决起步/转向、可见敌人瞄准开火、及时停火、击杀后继续到终点。刻意从大幅仰视/俯视开始的恢复专项暂不作为近期主训练课程或主验收阻塞项，后续单独处理，见[WL18](worklog/2026-12-01.md#wl-20261201-18)。

最新8局中，2局恢复题由场景配置主动设为60°仰视，其余6局俯仰绝对值最大2.13°。这支持调整优先级，只覆盖本次短探针，尚未证明长时间运行也稳定。正常上下瞄准、瞄准修正和视角监测仍保留；若正常开局的自主游玩反复出现大幅朝天/朝地并影响任务，再把对应失败纳入诊断。保持完整动作接口，不用锁死pitch、脚本自动回正或后台信息掩盖模型行为。

所有原始示范和已冻结实验保留。恢复样本继续保持原train/validation来源，不删除、不改标签、不转成未见验收数据；下一份训练选择清单和课程权重需按新范围重新冻结，当前已结束的73条配方不改。主线题中的异常视角、误射和停住照常计入失败。

历史train1/4、dev2/4与原恢复联合判据保持原样，不删掉失败恢复题后改报成绩。新一轮在执行前固定正常视角任务清单，并让基线与候选使用相同题目、相同完成判据；恢复成绩作为单独后续项目列出。此次范围调整没有启动新训练或新增录制任务。

## 网络和数据契约

- 同一空间 EfficientNet-B0 到 `block5c_add`（112×10×18），ConvLSTM256（8×16输出），8维动作接口；目标ID、上一实际执行动作、小型自回归动作头。
- 动作列严格为forward、strafe、movement_mode、yaw、pitch、jump、fire、reload；平移1为A/左、2为D/右。源动作桥接经过逐键核验；早期错列/反向版本仅保留为失败证据，不作参考成绩。
- ImageNet候选采用RGB视觉＋新记忆；CS:GO候选采用BGR视觉＋迁移记忆；新头种子、网络、数据、更新/专家帧预算相同。因此差别不是仅视觉权重。`related=false`保留相同骨干独立头消融，首批不展开多组搜索。
- 原模型推理按精确门/激活转换；新BC首轮不复刻作者训练时0.5的输入/循环dropout，A/B共同使用0，视觉冻结、BN使用已存统计。推理数值相等不代表复制了作者训练配方。解冻视觉和独立头消融入口保留，本轮未作为追加训练候选执行。
- 全视野缩放到150×280，无中心裁剪、无重复归一化。当前新任务保存480×270策略原图，实际显示960×540；敌人/准星辨认、细小目标质量另行查看截图和试录，不因分辨率参数存在便声称足够。
- 完整episode分片、NPY内存映射，一次解压原NPZ。有效帧、专家帧、padding分别处理。智能体前缀按原顺序暖机，不能成为专家动作；首个人工动作使用本机真实动作前图像。块间传状态并detach，回合边界reset。
- 前缀无梯度；只有真人expert suffix有损失。正常停顿保留。旧九档标签不伪装成连续鼠标真值。首版没有时序增强，避免增强伪运动。
- 冻结视觉时可预先批量缓存空间特征；缓存绑定权重、RGB/BGR、几何和派生数据哈希。解冻或改变权重后拒绝旧缓存。解冻路径存在，但不是本轮冻结配方。
- 目标仅固定公共目的地，无后台路线进度、敌人数量/位置、距离或朝向输入。新连续任务的静态中文说明与公开青色立柱对人和模型一致；旧示范曾用教师侧引导，此历史限制保留。

## 原模型核验与转换

作者仓库固定提交 `a663f4ea7b20aebde884fbfa9d189fa8ba841454`，优先 `ak47_sub_55k_drop_d4_dmexpert_28` 与stateful配对。选取公开归档中的JSON/H5，不执行原桌面操控脚本，不加载其pickle。下载器核对Range/ZIP CRC和选中文件SHA；未下载完整归档时不声称验证了整个ZIP哈希。

源TF/Keras2.15.1在独立Python3.10环境；主学习器Torch2.8。原模型96步结构先加载，仅固定输入探针缩短时间维度，逐步stateful输出再核对。按H5真实归一化统计转换。关键差异是input VALID/recurrent SAME、门顺序i/f/c/o、旧hard_sigmoid(0.2x+0.5)、NHWC展平、Keras深度卷积核布局。不能替换成形状相似的torchvision模型。

FP32门槛对中间特征、h、c、原输出比较，atol5e-4、rtol2e-4；ImageNet现代额外Rescaling折入归一化方差并对照原TF特征。未通过时训练入口拒绝迁移权重。源动作代码实际是W/A/S/D，其注释曾错写顺序；鼠标以每单位0.00096弧度、16→20Hz按每秒转角适配，记录九档量化/截断概率。关闭作者反卡住、随机转头等辅助，`assistance_count=0`。完整源策略短测与新头BC结果分别报告。

```bash
python scripts/fetch_csgo_reference.py --output runs/sequence-reference/source
python scripts/probe_csgo_tensorflow.py --reference runs/sequence-reference/source --output runs/sequence-reference/export --imagenet
python scripts/sequence_policy.py parity --reference runs/sequence-reference/export --device cuda
```

第一条使用普通Python；第二条必须用独立TF环境，第三条及后续学习用Torch环境。`pip install -e '.[sequence,test]'` 安装学习器依赖，不需要SB3；NVIDIA Torch安装应选择当前驱动支持的构建，CPU录制环境不受影响。

## 派生数据、训练和评估

每个命令输出使用全新目录。可选selection JSON包含 `episode_ids`数组，选择完整回合；必须先核对原始集内train/validation场次不交叉。接受的纠正必须来自train，自动前缀仍保存为上下文。

```bash
python scripts/sequence_policy.py shards --raw runs/demonstrations-v215 --output runs/sequence-data
python scripts/sequence_policy.py features --dataset runs/sequence-data --reference runs/sequence-reference/export --initialization csgo --output runs/sequence-features-csgo --device cuda
python scripts/sequence_policy.py train --dataset runs/sequence-data --reference runs/sequence-reference/export --features runs/sequence-features-csgo --config configs/sequence_bc_csgo_smoke.json --output runs/sequence-csgo-smoke --device cuda
```

ImageNet组改用对应配置和独立特征/输出目录，数据目录不变。训练配置固定64步TBPTT、最多64更新/4096专家帧/32epoch/1800秒，任一触发即停止；head LR3e-4、memory LR3e-5、clip1、FP32、固定视觉。16更新保存检查点和独立validation统计。实际训练量以 `done.json` 为准；默认数值只是工程短跑配方，不保证收敛。

断点恢复添加 `--resume <本轮 checkpoint-*.pt>`、仍使用本轮输出和完全相同配置。锁防重复；原deadline不延长。检查点保存结构、身份、模型/优化器、随机态、记忆、完整episode位置。异常后先核实旧进程确实退出；不自动清掉存活锁、不无限重启。不覆盖源权重或旧模型。

新训练默认 `deterministic=true`，确定性CUDA/cuDNN及CUBLAS workspace用于同版本同设备的恢复复现；不同平台/驱动不承诺逐位相同。第一次GPU测试发现7.45e-9数值差，按证据修复确定性设置，不用放宽断言掩盖。旧source-v4小比较未开启此新选项，不能倒写其冻结身份。

```bash
python scripts/sequence_policy.py evaluate --backend tf-source --model runs/sequence-reference/source --scenario configs/lotus_shooting.json --output runs/source-short --split train --seed 50 --episodes 1 --max-steps 240
python scripts/sequence_policy.py evaluate --backend sequence --model <checkpoint路径> --scenario configs/lotus_shooting.json --output runs/candidate-dev --split dev --seed 144 --episodes 1 --device cuda
```

Linux引擎评估须先配置已有NVIDIA图形显示环境；无桌面可使用项目的私有Xorg流程，不能只因Torch能看到GPU便假定OpenGL可用。Windows可直接使用本机引擎。源码/二进制/地图身份必须冻结，公共分支HEAD不能代替实际实验身份。

报告含真实shots/hits/kills、完整成功、原恢复联合判据、无敌误射、未击杀目标、卡住窗口、无操作、击杀后位移延迟、动作分布、推理p95、实际观察间隔。`missed_targets`只是未击杀目标数，未证明敌人可见却漏射；查看失败帧。限步短测中途停止计失败/预算结束，不算通关。锁步测速不等于20Hz实时验收。

评估可加 `--video-stride 4 --video-max-frames 300` 保存最多300帧WebP，播放速度按模拟时间，不是真实运行帧率证明。训练前后可用 `offline` 子命令比较完整train/validation轨迹的动作直方图和动作切换准确率；离线前动作来自真人，闭环则来自模型真实执行，二者不可混称。

首轮发现离线准确而游戏不动时，使用只读归因入口：

```bash
python scripts/sequence_policy.py diagnose --model <checkpoint路径> --dataset runs/sequence-data --features runs/sequence-features-csgo --output runs/diagnosis.json --device cuda --max-frames 4096 --max-seconds 300
```

它核对直接RGB编码与缓存，统计前动作切换/开火，并对比真实前动作、递归预测前动作、全零前动作与零记忆。后3种只在固定录制图像上做反事实诊断，不能当作物理有效轨迹、游戏通关或新专家数据。不从这份报告自动启动训练。

`scripts/run_sequence_smoke.py --plan <冻结计划JSON> --gpu-display` 可顺序执行原TF短测、分片、A/B各64更新和各4局游戏检查。计划字段见脚本说明；总上限最多7200秒，本次实际采用3600秒，每stage最多1800秒、自动重试0次。开始前保存源码哈希/绝对截止；失败保存first-error并退出，绝不调用语言模型或旧长期控制器。默认小比较的train两局与dev两局分开报告，不能合并为开发成功率。

## 继续与停止

12-01 的关键动作修复入口在 [WL17](worklog/2026-12-01.md#wl-20261201-17)。`TrainConfig.objective` 默认仍为 `plain`；`balanced_events` 仅使用train有效专家帧，叠加有界类别权重与实际动作切换权重，完整序列、停顿及前缀不裁掉、不改标签。类别权重比例上限12，切换权重4，启动与停止都覆盖；统计与权重写进本轮 `frozen.json`。同条件短对照已改善yaw/起火及一条训练路线，但dev0/4、误开火标签增加，不能当作最佳模型。

`configs/sequence_onsets_plain.json` 与 `configs/sequence_onsets_balanced_events.json` 给出同条件256更新/16,384专家呈现的有限比较。新建冻结计划设置 `comparison="objective"`，明确 `dataset`、`dataset_identity`、`features`、`selection`、`reference`、`root`、新的 `output`、`device` 和 `max_seconds`；同一数据与CSGO视觉缓存供两组使用。运行 `python scripts/run_sequence_smoke.py --plan <新冻结计划.json> --gpu-display`。已执行目录不能复用；本轮真实计划仅维护者私有目录保留，复制本说明不会自动启动实验。

离线报告的 `events` 分别列出每头从neutral启动、停止和非neutral的正确数/分母；fire另有召回、精度与起火数。缺少事件的课程不能用零分母算“100%”。离线输入仍来自录制轨迹，只有游戏评估可说明是否真正会起步、转向、开火及继续移动。当前先用现有数据排查，不要求扩充录制。后续现有73条应用配置为 `configs/sequence_onsets_existing_train.json`（最多640更新/32768专家呈现/900秒）；它扩大数据和有限训练量，结果不能当作单一因素对照。运行同一train CLI，将config参数替换为该文件并指定全新输出。

先用少量已有完整train轨迹检查新记忆/动作关联是否可学习，再做相同起点闭环及未补录的dev。不用dev反向改写成训练数据，最终test保持封存。第一批最多A/B两组，不因工程能跑就扩量；若原轨迹仍不能闭环，先分析首次偏离、标签、意图与优化器，再决定新实验。真正阶段目标（后续约90%）不是本轮无限训练理由。

真人入口见[短试录说明](sequence-recording.md)。先1条验收，然后10–15分钟；确认数据质量和小规模学习结果后才考虑累计1–2小时，之后按学习曲线分批增加。

## 一手来源及采用边界

- [Pearce等作者源码](https://github.com/TeaPearce/Counter-Strike_Behavioural_Cloning/tree/a663f4ea7b20aebde884fbfa9d189fa8ba841454) / [论文](https://arxiv.org/abs/2104.04258) / [作者权重](https://huggingface.co/datasets/TeaPearce/CounterStrike_Deathmatch)：空间记忆与动作桥接，纯策略结果与辅助分开。权重使用范围以作者说明为准，不因HF标签推定所有资源可任意商业重分发。
- [robomimic代码](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/algo/bc.py)：真人序列BC与状态管理参考，未照搬按horizon重置记忆。
- [微软游戏模仿实现](https://github.com/microsoft/imitation_learning_in_modern_video_games) / [论文](https://arxiv.org/abs/2312.02312)：视觉初始化受控比较；固定站位、降速瞄准实验不等于实时导航成功。
- [SIMA研究说明](https://deepmind.google/blog/sima-generalist-ai-agent-for-3d-virtual-environments/) / [Learning from Play](https://sermanet.github.io/learning-from-play/)：共享任务意图和完整行为过程参考，无需LLM逐动作推理。

以上来源不构成云端无限运行、推送或部署授权。学习器源码与共享记录已随 WL-20261202-20 发布；完整模型与私有运行数据留在服务器，不随 Git 同步。

## 多条连续轨迹一起训练（本地新增，尚未发布）

训练JSON可设置`batch_size`，范围1–16，默认1保持原来的单轨迹路径。每条轨迹按原顺序进入独立记忆槽，回合结束后才替换；不同真人接管位置分别暖机，自动前缀只作上下文。恢复使用原检查点中的所有槽位与游标，不能更换batch或增加原期限。`max_expert_frames`对整个batch累计，不按padding或自动前缀计专家样本。

本轮只安排batch4/8、相同195328专家帧呈现的有界试验；GPU吞吐与学习效果分别验收。具体冻结与实际结果见[WL-20261202-02](worklog/2026-12-02.md#wl-20261202-02)。不要仅因显存富余把batch设到最大；更多轨迹意味着相同数据量下优化器更新次数减少。

训练配置可选`lr_decay_start`和`lr_final_multiplier`。默认`null`、`1.0`保持恒定学习率；启用后按实际优化器更新数线性衰减各参数组，保存/恢复不重置进度和总预算。两项值都是冻结输入，恢复时不能修改；此功能工程验证与实际学习结果见[WL05](worklog/2026-12-02.md#wl-20261202-05)。

视觉解冻时可设置`freeze_visual=false, checkpoint_visual=true`，用重计算减少长序列反向传播显存；不能同时提供旧视觉特征缓存。检查点保留随机深度的随机数，推理无需重计算。默认关闭，旧配置继续兼容；实际吞吐/效果需独立验收，见WL-20261202-07。

可选`initial_idle_jitter`（默认0，上限20帧）仅用于train中全专家轨迹的开头静止段裁剪；纠错重放上下文不裁，原始数据不改。按epoch/episode确定随机偏移，保留动作前帧对齐并显式重置新序列；检查点记录实际裁剪数。这是待验证的训练增强，不改变推理动作或任务成功判定，见WL-20261202-08。
