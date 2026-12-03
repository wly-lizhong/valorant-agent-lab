# source-plan-v2 有界适配入口

本入口学习新动作表示，保留完整 CS:GO 视觉、ConvLSTM 和原 52 输出。新增逐类转角残差、逐 tick 按键修正从零开始。旧检查点和旧标签协议不改义、不覆盖。协议与运行时延迟见[动作契约](source-plan-v2.md)，真人采集见[录制说明](source-plan-recording.md)。

真实偏离状态的少量补课使用[接管纠正入口](source-plan-takeover.md)，保留完整模型动作前缀作为上下文。它与旧技术QA不同；只有本机真人有效纠正参与监督。

当前六条技术片仍是 `technical_qa`，不能进训练。历史20Hz九档示范不包含原始逐 tick 操作，不能当作本入口的无损正式数据。代码和合成测试通过不代表正式候选已经训练或学会；真实本批结论以 [STATUS](worklog/STATUS.md) 为准。

## 数据与因果关系

- 只接受在录制开始前声明身份、由引擎绑定 request SHA、完成任务且质量审核通过的 `valorant-source-plan-clip-v2`。不能给旧片补标签就当新正式数据。
- 观察 i 的实际本机 RGB 预测窗口 i+1 的实际动作。窗口内3/4 tick有显式掩码；图像 i+1、位置、血量、敌人后台状态不作为观察 i 的输入。
- 回放前缀只按时间顺序暖机记忆，不产生专家监督。跨接管世代的动作配对关闭，保留已经获得的视觉记忆值，不用重复画面填历史。TBPTT边界只切断梯度，不清零记忆。
- 训练与 validation 清单显式分开；dev/test不接受。`load_plan_clip(for_learning=True)`拒绝非train、未通过或技术片；数据集拒绝重复clip、相同原生事实、重复纠错题和普通示范重复场景。只有通过原生预声明、完整模型前缀和父录制SHA核验的不同train纠正，才允许与对应原train场景共存；不能仅靠metadata声明放行。实际读取每帧时再核对冻结SHA。
- 本轮默认只冻结视觉，原记忆/动作头以较小学习率适配；未执行输出的头没有监督，不添加权重衰减。保持真实52输出及源权重对照，没有PPO或其他网络替换。

## 首轮冻结配方

隔离开发工作区中的`configs/source_plan_adaptation.json`（尚未发布）固定随机种子12042、连续长度16、最多64次更新/600秒/16遍，三者先到即停；视觉冻结，记忆学习率`1e-5`、原动作头`3e-5`、新残差/时序头`3e-4`，梯度上限1。32更新保存和独立validation一次；零更新也保存原源参数＋零新增头基线。

这个配方用于一次小规模可行性检查，不是收敛承诺。缺省`technical_smoke`预算档不接受超过128更新或1200秒的配置；旧配置不带档名时保持此限制。有证据支持后，可显式使用`bounded_bc`，最多4096更新、128遍和1200秒，实际实验仍须冻结更小上限并受外层累计/绝对截止约束。单独进程看门狗覆盖导入、数据审核、更新、validation和保存；超时保留前一个完整检查点和首错，不自动重试。外层实验控制器还必须扣除整体剩余预算，不能另开进程重置批次预算。

2026-12-02正式Release `source-plans-20261202-110143-b448a4` 对应8条train共1005窗、4条validation共476窗。该批专用配置为`configs/source_plan_adaptation_20261202.json`：66更新、最多1遍、600秒、33/66保存及独立验证。66来自按16窗分段的完整第一遍，不是根据dev成绩追加训练；其余学习率和网络设置不变。只对这份已审核数据使用该覆盖结论，换数据后重新计算。实际结果见[WL30](worklog/2026-12-02.md#wl-20261202-30)。

发现输入身份变化、非有限loss/梯度、帧对齐或分区错误时立即停；不要靠降低数据质量规则继续。64更新没有改善不自动加量，也不直接要求大量补录。先检查目标动作是否被学到、事件漏检/误检、以及闭环偏移。

## 准备和运行

重型操作全部在已核验的Linux服务器实例盘。沿用`VALAB_DATA_ROOT`、`VALAB_RUN_ROOT`、`VALAB_CACHE_ROOT`、`VALAB_TMP_ROOT`；入口按进程配置临时/依赖缓存，Windows录制不导入Torch。

从交换导入结果选择正式文件夹，在服务器写 `dataset.json`。下例路径相对于该文件所在目录，必须换成真实已审核ID；不能填技术片或旧9档episode。

```json
{
  "schema": "source-plan-dataset-v2",
  "train": ["imported/plan-0123456789abcdef"],
  "validation": ["imported/plan-fedcba9876543210"]
}
```

先审计，只有通过后才运行候选：

```bash
python scripts/train_source_plan.py audit \
  --dataset dataset.json --output dataset-audit.json
python scripts/train_source_plan.py train \
  --dataset dataset.json --reference "$SOURCE_REFERENCE" \
  --config configs/source_plan_adaptation.json \
  --output "$VALAB_RUN_ROOT/source-plan-candidate-01" --device cuda
```

`SOURCE_REFERENCE`应指向已通过TF原模型/状态化核验的完整导出目录；加载还逐项核对源权重文件及全部原动作头。不是原65k PPO文件，也不是仅转移视觉/记忆的旧时序BC检查点。若没有正式新数据，审计应失败并停在录制环节，不以技术片替代。

可先验证真实源权重零新增输出的兼容性，0次学习更新：

```bash
python scripts/probe_source_plan_model.py \
  --reference "$SOURCE_REFERENCE" --output zero-heads.json \
  --device cuda --steps 3
```

该检查只比较原52预测、h/c和解码动作，不证明新时域的延迟相同；新执行契约有额外一个决策窗口的计划等待。

## 结果与后续验收

每个候选必须用不存在的新目录，保存`frozen.json`（源码/数据/源权重/配置/随机种子）、`status.json`、固定步数`checkpoint-*.pt`、`last.json`和`result.json`。首错写`first-error.json`；看门狗写`watchdog.json`。旧源文件不被覆盖。当前入口不提供断点续训，不会把新运行伪称旧预算恢复；中断后先审查现有快照和批次余额。

validation记录离线转角误差、分类与逐tick按键准确度、开火TP/FP/FN/TN，明确标注`closed_loop=false`。这些不是击杀或通关；当前选择规则保留固定快照，`selected=null`，不会按loss自动替换模型。

工程门通过并拥有正式数据后，按同场景/seed/时间/源执行设置比较零新增头基线和一个候选，最多24局本批诊断：首枪延迟/未开枪、命中/击杀、无目标开枪、击杀后移动、完整成功与停滞。用未参与补录的开发场景，保留最终test；不能与旧模型不同题单成绩直接混比。真实游戏评估尚未运行时，报告必须保持待验证。

同条件入口如下；正式数据与候选是否已经就绪、实际运行结果，以[最新状态](worklog/STATUS.md)为准：

```bash
python scripts/evaluate_source_plan.py \
  --reference "$SOURCE_REFERENCE" \
  --candidate "$CANDIDATE_CHECKPOINT" \
  --candidate-sha256 "$CANDIDATE_SHA256" \
  --gate "$PASSED_PLAN_ENGINEERING_REPORT" \
  --output "$VALAB_RUN_ROOT/source-plan-compare-01" --device cuda
```

默认固定路线、停稳射击、近距接敌、左右偏接敌及换弹六个现有课程，dev分区227081、227082，两模型各12局；每局最多30模拟秒，整个进程最多1200秒。只调整实际输入/渲染尺寸到640×360，不修改路线、敌人、奖励或成功条件。按新未来窗口契约推进，末尾真实执行已排队计划，终局取消的未执行计划单列；60秒工程负载检查不能替代这里的游戏能力评估。

可用`--plan frozen-comparison.json`明确减小预算和题单，格式如下；不接受dev以外分区、任意场景替换、重复题或超过12对：

```json
{
  "schema": "source-plan-comparison-v2",
  "split": "dev",
  "max_simulation_seconds": 30,
  "max_seconds": 600,
  "cases": [
    {"scene": "lotus_route", "seed_index": 27081},
    {"scene": "lotus_capture_right", "seed_index": 27081}
  ]
}
```

评估先检查明确候选SHA、v2检查点、源权重、实际更新数、冻结配方/正式数据身份以及已通过的v2工程回执，再启动引擎。基线与候选使用同一场景副本、随机种子、FP32精度和执行器；实际Godot/DLL/地图及overlay身份冻结并在两条件之间重核。哈希和源码副本相等不能证明完整可复现构建链，沿用现有运行身份报告的局限。

工程回执还必须带`verification_identity`：真实引擎运行身份摘要，加上`plan_model`、`source_plan`、`source_runtime`、`full_source`、`plan_rpc`、`protocol`六个执行模块SHA，且与当前文件完全对应。身份应在真实探针运行前记录、结束再核对；报告脚本本身不定义控制执行语义，未纳入这个摘要。旧报告缺字段、执行代码变化、运行身份变化或工程门失败均拒绝进入能力比较，不能事后给旧报告补字段当通过。本次既有报告保持原样，不为补字段重复60秒探针。

2026-12-02 用户明确授权“先训练与锁步评估”后，支持在上述评估命令末尾显式加`--allow-offline-only`：仅在门报告为`engineering_gate_failed`、`execution_integrity_passed=true`、`normal_availability_passed=false`时允许继续离线比较。源码/引擎/源权重身份、正式数据来源、实际逐tick执行核查继续强制验证。该选项不改写工程回执，也不将实时门标为通过；`frozen.json`和`summary.json`保存`engineering_admission`，标明`offline_lockstep_only`及`realtime_gate_passed=false`。不传该参数时仍执行原严格门槛。

动作执行不一致会令该局`valid_for_comparison=false`，不计为有效严格成功并停止本批；原引擎成功标志另存`raw_engine_success`。终局自然取消尚未到达的计划后缀可以保留为正常终局事件，但终局前已到时间的tick仍必须完整、一致；迟到、过期动作、错误转角/按键或非终局部分执行不能藏进正常模型成绩。

v2评分与正式录制都在已完成的16Hz窗口边界执行（60Hz物理不变）。`max_steps`因此是16Hz评分次数；本比较另有每局30模拟秒上限，不能把它误读成60Hz tick数。目标半径、击杀要求及终止规则不变。v1执行保留其旧节奏，新旧时钟结果不能直接混比。原始重放核对包含成功/终止原因，位置相同但完成标志不同也不能通过。

输出`summary.json`、逐局实际tick/动作/计数轨迹、开始/末尾及少量中途画面、执行核查和原能力退步列表。首枪时间按采样窗口报告上下界；“无可见头部目标仍开火”是诊断估算，同时单列确实没有敌人的场景误射。卡住按2模拟秒内移动请求超过70%且位移不足0.5m统计，不能与旧20Hz的40步口径未经换算直接混比。未知错误保存首错并停止，超时终止本作业子进程，无自动重试或模型晋升。

## 接管后的记忆

`PlanBatch.handoff(slot, frame)`仅接受同episode、更高epoch、时间向后的真实采样边界；保留已经提交的h/c和随机流，取消旧推理票据。若中间实际漏帧，回执明确给出`missing_observations`，不补重复帧，也不能宣称历史完整。

需要重建完整记忆时，`warm_context(slot, history, next_frame, seed)`要求从该episode开始到当前之前的连续真实RGB；禁止别的episode、乱序、未来帧或超过当前epoch的历史。暖机不解码、不发动作，消费完历史后才允许当前推理。调用者先在引擎取消旧计划并松键；仅重置模型对象不能代替这个交接。

2026-12-02 WL32的训练量对照使用`configs/source_plan_quantity_4epochs.json`与`configs/source_plan_quantity_16epochs.json`，保持配方、数据和动作协议，只比较264/1056更新。具体依据、48局上限和实际结果见[WL32](worklog/2026-12-02.md#wl-20261202-32)。

WL33增加显式`fire_positive_weight`（默认1、允许1–8），只提高有效专家开火正例的训练损失；validation保持未加权，推理和数据原件不变。`configs/source_plan_fire6_16epochs.json`为16遍/1056更新/600秒单候选。它是待评估假设，不是已解决起火的证明。

WL34的`event_weight`（默认1，范围1–8）仅改变train专家窗口的损失重要性：有效按键边沿或转向开始/停止/反向的当前窗及下一连续专家窗提高权重，chunk内归一化；完整视觉历史/动作标签不改。阈值0.25度、跨度2窗以及逐clip权重摘要随frozen保存。该参数不供运行策略读取，validation仍用原loss。候选配置为`configs/source_plan_event6_16epochs.json`。

`initial_idle_context`为默认关闭的实验配置，只把明确开局零输入前缀作为真实记忆暖机、不参与专家损失。中途停顿和首个真实动作保留；validation不应用，原始数据不改。冻结文件记录逐片有效监督mask，不用此开关伪造正确动作。WL35只做一个有界候选，效果待真实游戏评估。

`key_edge_weight`默认1，仅用于实验性训练损失：对连续有效专家按键的真实按下/松开tick加权，最高8；不改动作或推理概率阈值。与fire正例权重相乘；独立validation保持原指标。逐片边沿权重与计数写入frozen，不能将loss改善视为游戏改善。见12-03 WL02的有界门控实验。


## 转向代价候选（2026-12-03，能力尚待验证）

训练配置可选 `turn_positive_weight`，默认 `1` 完全沿用原损失，允许1–8。B011只试`4`：对真实专家请求角度绝对值超过0.25度的轴，增加该轴分类和残差损失；真实画面、原始标签、上下文和另一轴/按键监督保持原规则。独立验证仍报告原未加权损失。该参数不会改变运行时转向解码、鼠标灵敏度或成功标准。

这项实验针对实际漏转向证据，不是已经验证有效的默认推荐。先以原数据与同样1200更新训练一个候选，再检查原T03自主完成；未过门不扩大24局dev对照。原模型保留。55项相关服务器检查已通过，实际能力结果见[WL08](worklog/2026-12-03.md#wl-20261203-08)。实现当前仅在独立开发工作区和隔离实验源码，尚未推送。


B011实测：转向代价4的1200更新候选未过原T03严格门（0枪，842移动tick，116卡住窗口），已跳过扩大dev评估；不推荐据此继续增大权重。默认1保持，候选与失败证据保留。见[WL08](worklog/2026-12-03.md#wl-20261203-08)。


## 显式观察投影版本

旧`source_projection_v1`默认保持源角度裁切及旧检查点兼容。可在有限训练配置中选择`"observation_projection": "full_viewport_letterbox_v1"`：真实640×360完整画面等比缩为267×150、左右补边到280×150，保留两侧信息。目标会变小，是否改善学习由同条件游戏评估决定。

该字段写入训练冻结记录及检查点；加载时自动选中，不能运行时偷偷覆盖。数据加载、推理预热、真实前缀暖机和实时动作共享同一投影；原始录制/专家标签不重写，原始数据哈希保持独立。新工程回执同时绑定投影和源码，旧回执不能授权新代码。

B012相关89项服务器检查通过；完整视野的60秒真实链路正常漏期4/923=0.4334%，正常指令0接受未执行/部分执行，推理p95约29.25ms，采样到实际首槽p95约85.52ms。故障注入仍保留在全量报告；这是当前代码/当前负载的一次工程通过，不能覆盖旧版本1.082%失败或冒充学习能力。1200更新已完成，原T03仍0枪/27移动tick，严格失败，未扩大dev或晋升。见[WL09](worklog/2026-12-03.md#wl-20261203-09)。


## 接管初始等待作为上下文

可选训练参数`"handoff_idle_context": true`只作用于已审核train真人纠正：从自动前缀交接后，到首个真实按键/鼠标tick之前的完全无输入窗口，不参与动作监督，仍按顺序进入循环状态。默认false保留旧行为。首次实际操作、之后战术停步/停火、原始数据和validation不变；有未知输入、异常世代/时序或全程没有操作时不自动应用。

C01/C02审计分别排除28/31个零标签；每遍有效专家窗1071→1012、有效更新块75→72。保持16遍时为1152更新/16192专家呈现，每288更新保存/验证；不额外重复其他数据填满原1200步。B014单因素候选已完成1152更新；原T03仍0枪且仅5移动tick，严格失败，未扩大dev或晋升。掩码边界正确不等于该候选学会游戏。


## 从明确父模型做有界纠正学习

新入口只接受显式检查点路径及SHA-256，并核验该文件对应frozen记录、数据/协议/来源身份。继承视觉、记忆、原52输出和已学新增头；新建优化器、每条轨迹重建真实历史，不接续旧Adam/h/c，也不自动选latest。临时诊断probe检查点不能冒充正式候选。输出必须是新的独立目录，父模型目录及其子目录均拒绝写入。

```bash
python scripts/train_source_plan.py train \
  --dataset "$APPROVED_DATASET" --reference "$SOURCE_REFERENCE" \
  --config "$BOUNDED_CONFIG" --output "$NEW_CANDIDATE_DIRECTORY" \
  --initial-checkpoint "$PARENT_CHECKPOINT" \
  --initial-checkpoint-sha256 "$PARENT_SHA256" --device cuda
```

配置的observation_projection必须与父模型一致。frozen和零更新检查点保存初始化身份；零更新模型参数须逐张量等于父模型、优化器为空。学习更新数/墙钟继续受配置和外层批次双重约束，原模型不替换。

同条件评估可以将基线显式设为这个父模型；不提供以下参数时仍保留原CS:GO基线：

```bash
python scripts/evaluate_source_plan.py \
  --reference "$SOURCE_REFERENCE" --candidate "$CANDIDATE_CHECKPOINT" \
  --candidate-sha256 "$CANDIDATE_SHA256" \
  --baseline-checkpoint "$PARENT_CHECKPOINT" \
  --baseline-checkpoint-sha256 "$PARENT_SHA256" \
  --gate "$PASSED_PLAN_ENGINEERING_REPORT" --plan "$FIXED_DEV_PLAN" \
  --output "$NEW_COMPARISON_DIRECTORY" --device cuda
```

B016先核验指定父模型，4遍/288更新，再以固定最终检查点与父模型对照。原train T03只是扩展评估前的诊断门，不能代替独立dev能力验收；结果以[WL12](worklog/2026-12-03.md#wl-20261203-12)为准。入口测试和工程检查通过不证明模型已改善。

## 可选的两轨迹联合更新

`parallel_trajectories` 默认 `1`，沿用原先逐条轨迹的顺序与损失；可设 `2`–`4` 做有界对照。每次随机打乱的是整条 train 轨迹的分组，组内各轨迹仍从起点按时间推进自己的小段，使用独立 h/c。禁止把两条录像接成同一段历史。

同一轮各片段先独立前向，再按有效专家窗口数平均损失，做一次优化器更新；每段内部的事件权重仍按原规则归一化。无专家的上下文参与记忆暖机、贡献零标签，更新后分别截断梯度。单轨迹路径不新增除法或改变原损失。

这是训练调度实验，会改变优化器更新次数和梯度组合；不是纯吞吐优化，也不保证更高 GPU 利用率。比较时同时报告遍数、有效专家呈现和实际更新数。应使用 `trajectory_rounds`、实际监督 mask 和固定随机种子预先计算更新上限，不能把旧1152步原样当作相同训练量。

B018固定16遍/16192专家呈现、两轨迹合并，共739次更新，600秒训练上限；保留旧默认和失败结果。48项相关服务器检查通过，能力结果以[WL14](worklog/2026-12-03.md#wl-20261203-14)为准。独立验证不参与梯度或数据采样。


## 可选的冻结视觉特征缓存（WL19）

在下一轮已冻结的训练配置中增加 `"feature_cache_mib": 512` 即可使用；原配置默认 `0`（关闭），不需要更换模型、动作协议或录制。上限是缓存占用而非预分配显存；允许0–4096MiB。仍使用既有 `scripts/train_source_plan.py train` 入口，原参考模型和训练分区核验继续有效。

缓存只保存当前轨迹已提供的实际RGB经冻结视觉网络单帧计算所得特征，内存有界、超量淘汰，训练结束随进程释放。每次命中仍核对本机原始画面SHA；h/c逐步更新，自动前缀只有上下文，真人监督和未来动作标签对齐保持原样。训练、validation缓存键分开，不混入dev/test。视觉解冻、参数/缓冲区改变或混合精度不兼容时拒绝复用，不静默返回旧特征。

此优化减少重复解压/投影和重复视觉计算，GPU利用率或显存可能仍较低；以相同有效专家窗口、验证次数、保存次数下的耗时衡量。默认不缓存游戏内评估的新画面、不改变实时执行器。原16帧视觉合批候选未通过一致性检查，未采纳。

工程证据：56项相关检查通过，7条实际train轨迹包含C03/C04的完整前缀到首段专家操作，状态/损失/梯度逐位相同；热缓存片段2.79倍仅是读取到反向的局部测量，不能当作整轮训练提速。真实两遍配对验收结果见[WL19](worklog/2026-12-03.md#wl-20261203-19)。这些性能证明不代表模型已经学会游戏。

本次两遍配对实测：同样164更新，78.29→55.91秒，1.40倍吞吐，最终模型及Adam张量逐位相同；不含游戏评估。缓存改造包含策略源码身份变更，后续游戏工程回执必须对应新身份，不能直接复用旧报告。
