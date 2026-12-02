# source-plan-v2 有界适配入口

本入口学习新动作表示，保留完整 CS:GO 视觉、ConvLSTM 和原 52 输出。新增逐类转角残差、逐 tick 按键修正从零开始。旧检查点和旧标签协议不改义、不覆盖。协议与运行时延迟见[动作契约](source-plan-v2.md)，真人采集见[录制说明](source-plan-recording.md)。

当前六条技术片仍是 `technical_qa`，不能进训练。历史20Hz九档示范不包含原始逐 tick 操作，不能当作本入口的无损正式数据。代码和合成测试通过不代表正式候选已经训练或学会；真实本批结论以 [STATUS](worklog/STATUS.md) 为准。

## 数据与因果关系

- 只接受在录制开始前声明身份、由引擎绑定 request SHA、完成任务且质量审核通过的 `valorant-source-plan-clip-v2`。不能给旧片补标签就当新正式数据。
- 观察 i 的实际本机 RGB 预测窗口 i+1 的实际动作。窗口内3/4 tick有显式掩码；图像 i+1、位置、血量、敌人后台状态不作为观察 i 的输入。
- 回放前缀只按时间顺序暖机记忆，不产生专家监督。跨接管世代的动作配对关闭，保留已经获得的视觉记忆值，不用重复画面填历史。TBPTT边界只切断梯度，不清零记忆。
- 训练与 validation 清单显式分开；dev/test不接受。`load_plan_clip(for_learning=True)`拒绝非train、未通过或技术片；数据集还拒绝重复clip、相同原生事实、相同场景/seed重复选入。实际读取每帧时再核对冻结SHA。
- 本轮默认只冻结视觉，原记忆/动作头以较小学习率适配；未执行输出的头没有监督，不添加权重衰减。保持真实52输出及源权重对照，没有PPO或其他网络替换。

## 首轮冻结配方

隔离开发工作区中的`configs/source_plan_adaptation.json`（尚未发布）固定随机种子12042、连续长度16、最多64次更新/600秒/16遍，三者先到即停；视觉冻结，记忆学习率`1e-5`、原动作头`3e-5`、新残差/时序头`3e-4`，梯度上限1。32更新保存和独立validation一次；零更新也保存原源参数＋零新增头基线。

这个配方用于一次小规模可行性检查，不是收敛承诺。入口硬性不接受超过128更新或1200秒的配置。单独进程看门狗覆盖导入、数据审核、更新、validation和保存；超时保留前一个完整检查点和首错，不自动重试。外层实验控制器还必须扣除整体剩余预算，不能另开进程重置批次预算。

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

同条件入口已经准备，但当前没有合格新正式数据/适配模型，**真实能力评估仍为0局，待实际运行**：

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

动作执行不一致会令该局`valid_for_comparison=false`，不计为有效严格成功并停止本批；原引擎成功标志另存`raw_engine_success`。终局自然取消尚未到达的计划后缀可以保留为正常终局事件，但终局前已到时间的tick仍必须完整、一致；迟到、过期动作、错误转角/按键或非终局部分执行不能藏进正常模型成绩。

输出`summary.json`、逐局实际tick/动作/计数轨迹、开始/末尾及少量中途画面、执行核查和原能力退步列表。首枪时间按采样窗口报告上下界；“无可见头部目标仍开火”是诊断估算，同时单列确实没有敌人的场景误射。卡住按2模拟秒内移动请求超过70%且位移不足0.5m统计，不能与旧20Hz的40步口径未经换算直接混比。未知错误保存首错并停止，超时终止本作业子进程，无自动重试或模型晋升。

## 接管后的记忆

`PlanBatch.handoff(slot, frame)`仅接受同episode、更高epoch、时间向后的真实采样边界；保留已经提交的h/c和随机流，取消旧推理票据。若中间实际漏帧，回执明确给出`missing_observations`，不补重复帧，也不能宣称历史完整。

需要重建完整记忆时，`warm_context(slot, history, next_frame, seed)`要求从该episode开始到当前之前的连续真实RGB；禁止别的episode、乱序、未来帧或超过当前epoch的历史。暖机不解码、不发动作，消费完历史后才允许当前推理。调用者先在引擎取消旧计划并松键；仅重置模型对象不能代替这个交接。
