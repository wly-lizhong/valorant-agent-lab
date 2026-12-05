# 连续物理与独立观察：sequence-realtime-v1

状态：隔离实验实现，默认关闭；真实工程检查通过，模型实时能力仍需比较。见工作记录[WL46–48](../worklog/2026-12-04.md#wl-20261204-46)。这不是新学习器，也不表示E8自身学会了混合控制的行为。

## 为什么改变链路

旧实时`step`按“提交 → 等物理窗口 → 等渲染/取图 → 返回 → 模型推理”串行执行。同帧视觉复用已减少推理重复，但此前实际约10Hz。新模式让60Hz物理独立推进，20Hz边界产生真实观察；提交与等待新观察使用独立语义。旧锁步/source协议和正式录制保持原含义。

## 执行时间与身份

- 仅通过`VALORANT_LAB_SEQUENCE_PIPELINE=1`且实时引擎启用。必须使用既有60Hz物理、每3tick一动作、8维动作、9档yaw/pitch配置。
- 完成tick K（K为3的倍数）的观察，只能提交给`[K+3,K+6)`三个物理槽。每个槽到期时执行一份按钮状态及总转角的1/3。这增加了明确的一窗口因果提前量；旧策略没有因此自动获得延迟适应能力。
- 截止以实际tick和单调时钟共同检查，接受动作不代表已经执行。错过整个窗口开始的动作拒绝；过期物理槽丢弃，不挤压到最后一槽，不在停止后补转。
- `episode`、`epoch`、观察ID、观察tick、动作ID、目标start/end、接收/生效时间都保留。同窗执行前允许更大的动作ID替换旧计划；旧代、重复和乱序动作不能重新执行。
- reset/start/cancel会建立明确世代；连接断开、暂停或任务结束均释放按钮与计划。`realtime_status`只是只读诊断，不能取得可执行观察或控制权。

## 真实观察与执行历史

物理不因取图或推理暂停。采样后至FramePostDraw若tick/世代改变，这张图丢弃并记账；跨过采样边界也记为缺帧，不复制前帧补足20Hz。

每个物理tick都有实际输入、原动作ID、请求与实际转角、执行时间和射击计数。服务器保留512tick有界历史，并保存完整诊断JSONL。客户端通过`after_tick`取得从上一观察到本观察的连续记录；溢出、缺段、重复或跨世代直接报错。

策略只取得RGB、自己的实际既往动作及已有记忆。位置、敌人状态等仍只在诊断通道。`previous_executed_action()`仅能折回完整的同一3tick动作窗口（或完整NOOP窗口）；混合/部分执行不能用最后命令替代。当前诊断遇此类不可表达历史会结束该局并保存首错。

此模式全部`train_eligible=false`，即使执行历史完整也没有真人专家标签。不得直接导入BC。

## 预热与重置

真实首测发现首物理步约21ms、首枪后约56ms间隔，使按时动作仅执行1/3。新模式在首个回合开始前执行45个未录制的准备tick，预热移动、枪械、渲染和事实序列化，然后重置同seed、时间、血量、弹药、敌人与回合统计。准备过程不进入模型记忆、训练示范或成绩，返回单独的`preparation`记录。

对照的旧链路同样先预热后重置，避免把冷启动差异误算成管线收益。预热不能掩盖实际游玩过程中仍然发生的卡顿。

## 程序入口

复用`ValorantEnv(..., realtime=True)`启动隔离引擎，然后用`valorant_lab.sequence.realtime_client.RealtimeClient`控制。不要在同一实时会话混用旧`step`或`source_*`。

```python
import os
from valorant_lab.env import ValorantEnv
from valorant_lab.sequence.realtime_client import RealtimeClient, previous_executed_action

os.environ["VALORANT_LAB_SEQUENCE_PIPELINE"] = "1"
with ValorantEnv(scenario_path, root=isolated_source, realtime=True) as env:
    client = RealtimeClient(env.client)
    client.reset(engine_seed)
    frame = client.start()  # 新世代；reset图只能用于预热
    actor.reset(0)
    while True:
        predicted, _ = actor.act([0], [frame["rgb_array"]])
        frame = client.exchange(predicted[0].tolist())
        if frame["terminated"] or frame["truncated"]:
            break
        actor.acknowledge(0, previous_executed_action(frame))
```

示例需由有界作业外壳设置时间/步数上限和首错保存；`engine_seed`使用现有分区seed转换。客户端一次只能由一个所有者操作。取消/重置后应清空该环境的h/c；不得跨环境共享状态或把自动前缀当专家标签。

## 已验证和未验证

- C#纯调度器：3槽、复制所有权、迟到、替换、乱序、世代、断连释放、过期不补偿；Python 12项实际历史/帧校验通过。
- 原锁步12动作RGB与状态不变；真实0/50/120ms、固定抖动、替换/reset/cancel/断连/终止检查通过。50ms在该次实际tick截止内接收，120ms拒绝，不能简单以客户端sleep时长替代服务端截止判断。
- 正常实时21tick的完整实际历史，经原锁步执行器重放，最终状态与RGB逐像素一致。这是同平台限定检查，不代表所有场景或跨平台都能像素完全相同。
- 真实模型负载下有效独立观察Hz、画面年龄、p95/p99、部分执行率、误射和游戏成功仍以对应模型对照结果为准。工程通过不能替代这一步。
- 本文实现尚未推送，不改变Windows录制入口、正式部署、默认运行协议或训练分区。


## 同模型真实时间对照（WL49，尚未通过流畅性）

固定E8＋013及相同场景/构建，两路径各2局均通关。有效独立观察由约10Hz提高到19.95–20.00Hz，新路径无缺观察或部分动作；12/1174条命令迟到（约1.02%），终止时2条未来命令接受但未执行，全部保留在统计中。

| 场景 | 旧/新首命中 | 旧/新完成耗时 | 旧/新转向反转 |
| --- | --- | --- | --- |
| E01 | 0.55 / 0.35秒 | 6.54 / 5.06秒 | 2 / 6 |
| 近距21 | 25.05 / 51.20秒 | 27.73 / 53.66秒 | 44 / 148 |

时序改进没有自动解决识别/瞄准问题，近距反而退步。该模式仍默认关闭，不能称为已流畅或已部署。诊断发现近距707/1023可见头帧未接受目标，且启发式瞄点偏高；正在用已有train回放核查监督标签。详见[工作记录](../worklog/2026-12-04.md#wl-20261204-49)与[小型证据](../worklog/evidence/2026-12-04-realtime-pipeline.json)。

## 首slot过期与启动准备（WL53–55）

`RealtimeClient.prepare_actor`可显式在reset后/start前用当前RGB做1–16次推理准备；预测不执行、不记为历史，每次和结束重置该slot。首帧推理下降已实测，但完整实时能力未通过。

任一物理slot过期后，调度器取消该命令剩余部分，事实记录`cancelled_action_id`与`cancellation`。首slot过期产生整窗真实NOOP；已经执行之后过期仍是部分事实，客户端拒绝伪造完整动作。100ms暂停注入及12动作旧锁步回归通过，不能推广为任意停顿均无影响。[证据](../worklog/evidence/2026-12-04-realtime-startup004.json)。


## 待执行转向补偿对照（WL57）

只用自身已接受下一窗命令估计待执行转向，未改策略输入或实际历史。32项相关测试和8实时局完成，虽E01续行改善，近距首命中7.50→9.95秒，候选不采用。默认零补偿保留旧控制。见[固定对照证据](../worklog/evidence/2026-12-04-feedback006.json)。


## 完整传输准备实验（WL78，默认关闭）

`client.prepare_transport(passes=4)`仅允许在新reset之后、`prepare_actor`及start之前显式调用。它启动一个不用于评估的准备世代，以真实物理推进交换4次NOOP，记录原始接收与执行历史，随后重置回同seed并核对初始状态、新世代与空历史。准备帧和操作不进入模型或BC。之后仍需重置/准备actor，使用新的start帧；不能继续使用准备阶段的h/c或命令。

异常会尝试重置并保留首错，不自动重试。1–8次交换和2秒默认检查上限仅约束准备阶段，单条RPC另受原socket超时保护。默认reset/start不调用这个函数，真实episode的截止、动作频率、迟到统计和起始帧不改变。

23项客户端与准备测试通过；12局配对真实效果在执行，不能据单测宣布消除了开局迟到。见[WL78](../worklog/2026-12-04.md#wl-20261204-78)。

完整传输准备结果：12局中原准备6/6、新准备5/6，候选拒绝、默认不启用。准备状态/RGB恢复正确和开局迟到减少不能替代游玩效果；最终世代守卫7项检查通过，游戏对照属于守卫补强前版本。见[WL79](../worklog/2026-12-04.md#wl-20261204-79)。
