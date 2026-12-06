# 2026-12-06 历史权重与框架迁移归档

用户准备更换训练目标和框架，本次先保存可复用资产。**这是一份历史归档，不是能力晋升或新的训练发布。** 原始模型、示范、失败证据和未提交工作均保留；没有恢复训练或修改正式服务。

[下载 Release](https://github.com/wly-lizhong/valorant-agent-lab/releases/tag/model-archive-20261206) · [逐文件目录与SHA-256](catalog-20261206.json) · [近期成果/失败总结](../worklog/2026-12-01-to-2026-12-05-summary.md) · [工作记录](../worklog/2026-12-06.md#wl-20261206-02)

## 先保存哪几个

- **旧学习基线：** `ppo-retained-65k`（历史严格开发129/192），保留98k和真实接管BC对照。原件完整SHA以目录为准，不按文件时间猜最佳。
- **连续视觉基线：** `sequence-b003-csgo-b8-713`，另留B009 ImageNet、B011/B012训练量对照及B014权重平均。B003多面板41/48、40/48、44/48，不能把不同面板混成单一分数。
- **后期导航：** `navigation-e8`、`navigation-f-retained`优先留作起点；`navigation-k-expert-accumulation`保留最新纠正成果，但K新4dev仍3/4且有停顿，未替代F。D/G/H/J用于追查遗忘、起步和短专家片段偏差。
- **视觉战斗模块：** 013、039、070有效性头和aim003瞄点头；021是未采用的反例。它们需要匹配的冻结视觉编码器及显式控制，不能单独加载后当完整智能体。
- **另一动作路线：** source-plan首66更新、fire-b003、correction-b022，作为16Hz残差/tick动作表达的兼容研究对照；这里的fire-b003不是上面的sequence B003。

固定混合组合曾有48dev＋旧12全通关、实时24局全通关，但仍出现16.9秒无理由停顿。其成绩来自导航模型、视觉头及控制逻辑组合；不等于端到端模型学会，也未达到流畅游玩门槛。最终test继续封存。

## 完整模型目录

共25份模型，模型压缩包合计1,845,536,869字节（约1.85GB / 1.72GiB）。每个包独立下载，不需要全部拉到录制电脑。

| 资产ID | 保留用途 | 选择依据/边界 | MiB |
| --- | --- | --- | ---: |
| `ppo-spatial-early-65k` | historical_baseline | 早期空间CNN与归一化修复后的PPO阶段基线，不与后期面板横比 | 48.5 |
| `ppo-retained-65k` | retained_baseline | 旧四帧体系严格开发129/192；旧体系保留比较模型 | 47.8 |
| `ppo-continuation-98k` | rejected_control | 延长到98k后122/192，保留训练量过多退步的对照 | 48.0 |
| `ppo-takeover-bc128` | rejected_control | 22条真实接管后BC128：64题43/64，总分未提高且课程退步 | 36.6 |
| `sequence-b003-csgo-b8-713` | retained_baseline | 连续时序BC保留基线，三面板41/48、40/48、44/48；新起点仍脆弱 | 114.6 |
| `sequence-b009-imagenet-713` | initialization_control | 等专家呈现量ImageNet对照40/48，不能忽略的替代初始化 | 115.1 |
| `sequence-b011-b16-402` | throughput_control | batch16等专家呈现量比较，41/48并有3次误射；学习语义不是纯性能等价 | 116.6 |
| `sequence-b012-b16-807` | rejected_control | 双倍呈现量后退化至15/48，保留过训练反例 | 114.3 |
| `sequence-b014-average` | rejected_control | 固定50%平均曾提高选择面板，独立后续41/48不如B003的44/48；无优化器 | 60.1 |
| `navigation-e8` | retained_baseline | 状态覆盖加事件权重8候选，36/48、旧12/12；后续混合路线导航祖先 | 102.5 |
| `navigation-e8-old-data-control` | matched_data_control | 同事件权重的旧数据对照24/48，用于分开新增覆盖与权重效果 | 102.5 |
| `navigation-d-n01-only` | rejected_control | N01局部恢复但旧左路线停顿6秒；对照旧策略保持的价值 | 98.0 |
| `navigation-f-retained` | retained_baseline | 当前保留导航F，加入旧策略保持；与070/aim003组合熟悉面板通过但未达全局流畅 | 104.2 |
| `navigation-g-startup-rejected` | rejected_control | 原训练起点起转改善，附近新起点仍60秒NOOP；泛化反例 | 104.1 |
| `navigation-h-two-corrections` | rejected_control | 只监督N02/N03，漏N02首转并损伤N01 | 104.2 |
| `navigation-j-three-corrections` | rejected_control | 三纠正联合监督保住N01，N02仍漏首转；短片段更新修复前对照 | 104.2 |
| `navigation-k-expert-accumulation` | experimental_candidate | 96更新、32遍10240专家呈现；真实接管3/3，train6/6，新dev3/4，未晋升 | 104.2 |
| `vision-validity-013` | historical_baseline | 首个有效性头，与反馈控制使48dev36→45；不是端到端学习收益 | 0.6 |
| `vision-multiscale-021-rejected` | rejected_control | 近距改善却引入其他场景转向振荡，保留副作用对照 | 0.6 |
| `vision-validity-039` | parent_control | 070死亡负例修复的同条件父头 | 0.6 |
| `vision-validity-070` | retained_component | 死亡残影负例修复后保留视觉头；需要匹配冻结空间编码器 | 0.6 |
| `vision-aim-003` | retained_component | 可见目标瞄点模块，配合显式反馈；不能独立控制游戏 | 0.6 |
| `source-plan-first-66` | historical_baseline | 16Hz源头加连续残差/tick计划首次正式学习对照，与20Hz九档不兼容 | 77.3 |
| `source-plan-fire-b003` | historical_baseline | source-plan加开火权重保留比较点；不是sequence B003 | 77.3 |
| `source-plan-correction-b022` | rejected_control | 该路线末期真实纠正与缓存配对，实际能力1/12，未替换sequence | 77.2 |

## 源码与上下文

| 包 | 内容与边界 |
| --- | --- |
| `source-legacy-takeover.tar.gz` | 旧65k接管BC阶段冻结的源码/配置/相关测试；不是最早每一次实验源码的完整镜像。 |
| `source-sequence-b003.tar.gz` | B003冻结源码，含视觉、ConvLSTM、连续序列和动作约定。 |
| `source-realtime-rt091.tar.gz` | rt091-r3冻结源码，含后期混合控制、真实执行历史、纠正学习及专家梯度聚合。 |
| `source-working-20261206.tar.gz` | 当前执行工作区444个代码/配置/测试/入口文件的白名单快照；保留最新本地改动，未整支合入公共分支或默认部署。包内记录实际Git基线。 |
| `experiment-context.tar.gz` | 89份选定训练配置、冻结身份、结果、数据manifest等小型上下文。不是整棵runs目录。 |
| `reference-metadata.tar.gz` | 原CS:GO转换架构、转换/一致性回执；不重复上传原作者H5/NPZ。获取源与原H5哈希见`UPSTREAM.json`。 |

源码包每个文件带原始与公开副本哈希；私有路径替换成`${PROJECT_ROOT}`/`${EXTERNAL_ROOT}`。`local.json`、凭据、缓存、模型和大型游戏资源不进入源码包。路径替换后的脚本需要重新绑定本机目录，不能把归档解压称为已完成部署；Python语法与JSON格式已检查。地图/引擎使用仓库锁定的CA-VAL-AIM v2.15.0及对应莲华资源，依赖入口在包内`dependencies.lock.json`与[Windows指南](../windows-capture.md)。

项目源码的GPLv3见`PROJECT_CODE_LICENSE.txt`。CS:GO代码/权重、ImageNet权重及游戏资源保留各自来源，归档不额外授予第三方资源使用权；原作者[固定源码](https://github.com/TeaPearce/Counter-Strike_Behavioural_Cloning/tree/a663f4ea7b20aebde884fbfa9d189fa8ba841454)与[模型来源](https://huggingface.co/datasets/TeaPearce/CounterStrike_Deathmatch)可据`UPSTREAM.json`核对。

## 数据不是把所有ZIP堆在一起

`DATASETS.json`记录144条批准train、18条validation的ID、原始指纹、专家/上下文帧数及原manifest身份；`DATA_RELEASES.json`列出22个已有题包/示范Release的44个附件及GitHub digest。录制文件保留原公开Release，未复制每个累计包或改写原分区。

重点新增来源：[E8两条及V01–V06](https://github.com/wly-lizhong/valorant-agent-lab/releases/tag/demos-20261204-020855-d5692b)、[N01](https://github.com/wly-lizhong/valorant-agent-lab/releases/tag/demos-20261205-041934-292b35)、[N02/N03](https://github.com/wly-lizhong/valorant-agent-lab/releases/tag/demos-20261205-141546-2321db)。累计包存在重复与未批准内容，须按精确episode与指纹筛选，不能全包当新增训练。旧seed162排除结论保留；技术六片仍为QA，不能转成人类专家标签。接管自动前缀仅构建真实历史，只有有效真人后缀参与专家监督。

归档首次索引断言发现`mixed-data`同时含141train＋12validation，已按明确split修正索引逻辑，再合并3train与6validation，最终144/18无交叉。**没有移动或重标原始数据。** 本次只核验已有manifest身份与Release附件清单，未重新下载/回放全部历史录制；旧审核结果见原worklog。

## 下载与校验

安装GitHub CLI后，在空间充足的机器按需执行：

```powershell
gh release download model-archive-20261206 -R wly-lizhong/valorant-agent-lab -p navigation-f-retained.tar.gz -p catalog.json -p verify_archive.py -D archive
python archive/verify_archive.py archive/catalog.json archive/navigation-f-retained.tar.gz --extract restored-f
```

校验工具不执行权重，拒绝错误SHA、目录穿越、链接及覆盖已有解压目录。目录必须是新目录。其他模型替换包名即可。训练/转换继续在服务器，低配Windows只需下载录制所需代码/题包。

每个模型包包含：

- `weights.pt`：统一`valab-public-weights-v1`，`state_dict`可由`torch.load(..., map_location="cpu", weights_only=True)`读取；包含原件SHA与网络架构。
- `checkpoint.pt`：尽量保留原字典结构、优化器与RNG等；私有路径已替换。旧PPO为专门的policy/optimizer导出，**不是可直接`PPO.load()`的ZIP**。B014原本就仅用于推理，不存在的优化器不会伪造。
- `MODEL.json`：原件身份、选择原因、训练配置、实际保留字段、转换说明；`FILES.json`：包内文件SHA与大小。

```python
import torch
p = torch.load("restored-f/navigation-f-retained/weights.pt", map_location="cpu", weights_only=True)
weights = p["state_dict"]
print(p["family"], len(weights), p["original_sha256"])
```

恢复sequence网络使用匹配源码中的`SequencePolicy`、包内architecture和config：先以`initialization="random"`构造空架构，再`load_state_dict(..., strict=True)`覆盖完整权重；随后把`initialization`及`input_channels`恢复为原配置，CS:GO为BGR，ImageNet为RGB，保留`related`动作关联。不能让构造时的random标签导致输入通道顺序错误。旧source-plan加载器另要求经核验的原作者转换引用；本次严格加载检查在该引用存在的服务器完成，未声称离线新机器不需该依赖。

改变训练框架时可以按模块取视觉/ConvLSTM权重，但**20Hz九档动作与16Hz残差/tick动作不可直接互换**；保留图像预处理、公共目标意图、真实previous_action、记忆reset、前缀暖机与专家mask。迁移后需重新做加载、动作及时序验证。公开副本文件SHA不同于原始SHA；运行器须绑定公开副本身份，不能删掉校验来强行加载。

## 本次实际验收与保留限制

25份模型均完成CPU安全权重读取、全部参数数值及优化器/RNG数组一致性核验、压缩包逐文件回读。21份非PPO完成匹配类严格加载和有限合成输入前向检查，见`LOAD_VALIDATION.json`。4份PPO只做参数导出一致性，不宣称原SB3恢复接口已经验收。

GitHub每个新资产按大小和服务器SHA-256复核，另独立下载代表资产校验内容。没有为归档重新运行游戏评估、训练或跨平台录像测试；没有宣称优化器精确续训或改变模型晋升结论。完整历史模型与失败轨迹仍在原服务器，GitHub选存有用基线/对照，未复制所有中间检查点、合成测试模型、特征缓存和临时录像。后续新框架确定后，以此目录选择父模型与数据，当前不再把旧N04待录任务当作新框架开工条件。
