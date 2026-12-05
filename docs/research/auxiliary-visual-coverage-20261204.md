# 辅助视觉覆盖实验

这条路径只训练可见敌人候选的有效性和图像瞄点。E8导航、ConvLSTM、动作头和视觉骨干冻结。自动动作不变成人类专家，语料不是BC数据集。

## 数据边界

- sequence.auxiliary_visual使用独立policy-rollout-visual-only-v1，核对原始train元数据、批准的sequence manifest及文件哈希。
- policy_action_supervision=false和每条expert=false必须保留。dev/validation/test不能通过这里生成学习数据。
- 画面、候选框和冻结编码产生输入向量；同帧渲染几何只提供离线视觉标签。标签是可见性的几何近似，不是精确像素分割；死亡动画有模糊边界。
- 内部holdout按原始来源整轨迹隔离；train-camera-jitter-v1的全部派生视角继承同一分区。原场景不修改，派生场景只允许已有位置/朝向扰动，其他游戏规则不得改变。
- 这些实验的采集使用显式一窗延迟锁步；真实流畅性必须另做实时评估，不能把采集吞吐当游戏FPS。

## 有界小头训练

先对冻结语料做准入和代表画面检查，再调用：

    python -m valorant_lab.sequence.candidate_adaptation --config <冻结配方.json> --output <新的独立结果目录>

仅在云端GPU执行。配方需绑定parent/parent_sha256、initializer/initializer_sha256、old_recipe/old_recipe_sha256、rollouts/rollouts_sha256；固定proposal_mode=all_components、residual_scale=box-size-plus-margin2-min4-v1。每批另存源码/运行身份和预算，不能直接修改已有运行的配置。

当前实验固定batch64，旧图/新图各32、各自正负各16；旧和新内部holdout均不采样。最多128次更新、8192次呈现、180秒训练，学习率不超过0.0001，定位损失权重0.25，输出只保留独立末检查点作比较。参数标准化保留原头，Adam从空状态开始。

新增可选negative_sampling=uniform_plus_initial_hard_v1：在每个旧/新分区内保留16个正例，将16个负例分成8个均匀负例、8个初始模型误认的fit负例。困难集合在更新前固定；内部holdout不参与选择，空困难集合回退均匀负例。旧配方省略字段时仍为uniform，不改变历史实验含义。此项是独立候选，不能默认当作已改进。

结果分别报告old_fit、old_holdout、rollout_fit、rollout_holdout与图像定位误差。即使图像成绩改善，也必须在未用于学习的开发场景比较实际开火、命中、误射、续行、停顿及旧技能，再考虑采用。

## 当前结果

rt008的数据入口与23项测试通过，但原起点采集全部正例已经识别正确，未覆盖需要修复的漏检，因此没有执行更新。rt009完成小范围train起点扰动，获得622个fit正例，其中原头漏检281。单候选128更新后fit漏检降至2、内部holdout漏检3→0，但误接受增加；实时对照近距首命中7.50→1.55秒，但E01击杀后60秒停步，候选未晋升。rt010只比较困难负例采样，最新见[WL61](../worklog/2026-12-04.md#wl-20261204-61)。具体边界与结果见[WL60](../worklog/2026-12-04.md#wl-20261204-60)。原E8/B003/013/aim003均保留，尚未推广。

完整临时采集/作业清单在对应隔离云端批次；当前新增实现和记录未推送GitHub。不要把本机暂存或私有批次路径视为公开下载入口。
