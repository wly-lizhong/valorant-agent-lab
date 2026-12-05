# 混合课程、失败诊断与有限实验

更新：2026-11-29。当前目标是把走路、遇敌停稳射击、击杀后继续走连起来。前一轮实际游戏评估仍有停住、转向抖动和无人时乱开枪，尚未达到第一阶段目标。本轮没有改地图、移动参数、奖励或成功判定。

## 1. 先保证数据分开

| 分区 | 引擎种子 | 用途 | 可以转成训练纠错题吗 |
|---|---|---|---|
| train | 0–99999 | 人类训练示范、在线训练、纠错诊断 | 可以 |
| validation | 100000–199999 | BC 独立验证和检查点选择 | 不可以 |
| dev | 200000–299999 | 比较训练方案，分析失败 | 不可以 |
| test | 300000–399999 | 方案冻结后的最终验收 | 不可以 |

选关器输入的变化编号是分区内编号。例如训练 42 对应 42，独立验证 142 对应 100142。录制器、题包/示范导入、训练数据加载都会检查分区。改 `split` 文字不会把旧开发题变成合法训练题。旧题留在原处或下载目录的 `.development-archive/` 中，只读保留；原始示范和历史结果不删除。

从 dev 看出一种问题后，去训练种子区生成同类场景再补录。不能复用原 dev 种子，更不能一边补课一边把同一道题称为独立验收。分区隔离也不代表地图泛化：目前四类课程仍在同一条路线，后续需要不同路径/位置的真正留出测试。

## 2. 先看清失败过程

对选中的少量失败题重新运行诊断；输出目录必须新建：

```bash
bash scripts/run_cloud.sh evaluate \
  --model /path/to/model.zip \
  --scenario configs/lotus_close_engagement.json \
  --split dev --seed 112 --episodes 2 --workers 1 \
  --diagnostics --diagnostic-frames 24 --diagnostic-interval 40 \
  --output runs/close-review-01
python -m valorant_lab.cli inspect-evaluation \
  --report runs/close-review-01/report.json \
  --output runs/close-review-01/review.html
```

将整个输出目录下载后打开 `review.html`。报告包含实际射击/命中/击杀、首次移动和开火、击杀后请求移动与实际位移的时间、连续不操作以及动作切换。`trace.jsonl` 保存八个动作头的概率；事件图是做出该动作之前的玩家画面，最后一图是回合结束画面。默认每局最多 24 张图、200 条事件，完整动作轨迹仍保留。

`visibility-review.json` 中“敌人可见”和“准星对准”初始为空，须看图确认。后台存在敌人不能证明它进入玩家视野；不会自动把这些诊断写成正确训练标签。诊断使用同一次前向的动作概率，固定策略和随机策略的动作选择/RNG 都保持一致。

诊断会增加写盘和概率采集开销，不能用它的时延认证低配部署性能。正常对照不加 `--diagnostics`，需要最终实时速度验收时也关闭它。此功能只改善证据，不替模型开枪、纠正视角或走路。

## 3. 同预算比较单课程和混合课程

配置文件：[`ppo-comparison-mixed-v1.json`](https://github.com/wly-lizhong/valorant-agent-lab/blob/def8a8b81e84b6b13f3e26940138939b41b9e3e5/configs/ppo-comparison-mixed-v1.json)。

| 对照 | 在线游戏课程 | 其余设置 |
|---|---|---|
| single-course | 原远起点有敌课程 | 同一父模型、训练数据、种子、学习率、环境步数、评估题 |
| mixed-course | 远起点无人/有敌、近起点无人/有敌 | 同上 |

混合课程清单是 [`lotus_mixed_v1.json`](https://github.com/wly-lizhong/valorant-agent-lab/blob/def8a8b81e84b6b13f3e26940138939b41b9e3e5/configs/curricula/lotus_mixed_v1.json)。默认 8 个游戏进程，每类 2 个。课程固定分配到进程，避免每回合重启引擎；实际采样比例由进程数决定，保存进模型元数据。至少需要 4 个环境，权重不整除时采用每类至少一个进程后按最大余数分配，不能把配置权重当作实际精确比例。

默认每组 65536 个完整 rollout 环境步，保留每轮 16 次训练示范复习；每组结束后在四类原规则 dev 场景各评估 32 局，共 256 局。默认分区内编号 144–175 只是本轮候选清单，实际运行前核对项目已用题库；一经开始即冻结，不根据中途成绩换题。

正式配方沿用上一轮已运行的 8 环境、rollout 256、batch 512、学习率 1e-5、KL 上限 0.005、2 个训练 CPU 线程，优先只比较课程差异。短工程验收另用 64 步的小配方，不拿其 GPU 利用率评价正式训练吞吐。

两组都从同一父模型复制策略/价值网络权重并创建新的优化器，以免一组继承 Adam 状态而另一组重新开始。`--init-policy` 用于这种新实验；`--resume` 用于原实验的延续，会检查课程/分配及示范复习身份。继续旧模型时不会因新的环境随机种子而重置示范抽样种子和计数。

在已安装依赖的 Linux 源码根目录运行：

```bash
bash scripts/run_ppo_comparison.sh \
  --parent /path/to/frozen-parent/latest.zip \
  --data /path/to/accepted-demonstrations \
  --output runs/ppo-mixed-comparison-01 \
  --device cuda --gpu-display
```

模型旁边必须有同名 `.json`。使用现有可信显卡环境脚本的实例，应先设置 `VALORANT_LAB_GRAPHICS_ENV`；Python 不在本目录 `.venv` 时设置 `VALORANT_LAB_PYTHON`。不要通过此流程更换驱动。长实验可放在 tmux 中运行，程序不依赖聊天持续在线，也不会自动唤醒 AI。

运行器最大允许 3 组，默认只跑 2 组；候选只能改变课程，不能夹带不同 batch、训练时长等。默认自首次初始化起最多 3 小时，每个训练阶段最多 90 分钟，每项评估最多 15 分钟。任一失败即停，记录错误；不会自动无限重试。原命令增加 `--resume` 后可显式继续，单阶段最多 2 次尝试，暂停不会延长原来的绝对截止时间。超出预算或要改参数时另建实验，不改旧状态文件。

恢复时跳过已完成并重新校验过哈希的阶段。中断的训练只使用已完成一次完整 PPO/示范复习更新的检查点；收集到一半或更新中断的 `latest.zip` 仍保留，但不会被自动当成完成的优化步。新尝试写新目录，旧模型和失败证据保留。恢复会重建游戏，因此不承诺与从未中断的在线轨迹逐帧相同；实际额外消耗和尝试次数记入结果。

## 4. 看什么结果

- `identity.json`：冻结代码、父模型、数据、课程与运行环境的身份。
- `state.json`：当前阶段、尝试次数、子进程、错误、绝对截止时间。
- `summary.json`：各课成功率、实际射击/命中/击杀、疑似卡住、动作分布、耗时、GPU 采样。
- `single-course/`、`mixed-course/`：每次尝试的模型、日志、评估轨迹、开始/结束图片；互不覆盖。
- `gpu.jsonl`：整张选定 GPU 的采样，不能当成本进程独占占用量。

先看原远起点路线和射击有没有退化，再看近距交战、无人场景误开火、击杀后停住和转向反复。疑似卡住是“持续请求移动但位移很小”的启发式指标，不能只凭低动作变化宣布流畅。loss、显存占满、GPU 高利用率均不是学会游戏的证据。

目前没有自动保证哪一组胜出、自动晋升正式模型或递归调参。结果齐全后再分析；若混合课程有效，才扩大训练和独立实时验收。若仍然击杀后停住，结合关键帧区分视觉识别、数据偏差与短期记忆不足，再决定是否加入循环网络，避免同时改变太多因素。

## 5. 只有需要时发训练题

```bash
bash scripts/run_cloud.sh evaluate \
  --model /path/to/model.zip --scenario configs/lotus_close_engagement.json \
  --split train --seed 500 --episodes 8 \
  --queue runs/corrections-v215 --output runs/train-failures-01
python -m valorant_lab.exchange push --kind tasks --directory runs/corrections-v215
```

Windows 更新 `windows-recorder` 后点“下载云端纠错题”，按[录制操作规范](recording-operation-standard.md)完成并上传成功示范。旧版采集器需要先更新，不能用旧版绕过分区保护。本轮工程升级不要求用户重复录整批；具体补什么由新的训练分区失败证据决定。

本次工程验收结果记在[验证记录](validation.md)。短训练只证明链路能运行，不作为该候选的学习成绩；最终 test 本轮保持封存。
