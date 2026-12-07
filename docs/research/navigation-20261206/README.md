> **2026-12-07 文档发布说明：** 本页随工作记录和小型证据同步到 `main` 与 `windows-recorder`；本批导航源码、启动器、依赖配置和模型没有随本次发布。文中的运行入口仅适用于已准备好的维护者本机，另一台电脑仅拉取这次文档尚不能启动新版导航。历史“未推送”按原记录时刻理解；最新运行结论见[当日记录](../../worklog/2026-12-07.md#wl-20261207-e04)，本次同步范围见[发布记录](../../worklog/2026-12-07.md#wl-20261207-p02)。

# 小地图导航设计与实际结果

- [实施与验收结果](implementation-results.md)：实际能力、失败、模型身份及未完成边界。
- [本轮实施任务](navigation-execution-prompt-20261206.md)：唯一主线及训练/纠正上限。
- [总体设计](technical-design.md)、[风险自审](technical-design-review.md)。
- [算法依据](navigation-algorithm-survey-20261206.md)、[点位核查](navigation-place-plan.md)。
- [奖励候选](navigation-reward-design.md)仅为历史参考，本轮没有启用强化学习。
- [使用说明](../../navigation-minimap.md)、[最新核查](../../worklog/STATUS.md)、[逐批记录](../../worklog/2026-12-06.md)。

设计文件中的成功率是目标，不是结果。当前保留规则A作为默认，ConvLSTM B只为候选；范围、验收和同步状态以带时间戳的实际记录为准。此目录仅包含本项目资料，不含私人记忆库的其他内容。
