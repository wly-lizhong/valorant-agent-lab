<!-- NAV-DOCS-20261207-P03 -->
**2026-12-07当前入口：** [能力接口v0.4](../../navigation-to-gameplay-contract.md)、[阶段安排](../../navigation-stage-plan.md)、[风险自审](../navigation-stage-review-20261207.md)、[P03](../../worklog/2026-12-07.md#wl-20261207-p03)。本目录下12月6日提示词、v0.3设计与既有实测保留历史身份；旧“本轮/唯一主线”不覆盖当前目标，也不自动恢复训练。

---

# 小地图导航设计与实际结果

- [实施与验收结果](implementation-results.md)：实际能力、失败、模型身份及未完成边界。
- [本轮实施任务](navigation-execution-prompt-20261206.md)：唯一主线及训练/纠正上限。
- [总体设计](technical-design.md)、[风险自审](technical-design-review.md)。
- [算法依据](navigation-algorithm-survey-20261206.md)、[点位核查](navigation-place-plan.md)。
- [奖励候选](navigation-reward-design.md)仅为历史参考，本轮没有启用强化学习。
- [使用说明](../../navigation-minimap.md)、[最新核查](../../worklog/STATUS.md)、[逐批记录](../../worklog/2026-12-06.md)。

设计文件中的成功率是目标，不是结果。当前保留规则A作为默认，ConvLSTM B只为候选；范围、验收和同步状态以带时间戳的实际记录为准。此目录仅包含本项目资料，不含私人记忆库的其他内容。
