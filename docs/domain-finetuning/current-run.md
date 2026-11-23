# 当前训练结果

[返回总览](README.md) · [训练方式](full-training.md)

本轮使用合并版正样本数据，每轮训练 15,347 张、验证 1,512 张。实际完成 11 轮，最佳成绩出现在第 7 轮，三个来源等权的验证区域重合得分为 38.15%。

模型、全部轮次记录及验证结果位于 `outputs/full-merged-finetune-prefetch1/`。推理使用同一目录的 `best.pt`。测试清单有 2,128 张，已完成的固定问题结果可在[原推理页面](../local-inference/usage.md)查看。
