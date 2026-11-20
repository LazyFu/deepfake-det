# 结果汇总

> 这个文件由 `python3 scripts/05_collect_results.py` 自动生成，**不要手改**。
> 每次跑完评测执行一次，表格会自动更新。

## 怎么用

```bash
# 跑完一组评测后
python3 scripts/05_collect_results.py
# 打开 reports/results.md 看表
```

脚本会扫描 `runs/<实验名>/` 下的：

- `val_metrics.json` —— 验证集结果（AUC、F1、两个阈值）
- `eval_<数据名>_<退化>.json` —— 测试结果

## 说明

- E1（baseline_rgb）的同库测试结果因为当时输出文件名没带 manifest，被随后的跨库评测覆盖了；
  数字保存在 `reports/experiment_log.md` 的 E1 一节，这里不再重复。
- E2 起，每次评测的结果文件都会按 `<数据名>_<退化>[_vid]` 命名，互不覆盖。
