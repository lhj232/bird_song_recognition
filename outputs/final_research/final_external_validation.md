# 最终外部验证：WABAD（冻结 v2）

## 数据
- 3 站点：DONG 59 / PITI 30 / POZO 40（129 条 60 s 录音）
- 30 个映射物种；严格 815 / OR 955 正样本窗（旧 12 窗网格）
- 48 条无标注录音排除；`annotated_no_target_event` ≠ 无鸟声

## 站点 cmAP / AUROC（严格规则）
| 模型 | DONG cmAP | PITI cmAP | POZO cmAP | DONG AUROC | PITI AUROC | POZO AUROC |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 0.146 | 0.247 | 0.131 | 0.581 | 0.835 | 0.694 |
| A42 | 0.177 | 0.282 | 0.135 | 0.596 | 0.780 | 0.611 |
| B42 | 0.159 | 0.328 | 0.130 | 0.608 | 0.707 | 0.556 |
| Perch-MLP | 0.275 | 0.402 | 0.119 | 0.705 | 0.725 | 0.624 |
| Fusion | 0.285 | 0.401 | 0.098 | 0.725 | 0.719 | 0.586 |

## 结论（5,000 次录音级 Bootstrap，BH 校正）
- Perch-MLP 在 DONG/PITI 显著优于 B42（cmAP +0.116/+0.074），POZO 不再领先（−0.012，CI 跨 0）；
- Fusion 相对 Perch 无稳定增益；POZO 略差且不稳健；
- A42−B42、M0−B42 在站点间方向不一致；
- **cmAP/AUROC 是排序指标，不可与 BirdCLEF Macro-F1 比较**；POZO 为低支持度探索性结论。
