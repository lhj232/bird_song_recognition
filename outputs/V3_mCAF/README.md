# V3 mCAF 研究目录

本目录为 V3（Manifold-Constrained Acoustic Filterbank）新增研究，独立于 V5/V6/V7。

## 结构

```
research/V3_mCAF/
  models/sinkhorn.py     矩形 OT 的 log-domain Sinkhorn、Mel 初始化、自由滤波器
  models/mcaf.py         MCAFFrontend、可微 SpecAugment、V3LogMelModel、MCAFModel
  scripts/train_v3.py    A/C 训练入口（从零训练，不使用 V2 checkpoint）
  scripts/eval_v3.py     五窗口验证集评估（可选合成噪声）
  scripts/run_unit_tests.py
  tests/                 6 个单元测试
  configs/               预留

outputs/V3_mCAF/
  audit/                 第一阶段审计
  mcaf_math_design.md    数学设计定稿
  runs/                  A/C 训练产物
  logs/                  训练日志
  metrics/               单元测试、前端探测、评估结果
```

## 关键约定

- 训练只使用 train/val；test 未评估。
- A=LogMel、B=自由滤波器、C=mCAF+Sinkhorn；D（能量正则）已论证取消；E（LEAF）依赖不可用。
- 所有模型从零训练，不使用现有 B42 的 V2 初始化。
- mCAF 输出 `(B,1,128,501)`，dB 语义与 `AmplitudeToDB(stype="power")` 一致。


## 阶段产物

- `V3_phase2_report.md`：第二阶段完整报告
- `V3_readiness_decision.md`：是否进入正式实验的判定
- `V3_pilot_results.csv`：Smoke/Pilot 汇总
- `mcaf_math_design.md`：数学设计
- `audit/V3_project_audit.md`：第一阶段审计
