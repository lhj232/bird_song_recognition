# V3 mCAF 研究状态

更新日期：2026-11-28
状态：**V3 已归档完成；等待人工确认，不追加训练/测试。**

---

## 1. 当前阶段

| 项目 | 状态 |
|---|---|
| V3 mCAF 正式实验 | ✅ 已完成（A/B/C × seeds 42/43/44，9 runs） |
| 统计审计 | ✅ 已完成（`audit/V3_statistics_audit.md`） |
| 候选冻结 | ✅ 已完成（C；`final_freeze/V3_final_freeze_manifest.json`） |
| 最终测试集评估 | ✅ 已完成（仅 C42/C43/C44，各一次） |
| 归档材料 | ✅ 已完成（本目录 5 份文档） |
| V3 后续训练/测试 | ⛔ 不再追加 |

---

## 2. 模型状态

| 组 | 角色 | 验证集 | 测试集 | 备注 |
|---|---|---|---|---|
| A（LogMel） | 固定前端基线 | ✅ 完成（38.54±0.30%） | ❌ 未评估 | 未授权测试 |
| B（自由滤波器） | 简化备选 | ✅ 完成（41.86±1.38%） | ❌ 未评估 | checkpoint/配置/日志保留 |
| C（mCAF+Sinkhorn） | **最终候选** | ✅ 完成（42.40±0.57%） | ✅ 完成（42.68±0.10%） | 按预注册规则选出 |

- 候选 C 的 C42/C43/C44 已冻结；
- B 未删除、未修改、未重训、未测试；
- A/B 的测试集评估不在本次授权范围。

---

## 3. 结论状态

1. C 按“3 seeds 验证 Macro-F1 均值最高”规则选为候选；
2. 验证集 C−A +3.86 pp（CI [2.64,5.08]），C−B +0.54 pp（CI [−2.34,3.42]，p=0.505）；
3. 测试集 C 的 Macro-F1 42.68±0.10%，但 A/B 未测试，不能做测试集三组比较；
4. **Sinkhorn 约束的独立性能收益未被证明**；
5. C−B 未做等效性检验，不能称 B 与 C 统计等价；
6. 低 SNR、V4、A/B 测试均未启动，未写成已完成成果。

---

## 4. 未启动/未完成

| 项目 | 状态 |
|---|---|
| 低 SNR（白/粉红，20/10/5/0 dB） | 未启动 |
| A/B 测试集评估 | 未授权、未执行 |
| V4 动态拓扑收缩 | 未启动 |
| V8 | 未启动 |
| 约束强度/初始化/滤波器数量消融 | 未执行 |
| 真实野外噪声/跨数据集验证 | 未执行 |
| mCAF Web 集成 | 未执行 |

---

## 5. 保护状态

- 原始 9 次正式训练的 `test_evaluated=false` 未修改；
- 最终测试 3 个 run 的 `test_evaluated=true` 仅记录在 `final_test/status.json`；
- V5/V6/V7 的代码、权重、配置、报告未被修改；
- 数据集、划分、类别映射、预处理配置未被修改；
- 冻结后核心目录修改文件数：0（见 `final_archive/integrity_data.json`）。

---

## 6. 文件入口

- 归档报告：`final_archive/V3_mCAF_final_archive_report.md`
- 大创摘要：`final_archive/V3_mCAF_project_summary.md`
- 复现说明：`final_archive/V3_reproduction_guide.md`
- 完整性核查：`final_archive/V3_archive_integrity_check.md`
- 最终测试报告：`final_test/V3_final_test_report.md`
- 冻结清单：`final_freeze/V3_final_freeze_manifest.json`
- 统计审计：`audit/V3_statistics_audit.md`

---

## 7. 当前停止点

V3 正式实验、审计、冻结、测试、归档均已完成。

**不自动启动 V4、低 SNR 或任何新实验；等待人工确认后再进入下一阶段。**
