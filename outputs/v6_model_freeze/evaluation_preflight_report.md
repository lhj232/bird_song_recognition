# 最终测试评估脚本预检报告

生成时间：2026-11-25 07:06 ｜ **本阶段未运行测试集推理**

## 1. 结论

- 测试评估脚本已就绪：`scripts/04_test_eval_ready.py`（默认干跑，需 `--confirm-run` 才推理）；
- 干跑校验通过：清理后测试集 **2444 条**、**169 个类别**、checkpoint 与标签映射均可解析；
- 协议与验证集完全同源（同一解码、同一窗口、同一指标函数、同一平均方式）。

## 2. 协议核对

| 要求 | 实现 | 状态 |
|---|---|---|
| 原始 OGG 在线解码 | `torchaudio.load(..., frame_offset, num_frames)` | ✅ |
| 32 kHz | 从 checkpoint 的 `config_snapshot.yaml` 读取并断言 `==32000` | ✅ |
| 5 秒窗口 | 断言 `clip_duration==5`，样本数 160000 | ✅ |
| LogMel 原配置 | 断言 `n_mels/n_fft/hop/win == 128/1024/320/1024` | ✅ |
| SpecAugment 关闭 | `model.eval()`；SpecAug 仅在 training 分支生效 | ✅ |
| 五窗口偏移 0/25/50/75/100% | `round(k*(L−n)/4), k=0..4` | ✅ |
| 概率算术平均 | `probs.mean(0)` | ✅ |
| 六项指标 | Acc / F1(182) / F1(present) / AUC(present) / wF1 / CE | ✅ |
| 录音级 Bootstrap | 2000 次，按录音重采样，A/B 共用索引 | ✅ |
| 不把窗口当独立样本 | 统计单位=录音（每录音 1 个平均概率向量） | ✅ |

## 3. 与既有脚本的关系

- `final_evaluation/01_unified_eval.py` 只做**概率复用**（不解码），不能直接用于测试集；
- `scripts/v5/run_fa2_eval.py` 会解码并评估，但写死了 val 划分与输出目录；
- 因此新增 `04_test_eval_ready.py` 作为**唯一的测试入口**，避免误用验证集脚本跑测试集。

## 4. 运行前检查清单

- [ ] 已确认 `test_quarantine_manifest.csv` 的 3 条排除；
- [ ] 已确认将报告 `Macro-F1(182)` 与 `Macro-F1(169 present)` 两种口径；
- [ ] 已确认只跑一次、且不据测试结果调参；
- [ ] 执行命令：`python outputs/v6_model_freeze/scripts/04_test_eval_ready.py --checkpoints B42 --confirm-run`

