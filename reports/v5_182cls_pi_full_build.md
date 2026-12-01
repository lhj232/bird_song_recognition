# V5 182 类全量 db70 Persistence Image 缓存 — 构建报告

生成时间：2026-11-22 ｜ 性质：全量构建 + 独立强制检查（**未启动训练、未跑测试集评估**）

---

## 0. 结论

**构建成功，全部强制检查通过，已满足 182 类模型训练的缓存要求。**

| 项 | 结果 |
|---|---|
| 成功 / 失败 | **24,459 / 0** |
| 总耗时 | **180.2 秒（3.00 分钟）**，脚本内部计 175.7 s |
| `pi.npy` | 100,184,192 B（**95.5 MB**），`(24459, 2, 32, 32)` **float16** |
| 截断 | `db70`（`truncate_db=70.0`），平均被截断像素 **11.42%**，平均条形数 252.0 |
| 全量扫描 | NaN/Inf = **0**，值域 **[0.0000, 1.0000]** |
| 标记 | `DONE` 存在、`_INCOMPLETE` 不存在、`complete=true`、`failed.json={}` |
| SHA1 | `44927da4430e89cf…`（独立重算 = meta 值） |
| TopologyStore | **加载成功**（len 24459、shape (2,32,32)、get() 正常、缺失即 KeyError） |

---

## 1. 实际执行命令

```bat
conda activate mamba
cd /d D:\Projects\MambaBird
set PYTHONIOENCODING=utf-8

python scripts\v5\build_pi_cache_single.py --config configs\v5\base_182.yaml --wave_cache outputs\wave_cache_v5_182cls --out outputs\topology_pi_v5_182cls --workers 6
```

前置确认（构建前）：`outputs\topology_pi_v5_182cls` **不存在**（未覆盖任何东西）；
输入 `outputs\wave_cache_v5_182cls` 存在且 `n_ok=24459, complete=True, crop=head, dtype=int16, 每条 160000 点`。

---

## 2. 时间

| 项 | 值 |
|---|---|
| 开始 | **2026-11-22 12:25:04** |
| 结束 | **2026-11-22 12:28:04** |
| 总耗时 | **180.2 秒 = 3.00 分钟** |
| 脚本内部 `meta.wall_seconds` | 175.7 s |
| 吞吐 | 稳态约 **140.5 条/秒**（24459/175.7） |

---

## 3. 成功数 / 失败数

- 成功 **24,459**
- 失败 **0**（`failed.json` 内容为 `{}`）
- 未出现任何异常、无中断、无重跑

---

## 4. PI 文件

| 项 | 值 |
|---|---|
| 路径 | `outputs/topology_pi_v5_182cls/pi.npy` |
| 大小 | **100,184,192 字节**（= 24459×2×32×32×2 + 128 头，与理论值**逐字节相等**） |
| shape | **(24459, 2, 32, 32)** |
| dtype | **float16** |
| 目录总大小 | 96.25 MB（含 index.json 736,600 B / meta 1,829 B / failed 2 B / DONE 6 B） |

---

## 5. db70 参数与实际截断统计

| 项 | 值 |
|---|---|
| `variant` | `db70` |
| `truncate_db` | **70.0**（逐样本相对最大值：`max(lm, lm.max() − 70 dB)`） |
| 平均被截断像素比例 | **0.1142（11.42%）** |
| 平均条形数（H0+H1） | **252.0** |
| 前端口径 | `n_mels=128, n_fft=1024, hop=320, win=1024, sr=32000, clip=5.0, crop=head` |
| PI 参数 | `n_dims=2, resolution=32, homology_dims=[0,1]`；图像内部归一化 → 每张 PI ∈ [0,1] |

与 20 类实验口径一致（同一前端、同一拓扑配置、同一 db70 定义）。

---

## 6. index 双射与样本顺序检查

| 检查 | 结果 |
|---|---|
| `index.json` 条数 | **24,459** |
| 行号范围 | **0 … 24458**，唯一值 24,459 个 |
| filename 唯一性 | 24,459 个，无重复 |
| 一一映射 | ✅（filename 与 row 双向唯一） |
| 与波形缓存 filename 集合 | ✅ 完全相同 |
| **与波形缓存的 filename→行号 映射** | ✅ **逐条相同**（两者都是 filename 字典序） |
| probe 的 300 条行号 | ✅ 与正式缓存完全一致（probe 可平滑过渡到全量） |

---

## 7. SHA1 与指纹

| 项 | 值 |
|---|---|
| `meta.sample_order_sha1` | `44927da4430e89cf…` |
| 独立重算（按 index 顺序拼接 filename） | **完全一致** |
| `source_wave_cache` | `…\outputs\wave_cache_v5_182cls`（指向正确） |
| `source_wave_cache_fingerprint` | 与波形缓存 `meta.json` 的 fingerprint **一致** |

---

## 8. 完整性标记

| 项 | 结果 |
|---|---|
| `DONE` 存在且内容为 `done` | ✅ |
| `_INCOMPLETE` 不存在 | ✅（成功结束后已清除） |
| `INTEGRITY_FAILED.txt` 不存在 | ✅ |
| `meta.complete` | **true** |
| `meta.n_ok` / `n_failed` | 24459 / **0** |
| `failed.json` | `{}`（空） |

---

## 9. TopologyStore 加载验证（训练侧同一入口）

| 检查 | 结果 |
|---|---|
| `TopologyStore(路径)` 构造 | ✅ 成功（内部校验 DONE / complete / 行数==index / 行号双射 / 无 NaN） |
| `len(store)` | **24,459** |
| `store.shape` | **(2, 32, 32)** |
| `store.get(某 filename)` | ✅ 返回 `(2,32,32) float32`，数值有限 |
| 首尾 filename 可查 | ✅ |
| 缺失 filename | ✅ 抛 `KeyError`（不补零、不静默） |

---

## 10. 是否达到 182 类模型训练的缓存要求

**达到。** 逐条对应训练侧依赖：

1. `data.py` 需要 `wave_cache_v5_182cls`（DONE、complete、976/24459 全覆盖）→ ✅ 已有；
2. `train_v5.py` 需要 `topology.cache_dir` 通过 `TopologyStore` 校验 → ✅ 通过；
3. `base_182.yaml` 的 `topology.cache_dir` 正是 `outputs/topology_pi_v5_182cls` → ✅ **配置无需改动**；
4. M1/M2 需要 `(2,32,32)` 的 PI 与 `TopologyEncoder(embed_dim=128)` 兼容 → ✅；
5. M0 不需要 PI → ✅；
6. `on_missing: exclude` 下若有个别样本缺失会被三臂一致剔除 → 但本次 **0 失败**，不会剔除任何样本。

---

## 11. 其他产物未受影响

| 目录 | 最后修改（构建后复查） |
|---|---|
| `outputs/wave_cache_v5_20cls` | 2026-11-22 01:02:04（未变） |
| `outputs/topology_pi_v5_abl/db70` | 2026-11-22 09:49:47（未变） |
| `outputs/topology_cache`（V3 历史） | 2026-10-27 22:06:04（未变） |
| `outputs/topology_pi_v5_182cls_probe` | 保留（未删） |

磁盘：D: 剩余 **74.8 GB**。

---

## 12. 合规声明

- 未修改任何代码、配置或训练参数（`base_182.yaml` 仍指向本次输出路径，逐字未改）。
- 未修改 `build_pi_cache.py` / `run_pi_ablation.py` / V1–V4 代码。
- 未重新构建波形缓存（直接使用已完成的那份）。
- 未覆盖、未删除任何已有文件或缓存。
- **未启动任何模型训练，未运行测试集评估。**

**状态：缓存就绪，等待下一步训练指令。**
