# V5 182 类 db70 单方案 PI 缓存构建准备报告

生成时间：2026-11-22 ｜ 性质：新增脚本 + 300 条 probe 验证（**未构建全量、未启动训练**）

---

## 0. 结论速览

| 项 | 状态 |
|---|---|
| 新脚本 | ✅ `scripts/v5/build_pi_cache_single.py`（独立新增，未改任何既有脚本） |
| 182 类波形缓存 | ✅ **本次新建**（原缺失）：`outputs/wave_cache_v5_182cls`，24459/24459，0 失败，7.29 GB，1.6 分钟 |
| 300 条 probe | ✅ `outputs/topology_pi_v5_182cls_probe`：300/300，0 失败，7.3 秒 |
| 映射 / 数值 / 完整性 | ✅ 7 组检查全部 PASS（含与 20 类缓存的逐值等价性） |
| probe 是否可被训练加载 | ✅ **不可**（无 `DONE`，`complete=False`，`TopologyStore` 实测拒绝） |
| 全量构建条件 | ✅ **具备**（预计 3–9 分钟，约 95.5 MB）——**等你确认后才执行** |

---

## 1. 新增脚本

路径：`scripts/v5/build_pi_cache_single.py`（新增文件，未修改 `build_pi_cache.py` / `run_pi_ablation.py` / 任何 V1–V4 代码）

### 1.1 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | `configs/v5/base_182.yaml` | 配置来源（前端与拓扑参数、采样率、裁剪） |
| `--wave_cache` | 取配置里的 `data.wave_cache_dir` | 波形缓存根目录（必须是 int16、crop=head、complete=True） |
| `--out` | **必填** | 输出目录；**已存在则直接退出，绝不覆盖** |
| `--workers` | 6 | 进程数（spawn） |
| `--probe_n` | 0 | >0 时只处理前 N 条（**probe 模式，不写 DONE**） |
| `--truncate_db` | 70.0 | 逐样本相对最大值截断（dB）；182 类用 70.0 |

### 1.2 关键保证

1. **音频口径与训练一致**：不重新解码 OGG，直接从 int16 波形缓存读 5 秒片段 → PI 与模型输入严格同源。
2. **不覆盖**：输出目录存在即退出。
3. **不掩盖失败**：失败样本写入 `failed.json` 并从 `index.json` 剔除；**从不补零、不伪造**。若有失败，`pi.npy` 会被压缩成"仅成功行"，保证 `index` 仍是 `0..n_ok-1` 的双射（与 `TopologyStore` 的校验规则一致）。
4. **可中断识别**：启动时写 `_INCOMPLETE`，成功结束才删除；中断后目录会保留该标记。
5. **DONE 的门槛**：只有 **`probe_n==0`（全量）且零失败且行数等于波形缓存总数** 时，才写 `DONE` 且 `complete=True`；probe 只写 `PROBE_ONLY`。
6. **完整性自检**：写 DONE 前检查形状、index 双射、NaN/Inf、值域；任一失败则写 `INTEGRITY_FAILED.txt` 并退出。
7. **单样本自检**：先在本进程跑第 1 条，避免 `Pool` 因 worker 崩溃而静默挂起（此前踩过）。

---

## 2. 使用的配置（严格按任务要求）

| 项 | 值 | 来源 |
|---|---|---|
| 数据集 | 182 类全量（`class_subset_file: null`） | `base_182.yaml` |
| sample_rate | 32,000 | `data.sample_rate` |
| clip_duration | 5.0 s | `data.clip_duration` |
| crop | head（前 5 秒） | `data.crop` + 波形缓存 |
| n_mels / n_fft / hop / win | 128 / 1024 / 320 / 1024 | `frontend` |
| truncate_db | **70.0** | 命令行默认（逐样本相对最大值） |
| PI resolution | 32 | `topology_v3.yaml → representation.resolution` |
| PI 形状 | **2 × 32 × 32**（H0+H1） | `persistent_homology.homology_dims = [0,1]` |
| 存储精度 | **float16** | 脚本固定 |
| 输入波形缓存 | `outputs/wave_cache_v5_182cls` | 任务指定 |
| 输出 PI 缓存 | `outputs/topology_pi_v5_182cls`（全量） | 任务指定 |

---

## 3. 前置步骤：182 类波形缓存（原缺失，本次新建）

预检查时确认 `outputs/wave_cache_v5_182cls` **不存在**，而它是 PI 的必要输入。因此先用**既有脚本、未做任何修改**构建：

```bat
python scripts\v5\build_wave_cache.py --config configs\v5\base_182.yaml ^
    --out outputs\wave_cache_v5_182cls --workers 12
```

实测：**24,459 / 24,459 成功，0 失败，7.29 GB，耗时 1.6 分钟**（吞吐 271 样本/秒）。
产物：`wave.npy (24459, 160000) int16` + `index.json` + `meta.json` + `DONE` + `failed.json`（空）。

> 说明：这一步耗时/磁盘都超出"只做 PI"的字面范围，但没有它就无法按"PI 与训练音频同源"的要求构建 PI。若你不希望保留，可后续删除（本次未删任何文件）。

---

## 4. Probe 运行结果（300 条）

```bat
python scripts\v5\build_pi_cache_single.py --config configs\v5\base_182.yaml ^
    --wave_cache outputs\wave_cache_v5_182cls ^
    --out outputs\topology_pi_v5_182cls_probe --probe_n 300 --workers 6
```

| 项 | 结果 |
|---|---|
| 处理样本 | 300 / 300 |
| 失败 | **0** |
| 耗时 | **7.3 秒**（44.5 条/秒，含进程启动） |
| 平均被截断像素比例 | **0.1241**（db70 生效） |
| 平均条形数（H0+H1） | 247.8 |
| PI 值域（前 256 行抽样） | **[0.0000, 1.0000]** |
| `meta.complete` | **False** |
| `DONE` | **未写**（正确） |
| `PROBE_ONLY` | 已写 |

产物（`outputs/topology_pi_v5_182cls_probe/`）：

```
pi.npy        1,228,928 B   (300, 2, 32, 32) float16
index.json        8,473 B   {filename: row}，300 条，行号 0..299
meta.json         1,827 B   variant/truncate_db/形状/口径/指纹/统计
failed.json           2 B   {}（空）
PROBE_ONLY          121 B   说明此目录不可训练加载
```

⚠️ 注意：`--probe_n 300` 取的是**按 filename 字典序的前 300 条**，只覆盖 `asbfly / ashdro1 / ashpri1` 三个类，
因此 probe 的 `mean_frac_clipped=0.1241` 与 `mean_bars=247.8` **只代表这 3 个类**，不代表 182 类整体。

---

## 5. 缓存格式（全量产物将与 probe 同结构）

```
outputs/topology_pi_v5_182cls/
├── pi.npy        float16 (N_ok, 2, 32, 32)   按 index 行号排列
├── index.json    {"<species>/<XCxxxx>.ogg": row, ...}   行号 0..N_ok-1 双射
├── meta.json     variant="db70", truncate_db=70.0, complete=true,
│                 n_ok / n_failed / n_dims / resolution / dtype,
│                 crop="head", sample_rate, clip_duration,
│                 source_wave_cache + 其 fingerprint,
│                 topology_cfg + frontend_cfg,
│                 mean_frac_clipped / mean_bars,
│                 sample_order_sha1（filename 字典序的成功样本）
├── failed.json   {filename: error}（全量应为空）
└── DONE          仅在全量、零失败、行数等于 24459 时写入
```

加载侧 `mambabird/v5/topology_store.py` 会强制校验：`DONE` 存在 → `meta.complete=True` → `pi.npy` 行数 == `index.json` 条数 → 行号是 `0..N-1` 双射 → 无 NaN/Inf。

---

## 6. 验证结果（7 组，全部 PASS）

| # | 检查 | 结果 |
|---|---|---|
| 1 | 目录结构：`pi/index/meta/failed/PROBE_ONLY` 齐全，**无 DONE**，`_INCOMPLETE` 已清除 | ✅ |
| 2 | `complete=False`、`probe_n=300`、`n_ok=300`、`n_failed=0`、`truncate_db=70.0`、`variant=db70`、`2×32`、fp16、无 NaN/Inf、值域 ⊂ [0,1] | ✅ |
| 3 | **filename ↔ 行号**：300 条、0..299 双射、顺序=字典序、全部存在于波形缓存、无重复 | ✅ |
| 4 | **SHA1 独立重算** 与 `meta.sample_order_sha1` 完全一致（`55ff4b00500363fc`）；波形缓存总数 24459；`source_wave_cache` 指向 182 类缓存 | ✅ |
| 5 | **db70 确实生效**：平均截断像素 12.4%；抽查 3 条，db70 与不截断的 PI 最大差 **0.252–0.488**；缓存值与独立重算最大差 **2.4e-4**（fp16 存储精度） | ✅ |
| 6 | **与 20 类 db70 缓存逐值等价**：3 个共有文件（barswa/…）最大差 **2.38e-4** → PI 与类别数无关 | ✅ |
| 7 | **训练侧拒绝 probe**：`TopologyStore` 抛 `RuntimeError: 拓扑缓存未完成（缺少 DONE 标记）` | ✅ |

第 6 组是最强的一致性证据：同一段 int16 音频、同一套参数，182 管线与 20 类实验用的缓存逐值一致（差异仅 fp16 舍入），说明 182 类缓存与既有实验**口径完全相同**。

---

## 7. 是否具备全量构建条件

**具备。** 依据：
- 波形缓存已完整（24459/24459，`DONE`，`complete=True`）；
- 脚本在 300 条上零失败、映射/数值/完整性全通过；
- 磁盘：全量 PI 约 **95.5 MB**（24459 × 2×32×32 × 2 B），当前 D: 剩余 **74.9 GB**；
- 预计耗时 **3–9 分钟**（probe 含启动开销为 44.5 条/秒 → 上限约 9 分钟；按 20 类实测 PI 吞吐 ~127 个/秒推算约 3–4 分钟）。

全量命令（**等确认后**再执行）：

```bat
conda activate mamba
cd /d D:\Projects\MambaBird
set PYTHONIOENCODING=utf-8
python scripts\v5\build_pi_cache_single.py --config configs\v5\base_182.yaml ^
    --wave_cache outputs\wave_cache_v5_182cls ^
    --out outputs\topology_pi_v5_182cls --workers 6
```

成功判据：末尾打印 `[完成] 全量 24459 条，零失败 → 已写 DONE（complete=True）`，
且目录内出现 `DONE`、`meta.complete=true`、`n_ok=24459`、`n_failed=0`。

---

## 8. 合规声明

- **未构建全量 PI 缓存**（只建了 300 条 probe），**未启动任何训练**。
- 未修改 V1–V4 代码、未修改 `build_pi_cache.py` / `run_pi_ablation.py`、未修改 `base_182.yaml`（仍指向 `outputs/topology_pi_v5_182cls`）。
- 未覆盖任何已有缓存：20 类 wave/PI 缓存时间戳保持原值（1:02、9:49、23:58、10-27）。
- 未删除任何文件。
- 新增文件仅三处：`scripts/v5/build_pi_cache_single.py`、`outputs/wave_cache_v5_182cls/`（任务指定的必要输入）、`outputs/topology_pi_v5_182cls_probe/`、以及本报告。

**当前状态：等待你确认后，才执行 24459 条全量构建。**
