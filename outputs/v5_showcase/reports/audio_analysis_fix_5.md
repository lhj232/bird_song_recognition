# 特征面板再次简化（第 5 轮）

时间：2026-11-23 23:06–23:20

---

## 1. 三张图为什么画不出来（真正的根因）

上一版 `reload()` 的执行顺序是：

```ts
data.value = r          // 此时 loading 仍为 true
await nextTick()
draw()                  // ← chart 容器还没被渲染
```

模板是 `v-if="loading"` → `v-else-if="error"` → `v-else`，
只要 `loading` 还是 `true`，`v-else` 分支（含所有图表容器）**根本不在 DOM 里**，
`nextTick()` 等到的仍然是"正在计算…"那一帧 → `ref` 为 `undefined` → `setOption` 空操作 → 图永远是空白。

**修复**：先 `loading.value = false`，再 `await nextTick()`，最后绘制。顺序改对后容器必然已挂载。

---

## 2. 按你的要求做的删减

| 内容 | 处理 |
|---|---|
| 「原始特征 / LNRF 修正量 / 修正后特征」三张图 | **删除**（改为只保留一张「LNRF 修正量」） |
| `LNRF 强度 β 2.52` | **删除** |
| `修正量 / 原特征 46%` | **删除** |
| `修正范围 0.0 ~ 40.9 dB` | **删除** |
| 「各通道强度 / 各时刻强度」两张小图 | **删除**（同样是渲染时序受害者，且信息冗余） |

现在每个模型只有**一张热图**：

- **V5-M0-SpecAug** → 「Mamba 时序特征」，说明：`越亮＝该通道在该时刻响应越强`
- **V5-FA2-LNRF** → 「LNRF 修正量」，说明：`红＝增强，蓝＝减弱`

---

## 3. 字号/格式与上方图表统一

复用与 `AnalysisCharts.vue` **完全相同**的样式值：

| 元素 | 规格 |
|---|---|
| 区块标题 `h4` | 14px，`var(--mb-green-800)`，底部 8px |
| 标题旁说明 `viz-hint` | 12px，`#8a9a90` |
| 图下说明 `viz-meta` | 11.5px，`#7b8b82` |
| 图表高度 | `.viz.tall` = 340px（与 Log-Mel / STFT 一致） |
| 坐标轴字号 | 10px，`#55655d`；轴线 `#c5d4cb` |

---

## 4. 面板最终形态

```
模型特征    仅展示模型看到的特征，不影响识别结果
[V5-FA2-LNRF ▾] [第 1 段 · 0.0–5.0 s ▾] [刷新]

┌────────────────────────────┐
│  LNRF 修正量（单张热图）      │
└────────────────────────────┘
LNRF 对特征的修正量 · 红＝增强，蓝＝减弱 · 126 个时间点 × 128 个频带
```

---

## 5. 验证

| 项 | 结果 |
|---|---|
| `vue-tsc --noEmit` | **8 个错误**（与基线一致，无新增） |
| 残留的多图/统计代码 | `faXEl`/`faREl`/`faPEl`/`chEl`/`tpEl`/`mf-stats` 均为 **0 处** |
| 渲染顺序 | `loading=false` → `nextTick()` → `draw()`（容器已挂载） |

---

## 6. 生效

- 前端：vite dev 自动热更新，**Ctrl+F5** 一次。
- 后端：若尚未重启，需重启一次以加载 `/api/audio/features`：
  ```powershell
  cd D:\Projects\MambaBird\web_app
  uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```
