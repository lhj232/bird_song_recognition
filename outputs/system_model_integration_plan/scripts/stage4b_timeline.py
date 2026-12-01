# -*- coding: utf-8 -*-
"""RecognitionTimeline：把写死的 FA2/M0 两列改为按所选模型动态生成，样式不变。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\components\RecognitionTimeline.vue")
t = p.read_text(encoding="utf-8")

old_cols = """      <el-table-column label="V5-FA2-LNRF" min-width="180">
        <template #default="{ row }">
          <span>{{ row.fa?.label ?? '—' }}</span>
          <span class="score">{{ row.fa ? (row.fa.confidence * 100).toFixed(0) + '%' : '' }}</span>
        </template>
      </el-table-column>
      <el-table-column label="V5-M0-SpecAug" min-width="180">
        <template #default="{ row }">
          <span>{{ row.m0?.label ?? '—' }}</span>
          <span class="score">{{ row.m0 ? (row.m0.confidence * 100).toFixed(0) + '%' : '' }}</span>
        </template>
      </el-table-column>"""
new_cols = """      <el-table-column v-for="m in cols" :key="m.model" :label="m.name" min-width="180">
        <template #default="{ row }">
          <span>{{ row.per[m.model]?.top5?.[0]?.label ?? '—' }}</span>
          <span class="score">{{ row.per[m.model]?.top5?.[0] ? (row.per[m.model].top5[0].confidence * 100).toFixed(0) + '%' : '' }}</span>
        </template>
      </el-table-column>"""
assert old_cols in t, "columns block missing"
t = t.replace(old_cols, new_cols, 1)

old_detail = """      <div class="rt-top5">
        <div>
          <h5>V5-FA2-LNRF Top-5</h5>
          <ol class="top5">
            <li v-for="t in current.faTop5" :key="t.label">
              <span class="lb">{{ t.label }}</span>
              <span class="sc">{{ (t.confidence * 100).toFixed(1) }}%</span>
            </li>
          </ol>
        </div>
        <div>
          <h5>V5-M0-SpecAug Top-5</h5>
          <ol class="top5">
            <li v-for="t in current.m0Top5" :key="t.label">
              <span class="lb">{{ t.label }}</span>
              <span class="sc">{{ (t.confidence * 100).toFixed(1) }}%</span>
            </li>
          </ol>
        </div>
      </div>"""
new_detail = """      <div class="rt-top5" :style="{ gridTemplateColumns: `repeat(${Math.min(3, cols.length)}, minmax(0, 1fr))` }">
        <div v-for="m in cols" :key="m.model">
          <h5>{{ m.name }} Top-5</h5>
          <ol class="top5">
            <li v-for="t in current.per[m.model]?.top5 || []" :key="t.label">
              <span class="lb">{{ t.label }}</span>
              <span class="sc">{{ (t.confidence * 100).toFixed(1) }}%</span>
            </li>
          </ol>
        </div>
      </div>"""
assert old_detail in t, "detail block missing"
t = t.replace(old_detail, new_detail, 1)

old_logic = """const fa = computed(() => (props.results || []).find((r: any) => r.model?.includes('fa2') && !r.error))
const m0 = computed(() => (props.results || []).find((r: any) => r.model?.includes('m0') && !r.error))
const hasWindows = computed(() => !!(fa.value?.windows?.length || m0.value?.windows?.length))

const rows = computed(() => {
  const wFa = fa.value?.windows || []
  const wM0 = m0.value?.windows || []
  const n = Math.max(wFa.length, wM0.length)
  const out = []
  for (let i = 0; i < n; i++) {
    const a = wFa[i]
    const b = wM0[i]
    const base = a || b
    const faT = a?.top5?.[0]
    const m0T = b?.top5?.[0]
    out.push({
      index: i,
      start: base?.start ?? 0,
      end: base?.end ?? 0,
      fa: faT,
      m0: m0T,
      faTop5: a?.top5 || [],
      m0Top5: b?.top5 || [],
      agree: faT && m0T ? faT.label === m0T.label : undefined,
      low: Math.max(faT?.confidence ?? 1, m0T?.confidence ?? 1) < 0.3,
    })
  }
  return out
})"""
new_logic = """const cols = computed(() => (props.results || [])
  .filter((r: any) => !r.error && (r.windows?.length || r.top5?.length))
  .map((r: any) => ({ model: r.model, name: r.display_name || r.model, windows: r.windows || [] })))

const hasWindows = computed(() => cols.value.some((c) => c.windows.length))

const rows = computed(() => {
  const base = cols.value.find((c) => c.windows.length)?.windows || []
  return base.map((w: any, i: number) => {
    const per: Record<string, any> = {}
    for (const c of cols.value) if (c.windows[i]) per[c.model] = c.windows[i]
    const tops = Object.values(per).map((x: any) => x.top5?.[0]).filter(Boolean)
    const labels = new Set(tops.map((x: any) => x.label))
    return {
      index: i,
      start: w.start ?? 0,
      end: w.end ?? 0,
      per,
      agree: tops.length > 1 ? labels.size === 1 : undefined,
      low: tops.length ? Math.max(...tops.map((x: any) => x.confidence ?? 0)) < 0.3 : false,
    }
  })
})"""
assert old_logic in t, "logic block missing"
t = t.replace(old_logic, new_logic, 1)

old_timing = """const timing = computed(() => {
  const parts = []
  if (fa.value?.inference_ms) parts.push(`FA2 ${Math.round(fa.value.inference_ms)} ms`)
  if (m0.value?.inference_ms) parts.push(`M0 ${Math.round(m0.value.inference_ms)} ms`)
  return parts.join(' · ')
})"""
new_timing = """const timing = computed(() => (props.results || [])
  .filter((r: any) => !r.error && r.inference_ms)
  .map((r: any) => `${r.display_name || r.model} ${Math.round(r.inference_ms)} ms`)
  .join(' · '))"""
assert old_timing in t, "timing block missing"
t = t.replace(old_timing, new_timing, 1)

p.write_text(t, encoding="utf-8")
print("RecognitionTimeline patched (dynamic columns)")
