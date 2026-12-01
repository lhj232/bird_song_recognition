<template>
  <div class="rt">
    <div class="rt-head">
      <h4>
        识别时间轴
        <span class="viz-hint">按模型实际处理的窗口划分</span>
      </h4>
      <span v-if="!hasWindows" class="viz-meta">该记录未保存逐窗口结果</span>
    </div>

    <div ref="waveEl" class="viz wave" />

    <div v-if="hasWindows" class="rt-chips">
      <button
        v-for="row in rows"
        :key="row.index"
        class="chip"
        :class="{ on: row.index === sel, diff: row.agree === false, low: row.low }"
        :title="`第 ${row.index + 1} 段 ${row.start.toFixed(1)}–${row.end.toFixed(1)}s`"
        @click="select(row.index)"
      >
        {{ row.index + 1 }}
      </button>
    </div>

    <el-table
      v-if="hasWindows"
      :data="rows"
      size="small"
      :row-class-name="rowClass"
      highlight-current-row
      @row-click="(r: any) => select(r.index)"
      style="margin-top: 8px"
    >
      <el-table-column label="段" width="52">
        <template #default="{ row }">{{ row.index + 1 }}</template>
      </el-table-column>
      <el-table-column label="时间" width="118">
        <template #default="{ row }">{{ row.start.toFixed(1) }}–{{ row.end.toFixed(1) }}s</template>
      </el-table-column>
      <el-table-column v-for="m in cols" :key="m.model" :label="m.name" min-width="180">
        <template #default="{ row }">
          <span>{{ row.per[m.model]?.top5?.[0]?.label ?? '—' }}</span>
          <span class="score">{{ row.per[m.model]?.top5?.[0] ? (row.per[m.model].top5[0].confidence * 100).toFixed(0) + '%' : '' }}</span>
        </template>
      </el-table-column>
      <el-table-column label="状态" width="110">
        <template #default="{ row }">
          <el-tag v-if="row.low" type="warning" size="small" effect="plain">低分需复核</el-tag>
          <el-tag v-else-if="row.agree === false" type="danger" size="small" effect="plain">两模型不一致</el-tag>
          <el-tag v-else type="success" size="small" effect="plain">一致</el-tag>
        </template>
      </el-table-column>
    </el-table>

    <div v-if="hasWindows && current" class="rt-detail">
      <div class="rt-detail-head">
        <b>第 {{ current.index + 1 }} 段</b>
        <span class="viz-meta">{{ current.start.toFixed(2) }}–{{ current.end.toFixed(2) }} s</span>
        <el-button v-if="file" size="small" :icon="VideoPlay" @click="play">试听本段</el-button>
        <span v-if="playing" class="viz-meta">播放中…</span>
      </div>
      <div class="rt-top5" :style="{ gridTemplateColumns: `repeat(${Math.min(3, cols.length)}, minmax(0, 1fr))` }">
        <div v-for="m in cols" :key="m.model">
          <h5>{{ m.name }} Top-5</h5>
          <ol class="top5">
            <li v-for="t in current.per[m.model]?.top5 || []" :key="t.label">
              <span class="lb">{{ t.label }}</span>
              <span class="sc">{{ (t.confidence * 100).toFixed(1) }}%</span>
            </li>
          </ol>
        </div>
      </div>
      <p class="viz-meta">
        分数为模型输出（softmax），未做概率校准，仅用于相对比较。
        <span v-if="timing">本段：{{ timing }}</span>
      </p>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import { VideoPlay } from '@element-plus/icons-vue'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{
  analysis: any
  results?: any[]
  config?: { window_seconds?: number; hop_seconds?: number }
  file?: File | null
}>()
const emit = defineEmits<{ (e: 'select', w: { start: number; end: number; index: number }): void }>()

const waveEl = ref<HTMLElement>()
const waveChart = useECharts(waveEl)
const sel = ref(0)
const playing = ref(false)
const duration = computed(() => Number(props.analysis?.info?.duration) || 0)

const cols = computed(() => (props.results || [])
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
})

const current = computed(() => rows.value[sel.value])

const timing = computed(() => (props.results || [])
  .filter((r: any) => !r.error && r.inference_ms)
  .map((r: any) => `${r.display_name || r.model} ${Math.round(r.inference_ms)} ms`)
  .join(' · '))

function rowClass({ row }: any) {
  return row.index === sel.value ? 'is-sel' : ''
}

function select(i: number) {
  sel.value = i
  const r = rows.value[i]
  emit('select', { index: i, start: r.start, end: r.end })
  drawWave()
}

function drawWave() {
  const a = props.analysis
  if (!a) return
  const wf = a.waveform?.[0] || a.waveform
  if (!Array.isArray(wf) || !wf.length) return
  const dur = duration.value || 1
  const data = wf.map((v: number, i: number) => [(i * dur) / Math.max(1, wf.length - 1), v])
  const win = rows.value[sel.value]
  const markArea = win
    ? { silent: true, itemStyle: { color: 'rgba(47,187,107,0.18)' },
        data: [[{ xAxis: win.start }, { xAxis: win.end }]] }
    : undefined
  const starts = rows.value.map((r: any) => ({ xAxis: r.start }))
  waveChart.setOption({
    animation: false,
    grid: { left: 52, right: 16, top: 10, bottom: 34 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'value', name: '时间 (s)', nameLocation: 'end', min: 0, max: dur,
             axisLabel: { color: '#55655d', fontSize: 10 }, splitLine: { show: false } },
    yAxis: { type: 'value', axisLabel: { color: '#55655d', fontSize: 10 } },
    series: [{
      type: 'line', showSymbol: false, sampling: 'lttb', data,
      lineStyle: { width: 0.8, color: '#2b6cb0' },
      markArea,
      markLine: { silent: true, symbol: 'none', label: { show: false },
                  lineStyle: { color: '#9fb3a8', width: 1, type: 'dashed' }, data: starts },
    }],
  } as EChartsOption)
}

/* ---------- 试听：本地解码，不修改原始音频 ---------- */
let ctx: AudioContext | null = null
let buf: AudioBuffer | null = null
async function play() {
  if (!props.file) return
  try {
    if (!ctx) ctx = new AudioContext()
    if (!buf) buf = await ctx.decodeAudioData(await props.file.arrayBuffer())
    const r = rows.value[sel.value]
    const pad = 1.0
    const s = Math.max(0, r.start - pad)
    const e = Math.min(buf.duration, r.end + pad)
    const src = ctx.createBufferSource()
    src.buffer = buf
    src.connect(ctx.destination)
    src.onended = () => { playing.value = false }
    playing.value = true
    src.start(0, s, e - s)
  } catch (e) {
    playing.value = false
  }
}

onMounted(() => { drawWave(); if (rows.value.length) select(0) })
watch(() => props.analysis, () => { drawWave(); select(0) })
watch(() => props.results, () => { drawWave(); select(0) })
onBeforeUnmount(() => { ctx?.close(); ctx = null; buf = null })
</script>

<style scoped>
.rt { margin-top: 18px; }
.rt-head {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 10px; flex-wrap: wrap;
}
.rt-head h4 {
  margin: 0 0 8px; font-size: 14px; color: var(--mb-green-800);
  display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap;
}
.viz { width: 100%; }
.viz.wave { height: 140px; }
.viz-hint { font-weight: 400; font-size: 12px; color: #8a9a90; }
.viz-meta { font-size: 11.5px; color: #7b8b82; margin: 2px; }
.rt-chips { display: flex; gap: 6px; flex-wrap: wrap; margin: 6px 0 2px; }
.chip {
  min-width: 34px; height: 26px; padding: 0 8px; border-radius: 13px;
  border: 1px solid #cfdcd4; background: #f7faf8; color: #4b5b53;
  font-size: 12px; cursor: pointer; line-height: 24px;
}
.chip.on { background: #2f8062; border-color: #2f8062; color: #fff; }
.chip.diff { border-color: #d9822b; }
.chip.low { border-style: dashed; }
.rt-detail { margin-top: 10px; }
.rt-detail-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.rt-top5 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 6px; }
.top5 { margin: 4px 0 0; padding-left: 18px; font-size: 12.5px; color: #3d4b44; }
.top5 li { display: flex; justify-content: space-between; gap: 8px; padding: 1px 0; }
.score { margin-left: 6px; color: #7b8b82; font-size: 12px; }
h5 { margin: 6px 0 2px; font-size: 12.5px; color: #4b5b53; }
</style>
