<template>
  <el-collapse v-model="open" class="adv">
    <el-collapse-item name="adv">
      <template #title>
        <span class="adv-title">高级模型诊断 <span class="viz-hint">模型内部特征，仅供排查，不影响识别</span></span>
      </template>

      <div class="adv-controls">
        <el-select v-model="model" size="small" style="width: 180px" @change="reload">
          <el-option value="v5_fa2_lnrf" label="V5-FA2-LNRF" />
          <el-option value="v5_m0_specaug" label="V5-M0-SpecAug" />
        </el-select>
        <el-select v-model="winIdx" size="small" style="width: 150px" :disabled="windows.length <= 1" placeholder="默认窗口" @change="reload">
          <el-option v-for="w in windows" :key="w.index" :value="w.index"
                     :label="`第 ${w.index + 1} 段 · ${w.start.toFixed(1)}–${w.end.toFixed(1)} s`" />
        </el-select>
        <span v-if="loading" class="viz-meta">计算中…</span>
        <span v-else-if="error" class="err">{{ error }}</span>
      </div>

      <template v-if="data">
        <div ref="el" class="viz" />
        <div class="adv-stats">
          <template v-if="data.kind === 'm0'">
            <div class="cell"><span>特征维度</span><b>{{ data.map_shape_raw?.[1] }} × {{ data.map_shape_raw?.[0] }}</b></div>
            <div class="cell"><span>时间范围</span><b>{{ data.window.start_s.toFixed(1) }}–{{ data.window.end_s.toFixed(1) }} s</b></div>
            <div class="cell"><span>均值 / 标准差</span><b>{{ data.stats.feat_mean.toFixed(2) }} / {{ data.stats.feat_std.toFixed(2) }}</b></div>
            <div class="cell"><span>取值范围</span><b>±{{ data.stats.feat_abs_max.toFixed(2) }}</b></div>
          </template>
          <template v-else>
            <div class="cell"><span>LNRF 强度 β</span><b>{{ data.lnrf_params.beta.toFixed(2) }}</b></div>
            <div class="cell"><span>修正量均值 / 标准差</span><b>{{ data.stats.residual_mean.toFixed(2) }} / {{ data.stats.residual_std.toFixed(2) }} dB</b></div>
            <div class="cell"><span>修正量 RMS</span><b>{{ data.stats.residual_rms.toFixed(2) }} dB</b></div>
            <div class="cell"><span>取值范围</span><b>{{ data.residual_range.neg.toFixed(1) }} ~ {{ data.residual_range.pos.toFixed(1) }} dB</b></div>
          </template>
        </div>
        <p class="viz-meta">{{ note }}</p>
      </template>
    </el-collapse-item>
  </el-collapse>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import api from '@/api'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{
  recordId?: number
  file?: File | null
  defaultOpen?: boolean
  initialModel?: string
  apiBase?: string
}>()
const open = ref<string[]>(props.defaultOpen ? ['adv'] : [])
const model = ref(props.initialModel === 'v5_m0_specaug' ? 'v5_m0_specaug' : 'v5_fa2_lnrf')
const winIdx = ref(0)
const windows = ref<{ index: number; start: number; end: number }[]>([])
const data = ref<any>(null)
const loading = ref(false)
const error = ref('')
const el = ref<HTMLElement>()
const chart = useECharts(el)
const SEQ = ['#0d0b1a', '#221a44', '#3b2670', '#5c2f8f', '#8a3a9e',
  '#b83f9a', '#dc5590', '#f17d7b', '#fba36a', '#fdc96b', '#f9f871']
const DIV = ['#2f6fb8', '#7fb3e0', '#e8f1f8', '#f8e8e8', '#f0a8a0', '#c8524a', '#8f1f1a']

const note = computed(() => {
  const d = data.value
  if (!d) return ''
  if (d.kind === 'm0') return '越亮表示该通道在该时刻的响应越强；颜色按通道标准化，原值不变。'
  const allPos = d.residual_range.neg === 0
  return `红色＝增强，蓝色＝减弱；${allPos ? '本段修正量全为正，因此颜色偏单侧。' : '正负均有。'}`
})

async function load() {
  if (!props.recordId && !props.file) return
  loading.value = true
  error.value = ''
  try {
    let r: any
    if (props.file && props.apiBase) {
      const fd = new FormData()
      fd.append('file', props.file)
      fd.append('model', model.value)
      fd.append('window', String(winIdx.value))
      const resp = await fetch(props.apiBase + '/api/audio/features', { method: 'POST', body: fd })
      if (!resp.ok) throw new Error('HTTP ' + resp.status)
      r = await resp.json()
    } else if (props.file) {
      r = await api.audioFeatures(props.file, model.value, winIdx.value)
    } else {
      r = await api.recordFeatures(props.recordId as number, model.value, winIdx.value)
    }
    windows.value = r.windows ?? []
    data.value = r
    loading.value = false
    await nextTick()
    draw(r)
  } catch (e: any) {
    error.value = e?.detail || e?.message || '计算失败'
    loading.value = false
  }
}

function draw(r: any) {
  const mat: number[][] = r.kind === 'm0'
    ? r.map.map((row: number[], i: number) =>
        row.map((v) => (v - r.channel_mean[i]) / (r.channel_std[i] || 1)))
    : r.map_residual
  const xs: number[] = r.time_axis_s || []
  const rows = mat.length
  const cols = mat[0].length
  const pts: [number, number, number][] = []
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const v = Number(mat[i][j])
      if (Number.isFinite(v)) pts.push([j, i, v])
    }
  }
  let lo = Infinity
  let hi = -Infinity
  for (const p of pts) { if (p[2] < lo) lo = p[2]; if (p[2] > hi) hi = p[2] }
  const isM0 = r.kind === 'm0'
  chart.setOption({
    animation: false,
    grid: { left: 52, right: 80, top: 14, bottom: 40 },
    tooltip: {
      formatter: (p: any) =>
        `${Number(xs[p.value[0]] ?? 0).toFixed(2)} s<br/>${isM0 ? '通道' : '频带'} ${p.value[1]}<br/>` +
        `<b>${Number(p.value[2]).toFixed(2)}</b>`,
    },
    xAxis: { type: 'category', data: xs.map((t) => Number(t).toFixed(1)), name: '时间 (s)', nameLocation: 'end',
             axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(cols / 10) - 1) },
             axisLine: { lineStyle: { color: '#c5d4cb' } } },
    yAxis: { type: 'category', data: Array.from({ length: rows }, (_, i) => String(i)),
             name: isM0 ? '通道' : '频带', nameLocation: 'end',
             axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(rows / 8) - 1) },
             axisLine: { lineStyle: { color: '#c5d4cb' } } },
    visualMap: { min: lo, max: hi, calculable: true, orient: 'vertical', right: 4, top: 'middle',
                 itemHeight: 140, precision: 1, textStyle: { color: '#55655d', fontSize: 10 },
                 inRange: { color: isM0 ? SEQ : DIV } },
    series: [{ type: 'heatmap', data: pts, progressive: 0, emphasis: { disabled: true } }],
  } as EChartsOption)
}

function reload() {
  data.value = null
  load()
}
watch(open, (v) => { if (v.includes('adv') && !data.value && !loading.value) load() }, { immediate: true })
watch([() => props.file, () => props.recordId], () => { if (open.value.includes('adv')) load() })
</script>

<style scoped>
.adv { margin-top: 10px; }
.adv-title { font-size: 14px; color: var(--mb-green-800); font-weight: 600; }
.viz-hint { font-weight: 400; font-size: 12px; color: #8a9a90; margin-left: 8px; }
.adv-controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.viz { width: 100%; height: 300px; }
.adv-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-top: 8px; }
.cell { background: #f4f8f5; border: 1px solid #e2ece5; border-radius: 6px; padding: 6px 9px; display: flex; flex-direction: column; }
.cell span { font-size: 11.5px; color: #7b8b82; }
.cell b { font-size: 13.5px; color: #2f5d4a; }
.viz-meta { margin: 6px 2px 0; font-size: 11.5px; color: #7b8b82; }
.err { font-size: 12px; color: #c0392b; }
</style>
