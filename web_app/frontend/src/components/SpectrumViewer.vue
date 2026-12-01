<template>
  <div class="spectrum">
    <div class="sp-head">
      <h4>
        频谱
        <span class="viz-hint">{{ view === 'stft' ? '时间 × 频率' : '模型输入（Mel 频带）' }}</span>
      </h4>
      <div class="sp-controls">
        <el-radio-group v-model="view" size="small" @change="render">
          <el-radio-button value="stft">STFT 频谱</el-radio-button>
          <el-radio-button value="logmel">Log-Mel 频谱</el-radio-button>
        </el-radio-group>
        <el-select v-model="maxFreq" size="small" style="width: 120px" @change="render">
          <el-option :value="16000" label="0–16 kHz" />
          <el-option :value="8000" label="0–8 kHz" />
          <el-option :value="4000" label="0–4 kHz" />
        </el-select>
        <el-button size="small" @click="resetZoom">恢复默认</el-button>
      </div>
    </div>
    <div ref="el" class="viz" />
    <p class="viz-meta">
      {{ view === 'stft'
        ? `STFT 幅度谱 · ${maxFreq / 1000} kHz 以内 · 颜色越亮表示该频率在该时刻越强`
        : `模型实际输入的 Log-Mel 特征 · ${maxFreq / 1000} kHz 以内 · 与识别使用同一套参数` }}
    </p>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{
  analysis: any
  window?: { start: number; end: number } | null
  initialView?: 'stft' | 'logmel'
}>()

const el = ref<HTMLElement>()
const chart = useECharts(el)
const view = ref<'stft' | 'logmel'>(props.initialView === 'logmel' ? 'logmel' : 'stft')
const maxFreq = ref(16000)
const SEQ = ['#0d0b1a', '#221a44', '#3b2670', '#5c2f8f', '#8a3a9e',
  '#b83f9a', '#dc5590', '#f17d7b', '#fba36a', '#fdc96b', '#f9f871']

const duration = computed(() => Number(props.analysis?.info?.duration) || 0)

function build() {
  const a = props.analysis
  if (!a) return null
  const isStft = view.value === 'stft'
  const src = isStft ? a.stft : null
  const mat: number[][] = isStft ? src?.db : a.logmel
  if (!mat || !mat.length) return null
  const rows = mat.length
  const cols = mat[0].length
  const freqs: number[] = isStft ? src.freqs_hz : (a.logmel_freq_bins || [])
  const times: number[] = isStft ? src.times : (a.logmel_time_frames || [])
  const xv = times.length >= cols ? times : Array.from({ length: cols }, (_, i) => (i * duration.value) / Math.max(1, cols - 1))
  const yv = freqs.length === rows ? freqs : Array.from({ length: rows }, (_, i) => (i * maxFreq.value) / Math.max(1, rows - 1))

  const pts: [number, number, number][] = []
  let lo = Infinity
  let hi = -Infinity
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(mat[r][c])
      if (!Number.isFinite(v)) continue
      if (v < lo) lo = v
      if (v > hi) hi = v
      pts.push([c, r, v])
    }
  }
  // 固定的 80 dB 显示窗口（相对峰值），避免每条音频色阶不同
  const vmax = isStft ? 0 : hi
  const vmin = vmax - 80
  return { rows, cols, xv, yv, pts, vmin, vmax }
}

function isStftView() { return view.value === 'stft' }

function render() {
  const b = build()
  if (!b) return
  const xLabels = b.xv.map((t) => Number(t).toFixed(1))
  const yLabels = b.yv.map((f) => (f >= 1000 ? (f / 1000).toFixed(0) + 'k' : f.toFixed(0)))
  // 只显示到 maxFreq：截取行
  const keep = b.yv.findIndex((f) => f > maxFreq.value)
  const rowEnd = keep === -1 ? b.rows : keep
  const pts = b.pts.filter((p) => p[1] < rowEnd)
  const option: EChartsOption = {
    animation: false,
    grid: { left: 58, right: 82, top: 16, bottom: 58 },
    tooltip: {
      formatter: (p: any) =>
        `${Number(b.xv[p.value[0]] ?? 0).toFixed(2)} s<br/>` +
        `${Number(b.yv[p.value[1]] ?? 0).toFixed(0)} Hz<br/><b>${Number(p.value[2]).toFixed(1)} dB</b>`,
    },
    dataZoom: [
      { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
      { type: 'slider', xAxisIndex: 0, height: 16, bottom: 20, filterMode: 'none' },
    ],
    xAxis: {
      type: 'category', data: xLabels, name: '时间 (s)', nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(b.cols / 12) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    yAxis: {
      type: 'category', data: yLabels.slice(0, rowEnd), name: '频率 (Hz)', nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(rowEnd / 8) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    visualMap: {
      min: b.vmin, max: b.vmax, calculable: true, orient: 'vertical', right: 4,
      top: 'middle', itemHeight: 150, precision: 0,
      textStyle: { color: '#55655d', fontSize: 10 },
      inRange: { color: SEQ },
    },
    series: [{
      type: 'heatmap', data: pts, progressive: 0,
      emphasis: { disabled: true },
    }],
  }
  chart.setOption(option)
}

function resetZoom() {
  chart.setOption({ dataZoom: [{ type: 'inside', start: 0, end: 100 }, { type: 'slider', start: 0, end: 100 }] } as EChartsOption)
}

onMounted(render)
watch(() => props.analysis, render)
watch(view, render)
</script>

<style scoped>
.spectrum { margin-top: 18px; }
.sp-head {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 10px; flex-wrap: wrap;
}
.sp-head h4 {
  margin: 0 0 8px; font-size: 14px; color: var(--mb-green-800);
  display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap;
}
.sp-controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.viz { width: 100%; height: 360px; }
.viz-hint { font-weight: 400; font-size: 12px; color: #8a9a90; }
.viz-meta { margin: 4px 2px 0; font-size: 11.5px; color: #7b8b82; }
</style>
