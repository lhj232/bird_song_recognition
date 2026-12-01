<template>
  <div class="mf-block">
    <h4>
      模型特征
      <span class="viz-hint">仅展示模型看到的特征，不影响识别结果</span>
    </h4>

    <div class="mf-controls">
      <el-select v-model="model" size="small" style="width: 190px" @change="reload">
        <el-option v-for="m in models" :key="m.name" :value="m.name" :label="m.display_name || m.name" />
      </el-select>
      <el-select
        v-model="windowIdx"
        size="small"
        style="width: 150px"
        :disabled="windows.length <= 1"
        @change="reload"
      >
        <el-option
          v-for="w in windows"
          :key="w.index"
          :value="w.index"
          :label="`第 ${w.index + 1} 段 · ${w.start.toFixed(1)}–${w.end.toFixed(1)} s`"
        />
      </el-select>
      <el-button size="small" :icon="Refresh" :loading="loading" @click="reload">刷新</el-button>
    </div>

    <div v-if="loading" class="viz-meta">正在计算…</div>
    <el-alert v-else-if="error" type="error" :closable="false" show-icon :title="error" />
    <template v-else>
      <div ref="chartEl" class="viz tall" />
      <p class="viz-meta">{{ caption }}</p>
    </template>
  </div>
</template>

<script setup lang="ts">
import { nextTick, onMounted, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import { Refresh } from '@element-plus/icons-vue'
import api from '@/api'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{ recordId?: number; file?: File | null }>()

const models = ref([
  { name: 'v5_fa2_lnrf', display_name: 'V5-FA2-LNRF' },
  { name: 'v5_m0_specaug', display_name: 'V5-M0-SpecAug' },
])
const model = ref('v5_fa2_lnrf')
const windowIdx = ref(0)
const windows = ref<{ index: number; start: number; end: number }[]>([])
const loading = ref(false)
const error = ref('')
const caption = ref('')

const chartEl = ref<HTMLElement>()
const chart = useECharts(chartEl)

const SEQ = ['#0d0b1a', '#221a44', '#3b2670', '#5c2f8f', '#8a3a9e',
  '#b83f9a', '#dc5590', '#f17d7b', '#fba36a', '#fdc96b', '#f9f871']
const DIV = ['#2f6fb8', '#7fb3e0', '#e8f1f8', '#f8e8e8', '#f0a8a0', '#c8524a', '#8f1f1a']

async function reload() {
  if (!props.recordId && !props.file) return
  loading.value = true
  error.value = ''
  try {
    const r = props.file
      ? await api.audioFeatures(props.file, model.value, windowIdx.value)
      : await api.recordFeatures(props.recordId as number, model.value, windowIdx.value)
    windows.value = r.windows ?? []
    if (r.models_available?.length) {
      models.value = r.models_available
        .filter((m: any) => m.kind === 'm0' || m.kind === 'fa2')
        .map((m: any) => ({ name: m.name, display_name: m.display_name || m.name }))
    }
    loading.value = false
    await nextTick()
    draw(r)
  } catch (e: any) {
    error.value = e?.detail || e?.message || '计算失败'
    loading.value = false
  }
}

/** M0 → Mamba 时序特征；FA2 → LNRF 修正量。两者都是单张热图。 */
function draw(r: any) {
  const xs: number[] = r.time_axis_s || []
  let mat: number[][]
  let lo: number
  let hi: number
  let colors: string[]
  let unit: string

  if (r.kind === 'm0') {
    const map: number[][] = r.map
    const mean: number[] = r.channel_mean
    const std: number[] = r.channel_std
    mat = map.map((row, i) => row.map((v) => (v - mean[i]) / (std[i] || 1)))
    lo = Infinity
    hi = -Infinity
    for (const row of mat) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v }
    colors = SEQ
    unit = 'z'
    caption.value = `Mamba 输出的时序特征 · 越亮＝该通道在该时刻响应越强 · ${mat[0].length} 个时间点 × ${mat.length} 个通道`
  } else {
    mat = r.map_residual
    const lim = Math.max(Math.abs(r.residual_range.neg), Math.abs(r.residual_range.pos), 1e-6)
    lo = -lim
    hi = lim
    colors = DIV
    unit = 'dB'
    caption.value = `LNRF 对特征的修正量 · 红＝增强，蓝＝减弱 · ${mat[0].length} 个时间点 × ${mat.length} 个频带`
  }

  const rows = mat.length
  const cols = mat[0].length
  const pts: [number, number, number][] = []
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const v = Number(mat[i][j])
      if (Number.isFinite(v)) pts.push([j, i, v])
    }
  }
  const option: EChartsOption = {
    grid: { left: 54, right: 84, top: 16, bottom: 42 },
    tooltip: {
      formatter: (p: any) =>
        `${Number(xs[p.value[0]] ?? 0).toFixed(2)} s<br/>` +
        `${r.kind === 'm0' ? '通道' : '频带'} ${p.value[1]}<br/>` +
        `<b>${Number(p.value[2]).toFixed(2)} ${unit}</b>`,
    },
    xAxis: {
      type: 'category',
      data: xs.slice(0, cols).map((t) => Number(t).toFixed(1)),
      name: '时间 (s)',
      nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(cols / 10) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    yAxis: {
      type: 'category',
      data: Array.from({ length: rows }, (_, i) => String(i)),
      name: r.kind === 'm0' ? '通道' : '频带',
      nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(rows / 8) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    visualMap: {
      min: lo, max: hi, calculable: true, orient: 'vertical', right: 4,
      top: 'middle', itemHeight: 150, precision: 1,
      textStyle: { color: '#55655d', fontSize: 10 },
      inRange: { color: colors },
    },
    series: [{ type: 'heatmap', data: pts, progressive: 3000, emphasis: { disabled: true } }],
  }
  chart.setOption(option)
}

watch([() => props.file, () => props.recordId], () => {
  if (props.file || props.recordId) reload()
})
onMounted(() => {
  if (props.file || props.recordId) reload()
})
</script>

<style scoped>
.mf-block {
  margin-top: 18px;
}
.mf-block h4 {
  margin: 0 0 8px;
  font-size: 14px;
  color: var(--mb-green-800);
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex-wrap: wrap;
}
.mf-controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
  margin-bottom: 8px;
}
.viz {
  width: 100%;
  height: 300px;
}
.viz.tall {
  height: 340px;
}
.viz-hint {
  font-weight: 400;
  font-size: 12px;
  color: #8a9a90;
}
.viz-meta {
  margin: 4px 2px 0;
  font-size: 11.5px;
  line-height: 1.5;
  color: #7b8b82;
}
</style>
