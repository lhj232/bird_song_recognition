<template>
  <el-collapse v-model="open" class="ac">
    <el-collapse-item name="ac">
      <template #title>
        <span class="ac-title">声学指标 <span class="viz-hint">音频本身的描述性统计，不代表识别依据</span></span>
      </template>
      <div class="ac-grid">
        <div class="cell"><span>时长</span><b>{{ fmt(info.duration) }} s</b></div>
        <div class="cell"><span>采样率</span><b>{{ info.sample_rate }} Hz</b></div>
        <div class="cell"><span>声道</span><b>{{ info.channels }}</b></div>
        <div class="cell"><span>峰值</span><b>{{ m.peak_dbfs?.toFixed(1) }} dBFS</b></div>
        <div class="cell"><span>RMS</span><b>{{ m.rms_dbfs?.toFixed(1) }} dBFS</b></div>
        <div class="cell"><span>静音比例</span><b>{{ ((m.silence_ratio ?? 0) * 100).toFixed(0) }}%</b></div>
        <div class="cell"><span>过零率</span><b>{{ m.zcr ?? '—' }}</b></div>
        <div class="cell"><span>频谱质心</span><b>{{ m.centroid_hz ?? '—' }} Hz</b></div>
        <div class="cell"><span>频谱带宽</span><b>{{ m.bandwidth_hz ?? '—' }} Hz</b></div>
        <div class="cell"><span>85% 滚降</span><b>{{ m.rolloff85_hz ?? '—' }} Hz</b></div>
      </div>
      <div ref="fftEl" class="viz" />
      <div ref="rmsEl" class="viz small" />
    </el-collapse-item>
  </el-collapse>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{ analysis: any; defaultOpen?: boolean }>()
const open = ref<string[]>(props.defaultOpen ? ['ac'] : [])
const fftEl = ref<HTMLElement>()
const rmsEl = ref<HTMLElement>()
const fftChart = useECharts(fftEl)
const rmsChart = useECharts(rmsEl)

const info = computed(() => props.analysis?.info || {})
const m = computed(() => props.analysis?.acoustics || {})
const fmt = (v: any) => (Number(v) || 0).toFixed(2)

let drawn = false

async function draw() {
  await nextTick()
  const a = props.analysis
  if (!a) return
  const f = a.fft
  if (f?.freqs?.length) {
    fftChart.setOption({
      animation: false,
      grid: { left: 56, right: 16, top: 14, bottom: 38 },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'value', name: '频率 (Hz)', nameLocation: 'end', min: 0, max: 16000,
               axisLabel: { color: '#55655d', fontSize: 10 }, splitLine: { show: false } },
      yAxis: { type: 'value', name: '幅度 (dB)', nameLocation: 'end', min: -100, max: 2,
               axisLabel: { color: '#55655d', fontSize: 10 } },
      dataZoom: [{ type: 'inside', xAxisIndex: 0 }],
      series: [{
        type: 'line', showSymbol: false, sampling: 'lttb',
        data: f.freqs.map((hz: number, i: number) => [hz, f.mag_db[i]]),
        lineStyle: { width: 1, color: '#3f6fb5' },
        areaStyle: { color: '#3f6fb5', opacity: 0.15 },
      }],
    } as EChartsOption)
  }
  const rms = a.rms
  const rt = a.rms_time
  if (Array.isArray(rms) && rms.length) {
    const data = rms.map((v: number, i: number) => [rt?.[i] ?? i, v])
    rmsChart.setOption({
      animation: false,
      grid: { left: 56, right: 16, top: 12, bottom: 32 },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'value', name: '时间 (s)', nameLocation: 'end',
               axisLabel: { color: '#55655d', fontSize: 10 }, splitLine: { show: false } },
      yAxis: { type: 'value', name: 'RMS', axisLabel: { color: '#55655d', fontSize: 10 } },
      series: [{ type: 'line', showSymbol: false, sampling: 'lttb', data,
                 lineStyle: { width: 1, color: '#d9a441' },
                 areaStyle: { color: '#d9a441', opacity: 0.18 } }],
    } as EChartsOption)
  }
  drawn = true
}

watch(open, (v) => { if (v.includes('ac') && !drawn) draw() })
onMounted(() => { if (open.value.includes('ac')) draw() })
watch(() => props.analysis, () => { if (open.value.includes('ac')) draw() })
</script>

<style scoped>
.ac { margin-top: 18px; }
.ac-title { font-size: 14px; color: var(--mb-green-800); font-weight: 600; }
.viz-hint { font-weight: 400; font-size: 12px; color: #8a9a90; margin-left: 8px; }
.ac-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: 8px; margin: 4px 0 10px;
}
.cell {
  background: #f4f8f5; border: 1px solid #e2ece5; border-radius: 6px;
  padding: 6px 9px; display: flex; flex-direction: column; gap: 1px;
}
.cell span { font-size: 11.5px; color: #7b8b82; }
.cell b { font-size: 13.5px; color: #2f5d4a; }
.viz { width: 100%; height: 210px; }
.viz.small { height: 140px; }
</style>
