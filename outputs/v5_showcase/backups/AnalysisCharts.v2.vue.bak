<template>
  <div class="analysis-charts">
    <div class="viz-block">
      <h4>波形</h4>
      <div v-show="ok.wave" ref="waveEl" class="viz" />
      <el-empty v-if="!ok.wave" description="无法解析波形数据格式" :image-size="50" />
    </div>

    <div class="viz-block">
      <h4>
        Log-Mel 频谱
        <span class="viz-hint">模型输入特征 · mel 频带轴 · dBFS</span>
      </h4>
      <div v-show="ok.mel" ref="melEl" class="viz tall" />
      <el-empty v-if="!ok.mel" description="无法解析 Log-Mel 数据格式" :image-size="50" />
      <p v-if="ok.mel && melInfo" class="viz-meta">{{ melInfo }}</p>
    </div>

    <div class="viz-block">
      <h4>
        FFT 频谱（整段平均幅度谱）
        <span class="viz-hint">线性频率轴 · Hann 窗 · 单边谱</span>
      </h4>
      <div v-show="ok.fft" ref="fftEl" class="viz" />
      <el-empty v-if="!ok.fft" description="该记录没有 FFT 频谱数据（重新分析后可获得）" :image-size="50" />
      <p v-if="ok.fft && fftInfo" class="viz-meta">{{ fftInfo }}</p>
    </div>

    <div class="viz-block">
      <h4>
        STFT 频谱图（时间 × 频率）
        <span class="viz-hint">线性频率轴 · 与模型同一 hop</span>
      </h4>
      <div v-show="ok.stft" ref="stftEl" class="viz tall" />
      <el-empty v-if="!ok.stft" description="该记录没有 STFT 数据（重新分析后可获得）" :image-size="50" />
      <p v-if="ok.stft && stftInfo" class="viz-meta">{{ stftInfo }}</p>
    </div>

    <div class="viz-block">
      <h4>RMS 能量</h4>
      <div v-show="ok.rms" ref="rmsEl" class="viz short" />
      <el-empty v-if="!ok.rms" description="无法解析 RMS 数据格式" :image-size="50" />
    </div>
  </div>
</template>

<script setup lang="ts">
import { onMounted, reactive, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import type { AudioAnalyzeResponse } from '@/api'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{ analysis: AudioAnalyzeResponse | null }>()

const waveEl = ref<HTMLElement>()
const melEl = ref<HTMLElement>()
const fftEl = ref<HTMLElement>()
const stftEl = ref<HTMLElement>()
const rmsEl = ref<HTMLElement>()
const waveChart = useECharts(waveEl)
const melChart = useECharts(melEl)
const fftChart = useECharts(fftEl)
const stftChart = useECharts(stftEl)
const rmsChart = useECharts(rmsEl)
const ok = reactive({ wave: true, mel: true, fft: true, stft: true, rms: true })
const melInfo = ref('')
const fftInfo = ref('')
const stftInfo = ref('')

type Series = { x: number[]; y: number[] }

const X_KEYS = ['times', 'time', 't', 'x', 'timestamps', 'time_axis']
const Y_KEYS = ['values', 'value', 'y', 'data', 'amplitude', 'rms', 'samples', 'waveform', 'peaks']

function isNumArr(a: any): a is number[] {
  return Array.isArray(a) && a.length > 0 && typeof a[0] === 'number'
}

/** 把后端返回的各种一维曲线结构统一成 {x, y};不认识返回 null */
function toSeries(raw: any, duration: number): Series | null {
  if (raw == null) return null

  if (isNumArr(raw)) {
    const n = raw.length
    const step = n > 1 ? duration / (n - 1) : 0
    return { x: raw.map((_, i) => i * step), y: raw }
  }

  if (Array.isArray(raw) && raw.length > 0) {
    // 单通道包一层:[[0.1, 0.2, ...]]  →  展开成 [0.1, 0.2, ...]
    if (Array.isArray(raw[0]) && typeof raw[0][0] === 'number' && raw[0].length !== 2) {
      return toSeries(raw[0], duration)
    }
    // 多通道 [[...],[...]]:取第一个通道
    if (Array.isArray(raw) && raw.length > 1 && Array.isArray(raw[0]) && typeof raw[0][0] === 'number') {
      return toSeries(raw[0], duration)
    }
    if (Array.isArray(raw[0]) && raw[0].length === 2 && typeof raw[0][0] === 'number') {
      return { x: raw.map((p: number[]) => p[0]), y: raw.map((p: number[]) => p[1]) }
    }
    if (raw[0] && typeof raw[0] === 'object') {
      const o = raw[0]
      const yk = Y_KEYS.find((k) => k in o)
      const xk = X_KEYS.find((k) => k in o)
      if (yk) {
        const step = raw.length > 1 ? duration / (raw.length - 1) : 0
        return {
          x: raw.map((p: any, i: number) => (xk ? Number(p[xk]) : i * step)),
          y: raw.map((p: any) => Number(p[yk])),
        }
      }
    }
    return null
  }

  if (typeof raw === 'object') {
    const xs = X_KEYS.map((k) => raw[k]).find(isNumArr)
    const ys = Y_KEYS.map((k) => raw[k]).find(isNumArr)
    if (ys) {
      if (xs && xs.length === ys.length) return { x: xs, y: ys }
      return toSeries(ys, duration)
    }
    for (const k of Y_KEYS) {
      if (raw[k] && typeof raw[k] === 'object') {
        const r = toSeries(raw[k], duration)
        if (r) return r
      }
    }
  }
  return null
}

function stride(s: Series, max: number): Series {
  const n = s.y.length
  if (n <= max) return s
  const k = Math.ceil(n / max)
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < n; i += k) {
    x.push(s.x[i])
    y.push(s.y[i])
  }
  return { x, y }
}

function transpose(m: number[][]): number[][] {
  const rows = m.length
  const cols = m[0].length
  const out: number[][] = Array.from({ length: cols }, () => new Array(rows))
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[j][i] = m[i][j]
  return out
}

/** 统一成 [行][列] 的二维矩阵;fb=行数(频带/频点) tf=列数(时间) */
function toMatrix(raw: any, fb: number, tf: number): number[][] | null {
  if (raw == null) return null
  if (!Array.isArray(raw) && typeof raw === 'object') {
    for (const k of ['data', 'values', 'matrix', 'z', 'db', 'logmel', 'mel']) {
      if (raw[k] != null) {
        const m = toMatrix(raw[k], fb, tf)
        if (m) return m
      }
    }
    return null
  }
  if (!Array.isArray(raw) || raw.length === 0) return null
  if (Array.isArray(raw[0])) {
    const rows = raw as number[][]
    if (fb && rows.length === fb) return rows
    if (fb && rows[0].length === fb) return transpose(rows)
    return rows
  }
  if (typeof raw[0] === 'number' && fb && tf && raw.length === fb * tf) {
    return Array.from({ length: fb }, (_, f) => raw.slice(f * tf, (f + 1) * tf))
  }
  return null
}

const AXIS_STYLE = {
  axisLine: { lineStyle: { color: '#c5d4cb' } },
  axisLabel: { color: '#55655d' },
  splitLine: { lineStyle: { color: '#e9efe9' } },
}

/** 统一色带（暗→亮的连续梯度，替代原来的 5 段离散色） */
const HEAT_COLORS = [
  '#0d0b1a', '#221a44', '#3b2670', '#5c2f8f', '#8a3a9e',
  '#b83f9a', '#dc5590', '#f17d7b', '#fba36a', '#fdc96b', '#f9f871',
]

function lineOption(s: Series, name: string, color: string, area: boolean, xName = '秒'): EChartsOption {
  return {
    grid: { left: 58, right: 24, top: 18, bottom: 40 },
    tooltip: {
      trigger: 'axis',
      formatter: (p: any) =>
        `${Number(p[0].value[0]).toFixed(3)} ${xName}<br/>${name}: <b>${Number(p[0].value[1]).toPrecision(4)}</b>`,
    },
    dataZoom: [{ type: 'inside' }, { type: 'slider', height: 14, bottom: 4 }],
    xAxis: { type: 'value', name: xName, nameLocation: 'end', min: 'dataMin', max: 'dataMax', ...AXIS_STYLE },
    yAxis: { type: 'value', scale: true, ...AXIS_STYLE },
    series: [
      {
        type: 'line',
        showSymbol: false,
        sampling: 'lttb',
        data: s.x.map((x, i) => [x, s.y[i]]),
        lineStyle: { width: 1.2, color },
        areaStyle: area ? { color, opacity: 0.18 } : undefined,
      },
    ],
  }
}

/** 热力图：时间×频率，固定 dB 色标（相对峰值 −80~0），真实坐标轴 */
function heatOption(
  m: number[][],
  xVals: number[],
  yVals: number[],
  xName: string,
  yName: string,
  vmin: number,
  vmax: number,
  unit: string,
  yLabelEvery: number,
): EChartsOption {
  const rows = m.length
  const cols = m[0].length
  const data: [number, number, number][] = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(m[r][c])
      if (Number.isFinite(v)) data.push([c, r, v])
    }
  }
  // x 轴用真实时间（取矩阵列对应的秒数），y 轴用真实频率
  const xLabels = xVals.slice(0, cols).map((t) => (Math.abs(t) >= 10 ? t.toFixed(0) : t.toFixed(2)))
  const yLabels = yVals.slice(0, rows).map((f) => (f >= 1000 ? (f / 1000).toFixed(1) + 'k' : f.toFixed(0)))
  return {
    grid: { left: 62, right: 92, top: 20, bottom: 44 },
    tooltip: {
      formatter: (p: any) =>
        `${xName} ${Number(xVals[p.value[0]]).toFixed(3)}<br/>` +
        `${yName} ${Number(yVals[p.value[1]]).toFixed(1)}<br/>` +
        `<b>${Number(p.value[2]).toFixed(2)} ${unit}</b>`,
    },
    xAxis: {
      type: 'category',
      data: xLabels,
      name: xName,
      nameLocation: 'end',
      axisLabel: { color: '#55655d', interval: Math.max(0, Math.floor(cols / 12) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    yAxis: {
      type: 'category',
      data: yLabels,
      name: yName,
      nameLocation: 'end',
      axisLabel: { color: '#55655d', interval: Math.max(0, Math.floor(rows / yLabelEvery) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    visualMap: {
      min: vmin,
      max: vmax,
      calculable: true,
      orient: 'vertical',
      right: 4,
      top: 'middle',
      itemHeight: 160,
      precision: 1,
      textStyle: { color: '#55655d', fontSize: 11 },
      inRange: { color: HEAT_COLORS },
    },
    series: [{
      type: 'heatmap',
      data,
      progressive: 4000,
      progressiveThreshold: 3000,
      emphasis: { disabled: true },
      // 严格像素对齐，避免单元格间出现抗锯齿缝隙造成"发虚"
      itemStyle: { borderWidth: 0 },
    }],
  } as EChartsOption
}

function render() {
  const a = props.analysis
  if (!a) return
  const duration = Number(a.info?.duration) || 0

  // ---------------- 波形 / RMS ----------------
  const wave = toSeries(a.waveform, duration)
  ok.wave = !!wave
  if (wave) waveChart.setOption(lineOption(stride(wave, 8000), '振幅', '#2f8062', false))
  else console.warn('[analyze] 无法解析 waveform', a.waveform)

  const rmsSeries = toSeries(a.rms, duration)
  ok.rms = !!rmsSeries
  if (rmsSeries) rmsChart.setOption(lineOption(stride(rmsSeries, 5000), 'RMS', '#d9a441', true))

  // ---------------- Log-Mel（模型输入特征）----------------
  const fb = Array.isArray(a.logmel_freq_bins) ? a.logmel_freq_bins.length : Number(a.logmel_freq_bins) || 0
  const tf = Array.isArray(a.logmel_time_frames) ? a.logmel_time_frames.length : Number(a.logmel_time_frames) || 0
  const mel = toMatrix(a.logmel, fb, tf)
  const melTimes = Array.isArray(a.logmel_time_frames) ? (a.logmel_time_frames as unknown as number[]) : []
  const melFreqs = Array.isArray(a.logmel_freq_bins) ? (a.logmel_freq_bins as unknown as number[]) : []
  ok.mel = !!(mel && mel.length && mel[0].length)
  if (mel && ok.mel) {
    const p = a.mel_params || {}
    // 固定色标：以矩阵峰值为 0 dB，向下 80 dB —— 不同音频可直接对比
    let peak = -Infinity
    for (const row of mel) for (const v of row) if (Number.isFinite(v) && v > peak) peak = v
    const vmin = Number.isFinite(peak) ? peak - 80 : -80
    const xv = melTimes.length >= mel[0].length
      ? melTimes
      : Array.from({ length: mel[0].length }, (_, i) => (i * duration) / Math.max(1, mel[0].length - 1))
    const yv = melFreqs.length === mel.length
      ? melFreqs
      : Array.from({ length: mel.length }, (_, i) => (i * 16000) / Math.max(1, mel.length - 1))
    melChart.setOption(heatOption(mel, xv, yv, '时间 (s)', 'Mel 频率 (Hz)', vmin, peak, 'dB', 8))
    melInfo.value =
      `参数：sr=${p.sample_rate ?? 32000} Hz · n_fft=${p.n_fft ?? 1024} · win=${p.win_length ?? 1024}` +
      ` · hop=${p.hop_length ?? 320} · n_mels=${p.n_mels ?? 128} · fmax=${p.fmax ?? 16000} Hz` +
      ` ｜ ${mel[0].length} 帧 × ${mel.length} 带（${(mel[0].length / Math.max(1e-6, duration)).toFixed(0)} 帧/秒）` +
      ` ｜ 色标：峰值 0 ~ −80 dB（dBFS，与模型输入同源）`
  } else {
    console.warn('[analyze] 无法解析 logmel')
  }

  // ---------------- FFT 平均幅度谱 ----------------
  const f = (a as any).fft
  ok.fft = !!(f && Array.isArray(f.freqs) && Array.isArray(f.mag_db))
  if (ok.fft) {
    fftChart.setOption({
      grid: { left: 62, right: 24, top: 18, bottom: 46 },
      tooltip: {
        trigger: 'axis',
        formatter: (p: any) =>
          `${Number(p[0].value[0]).toFixed(0)} Hz<br/>幅度: <b>${Number(p[0].value[1]).toFixed(2)} dB</b>`,
      },
      dataZoom: [{ type: 'inside', xAxisIndex: 0 }, { type: 'slider', height: 14, bottom: 4 }],
      xAxis: { type: 'value', name: '频率 (Hz)', nameLocation: 'end', min: 0, max: 16000, ...AXIS_STYLE },
      yAxis: { type: 'value', name: '幅度 (dB)', nameLocation: 'end', min: -100, max: 2, ...AXIS_STYLE },
      series: [{
        type: 'line',
        showSymbol: false,
        sampling: 'lttb',
        data: (f.freqs as number[]).map((hz, i) => [hz, (f.mag_db as number[])[i]]),
        lineStyle: { width: 1.1, color: '#3f6fb5' },
        areaStyle: { color: '#3f6fb5', opacity: 0.16 },
      }],
    } as EChartsOption)
    fftInfo.value =
      `Hann 窗 · n_fft=${f.n_fft} · 50% 重叠 · ${f.n_frames} 帧平均 · 分辨率 ${Number(f.resolution_hz).toFixed(1)} Hz` +
      ` ｜ 0–${(Number(f.nyquist_hz) / 1000).toFixed(0)} kHz（单边谱）｜ ${String(f.normalization ?? '')}`
  }

  // ---------------- STFT 频谱图 ----------------
  const s = (a as any).stft
  const stftMat = s ? toMatrix(s.db, s.freqs_hz?.length ?? 0, s.times?.length ?? 0) : null
  ok.stft = !!(stftMat && stftMat.length && stftMat[0].length)
  if (stftMat && ok.stft) {
    const freqs = (s.freqs_hz as number[]) || []
    const times = (s.times as number[]) || []
    const rows = stftMat.length
    const cols = stftMat[0].length
    const yv = freqs.length === rows ? freqs : Array.from({ length: rows }, (_, i) => (i * 16000) / Math.max(1, rows - 1))
    const xv = times.length >= cols ? times : Array.from({ length: cols }, (_, i) => (i * duration) / Math.max(1, cols - 1))
    stftChart.setOption(heatOption(stftMat, xv, yv, '时间 (s)', '频率 (Hz)', -80, 0, 'dB', 8))
    stftInfo.value =
      `n_fft=${s.params?.n_fft} · hop=${s.params?.hop_length} · Hann 窗 ｜ 线性频率轴（不是 Mel）` +
      ` ｜ ${cols} 帧 × ${rows} 频点 ｜ 色标：相对峰值 0 ~ −80 dB`
  }
}

onMounted(render)
watch(() => props.analysis, render, { flush: 'post' })
</script>

<style scoped>
.analysis-charts {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.viz-block {
  margin-top: 14px;
}
.viz-block:first-child {
  margin-top: 0;
}
.viz-block h4 {
  margin: 0 0 6px;
  font-size: 14px;
  color: var(--mb-green-800);
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex-wrap: wrap;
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
.viz {
  width: 100%;
  height: 220px;
}
.viz.tall {
  height: 340px;
}
.viz.short {
  height: 170px;
}
</style>
