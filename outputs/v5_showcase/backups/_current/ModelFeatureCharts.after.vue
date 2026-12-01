<template>
  <div class="model-feature-charts">
    <div class="mf-head">
      <div class="mf-title">
        <h4>模型特征分析</h4>
        <span class="mf-hint">
          真实 forward 中间特征 · eval 模式 · SpecAugment 关闭 · 不改变识别结果
        </span>
      </div>
      <div class="mf-controls">
        <el-select v-model="model" size="small" style="width: 240px" @change="load">
          <el-option
            v-for="m in models"
            :key="m.name"
            :value="m.name"
            :label="m.display_name || m.name"
          />
        </el-select>
        <el-select
          v-model="windowIdx"
          size="small"
          style="width: 190px"
          :disabled="windows.length <= 1"
          @change="load"
        >
          <el-option
            v-for="w in windows"
            :key="w.index"
            :value="w.index"
            :label="`窗口 ${w.index + 1} · ${w.start.toFixed(1)}–${w.end.toFixed(1)} s`"
          />
        </el-select>
        <el-button size="small" :icon="Refresh" :loading="loading" @click="load">
          {{ data ? '重新提取' : '提取特征' }}
        </el-button>
      </div>
    </div>

    <div v-if="loading" class="muted small pad">
      <el-icon class="is-loading"><Loading /></el-icon> 正在提取模型中间特征…
    </div>

    <el-alert
      v-else-if="error"
      type="error"
      :closable="false"
      show-icon
      :title="error"
    />

    <template v-else-if="data">
      <div class="mf-meta">
        <span><b>模型</b> {{ data.model }}</span>
        <span><b>窗口</b> {{ data.window.start_s.toFixed(2) }}–{{ data.window.end_s.toFixed(2) }} s（{{ data.window.duration_s }} s）</span>
        <span><b>提取位置</b> {{ data.layer }}</span>
        <span>
          <b>一致性</b>
          <el-tag :type="data.consistency?.passed ? 'success' : 'danger'" size="small" effect="plain">
            logits max|Δ| = {{ Number(data.consistency?.logits_max_abs_diff_vs_model ?? 0).toExponential(1) }}
          </el-tag>
        </span>
      </div>

      <!-- ================= M0 ================= -->
      <template v-if="data.kind === 'm0'">
        <div class="mf-row">
          <label class="mf-toggle">
            <el-switch v-model="zscore" size="small" @change="renderM0" />
            逐通道 z-score 显示
          </label>
          <span class="mf-note">
            数据源：{{ data.source }}；{{ zscore ? '显示时按通道标准化（(x−μ_c)/σ_c），原值不变' : '原始激活值' }}
          </span>
        </div>
        <div ref="m0El" class="viz" />
        <p class="mf-note">
          横轴时间帧（{{ data.map[0].length }} 帧 / {{ data.col_stride }} 时间步每帧），纵轴 128 个特征通道；
          特征形状原始 {{ data.map_shape_raw[0] }}×{{ data.map_shape_raw[1] }}，显示时按时间做最大值池化。
        </p>
        <div class="mf-grid2">
          <div>
            <h5>各通道激活强度（均值）</h5>
            <div ref="chEl" class="viz small" />
          </div>
          <div>
            <h5>各时间帧激活强度（通道均值）</h5>
            <div ref="tpEl" class="viz small" />
          </div>
        </div>
      </template>

      <!-- ================= FA2 ================= -->
      <template v-else>
        <div class="mf-stats">
          <div class="stat"><span>β（checkpoint 实值）</span><b>{{ Number(data.lnrf_params?.beta).toFixed(4) }}</b></div>
          <div class="stat"><span>μ / σ（标准化）</span><b>{{ Number(data.lnrf_params?.mu).toFixed(3) }} / {{ Number(data.lnrf_params?.sigma).toFixed(3) }}</b></div>
          <div class="stat"><span>LNRF 响应均值 / 标准差</span><b>{{ Number(data.stats?.lnrf_response_mean).toFixed(3) }} / {{ Number(data.stats?.lnrf_response_std).toFixed(3) }}</b></div>
          <div class="stat"><span>残差 RMS</span><b>{{ Number(data.stats?.residual_rms).toFixed(3) }}</b></div>
          <div class="stat"><span>残差 / 输入（范数比）</span><b>{{ (Number(data.stats?.residual_to_input_ratio) * 100).toFixed(1) }}%</b></div>
          <div class="stat"><span>残差取值范围</span><b>{{ Number(data.residual_range?.neg).toFixed(2) }} ~ {{ Number(data.residual_range?.pos).toFixed(2) }}</b></div>
        </div>

        <div class="mf-triple">
          <div>
            <h5>A. 原始 Log-Mel <span class="mf-sub">X（dBFS）</span></h5>
            <div ref="faXEl" class="viz" />
          </div>
          <div>
            <h5>B. LNRF 残差贡献 <span class="mf-sub">β·R（0 为中心，正负对称色标）</span></h5>
            <div ref="faREl" class="viz" />
          </div>
          <div>
            <h5>C. 增强后特征 <span class="mf-sub">X′ = X + β·R</span></h5>
            <div ref="faPEl" class="viz" />
          </div>
        </div>
        <p class="mf-note">
          {{ data.caveat }}
        </p>
      </template>
    </template>

    <p v-else class="muted small">
      M0 展示 AudioMamba 主干时序特征；FA2 展示 LNRF 局部频率响应、残差贡献与增强前后对比。
      特征仅在点击按钮时提取（约 0.1–0.3 s/窗口），不影响普通识别请求。
    </p>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import type { EChartsOption } from 'echarts'
import { Loading, Refresh } from '@element-plus/icons-vue'
import api from '@/api'
import { useECharts } from '@/utils/useECharts'

const props = defineProps<{ recordId: number }>()

const models = ref<{ name: string; display_name: string; kind: string }[]>([
  { name: 'v5_m0_specaug', display_name: 'V5-M0-SpecAug（AudioMamba 基础对照）', kind: 'm0' },
  { name: 'v5_fa2_lnrf', display_name: 'V5-FA2-LNRF（局部非线性频率残差）', kind: 'fa2' },
])
const model = ref('v5_fa2_lnrf')
const windowIdx = ref(0)
const windows = ref<{ index: number; start: number; end: number }[]>([])
const data = ref<any>(null)
const loading = ref(false)
const error = ref('')
const zscore = ref(true)

const m0El = ref<HTMLElement>()
const chEl = ref<HTMLElement>()
const tpEl = ref<HTMLElement>()
const faXEl = ref<HTMLElement>()
const faREl = ref<HTMLElement>()
const faPEl = ref<HTMLElement>()
const cM0 = useECharts(m0El)
const cCh = useECharts(chEl)
const cTp = useECharts(tpEl)
const cX = useECharts(faXEl)
const cR = useECharts(faREl)
const cP = useECharts(faPEl)

const SEQ = ['#0d0b1a', '#221a44', '#3b2670', '#5c2f8f', '#8a3a9e',
  '#b83f9a', '#dc5590', '#f17d7b', '#fba36a', '#fdc96b', '#f9f871']
const DIV = ['#1a4a8a', '#2f6fb8', '#7fb3e0', '#e8f1f8', '#f8e8e8', '#e8a09a', '#c8524a', '#8f1f1a']

async function load() {
  if (!props.recordId) return
  loading.value = true
  error.value = ''
  try {
    const r = await api.recordFeatures(props.recordId, model.value, windowIdx.value)
    data.value = r
    windows.value = r.windows ?? []
    if (r.models_available?.length) {
      models.value = r.models_available.filter((m: any) => m.kind === 'm0' || m.kind === 'fa2')
    }
    if (r.kind === 'm0') renderM0()
    else renderFA2()
  } catch (e: any) {
    error.value = e?.detail || e?.message || '特征提取失败'
  } finally {
    loading.value = false
  }
}

function heat(
  m: number[][],
  xs: number[],
  xName: string,
  yName: string,
  vmin: number,
  vmax: number,
  unit: string,
  colors: string[],
  yLabelEvery = 16,
): EChartsOption {
  const rows = m.length
  const cols = m[0].length
  const pts: [number, number, number][] = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(m[r][c])
      if (Number.isFinite(v)) pts.push([c, r, v])
    }
  }
  const xLabels = xs.slice(0, cols).map((t) => (Math.abs(t) >= 10 ? Number(t).toFixed(1) : Number(t).toFixed(2)))
  const yLabels = Array.from({ length: rows }, (_, i) => String(i))
  return {
    grid: { left: 46, right: 78, top: 16, bottom: 40 },
    tooltip: {
      formatter: (p: any) =>
        `帧 ${p.value[0]}（${Number(xs[p.value[0]] ?? 0).toFixed(3)}）<br/>` +
        `通道 ${p.value[1]}<br/><b>${Number(p.value[2]).toFixed(3)} ${unit}</b>`,
    },
    xAxis: {
      type: 'category', data: xLabels, name: xName, nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(cols / 8) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    yAxis: {
      type: 'category', data: yLabels, name: yName, nameLocation: 'end',
      axisLabel: { color: '#55655d', fontSize: 10, interval: Math.max(0, Math.floor(rows / yLabelEvery) - 1) },
      axisLine: { lineStyle: { color: '#c5d4cb' } },
    },
    visualMap: {
      min: vmin, max: vmax, calculable: true, orient: 'vertical', right: 2,
      top: 'middle', itemHeight: 120, precision: 2, textStyle: { color: '#55655d', fontSize: 10 },
      inRange: { color: colors },
    },
    series: [{ type: 'heatmap', data: pts, progressive: 3000, emphasis: { disabled: true }, itemStyle: { borderWidth: 0 } }],
  } as EChartsOption
}

function renderM0() {
  const d = data.value
  if (!d || d.kind !== 'm0') return
  const map: number[][] = d.map
  let mat = map
  let unit = '激活值'
  if (zscore.value) {
    const chMean = d.channel_mean as number[]
    const chStd = d.channel_std as number[]
    mat = map.map((row, i) => row.map((v) => (v - chMean[i]) / (chStd[i] || 1)))
    unit = 'z'
  }
  let lo = Infinity
  let hi = -Infinity
  for (const row of mat) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v }
  const xs: number[] = d.time_axis_s
  cM0.setOption(heat(mat, xs, '时间 (s)', '通道', lo, hi, unit, SEQ, 16))

  const chMean = d.channel_mean as number[]
  const chStd = d.channel_std as number[]
  cCh.setOption({
    grid: { left: 46, right: 16, top: 12, bottom: 30 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'value', name: '通道', ...{ axisLabel: { color: '#55655d' } } },
    yAxis: { type: 'value', name: '均值', scale: true, axisLabel: { color: '#55655d' } },
    series: [{
      type: 'line', showSymbol: false, data: chMean.map((v, i) => [i, v]),
      lineStyle: { width: 1, color: '#4C72B0' },
      areaStyle: { color: '#4C72B0', opacity: 0.15 },
    }, {
      type: 'line', showSymbol: false, data: chStd.map((v, i) => [i, v]),
      lineStyle: { width: 1, color: '#d9a441', type: 'dashed' },
    }],
  } as EChartsOption)

  const tp = d.time_profile as number[]
  cTp.setOption({
    grid: { left: 46, right: 16, top: 12, bottom: 30 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: tp.map((_, i) => String(i)), name: '帧', axisLabel: { color: '#55655d', fontSize: 10 } },
    yAxis: { type: 'value', name: '均值', scale: true, axisLabel: { color: '#55655d' } },
    series: [{ type: 'line', showSymbol: false, data: tp, lineStyle: { width: 1.2, color: '#2f8062' } }],
  } as EChartsOption)
}

function renderFA2() {
  const d = data.value
  if (!d || d.kind !== 'fa2') return
  const xs: number[] = d.time_axis_s
  // A：原始 Log-Mel（dBFS），固定 -80~0 相对峰值
  const X: number[][] = d.map_logmel
  let pk = -Infinity
  for (const row of X) for (const v of row) if (v > pk) pk = v
  cX.setOption(heat(X, xs, '时间 (s)', 'Mel 频带', pk - 80, pk, 'dB', SEQ, 16))
  // B：残差（0 为中心，正负对称）
  const R: number[][] = d.map_residual
  const lim = Math.max(Math.abs(d.residual_range.neg), Math.abs(d.residual_range.pos), 1e-6)
  cR.setOption(heat(R, xs, '时间 (s)', 'Mel 频带', -lim, lim, 'dB', DIV, 16))
  // C：增强后
  const P: number[][] = d.map_enhanced
  let pk2 = -Infinity
  for (const row of P) for (const v of row) if (v > pk2) pk2 = v
  cP.setOption(heat(P, xs, '时间 (s)', 'Mel 频带', pk2 - 80, pk2, 'dB', SEQ, 16))
}

onMounted(() => {
  /* 首次不自动提取：由用户点击按钮触发，避免不必要开销 */
})
defineExpose({ load })
</script>

<style scoped>
.model-feature-charts {
  margin-top: 6px;
}
.mf-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.mf-title h4 {
  margin: 0;
  font-size: 14px;
  color: var(--mb-green-800);
}
.mf-hint {
  font-size: 12px;
  color: #8a9a90;
}
.mf-controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.mf-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  margin: 8px 0 6px;
  font-size: 12px;
  color: #5c6b63;
}
.mf-meta b {
  color: #3d4b44;
  font-weight: 600;
}
.mf-row {
  display: flex;
  gap: 10px;
  align-items: center;
  flex-wrap: wrap;
  margin: 4px 0 2px;
}
.mf-toggle {
  display: flex;
  gap: 6px;
  align-items: center;
  font-size: 12px;
  color: #5c6b63;
}
.mf-note {
  margin: 4px 2px 0;
  font-size: 11.5px;
  line-height: 1.55;
  color: #7b8b82;
}
.mf-sub {
  font-weight: 400;
  font-size: 11.5px;
  color: #8a9a90;
}
.mf-stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 8px;
  margin: 10px 0 4px;
}
.stat {
  background: #f4f8f5;
  border: 1px solid #e2ece5;
  border-radius: 6px;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.stat span {
  font-size: 11.5px;
  color: #7b8b82;
}
.stat b {
  font-size: 15px;
  color: #2f5d4a;
  font-variant-numeric: tabular-nums;
}
.viz {
  width: 100%;
  height: 300px;
}
.viz.small {
  height: 190px;
}
.mf-grid2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.mf-triple {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}
@media (min-width: 1280px) {
  .mf-triple {
    grid-template-columns: repeat(3, 1fr);
  }
}
h5 {
  margin: 10px 0 4px;
  font-size: 12.5px;
  color: #4b5b53;
}
</style>
