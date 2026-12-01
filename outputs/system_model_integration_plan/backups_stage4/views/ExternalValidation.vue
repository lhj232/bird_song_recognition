<template>
  <div class="wabad-page">
    <h2 class="mb-card-title">WABAD 外部验证（冻结 v2）</h2>
    <p class="hint">
      三个独立站点（越南 DONG、西班牙湿地 PITI、西班牙 POZO）的跨域评估。
      指标为 <b>Macro-cmAP / Macro-AUROC</b>，基于 5 s 窗口；<b>不可与 BirdCLEF Macro-F1 直接比较</b>。
      本页只展示 2026-11-25 冻结的 v2 结果，不重新推理、不调参、不做模型选择。
    </p>

    <el-row :gutter="16" class="summary-row">
      <el-col :xs="24" :sm="8">
        <el-card shadow="never"><div class="kpi"><b>{{ protocol.n_windows }}</b><span>评估窗口</span></div></el-card>
      </el-col>
      <el-col :xs="24" :sm="8">
        <el-card shadow="never"><div class="kpi"><b>{{ protocol.n_recordings }}</b><span>录音（Bootstrap 抽样单位）</span></div></el-card>
      </el-col>
      <el-col :xs="24" :sm="8">
        <el-card shadow="never"><div class="kpi"><b>{{ protocol.n_species }}</b><span>匹配物种</span></div></el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16">
      <el-col v-for="s in sites" :key="s.site" :xs="24" :md="8">
        <el-card shadow="never" class="site-card">
          <div class="site-head">
            <b>{{ s.site }}</b>
            <el-tag size="small" type="info">{{ s.recordings }} 录音 / {{ s.windows }} 窗</el-tag>
          </div>
          <el-table :data="siteRows(s)" size="small" border>
            <el-table-column prop="model" label="模型" min-width="110" />
            <el-table-column label="cmAP" width="80">
              <template #default="{ row }">{{ fmt(row.cmAP) }}</template>
            </el-table-column>
            <el-table-column label="AUROC" width="80">
              <template #default="{ row }">{{ fmt(row.AUROC) }}</template>
            </el-table-column>
          </el-table>
          <p v-if="s.site === 'POZO'" class="pozo">
            ⚠ 仅 {{ s.species_ge5_pos }} 个物种有 ≥5 个正样本，结果为<b>低支持度探索性</b>结论，区间较宽。
          </p>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="mb-card">
      <template #header>
        <div class="pair-head">
          <b>配对比较（方向：A − B）</b>
          <el-radio-group v-model="siteFilter" size="small">
            <el-radio-button value="ALL">全部</el-radio-button>
            <el-radio-button v-for="s in sites" :key="s.site" :value="s.site">{{ s.site }}</el-radio-button>
          </el-radio-group>
        </div>
      </template>
      <el-table :data="filteredPairs" size="small" border max-height="460">
        <el-table-column prop="site" label="站点" width="80" />
        <el-table-column prop="comparison" label="对比（A − B）" min-width="220" />
        <el-table-column label="Δ 点估计" width="100">
          <template #default="{ row }">{{ row.delta != null ? row.delta.toFixed(3) : '—' }}</template>
        </el-table-column>
        <el-table-column label="95%CI (percentile)" min-width="170">
          <template #default="{ row }">{{ ci(row.ci95_percentile) }}</template>
        </el-table-column>
        <el-table-column label="95%CI (BCa)" min-width="170">
          <template #default="{ row }">{{ ci(row.ci95_bca) }}</template>
        </el-table-column>
        <el-table-column label="Bootstrap P(Δ>0)" width="160">
          <template #default="{ row }">{{ row.p_delta_gt0 != null ? row.p_delta_gt0.toFixed(3) : '—' }}</template>
        </el-table-column>
      </el-table>
      <p class="hint small">
        抽样单位=录音：每次有放回抽取站点内录音，并整体纳入该录音全部 {{ protocol.bootstrap?.windows_per_cluster }} 个窗口。
        <b>P(Δ&gt;0) 是 Bootstrap 比例，不是传统假设检验 p 值。</b>
      </p>
    </el-card>

    <el-card shadow="never" class="mb-card">
      <template #header><b>口径与限制（必须与数字一同引用）</b></template>
      <ul class="caveats">
        <li v-for="(c, i) in caveats" :key="i">{{ c }}</li>
      </ul>
      <p class="hint small">
        来源：outputs/external_validation/wabad_final_report_v2/（v2 冻结）；
        严格标签 {{ protocol.positive_windows?.strict }} 正样本窗，OR 敏感性 {{ protocol.positive_windows?.or }}。
      </p>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { api, type WabadSite, type WabadPair } from '@/api'

const sites = ref<WabadSite[]>([])
const pairs = ref<WabadPair[]>([])
const caveats = ref<string[]>([])
const protocol = ref<Record<string, any>>({})
const siteFilter = ref('ALL')

const filteredPairs = computed(() =>
  siteFilter.value === 'ALL' ? pairs.value : pairs.value.filter((p) => p.site === siteFilter.value),
)

function fmt(v?: number) {
  return v == null ? '—' : v.toFixed(3)
}
function ci(v?: number[] | null) {
  if (!v || v.length !== 2) return '—'
  return `[${v[0].toFixed(3)}, ${v[1].toFixed(3)}]`
}
function siteRows(s: WabadSite) {
  return Object.entries(s.models || {}).map(([k, v]) => ({ model: k, ...v }))
}

onMounted(async () => {
  const d = await api.wabadSummary()
  sites.value = d.sites || []
  pairs.value = d.pairs || []
  caveats.value = d.caveats || []
  protocol.value = d.protocol || {}
})
</script>

<style scoped>
.wabad-page { padding: 4px; }
.hint { color: #666; font-size: 13px; margin: 6px 0 14px; line-height: 1.7; }
.hint.small { font-size: 12px; }
.summary-row { margin-bottom: 8px; }
.kpi { display: flex; flex-direction: column; align-items: center; padding: 6px; }
.kpi b { font-size: 24px; color: #2c6e9b; }
.kpi span { font-size: 12px; color: #777; margin-top: 4px; }
.site-card { margin-bottom: 16px; }
.site-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.pozo { font-size: 12px; color: #b06a00; background: #fff8e6; padding: 6px 8px; border-radius: 6px; margin: 8px 0 0; }
.pair-head { display: flex; justify-content: space-between; align-items: center; }
.caveats { margin: 0; padding-left: 18px; font-size: 13px; color: #555; line-height: 1.9; }
</style>
