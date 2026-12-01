<template>
  <div class="overview">
    <div class="page-head">
      <div>
        <h2>数据概览</h2>
        <p>{{ scopeText }}</p>
      </div>
      <div class="head-actions">
        <el-button :icon="Refresh" :loading="loading" @click="load">刷新</el-button>
        <el-button type="primary" :icon="Microphone" @click="router.push('/recognize')">
          开始识别
        </el-button>
      </div>
    </div>

    <!-- 统计卡片 -->
    <div class="stat-grid" v-loading="loading && !stats">
      <div class="stat-card deep">
        <div class="stat-icon"><el-icon><Document /></el-icon></div>
        <div>
          <div class="stat-label">总识别记录</div>
          <div class="stat-value">{{ stats?.total_records ?? '—' }}</div>
          <div class="stat-sub">累计识别次数</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon"><el-icon><Calendar /></el-icon></div>
        <div>
          <div class="stat-label">今日识别</div>
          <div class="stat-value">{{ stats?.today_records ?? '—' }}</div>
          <div class="stat-sub">今天 00:00 起</div>
        </div>
      </div>
      <div class="stat-card amber">
        <div class="stat-icon"><el-icon><Collection /></el-icon></div>
        <div>
          <div class="stat-label">已识别鸟种</div>
          <div class="stat-value">{{ stats?.species_count ?? '—' }}</div>
          <div class="stat-sub">鸟种库共 {{ stats?.species_total ?? '—' }} 种</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon"><el-icon><Aim /></el-icon></div>
        <div>
          <div class="stat-label">平均置信度</div>
          <div class="stat-value">{{ fmtPct(stats?.avg_confidence) }}</div>
          <div class="stat-sub">按各记录 Top-1 计算</div>
        </div>
      </div>
      <div
        class="stat-card clay clickable"
        title="点击查看待复核记录"
        @click="router.push({ path: '/history', query: { status: 'pending' } })"
      >
        <div class="stat-icon"><el-icon><Clock /></el-icon></div>
        <div>
          <div class="stat-label">待复核</div>
          <div class="stat-value">{{ stats?.pending_count ?? '—' }}</div>
          <div class="stat-sub">点击前往处理</div>
        </div>
      </div>
    </div>

    <!-- 图表 -->
    <div class="chart-row">
      <div class="mb-card chart-card trend">
        <h3 class="mb-card-title">近 7 日识别趋势</h3>
        <div ref="trendEl" class="chart" />
      </div>
      <div class="mb-card chart-card pie">
        <h3 class="mb-card-title">复核状态分布</h3>
        <div ref="pieEl" class="chart" />
      </div>
    </div>

    <div class="mb-card chart-card rank">
      <h3 class="mb-card-title">鸟种识别排行 Top 10</h3>
      <div class="rank-wrap">
        <div ref="rankEl" class="chart rank-chart" />
        <div v-if="rankingEmpty" class="empty-mask">
          <el-empty description="暂无识别记录,去识别第一段鸟鸣吧" :image-size="80" />
        </div>
      </div>
      <p v-if="!hasNames && !rankingEmpty" class="hint">
        未加载中文名映射(birdNames.json 为空),当前显示英文名或代码。
      </p>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { Microphone, Refresh } from '@element-plus/icons-vue'
import type { EChartsOption } from 'echarts'
import { api, type StatsCharts, type StatsOverview } from '@/api'
import { useECharts } from '@/utils/useECharts'
import { displayName, hasBirdNames } from '@/utils/birds'
import { REVIEW_META, fmtPct } from '@/utils/format'

const router = useRouter()

const loading = ref(false)
const stats = ref<StatsOverview | null>(null)
const charts = ref<StatsCharts | null>(null)
const hasNames = hasBirdNames()

const trendEl = ref<HTMLElement>()
const pieEl = ref<HTMLElement>()
const rankEl = ref<HTMLElement>()
const trendChart = useECharts(trendEl)
const pieChart = useECharts(pieEl)
const rankChart = useECharts(rankEl)

const scopeText = computed(() =>
  stats.value?.scope === 'all'
    ? '管理员视角:统计全部用户的识别数据'
    : stats.value
      ? '统计你本人上传的识别数据'
      : '正在加载…',
)

// 排行:横向条形图从下往上画,所以反转,让第 1 名在最上面
const rankingItems = computed(() => [...(charts.value?.species_ranking ?? [])].reverse())
const rankingEmpty = computed(() => !charts.value || charts.value.species_ranking.length === 0)

const PALETTE = ['#2f8062', '#5aa98a', '#d9a441', '#c4623f', '#1d5a43']

function renderTrend() {
  const data = charts.value?.trend_7d ?? []
  const option: EChartsOption = {
    color: ['#2f8062'],
    grid: { left: 36, right: 20, top: 24, bottom: 28 },
    tooltip: {
      trigger: 'axis',
      formatter: (p: any) => `${p[0].axisValue}<br/>识别 <b>${p[0].data}</b> 次`,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: data.map((d) => d.date.slice(5)),
      axisLine: { lineStyle: { color: '#c5d4cb' } },
      axisLabel: { color: '#55655d' },
    },
    yAxis: {
      type: 'value',
      minInterval: 1,
      splitLine: { lineStyle: { color: '#e9efe9' } },
      axisLabel: { color: '#8a9a91' },
    },
    series: [
      {
        type: 'line',
        smooth: true,
        symbol: 'circle',
        symbolSize: 8,
        data: data.map((d) => d.count),
        lineStyle: { width: 3 },
        areaStyle: {
          color: {
            type: 'linear',
            x: 0,
            y: 0,
            x2: 0,
            y2: 1,
            colorStops: [
              { offset: 0, color: 'rgba(47,128,98,0.35)' },
              { offset: 1, color: 'rgba(47,128,98,0.02)' },
            ],
          },
        },
      },
    ],
  }
  trendChart.setOption(option)
}

function renderPie() {
  const data = charts.value?.review_distribution ?? []
  const total = data.reduce((s, d) => s + d.count, 0)
  // graphic 文本样式（textAlign）在 echarts 类型中未覆盖，这里局部放宽类型
  const option: any = {
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0, icon: 'circle', textStyle: { color: '#55655d' } },
    graphic: [
      {
        type: 'text',
        left: 'center',
        top: '38%',
        style: {
          text: String(total),
          fontSize: 28,
          fontWeight: 700,
          fill: '#0f2d24',
          textAlign: 'center',
        },
      },
      {
        type: 'text',
        left: 'center',
        top: '38%',
        style: { text: '\n\n条记录', fontSize: 12, fill: '#8a9a91', textAlign: 'center' },
      },
    ],
    series: [
      {
        type: 'pie',
        radius: ['52%', '72%'],
        center: ['50%', '45%'],
        avoidLabelOverlap: true,
        itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 3 },
        label: { show: false },
        data: data.map((d) => ({
          name: REVIEW_META[d.status]?.label ?? d.status,
          value: d.count,
          itemStyle: { color: REVIEW_META[d.status]?.color },
        })),
      },
    ],
  }
  pieChart.setOption(option)
}

function renderRank() {
  const items = rankingItems.value
  const option: EChartsOption = {
    grid: { left: 8, right: 40, top: 8, bottom: 8, containLabel: true },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (p: any) => {
        const it = items[p[0].dataIndex]
        return `${p[0].name}<br/><span style="color:#8a9a91">${it.label}</span><br/>识别 <b>${it.count}</b> 次`
      },
    },
    xAxis: {
      type: 'value',
      minInterval: 1,
      splitLine: { lineStyle: { color: '#e9efe9' } },
      axisLabel: { color: '#8a9a91' },
    },
    yAxis: {
      type: 'category',
      data: items.map((i) => displayName(i.label, i.english_name, i.scientific_name)),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: '#1f2d27', width: 150, overflow: 'truncate' },
    },
    series: [
      {
        type: 'bar',
        barMaxWidth: 22,
        data: items.map((i, idx) => ({
          value: i.count,
          itemStyle: {
            borderRadius: [0, 6, 6, 0],
            color: {
              type: 'linear',
              x: 0,
              y: 0,
              x2: 1,
              y2: 0,
              colorStops: [
                { offset: 0, color: '#5aa98a' },
                { offset: 1, color: idx >= items.length - 3 ? '#d9a441' : '#2f8062' },
              ],
            },
          },
        })),
        label: { show: true, position: 'right', color: '#55655d' },
      },
    ],
  }
  rankChart.setOption(option)
  rankChart.onClick((params) => {
    const it = items[params.dataIndex]
    if (it) router.push(`/species/${encodeURIComponent(it.label)}`)
  })
}

async function load() {
  loading.value = true
  try {
    const [s, c] = await Promise.all([api.statsOverview(), api.statsCharts()])
    stats.value = s
    charts.value = c
    await nextTick()
    renderTrend()
    renderPie()
    renderRank()
  } catch {
    // 错误提示由 axios 拦截器统一弹出
  } finally {
    loading.value = false
  }
}

onMounted(load)
</script>

<style scoped>
.head-actions {
  display: flex;
  gap: 10px;
}
.stat-card.clickable {
  cursor: pointer;
  transition: transform 0.2s, box-shadow 0.2s;
}
.stat-card.clickable:hover {
  transform: translateY(-2px);
  box-shadow: var(--mb-shadow-hover);
}
.chart-row {
  display: grid;
  grid-template-columns: 1.7fr 1fr;
  gap: 16px;
  margin: 16px 0;
}
.chart-card .chart {
  width: 100%;
  height: 300px;
}
.rank-wrap {
  position: relative;
}
.rank-chart {
  height: 380px !important;
}
.empty-mask {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  background: rgba(255, 255, 255, 0.92);
}
.hint {
  margin: 8px 0 0;
  font-size: 12px;
  color: var(--mb-text-3);
}
@media (max-width: 1000px) {
  .chart-row {
    grid-template-columns: 1fr;
  }
}
</style>