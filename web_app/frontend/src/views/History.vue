<template>
  <div class="history">
    <div class="page-head">
      <div>
        <h2>识别记录</h2>
        <p>{{ isAdmin ? '管理员视角:全部用户的识别记录,可进行复核' : '你本人上传的识别记录' }}</p>
      </div>
      <el-button :icon="Refresh" :loading="loading" @click="load">刷新</el-button>
    </div>

    <!-- ================= 筛选 ================= -->
    <div class="mb-card filter-card">
      <el-form inline class="filters" @submit.prevent>
        <el-form-item>
          <el-input
            v-model="filters.keyword"
            placeholder="鸟名(中/英/学名)、代码或文件名"
            clearable
            :prefix-icon="Search"
            style="width: 264px"
            @keyup.enter="search"
            @clear="search"
          />
        </el-form-item>
        <el-form-item>
          <el-select
            v-model="filters.status"
            placeholder="复核状态"
            clearable
            style="width: 130px"
            @change="search"
          >
            <el-option v-for="(m, k) in REVIEW_META" :key="k" :value="k" :label="m.label" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-select
            v-model="filters.model_name"
            placeholder="识别模型"
            clearable
            style="width: 160px"
            @change="search"
          >
            <el-option v-for="m in models" :key="m.name" :value="m.name" :label="m.display_name" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-select
            v-model="filters.device_code"
            placeholder="设备"
            clearable
            style="width: 170px"
            @change="search"
          >
            <el-option
              v-for="d in devices"
              :key="d.code"
              :value="d.code"
              :label="`${d.code} · ${d.name}`"
            />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-date-picker
            v-model="filters.range"
            type="daterange"
            range-separator="至"
            start-placeholder="开始日期"
            end-placeholder="结束日期"
            value-format="YYYY-MM-DD"
            :shortcuts="dateShortcuts"
            style="width: 250px"
            @change="search"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="search">查询</el-button>
          <el-button @click="reset">重置</el-button>
        </el-form-item>
      </el-form>

      <div v-if="presetLabel" class="chips">
        <el-tag closable effect="light" round @close="clearPresetLabel">
          鸟种:{{ displayName(presetLabel) }}
          <span class="mono muted">{{ presetLabel }}</span>
        </el-tag>
      </div>
      <p v-if="!hasNames" class="hint">
        未加载中文名映射(birdNames.json 为空),搜索只支持英文名、学名、代码与文件名。
      </p>
    </div>

    <!-- ================= 表格 ================= -->
    <div class="mb-card table-card">
      <el-table
        :data="items"
        v-loading="loading"
        stripe
        row-key="id"
        class="clickable-table"
        empty-text="没有符合条件的记录"
        @row-click="(r: HistoryItem) => openDetail(r.id)"
      >
        <el-table-column label="识别结果" min-width="240">
          <template #default="{ row }">
            <div class="bird-cell">
              <BirdThumb :label="row.top1_label" :size="44" :radius="10" />
              <div class="bird-text">
                <div class="zh-name">{{ nmRow(row) }}</div>
                <div class="latin small">{{ scRow(row) }}</div>
              </div>
            </div>
          </template>
        </el-table-column>

        <el-table-column label="置信度" width="160">
          <template #default="{ row }">
            <div class="conf-bar">
              <div class="track">
                <div class="fill" :style="{ width: pctW(row.top1_confidence) }" />
              </div>
              <span class="num">{{ fmtPct(row.top1_confidence) }}</span>
            </div>
          </template>
        </el-table-column>

        <el-table-column label="音频文件" min-width="190" show-overflow-tooltip>
          <template #default="{ row }">
            <div>{{ row.filename }}</div>
            <div class="small muted">
              {{ fmtDuration(row.duration) }}
              <template v-if="row.num_windows > 1"> · {{ row.num_windows }} 段</template>
            </div>
          </template>
        </el-table-column>

        <el-table-column label="模型" min-width="130" show-overflow-tooltip>
          <template #default="{ row }">{{ row.display_name || row.model_name || '—' }}</template>
        </el-table-column>

        <el-table-column label="设备" width="130" show-overflow-tooltip>
          <template #default="{ row }">
            <span class="mono">{{ row.device?.code ?? '—' }}</span>
          </template>
        </el-table-column>

        <el-table-column v-if="isAdmin" label="用户" width="110" show-overflow-tooltip>
          <template #default="{ row }">{{ row.username ?? '—' }}</template>
        </el-table-column>

        <el-table-column label="复核状态" width="130" align="center">
          <template #default="{ row }">
            <el-tag :type="reviewTag(row)" size="small" round>
              {{ tableReviewLabel(row) }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="识别时间" width="170">
          <template #default="{ row }">
            <span class="small">{{ fmtDateTime(row.created_at) }}</span>
          </template>
        </el-table-column>

        <el-table-column label="操作" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" :icon="View" @click.stop="openDetail(row.id)">
              详情
            </el-button>
            <!-- ✨复核按钮移至列表操作列，仅管理员可见 -->
            <el-button
              v-if="isAdmin && canReviewRow(row)"
              link
              type="warning"
              :icon="Check"
              @click.stop="openReviewDialog(row)"
            >
              复核
            </el-button>
            <el-button
              link
              type="danger"
              :icon="Delete"
              @click.stop="removeRecord(row.id, row.filename)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <div class="pager">
        <el-pagination
          v-model:current-page="page"
          v-model:page-size="pageSize"
          :total="total"
          :page-sizes="[10, 20, 50, 100]"
          layout="total, sizes, prev, pager, next, jumper"
          background
          @current-change="load"
          @size-change="onSizeChange"
        />
      </div>
    </div>

    <!-- 复核弹窗（从抽屉移出来，列表行触发） -->
    <el-dialog v-model="reviewDialogOpen" title="记录复核" width="520px">
      <div v-if="reviewTargetRow">
        <div class="rev-row-info">
          <p>记录ID：{{ reviewTargetRow.id }}</p>
          <p>当前状态：<el-tag :type="reviewTag(reviewTargetRow)">{{ tableReviewLabel(reviewTargetRow) }}</el-tag></p>
        </div>
        <el-form label-position="top">
          <el-form-item label="设置复核结果">
            <el-radio-group v-model="reviewDialogStatus">
              <el-radio value="pending">待复核</el-radio>
              <el-radio value="trusted">可信</el-radio>
              <el-radio value="untrusted">不可信</el-radio>
              <el-radio value="confirmed">已确认</el-radio>
            </el-radio-group>
          </el-form-item>
          <el-form-item v-if="reviewDialogStatus === 'confirmed'" label="确认结果">
            <el-radio-group v-model="reviewDialogResult">
              <el-radio value="trusted">已确认可信</el-radio>
              <el-radio value="untrusted">已确认不可信</el-radio>
            </el-radio-group>
          </el-form-item>
          <el-form-item label="复核备注">
            <el-input v-model="reviewDialogNote" type="textarea" rows="4" placeholder="选填，填写复核说明"></el-input>
          </el-form-item>
        </el-form>
      </div>
      <template #footer>
        <el-button @click="reviewDialogOpen = false">取消</el-button>
        <el-button type="primary" :loading="reviewing" @click="submitReviewDialog">确认提交</el-button>
      </template>
    </el-dialog>

    <!-- ================= 详情抽屉 ================= -->
    <el-drawer
      v-model="drawerOpen"
      class="mb-drawer"
      size="780px"
      title="识别详情"
      destroy-on-close
    >
      <div v-loading="detailLoading" class="drawer-body">
        <template v-if="detail">
          <!-- 主结果 -->
          <div class="d-hero">
            <BirdThumb :label="detail.top1_label" :size="104" :radius="16" />
            <div class="d-hero-main">
              <div class="d-name zh-name">
                {{ displayName(detail.top1_label, detail.english_name, detail.scientific_name) }}
              </div>
              <div class="d-sub">
                <span class="latin">
                  {{ subName(detail.top1_label, detail.english_name, detail.scientific_name) }}
                </span>
                <span class="mono muted">{{ detail.top1_label ?? '—' }}</span>
              </div>
              <div class="d-tags">
                <el-tag :type="detailReviewTag" size="small" round>
                  {{ detailReviewLabel }}
                </el-tag>
                <el-tag v-if="detail.is_long_audio" size="small" type="info" round>
                  长音频 · {{ detail.num_windows }} 段
                </el-tag>
              </div>
            </div>
            <div class="d-conf">
              <b>{{ fmtPct(detail.top1_confidence) }}</b>
              <span>置信度</span>
            </div>
          </div>

          <el-alert
            v-if="detail.warning"
            :title="detail.warning"
            type="warning"
            show-icon
            :closable="false"
            class="d-gap"
          />

          <!-- ✨模块改名：音频与推理元信息，删除硬件字段 -->
          <section class="d-sec">
            <h4>音频与推理元信息</h4>
            <div class="meta-grid">
              <div class="wide"><label>文件名</label><span>{{ detail.filename }}</span></div>
              <div><label>时长</label><span>{{ fmtDuration(detail.duration) }}</span></div>
              <div><label>采样率</label><span>{{ detail.sample_rate ?? '—' }} Hz</span></div>
              <div><label>声道</label><span>{{ detail.channels ?? '—' }}</span></div>
              <div><label>格式</label><span>{{ detail.audio_format ?? '—' }}</span></div>
              <div><label>模型</label><span>{{ detail.display_name || detail.model_name || '—' }}</span></div>
              <div><label>推理耗时</label><span>{{ fmtMs(detail.inference_ms) }}</span></div>
              <div>
                <label>设备</label>
                <span>{{ detail.device ? `${detail.device.code} · ${detail.device.name}` : '—' }}</span>
              </div>
              <div><label>上传用户</label><span>{{ detail.username ?? '—' }}</span></div>
              <div><label>识别时间</label><span>{{ fmtDateTime(detail.created_at) }}</span></div>
            </div>
          </section>

          <!-- ✨复核信息展示（仅查看，移除el-steps步骤条，抽屉内不能修改状态） -->
          <section class="d-sec">
            <h4>复核信息</h4>
            <div class="review-info">
              <div><label>当前复核状态：</label><el-tag :type="detailReviewTag" size="small" round>{{ detailReviewLabel }}</el-tag></div>
              <div v-if="detail.review.reviewed_at" class="small">
                <span class="muted">最近复核:</span>
                {{ detail.review.reviewed_by ?? '—' }} · {{ fmtDateTime(detail.review.reviewed_at) }}
              </div>
              <div v-if="detail.review.note" class="review-note">
                <span class="muted">备注:</span>{{ detail.review.note }}
              </div>
            </div>
            <p class="muted small">复核操作请返回列表页，点击该行的【复核】按钮。</p>
          </section>

          <!-- 鸟种科普摘要 -->
          <section v-if="detail.species" class="d-sec">
            <h4>鸟种科普</h4>
            <div class="sp-line">
              <el-tag
                v-if="conservationMeta(detail.species.conservation_status)"
                size="small"
                effect="dark"
                round
                :color="conservationMeta(detail.species.conservation_status)!.color"
                style="border: 0"
              >
                {{ conservationMeta(detail.species.conservation_status)!.label }}
              </el-tag>
              <el-tag v-if="detail.species.family" size="small" effect="plain" round>
                {{ detail.species.family }}
              </el-tag>
              <el-tag v-if="detail.species.genus" size="small" effect="plain" round>
                {{ detail.species.genus }}
              </el-tag>
            </div>
            <p v-if="detail.species.morphology" class="sp-text">{{ detail.species.morphology }}</p>
            <p v-else class="muted small">暂无形态资料</p>
            <el-button link type="primary" @click="goSpecies(detail.species.primary_label)">
              查看完整科普 →
            </el-button>
          </section>

          <!-- Top5 -->
          <section class="d-sec">
            <h4>Top-5 候选鸟种</h4>
            <div class="top5">
              <div v-for="(t, i) in detail.top5" :key="t.label" class="top5-row">
                <span class="rank" :class="{ first: i === 0 }">{{ i + 1 }}</span>
                <div class="top5-name">
                  <a class="zh-name link" @click="goSpecies(t.label)">{{ nmT(t) }}</a>
                  <div class="small">
                    <span v-if="scT(t)" class="latin">{{ scT(t) }}</span>
                    <span class="mono muted"> {{ t.label }}</span>
                  </div>
                </div>
                <div class="conf-bar">
                  <div class="track"><div class="fill" :style="{ width: pctW(t.confidence) }" /></div>
                  <span class="num">{{ fmtPct(t.confidence) }}</span>
                </div>
              </div>
            </div>
          </section>

          <!-- 多模型对比 -->
          <section v-if="compareRows.length > 1" class="d-sec">
            <h4>多模型对比</h4>
            <el-table :data="compareRows" size="small" stripe>
              <el-table-column label="模型" min-width="130">
                <template #default="{ row }">
                  <b>{{ row.display_name || row.model }}</b>
                </template>
              </el-table-column>
              <el-table-column label="Top-1 鸟种" min-width="150">
                <template #default="{ row }">
                  <span v-if="row.error" class="err-text">{{ row.error }}</span>
                  <span v-else-if="row.top5?.length" class="zh-name">{{ nmT(row.top5[0]) }}</span>
                  <span v-else class="muted">—</span>
                </template>
              </el-table-column>
              <el-table-column label="置信度" width="90" align="right">
                <template #default="{ row }">
                  {{ row.error || !row.top5?.length ? '—' : fmtPct(row.top5[0].confidence) }}
                </template>
              </el-table-column>
            </el-table>
          </section>

          <!-- 分段 -->
          <section v-if="detail.segments.length" class="d-sec">
            <h4>滑窗分段结果({{ detail.segments.length }} 段)</h4>
            <div v-if="detail.segments.length > 1" class="timeline">
              <div
                v-for="s in detail.segments"
                :key="s.index"
                class="tl-seg"
                :style="{
                  flexGrow: Math.max(s.end - s.start, 0.1),
                  background: segColor(s.top1_confidence),
                }"
                :title="`${fmtTimeMark(s.start)} - ${fmtTimeMark(s.end)}  ${nmSeg(s)}  ${fmtPct(s.top1_confidence)}`"
              />
            </div>
            <el-table :data="detail.segments" size="small" stripe max-height="320" row-key="index">
              <el-table-column prop="index" label="#" width="50" />
              <el-table-column label="时间段" width="150">
                <template #default="{ row }">
                  <span class="mono">{{ fmtTimeMark(row.start) }} – {{ fmtTimeMark(row.end) }}</span>
                </template>
              </el-table-column>
              <el-table-column label="识别结果" min-width="150">
                <template #default="{ row }">
                  <span class="zh-name">{{ nmSeg(row) }}</span>
                </template>
              </el-table-column>
              <el-table-column label="置信度" width="150">
                <template #default="{ row }">
                  <div class="conf-bar">
                    <div class="track">
                      <div class="fill" :style="{ width: pctW(row.top1_confidence) }" />
                    </div>
                    <span class="num">{{ fmtPct(row.top1_confidence) }}</span>
                  </div>
                </template>
              </el-table-column>
            </el-table>
          </section>

          <!-- 内联特征分析 -->
          <section class="d-sec">
            <div class="sec-head">
              <h4>音频特征分析</h4>
              <el-tooltip
                :disabled="detail.audio_available"
                content="原始音频文件已不存在,无法分析"
                placement="top"
              >
                <span>
                  <el-button
                    size="small"
                    :icon="DataLine"
                    :loading="analyzing"
                    :disabled="!detail.audio_available"
                    @click="loadAnalysis"
                  >
                    {{ analysis ? '重新分析' : '加载特征分析' }}
                  </el-button>
                </span>
              </el-tooltip>
            </div>
            <div v-if="analyzing" class="muted small pad">
              <el-icon class="is-loading"><Loading /></el-icon> 正在计算波形、Log-Mel 与 RMS…
            </div>
            <template v-if="analysis">
              <AnalysisCharts
                :analysis="analysis"
                :results="detail.results"
                :record-id="detail.id"
              />
            </template>
            <p v-else class="muted small">点击右上角按钮,查看波形、Log-Mel、FFT/STFT 频谱与模型特征。</p>
          </section>

          <div class="d-foot">
            <el-button
              type="danger"
              plain
              :icon="Delete"
              @click="removeRecord(detail.id, detail.filename)"
            >
              删除该记录
            </el-button>
          </div>
        </template>
      </div>
    </el-drawer>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Check, DataLine, Delete, Loading, Refresh, Search, View } from '@element-plus/icons-vue'
import {
  api,
  type AudioAnalyzeResponse,
  type DeviceItem,
  type HistoryItem,
  type HistoryQuery,
  type ModelInfoItem,
  type RecordDetail,
  type ReviewStatus,
  type SegmentItem,
  type Top5Item,
} from '@/api'
import AnalysisCharts from '@/components/AnalysisCharts.vue'
import BirdThumb from '@/components/BirdThumb.vue'
import { isAdmin } from '@/utils/auth'
import { displayName, hasBirdNames, labelsByZh, subName } from '@/utils/birds'
import {
  REVIEW_META,
  conservationMeta,
  fmtDateTime,
  fmtDuration,
  fmtMs,
  fmtPct,
  fmtTimeMark,
} from '@/utils/format'

const route = useRoute()
const router = useRouter()
const hasNames = hasBirdNames()

/* ------------------------------ 筛选与列表 ------------------------------ */
const loading = ref(false)
const items = ref<HistoryItem[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = ref(20)

const filters = reactive({
  keyword: '',
  status: '' as ReviewStatus | '',
  model_name: '',
  device_code: '',
  range: null as [string, string] | null,
})
/** 来自 ?label= 的预置鸟种筛选 */
const presetLabel = ref('')

const models = ref<ModelInfoItem[]>([])
const devices = ref<DeviceItem[]>([])

const dateShortcuts = [
  { text: '今天', value: () => [new Date(), new Date()] },
  {
    text: '近 7 天',
    value: () => {
      const end = new Date()
      const start = new Date()
      start.setDate(start.getDate() - 6)
      return [start, end]
    },
  },
  {
    text: '近 30 天',
    value: () => {
      const end = new Date()
      const start = new Date()
      start.setDate(start.getDate() - 29)
      return [start, end]
    },
  },
]

// ✨复核弹窗状态
const reviewDialogOpen = ref(false)
const reviewTargetRow = ref<HistoryItem | null>(null)
const reviewDialogStatus = ref<ReviewStatus>('pending')
const reviewDialogResult = ref<'trusted' | 'untrusted'>('trusted')
const reviewDialogNote = ref('')
const reviewing = ref(false)

const nmRow = (r: HistoryItem) => displayName(r.top1_label, r.english_name, r.scientific_name)
const scRow = (r: HistoryItem) => subName(r.top1_label, r.english_name, r.scientific_name)
const nmT = (t?: Top5Item | null) =>
  t ? displayName(t.label, t.english_name, t.scientific_name) : '—'
const scT = (t?: Top5Item | null) =>
  t ? subName(t.label, t.english_name, t.scientific_name) : ''
const nmSeg = (s: SegmentItem) => displayName(s.top1_label, s.english_name, s.scientific_name)
const pctW = (v?: number | null) => `${Math.max(0, Math.min(1, v ?? 0)) * 100}%`
const segColor = (v?: number | null) =>
  `rgba(47,128,98,${0.18 + Math.max(0, Math.min(1, v ?? 0)) * 0.82})`

// ✨列表状态显示：处理confirmed拆分为“已确认可信 / 已确认不可信”
function tableReviewLabel(row: HistoryItem): string {
  const s = row.review_status
  if (s === 'confirmed') {
    const cr = row.review?.confirmed_result
    return cr === 'untrusted' ? '已确认不可信' : '已确认可信'
  }
  return REVIEW_META[s]?.label ?? s
}
function reviewTag(row: HistoryItem): string {
  const s = row.review_status
  if (s === 'confirmed') {
    const cr = row.review?.confirmed_result
    return cr === 'untrusted' ? 'danger' : 'success'
  }
  return REVIEW_META[s]?.tag || 'info'
}
// 是否允许复核（管理员，所有状态都允许修改）
function canReviewRow(row: HistoryItem): boolean {
  return isAdmin.value
}
function openReviewDialog(row: HistoryItem) {
  reviewTargetRow.value = row
  reviewDialogStatus.value = row.review_status as ReviewStatus
  reviewDialogResult.value = row.review?.confirmed_result === 'untrusted' ? 'untrusted' : 'trusted'
  reviewDialogNote.value = row.review?.note ?? ''
  reviewDialogOpen.value = true
}
async function submitReviewDialog() {
  if (!reviewTargetRow.value) return
  reviewing.value = true
  try {
    const targetId = reviewTargetRow.value.id
    const res = await api.reviewRecord(
      targetId,
      reviewDialogStatus.value,
      reviewDialogNote.value.trim() || undefined,
      reviewDialogStatus.value === 'confirmed' ? reviewDialogResult.value : undefined
    )
    ElMessage.success('复核已保存')
    reviewDialogOpen.value = false
    // 更新列表行(带 review,保证“已确认可信 / 已确认不可信”立即正确)
    const idx = items.value.findIndex(x => x.id === targetId)
    if (idx >= 0) {
      items.value[idx] = {
        ...items.value[idx],
        review_status: res.record.review_status,
        reviewed_at: res.record.reviewed_at,
        review: res.record.review,
      }
    }
    if (detail.value?.id === targetId) {
      detail.value = {
        ...detail.value,
        review_status: res.record.review_status,
        reviewed_at: res.record.reviewed_at,
        review: res.record.review,
      }
    }
  } catch (err) {
    /* 拦截器提示 */
  } finally {
    reviewing.value = false
  }
}

// ✨详情抽屉的状态计算属性
const detailReviewLabel = computed(() => {
  if (!detail.value) return ''
  const s = detail.value.review_status
  if (s === 'confirmed') {
    const cr = detail.value.review?.confirmed_result
    return cr === 'untrusted' ? '已确认不可信' : '已确认可信'
  }
  return REVIEW_META[s]?.label ?? s
})
const detailReviewTag = computed(() => {
  if (!detail.value) return 'info'
  const s = detail.value.review_status
  if (s === 'confirmed') {
    const cr = detail.value.review?.confirmed_result
    return cr === 'untrusted' ? 'danger' : 'success'
  }
  return REVIEW_META[s]?.tag || 'info'
})

function buildQuery(): HistoryQuery {
  const q: HistoryQuery = {
    page: page.value,
    page_size: pageSize.value,
    model_name: filters.model_name,
    device_code: filters.device_code,
    status: filters.status,
  }
  const kw = filters.keyword.trim()
  if (presetLabel.value) {
    q.labels = presetLabel.value
    if (kw) q.keyword = kw
  } else if (kw) {
    const ls = labelsByZh(kw)
    if (ls.length) q.labels = ls.join(',')
    else q.keyword = kw
  }
  if (filters.range) {
    q.start_date = filters.range[0]
    q.end_date = filters.range[1]
  }
  return q
}

let reqId = 0
async function load() {
  const id = ++reqId
  loading.value = true
  try {
    const resp = await api.history(buildQuery())
    if (id !== reqId) return
    items.value = resp.items
    total.value = resp.total
  } catch {
    /* 拦截器已提示 */
  } finally {
    if (id === reqId) loading.value = false
  }
}

function search() {
  page.value = 1
  load()
}
function onSizeChange() {
  page.value = 1
  load()
}
function reset() {
  filters.keyword = ''
  filters.status = ''
  filters.model_name = ''
  filters.device_code = ''
  filters.range = null
  presetLabel.value = ''
  search()
}
function clearPresetLabel() {
  presetLabel.value = ''
  search()
}

async function loadFilterOptions() {
  try {
    models.value = (await api.listModels()).models
  } catch {}
  try {
    devices.value = (await api.listDevices()).items
  } catch {}
}

/* ------------------------------ 详情抽屉 ------------------------------ */
const drawerOpen = ref(false)
const detail = ref<RecordDetail | null>(null)
const detailLoading = ref(false)
const analysis = ref<AudioAnalyzeResponse | null>(null)
const analyzing = ref(false)
let openedId = 0

async function openDetail(id: number) {
  openedId = id
  drawerOpen.value = true
  detail.value = null
  analysis.value = null
  detailLoading.value = true
  try {
    const d = await api.recordDetail(id)
    if (openedId !== id) return
    detail.value = d
  } catch {
    if (openedId === id) drawerOpen.value = false
  } finally {
    if (openedId === id) detailLoading.value = false
  }
}

async function loadAnalysis() {
  const d = detail.value
  if (!d || analyzing.value) return
  analyzing.value = true
  try {
    const a = await api.recordAnalysis(d.id)
    if (detail.value?.id === d.id) analysis.value = a
  } catch {} finally {
    analyzing.value = false
  }
}

const compareRows = computed(() => detail.value?.results ?? [])

/* ------------------------------ 删除 ------------------------------ */
async function removeRecord(id: number, filename: string) {
  try {
    await ElMessageBox.confirm(
      `确定删除记录 #${id}(${filename})吗?分段结果和已保存的音频也会一并删除,不可恢复。`,
      '删除确认',
      { type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消' },
    )
  } catch {
    return
  }
  try {
    await api.deleteRecord(id)
    ElMessage.success('已删除')
    if (detail.value?.id === id) drawerOpen.value = false
    if (items.value.length === 1 && page.value > 1) page.value -= 1
    await load()
  } catch {}
}

function goSpecies(label: string) {
  router.push(`/species/${encodeURIComponent(label)}`)
}

/* ------------------------------ 初始化 ------------------------------ */
onMounted(async () => {
  const s = route.query.status
  if (typeof s === 'string' && s in REVIEW_META) filters.status = s as ReviewStatus
  const l = route.query.label
  if (typeof l === 'string' && l) presetLabel.value = l

  loadFilterOptions()
  await load()

  const open = Number(route.query.open)
  if (Number.isInteger(open) && open > 0) openDetail(open)
})
</script>

<style scoped>
.filter-card {
  margin-bottom: 16px;
  padding-bottom: 6px;
}
.filters :deep(.el-form-item) {
  margin-bottom: 14px;
  margin-right: 12px;
}
.chips {
  margin: -2px 0 12px;
}
.hint {
  margin: 0 0 10px;
  font-size: 12px;
  color: var(--mb-text-3);
}
.table-card {
  padding: 8px 8px 16px;
}
.clickable-table :deep(.el-table__row) {
  cursor: pointer;
}
.bird-cell {
  display: flex;
  align-items: center;
  gap: 12px;
}
.bird-text {
  min-width: 0;
}
.small {
  font-size: 12px;
}
.pager {
  display: flex;
  justify-content: flex-end;
  padding: 16px 12px 0;
}
.err-text {
  color: var(--mb-clay);
  font-size: 13px;
}

/* ---------- 抽屉 ---------- */
.drawer-body {
  min-height: 200px;
  padding: 0 4px 12px;
}
.d-hero {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 16px;
  border-radius: 14px;
  background:
    radial-gradient(400px 160px at 100% 0%, rgba(217, 164, 65, 0.16), transparent 60%),
    linear-gradient(135deg, #fff, var(--mb-green-50));
  border: 1px solid var(--mb-border);
}
.d-hero-main {
  flex: 1;
  min-width: 0;
}
.d-name {
  font-size: 24px;
  line-height: 1.25;
}
.d-sub {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin: 2px 0 8px;
  font-size: 13px;
}
.d-tags {
  display: flex;
  gap: 8px;
}
.d-conf {
  flex: none;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 10px 16px;
  border-radius: 12px;
  background: #fff;
  border: 1px solid var(--mb-border);
}
.d-conf b {
  font-size: 26px;
  color: var(--mb-primary);
  font-variant-numeric: tabular-nums;
}
.d-conf span {
  font-size: 12px;
  color: var(--mb-text-3);
}
.d-gap {
  margin-top: 14px;
  border-radius: 10px;
}
.d-sec {
  margin-top: 22px;
}
.d-sec h4 {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0 0 12px;
  font-size: 15px;
  color: var(--mb-green-800);
}
.d-sec h4::before {
  content: '';
  width: 4px;
  height: 14px;
  border-radius: 2px;
  background: linear-gradient(180deg, var(--mb-amber), var(--mb-primary));
}
.sec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.sec-head h4 {
  margin: 0;
}
.pad {
  padding: 8px 0;
}
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 12px 18px;
}
.meta-grid > div {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.meta-grid .wide {
  grid-column: span 2;
}
.meta-grid label {
  font-size: 12px;
  color: var(--mb-text-3);
}
.meta-grid span {
  font-size: 14px;
  word-break: break-all;
}

.review-info {
  display: grid;
  gap: 6px;
  margin-bottom: 12px;
}
.review-note {
  padding: 8px 12px;
  border-radius: 8px;
  background: var(--mb-amber-soft);
  font-size: 13px;
  white-space: pre-wrap;
}

.sp-line {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.sp-text {
  margin: 0 0 6px;
  font-size: 14px;
  line-height: 1.75;
  color: var(--mb-text-2);
  display: -webkit-box;
  -webkit-line-clamp: 4;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.top5 {
  display: grid;
  gap: 12px;
}
.top5-row {
  display: grid;
  grid-template-columns: 28px minmax(0, 1fr) 180px;
  align-items: center;
  gap: 12px;
}
.rank {
  width: 26px;
  height: 26px;
  border-radius: 8px;
  display: grid;
  place-items: center;
  font-size: 13px;
  font-weight: 700;
  color: var(--mb-text-2);
  background: var(--mb-green-50);
}
.rank.first {
  color: #fff;
  background: linear-gradient(135deg, #c98c25, var(--mb-amber));
}
.top5-name .link {
  cursor: pointer;
}
.top5-name .link:hover {
  color: var(--mb-primary);
  text-decoration: underline;
}

.timeline {
  display: flex;
  gap: 2px;
  height: 16px;
  margin-bottom: 12px;
  border-radius: 6px;
  overflow: hidden;
}
.tl-seg {
  flex-basis: 0;
  min-width: 3px;
}
.d-foot {
  margin-top: 28px;
  padding-top: 16px;
  border-top: 1px dashed var(--mb-border);
  display: flex;
  justify-content: flex-end;
}
</style>

<style>
.mb-drawer {
  max-width: 100vw;
}
</style>