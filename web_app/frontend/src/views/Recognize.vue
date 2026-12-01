<template>
  <div class="recognize">
    <div class="page-head">
      <div>
        <h2>声音识别</h2>
        <p>上传鸟鸣音频，点击开始分析，查看识别结果与音频分析</p>
      </div>
    </div>

    <!-- 左栏：音频上传 + 识别设置；右栏：识别/音频分析结果 -->
    <div class="workspace">
      <aside class="left-panel">
        <div class="mb-card">
        <h3 class="mb-card-title">音频文件</h3>
        <el-upload drag :auto-upload="false" :show-file-list="false" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus" :on-change="onFileChange">
          <el-icon class="up-icon"><UploadFilled /></el-icon>
          <div class="el-upload__text">拖拽音频到此处,或 <em>点击选择</em></div>
          <template #tip><div class="up-tip">支持 wav / mp3 / flac / ogg / m4a 等常见音频格式</div></template>
        </el-upload>

        <div v-if="file" class="file-box">
          <div class="file-line">
            <el-icon><Headset /></el-icon>
            <span class="file-name" :title="file.name">{{ file.name }}</span>
            <span class="muted">{{ fmtSize(file.size) }}</span>
            <el-button link type="danger" :icon="Delete" @click="clearAll">移除</el-button>
          </div>
          <audio v-if="previewUrl" :src="previewUrl" controls preload="metadata" />
        </div>
      </div>

      <div class="mb-card">
        <h3 class="mb-card-title">识别设置</h3>
        <el-form label-position="top" class="settings">
          <el-form-item label="识别模式">
            <el-radio-group v-model="mode">
              <el-radio-button value="single">单模型</el-radio-button>
              <el-radio-button value="multi">多模型（可多选）</el-radio-button>
            </el-radio-group>
          </el-form-item>
          <el-form-item v-if="mode === 'single'" label="识别模型">
            <el-select v-model="selectedModel" :loading="modelsLoading" placeholder="请选择模型" style="width: 100%">
              <el-option-group v-for="g in modelGroups" :key="g.family" :label="g.label">
                <el-option v-for="m in g.items" :key="m.name" :value="m.name" :label="m.display_name + (m.loaded ? '' : '(未加载)')" :disabled="!m.loaded">
                  <div class="opt">
                    <span>{{ m.display_name_cn || m.display_name }}</span>
                    <el-tag v-if="m.loaded" size="small" effect="plain" round>{{ m.family || m.device || 'cpu' }}</el-tag>
                    <el-tag v-else size="small" type="danger" effect="plain" round>未加载</el-tag>
                    <span class="opt-meta">{{ m.n_params ? (m.n_params / 1000).toFixed(0) + 'k' : '' }}</span>
                  </div>
                </el-option>
              </el-option-group>
            </el-select>
            <div class="proto-tip">系统按 5 s 窗口 / 2.5 s 步长滑窗推理；模型介绍中的 BirdCLEF Macro-F1 为离线研究指标，不是实时识别准确率。</div>
          </el-form-item>
          <el-form-item v-else label="选择模型（2–5 个）">
            <el-select v-model="picked" multiple collapse-tags collapse-tags-tooltip :loading="modelsLoading" placeholder="请选择至少两个模型" style="width: 100%">
              <el-option-group v-for="g in modelGroups" :key="g.family" :label="g.label">
                <el-option v-for="m in g.items" :key="m.name" :value="m.name" :label="m.display_name + (m.loaded ? '' : '(未加载)')" :disabled="!m.loaded">
                  <div class="opt">
                    <span>{{ m.display_name_cn || m.display_name }}</span>
                    <el-tag v-if="m.loaded" size="small" effect="plain" round>{{ m.family || m.device || 'cpu' }}</el-tag>
                    <el-tag v-else size="small" type="danger" effect="plain" round>未加载</el-tag>
                    <span class="opt-meta">{{ m.n_params ? (m.n_params / 1000).toFixed(0) + 'k' : '' }}</span>
                  </div>
                </el-option>
              </el-option-group>
            </el-select>
            <div class="proto-tip">勾选 2–5 个模型后点击「开始识别」，将并列运行并对比结果；普通用户的比较结果不保存。</div>
          </el-form-item>
          <el-form-item v-if="isAdmin" label="归属设备(仅管理员可选)">
            <el-select v-model="deviceCode" clearable placeholder="默认:USER-UPLOAD" style="width: 100%">
              <el-option v-for="d in devices" :key="d.code" :value="d.code" :label="`${d.code} · ${d.name}`" :disabled="!d.is_active" />
            </el-select>
          </el-form-item>
        </el-form>

        <div class="actions">
          <el-button type="primary" size="large" :icon="Microphone" :loading="predicting" :disabled="!file || (mode === 'single' ? !selectedModel : picked.length < 2)" @click="runAll">
            {{ predicting ? '分析中…' : '开始识别' }}
          </el-button>
        </div>
        </div>
      </aside>

      <section class="right-panel">
        <div class="result-container">
      <!-- ✨替换面包屑：对称按钮切换，激活使用项目绿色背景 -->
      <div class="tab-buttons">
        <el-button
          :type="activeTab === 'result' ? 'primary' : ''"
          :class="{ 'tab-active': activeTab === 'result' }"
          @click="activeTab = 'result'"
        >
          识别结果
        </el-button>
        <el-button
          :type="activeTab === 'features' ? 'primary' : ''"
          :class="{ 'tab-active': activeTab === 'features' }"
          @click="activeTab = 'features'"
        >
          音频分析
        </el-button>
      </div>

      <!-- 识别结果视图 -->
      <div v-show="activeTab === 'result'">
        <div v-if="predicting" class="mb-card state-card">
          <el-icon class="is-loading" :size="34"><Loading /></el-icon>
          <p>模型推理中,长音频或多模型对比可能需要较长时间…</p>
        </div>
        <div v-else-if="!result" class="mb-card state-card">
          <el-empty :image-size="96" description="选择音频并点击「开始识别」，结果会显示在这里" />
        </div>
        <template v-else>
          <!-- 多模型对比 -->
          <div v-if="result.results.length > 1" class="mb-card">
            <h3 class="mb-card-title">多模型对比</h3>
            <el-table :data="result.results" size="default" stripe>
              <el-table-column label="模型" min-width="150">
                <template #default="{ row }"><b>{{ row.display_name || row.model }}</b><el-tag v-if="row.model === result.primary_model" size="small" type="warning" round class="ml">主结果</el-tag></template>
              </el-table-column>
              <el-table-column label="Top-1 鸟种" min-width="170">
                <template #default="{ row }">
                  <span v-if="row.error" class="err-text">{{ row.error }}</span>
                  <template v-else-if="row.top5?.length"><span class="zh-name">{{ nm(row.top5[0]) }}</span><div class="latin small">{{ sc(row.top5[0]) }}</div></template>
                  <span v-else class="muted">—</span>
                </template>
              </el-table-column>
              <el-table-column label="置信度" width="150">
                <template #default="{ row }"><div v-if="!row.error && row.top5?.length" class="conf-bar"><div class="track"><div class="fill" :style="{ width: pctW(row.top5[0].confidence) }" /></div><span class="num">{{ fmtPct(row.top5[0].confidence) }}</span></div></template>
              </el-table-column>
              <el-table-column label="系列" width="90">
                <template #default="{ row }">{{ row.family || '—' }}</template>
              </el-table-column>
              <el-table-column label="参数量" width="100">
                <template #default="{ row }">{{ row.n_params ? (row.n_params / 1000).toFixed(1) + 'k' : '—' }}</template>
              </el-table-column>
              <el-table-column label="设备" width="150">
                <template #default="{ row }">{{ row.device || '—' }}</template>
              </el-table-column>
              <el-table-column label="耗时" width="100">
                <template #default="{ row }">{{ row.inference_ms != null ? row.inference_ms + ' ms' : '—' }}</template>
              </el-table-column>
            </el-table>
            <div class="switcher">
              <span class="muted">查看详细结果:</span>
              <el-radio-group v-model="activeModel" size="small">
                <el-radio-button v-for="r in okResults" :key="r.model" :value="r.model">{{ r.display_name || r.model }}</el-radio-button>
              </el-radio-group>
            </div>
          </div>

          <template v-if="activeResult && top1">
            <!-- 主卡片 -->
            <div class="mb-card hero">
              <BirdThumb :label="top1.label" :size="116" :radius="16" />
              <div class="hero-main">
                <div class="hero-tag">识别结果 · {{ activeResult.display_name || activeResult.model }}</div>
                <div class="hero-name zh-name">{{ nm(top1) }}</div>
                <div class="hero-sub">
                  <span class="latin">{{ sc(top1) }}</span>
                  <span class="mono muted">{{ top1.label }}</span>
                </div>
                <el-button link type="primary" @click="goSpecies(top1.label)">查看鸟类科普 →</el-button>
              </div>
              <div class="hero-conf"><b>{{ fmtPct(top1.confidence) }}</b><span>置信度</span></div>
            </div>

            <!-- 元信息（已删除硬件） -->
            <div class="mb-card">
              <h3 class="mb-card-title">音频与推理信息</h3>
              <div class="meta-grid">
                <div><label>时长</label><span>{{ fmtDuration(result.info?.duration) }}</span></div>
                <div><label>采样率</label><span>{{ result.info?.sample_rate ?? '—' }} Hz</span></div>
                <div><label>格式</label><span>{{ result.info?.audio_format ?? '—' }}</span></div>
                <div><label>推理耗时</label><span>{{ fmtMs(result.inference_ms) }}</span></div>
                <div><label>滑窗数</label><span>{{ activeResult.num_windows }}{{ activeResult.is_long_audio ? '(长音频)' : '' }}</span></div>
                <div><label>归属设备</label><span>{{ result.device ? `${result.device.code}` : '—' }}</span></div>
              </div>
              <div class="meta-foot">
                <template v-if="result.saved && result.record_id != null">
                  <span class="muted">记录 #{{ result.record_id }} 已保存</span>
                  <el-button link type="primary" @click="goRecord(result.record_id)">在识别记录中查看 →</el-button>
                </template>
                <span v-else class="muted">比较结果未保存（仅管理员可保存）</span>
              </div>
            </div>

            <!-- Top5 -->
            <div class="mb-card">
              <h3 class="mb-card-title">Top-5 候选鸟种(整段音频)</h3>
              <div class="top5">
                <div v-for="(t, i) in activeResult.top5" :key="t.label" class="top5-row">
                  <span class="rank" :class="{ first: i === 0 }">{{ i + 1 }}</span>
                  <div class="top5-name">
                    <a class="zh-name link" @click="goSpecies(t.label)">{{ nm(t) }}</a>
                    <div class="small">
                      <span v-if="sc(t)" class="latin">{{ sc(t) }}</span>
                      <span class="mono muted"> {{ t.label }}</span>
                    </div>
                  </div>
                  <div class="conf-bar"><div class="track"><div class="fill" :style="{ width: pctW(t.confidence) }" /></div><span class="num">{{ fmtPct(t.confidence) }}</span></div>
                </div>
              </div>
            </div>

            <!-- 分段 -->
            <div v-if="segRows.length" class="mb-card">
              <h3 class="mb-card-title">滑窗分段结果({{ segRows.length }} 段)</h3>
              <el-table :data="segRows" size="default" stripe max-height="420" row-key="index">
                <el-table-column type="expand">
                  <template #default="{ row }">
                    <div class="expand-box">
                      <div v-for="t in row.top5" :key="t.label" class="exp-row">
                        <span class="zh-name">{{ nm(t) }}</span>
                        <span class="mono muted">{{ t.label }}</span>
                        <span class="exp-conf">{{ fmtPct(t.confidence) }}</span>
                      </div>
                    </div>
                  </template>
                </el-table-column>
                <el-table-column prop="index" label="#" width="56" />
                <el-table-column label="时间段" width="150"><template #default="{ row }"><span class="mono">{{ fmtTimeMark(row.start) }} – {{ fmtTimeMark(row.end) }}</span></template></el-table-column>
                <el-table-column label="识别结果" min-width="170"><template #default="{ row }"><span class="zh-name">{{ nm(row.top1) }}</span><div class="latin small">{{ sc(row.top1) }}</div></template></el-table-column>
                <el-table-column label="置信度" width="160"><template #default="{ row }"><div class="conf-bar"><div class="track"><div class="fill" :style="{ width: pctW(row.top1?.confidence) }" /></div><span class="num">{{ fmtPct(row.top1?.confidence) }}</span></div></template></el-table-column>
              </el-table>
            </div>
          </template>
        </template>
      </div>

      <!-- 音频特征视图 -->
      <div v-show="activeTab === 'features'">
        <div v-if="analyzing" class="mb-card state-card">
          <el-icon class="is-loading" :size="34"><Loading /></el-icon>
          <p>正在计算波形、Log‑Mel 与 RMS…</p>
        </div>
        <div v-else-if="!analysis" class="mb-card state-card">
          <el-empty :image-size="96" description="点击「开始识别」获取音频分析" />
        </div>
        <div v-else class="mb-card">
          <h3 class="mb-card-title">音频分析</h3>
          <AnalysisCharts :analysis="analysis" :results="result?.results" :file="file" />
        </div>
      </div>
        </div>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, type UploadFile } from 'element-plus'
import { Delete, Headset, Loading, Microphone, UploadFilled } from '@element-plus/icons-vue'
import { api, type AudioAnalyzeResponse, type DeviceItem, type ModelInfoItem, type PredictResponse, type SinglePredictResult, type Top5Item } from '@/api'
import BirdThumb from '@/components/BirdThumb.vue'
import AnalysisCharts from '@/components/AnalysisCharts.vue'
import { isAdmin } from '@/utils/auth'
import { displayName, subName } from '@/utils/birds'
import { fmtDuration, fmtMs, fmtPct, fmtTimeMark } from '@/utils/format'

const router = useRouter()

const file = ref<File | null>(null)
const previewUrl = ref('')
const models = ref<ModelInfoItem[]>([])
const modelsLoading = ref(false)
const selectedModel = ref('')
const mode = ref<'single' | 'multi'>('single')
const picked = ref<string[]>([])
const devices = ref<DeviceItem[]>([])
const deviceCode = ref('')

const predicting = ref(false)
const analyzing = ref(false)
const result = ref<PredictResponse | null>(null)
const analysis = ref<AudioAnalyzeResponse | null>(null)
const activeTab = ref<'result' | 'features'>('result')
const activeModel = ref('')

const loadedModels = computed(() => models.value.filter((m) => m.loaded))

const FAMILY_LABEL: Record<string, string> = {
  mamba: '自研 Mamba 系列',
  perch: '迁移学习（Perch-MLP）',
  fusion: '融合模型',
}
const modelGroups = computed(() => {
  const order = ['mamba', 'perch', 'fusion']
  const groups: { family: string; label: string; items: ModelInfoItem[] }[] = []
  for (const f of order) {
    const items = models.value.filter((m) => (m.family || 'mamba') === f)
    if (items.length) groups.push({ family: f, label: FAMILY_LABEL[f] ?? f, items })
  }
  return groups
})
const okResults = computed<SinglePredictResult[]>(() => (result.value?.results ?? []).filter((r) => !r.error && r.top5?.length))
const activeResult = computed(() => okResults.value.find((r) => r.model === activeModel.value) ?? okResults.value[0] ?? null)
const top1 = computed(() => activeResult.value?.top5?.[0] ?? null)
const segRows = computed(() => (activeResult.value?.windows ?? []).map((w) => ({ ...w, top1: w.top5?.[0] ?? null })))

const nm = (t?: Top5Item | null) => (t ? displayName(t.label, t.english_name, t.scientific_name) : '—')
const sc = (t?: Top5Item | null) => (t ? subName(t.label, t.english_name, t.scientific_name) : '')
const pctW = (v?: number | null) => `${Math.max(0, Math.min(1, v ?? 0)) * 100}%`

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function revokePreview() { if (previewUrl.value) URL.revokeObjectURL(previewUrl.value); previewUrl.value = '' }
function setFile(f: File) {
  revokePreview()
  file.value = f
  previewUrl.value = URL.createObjectURL(f)
  result.value = null
  analysis.value = null
  activeTab.value = 'result'
}
function onFileChange(uf: UploadFile) { if (uf.raw) setFile(uf.raw) }
function clearAll() { revokePreview(); file.value = null; result.value = null; analysis.value = null }

// 合并运行：同时请求特征和识别
async function runAll() {
  if (!file.value || predicting.value) return
  predicting.value = true
  analyzing.value = true
  result.value = null
  analysis.value = null
  try {
    // 1. 获取特征
    analysis.value = await api.analyzeAudio(file.value)
    analyzing.value = false
    // 2. 识别
    const res = mode.value === 'single'
      ? await api.predict(file.value, selectedModel.value, false, isAdmin.value ? deviceCode.value : '')
      : await api.predict(file.value, '', false, isAdmin.value ? deviceCode.value : '', picked.value.join(','))
    result.value = res
    const primary = res.results.find((r) => r.model === res.primary_model && !r.error)
    activeModel.value = primary?.model ?? res.results.find((r) => !r.error)?.model ?? ''
    activeTab.value = 'result' // 默认展示识别结果
    ElMessage.success('分析完成')
  } catch (e: any) {
    ElMessage.error(e.message || '分析失败')
  } finally {
    predicting.value = false
    analyzing.value = false
  }
}

async function loadModels() {
  modelsLoading.value = true
  try {
    const resp = await api.listModels()
    models.value = resp.models
    const def = resp.models.find((m) => m.name === resp.default_model && m.loaded)
    selectedModel.value = def?.name ?? resp.models.find((m) => m.loaded)?.name ?? ''
    picked.value = selectedModel.value ? [selectedModel.value] : []
  } catch {} finally { modelsLoading.value = false }
}
async function loadDevices() { if (!isAdmin.value) return; try { devices.value = (await api.listDevices()).items } catch {} }

function goSpecies(label: string) { router.push(`/species/${encodeURIComponent(label)}`) }
function goRecord(id: number) { router.push({ path: '/history', query: { open: String(id) } }) }

onMounted(() => { loadModels(); loadDevices() })
onBeforeUnmount(revokePreview)
</script>

<style scoped>
/* 左栏：音频 + 设置；右栏：识别结果 / 音频分析 */
.workspace {
  display: grid;
  grid-template-columns: minmax(320px, 380px) minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}
.left-panel {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}
.right-panel {
  min-width: 0;
}
.result-container {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

/* ✨新的对称tab按钮组，使用项目绿色变量 */
.tab-buttons {
  display: flex;
  gap:12px;
}
.tab-buttons :deep(.el-button) {
  flex:1;
}
.tab-buttons :deep(.el-button.tab-active) {
  background-color: var(--mb-green-600);
  border-color: var(--mb-green-600);
  color:#ffffff;
}

.up-icon { font-size: 44px; color: var(--mb-green-400); margin-bottom: 4px; }
.up-tip { margin-top: 8px; font-size: 12px; color: var(--mb-text-3); }
:deep(.el-upload-dragger) { border-radius: 12px; border-color: var(--mb-green-100); background: var(--mb-green-50); padding: 26px 10px; }
:deep(.el-upload-dragger:hover) { border-color: var(--mb-primary); }
.file-box { margin-top: 14px; padding: 12px; border-radius: 10px; background: var(--mb-green-50); }
.file-line { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; color: var(--mb-green-800); }
.file-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
.file-box audio { width: 100%; height: 36px; }
.settings :deep(.el-form-item) { margin-bottom: 14px; }
.opt-meta { color: #aaa; font-size: 12px; margin-left: 6px; }
.proto-tip { color: #999; font-size: 12px; margin-top: 6px; line-height: 1.6; }
.opt { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.switch-line { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--mb-text-2); }
.actions { display: flex; gap: 10px; }
.actions .el-button--primary { flex: 1; background: linear-gradient(135deg, var(--mb-green-600), var(--mb-primary)); border: 0; }

.state-card { display: grid; place-items: center; min-height: 260px; text-align: center; color: var(--mb-text-3); }
.hero { display: flex; align-items: center; gap: 20px; background: radial-gradient(500px 200px at 100% 0%, rgba(217, 164, 65, 0.16), transparent 60%), linear-gradient(135deg, #fff, var(--mb-green-50)); }
.hero-main { flex: 1; min-width: 0; }
.hero-tag { font-size: 12px; color: var(--mb-green-600); font-weight: 600; letter-spacing: 0.5px; }
.hero-name { margin: 4px 0 2px; font-size: 28px; line-height: 1.2; }
.hero-sub { display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; margin-bottom: 4px; }
.hero-conf { flex: none; display: flex; flex-direction: column; align-items: center; padding: 12px 20px; border-radius: 14px; background: #fff; border: 1px solid var(--mb-border); }
.hero-conf b { font-size: 30px; color: var(--mb-primary); font-variant-numeric: tabular-nums; }
.hero-conf span { font-size: 12px; color: var(--mb-text-3); }

.meta-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px 18px; }
.meta-grid > div { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.meta-grid label { font-size: 12px; color: var(--mb-text-3); }
.meta-grid span { font-size: 14px; color: var(--mb-text); overflow: hidden; text-overflow: ellipsis; }
.meta-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; padding-top: 10px; border-top: 1px dashed var(--mb-border); font-size: 13px; }

.top5 { display: grid; gap: 12px; }
.top5-row { display: grid; grid-template-columns: 28px minmax(0, 1fr) 190px; align-items: center; gap: 12px; }
.rank { width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center; font-size: 13px; font-weight: 700; color: var(--mb-text-2); background: var(--mb-green-50); }
.rank.first { color: #fff; background: linear-gradient(135deg, #c98c25, var(--mb-amber)); }
.top5-name .link { cursor: pointer; }
.top5-name .link:hover { color: var(--mb-primary); text-decoration: underline; }
.small { font-size: 12px; }
.err-text { color: var(--mb-clay); font-size: 13px; }
.ml { margin-left: 6px; }
.switcher { display: flex; align-items: center; gap: 10px; margin-top: 14px; }

.expand-box { padding: 6px 20px 10px 64px; display: grid; gap: 4px; }
.exp-row { display: flex; align-items: center; gap: 12px; font-size: 13px; }
.exp-conf { margin-left: auto; font-variant-numeric: tabular-nums; color: var(--mb-text-2); }

@media (max-width: 1100px) {
  .workspace { grid-template-columns: 1fr; }
  .top5-row { grid-template-columns: 28px minmax(0, 1fr); }
  .top5-row .conf-bar { grid-column: 2; }
}
</style>