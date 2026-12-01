<template>
  <div class="compare-page">
    <h2 class="mb-card-title">多模型比较</h2>
    <p class="hint">
      同一段音频、同一系统滑窗协议（5 s 窗口 / 2.5 s 步长），并列运行所选模型。
      普通用户可比较；<b>比较结果仅管理员可保存</b>。模型评分仅用于排序比较，不是实时识别准确率。
    </p>

    <el-card shadow="never" class="mb-card">
      <div class="row">
        <input ref="fileInput" type="file" accept="audio/*,.wav,.mp3,.ogg,.flac" @change="onFile" />
        <span v-if="file" class="file-name">{{ file.name }}</span>
      </div>

      <div class="row models">
        <el-checkbox-group v-model="selected">
          <el-checkbox v-for="m in models" :key="m.name" :value="m.name" :disabled="!m.loaded">
            {{ m.display_name_cn || m.display_name }}
            <el-tag size="small" :type="m.loaded ? 'success' : 'info'">
              {{ m.family || '—' }} · {{ m.lazy && !m.weights_loaded ? '懒加载' : (m.device || '') }}
            </el-tag>
            <span class="meta">{{ fmtParams(m.n_params) }} / {{ m.size_mb }} MB</span>
          </el-checkbox>
        </el-checkbox-group>
      </div>

      <div class="row">
        <el-button type="primary" :loading="running" :disabled="!file || selected.length < 1" @click="run">
          开始比较（{{ selected.length }} 个模型）
        </el-button>
        <el-alert v-if="message" :title="message" type="info" :closable="false" show-icon class="msg" />
      </div>
    </el-card>

    <el-card v-if="rows.length" shadow="never" class="mb-card">
      <el-table :data="rows" border>
        <el-table-column label="模型" min-width="200">
          <template #default="{ row }"><b>{{ row.display_name }}</b></template>
        </el-table-column>
        <el-table-column prop="family" label="系列" width="90" />
        <el-table-column prop="device" label="设备" width="150" />
        <el-table-column label="参数量" width="110">
          <template #default="{ row }">{{ fmtParams(row.n_params) }}</template>
        </el-table-column>
        <el-table-column label="权重" width="90">
          <template #default="{ row }">{{ row.size_mb }} MB</template>
        </el-table-column>
        <el-table-column label="Top-1" min-width="150">
          <template #default="{ row }">
            <span v-if="row.error" class="err">{{ row.error }}</span>
            <span v-else>{{ row.top1_label || '—' }}</span>
          </template>
        </el-table-column>
        <el-table-column label="置信度" width="100">
          <template #default="{ row }">{{ row.top1_conf != null ? (row.top1_conf * 100).toFixed(1) + '%' : '—' }}</template>
        </el-table-column>
        <el-table-column label="耗时" width="100">
          <template #default="{ row }">{{ row.ms != null ? row.ms + ' ms' : '—' }}</template>
        </el-table-column>
      </el-table>
      <p class="hint small">说明：置信度为该模型 182 类 softmax 的最高分；不同模型的分值不可直接横向当概率比较。</p>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { api, type ModelInfoItem } from '@/api'

const fileInput = ref<HTMLInputElement | null>(null)
const file = ref<File | null>(null)
const models = ref<ModelInfoItem[]>([])
const selected = ref<string[]>([])
const running = ref(false)
const message = ref('')
const rows = ref<any[]>([])

function fmtParams(n?: number) {
  if (!n) return '—'
  return n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n)
}

function onFile(e: Event) {
  const t = e.target as HTMLInputElement
  file.value = t.files?.[0] ?? null
}

async function run() {
  if (!file.value) return
  running.value = true
  message.value = ''
  rows.value = []
  try {
    const res = await api.predict(file.value, '', false, '', selected.value.join(','))
    message.value = res.message
    rows.value = (res.results || []).map((r: any) => ({
      display_name: r.display_name || r.model,
      family: r.family || '—',
      device: r.device || '—',
      n_params: r.n_params,
      size_mb: r.size_mb ?? '—',
      error: r.error || '',
      top1_label: r.top5?.[0]?.label,
      top1_conf: r.top5?.[0]?.confidence,
      ms: r.inference_ms,
    }))
  } catch (e: any) {
    message.value = '比较失败：' + (e?.response?.data?.detail || e?.message || e)
  } finally {
    running.value = false
  }
}

onMounted(async () => {
  const res = await api.listModels()
  models.value = res.models || []
  selected.value = models.value.filter((m) => m.loaded).map((m) => m.name).slice(0, 3)
})
</script>

<style scoped>
.compare-page { padding: 4px; }
.hint { color: #666; font-size: 13px; margin: 6px 0 14px; }
.hint.small { font-size: 12px; margin-top: 10px; }
.row { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; flex-wrap: wrap; }
.models :deep(.el-checkbox) { margin-right: 18px; }
.meta { color: #999; font-size: 12px; margin-left: 6px; }
.file-name { color: #333; font-size: 13px; }
.err { color: #c0392b; font-size: 12px; }
.msg { margin-left: 8px; }
</style>
