<template>
  <div class="models-page">
    <h2 class="mb-card-title">模型介绍</h2>
    <p class="hint">
      本系统包含三条自研 Mamba 路线与两条迁移学习路线。所有模型的识别均使用同一系统滑窗协议
      （{{ proto.window_seconds ?? 5 }} s 窗口 / {{ proto.hop_seconds ?? 2.5 }} s 步长，逐窗 softmax 平均）。
      <b>下表 BirdCLEF 测试集指标为离线研究口径（五等间隔窗口），不等于系统实时识别准确率。</b>
    </p>

    <el-alert v-if="proto.note" :title="proto.note" type="warning" :closable="false" show-icon class="proto-alert" />

    <el-row :gutter="16">
      <el-col v-for="m in models" :key="m.id" :xs="24" :sm="12" :lg="8">
        <el-card shadow="hover" class="model-card">
          <div class="card-head">
            <b>{{ m.display_name_cn || m.display_name }}</b>
            <el-tag size="small" :type="m.id === defaultModel ? 'success' : 'info'">
              {{ m.id === defaultModel ? '默认' : m.family }}
            </el-tag>
          </div>
          <p class="role">{{ m.role }}</p>
          <el-descriptions :column="1" size="small" border>
            <el-descriptions-item label="模型 ID"><code>{{ m.id }}</code></el-descriptions-item>
            <el-descriptions-item label="参数量">{{ m.n_params?.toLocaleString() }}</el-descriptions-item>
            <el-descriptions-item label="权重文件">{{ m.size_mb }} MB</el-descriptions-item>
            <el-descriptions-item label="输入">{{ m.input }}</el-descriptions-item>
            <el-descriptions-item label="SHA256"><code class="sha">{{ (m.sha256 || '').slice(0, 16) }}…</code></el-descriptions-item>
          </el-descriptions>
          <div v-if="m.has_test_result" class="metrics">
            <span class="metric-label">BirdCLEF 测试集（离线口径）</span>
            <div class="metric-row">
              <span>Acc {{ pct(m.test_metrics?.acc) }}</span>
              <span>Macro-F1(182) {{ pct(m.test_metrics?.macro_f1_182) }}</span>
            </div>
          </div>
          <div v-else class="metrics muted">
            <span class="metric-label">未参加 BirdCLEF 正式测试集</span>
            <div class="metric-row">仅有验证集结果；外部表现见「外部验证」页</div>
          </div>
          <p v-if="m.notes" class="note">{{ m.notes }}</p>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="mb-card legacy">
      <template #header><b>未进入识别下拉的实验路线</b></template>
      <ul>
        <li v-for="(v, k) in notInSelection" :key="k"><code>{{ k }}</code>：{{ v }}</li>
      </ul>
      <p class="hint small">
        这些是同一架构的不同随机种子（消融/复现实验），不参与系统默认识别，也不作为最终模型。
      </p>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { api, type ModelMetaItem } from '@/api'

const models = ref<ModelMetaItem[]>([])
const defaultModel = ref('')
const proto = ref<Record<string, any>>({})
const notInSelection = ref<Record<string, string>>({})

function pct(v?: number) {
  return v == null ? '—' : (v * 100).toFixed(2) + '%'
}

onMounted(async () => {
  const res = await api.modelsMetadata()
  models.value = res.models || []
  defaultModel.value = res.default_model
  proto.value = res.system_protocol || {}
  notInSelection.value = res.not_in_selection || {}
})
</script>

<style scoped>
.models-page { padding: 4px; }
.hint { color: #666; font-size: 13px; margin: 6px 0 14px; line-height: 1.7; }
.hint.small { font-size: 12px; }
.proto-alert { margin-bottom: 14px; }
.model-card { margin-bottom: 16px; }
.card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
.role { color: #555; font-size: 13px; min-height: 36px; }
.metrics { margin-top: 10px; padding: 8px 10px; background: #f7f9fb; border-radius: 6px; font-size: 12px; }
.metrics.muted { color: #888; }
.metric-label { color: #666; display: block; margin-bottom: 4px; }
.metric-row { display: flex; gap: 14px; flex-wrap: wrap; }
.note { color: #999; font-size: 12px; margin: 8px 0 0; }
.sha { font-size: 11px; }
.legacy { margin-top: 8px; }
</style>
