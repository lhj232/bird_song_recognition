<template>
  <div class="page">
    <div class="page-header">
      <h2 class="page-title">系统信息</h2>
      <div class="page-desc">项目、模型、环境与验证指标</div>
    </div>

    <el-card>
      <div class="card-title">项目信息</div>
      <el-descriptions :column="3" border size="small" style="margin-top:12px">
        <el-descriptions-item label="项目名称">{{ info.project_name }}</el-descriptions-item>
        <el-descriptions-item label="数据集">{{ info.dataset }}</el-descriptions-item>
        <el-descriptions-item label="类别数量">{{ info.num_classes }}</el-descriptions-item>
        <el-descriptions-item label="PyTorch 版本">{{ info.torch_version || '-' }}</el-descriptions-item>
        <el-descriptions-item label="支持格式">{{ info.supported_formats.join(', ') }}</el-descriptions-item>
        <el-descriptions-item label="类别名称映射">
          <el-tag :type="info.metadata_loaded ? 'success' : 'info'">
            {{ info.metadata_loaded ? '已加载' : '未加载' }}
          </el-tag>
        </el-descriptions-item>
      </el-descriptions>
    </el-card>

    <el-card style="margin-top:16px">
      <div class="card-title">模型状态</div>
      <el-table :data="models" size="default" style="margin-top:12px">
        <el-table-column prop="display_name" label="模型" width="200" />
        <el-table-column label="加载状态" width="120">
          <template #default="{ row }">
            <el-tag :type="row.loaded ? 'success' : 'danger'">{{ row.loaded ? '已加载' : '未加载' }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="device" label="设备" width="100" />
        <el-table-column prop="num_classes" label="类别数" width="90" />
        <el-table-column label="验证准确率" width="120">
          <template #default="{ row }">
            {{ row.reported_metrics?.accuracy != null ? (row.reported_metrics.accuracy * 100).toFixed(2) + '%' : '-' }}
          </template>
        </el-table-column>
        <el-table-column label="加载信息">
          <template #default="{ row }">
            <span v-if="row.loaded" class="muted">{{ row.checkpoint_path }}</span>
            <span v-else class="muted" style="color:#f56c6c">{{ row.load_error || '未加载' }}</span>
          </template>
        </el-table-column>
      </el-table>
      <p class="muted" style="margin-top:12px">
        说明：验证准确率来自各自训练实验日志，是训练阶段的既有指标；滑窗聚合推理属于新增策略，不能直接等同于该指标。
      </p>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
import { api, type ModelInfoItem } from '@/api'

const info = reactive<any>({
  project_name: '', dataset: '', num_classes: 0, torch_version: null,
  supported_formats: [], metadata_loaded: false
})
const models = ref<ModelInfoItem[]>([])

onMounted(async () => {
  try {
    const i = await api.systemInfo()
    Object.assign(info, i)
    const m = await api.listModels()
    models.value = m.models
  } catch (e) { console.error(e) }
})
</script>