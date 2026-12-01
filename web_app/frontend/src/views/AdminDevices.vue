<template>
  <div class="admin-devices">
    <div class="page-head">
      <div>
        <h2>设备管理</h2>
        <p>采集设备编码用于标记识别记录的来源。系统预置设备不可删除。</p>
      </div>
      <div class="head-actions">
        <el-button :icon="Refresh" :loading="loading" @click="load">刷新</el-button>
        <el-button type="primary" :icon="Plus" @click="openCreate">新增设备</el-button>
      </div>
    </div>

    <div class="stat-grid mini">
      <div class="stat-card deep">
        <div class="stat-icon"><el-icon><Monitor /></el-icon></div>
        <div>
          <div class="stat-label">设备总数</div>
          <div class="stat-value">{{ items.length }}</div>
        </div>
      </div>
      <div class="stat-card amber">
        <div class="stat-icon"><el-icon><Lock /></el-icon></div>
        <div>
          <div class="stat-label">系统预置</div>
          <div class="stat-value">{{ builtinCount }}</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon"><el-icon><Document /></el-icon></div>
        <div>
          <div class="stat-label">关联识别记录</div>
          <div class="stat-value">{{ recordSum }}</div>
        </div>
      </div>
    </div>

    <div class="mb-card table-card">
      <el-table
        :data="items"
        v-loading="loading"
        stripe
        row-key="id"
        empty-text="暂无设备"
      >
        <el-table-column label="设备编码" width="160">
          <template #default="{ row }">
            <span class="mono code">{{ row.code }}</span>
          </template>
        </el-table-column>

        <el-table-column label="名称" min-width="150" show-overflow-tooltip>
          <template #default="{ row }">
            <b>{{ row.name }}</b>
            <el-tag v-if="row.is_builtin" size="small" type="warning" effect="light" round class="ml">
              预置
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="类型" width="110" show-overflow-tooltip>
          <template #default="{ row }">{{ row.device_type || '—' }}</template>
        </el-table-column>

        <el-table-column label="位置" min-width="140" show-overflow-tooltip>
          <template #default="{ row }">{{ row.location || '—' }}</template>
        </el-table-column>

        <el-table-column label="说明" min-width="200" show-overflow-tooltip>
          <template #default="{ row }">{{ row.description || '—' }}</template>
        </el-table-column>

        <el-table-column label="识别记录" width="100" align="center">
          <template #default="{ row }">
            <el-button
              v-if="row.record_count > 0"
              link
              type="primary"
              @click="router.push({ path: '/history' })"
            >
              {{ row.record_count }}
            </el-button>
            <span v-else class="muted">0</span>
          </template>
        </el-table-column>

        <el-table-column label="状态" width="90" align="center">
          <template #default="{ row }">
            <el-tag :type="row.is_active ? 'success' : 'info'" size="small" round>
              {{ row.is_active ? '启用' : '停用' }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="创建时间" width="170">
          <template #default="{ row }">
            <span class="small">{{ fmtDateTime(row.created_at) }}</span>
          </template>
        </el-table-column>

        <el-table-column label="操作" width="100" fixed="right">
          <template #default="{ row }">
            <el-tooltip :content="deleteBlockReason(row)" :disabled="!deleteBlockReason(row)" placement="left">
              <span>
                <el-button
                  link
                  type="danger"
                  :icon="Delete"
                  :disabled="!!deleteBlockReason(row)"
                  :loading="deletingId === row.id"
                  @click="remove(row)"
                >
                  删除
                </el-button>
              </span>
            </el-tooltip>
          </template>
        </el-table-column>
      </el-table>
    </div>

    <!-- 新增对话框 -->
    <el-dialog
      v-model="dialogOpen"
      title="新增设备"
      width="520px"
      :close-on-click-modal="false"
      destroy-on-close
      @closed="resetForm"
    >
      <el-form
        ref="formRef"
        :model="form"
        :rules="rules"
        label-position="top"
        @submit.prevent="submit"
      >
        <el-form-item label="设备编码" prop="code">
          <el-input
            v-model.trim="form.code"
            placeholder="例如 DEV-001"
            maxlength="64"
            clearable
          />
          <div class="field-tip">字母、数字、下划线、短横线;保存时自动转为大写,创建后不可修改。</div>
        </el-form-item>
        <el-form-item label="设备名称" prop="name">
          <el-input v-model.trim="form.name" placeholder="例如 一号林区录音机" maxlength="128" clearable />
        </el-form-item>
        <div class="two-col">
          <el-form-item label="设备类型" prop="device_type">
            <el-input v-model.trim="form.device_type" placeholder="选填,例如 录音机" maxlength="64" clearable />
          </el-form-item>
          <el-form-item label="安装位置" prop="location">
            <el-input v-model.trim="form.location" placeholder="选填" maxlength="255" clearable />
          </el-form-item>
        </div>
        <el-form-item label="说明" prop="description">
          <el-input
            v-model.trim="form.description"
            type="textarea"
            :rows="3"
            placeholder="选填"
            maxlength="2000"
            show-word-limit
          />
        </el-form-item>
      </el-form>

      <template #footer>
        <el-button @click="dialogOpen = false">取消</el-button>
        <el-button type="primary" :loading="saving" @click="submit">保存</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { Delete, Plus, Refresh } from '@element-plus/icons-vue'
import { api, type DeviceCreatePayload, type DeviceItem } from '@/api'
import { fmtDateTime } from '@/utils/format'

const router = useRouter()

const loading = ref(false)
const items = ref<DeviceItem[]>([])

const builtinCount = computed(() => items.value.filter((d) => d.is_builtin).length)
const recordSum = computed(() => items.value.reduce((s, d) => s + d.record_count, 0))

async function load() {
  loading.value = true
  try {
    items.value = (await api.listDevices()).items
  } catch {
    /* 拦截器已提示 */
  } finally {
    loading.value = false
  }
}

/* ------------------------------ 新增 ------------------------------ */
const dialogOpen = ref(false)
const saving = ref(false)
const formRef = ref<FormInstance>()
const form = reactive({
  code: '',
  name: '',
  device_type: '',
  location: '',
  description: '',
})

const rules: FormRules = {
  code: [
    { required: true, message: '请输入设备编码', trigger: 'blur' },
    { min: 2, max: 64, message: '长度 2~64 位', trigger: 'blur' },
    {
      pattern: /^[A-Za-z0-9][A-Za-z0-9_-]*$/,
      message: '只能包含字母、数字、下划线、短横线,且以字母或数字开头',
      trigger: 'blur',
    },
  ],
  name: [{ required: true, message: '请输入设备名称', trigger: 'blur' }],
}

function openCreate() {
  dialogOpen.value = true
}

function resetForm() {
  form.code = ''
  form.name = ''
  form.device_type = ''
  form.location = ''
  form.description = ''
  formRef.value?.clearValidate()
}

async function submit() {
  if (saving.value) return
  const ok = await formRef.value?.validate().catch(() => false)
  if (!ok) return

  const payload: DeviceCreatePayload = { code: form.code, name: form.name }
  if (form.device_type) payload.device_type = form.device_type
  if (form.location) payload.location = form.location
  if (form.description) payload.description = form.description

  saving.value = true
  try {
    const created = await api.createDevice(payload)
    ElMessage.success(`设备 ${created.code} 已创建`)
    dialogOpen.value = false
    await load()
  } catch {
    /* 编码重复等错误由拦截器提示,对话框保持打开方便修改 */
  } finally {
    saving.value = false
  }
}

/* ------------------------------ 删除 ------------------------------ */
const deletingId = ref<number | null>(null)

/** 与后端规则一致;返回空串表示可删除 */
function deleteBlockReason(d: DeviceItem): string {
  if (d.is_builtin) return '系统预置设备不允许删除'
  if (d.record_count > 0) return `该设备下已有 ${d.record_count} 条识别记录,无法删除`
  return ''
}

async function remove(d: DeviceItem) {
  try {
    await ElMessageBox.confirm(`确定删除设备 ${d.code}(${d.name})吗?`, '删除确认', {
      type: 'warning',
      confirmButtonText: '删除',
      cancelButtonText: '取消',
    })
  } catch {
    return
  }
  deletingId.value = d.id
  try {
    await api.deleteDevice(d.id)
    ElMessage.success('已删除')
    await load()
  } catch {
    /* 拦截器已提示 */
  } finally {
    deletingId.value = null
  }
}

onMounted(load)
</script>

<style scoped>
.head-actions {
  display: flex;
  gap: 10px;
}
.mini {
  margin-bottom: 16px;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
}
.table-card {
  padding: 8px 8px 12px;
}
.code {
  font-weight: 600;
  color: var(--mb-green-800);
}
.ml {
  margin-left: 6px;
}
.small {
  font-size: 12px;
}
.two-col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}
.field-tip {
  margin-top: 4px;
  font-size: 12px;
  line-height: 1.5;
  color: var(--mb-text-3);
}
</style>