<template>
  <div class="admin-users">
    <div class="page-head">
      <div>
        <h2>用户管理</h2>
        <p>只读列表。管理员账号由系统预置,注册入口只能创建普通用户。</p>
      </div>
      <div class="head-actions">
        <el-input
          v-model="kw"
          placeholder="按用户名搜索"
          clearable
          :prefix-icon="Search"
          style="width: 220px"
        />
        <el-button :icon="Refresh" :loading="loading" @click="load">刷新</el-button>
      </div>
    </div>

    <div class="stat-grid mini">
      <div class="stat-card deep">
        <div class="stat-icon"><el-icon><UserFilled /></el-icon></div>
        <div>
          <div class="stat-label">用户总数</div>
          <div class="stat-value">{{ total }}</div>
        </div>
      </div>
      <div class="stat-card amber">
        <div class="stat-icon"><el-icon><Key /></el-icon></div>
        <div>
          <div class="stat-label">管理员</div>
          <div class="stat-value">{{ adminCount }}</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon"><el-icon><User /></el-icon></div>
        <div>
          <div class="stat-label">普通用户</div>
          <div class="stat-value">{{ userCount }}</div>
        </div>
      </div>
    </div>

    <div class="mb-card table-card">
      <el-table
        :data="filtered"
        v-loading="loading"
        stripe
        row-key="id"
        empty-text="没有符合条件的用户"
      >
        <el-table-column prop="id" label="ID" width="80" />

        <el-table-column label="用户名" min-width="180">
          <template #default="{ row }">
            <div class="user-cell">
              <el-avatar :size="30" class="avatar" :class="{ admin: row.role === 'admin' }">
                {{ row.username.slice(0, 1).toUpperCase() }}
              </el-avatar>
              <b>{{ row.username }}</b>
              <el-tag v-if="row.id === me?.id" size="small" effect="plain" round>我</el-tag>
            </div>
          </template>
        </el-table-column>

        <el-table-column label="角色" width="120" align="center">
          <template #default="{ row }">
            <el-tag :type="row.role === 'admin' ? 'warning' : 'success'" size="small" effect="light" round>
              {{ row.role === 'admin' ? '管理员' : '普通用户' }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="状态" width="100" align="center">
          <template #default="{ row }">
            <el-tag :type="row.is_active ? 'success' : 'info'" size="small" round>
              {{ row.is_active ? '正常' : '已禁用' }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="注册时间" width="190">
          <template #default="{ row }">{{ fmtDateTime(row.created_at) }}</template>
        </el-table-column>

        <el-table-column label="最近登录" width="190">
          <template #default="{ row }">
            <span :class="{ muted: !row.last_login_at }">{{ fmtDateTime(row.last_login_at) }}</span>
          </template>
        </el-table-column>
      </el-table>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Key, Refresh, Search, User } from '@element-plus/icons-vue'
import { api, type UserOut } from '@/api'
import { useAuth } from '@/utils/auth'
import { fmtDateTime } from '@/utils/format'

const { user: me } = useAuth()

const loading = ref(false)
const users = ref<UserOut[]>([])
const kw = ref('')

const total = computed(() => users.value.length)
const adminCount = computed(() => users.value.filter((u) => u.role === 'admin').length)
const userCount = computed(() => users.value.filter((u) => u.role !== 'admin').length)

const filtered = computed(() => {
  const k = kw.value.trim().toLowerCase()
  if (!k) return users.value
  return users.value.filter((u) => u.username.toLowerCase().includes(k))
})

async function load() {
  loading.value = true
  try {
    users.value = (await api.listUsers()).items
  } catch {
    /* 拦截器已提示 */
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
.mini {
  margin-bottom: 16px;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
}
.table-card {
  padding: 8px 8px 12px;
}
.user-cell {
  display: flex;
  align-items: center;
  gap: 10px;
}
.avatar {
  flex: none;
  color: #fff;
  font-weight: 700;
  background: linear-gradient(135deg, var(--mb-green-600), var(--mb-green-400));
}
.avatar.admin {
  background: linear-gradient(135deg, #c98c25, var(--mb-amber));
}
</style>