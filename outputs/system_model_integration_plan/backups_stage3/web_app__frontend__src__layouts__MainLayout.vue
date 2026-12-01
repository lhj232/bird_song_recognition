<template>
  <el-container class="layout">
    <!-- 侧栏 -->
    <el-aside :width="collapsed ? '68px' : '232px'" class="aside">
      <div class="logo" @click="router.push('/overview')">
        <svg viewBox="0 0 48 48" width="34" height="34" fill="none">
          <rect width="48" height="48" rx="13" fill="rgba(255,255,255,.14)" />
          <g stroke="#f3d48a" stroke-width="3" stroke-linecap="round">
            <path d="M16 18v12" />
            <path d="M22 12v24" />
            <path d="M28 17v14" />
            <path d="M34 21v6" />
            <path d="M10 22v4" />
          </g>
        </svg>
        <transition name="fade">
          <div v-show="!collapsed" class="logo-text">
            <b>MambaBird</b>
            <small>鸟类声音识别</small>
          </div>
        </transition>
      </div>

      <el-menu
        :default-active="activeMenu"
        :collapse="collapsed"
        :collapse-transition="false"
        router
        class="menu"
      >
        <el-menu-item index="/overview">
          <el-icon><DataAnalysis /></el-icon>
          <template #title>数据概览</template>
        </el-menu-item>
        <el-menu-item index="/recognize">
          <el-icon><Microphone /></el-icon>
          <template #title>声音识别</template>
        </el-menu-item>
        <el-menu-item index="/history">
          <el-icon><Tickets /></el-icon>
          <template #title>识别记录</template>
        </el-menu-item>
        <el-menu-item index="/species">
          <el-icon><Reading /></el-icon>
          <template #title>鸟类科普</template>
        </el-menu-item>
        <el-menu-item index="/compare">
          <el-icon><Histogram /></el-icon>
          <template #title>多模型比较</template>
        </el-menu-item>
        <el-menu-item index="/models">
          <el-icon><Cpu /></el-icon>
          <template #title>模型介绍</template>
        </el-menu-item>
        <el-menu-item index="/external-validation">
          <el-icon><DataLine /></el-icon>
          <template #title>外部验证</template>
        </el-menu-item>
        <el-menu-item index="/about">
          <el-icon><InfoFilled /></el-icon>
          <template #title>关于系统</template>
        </el-menu-item>

        <el-sub-menu v-if="isAdmin" index="/admin">
          <template #title>
            <el-icon><Setting /></el-icon>
            <span>后台管理</span>
          </template>
          <el-menu-item index="/admin/devices">
            <el-icon><Monitor /></el-icon>
            <template #title>设备管理</template>
          </el-menu-item>
          <el-menu-item index="/admin/users">
            <el-icon><UserFilled /></el-icon>
            <template #title>用户管理</template>
          </el-menu-item>
        </el-sub-menu>
      </el-menu>

      <div class="aside-foot" v-show="!collapsed">
        <span class="dot" />
        <span>{{ isAdmin ? '管理员视角:全部数据' : '我的识别数据' }}</span>
      </div>
    </el-aside>

    <el-container class="main">
      <!-- 顶栏 -->
      <el-header class="header">
        <div class="left">
          <el-icon class="fold" @click="toggle">
            <component :is="collapsed ? Expand : Fold" />
          </el-icon>
          <el-breadcrumb separator="/">
            <el-breadcrumb-item :to="{ path: '/overview' }">MambaBird</el-breadcrumb-item>
            <el-breadcrumb-item>{{ route.meta.title }}</el-breadcrumb-item>
          </el-breadcrumb>
        </div>

        <div class="right">
          <input
            ref="fileInput"
            type="file"
            class="hidden-input"
            accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus"
            @change="onPick"
          />
          <el-button type="primary" round :icon="Upload" @click="fileInput?.click()">
            上传识别
          </el-button>

          <el-dropdown trigger="click" @command="onCommand">
            <div class="user">
              <el-avatar :size="34" class="avatar">{{ initial }}</el-avatar>
              <div class="user-meta">
                <span class="name">{{ user?.username ?? '…' }}</span>
                <el-tag
                  size="small"
                  effect="light"
                  :type="isAdmin ? 'warning' : 'success'"
                  round
                >
                  {{ isAdmin ? '管理员' : '普通用户' }}
                </el-tag>
              </div>
              <el-icon><ArrowDown /></el-icon>
            </div>
            <template #dropdown>
              <el-dropdown-menu>
                <el-dropdown-item disabled>
                  上次登录:{{ fmtDateTime(user?.last_login_at) }}
                </el-dropdown-item>
                <el-dropdown-item command="logout" divided :icon="SwitchButton">
                  退出登录
                </el-dropdown-item>
              </el-dropdown-menu>
            </template>
          </el-dropdown>
        </div>
      </el-header>

      <!-- 内容 -->
      <el-main class="content">
        <router-view v-slot="{ Component, route: r }">
          <transition name="page" mode="out-in">
            <component :is="Component" :key="r.fullPath" />
          </transition>
        </router-view>
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { ArrowDown, Expand, Fold, SwitchButton, Upload, Histogram, Cpu, DataLine, InfoFilled } from '@element-plus/icons-vue'
import { isAdmin, logout, useAuth } from '@/utils/auth'
import { pendingUpload } from '@/utils/pending'
import { fmtDateTime } from '@/utils/format'

const route = useRoute()
const router = useRouter()
const { user } = useAuth()

const COLLAPSE_KEY = 'mb_aside_collapsed'
const collapsed = ref(localStorage.getItem(COLLAPSE_KEY) === '1')
function toggle() {
  collapsed.value = !collapsed.value
  localStorage.setItem(COLLAPSE_KEY, collapsed.value ? '1' : '0')
}

const activeMenu = computed(() => route.meta.menu ?? route.path)
const initial = computed(() => (user.value?.username ?? '?').slice(0, 1).toUpperCase())

// ---- 上传快捷按钮:选文件 -> 交给识别页 ----
const fileInput = ref<HTMLInputElement>()
function onPick(e: Event) {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = '' // 允许重复选择同一文件
  if (!file) return
  pendingUpload.value = file
  if (route.path !== '/recognize') router.push('/recognize')
  else ElMessage.success('已载入文件,请在识别页确认后开始识别')
}

function onCommand(cmd: string) {
  if (cmd === 'logout') {
    logout()
    router.replace('/login')
    ElMessage.success('已退出登录')
  }
}
</script>

<style scoped>
.layout {
  height: 100vh;
}

/* ---------- 侧栏 ---------- */
.aside {
  display: flex;
  flex-direction: column;
  background: linear-gradient(180deg, var(--mb-green-950), var(--mb-green-800));
  transition: width 0.22s ease;
  overflow: hidden;
}
.logo {
  height: 64px;
  flex: none;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0 17px;
  cursor: pointer;
  border-bottom: 1px solid rgba(255, 255, 255, 0.07);
}
.logo-text {
  display: flex;
  flex-direction: column;
  line-height: 1.2;
  white-space: nowrap;
}
.logo-text b {
  color: #fff;
  font-size: 17px;
  letter-spacing: 0.4px;
}
.logo-text small {
  color: rgba(255, 255, 255, 0.5);
  font-size: 11px;
}

.menu {
  flex: 1;
  border-right: 0;
  padding: 10px 8px;
  background: transparent;
  --el-menu-bg-color: transparent;
  --el-menu-text-color: rgba(255, 255, 255, 0.72);
  --el-menu-hover-bg-color: rgba(255, 255, 255, 0.07);
  --el-menu-active-color: #fff;
  overflow-y: auto;
}
.menu :deep(.el-menu-item),
.menu :deep(.el-sub-menu__title) {
  height: 44px;
  margin-bottom: 4px;
  border-radius: 10px;
}
.menu :deep(.el-menu-item.is-active) {
  position: relative;
  background: rgba(255, 255, 255, 0.12);
  font-weight: 600;
}
.menu :deep(.el-menu-item.is-active)::before {
  content: '';
  position: absolute;
  left: -8px;
  top: 10px;
  bottom: 10px;
  width: 4px;
  border-radius: 0 4px 4px 0;
  background: var(--mb-amber);
}
.menu :deep(.el-sub-menu .el-menu) {
  background: transparent;
}
.menu :deep(.el-sub-menu__title:hover) {
  background: rgba(255, 255, 255, 0.07);
}

.aside-foot {
  flex: none;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 14px 20px;
  font-size: 12px;
  color: rgba(255, 255, 255, 0.5);
  border-top: 1px solid rgba(255, 255, 255, 0.07);
  white-space: nowrap;
}
.aside-foot .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--mb-green-400);
  box-shadow: 0 0 0 3px rgba(90, 169, 138, 0.25);
}

/* ---------- 顶栏 ---------- */
.main {
  min-width: 0;
}
.header {
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: rgba(255, 255, 255, 0.9);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--mb-border);
  padding: 0 24px;
}
.header .left,
.header .right {
  display: flex;
  align-items: center;
  gap: 16px;
}
.fold {
  font-size: 20px;
  color: var(--mb-text-2);
  cursor: pointer;
}
.fold:hover {
  color: var(--mb-primary);
}
.hidden-input {
  display: none;
}
.user {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 10px 4px 4px;
  border-radius: 24px;
  cursor: pointer;
  transition: background 0.2s;
}
.user:hover {
  background: var(--mb-green-50);
}
.avatar {
  background: linear-gradient(135deg, var(--mb-green-600), var(--mb-green-400));
  color: #fff;
  font-weight: 700;
}
.user-meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
  line-height: 1.1;
}
.user-meta .name {
  font-size: 14px;
  font-weight: 600;
  color: var(--mb-green-900);
}

/* ---------- 内容 ---------- */
.content {
  padding: 22px 26px 32px;
  background: var(--mb-bg);
  overflow-y: auto;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.15s;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
.page-enter-active,
.page-leave-active {
  transition: opacity 0.16s ease, transform 0.16s ease;
}
.page-enter-from {
  opacity: 0;
  transform: translateY(6px);
}
.page-leave-to {
  opacity: 0;
}

@media (max-width: 760px) {
  .user-meta {
    display: none;
  }
}
</style>