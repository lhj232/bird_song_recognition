import { createRouter, createWebHistory } from 'vue-router'
import { ElMessage } from 'element-plus'
import { fetchMe, isAdmin, isLoggedIn } from '@/utils/auth'

declare module 'vue-router' {
  interface RouteMeta {
    title?: string
    public?: boolean
    admin?: boolean
    /** 侧栏高亮的菜单 index(详情页高亮其父菜单) */
    menu?: string
  }
}

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/preview-analysis',
      name: 'preview-analysis',
      component: () => import('@/views/AnalysisPreview.vue'),
      meta: { public: true, title: '分析预览' },
    },
    {
      path: '/login',
      name: 'login',
      component: () => import('@/views/Login.vue'),
      meta: { public: true, title: '登录' },
    },
    {
      path: '/',
      component: () => import('@/layouts/MainLayout.vue'),
      redirect: '/overview',
      children: [
        {
          path: 'overview',
          name: 'overview',
          component: () => import('@/views/Overview.vue'),
          meta: { title: '数据概览' },
        },
        {
          path: 'recognize',
          name: 'recognize',
          component: () => import('@/views/Recognize.vue'),
          meta: { title: '声音识别' },
        },
        {
          path: 'history',
          name: 'history',
          component: () => import('@/views/History.vue'),
          meta: { title: '识别记录' },
        },
        {
          path: 'species',
          name: 'species',
          component: () => import('@/views/Species.vue'),
          meta: { title: '鸟类科普' },
        },
        {
          path: 'species/:label',
          name: 'species-detail',
          component: () => import('@/views/SpeciesDetail.vue'),
          meta: { title: '鸟种详情', menu: '/species' },
        },
        {
          path: 'admin/devices',
          name: 'admin-devices',
          component: () => import('@/views/AdminDevices.vue'),
          meta: { title: '设备管理', admin: true },
        },
        {
          path: 'admin/users',
          name: 'admin-users',
          component: () => import('@/views/AdminUsers.vue'),
          meta: { title: '用户管理', admin: true },
        },
      ],
    },
    { path: '/:pathMatch(.*)*', redirect: '/overview' },
  ],
})

router.beforeEach(async (to) => {
  // 已登录访问登录页 -> 回首页
  if (to.meta.public) {
    if (to.path === '/login' && isLoggedIn.value) return '/overview'
    return true
  }

  if (!isLoggedIn.value) {
    return { path: '/login', query: { redirect: to.fullPath } }
  }

  // 刷新页面后内存里没有用户信息,先拉取;失败说明令牌无效
  if (!isAdmin.value) {
    const me = await fetchMe()
    if (!me) return { path: '/login', query: { redirect: to.fullPath } }
  }

  if (to.meta.admin && !isAdmin.value) {
    ElMessage({ type: 'warning', message: '需要管理员权限', grouping: true })
    return '/overview'
  }
  return true
})

router.afterEach((to) => {
  document.title = to.meta.title ? `${to.meta.title} - MambaBird` : 'MambaBird'
})

export default router