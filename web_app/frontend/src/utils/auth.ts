/**
 * 登录态(模块级单例,不依赖 Pinia)。
 * token 存 localStorage;用户信息在路由守卫里按需 fetchMe。
 */
import { computed, ref } from 'vue'
import { api, TOKEN_KEY, type UserOut } from '@/api'

const token = ref<string>(localStorage.getItem(TOKEN_KEY) ?? '')
const user = ref<UserOut | null>(null)

export const isLoggedIn = computed(() => !!token.value)
export const isAdmin = computed(() => user.value?.role === 'admin')

// 401 拦截器清除了 localStorage 后,同步内存状态
window.addEventListener('mb:unauthorized', () => {
  token.value = ''
  user.value = null
})

export async function login(username: string, password: string): Promise<UserOut> {
  const resp = await api.login(username, password)
  localStorage.setItem(TOKEN_KEY, resp.access_token)
  token.value = resp.access_token
  user.value = resp.user
  return resp.user
}

/** 注册只会创建普通用户;成功后自动登录 */
export async function register(username: string, password: string): Promise<UserOut> {
  await api.register(username, password)
  return login(username, password)
}

export function logout(): void {
  localStorage.removeItem(TOKEN_KEY)
  token.value = ''
  user.value = null
}

/** 拉取当前用户;失败(过期/被禁用)则清除登录态并返回 null */
export async function fetchMe(): Promise<UserOut | null> {
  if (!token.value) return null
  try {
    user.value = await api.me()
    return user.value
  } catch {
    logout()
    return null
  }
}

export function useAuth() {
  return { token, user, isLoggedIn, isAdmin, login, register, logout, fetchMe }
}