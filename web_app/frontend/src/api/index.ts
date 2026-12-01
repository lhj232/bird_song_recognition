/**
 * API 层。
 * - 旧导出名保持不变:api.systemStatus / systemInfo / listModels / analyzeAudio /
 *   predict / history / recordDetail / deleteRecord 及旧类型。
 * - 新增:auth / stats / species / devices / review / recordAnalysis。
 * - 统一注入 Bearer 令牌;错误统一在拦截器里弹中文提示;401 自动回登录页。
 *
 * 旧接口 URL 如果与你实际不同,只改下面的 URL 常量表。
 */
import axios, { type AxiosError, type AxiosRequestConfig } from 'axios'
import { ElMessage } from 'element-plus'

export const TOKEN_KEY = 'mb_token'
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

const URL = {
  systemStatus: '/api/system/status',
  systemInfo: '/api/system/info',
  models: '/api/system/models',
  modelsMetadata: '/api/models/metadata',
  wabadSummary: '/api/wabad/summary',
  analyze: '/api/audio/analyze',
  predict: '/api/recognition/predict',
  history: '/api/recognition/history',
  record: (id: number) => `/api/recognition/${id}`,
  recordAnalysis: (id: number) => `/api/recognition/${id}/analysis`,
  recordFeatures: (id: number) => `/api/recognition/${id}/features`,
  review: (id: number) => `/api/recognition/${id}/review`,
  login: '/api/auth/login',
  register: '/api/auth/register',
  me: '/api/auth/me',
  users: '/api/auth/users',
  statsOverview: '/api/stats/overview',
  statsCharts: '/api/stats/charts',
  species: '/api/species',
  speciesTaxonomy: '/api/species/taxonomy',
  speciesDetail: (label: string) => `/api/species/${encodeURIComponent(label)}`,
  devices: '/api/devices',
  device: (id: number) => `/api/devices/${id}`,
  birdAudioList: '/api/bird-audio/list',
  birdAudioAdd: '/api/bird-audio/add',
  birdAudioItem: (id: number) => `/api/bird-audio/${id}`,
  birdAudioStream: (id: number) => `/api/bird-audio/${id}/stream`,
}

/** 音频库播放地址:浏览器 <audio> 不能带 Authorization 头,走按 id 的流式接口 */
export function birdAudioStreamUrl(audioId: number): string {
  return `${API_BASE}${URL.birdAudioStream(audioId)}`
}

/* ============================== 类型 ============================== */

// ---- 系统 / 模型(旧)----
export interface SystemStatus {
  [key: string]: any
}
export interface SystemInfo {
  [key: string]: any
}
export interface ModelInfoItem {
  name: string
  display_name: string
  display_name_cn?: string
  loaded: boolean
  load_error?: string | null
  device?: string
  num_classes?: number
  checkpoint_path?: string
  reported_metrics?: Record<string, any> | null
  // ---- 阶段3 新增 ----
  family?: string
  n_params?: number
  size_mb?: number
  lazy?: boolean
  weights_loaded?: boolean
  has_test_result?: boolean
  eval_protocol?: string
  system_protocol?: string
}
export interface ModelsResponse {
  default_model: string
  models: ModelInfoItem[]
  n_models?: number
  n_loaded?: number
  system_protocol?: { window_seconds: number; hop_seconds: number; note: string }
}

// ---- 阶段3：模型元数据 / WABAD 外部验证 ----
export interface ModelMetaItem {
  id: string
  display_name: string
  display_name_cn: string
  family: string
  role: string
  n_params: number
  size_mb: number
  sha256: string
  checkpoint: string
  lazy: boolean
  ai_device?: string
  input: string
  test_metrics: Record<string, any>
  has_test_result: boolean
  notes?: string
}
export interface ModelsMetadataResponse {
  default_model: string
  models: ModelMetaItem[]
  system_protocol: Record<string, any>
  research_protocol: Record<string, any>
  not_in_selection: Record<string, string>
  wabad: Record<string, any>
}
export interface WabadSite {
  site: string
  windows: number
  recordings: number
  species_valid: number
  species_ge5_pos: number
  models: Record<string, { cmAP: number; AUROC: number }>
}
export interface WabadPair {
  site: string
  comparison: string
  delta: number | null
  ci95_percentile: number[] | null
  ci95_bca: number[] | null
  p_delta_gt0: number | null
  n_boot: number
}
export interface WabadSummary {
  version: string
  frozen_at: string
  dataset: Record<string, any>
  protocol: Record<string, any>
  sites: WabadSite[]
  pairs: WabadPair[]
  caveats: string[]
}

// ---- 识别结果(旧 + 扩展)----
export interface Top5Item {
  label: string
  confidence: number
  /** 部分结果会带可读名称；缺失时用 label */
  display_name?: string | null
  english_name?: string | null
  scientific_name?: string | null
  /** 后端恒为 null 占位,前端用 utils/birds.ts 查 birdNames.json */
  name_zh?: string | null
}
export interface WindowResult {
  index: number
  start: number
  end: number
  top5: Top5Item[]
}
export interface SinglePredictResult {
  model: string
  display_name: string
  top5: Top5Item[] // 对比时失败项可能缺失,使用处请 ?? []
  windows: WindowResult[]
  num_windows: number
  is_long_audio: boolean
  warning?: string
  error?: string
  inference_ms?: number
  // ---- 阶段3 新增 ----
  family?: string
  device?: string
  n_params?: number
  size_mb?: number
  probs?: number[]
  probs_top20?: { label: string; index: number; score: number }[]
  lazy?: boolean
  weights_loaded?: boolean
  ok?: boolean
}
export interface AudioBasicInfo {
  filename: string
  duration: number
  sample_rate: number
  channels: number
  audio_format: string
}
export interface AudioAnalyzeResponse {
  info: AudioBasicInfo
  waveform: any
  logmel: any
  rms: any
  logmel_freq_bins: number
  logmel_time_frames: number
  // ---- 新增（频谱增强） ----
  mel_params?: Record<string, number>
  mel_params_source?: string
  logmel_db_note?: string
  rms_time?: number[]
  fft?: any
  stft?: any
  [key: string]: any
}

export type ReviewStatus = 'pending' | 'trusted' | 'untrusted' | 'confirmed'

export interface ReviewInfo {
  status: ReviewStatus
  /** 仅 status == 'confirmed' 时有值:已确认可信 / 已确认不可信 */
  confirmed_result?: 'trusted' | 'untrusted' | null
  note: string | null
  reviewed_by?: string | null
  reviewed_at: string | null
}

export interface DeviceBrief {
  id: number
  code: string
  name: string
  device_type?: string | null
  location?: string | null
}
export interface SegmentItem {
  index: number
  start: number
  end: number
  top1_label: string | null
  top1_confidence: number | null
  english_name?: string | null
  scientific_name?: string | null
  name_zh?: string | null
  top5: Top5Item[]
}
export interface PredictResponse {
  success: boolean
  message: string
  record_id: number | null
  /** 是否已写入数据库（多模型比较仅管理员保存） */
  saved?: boolean
  info: AudioBasicInfo
  results: SinglePredictResult[]
  // ---- 扩展字段 ----
  primary_model?: string
  inference_ms?: number
  hardware?: string
  device?: DeviceBrief | null
  review_status?: ReviewStatus
  segments?: SegmentItem[]
}

// ---- 历史记录 ----
export interface HistoryItem {
  id: number
  filename: string
  created_at: string | null
  model_name: string | null
  display_name: string | null
  top1_label: string | null
  top1_confidence: number | null
  english_name?: string | null
  scientific_name?: string | null
  name_zh?: string | null
  duration: number | null
  num_windows: number
  is_long_audio: boolean
  review_status: ReviewStatus
  reviewed_at: string | null
  /** 复核信息(含 confirmed_result) */
  review?: ReviewInfo | null
  inference_ms: number | null
  hardware_info: string | null
  device: DeviceBrief | null
  username: string | null
  // ---- 旧字段(可选保留,避免旧页面类型报错)----
  predicted_label?: string
  confidence?: number
  timestamp?: string
}
export interface HistoryResponse {
  total: number
  page: number
  page_size: number
  items: HistoryItem[]
}
export interface HistoryQuery {
  page?: number
  page_size?: number
  keyword?: string
  labels?: string
  model_name?: string
  device_code?: string
  status?: ReviewStatus | ''
  start_date?: string // YYYY-MM-DD
  end_date?: string
}

// ---- 鸟种 ----
export interface SpeciesItem {
  id: number
  primary_label: string
  scientific_name: string | null
  english_name: string | null
  name_zh: string | null
  genus: string | null
  family: string | null
  order_name: string | null
  conservation_status: string | null
}
export interface SpeciesFull extends SpeciesItem {
  morphology: string | null
  vocalization: string | null
  habits: string | null
  aliases: string | null
}
export interface SpeciesListResponse {
  total: number
  page: number
  page_size: number
  items: SpeciesItem[]
}
export interface SpeciesListQuery {
  q?: string
  family?: string
  order_name?: string
  genus?: string
  labels?: string
  page?: number
  page_size?: number
}
export interface TaxonomyResponse {
  has_family: boolean
  orders: { name: string | null; count: number; families: { name: string | null; count: number }[] }[]
  genera: { name: string | null; count: number }[]
}
export interface SpeciesDetailResponse {
  species: SpeciesFull
  record_total: number
  records: HistoryItem[]
}
// ==========【新增】鸟类音频库类型 ==========
export interface BirdAudioItem {
  id: number
  species_id: number
  source_type: "dataset" | "upload"
  file_path: string
  original_filename: string
  duration?: number | null
  remark?: string | null
  created_at: string
}
export interface BirdAudioListResponse {
  items: BirdAudioItem[]
}

// ---- 记录详情 / 复核 ----
export interface RecordDetail extends HistoryItem {
  sample_rate: number | null
  channels: number | null
  audio_format: string | null
  audio_info: Record<string, any> | null
  warning: string | null
  top5: Top5Item[]
  results: SinglePredictResult[]
  segments: SegmentItem[]
  species: SpeciesFull | null
  audio_available: boolean
  review: ReviewInfo
}
export interface ReviewResponse {
  success: boolean
  message: string
  record: RecordDetail
}

// ---- 统计 ----
export interface StatsOverview {
  scope: 'all' | 'mine'
  total_records: number
  today_records: number
  species_count: number
  species_total: number
  avg_confidence: number | null
  pending_count: number
}
export interface StatsCharts {
  trend_7d: { date: string; count: number }[]
  review_distribution: { status: ReviewStatus; count: number }[]
  species_ranking: {
    label: string
    english_name: string | null
    scientific_name: string | null
    name_zh: string | null
    count: number
  }[]
}

// ---- 认证 / 用户 ----
export interface UserOut {
  id: number
  username: string
  role: 'admin' | 'user'
  is_active: boolean
  created_at: string
  last_login_at: string | null
}
export interface TokenResponse {
  access_token: string
  token_type: string
  expires_in: number
  user: UserOut
}
export interface UserListResponse {
  total: number
  items: UserOut[]
}

// ---- 设备 ----
export interface DeviceItem {
  id: number
  code: string
  name: string
  device_type: string | null
  location: string | null
  description: string | null
  is_active: boolean
  is_builtin: boolean
  record_count: number
  created_at: string | null
}
export interface DeviceListResponse {
  total: number
  items: DeviceItem[]
}
export interface DeviceCreatePayload {
  code: string
  name: string
  device_type?: string
  location?: string
  description?: string
}

/* ============================== axios ============================== */

const http = axios.create({
  baseURL: API_BASE,
  timeout: 120_000,
})

http.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_KEY)
  if (token) {
    config.headers.set('Authorization', `Bearer ${token}`)
  }
  return config
})

function extractMessage(error: AxiosError<any>): string {
  if (error.code === 'ECONNABORTED') return '请求超时,请稍后重试'
  if (!error.response) return '无法连接后端服务,请确认后端已启动'
  const detail = error.response.data?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    // FastAPI 422:取前两条,格式化为中文可读
    return detail
      .slice(0, 2)
      .map((d: any) => d?.msg ?? String(d))
      .join(';')
  }
  return `请求失败(${error.response.status})`
}

http.interceptors.response.use(
  (resp) => resp,
  async (error: AxiosError<any>) => {
    const status = error.response?.status
    const url = error.config?.url ?? ''
    const msg = extractMessage(error)

    if (status === 401 && !url.includes(URL.login)) {
      localStorage.removeItem(TOKEN_KEY)
      window.dispatchEvent(new Event('mb:unauthorized'))
      // 动态导入避免与 router 循环依赖
      const { default: router } = await import('@/routers')
      const cur = router.currentRoute.value
      if (cur.path !== '/login') {
        router.replace({ path: '/login', query: { redirect: cur.fullPath } })
      }
      ElMessage({ type: 'warning', message: '登录已过期,请重新登录', grouping: true })
    } else if (status === 403) {
      ElMessage({ type: 'warning', message: msg || '没有权限', grouping: true })
    } else {
      ElMessage({ type: 'error', message: msg, grouping: true })
    }
    return Promise.reject(error)
  },
)

const get = <T>(url: string, config?: AxiosRequestConfig) =>
  http.get<T>(url, config).then((r) => r.data)
const post = <T>(url: string, data?: any, config?: AxiosRequestConfig) =>
  http.post<T>(url, data, config).then((r) => r.data)
const put = <T>(url: string, data?: any, config?: AxiosRequestConfig) =>
  http.put<T>(url, data, config).then((r) => r.data)
const del = <T>(url: string, config?: AxiosRequestConfig) =>
  http.delete<T>(url, config).then((r) => r.data)

/** 去掉 undefined / null / 空串,避免把空筛选条件传给后端 */
function clean<T extends Record<string, any>>(params: T): Partial<T> {
  const out: Record<string, any> = {}
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') out[k] = v
  }
  return out as Partial<T>
}

/* ============================== 接口 ============================== */

export const api = {
  // ---------- 系统 / 模型(旧)----------
  systemStatus: () => get<SystemStatus>(URL.systemStatus),
  systemInfo: () => get<SystemInfo>(URL.systemInfo),
  listModels: () => get<ModelsResponse>(URL.models),

  // ---------- 音频分析(旧)----------
  analyzeAudio: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return post<AudioAnalyzeResponse>(URL.analyze, fd, { timeout: 300_000 })
  },

  // ---------- 识别(旧 + 扩展)----------
  predict: (
    file: File,
    modelName = '',
    compareAll = false,
    deviceCode = '',
    models = '',
    saveResult = true,
  ) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('model_name', modelName)
    fd.append('compare_all', compareAll ? 'true' : 'false')
    if (models) fd.append('models', models)
    if (!saveResult) fd.append('save_result', 'false')
    if (deviceCode) fd.append('device_code', deviceCode)
    return post<PredictResponse>(URL.predict, fd, { timeout: 600_000 })
  },
  modelsMetadata: () => get<ModelsMetadataResponse>(URL.modelsMetadata),
  wabadSummary: () => get<WabadSummary>(URL.wabadSummary),
  history: (query: HistoryQuery = {}) =>
    get<HistoryResponse>(URL.history, { params: clean(query) }),
  recordDetail: (id: number) => get<RecordDetail>(URL.record(id)),
  recordAnalysis: (id: number) =>
    get<AudioAnalyzeResponse>(URL.recordAnalysis(id), { timeout: 300_000 }),
  /** 提取 V5 模型中间特征（M0: Mamba 时序特征；FA2: LNRF 响应/残差/增强后） */
  recordFeatures: (id: number, model: string, window = 0) =>
    get<any>(URL.recordFeatures(id), { params: { model, window }, timeout: 180_000 }),
  /** 直接对上传文件提取模型特征（识别页用，无需历史记录） */
  /** 逐窗口识别（两个模型，含各自耗时），用于分析页时间轴 */
  audioWindows: (file: File, models = 'v5_fa2_lnrf,v5_m0_specaug') => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('models', models)
    return post<any>('/api/audio/windows', fd, { timeout: 180_000 })
  },
  audioFeatures: (file: File, model: string, window = 0) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('model', model)
    fd.append('window', String(window))
    return post<any>('/api/audio/features', fd, { timeout: 180_000 })
  },
  reviewRecord: (
    id: number,
    status: ReviewStatus,
    note?: string,
    confirmedResult?: 'trusted' | 'untrusted',
  ) =>
    put<ReviewResponse>(URL.review(id), {
      status,
      note: note ?? null,
      confirmed_result: confirmedResult ?? null,
    }),
  deleteRecord: (id: number) =>
    del<{ success: boolean; message: string; record_id: number }>(URL.record(id)),

  // ---------- 认证 ----------
  login: (username: string, password: string) =>
    post<TokenResponse>(URL.login, { username, password }),
  register: (username: string, password: string) =>
    post<UserOut>(URL.register, { username, password }),
  me: () => get<UserOut>(URL.me),
  listUsers: () => get<UserListResponse>(URL.users),

  // ---------- 统计 ----------
  statsOverview: () => get<StatsOverview>(URL.statsOverview),
  statsCharts: () => get<StatsCharts>(URL.statsCharts),

  // ---------- 科普 ----------
  listSpecies: (query: SpeciesListQuery = {}) =>
    get<SpeciesListResponse>(URL.species, { params: clean(query) }),
  speciesTaxonomy: () => get<TaxonomyResponse>(URL.speciesTaxonomy),
  speciesDetail: (label: string, recordsLimit = 20) =>
    get<SpeciesDetailResponse>(URL.speciesDetail(label), {
      params: { records_limit: recordsLimit },
    }),

  // ---------- 设备 ----------
  listDevices: () => get<DeviceListResponse>(URL.devices),
  createDevice: (payload: DeviceCreatePayload) => post<DeviceItem>(URL.devices, payload),
  deleteDevice: (id: number) =>
    del<{ success: boolean; message: string; id: number }>(URL.device(id)),

  // ==========【新增】鸟类音频库接口 ==========
  getBirdAudios: (speciesId: number) =>
    get<BirdAudioListResponse>(URL.birdAudioList, { params: { species_id: speciesId } }),
  addBirdAudio: (payload: Omit<BirdAudioItem, "id" | "created_at">) =>
    post<{success:boolean;id:number}>(URL.birdAudioAdd, payload),
  deleteBirdAudio: (audioId: number) =>
    del<{success:boolean;message:string}>(URL.birdAudioItem(audioId)),
}

export default api