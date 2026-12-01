<template>
  <div class="sp-detail" v-loading="loading">
    <div class="back">
      <el-button link :icon="ArrowLeft" @click="router.push('/species')">返回鸟类科普</el-button>
    </div>

    <el-empty v-if="!loading && !data" description="鸟种不存在或加载失败">
      <el-button type="primary" @click="router.push('/species')">返回列表</el-button>
    </el-empty>

    <template v-if="data">
      <!-- ================= 头部 ================= -->
      <div class="mb-card hero">
        <div class="hero-img">
          <img
            v-if="image && !imgFailed"
            :src="image"
            :alt="sp.primary_label"
            referrerpolicy="no-referrer"
            @error="imgFailed = true"
          />
          <div v-else class="img-placeholder">
            <div class="ph">
              <el-icon :size="44"><Picture /></el-icon>
              <span>暂无图片</span>
            </div>
          </div>
          <div v-if="image && !imgFailed" class="credit">图片来自 iNaturalist(外部链接)</div>
        </div>

        <div class="hero-main">
          <h1 class="zh-name">{{ displayName(sp.primary_label, sp.english_name, sp.scientific_name) }}</h1>

          <div class="tags">
            <el-tag
              v-if="cons"
              effect="dark"
              round
              :color="cons.color"
              style="border: 0"
            >
              {{ cons.label }}
            </el-tag>
            <el-tag v-else type="info" effect="plain" round>保护级别:暂无数据</el-tag>
            <el-tag v-if="sp.order_name" effect="plain" round>目 · {{ sp.order_name }}</el-tag>
            <el-tag v-if="sp.family" effect="plain" round>科 · {{ sp.family }}</el-tag>
            <el-tag v-if="sp.genus" effect="plain" round>属 · {{ sp.genus }}</el-tag>
          </div>

          <div class="facts">
            <div v-if="sp.english_name">
              <label>英文名</label><span>{{ sp.english_name }}</span>
            </div>
            <div v-if="sp.scientific_name">
              <label>学名</label><span class="latin">{{ sp.scientific_name }}</span>
            </div>
            <div>
              <label>拉丁名</label><span class="mono">{{ sp.primary_label }}</span>
            </div>
            <div>
              <label>音频库数量</label><span>{{ audioList.length }} 条音频</span>
            </div>
          </div>

          <div v-if="aliasList.length" class="aliases">
            <label>别名</label>
            <el-tag v-for="a in aliasList" :key="a" size="small" effect="light" round>{{ a }}</el-tag>
          </div>
        </div>
      </div>

      <!-- ================= 科普正文 ================= -->
      <div class="text-grid">
        <div v-for="sec in sections" :key="sec.title" class="mb-card text-card">
          <h3 class="mb-card-title">
            <el-icon><component :is="sec.icon" /></el-icon>{{ sec.title }}
          </h3>
          <p v-if="sec.text" class="body">{{ sec.text }}</p>
          <p v-else class="muted empty-text">暂无资料</p>
        </div>
      </div>
      <p v-if="noText" class="hint">
        该鸟种暂无形态、鸣声、习性资料。可准备 CSV 后用
        <span class="mono">python -m backend.init_data --taxonomy 文件路径</span> 导入。
      </p>

      <!-- ================= ✅鸟类音频库（替换原来的识别记录模块） ================= -->
      <div class="mb-card">
        <div class="audio-head">
          <h3 class="mb-card-title">鸟类音频库</h3>
          <el-button v-if="isAdmin" type="primary" size="small" :icon="Plus" @click="openAddDialog">
            增加音频
          </el-button>
        </div>

        <el-table
          :data="audioList"
          stripe
          empty-text="该鸟类音频库暂无音频，可以点击【增加音频】添加记录"
        >
          <el-table-column label="音频预览" min-width="260">
            <template #default="{ row }">
              <audio controls preload="metadata" :src="audioSrc(row)" style="width:100%;max-width:240px;" />
            </template>
          </el-table-column>
          <el-table-column label="原始文件名" min-width="200" show-overflow-tooltip>
            <template #default="{ row }">{{ row.original_filename }}</template>
          </el-table-column>
          <el-table-column label="来源类型" width="120" align="center">
            <template #default="{ row }">
              <el-tag size="small" effect="plain">{{ row.source_type === "dataset" ? "数据集" : "用户上传" }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column label="时长" width="110" align="center">
            <template #default="{ row }">{{ row.duration ? fmtDuration(row.duration) : "—" }}</template>
          </el-table-column>
          <el-table-column label="备注" min-width="220" show-overflow-tooltip>
            <template #default="{ row }">{{ row.remark || "—" }}</template>
          </el-table-column>
          <el-table-column label="添加时间" width="180">
            <template #default="{ row }">{{ fmtDateTime(row.created_at) }}</template>
          </el-table-column>
          <el-table-column v-if="isAdmin" label="操作" width="100" align="center">
            <template #default="{ row }">
              <el-button link type="danger" :icon="Delete" @click="handleDeleteAudio(row)">删除</el-button>
            </template>
          </el-table-column>
        </el-table>
      </div>

      <!-- ✨新增音频弹窗 -->
      <el-dialog v-model="addDialogOpen" title="增加鸟类音频" width="640px">
        <el-form ref="addFormRef" :model="addForm" label-position="top" :rules="addFormRules">
          <el-form-item label="鸟类名称（不可修改）">
            <el-input v-model="addForm.species_display" disabled />
          </el-form-item>
          <el-form-item label="音频可访问路径" prop="file_path">
            <el-input v-model="addForm.file_path" placeholder="填写本地绝对路径 或者 http/https 音频URL"></el-input>
            <div class="form-tip">支持格式：wav / mp3 / flac / ogg / m4a / aac / opus</div>
          </el-form-item>
          <el-form-item label="原始文件名" prop="original_filename">
            <el-input v-model="addForm.original_filename" placeholder="例如：bird_001.wav"></el-input>
          </el-form-item>
          <el-form-item label="来源类型" prop="source_type">
            <el-select v-model="addForm.source_type" style="width:100%">
              <el-option value="dataset" label="dataset（数据集）"></el-option>
              <el-option value="upload" label="upload（用户上传）"></el-option>
            </el-select>
          </el-form-item>
          <el-form-item label="音频时长(秒，选填)" prop="duration">
            <el-input-number v-model="addForm.duration" :min="0" :step="0.1" placeholder="选填"></el-input-number>
          </el-form-item>
          <el-form-item label="备注(选填)" prop="remark">
            <el-input v-model="addForm.remark" type="textarea" rows="3" placeholder="音频相关备注说明"></el-input>
          </el-form-item>
        </el-form>
        <template #footer>
          <el-button @click="addDialogOpen = false">取消</el-button>
          <el-button type="primary" :loading="submitAdding" @click="submitAddAudio">确认新增</el-button>
        </template>
      </el-dialog>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ArrowLeft, Cloudy, Delete, Headset, Histogram, Plus, Picture } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { api, birdAudioStreamUrl, type BirdAudioItem, type SpeciesDetailResponse } from '@/api'
import { isAdmin } from '@/utils/auth'
import { birdImage, displayName } from '@/utils/birds'
import { conservationMeta, fmtDateTime, fmtDuration } from '@/utils/format'

const route = useRoute()
const router = useRouter()

const label = computed(() => String(route.params.label ?? ''))
const loading = ref(false)
const data = ref<SpeciesDetailResponse | null>(null)
const imgFailed = ref(false)

// 音频库列表
const audioList = ref<BirdAudioItem[]>([])

// 新增音频弹窗
const addDialogOpen = ref(false)
const submitAdding = ref(false)
const addFormRef = ref<FormInstance>()
const addForm = ref({
  species_id: 0 as number,
  species_display: '',
  file_path: '',
  original_filename: '',
  source_type: 'upload' as 'dataset' | 'upload',
  duration: null as number | null,
  remark: ''
})

// 表单校验规则：简单校验后缀
const addFormRules: FormRules = {
  file_path: [
    { required: true, message: '音频可访问路径不能为空', trigger: 'blur' },
    {
      validator: (_r, val: string, cb) => {
        const allowSuffix = ['wav','mp3','flac','ogg','m4a','aac','opus']
        // 允许带查询参数/锚点的 URL,例如 https://x/a.wav?token=1
        const lower = String(val ?? '').split(/[?#]/)[0].toLowerCase()
        const ok = allowSuffix.some(suf => lower.endsWith(`.${suf}`))
        if(!ok) return cb(new Error('路径后缀必须为 wav/mp3/flac/ogg/m4a/aac/opus'))
        cb()
      },
      trigger: 'blur'
    }
  ],
  original_filename: [
    { required: true, message: '原始文件名不能为空', trigger: 'blur' }
  ],
  source_type: [
    { required: true, message: '请选择来源类型', trigger: 'change' }
  ]
}

// 仅在 data 存在的模板分支里使用,避免空值访问
const sp = computed(() => data.value!.species)
const image = computed(() => birdImage(label.value))
const cons = computed(() => conservationMeta(data.value?.species.conservation_status))

const aliasList = computed(() => {
  const raw = data.value?.species.aliases
  if (!raw) return []
  return raw
    .split(new RegExp('[,\\uFF0C;\\uFF1B\\u3001\\n]'))
    .map((s) => s.trim())
    .filter(Boolean)
})

const sections = computed(() => [
  { title: '形态特征', icon: Histogram, text: data.value?.species.morphology ?? '' },
  { title: '鸣声特点', icon: Headset, text: data.value?.species.vocalization ?? '' },
  { title: '习性与栖息', icon: Cloudy, text: data.value?.species.habits ?? '' },
])
const noText = computed(() => sections.value.every((s) => !s.text))

/** 本地路径走后端流式接口,http(s) 地址直接播放 */
function audioSrc(row: BirdAudioItem): string {
  return /^https?:\/\//i.test(row.file_path) ? row.file_path : birdAudioStreamUrl(row.id)
}

async function load() {
  loading.value = true
  try {
    data.value = await api.speciesDetail(label.value, 0)
    // 加载该鸟音频库
    if(data.value?.species.id){
      await loadAudioList(data.value.species.id)
    }
  } catch {
    data.value = null
  } finally {
    loading.value = false
  }
}

async function loadAudioList(speciesId: number){
  try{
    const res = await api.getBirdAudios(speciesId)
    audioList.value = res.items ?? []
  }catch(e){
    ElMessage.warning("加载鸟类音频库失败")
    audioList.value = []
  }
}

// 打开新增弹窗，回填鸟类信息
function openAddDialog(){
  if(!data.value?.species.id) return
  addForm.value.species_id = data.value.species.id
  addForm.value.species_display = displayName(sp.value.primary_label, sp.value.english_name, sp.value.scientific_name)
  addForm.value.file_path = ''
  addForm.value.original_filename = ''
  addForm.value.source_type = 'upload'
  addForm.value.duration = null
  addForm.value.remark = ''
  addDialogOpen.value = true
}

// 提交新增音频
async function submitAddAudio(){
  if(!addFormRef.value) return
  await addFormRef.value.validate()
  submitAdding.value = true
  try{
    const payload = {
      species_id: addForm.value.species_id,
      file_path: addForm.value.file_path.trim(),
      original_filename: addForm.value.original_filename.trim(),
      source_type: addForm.value.source_type,
      duration: addForm.value.duration,
      remark: addForm.value.remark.trim() || undefined
    }
    await api.addBirdAudio(payload)
    ElMessage.success("音频记录新增成功")
    addDialogOpen.value = false
    await loadAudioList(addForm.value.species_id)
  }catch(err){
    // 拦截器会提示错误
  }finally {
    submitAdding.value = false
  }
}

// 删除音频记录
async function handleDeleteAudio(row: BirdAudioItem){
  try{
    await ElMessageBox.confirm(`确定要删除这条音频【${row.original_filename}】吗？删除不可恢复`, "删除确认", {type:"warning"})
  }catch { return }
  try{
    await api.deleteBirdAudio(row.id)
    ElMessage.success("已删除")
    if(data.value?.species.id) await loadAudioList(data.value.species.id)
  }catch {}
}

onMounted(load)
</script>

<style scoped>
.back {
  margin-bottom: 8px;
}
.hero {
  display: grid;
  grid-template-columns: 340px minmax(0, 1fr);
  gap: 28px;
  padding: 22px;
  background:
    radial-gradient(600px 240px at 100% 0%, rgba(217, 164, 65, 0.14), transparent 60%),
    #fff;
}
.hero-img {
  position: relative;
  height: 255px;
  border-radius: 14px;
  overflow: hidden;
  background: var(--mb-green-50);
}
.hero-img img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.ph {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}
.credit {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  padding: 18px 12px 8px;
  font-size: 11px;
  color: rgba(255, 255, 255, 0.9);
  background: linear-gradient(0deg, rgba(0, 0, 0, 0.5), transparent);
}
.hero-main h1 {
  margin: 0 0 12px;
  font-size: 32px;
  line-height: 1.2;
}
.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 18px;
}
.facts {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 12px 20px;
}
.facts > div {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.facts label,
.aliases label {
  font-size: 12px;
  color: var(--mb-text-3);
}
.facts span {
  font-size: 15px;
}
.aliases {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 16px;
}

.text-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 16px;
  margin: 16px 0;
}
.text-card .body {
  margin: 0;
  font-size: 14px;
  line-height: 1.85;
  color: var(--mb-text-2);
  white-space: pre-line;
}
.empty-text {
  margin: 0;
  font-size: 13px;
}
.hint {
  margin: -4px 0 16px;
  font-size: 12px;
  color: var(--mb-text-3);
}

/* 音频库模块样式 */
.audio-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.form-tip {
  font-size: 12px;
  color: var(--mb-text-3);
  margin-top:4px;
}

@media (max-width: 900px) {
  .hero {
    grid-template-columns: 1fr;
  }
  .hero-img {
    height: 220px;
  }
}
</style>