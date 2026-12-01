<template>
  <div class="pv">
    <div class="pv-bar">
      <h2>音频分析预览</h2>
      <el-select v-model="fname" size="small" style="width: 250px" @change="run">
        <el-option v-for="n in files" :key="n" :value="n" :label="n" />
      </el-select>
      <el-button size="small" type="primary" :loading="loading" @click="run">加载</el-button>
      <span v-if="err" class="pv-err">{{ err }}</span>
      <span v-if="cost" class="pv-meta">{{ cost }}</span>
    </div>

    <AnalysisCharts
      v-if="analysis"
      :analysis="analysis"
      :results="results"
      :file="fileObj"
      :initial-view="view"
      :open-acoustics="open === 'ac'"
      :open-diagnostics="open === 'adv'"
      :diag-model="diagModel"
      :api-base="apiBase"
    />
    <p v-else class="pv-meta">正在加载…</p>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import AnalysisCharts from '@/components/AnalysisCharts.vue'

const route = useRoute()
const files = ['comsan__XC721325.ogg', 'comkin1__XC397189.ogg', 'grewar3__XC182937.ogg']
const fname = ref(files[0])
const analysis = ref<any>(null)
const results = ref<any[]>([])
const fileObj = ref<File | null>(null)
const loading = ref(false)
const err = ref('')
const cost = ref('')

const view = computed<'stft' | 'logmel'>(() => (route.query.view === 'logmel' ? 'logmel' : 'stft'))
const open = computed<string>(() => String(route.query.open || ''))
const diagModel = computed<string>(() => (route.query.model === 'm0' ? 'v5_m0_specaug' : 'v5_fa2_lnrf'))
const apiBase = computed<string>(() => String(route.query.api || ''))

async function postJson(path: string, body: FormData) {
  const resp = await fetch(apiBase.value + path, { method: 'POST', body })
  if (!resp.ok) throw new Error(path + ' -> HTTP ' + resp.status)
  return resp.json()
}

async function run() {
  loading.value = true
  err.value = ''
  cost.value = ''
  try {
    const t0 = performance.now()
    const resp = await fetch(`${import.meta.env.BASE_URL}preview/${fname.value}`)
    const blob = await resp.blob()
    const f = new File([blob], fname.value, { type: 'audio/ogg' })
    fileObj.value = f
    const fdA = new FormData()
    fdA.append('file', f)
    const fdW = new FormData()
    fdW.append('file', f)
    fdW.append('models', 'v5_fa2_lnrf,v5_m0_specaug')
    const [a, w] = await Promise.all([
      postJson('/api/audio/analyze', fdA),
      postJson('/api/audio/windows', fdW),
    ])
    analysis.value = a
    results.value = w.results || []
    ;(window as any).__pvReady = true
    cost.value = `分析 + 双模型推理 ${Math.round(performance.now() - t0)} ms`
  } catch (e: any) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}

onMounted(run)
</script>

<style scoped>
.pv {
  padding: 16px 20px 40px;
  max-width: 1400px;
  margin: 0 auto;
}
.pv-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 4px;
}
.pv-bar h2 {
  margin: 0 12px 0 0;
  font-size: 16px;
  color: #2f5d4a;
}
.pv-meta {
  font-size: 12px;
  color: #7b8b82;
}
.pv-err {
  font-size: 12px;
  color: #c0392b;
}
</style>
