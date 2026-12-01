<template>
  <div class="analysis">
    <RecognitionTimeline
      :analysis="analysis"
      :results="results"
      :file="file"
      @select="onSelect"
    />
    <SpectrumViewer :analysis="analysis" :window="sel" :initial-view="initialView" />
    <AcousticsPanel :analysis="analysis" :default-open="openAcoustics" />
    <AdvancedDiagnostics
      :record-id="recordId"
      :file="file"
      :default-open="openDiagnostics"
      :initial-model="diagModel"
      :api-base="apiBase"
    />
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import RecognitionTimeline from '@/components/RecognitionTimeline.vue'
import SpectrumViewer from '@/components/SpectrumViewer.vue'
import AcousticsPanel from '@/components/AcousticsPanel.vue'
import AdvancedDiagnostics from '@/components/AdvancedDiagnostics.vue'

defineProps<{
  analysis: any
  results?: any[]
  file?: File | null
  recordId?: number
  initialView?: 'stft' | 'logmel'
  openAcoustics?: boolean
  openDiagnostics?: boolean
  diagModel?: string
  apiBase?: string
}>()

const sel = ref<{ start: number; end: number; index: number } | null>(null)
function onSelect(w: { start: number; end: number; index: number }) {
  sel.value = w
}
</script>

<style scoped>
.analysis {
  display: flex;
  flex-direction: column;
}
</style>
