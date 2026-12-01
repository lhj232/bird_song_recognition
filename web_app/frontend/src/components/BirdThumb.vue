<template>
  <div
    class="bird-thumb"
    :style="{ width: size + 'px', height: (height ?? size) + 'px', borderRadius: radius + 'px' }"
  >
    <img
      v-if="src && !failed"
      :src="src"
      :alt="alt || label || ''"
      loading="lazy"
      referrerpolicy="no-referrer"
      @error="failed = true"
    />
    <div v-else class="img-placeholder">
      <el-icon :size="Math.max(16, Math.min(size, height ?? size) * 0.38)"><Picture /></el-icon>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { birdImage } from '@/utils/birds'

const props = withDefaults(
  defineProps<{
    label?: string | null
    size?: number
    height?: number
    radius?: number
    alt?: string
  }>(),
  { label: null, size: 80, height: undefined, radius: 12, alt: '' },
)

const failed = ref(false)
const src = computed(() => birdImage(props.label))

watch(
  () => props.label,
  () => {
    failed.value = false
  },
)
</script>

<style scoped>
.bird-thumb {
  flex: none;
  overflow: hidden;
  background: var(--mb-green-50);
}
.bird-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
</style>