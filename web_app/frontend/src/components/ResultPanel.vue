<template>
  <div>
    <el-alert
      v-if="result.error"
      :title="result.error"
      type="error" :closable="false" show-icon style="margin-bottom:12px"
    />
    <template v-else>
      <div class="result-head">
        <div>
          <span class="model-name">{{ result.display_name }}</span>
          <el-tag v-if="result.is_long_audio" size="small" type="warning" style="margin-left:8px">
            长音频 · {{ result.num_windows }} 个窗口
          </el-tag>
          <el-tag v-else size="small" type="success" style="margin-left:8px">短音频</el-tag>
        </div>
        <div class="top1">
          Top-1：<b>{{ result.top5[0]?.display_name || result.top5[0]?.label || '-' }}</b>
          <span class="muted" style="margin-left:6px">
            {{ result.top5[0] ? (result.top5[0].confidence * 100).toFixed(2) + '%' : '' }}
          </span>
        </div>
      </div>

      <el-alert
        v-if="result.warning"
        :title="result.warning"
        type="warning"
        :closable="false"
        show-icon
        style="margin-bottom:12px"
      />

      <div class="grid-2">
        <div>
          <div class="sub-title">Top-5 预测</div>
          <el-table :data="result.top5" size="small">
            <el-table-column type="index" label="#" width="46" />
            <el-table-column label="类别名称">
              <template #default="{ row }">{{ row.display_name || '（未知名称）' }}</template>
            </el-table-column>
            <el-table-column prop="label" label="代码" width="120" />
            <el-table-column label="置信度" width="100">
              <template #default="{ row }">{{ (row.confidence * 100).toFixed(2) }}%</template>
            </el-table-column>
          </el-table>
        </div>
        <div>
          <div class="sub-title">Top-5 概率分布</div>
          <div :ref="(el) => setBarRef(el, result.model)" class="chart" style="height:260px"></div>
        </div>
      </div>

      <div v-if="result.windows.length" style="margin-top:16px">
        <div class="sub-title">各窗口识别结果</div>
        <el-collapse>
          <el-collapse-item
            v-for="w in result.windows" :key="w.index"
            :title="`窗口 ${w.index + 1}（${w.start.toFixed(1)}s - ${w.end.toFixed(1)}s）`"
          >
            <el-table :data="w.top5" size="small">
              <el-table-column type="index" label="#" width="46" />
              <el-table-column label="类别">
                <template #default="{ row }">{{ row.display_name || row.label }}</template>
              </el-table-column>
              <el-table-column prop="label" label="代码" width="120" />
              <el-table-column label="置信度" width="100">
                <template #default="{ row }">{{ (row.confidence * 100).toFixed(2) }}%</template>
              </el-table-column>
            </el-table>
          </el-collapse-item>
        </el-collapse>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { nextTick, watch } from 'vue'
import * as echarts from 'echarts'
import type { SinglePredictResult } from '@/api'

const props = defineProps<{ result: SinglePredictResult }>()
const barRefs = new Map<string, HTMLElement>()

function setBarRef(el: any, model: string) {
  if (el) barRefs.set(model, el as HTMLElement)
}

function draw() {
  if (props.result.error || !props.result.top5?.length) return
  const el = barRefs.get(props.result.model)
  if (!el) return
  const chart = echarts.init(el)
  chart.setOption({
    grid: { top: 10, bottom: 40, left: 40, right: 10 },
    tooltip: {},
    xAxis: {
      type: 'category',
      data: props.result.top5.map((t) => t.display_name || t.label),
      axisLabel: { interval: 0, rotate: 20, fontSize: 11 }
    },
    yAxis: { type: 'value', max: 1 },
    series: [{ type: 'bar', data: props.result.top5.map((t) => t.confidence), itemStyle: { color: '#409eff', borderRadius: [4, 4, 0, 0] } }]
  })
}

watch(() => props.result, () => nextTick(draw), { immediate: true, deep: true })
</script>

<style scoped>
.result-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 10px 14px; background: #f7f9fc; border-radius: 8px; margin-bottom: 14px;
}
.model-name { font-weight: 700; color: #1f2329; }
.sub-title { font-size: 13px; font-weight: 600; color: #5a6577; margin-bottom: 8px; }
</style>