# -*- coding: utf-8 -*-
"""识别页改造：按系列分组的模型下拉 + 对比表补充 参数量/设备/权重 + 协议提示。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\views\Recognize.vue")
t = p.read_text(encoding="utf-8")

# 1) 分组下拉
old_select = """            <el-select v-model="selectedModel" :disabled="compareAll" :loading="modelsLoading" placeholder="请选择模型" style="width: 100%">
              <el-option v-for="m in models" :key="m.name" :value="m.name" :label="m.display_name + (m.loaded ? '' : '(未加载)')" :disabled="!m.loaded">
                <div class="opt">
                  <span>{{ m.display_name }}</span>
                  <el-tag v-if="m.loaded" size="small" effect="plain" round>{{ m.device || 'cpu' }}</el-tag>
                  <el-tag v-else size="small" type="danger" effect="plain" round>未加载</el-tag>
                </div>
              </el-option>
            </el-select>"""
new_select = """            <el-select v-model="selectedModel" :disabled="compareAll" :loading="modelsLoading" placeholder="请选择模型" style="width: 100%">
              <el-option-group v-for="g in modelGroups" :key="g.family" :label="g.label">
                <el-option v-for="m in g.items" :key="m.name" :value="m.name" :label="m.display_name + (m.loaded ? '' : '(未加载)')" :disabled="!m.loaded">
                  <div class="opt">
                    <span>{{ m.display_name_cn || m.display_name }}</span>
                    <el-tag v-if="m.loaded" size="small" effect="plain" round>{{ m.family || m.device || 'cpu' }}</el-tag>
                    <el-tag v-else size="small" type="danger" effect="plain" round>未加载</el-tag>
                    <span class="opt-meta">{{ m.n_params ? (m.n_params / 1000).toFixed(0) + 'k' : '' }}</span>
                  </div>
                </el-option>
              </el-option-group>
            </el-select>
            <div class="proto-tip">系统按 5 s 窗口 / 2.5 s 步长滑窗推理；模型介绍中的 BirdCLEF Macro-F1 为离线研究指标，不是实时识别准确率。</div>"""
assert old_select in t, "select block missing"
t = t.replace(old_select, new_select, 1)

# 2) 对比表补列
old_row = """              <el-table-column label="置信度" width="150">
                <template #default="{ row }"><div v-if="!row.error && row.top5?.length" class="conf-bar"><div class="track"><div class="fill" :style="{ width: pctW(row.top5[0].confidence) }" /></div><span class="num">{{ fmtPct(row.top5[0].confidence) }}</span></div></template>
              </el-table-column>"""
new_row = old_row + """
              <el-table-column label="系列" width="90">
                <template #default="{ row }">{{ row.family || '—' }}</template>
              </el-table-column>
              <el-table-column label="参数量" width="100">
                <template #default="{ row }">{{ row.n_params ? (row.n_params / 1000).toFixed(1) + 'k' : '—' }}</template>
              </el-table-column>
              <el-table-column label="设备" width="150">
                <template #default="{ row }">{{ row.device || '—' }}</template>
              </el-table-column>
              <el-table-column label="耗时" width="100">
                <template #default="{ row }">{{ row.inference_ms != null ? row.inference_ms + ' ms' : '—' }}</template>
              </el-table-column>"""
assert old_row in t, "conf column missing"
t = t.replace(old_row, new_row, 1)

# 3) script：分组 computed
old_comp = "const loadedModels = computed(() => models.value.filter((m) => m.loaded))"
new_comp = """const loadedModels = computed(() => models.value.filter((m) => m.loaded))

const FAMILY_LABEL: Record<string, string> = {
  mamba: '自研 Mamba 系列',
  perch: '迁移学习（Perch-MLP）',
  fusion: '融合模型',
}
const modelGroups = computed(() => {
  const order = ['mamba', 'perch', 'fusion']
  const groups: { family: string; label: string; items: ModelInfoItem[] }[] = []
  for (const f of order) {
    const items = models.value.filter((m) => (m.family || 'mamba') === f)
    if (items.length) groups.push({ family: f, label: FAMILY_LABEL[f] ?? f, items })
  }
  return groups
})"""
assert old_comp in t, "loadedModels missing"
t = t.replace(old_comp, new_comp, 1)

# 4) 样式
old_style = ".opt {"
new_style = """.opt-meta { color: #aaa; font-size: 12px; margin-left: 6px; }
.proto-tip { color: #999; font-size: 12px; margin-top: 6px; line-height: 1.6; }
.opt {"""
assert old_style in t
t = t.replace(old_style, new_style, 1)

p.write_text(t, encoding="utf-8")
print("recognize patched")
