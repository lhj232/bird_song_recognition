# -*- coding: utf-8 -*-
"""识别页最小改动：单选/多选模式并列，其余布局与样式保持还原后的原样。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\views\Recognize.vue")
t = p.read_text(encoding="utf-8")

old_block = """          <el-form-item label="识别模型">
            <el-select v-model="selectedModel" :disabled="compareAll" :loading="modelsLoading" placeholder="请选择模型" style="width: 100%">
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
            <div class="proto-tip">系统按 5 s 窗口 / 2.5 s 步长滑窗推理；模型介绍中的 BirdCLEF Macro-F1 为离线研究指标，不是实时识别准确率。</div>
          </el-form-item>
          <el-form-item>
            <div class="switch-line">
              <el-switch v-model="compareAll" :disabled="loadedModels.length < 2" />
              <span>多模型对比(同时运行全部已加载模型)</span>
            </div>
          </el-form-item>"""

new_block = """          <el-form-item label="识别模式">
            <el-radio-group v-model="mode">
              <el-radio-button value="single">单模型</el-radio-button>
              <el-radio-button value="multi">多模型（可多选）</el-radio-button>
            </el-radio-group>
          </el-form-item>
          <el-form-item v-if="mode === 'single'" label="识别模型">
            <el-select v-model="selectedModel" :loading="modelsLoading" placeholder="请选择模型" style="width: 100%">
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
            <div class="proto-tip">系统按 5 s 窗口 / 2.5 s 步长滑窗推理；模型介绍中的 BirdCLEF Macro-F1 为离线研究指标，不是实时识别准确率。</div>
          </el-form-item>
          <el-form-item v-else label="选择模型（2–5 个）">
            <el-select v-model="picked" multiple collapse-tags collapse-tags-tooltip :loading="modelsLoading" placeholder="请选择至少两个模型" style="width: 100%">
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
            <div class="proto-tip">勾选 2–5 个模型后点击「开始识别」，将并列运行并对比结果；普通用户的比较结果不保存。</div>
          </el-form-item>"""

assert old_block in t, "settings block not found"
t = t.replace(old_block, new_block, 1)

old_btn = """          <el-button type="primary" size="large" :icon="Microphone" :loading="predicting" :disabled="!file || (!compareAll && !selectedModel)" @click="runAll">
            {{ predicting ? '分析中…' : '开始分析' }}
          </el-button>"""
new_btn = """          <el-button type="primary" size="large" :icon="Microphone" :loading="predicting" :disabled="!file || (mode === 'single' ? !selectedModel : picked.length < 2)" @click="runAll">
            {{ predicting ? '分析中…' : '开始识别' }}
          </el-button>"""
assert old_btn in t, "button not found"
t = t.replace(old_btn, new_btn, 1)

# 脚本：新增 mode / picked
old_state = "const compareAll = ref(false)"
new_state = """const mode = ref<'single' | 'multi'>('single')
const picked = ref<string[]>([])"""
assert old_state in t
t = t.replace(old_state, new_state, 1)

# loadModels：初始化 picked
old_load = """    const def = resp.models.find((m) => m.name === resp.default_model && m.loaded)
    selectedModel.value = def?.name ?? resp.models.find((m) => m.loaded)?.name ?? ''"""
new_load = """    const def = resp.models.find((m) => m.name === resp.default_model && m.loaded)
    selectedModel.value = def?.name ?? resp.models.find((m) => m.loaded)?.name ?? ''
    picked.value = selectedModel.value ? [selectedModel.value] : []"""
assert old_load in t
t = t.replace(old_load, new_load, 1)

# runAll：按模式调用
old_run = """    const res = await api.predict(file.value, selectedModel.value, compareAll.value, isAdmin.value ? deviceCode.value : '')"""
new_run = """    const res = mode.value === 'single'
      ? await api.predict(file.value, selectedModel.value, false, isAdmin.value ? deviceCode.value : '')
      : await api.predict(file.value, '', false, isAdmin.value ? deviceCode.value : '', picked.value.join(','))"""
assert old_run in t
t = t.replace(old_run, new_run, 1)

p.write_text(t, encoding="utf-8")
print("Recognize.vue patched (mode + picked)")
