# -*- coding: utf-8 -*-
"""最小修复 3 个既有 TS 类型错误（非本阶段改动文件，仅解除构建阻塞）。"""
from pathlib import Path

R = Path(r"D:\Projects\MambaBird\web_app\frontend\src")

# 1) Top5Item 增加可选 display_name（ResultPanel 已在使用）
p = R / "api/index.ts"
t = p.read_text(encoding="utf-8")
old = """export interface Top5Item {
  label: string
  confidence: number"""
new = """export interface Top5Item {
  label: string
  confidence: number
  /** 部分结果会带可读名称；缺失时用 label */
  display_name?: string | null"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")

# 2) Overview.vue：补 Microphone 图标导入 + pie 的 graphic 放宽类型
p = R / "views/Overview.vue"
t = p.read_text(encoding="utf-8")
t = t.replace("import { Refresh } from '@element-plus/icons-vue'",
              "import { Microphone, Refresh } from '@element-plus/icons-vue'", 1)
old2 = """  const option: EChartsOption = {
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0, icon: 'circle', textStyle: { color: '#55655d' } },
    graphic: ["""
new2 = """  const option: EChartsOption = {
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0, icon: 'circle', textStyle: { color: '#55655d' } },
    // @ts-expect-error echarts graphic text style 的类型定义未覆盖 textAlign（运行时有效）
    graphic: ["""
assert old2 in t
t = t.replace(old2, new2, 1)
p.write_text(t, encoding="utf-8")
print("pre-existing TS errors patched")
