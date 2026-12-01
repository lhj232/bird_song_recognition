# -*- coding: utf-8 -*-
"""为截图增加可编程的初始状态（视图/折叠/模型），并加入免登录预览页。"""
from pathlib import Path

SRC = Path(r"D:\Projects\MambaBird\web_app\frontend\src")


def patch(path: Path, old: str, new: str, note: str) -> bool:
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {path.name}: {note}")
        return True
    if old not in t:
        print(f"  [FAIL] {path.name}: {note}")
        return False
    path.write_bytes(t.replace(old, new, 1).replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {path.name}: {note}")
    return True


def main():
    # SpectrumViewer: 初始视图
    patch(SRC / "components" / "SpectrumViewer.vue",
          "const props = defineProps<{\n  analysis: any\n  window?: { start: number; end: number } | null\n}>()",
          "const props = defineProps<{\n  analysis: any\n  window?: { start: number; end: number } | null\n  initialView?: 'stft' | 'logmel'\n}>()",
          "props.initialView")
    patch(SRC / "components" / "SpectrumViewer.vue",
          "const view = ref<'stft' | 'logmel'>('stft')",
          "const view = ref<'stft' | 'logmel'>(props.initialView === 'logmel' ? 'logmel' : 'stft')",
          "按 props 初始化视图")

    # AcousticsPanel: 默认展开
    patch(SRC / "components" / "AcousticsPanel.vue",
          "const props = defineProps<{ analysis: any }>()\nconst open = ref<string[]>([])",
          "const props = defineProps<{ analysis: any; defaultOpen?: boolean }>()\nconst open = ref<string[]>(props.defaultOpen ? ['ac'] : [])",
          "props.defaultOpen")

    # AdvancedDiagnostics: 默认展开 + 初始模型
    patch(SRC / "components" / "AdvancedDiagnostics.vue",
          "const props = defineProps<{ recordId?: number; file?: File | null }>()\nconst open = ref<string[]>([])\nconst model = ref('v5_fa2_lnrf')",
          "const props = defineProps<{ recordId?: number; file?: File | null; defaultOpen?: boolean; initialModel?: string }>()\n"
          "const open = ref<string[]>(props.defaultOpen ? ['adv'] : [])\n"
          "const model = ref(props.initialModel === 'v5_m0_specaug' ? 'v5_m0_specaug' : 'v5_fa2_lnrf')",
          "props.defaultOpen/initialModel")
    patch(SRC / "components" / "AdvancedDiagnostics.vue",
          "watch(open, (v) => { if (v.includes('adv') && !data.value && !loading.value) load() })",
          "watch(open, (v) => { if (v.includes('adv') && !data.value && !loading.value) load() }, { immediate: true })",
          "默认展开时立即加载")

    # AnalysisCharts: 透传初始状态
    patch(SRC / "components" / "AnalysisCharts.vue",
          '    <SpectrumViewer :analysis="analysis" :window="sel" />\n'
          '    <AcousticsPanel :analysis="analysis" />\n'
          '    <AdvancedDiagnostics :record-id="recordId" :file="file" />',
          '    <SpectrumViewer :analysis="analysis" :window="sel" :initial-view="initialView" />\n'
          '    <AcousticsPanel :analysis="analysis" :default-open="openAcoustics" />\n'
          '    <AdvancedDiagnostics\n'
          '      :record-id="recordId"\n'
          '      :file="file"\n'
          '      :default-open="openDiagnostics"\n'
          '      :initial-model="diagModel"\n'
          '    />',
          "透传初始状态")
    patch(SRC / "components" / "AnalysisCharts.vue",
          "defineProps<{\n  analysis: any\n  results?: any[]\n  file?: File | null\n  recordId?: number\n}>()",
          "defineProps<{\n  analysis: any\n  results?: any[]\n  file?: File | null\n  recordId?: number\n  initialView?: 'stft' | 'logmel'\n  openAcoustics?: boolean\n  openDiagnostics?: boolean\n  diagModel?: string\n}>()",
          "props 扩展")


if __name__ == "__main__":
    main()
