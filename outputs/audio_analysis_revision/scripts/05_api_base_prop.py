# -*- coding: utf-8 -*-
"""让高级诊断支持自定义 API 基址（预览页用），并修正空窗口时的下拉显示。"""
from pathlib import Path

C = Path(r"D:\Projects\MambaBird\web_app\frontend\src\components")


def patch(path: Path, old: str, new: str, note: str) -> None:
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {path.name}: {note}")
        return
    if old not in t:
        print(f"  [FAIL] {path.name}: {note}")
        return
    path.write_bytes(t.replace(old, new, 1).replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {path.name}: {note}")


def main():
    adv = C / "AdvancedDiagnostics.vue"
    patch(adv,
          "const props = defineProps<{ recordId?: number; file?: File | null; defaultOpen?: boolean; initialModel?: string }>()",
          "const props = defineProps<{\n"
          "  recordId?: number\n"
          "  file?: File | null\n"
          "  defaultOpen?: boolean\n"
          "  initialModel?: string\n"
          "  apiBase?: string\n"
          "}>()",
          "props.apiBase")
    patch(adv,
          "    const r = props.file\n"
          "      ? await api.audioFeatures(props.file, model.value, winIdx.value)\n"
          "      : await api.recordFeatures(props.recordId as number, model.value, winIdx.value)",
          "    let r: any\n"
          "    if (props.file && props.apiBase) {\n"
          "      const fd = new FormData()\n"
          "      fd.append('file', props.file)\n"
          "      fd.append('model', model.value)\n"
          "      fd.append('window', String(winIdx.value))\n"
          "      const resp = await fetch(props.apiBase + '/api/audio/features', { method: 'POST', body: fd })\n"
          "      if (!resp.ok) throw new Error('HTTP ' + resp.status)\n"
          "      r = await resp.json()\n"
          "    } else if (props.file) {\n"
          "      r = await api.audioFeatures(props.file, model.value, winIdx.value)\n"
          "    } else {\n"
          "      r = await api.recordFeatures(props.recordId as number, model.value, winIdx.value)\n"
          "    }",
          "load 支持 apiBase")
    patch(adv,
          '<el-select v-model="model" size="small" style="width: 180px" @change="load">',
          '<el-select v-model="model" size="small" style="width: 180px" @change="reload">',
          "模型切换走 reload")
    patch(adv,
          '<el-select v-model="winIdx" size="small" style="width: 150px" :disabled="windows.length <= 1" @change="load">',
          '<el-select v-model="winIdx" size="small" style="width: 150px" :disabled="windows.length <= 1"'
          ' placeholder="默认窗口" @change="reload">',
          "窗口切换走 reload")
    patch(adv,
          "watch(open, (v) => { if (v.includes('adv') && !data.value && !loading.value) load() }, { immediate: true })",
          "function reload() {\n"
          "  data.value = null\n"
          "  load()\n"
          "}\n"
          "watch(open, (v) => { if (v.includes('adv') && !data.value && !loading.value) load() }, { immediate: true })",
          "新增 reload()")

    ac = C / "AnalysisCharts.vue"
    patch(ac,
          '    <AdvancedDiagnostics\n'
          '      :record-id="recordId"\n'
          '      :file="file"\n'
          '      :default-open="openDiagnostics"\n'
          '      :initial-model="diagModel"\n'
          '    />',
          '    <AdvancedDiagnostics\n'
          '      :record-id="recordId"\n'
          '      :file="file"\n'
          '      :default-open="openDiagnostics"\n'
          '      :initial-model="diagModel"\n'
          '      :api-base="apiBase"\n'
          '    />',
          "透传 apiBase")
    patch(ac,
          "  diagModel?: string\n}>()",
          "  diagModel?: string\n  apiBase?: string\n}>()",
          "props.apiBase")

    pv = Path(r"D:\Projects\MambaBird\web_app\frontend\src\views\AnalysisPreview.vue")
    patch(pv,
          '      :diag-model="diagModel"',
          '      :diag-model="diagModel"\n      :api-base="apiBase"',
          "预览页传 apiBase")


if __name__ == "__main__":
    main()
