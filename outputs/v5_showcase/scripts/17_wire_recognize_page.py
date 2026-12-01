# -*- coding: utf-8 -*-
"""前端补丁：识别页接入共用图表组件 + 模型特征组件支持上传文件。"""
import re
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
SRC = R / "web_app/frontend/src"


def patch(path: Path, old: str, new: str, note: str, regex: bool = False) -> bool:
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new.strip() and new in t:
        print(f"  [SKIP] {path.name}: {note}")
        return True
    if regex:
        t2, n = re.subn(old, new, t, count=1, flags=re.S)
        if n == 0:
            print(f"  [FAIL] {path.name}: {note}")
            return False
    else:
        if old not in t:
            print(f"  [FAIL] {path.name}: {note}")
            return False
        t2 = t.replace(old, new, 1)
    path.write_bytes(t2.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {path.name}: {note}")
    return True


def main():
    api = SRC / "api" / "index.ts"
    print("=== 1. api：新增 audioFeatures（上传文件取特征）===")
    patch(api,
          "  recordFeatures: (id: number, model: string, window = 0) =>\n"
          "    get<any>(URL.recordFeatures(id), { params: { model, window }, timeout: 180_000 }),",
          "  recordFeatures: (id: number, model: string, window = 0) =>\n"
          "    get<any>(URL.recordFeatures(id), { params: { model, window }, timeout: 180_000 }),\n"
          "  /** 直接对上传文件提取模型特征（识别页用，无需历史记录） */\n"
          "  audioFeatures: (file: File, model: string, window = 0) => {\n"
          "    const fd = new FormData()\n"
          "    fd.append('file', file)\n"
          "    fd.append('model', model)\n"
          "    fd.append('window', String(window))\n"
          "    return post<any>('/api/audio/features', fd, { timeout: 180_000 })\n"
          "  },",
          "api.audioFeatures")

    print("=== 2. ModelFeatureCharts：支持 file 上传 ===")
    mf = SRC / "components" / "ModelFeatureCharts.vue"
    patch(mf,
          "const props = defineProps<{ recordId: number }>()",
          "const props = defineProps<{ recordId?: number; file?: File | null }>()",
          "props 增加 file")
    patch(mf,
          "async function load() {\n"
          "  if (!props.recordId) return\n"
          "  loading.value = true\n"
          "  error.value = ''\n"
          "  try {\n"
          "    const r = await api.recordFeatures(props.recordId, model.value, windowIdx.value)",
          "async function load() {\n"
          "  if (!props.recordId && !props.file) return\n"
          "  loading.value = true\n"
          "  error.value = ''\n"
          "  try {\n"
          "    const r = props.file\n"
          "      ? await api.audioFeatures(props.file, model.value, windowIdx.value)\n"
          "      : await api.recordFeatures(props.recordId as number, model.value, windowIdx.value)",
          "load() 区分 file / recordId")
    patch(mf,
          "onMounted(() => {\n"
          "  /* 首次不自动提取：由用户点击按钮触发，避免不必要开销 */\n"
          "})",
          "onMounted(() => {\n"
          "  // 上传文件场景：分析完成后自动提取一次（记录场景仍由用户点击，避免额外开销）\n"
          "  if (props.file) load()\n"
          "})",
          "file 场景自动加载")

    print("=== 3. Recognize.vue：把内联旧图表换成共用组件 ===")
    rv = SRC / "views" / "Recognize.vue"
    replaced = patch(rv,
                     r'            <div class="viz-block">\n'
                     r'              <h4>波形</h4>.*?无法解析 RMS 数据格式" :image-size="50" />\n'
                     r'            </div>\n',
                     '            <AnalysisCharts :analysis="analysis" />\n'
                     '            <ModelFeatureCharts v-if="analysis" :file="file" />\n',
                     "替换三张内联图为 <AnalysisCharts> + <ModelFeatureCharts>",
                     regex=True)
    if replaced:
        patch(rv,
              "import BirdThumb from '@/components/BirdThumb.vue'",
              "import BirdThumb from '@/components/BirdThumb.vue'\n"
              "import AnalysisCharts from '@/components/AnalysisCharts.vue'\n"
              "import ModelFeatureCharts from '@/components/ModelFeatureCharts.vue'",
              "导入两个组件")
        patch(rv,
              '点击左侧「特征分析」查看波形、Log-Mel 频谱与 RMS 能量曲线',
              '点击左侧「特征分析」查看波形、Log-Mel、FFT/STFT 频谱与模型特征',
              "空态提示文案")

    print("=== 4. History.vue：修正 v-else 归属 ===")
    hv = SRC / "views" / "History.vue"
    patch(hv,
          '            <AnalysisCharts v-else-if="analysis" :analysis="analysis" />\n'
          '            <ModelFeatureCharts\n'
          '              v-if="detail"\n'
          '              :key="`${detail.id}-${analysis ? 1 : 0}`"\n'
          '              :record-id="detail.id"\n'
          '            />\n'
          '            <p v-else class="muted small">点击右上角按钮,查看波形、Log-Mel 频谱与 RMS 能量曲线。</p>',
          '            <template v-if="analysis">\n'
          '              <AnalysisCharts :analysis="analysis" />\n'
          '              <ModelFeatureCharts\n'
          '                :key="`${detail.id}-rec`"\n'
          '                :record-id="detail.id"\n'
          '              />\n'
          '            </template>\n'
          '            <p v-else class="muted small">点击右上角按钮,查看波形、Log-Mel、FFT/STFT 频谱与模型特征。</p>',
          "修正条件渲染结构")


if __name__ == "__main__":
    main()
