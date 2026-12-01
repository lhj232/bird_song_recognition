# -*- coding: utf-8 -*-
"""接线：识别页/历史页改为传入逐窗口结果；api 增加 audioWindows。"""
from pathlib import Path

SRC = Path(r"D:\Projects\MambaBird\web_app\frontend\src")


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
    rv = SRC / "views" / "Recognize.vue"
    patch(rv,
          '            <AnalysisCharts :analysis="analysis" />\n'
          '            <ModelFeatureCharts v-if="analysis" :file="file" />',
          '            <AnalysisCharts :analysis="analysis" :results="result?.results" :file="file" />',
          "传入逐窗口结果")

    hv = SRC / "views" / "History.vue"
    patch(hv,
          '            <template v-if="analysis">\n'
          '              <AnalysisCharts :analysis="analysis" />\n'
          '              <ModelFeatureCharts\n'
          '                :key="`${detail.id}-rec`"\n'
          '                :record-id="detail.id"\n'
          '              />\n'
          '            </template>',
          '            <template v-if="analysis">\n'
          '              <AnalysisCharts\n'
          '                :analysis="analysis"\n'
          '                :results="detail.results"\n'
          '                :record-id="detail.id"\n'
          '              />\n'
          '            </template>',
          "传入已保存的逐窗口结果")

    api = SRC / "api" / "index.ts"
    patch(api,
          "  audioFeatures: (file: File, model: string, window = 0) => {",
          "  /** 逐窗口识别（两个模型，含各自耗时），用于分析页时间轴 */\n"
          "  audioWindows: (file: File, models = 'v5_fa2_lnrf,v5_m0_specaug') => {\n"
          "    const fd = new FormData()\n"
          "    fd.append('file', file)\n"
          "    fd.append('models', models)\n"
          "    return post<any>('/api/audio/windows', fd, { timeout: 180_000 })\n"
          "  },\n"
          "  audioFeatures: (file: File, model: string, window = 0) => {",
          "api.audioWindows")


if __name__ == "__main__":
    main()
