# -*- coding: utf-8 -*-
"""字节级补丁：api/index.ts 增加 recordFeatures；History.vue 接入 ModelFeatureCharts。"""
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird\web_app\frontend\src")


def patch(path: Path, old: str, new: str, note: str) -> bool:
    raw = path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if old not in text:
        print(f"  [FAIL] {path.name}: 未找到锚点 ({note})")
        return False
    if new.strip() and new in text:
        print(f"  [SKIP] {path.name}: 已存在 ({note})")
        return True
    text = text.replace(old, new, 1)
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {path.name}: {note}")
    return True


def main():
    api = ROOT / "api" / "index.ts"
    # 1) URL 表
    patch(api,
          "  recordAnalysis: (id: number) => `/api/recognition/${id}/analysis`,",
          "  recordAnalysis: (id: number) => `/api/recognition/${id}/analysis`,\n"
          "  recordFeatures: (id: number) => `/api/recognition/${id}/features`,",
          "URL.recordFeatures")
    # 2) 方法
    patch(api,
          "    recordAnalysis: (id: number) =>\n"
          "      get<AudioAnalyzeResponse>(URL.recordAnalysis(id), { timeout: 300_000 }),",
          "    recordAnalysis: (id: number) =>\n"
          "      get<AudioAnalyzeResponse>(URL.recordAnalysis(id), { timeout: 300_000 }),\n"
          "    /** 提取 V5 模型中间特征（M0: Mamba 时序特征；FA2: LNRF 响应/残差/增强后） */\n"
          "    recordFeatures: (id: number, model: string, window = 0) =>\n"
          "      get<any>(URL.recordFeatures(id), { params: { model, window }, timeout: 180_000 }),",
          "api.recordFeatures")
    # 3) 类型补充
    patch(api,
          "  logmel_freq_bins: number\n  logmel_time_frames: number\n  [key: string]: any\n}",
          "  logmel_freq_bins: number\n  logmel_time_frames: number\n"
          "  // ---- 新增（频谱增强） ----\n"
          "  mel_params?: Record<string, number>\n"
          "  mel_params_source?: string\n"
          "  logmel_db_note?: string\n"
          "  rms_time?: number[]\n"
          "  fft?: any\n"
          "  stft?: any\n"
          "  [key: string]: any\n}",
          "AudioAnalyzeResponse 类型扩展")

    hist = ROOT / "views" / "History.vue"
    # 4) 模板接入
    patch(hist,
          '            <AnalysisCharts v-else-if="analysis" :analysis="analysis" />',
          '            <AnalysisCharts v-else-if="analysis" :analysis="analysis" />\n'
          '            <ModelFeatureCharts\n'
          '              v-if="detail"\n'
          '              :key="`${detail.id}-${analysis ? 1 : 0}`"\n'
          '              :record-id="detail.id"\n'
          '            />',
          "History 模板接入 ModelFeatureCharts")
    # 5) import
    patch(hist,
          "import AnalysisCharts from '@/components/AnalysisCharts.vue'",
          "import AnalysisCharts from '@/components/AnalysisCharts.vue'\n"
          "import ModelFeatureCharts from '@/components/ModelFeatureCharts.vue'",
          "History import")


if __name__ == "__main__":
    main()
