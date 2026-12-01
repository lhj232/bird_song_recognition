# -*- coding: utf-8 -*-
"""补丁 v2：插入 api.recordFeatures 方法（修正缩进），并把新组件统一为 CRLF。"""
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird\web_app\frontend\src")


def to_crlf(p: Path) -> None:
    b = p.read_bytes()
    t = b.decode("utf-8").replace("\r\n", "\n")
    p.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [CRLF] {p.name}")


def main():
    api = ROOT / "api" / "index.ts"
    text = api.read_bytes().decode("utf-8").replace("\r\n", "\n")
    anchor = ("  recordAnalysis: (id: number) =>\n"
              "    get<AudioAnalyzeResponse>(URL.recordAnalysis(id), { timeout: 300_000 }),\n")
    add = ("  /** 提取 V5 模型中间特征（M0: Mamba 时序特征；FA2: LNRF 响应/残差/增强后） */\n"
           "  recordFeatures: (id: number, model: string, window = 0) =>\n"
           "    get<any>(URL.recordFeatures(id), { params: { model, window }, timeout: 180_000 }),\n")
    if "recordFeatures: (id: number, model" in text:
        print("  [SKIP] api.recordFeatures 已存在")
    elif anchor in text:
        text = text.replace(anchor, anchor + add, 1)
        api.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        print("  [OK]   api.recordFeatures 已插入")
    else:
        raise SystemExit("  [FAIL] 仍未找到锚点")

    for name in ("components/AnalysisCharts.vue", "components/ModelFeatureCharts.vue"):
        to_crlf(ROOT / name)


if __name__ == "__main__":
    main()
