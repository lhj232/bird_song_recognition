# -*- coding: utf-8 -*-
"""简化分析图表区的说明文字（去掉参数细节与术语堆叠）。"""
import re
from pathlib import Path

P = Path(r"D:\Projects\MambaBird\web_app\frontend\src\components\AnalysisCharts.vue")
t = P.read_bytes().decode("utf-8").replace("\r\n", "\n")


def rep(old: str, new: str, note: str) -> None:
    global t
    if old not in t:
        print(f"  [FAIL] {note}")
        return
    if new in t:
        print(f"  [SKIP] {note}")
        return
    t = t.replace(old, new, 1)
    print(f"  [OK]   {note}")


# 标题旁的小字
rep('<span class="viz-hint">模型输入特征 · mel 频带轴 · dBFS</span>',
    '<span class="viz-hint">模型输入特征</span>', "Log-Mel 副标题")
rep('<span class="viz-hint">线性频率轴 · Hann 窗 · 单边谱</span>',
    '<span class="viz-hint">整段平均</span>', "FFT 副标题")
rep('<span class="viz-hint">线性频率轴 · 与模型同一 hop</span>',
    '<span class="viz-hint">时间 × 频率</span>', "STFT 副标题")

# Log-Mel 说明
t2, n = re.subn(r"    melInfo\.value =\n(?:.*\n)*?      ` ｜ 色标：峰值 0 ~ −80 dB（dBFS，与模型输入同源）`",
                '    melInfo.value = `${p.sample_rate ?? 32000} Hz · 0–${((p.fmax ?? 16000) / 1000).toFixed(0)} kHz`\n'
                '      + ` · ${mel.length} 个频带 · 色标：越亮越强`',
                t, count=1)
if n:
    t = t2
    print("  [OK]   Log-Mel 说明简化")
else:
    print("  [FAIL] Log-Mel 说明简化")

# FFT 说明
t2, n = re.subn(r"    fftInfo\.value =\n(?:.*\n)*?      ` ｜ 0–\$\{\(Number\(f\.nyquist_hz\) / 1000\)\.toFixed\(0\)\} kHz（单边谱）｜ \$\{String\(f\.normalization \?\? ''\)\}`",
                '    fftInfo.value = `0–${(Number(f.nyquist_hz) / 1000).toFixed(0)} kHz · 频率分辨率 ${Number(f.resolution_hz).toFixed(0)} Hz`',
                t, count=1)
if n:
    t = t2
    print("  [OK]   FFT 说明简化")
else:
    print("  [FAIL] FFT 说明简化")

# STFT 说明
t2, n = re.subn(r"    stftInfo\.value =\n(?:.*\n)*?      ` ｜ \$\{cols\} 帧 × \$\{rows\} 频点 ｜ 色标：相对峰值 0 ~ −80 dB`",
                '    stftInfo.value = `0–16 kHz · 越亮越强`',
                t, count=1)
if n:
    t = t2
    print("  [OK]   STFT 说明简化")
else:
    print("  [FAIL] STFT 说明简化")

P.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
print("  saved")
