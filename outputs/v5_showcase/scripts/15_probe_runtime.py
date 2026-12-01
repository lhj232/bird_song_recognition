# -*- coding: utf-8 -*-
"""探测：vite dev 提供的前端模块 + 后端分析接口，判断哪一侧仍是旧代码。"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird")
OGG = ROOT / "data_raw/birdclef2024/train_audio/comsan/XC721325.ogg"


def get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "probe"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def post_file(url, path: Path, timeout=180):
    boundary = "----probe" + str(id(path))
    body = b""
    body += f"--{boundary}\r\n".encode()
    body += f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'.encode()
    body += b"Content-Type: audio/ogg\r\n\r\n"
    body += path.read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def main():
    print("=== A. 前端模块（vite dev）===")
    for host in ("localhost", "127.0.0.1"):
        url = f"http://{host}:5173/src/components/AnalysisCharts.vue"
        try:
            st, txt = get(url)
            print(f"  {url} -> HTTP {st}, 长度 {len(txt)}")
            for k in ("FFT 频谱", "STFT 频谱图", "fftEl", "heatOption"):
                print(f"    含 {k!r}: {k in txt}")
            break
        except Exception as e:
            print(f"  {url} 失败: {type(e).__name__}: {str(e)[:80]}")

    print("\n=== B. 后端 /api/audio/analyze ===")
    try:
        st, txt = post_file("http://127.0.0.1:8000/api/audio/analyze", OGG)
        d = json.loads(txt)
        print(f"  HTTP {st} | 顶层字段: {sorted(d.keys())}")
        print(f"  fft : {'有' if 'fft' in d else '**无（旧代码）**'}"
              + (f" n_fft={d['fft']['n_fft']} bins={len(d['fft']['freqs'])}" if "fft" in d else ""))
        print(f"  stft: {'有' if 'stft' in d else '**无（旧代码）**'}"
              + (f" {len(d['stft']['db'])}x{len(d['stft']['db'][0])}" if "stft" in d else ""))
        print(f"  mel_params: {d.get('mel_params')}")
        print(f"  logmel: {len(d['logmel'])}x{len(d['logmel'][0])}")
    except Exception as e:
        print(f"  失败: {type(e).__name__}: {str(e)[:160]}")


if __name__ == "__main__":
    main()
