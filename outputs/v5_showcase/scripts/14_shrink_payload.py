# -*- coding: utf-8 -*-
"""压缩分析返回体体积：降低矩阵尺寸 + 数值取整（不影响图形外观）。"""
from pathlib import Path

AS = Path(r"D:\Projects\MambaBird\web_app\backend\services\audio_spectra.py")


def patch(old: str, new: str, note: str) -> None:
    t = AS.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {note}")
        return
    if old not in t:
        print(f"  [FAIL] {note}: 锚点未找到")
        return
    t = t.replace(old, new, 1)
    AS.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {note}")


def main():
    patch("MAX_MEL_COLS = 1200", "MAX_MEL_COLS = 800", "MAX_MEL_COLS 1200→800")
    patch("MAX_STFT_COLS = 900", "MAX_STFT_COLS = 500", "MAX_STFT_COLS 900→500")
    patch("MAX_STFT_ROWS = 257", "MAX_STFT_ROWS = 129", "MAX_STFT_ROWS 257→129")
    # Log-Mel：2 位小数
    patch('        "db": pooled.tolist(), "row_stride": int(rs), "col_stride": int(cs),\n'
          '        "n_rows": int(db.shape[0]), "n_cols": int(db.shape[1]),',
          '        "db": np.round(pooled, 2).tolist(), "row_stride": int(rs), "col_stride": int(cs),\n'
          '        "n_rows": int(db.shape[0]), "n_cols": int(db.shape[1]),',
          "Log-Mel 取 2 位小数")
    # STFT：1 位小数
    patch('        "db": pooled.tolist(), "row_stride": int(rs), "col_stride": int(cs),',
          '        "db": np.round(pooled, 1).tolist(), "row_stride": int(rs), "col_stride": int(cs),',
          "STFT 取 1 位小数")
    # FFT：频率 1 位、幅度 3 位
    patch('        "freqs": freqs.astype(float).tolist(),\n'
          '        "mag_lin": (mag / peak).astype(float).tolist(),\n'
          '        "mag_db": mag_db.astype(float).tolist(),',
          '        "freqs": np.round(freqs.astype(float), 1).tolist(),\n'
          '        "mag_lin": np.round((mag / peak).astype(float), 4).tolist(),\n'
          '        "mag_db": np.round(mag_db.astype(float), 2).tolist(),',
          "FFT 取整")
    # RMS / 波形
    patch("    return rms.astype(float).tolist(), t.astype(float).tolist()",
          "    return np.round(rms.astype(float), 5).tolist(), np.round(t.astype(float), 3).tolist()",
          "RMS 取整")


if __name__ == "__main__":
    main()
