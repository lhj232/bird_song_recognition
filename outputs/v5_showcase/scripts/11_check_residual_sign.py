# -*- coding: utf-8 -*-
"""数值核对：LNRF 残差的正负分布与边界行为。"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "web_app"))
import os
os.chdir(ROOT)


def main():
    from backend.services import audio_service as A, model_features as MF
    from backend.services.model_service import model_service

    for m in model_service.models.values():
        m.load()
    p = Path("data_raw/birdclef2024/train_audio/comsan/XC721325.ogg")
    y, sr = A.load_audio(p)
    sm = model_service.models["v5_fa2_lnrf"]
    sm.model.eval()
    xb, _ = MF._prepare_window(sm.model, y, sr, 0.0, 5.0)
    with torch.no_grad():
        X = sm.model.frontend(xb)
        ln = sm.model.lnrf
        R = ln.out(F.gelu(ln.local(ln.normalize(X))))
        C = (ln.beta * R)[0, 0].detach().cpu().numpy()
        Xn = X[0, 0].detach().cpu().numpy()

    print(f"原始残差 β·R: min={C.min():.3f} max={C.max():.3f} mean={C.mean():.3f} "
          f"负值占比={100*(C < 0).mean():.2f}% 负数个数={(C < 0).sum()}/{C.size}")
    print(f"  首帧  min/mean = {C[:, 0].min():.2f} / {C[:, 0].mean():.2f}")
    print(f"  第2帧 min/mean = {C[:, 1].min():.2f} / {C[:, 1].mean():.2f}")
    print(f"  末帧  min/mean = {C[:, -1].min():.2f} / {C[:, -1].mean():.2f}")
    print(f"  中间帧 min/mean = {C[:, 2:-2].min():.3f} / {C[:, 2:-2].mean():.3f}")
    print(f"  mel 边界行(0,1,126,127) mean={C[[0, 1, 126, 127]].mean():.2f} | 中间行 mean={C[2:-2].mean():.2f}")

    fa = MF.extract_fa2(sm.model, y, sr, 0.0, 5.0)
    M = np.asarray(fa["map_residual"])
    print(f"\n池化后显示矩阵: min={M.min():.3f} max={M.max():.3f}")
    print(f"  首列均值={M[:, 0].mean():.2f} 末列均值={M[:, -1].mean():.2f} 中间列均值={M[:, 1:-1].mean():.2f}")
    print(f"  residual_range 记录: {fa['residual_range']}")

    # 时间帧 0 与 500 是否为 STFT 边缘（center=True 的反射填充）
    print(f"\n原始 LogMel 首帧/末帧能量: X[:,0].mean={Xn[:, 0].mean():.2f} | X[:,-1].mean={Xn[:, -1].mean():.2f} "
          f"| 中间={Xn[:, 2:-2].mean():.2f}")


if __name__ == "__main__":
    main()
