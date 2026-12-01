# -*- coding: utf-8 -*-
"""修复：统一服务端重采样为 scipy resample_poly（与 V5/V6/V7 实验协议一致）。"""
import hashlib
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
BK = R / "outputs" / "final_research" / "backups_acceptance"
BK.mkdir(parents=True, exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch(path: Path, old: str, new: str):
    t = path.read_text(encoding="utf-8")
    assert old in t, f"pattern missing in {path}"
    (BK / path.name).write_bytes(path.read_bytes())
    path.write_text(t.replace(old, new, 1), encoding="utf-8")
    print(f"  patched {path.name}; backup sha {sha(BK / path.name)[:16]}")


def main():
    # 1) adapters/audio.py
    p = R / "web_app/backend/services/adapters/audio.py"
    old1 = """    wav = np.asarray(wav, dtype=np.float32)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.asarray(wav, dtype=np.float32), int(sr)"""
    new1 = """    wav = np.asarray(wav, dtype=np.float32)
    if sr != target_sr:
        # 与 V5/V6/V7 实验协议一致：polyphase 重采样（非 librosa/soxr）
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32), int(sr)"""
    patch(p, old1, new1)
    # 去掉不再使用的 librosa 导入（保留也无害，但避免 lint）
    t = p.read_text(encoding="utf-8").replace("    import librosa\n", "")
    p.write_text(t, encoding="utf-8")

    # 2) model_service.py（legacy / topology 路径）
    p = R / "web_app/backend/services/model_service.py"
    old2 = """        if sr != self.sample_rate:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sample_rate)"""
    new2 = """        if sr != self.sample_rate:
            # 与实验协议一致：polyphase
            from math import gcd

            from scipy.signal import resample_poly

            _g = gcd(int(sr), int(self.sample_rate))
            wav = resample_poly(wav, int(self.sample_rate) // _g, int(sr) // _g).astype(np.float32)"""
    patch(p, old2, new2)

    (BK / "manifest.json").write_text(
        "\n".join(f"{sha(x)}  {x.name}" for x in sorted(BK.glob("*.py"))) + "\n", encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
