# -*- coding: utf-8 -*-
"""只读环境核查：mamba vs perch env 的 Python/onnxruntime/numpy/protobuf 及相关依赖。"""
import json
import subprocess
import sys
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
MAMBA = Path(r"D:\python_soft\miniconda\envs\mamba\python.exe")
PERCH = R / "outputs/v6_perch_fusion/env/Scripts/python.exe"

PROBE = r"""
import json, sys
out = {"python": sys.version.split()[0], "executable": sys.executable}
for mod in ("onnxruntime", "numpy", "google.protobuf", "torch", "torchaudio", "mamba_ssm",
            "fastapi", "uvicorn", "sqlalchemy", "pydantic", "soundfile", "librosa", "scipy"):
    try:
        m = __import__(mod, fromlist=["__version__"])
        out[mod] = getattr(m, "__version__", getattr(m, "VERSION", "?"))
    except Exception as e:
        out[mod] = f"MISSING ({type(e).__name__})"
try:
    import torch
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["torch_cuda"] = torch.version.cuda
except Exception:
    pass
print(json.dumps(out))
"""


def probe(py: Path):
    r = subprocess.run([str(py), "-c", PROBE], capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {"error": r.stderr[-500:]}
    return json.loads(r.stdout)


def dist_meta(py: Path, name: str):
    code = (
        "import json,importlib.metadata as md\n"
        f"try:\n d=md.distribution({name!r})\n"
        " print(json.dumps({'name':d.metadata['Name'],'version':d.version,"
        "'location':str(d._path),'requires':d.requires or []}))\n"
        "except Exception as e:\n print(json.dumps({'error':type(e).__name__+': '+str(e)}))\n"
    )
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": r.stderr[-300:]}


def main():
    res = {"mamba": probe(MAMBA), "perch_env": probe(PERCH)}
    res["mamba_ort_meta"] = dist_meta(MAMBA, "onnxruntime")
    res["perch_ort_meta"] = dist_meta(PERCH, "onnxruntime")
    res["mamba_protobuf_meta"] = dist_meta(MAMBA, "protobuf")
    res["perch_protobuf_meta"] = dist_meta(PERCH, "protobuf")
    res["mamba_numpy_meta"] = dist_meta(MAMBA, "numpy")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (R / "outputs/system_model_integration_plan/env_audit.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
