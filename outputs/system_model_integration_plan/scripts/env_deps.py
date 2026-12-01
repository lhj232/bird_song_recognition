# -*- coding: utf-8 -*-
"""核查 onnxruntime 的依赖在 mamba 环境中的可用性（只读）。"""
import json
import subprocess
from pathlib import Path

MAMBA = Path(r"D:\python_soft\miniconda\envs\mamba\python.exe")
PERCH = Path(r"D:\Projects\MambaBird\outputs\v6_perch_fusion\env\Scripts\python.exe")


def dist(py, name):
    code = (
        "import json,importlib.metadata as md\n"
        f"try:\n d=md.distribution({name!r})\n"
        " print(json.dumps({'name':d.metadata['Name'],'version':d.version,'location':str(d._path)}))\n"
        "except Exception as e:\n print(json.dumps({'error':type(e).__name__}))\n"
    )
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": r.stderr[-200:]}


def main():
    out = {}
    for py_name, py in (("mamba", MAMBA), ("perch_env", PERCH)):
        out[py_name] = {name: dist(py, name) for name in
                        ("coloredlogs", "flatbuffers", "packaging", "sympy", "onnxruntime", "pip")}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\env_deps.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
