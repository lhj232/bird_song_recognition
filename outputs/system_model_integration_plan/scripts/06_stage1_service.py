# -*- coding: utf-8 -*-
"""阶段1 服务层加载测试：确认 3 个 Mamba 模型可加载、Perch/Fusion 安全失败、默认模型可用。"""
import sys
import time
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))

from backend.services.model_service import model_service  # noqa: E402

t0 = time.time()
model_service.load_all()
print(f"load_all() 耗时 {time.time()-t0:.1f}s")
print()
info = model_service.get_model_info()
print("default_model:", info.get("default_model"))
print(f"{'name':20s} {'loaded':7s} {'device':7s}  load_error")
for m in info["models"]:
    err = (m.get("load_error") or "")[:60]
    print(f"{m['name']:20s} {str(m['loaded']):7s} {str(m.get('device')):7s}  {err}")

print("\n-- 默认模型可用性 --")
d = info["default_model"]
print("  is_loaded(default):", model_service.is_loaded(d))
print("  models.get(default) is not None:", model_service.models.get(d) is not None)
