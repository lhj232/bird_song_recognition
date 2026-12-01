# -*- coding: utf-8 -*-
"""修正测试脚本的懒加载断言。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\scripts\stage2_tests.py")
t = p.read_text(encoding="utf-8")
t = t.replace('    assert after["same_head"]', '    assert before["head_id"] == after["head_id"]')
p.write_text(t, encoding="utf-8")
print("patched lazy assertion")
