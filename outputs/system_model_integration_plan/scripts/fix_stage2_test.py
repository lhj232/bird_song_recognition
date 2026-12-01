# -*- coding: utf-8 -*-
"""修正测试脚本的窗口数断言：按实际音频时长计算期望窗口数。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\scripts\stage2_tests.py")
t = p.read_text(encoding="utf-8")

old = '''    rec("T2_single_inference", t2)
    for k, v in t2.items():
        assert v["num_windows"] == 23, f"{k} 窗口数异常 {v['num_windows']}"
        assert v["probs_len"] == 182 and abs(v["probs_sum"] - 1.0) < 0.01, f"{k} 概率异常"'''
new = '''    rec("T2_single_inference", t2)
    import soundfile as _sf
    _info = _sf.info(str(AUDIO))
    _win, _hop = 160000, 80000
    if _info.frames <= _win:
        _exp = 1
    else:
        _starts = list(range(0, _info.frames - _win + 1, _hop))
        if _starts[-1] != _info.frames - _win:
            _starts.append(_info.frames - _win)
        _exp = len(_starts)
    for k, v in t2.items():
        assert v["num_windows"] == _exp, f"{k} 窗口数异常 {v['num_windows']} != {_exp}"
        assert v["probs_len"] == 182 and abs(v["probs_sum"] - 1.0) < 0.01, f"{k} 概率异常"'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("patched window assertion; expected computed from audio length")
