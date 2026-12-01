# -*- coding: utf-8 -*-
"""ONNX Runtime 会话缓存：同一路径只创建一次，线程安全。"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

_CACHE: dict[str, tuple[Any, str]] = {}
_LOCK = threading.Lock()
_CREATE_COUNT: dict[str, int] = {}


def get_session(onnx_path: str | Path) -> tuple[Any, str]:
    """返回 (InferenceSession, input_name)；重复调用复用同一实例。"""
    key = str(Path(onnx_path).resolve())
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(key, sess_options=so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        _CACHE[key] = (sess, iname)
        _CREATE_COUNT[key] = _CREATE_COUNT.get(key, 0) + 1
        return _CACHE[key]


def session_create_count(onnx_path: str | Path | None = None) -> int:
    """测试用：查询会话创建次数（None 表示全部合计）。"""
    if onnx_path is None:
        return sum(_CREATE_COUNT.values())
    return _CREATE_COUNT.get(str(Path(onnx_path).resolve()), 0)


def cache_size() -> int:
    return len(_CACHE)
