# -*- coding: utf-8 -*-
"""
backend/routers/audio_formats.py

【新增文件，不修改任何既有代码】

问题：前端 accept 与提示里写了支持 ogg（`Recognize.vue` 的 accept 含 .ogg，
提示文字为"支持 wav / mp3 / flac / ogg / m4a 等常见音频格式"），但后端
`backend/config.py` 的 `ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".flac"}` 不含 .ogg，
于是上传 .ogg 会在 `recognition._check_upload()` 直接 400：
    {"detail": "不支持的音频格式 .ogg,支持: .flac, .mp3, .wav"}

本模块在**导入时**修正这一点（`backend/main.py` 的 `_register_routers()` 会用
`pkgutil.iter_modules` 自动导入 `backend/routers/` 下的模块，因此无需改动任何现有文件）：

  1. **原地扩充** `backend.config.ALLOWED_AUDIO_EXT`（同一个 set 对象就地 update），
     这样无论 recognition 模块在本模块之前还是之后导入，它拿到的都是同一个已扩充的 set。
  2. 同步 `backend.config.SUPPORTED_FORMATS`（用于 /api/system/info 的展示列表）。
  3. 防御性修补：若某个已导入模块把旧 set 复制到了自己的全局（不是同一对象），也一并替换。
  4. 包装 `audio_service.load_audio`：对"前端 accept 允许、但本机 libsndfile 解不了"的
     容器（m4a / aac / opus）给出**可操作的 400 提示**，而不是抛出难懂的 500。

只启用**实测能解码**的容器：本机 libsndfile 1.2.0 支持 OGG(Vorbis) / MP3 / FLAC / WAV
（见下方 `_probe_codecs()` 的运行时结果），不支持 M4A/AAC/OPUS，因此后者继续保持拒绝，
但错误信息明确说明原因与替代方案。

回滚：删除本文件即可恢复原行为（不涉及任何既有文件的改动）。
或临时禁用：设置环境变量 ``MAMBABIRD_DISABLE_AUDIO_FORMAT_PATCH=1``。
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 前端 accept 中出现、且本机 libsndfile 实测可解码 → 允许上传
OGG_EXTS: tuple[str, ...] = (".ogg", ".oga")

# 前端 accept 中出现、但本机 libsndfile 不支持 → 保持拒绝，但给出明确提示
UNDECODABLE_EXTS: tuple[str, ...] = (".m4a", ".aac", ".opus", ".webm", ".wma")

_APPLIED = False
_PATCH_MARK = "_mambabird_audio_formats_patched"


def _probe_codecs() -> dict[str, Any]:
    """运行时探测 libsndfile 能力，避免"声明支持但实际解不了"。"""
    try:
        import soundfile as sf

        fmts = sf.available_formats()
        return {
            "libsndfile": sf.__libsndfile_version__,
            "ogg": "OGG" in fmts,
            "mp3": "MP3" in fmts,
            "flac": "FLAC" in fmts,
            "wav": "WAV" in fmts,
            "m4a": "M4A" in fmts,
            "aac": "AAC" in fmts,
            "opus": "OPUS" in fmts,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("[audio_formats] 编解码能力探测失败: %s", exc)
        return {"error": f"{type(exc).__name__}: {exc}"}


def _install_loader_fallback() -> None:
    """包装 audio_service.load_audio：解码失败时给出可操作提示（仍抛 AudioError → 400）。"""
    try:
        from backend.services import audio_service
    except Exception:  # noqa: BLE001
        return

    original = getattr(audio_service, "load_audio", None)
    if original is None or getattr(original, _PATCH_MARK, False):
        return

    AudioError = getattr(audio_service, "AudioError", RuntimeError)

    def load_audio_with_hint(path: Path):
        try:
            return original(path)
        except Exception as exc:  # noqa: BLE001
            suffix = Path(str(path)).suffix.lower()
            if suffix in UNDECODABLE_EXTS:
                raise AudioError(
                    f"当前运行环境无法解码 {suffix} 格式（libsndfile 不支持该容器）。"
                    f"请先转换为 wav / mp3 / flac / ogg 后再上传。"
                ) from exc
            if suffix in OGG_EXTS:
                raise AudioError(
                    f"OGG 文件解析失败（可能是 Opus 编码而非 Vorbis，或文件损坏）: {exc}"
                ) from exc
            raise

    setattr(load_audio_with_hint, _PATCH_MARK, True)
    audio_service.load_audio = load_audio_with_hint
    logger.info("[audio_formats] 已为 load_audio 增加格式相关错误提示")


def apply_patch() -> bool:
    """执行修补（幂等）。返回是否发生了变更。"""
    global _APPLIED
    if _APPLIED:
        return False
    if os.getenv("MAMBABIRD_DISABLE_AUDIO_FORMAT_PATCH", "").strip() in ("1", "true", "True"):
        logger.info("[audio_formats] 已通过环境变量禁用；保持原有格式白名单")
        _APPLIED = True
        return False

    try:
        from backend import config as cfg
    except Exception as exc:  # noqa: BLE001
        logger.warning("[audio_formats] 无法导入 backend.config: %s", exc)
        return False

    probe = _probe_codecs()
    add_exts: set[str] = set()
    if probe.get("ogg"):
        add_exts.update(OGG_EXTS)
    else:  # 环境不支持 OGG 时不要假装支持
        logger.warning("[audio_formats] 本机 libsndfile 不支持 OGG，跳过 .ogg 白名单扩充")

    allowed = getattr(cfg, "ALLOWED_AUDIO_EXT", None)
    if isinstance(allowed, set):
        before = set(allowed)
        allowed.update(add_exts)                 # ← 就地修改，保证所有已/后将导入方都看到新值
        changed = allowed != before
    else:                                        # 万一将来改成不可变类型
        allowed = set(allowed or set()) | add_exts
        cfg.ALLOWED_AUDIO_EXT = allowed
        changed = True

    # 展示用列表（系统信息页）
    supported = getattr(cfg, "SUPPORTED_FORMATS", None)
    new_list = sorted({str(e).lstrip(".").lower() for e in allowed})
    if isinstance(supported, list):
        supported[:] = new_list                  # ← 就地修改
    else:
        cfg.SUPPORTED_FORMATS = new_list

    # 防御：已有模块若持有"另一个 set 对象"，也换成同一个
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith("backend"):
            continue
        holder = getattr(mod, "ALLOWED_AUDIO_EXT", None)
        if isinstance(holder, set) and holder is not allowed:
            holder.update(add_exts)

    _install_loader_fallback()
    _APPLIED = True
    logger.info("[audio_formats] 已启用音频格式: %s | 探测=%s", sorted(allowed), probe)
    return changed or bool(add_exts)


# ---- 导入即生效（main.py 的路由自动发现会 import 本模块）----
APPLIED = apply_patch()

# ---- 一个只读诊断路由（新增，不影响既有接口）----
try:
    from fastapi import APIRouter

    router = APIRouter(prefix="/api/audio-formats", tags=["audio-formats"])

    @router.get("", summary="当前实际支持的音频格式（含编解码能力探测）")
    def get_formats() -> dict[str, Any]:
        from backend import config as cfg

        return {
            "allowed_ext": sorted(getattr(cfg, "ALLOWED_AUDIO_EXT", set())),
            "supported_formats": getattr(cfg, "SUPPORTED_FORMATS", []),
            "codec_probe": _probe_codecs(),
            "rejected_with_hint": list(UNDECODABLE_EXTS),
            "patch_applied": bool(APPLIED),
            "disable_env": "MAMBABIRD_DISABLE_AUDIO_FORMAT_PATCH=1",
        }
except Exception as exc:  # noqa: BLE001
    logger.warning("[audio_formats] 诊断路由未注册: %s", exc)
    router = None  # type: ignore[assignment]
