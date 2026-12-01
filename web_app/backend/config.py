"""全局配置。所有路径均相对 web_app 目录，不影响原训练项目。"""
from pathlib import Path

# web_app 根目录（本文件位于 web_app/backend/config.py）
WEB_APP_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = WEB_APP_ROOT / "backend"

# 运行时数据目录
DATA_DIR = WEB_APP_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "mambabird.db"

# 原训练项目根目录（MambaBird 根，即 web_app 的上一级）
PROJECT_ROOT = WEB_APP_ROOT.parent

# 可能的 train_metadata.csv 位置（按顺序探测，取第一个存在的）
METADATA_CANDIDATES = [
    PROJECT_ROOT / "train_metadata.csv",
    PROJECT_ROOT / "data" / "train_metadata.csv",
    PROJECT_ROOT / "dataset" / "train_metadata.csv",
]

# 已知的项目基本信息（来自任务描述，仅用于展示，不代表读取了本地文件）
KNOWN_PROJECT_INFO = {
    "project_name": "MambaBird",
    "dataset": "BirdCLEF2024",
    "num_classes": 182,
    "model_name": "V1 ResNet18 (LogMel)",
    "reported_val_accuracy": 0.7133,  # 已有实验记录中的验证准确率，仅用于展示
    "val_accuracy_note": "该指标为 V1 在验证集上的既有结果，非当前滑窗推理的实时准确率",
}

# 音频窗口参数
WINDOW_SECONDS = 5.0
HOP_SECONDS = 2.5

# 允许上传的音频格式
ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".flac"}
MAX_UPLOAD_MB = 50

# 支持的音频格式（前端系统信息页展示用）
SUPPORTED_FORMATS = ["wav", "mp3", "flac"]


def ensure_dirs() -> None:
    """确保运行时目录存在。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)