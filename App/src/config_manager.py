import copy
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = BASE_DIR.parent
CONFIG_FILE_PATH = BASE_DIR / "app_config.json"

DEFAULT_APP_CONFIG: dict[str, Any] = {
    "model_preset": "vertical",  # "vertical" | "horizontal" | "custom"
    "presets": {
        "vertical": {
            "det_model": str((APP_DIR / "data/model/vertical/det_v2.pt").resolve()),
            "cls_model": str((APP_DIR / "data/model/vertical/cls_v2.pt").resolve()),
        },
        "horizontal": {
            "det_model": str((APP_DIR / "data/model/horizontal/det_v2.pt").resolve()),
            "cls_model": str((APP_DIR / "data/model/horizontal/cls_v2.pt").resolve()),
        },
    },
    "paths": {
        "det_model": str((APP_DIR / "data/model/vertical/det_v2.pt").resolve()),
        "cls_model": str((APP_DIR / "data/model/vertical/cls_v2.pt").resolve()),
        "cls_model_type": "auto",  # "auto" | "image_only" | "two_stage"
        "tracker": "bytetrack.yaml",
    },
    "inference": {
        "device": "auto",  # "auto" | "0" | "cpu"
        "det_conf": 0.25,
        "det_iou": 0.45,
        "classify_every": 3,
        "batch": 64,
        "neighbor_mode": "row",  # "row" | "global"
        "row_tolerance": 0.3,
        "min_crop_size": 10,
        "stale_after_frames": 300,
        "codec": "mp4v",
    },
    "voting": {
        "min_vote_confidence": 0.7,
        "compare_op": "gt",  # "gt" (>) | "ge" (>=)
        "strict_threshold": True,
        "confirm_threshold": 10,
        "anomaly_labels": ["cluster_disconnection", "hotspot", "crack"],
    },
    "drawing": {
        "visible_classes": {
            "normal": True,
            "cluster_disconnection": True,
            "hotspot": True,
            "crack": True,
        },
        "retroactive_anomaly": True,
        "show_collecting_panel": False,
        "show_box": True,
        "show_id": True,
        "show_majority_label": True,
        "show_vote_ratio": False,
        "show_current_prediction": False,
        "show_confirmed_prefix": False,
        "line_width": 2,
        "font_scale": 0.35,
        "font_thickness": 1,
        "show_text_background": True,
    },
    # OpenCV描画用 BGR 形式 [B, G, R]
    "colors": {
        "normal": [0, 255, 0],
        "cluster_disconnection": [0, 0, 255],
        "hotspot": [0, 165, 255],
        "crack": [0, 255, 255],
    },
}


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_app_config(path: Path = CONFIG_FILE_PATH) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_APP_CONFIG)
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                _deep_update(cfg, loaded)
        except Exception as e:
            print(f"[WARNING] 設定ファイルの読み込みに失敗したためデフォルト値を使用します: {e}")
    return cfg


def save_app_config(cfg: dict[str, Any], path: Path = CONFIG_FILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")