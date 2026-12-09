from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from spatial_mapper import normalize_panel_category


PROJECT_META_FILENAME = "project.json"
DRONE_LOC_FILENAME = "drone_loc.csv"
ANALYSIS_JSON_FILENAME = "analysis_results.json"
PANEL_STATES_FILENAME = "panel_states.csv"


@dataclass
class ProjectState:
    project_dir: Path
    project_name: str
    video_path: str
    map_selection: str = "電気所1,2"
    created_at: str = ""
    updated_at: str = ""
    has_location_data: bool = False
    has_analysis_data: bool = False
    video_meta: dict[str, Any] = field(default_factory=dict)
    anomaly_mappings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def meta_path(self) -> Path:
        return self.project_dir / PROJECT_META_FILENAME

    @property
    def drone_loc_path(self) -> Path:
        return self.project_dir / DRONE_LOC_FILENAME

    @property
    def analysis_json_path(self) -> Path:
        return self.project_dir / ANALYSIS_JSON_FILENAME

    @property
    def panel_states_path(self) -> Path:
        return self.project_dir / PANEL_STATES_FILENAME


class ProjectManager:
    """
    プロジェクトフォルダの作成・読み込み・解析情報およびパネル状態の永続化・
    タイムスタンプ付き出力フォルダ生成を管理するクラス。
    """

    @staticmethod
    def create_new_project(
        parent_dir: Path,
        project_name: str,
        video_path: str,
        map_selection: str = "電気所1,2",
    ) -> ProjectState:
        clean_name = "".join(c if c not in r'\/:*?"<>|' else "_" for c in project_name.strip())
        if not clean_name:
            clean_name = f"project_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        proj_dir = (Path(parent_dir) / clean_name).resolve()
        proj_dir.mkdir(parents=True, exist_ok=True)

        now_iso = datetime.now().isoformat(timespec="seconds")
        state = ProjectState(
            project_dir=proj_dir,
            project_name=clean_name,
            video_path=str(Path(video_path).resolve()),
            map_selection=map_selection,
            created_at=now_iso,
            updated_at=now_iso,
            has_location_data=False,
            has_analysis_data=False,
            video_meta={},
            anomaly_mappings=[],
        )
        ProjectManager.save_project_meta(state)
        return state

    @staticmethod
    def save_project_meta(state: ProjectState) -> None:
        state.project_dir.mkdir(parents=True, exist_ok=True)
        state.updated_at = datetime.now().isoformat(timespec="seconds")
        state.has_location_data = state.drone_loc_path.is_file()
        state.has_analysis_data = state.analysis_json_path.is_file()

        payload = {
            "version": 1,
            "project_name": state.project_name,
            "video_path": state.video_path,
            "map_selection": state.map_selection,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
            "has_location_data": state.has_location_data,
            "has_analysis_data": state.has_analysis_data,
            "video_meta": state.video_meta,
            "anomaly_mappings": state.anomaly_mappings,
        }
        state.meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def load_project(project_dir: Path) -> tuple[ProjectState, dict[str, str], dict[str, Any] | None]:
        proj_dir = Path(project_dir).resolve()
        meta_file = proj_dir / PROJECT_META_FILENAME
        if not meta_file.is_file():
            raise FileNotFoundError(f"選択されたフォルダに {PROJECT_META_FILENAME} が見つかりません: {proj_dir}")

        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        state = ProjectState(
            project_dir=proj_dir,
            project_name=str(raw.get("project_name", proj_dir.name)),
            video_path=str(raw.get("video_path", "")),
            map_selection=str(raw.get("map_selection", "電気所1,2")),
            created_at=str(raw.get("created_at", "")),
            updated_at=str(raw.get("updated_at", "")),
            has_location_data=(proj_dir / DRONE_LOC_FILENAME).is_file(),
            has_analysis_data=(proj_dir / ANALYSIS_JSON_FILENAME).is_file(),
            video_meta=dict(raw.get("video_meta", {})),
            anomaly_mappings=list(raw.get("anomaly_mappings", [])),
        )

        panel_types = ProjectManager.load_panel_states(state)
        analysis_data: dict[str, Any] | None = None
        if state.analysis_json_path.is_file():
            analysis_data = json.loads(state.analysis_json_path.read_text(encoding="utf-8"))

        return state, panel_types, analysis_data

    @staticmethod
    def save_panel_states(state: ProjectState, panel_types: dict[str, str]) -> Path:
        state.project_dir.mkdir(parents=True, exist_ok=True)
        out_csv = state.panel_states_path
        with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Final_ID", "Type"])
            writer.writeheader()
            for pid, ptype in panel_types.items():
                writer.writerow({"Final_ID": pid, "Type": normalize_panel_category(ptype)})
        return out_csv

    @staticmethod
    def load_panel_states(state: ProjectState) -> dict[str, str]:
        out: dict[str, str] = {}
        csv_path = state.panel_states_path
        if not csv_path.is_file():
            return out

        for enc in ("utf-8-sig", "utf-8", "shift_jis"):
            try:
                with open(csv_path, mode="r", newline="", encoding=enc) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        pid = (row.get("Final_ID") or row.get("panel_id") or row.get("ID") or "").strip()
                        raw_t = (row.get("Type") or row.get("label") or "").strip()
                        if pid:
                            out[pid] = normalize_panel_category(raw_t)
                break
            except UnicodeDecodeError:
                continue
        return out

    @staticmethod
    def create_timestamped_export_dir(
        output_base_dir: Path,
        state: ProjectState | None = None,
        timestamp_str: str | None = None,
    ) -> Path:
        """
        プロジェクトフォルダ (App/Project) とは別に、出力専用ディレクトリ (App/Output) の下に
        出力日時をフォルダ名とした出力フォルダを作成する。
        例: App/Output/20261208_144025/
        """
        ts = timestamp_str or datetime.now().strftime("%Y%m%d_%H%M%S")
        base_parent = Path(output_base_dir).resolve()
        base_parent.mkdir(parents=True, exist_ok=True)

        candidate = (base_parent / ts).resolve()
        if state is not None and candidate == state.project_dir.resolve():
            candidate = (base_parent / f"{ts}_export").resolve()

        suffix_idx = 1
        while candidate.exists():
            candidate = (base_parent / f"{ts}_{suffix_idx}").resolve()
            suffix_idx += 1

        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
