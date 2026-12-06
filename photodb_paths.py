from __future__ import annotations

import os
from pathlib import Path
import tempfile


def _required_root() -> Path:
    value = os.environ.get("PHOTODB_ROOT")
    if not value:
        raise RuntimeError("缺少环境变量 PHOTODB_ROOT（PhotoDB 资产根目录）")
    return Path(value).expanduser().resolve()


PHOTODB_ROOT = _required_root()
SOURCE_ROOT = PHOTODB_ROOT / "sources"
DERIVED_ROOT = PHOTODB_ROOT / "derived"
DATABASE_ROOT = DERIVED_ROOT / "database"
PHOTOS_DB = DATABASE_ROOT / "photos_dataset.db"
ANNOTATION_ROOT = DERIVED_ROOT / "annotations"
CACHE_ROOT = DERIVED_ROOT / "caches"
PIPELINE_ROOT = DERIVED_ROOT / "pipeline"
TRAIN_PIPELINE_ROOT = PIPELINE_ROOT / "train"
AUDIT_PIPELINE_ROOT = PIPELINE_ROOT / "audit"
PROBES_PIPELINE_ROOT = PIPELINE_ROOT / "probes"
MODEL_ROOT = PHOTODB_ROOT / "references" / "models"
EXTERNAL_DATASET_ROOT = PHOTODB_ROOT / "references" / "datasets"
CONFIG_ROOT = PHOTODB_ROOT / "config"
TEMP_ROOT = Path(tempfile.gettempdir()) / "photoviewer_train_cache"


def expand_path(value: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.fspath(value))).expanduser()


def resolve_source_path(value: str | os.PathLike[str]) -> Path:
    path = expand_path(value).resolve()
    legacy_root = os.environ.get("PHOTODB_LEGACY_ROOT")
    if legacy_root:
        try:
            relative = path.relative_to(Path(legacy_root).expanduser().resolve())
        except ValueError:
            pass
        else:
            return SOURCE_ROOT / relative
    return path
