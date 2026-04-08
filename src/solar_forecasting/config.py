from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    data_dir: Path = Path(os.getenv("SPF_DATA_DIR", "data"))
    sites_file: Path = Path(os.getenv("SPF_SITES_FILE", "config/sites.csv"))
    default_horizon_hours: int = int(
        os.getenv("SPF_DEFAULT_HORIZON_HOURS", "24"))
    history_days: int = int(os.getenv("SPF_HISTORY_DAYS", "60"))

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute(
        ) else PROJECT_ROOT / self.data_dir

    @property
    def raw_dir(self) -> Path:
        return self.resolved_data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.resolved_data_dir / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.resolved_data_dir / "artifacts"

    @property
    def resolved_sites_file(self) -> Path:
        return self.sites_file if self.sites_file.is_absolute(
        ) else PROJECT_ROOT / self.sites_file

    def ensure_dirs(self) -> None:
        for path in (self.resolved_data_dir, self.raw_dir, self.processed_dir,
                     self.artifacts_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings()
