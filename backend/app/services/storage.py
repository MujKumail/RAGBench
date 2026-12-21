"""Local file storage for uploaded PDFs.

Files are named by their SHA-256 hash, so a user-supplied filename never reaches the
filesystem (no path traversal, no name collisions), and every path is checked to stay
inside the storage folder before it is used.
"""

import logging
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings

logger = logging.getLogger(__name__)
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class DocumentStorage:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Path escapes the storage folder")
        return path

    def save(self, file_hash: str, data: bytes) -> tuple[str, bool]:
        """Write the file atomically. Returns (relative_path, created_now)."""
        if not _SHA256_HEX.match(file_hash):
            raise ValueError("file_hash must be a lowercase SHA-256 hex digest")
        relative_path = f"{file_hash}.pdf"
        target = self.resolve(relative_path)
        if target.exists():
            return relative_path, False

        # Write to a temp file in the same folder, then rename: readers never see half a file.
        fd, tmp_name = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(data)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return relative_path, True

    def delete(self, relative_path: str) -> None:
        try:
            self.resolve(relative_path).unlink(missing_ok=True)
        except OSError:
            # The database row is already gone; an orphaned file is harmless, so just log it.
            logger.warning("Could not delete stored file %s", relative_path, exc_info=True)


@lru_cache
def get_storage() -> DocumentStorage:
    """FastAPI dependency (overridden in tests to use a temporary folder)."""
    return DocumentStorage(get_settings().documents_dir)
