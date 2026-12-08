from __future__ import annotations
import hashlib
import logging
import time
from pathlib import Path
from typing import List, Optional

def discover_pdfs(root: Path, recursive: bool, pattern: str) -> List[Path]:
    t0 = time.perf_counter()
    if recursive:
        result = sorted(p for p in root.rglob(pattern) if p.suffix.lower() == ".pdf")
    else:
        result = sorted(p for p in root.glob(pattern) if p.suffix.lower() == ".pdf")
    dt = (time.perf_counter() - t0) * 1000
    logging.debug("Discovered %d PDFs in %.1f ms (root=%s recursive=%s pattern=%s)", len(result), dt, root, recursive, pattern)
    return result

def atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
    tmp.replace(path)
    logging.debug("Wrote file atomically -> %s (%d bytes)", path, len(data.encode('utf-8')))

def per_file_output_path(pdf_path: Path, out_dir: Path, input_root: Optional[Path]) -> Path:
    rel = None
    if input_root is not None:
        try:
            rel = pdf_path.resolve().relative_to(input_root.resolve())
        except (ValueError, OSError):
            logging.debug("Cannot relativize %s against %s; falling back to hashed name", pdf_path, input_root)
    if rel is None:
        digest = hashlib.sha256(str(pdf_path).encode("utf-8")).hexdigest()[:8]
        return out_dir / f"{pdf_path.stem}-{digest}.txt"
    return out_dir / rel.with_suffix(".txt")
