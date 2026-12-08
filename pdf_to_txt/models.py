from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class ExtractionResult:
    path: str
    ok: bool
    pages: int
    chars: int
    sha256: Optional[str]
    error: Optional[str]
    engine: str
    ocr_used: bool

@dataclass
class WorkerConfig:
    engine: str
    keep_formfeed: bool
    try_decrypt_empty: bool
    requested_pages_1based: Optional[List[int]]
    enable_ocr: bool
    per_file_out_dir: Optional[str]
    input_root: Optional[str]
