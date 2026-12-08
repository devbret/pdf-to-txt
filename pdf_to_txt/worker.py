from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional, Tuple

from .extractors import extract_text_from_pdf
from .files import per_file_output_path
from .models import ExtractionResult, WorkerConfig

def handle_one(pdf_path: str, config: WorkerConfig) -> Tuple[str, ExtractionResult, Optional[str]]:
    logging.debug("Worker handling %s", pdf_path)
    text, meta = extract_text_from_pdf(Path(pdf_path), config.engine, config.keep_formfeed, config.try_decrypt_empty, config.requested_pages_1based, config.enable_ocr)
    per_file = None
    if config.per_file_out_dir:
        root = Path(config.input_root) if config.input_root else None
        per_file = str(per_file_output_path(Path(pdf_path), Path(config.per_file_out_dir), root))
    return text, meta, per_file
