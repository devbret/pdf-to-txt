from __future__ import annotations
import hashlib
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

from . import deps
from .models import ExtractionResult
from .pages import resolve_page_numbers

def normalize_text(s: str, keep_formfeed: bool) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not keep_formfeed:
        s = s.replace("\f", "\n")
    lines = [line.strip() for line in s.splitlines()]
    return "\n".join(lines)

def extract_with_pypdf(pdf_path: Path, page_numbers_1based: Optional[List[int]], keep_formfeed: bool, try_decrypt_empty: bool) -> str:
    if deps.PdfReader is None:
        raise RuntimeError("pypdf is not available.")
    t0 = time.perf_counter()
    text_parts = []
    with pdf_path.open("rb") as fh:
        reader = deps.PdfReader(fh)
        is_encrypted = bool(getattr(reader, "is_encrypted", False))
        if is_encrypted and try_decrypt_empty:
            try:
                reader.decrypt("")
                logging.debug("Tried empty-password decrypt for %s", pdf_path.name)
            except Exception as e:
                logging.debug("Empty-password decrypt failed for %s", pdf_path.name, exc_info=True)
        total = len(reader.pages)
        resolved = resolve_page_numbers(page_numbers_1based, total)
        pages = [p - 1 for p in resolved] if resolved is not None else range(total)
        for idx in pages:
            try:
                t = reader.pages[idx].extract_text() or ""
                text_parts.append(t + ("\f" if keep_formfeed else ""))
            except Exception as e:
                logging.warning("Failed to extract page %s of %s", idx + 1, pdf_path.name, exc_info=True)
    dt = (time.perf_counter() - t0) * 1000
    logging.debug("pypdf extracted %s in %.1f ms", pdf_path.name, dt)
    return "".join(text_parts)

def extract_with_pdfminer(pdf_path: Path, page_numbers_1based: Optional[List[int]], keep_formfeed: bool) -> str:
    if deps.pdfminer_extract_text is None:
        raise RuntimeError("pdfminer.six not installed.")
    t0 = time.perf_counter()
    page_numbers = None
    if page_numbers_1based:
        if any(p < 0 for p in page_numbers_1based):
            from pdfminer.pdfpage import PDFPage
            with pdf_path.open("rb") as fh:
                total = sum(1 for _ in PDFPage.get_pages(fh))
            page_numbers_1based = resolve_page_numbers(page_numbers_1based, total)
        page_numbers = [p - 1 for p in page_numbers_1based]
    if page_numbers is not None and not page_numbers:
        txt = ""
    else:
        txt = deps.pdfminer_extract_text(str(pdf_path), page_numbers=page_numbers)
    if keep_formfeed and "\f" not in txt:
        txt += "\f"
    dt = (time.perf_counter() - t0) * 1000
    logging.debug("pdfminer extracted %s in %.1f ms", pdf_path.name, dt)
    return txt

def ocr_pdf_to_text(pdf_path: Path, page_numbers_1based: Optional[List[int]], keep_formfeed: bool, dpi: int = 300) -> str:
    if not deps.ocr_available:
        raise RuntimeError("OCR stack not available.")
    t0 = time.perf_counter()
    images = deps.convert_from_path(str(pdf_path), dpi=dpi)
    total = len(images)
    resolved = resolve_page_numbers(page_numbers_1based, total)
    indices = [p - 1 for p in resolved] if resolved is not None else range(total)
    text_parts = [deps.pytesseract.image_to_string(images[i]) + ("\f" if keep_formfeed else "") for i in indices]
    dt = (time.perf_counter() - t0) * 1000
    logging.debug("OCR extracted %s in %.1f ms (dpi=%d, pages=%d)", pdf_path.name, dt, dpi, len(list(indices)))
    return "".join(text_parts)

def extract_text_from_pdf(pdf_path: Path, engine: str, keep_formfeed: bool, try_decrypt_empty: bool, requested_pages_1based: Optional[List[int]], enable_ocr: bool) -> Tuple[str, ExtractionResult]:
    ocr_used = False
    error_msg = None
    extracted = ""
    pages = 0
    logging.info("Starting extraction: %s engine=%s ocr=%s", pdf_path.name, engine, enable_ocr)
    t0 = time.perf_counter()
    try:
        total_pages_known = None
        if deps.PdfReader:
            try:
                with pdf_path.open("rb") as fh:
                    reader = deps.PdfReader(fh)
                    total_pages_known = len(reader.pages)
            except Exception as e:
                logging.debug("Failed to pre-read page count for %s", pdf_path.name, exc_info=True)
        pages = total_pages_known or 0
        if engine == "pdfminer":
            extracted = extract_with_pdfminer(pdf_path, requested_pages_1based, keep_formfeed)
            if not pages and extracted:
                pages = extracted.count("\f") or 1
        else:
            extracted = extract_with_pypdf(pdf_path, requested_pages_1based, keep_formfeed, try_decrypt_empty)
            if not pages:
                pages = extracted.count("\f") or 1
        if enable_ocr and (not extracted or not extracted.strip()):
            try:
                logging.info("Falling back to OCR for %s", pdf_path.name)
                extracted = ocr_pdf_to_text(pdf_path, requested_pages_1based, keep_formfeed)
                ocr_used = True
            except Exception as e:
                error_msg = f"OCR failed: {e}"
                logging.exception("OCR failed for %s", pdf_path.name)
        norm = normalize_text(extracted, keep_formfeed)
        sha256 = hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else None
        meta = ExtractionResult(str(pdf_path), True, pages, len(norm), sha256, None if norm.strip() else error_msg or "Empty extraction", engine, ocr_used)
        dt = (time.perf_counter() - t0) * 1000
        logging.info("Finished extraction: %s pages=%d chars=%d ocr=%s ms=%.1f", pdf_path.name, pages, len(norm), ocr_used, dt)
        if not norm.strip():
            logging.warning("Empty text for %s (engine=%s ocr=%s)", pdf_path.name, engine, ocr_used)
        return norm, meta
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000
        logging.exception("Extraction error for %s after %.1f ms", pdf_path.name, dt)
        meta = ExtractionResult(str(pdf_path), False, pages, 0, None, str(e), engine, ocr_used)
        return "", meta
