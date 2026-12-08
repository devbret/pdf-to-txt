from __future__ import annotations
import logging
import traceback
from typing import Callable, Optional

pypdf_import_error: Optional[str] = None
pdfminer_import_error: Optional[str] = None
ocr_import_error: Optional[str] = None
tqdm_import_error: Optional[str] = None

PdfReader = None
try:
    from pypdf import PdfReader
except Exception:
    pypdf_import_error = traceback.format_exc()

pdfminer_extract_text: Optional[Callable[..., str]] = None
try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except Exception:
    pdfminer_import_error = traceback.format_exc()

ocr_available = True
convert_from_path = None
pytesseract = None
try:
    from pdf2image import convert_from_path
    import pytesseract
    from PIL import Image
except Exception:
    ocr_available = False
    ocr_import_error = traceback.format_exc()

tqdm = None
try:
    from tqdm import tqdm
except Exception:
    tqdm_import_error = traceback.format_exc()

def log_import_problems() -> None:
    if pdfminer_import_error:
        logging.warning("Optional dependency pdfminer.six not available. Import error:\n%s", pdfminer_import_error)
        logging.debug("To enable: pip install pdfminer.six")
    if ocr_import_error:
        logging.warning("Optional OCR stack not available. Import error:\n%s", ocr_import_error)
        logging.debug("To enable OCR: pip install pdf2image pytesseract pillow; ensure tesseract is installed system-wide")
    if pypdf_import_error:
        logging.warning("pypdf import issues encountered during startup. Details:\n%s", pypdf_import_error)
    if tqdm_import_error:
        logging.debug("tqdm not available (progress bar disabled): %s", tqdm_import_error)
