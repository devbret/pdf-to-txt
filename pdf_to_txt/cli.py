from __future__ import annotations
import argparse
import concurrent.futures as futures
import json
import logging
import os
import time
from dataclasses import asdict
from itertools import repeat
from pathlib import Path
from typing import List, Optional

from . import deps
from .files import atomic_write, discover_pdfs
from .logging_setup import init_worker, setup_logging
from .models import WorkerConfig
from .pages import parse_pages_arg
from .worker import handle_one

LOG_DEFAULT = "pdf_extraction.log"
OUTPUT_DEFAULT = "combined_output.txt"

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract text from PDFs.")
    parser.add_argument("-i", "--input", default="./input")
    parser.add_argument("-o", "--output", default=OUTPUT_DEFAULT)
    parser.add_argument("--per-file-out", default=None)
    parser.add_argument("-r", "--recursive", action="store_true")
    parser.add_argument("--pattern", default="*")
    parser.add_argument("--keep-formfeed", action="store_true")
    parser.add_argument("--index-jsonl", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-file", default=LOG_DEFAULT)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--try-decrypt-empty", action="store_true")
    parser.add_argument("--engine", choices=["pypdf", "pdfminer"], default="pypdf")
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--pages", default=None)
    args = parser.parse_args(argv)

    input_dir = Path(args.input)
    output_file = Path(args.output)
    per_file_dir = Path(args.per_file_out) if args.per_file_out else None
    index_path = Path(args.index_jsonl) if args.index_jsonl else None
    log_file = Path(args.log_file)

    setup_logging(log_file, args.verbose)
    deps.log_import_problems()
    logging.info("Args: %s", vars(args))

    if args.engine == "pdfminer" and deps.pdfminer_extract_text is None:
        logging.warning("pdfminer not available, switching engine to pypdf")
        args.engine = "pypdf"
    if args.ocr and not deps.ocr_available:
        logging.warning("OCR stack not available, disabling --ocr")
        args.ocr = False
    if not input_dir.exists():
        logging.error("Input directory missing: %s", input_dir)
        print("Input directory missing.")
        return 2

    t_discover = time.perf_counter()
    pdfs = discover_pdfs(input_dir, args.recursive, args.pattern)
    logging.info("Discovery complete: %d PDF(s) found in %.1f ms", len(pdfs), (time.perf_counter() - t_discover) * 1000)
    if not pdfs:
        logging.info("No PDFs found. Exiting.")
        print("No PDFs found.")
        return 0

    try:
        requested_pages = parse_pages_arg(args.pages)
    except ValueError as ve:
        logging.error("Invalid --pages: %s", ve)
        print(f"Invalid --pages: {ve}")
        return 2

    print(f"Found {len(pdfs)} PDF(s). Starting extraction...\n")
    progress = deps.tqdm(total=len(pdfs), unit="pdf") if deps.tqdm is not None else None

    combined_chunks = []
    index_lines = []
    config = WorkerConfig(args.engine, args.keep_formfeed, args.try_decrypt_empty, requested_pages, args.ocr and deps.ocr_available, str(per_file_dir) if per_file_dir else None, str(input_dir))
    worker_count = max(1, (os.cpu_count() or 4) if args.workers == 0 else args.workers)
    logging.info("Workers: requested=%s effective=%d", args.workers, worker_count)

    start_all = time.perf_counter()
    pool = None
    if worker_count > 1:
        try:
            pool = futures.ProcessPoolExecutor(max_workers=worker_count, initializer=init_worker, initargs=(log_file, args.verbose))
        except Exception:
            logging.exception("Failed to start ProcessPoolExecutor. Falling back to single worker.")
    if pool is None:
        iterator = (handle_one(str(p), config) for p in pdfs)
    else:
        iterator = pool.map(handle_one, map(str, pdfs), repeat(config))

    processed = 0
    ok_count = 0
    empty_count = 0
    try:
        for text, meta, per_path in iterator:
            processed += 1
            if meta.ok and text:
                ok_count += 1
            elif meta.ok:
                empty_count += 1
            logging.info("Processed %d/%d: %s ok=%s pages=%d chars=%d engine=%s ocr=%s", processed, len(pdfs), Path(meta.path).name, meta.ok, meta.pages, meta.chars, meta.engine, meta.ocr_used)
            if per_path:
                path = Path(per_path)
                try:
                    if meta.ok and text:
                        atomic_write(path, text)
                        logging.debug("Per-file output saved: %s", path)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                        logging.debug("Per-file placeholder created (empty or failed): %s", path)
                except Exception:
                    logging.exception("Failed to write per-file output %s", path)
            if meta.ok and text:
                combined_chunks.append(f"\n\n==== {Path(meta.path).name} ({meta.pages} pages) ====\n\n" + text)
            index_lines.append(json.dumps(asdict(meta), ensure_ascii=False))
            if progress:
                progress.update(1)
    finally:
        if pool is not None:
            pool.shutdown()
        if progress:
            progress.close()

    write_failed = False
    try:
        atomic_write(output_file, "".join(combined_chunks))
        print(f"Saved to: {output_file}")
        logging.info("Combined output written: %s", output_file)
    except Exception as e:
        write_failed = True
        print(f"Failed to write combined: {e}")
        logging.exception("Failed to write combined output %s", output_file)

    if index_path:
        try:
            atomic_write(index_path, "\n".join(index_lines) + "\n")
            logging.info("Index JSONL written: %s lines=%d", index_path, len(index_lines))
        except Exception as e:
            write_failed = True
            print(f"Failed to write index: {e}")
            logging.exception("Failed to write index %s", index_path)

    failed = processed - ok_count - empty_count
    print(f"Done: {ok_count} extracted, {empty_count} empty, {failed} failed (of {len(pdfs)} PDF(s)).")
    total_ms = (time.perf_counter() - start_all) * 1000
    logging.info("All done. PDFs=%d ok=%d empty=%d failed=%d total_ms=%.1f", len(pdfs), ok_count, empty_count, failed, total_ms)
    return 1 if failed or write_failed else 0
