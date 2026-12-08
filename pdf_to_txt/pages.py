from __future__ import annotations
import logging
import re
from typing import List, Optional

def parse_pages_arg(pages_arg: Optional[str]) -> Optional[List[int]]:
    if not pages_arg:
        return None
    parts = [p.strip() for p in pages_arg.split(",") if p.strip()]
    page_set = set()
    for part in parts:
        m = re.match(r"^(\d+)-(\d+)$", part)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if end < start:
                start, end = end, start
            page_set.update(range(start, end + 1))
            continue
        m = re.match(r"^(\d+)-$", part)
        if m:
            page_set.add(-int(m.group(1)))
            continue
        m = re.match(r"^(\d+)$", part)
        if m:
            page_set.add(int(m.group(1)))
            continue
        raise ValueError(f"Invalid pages spec: {part}")
    resolved = sorted(page_set)
    logging.debug("Parsed pages arg '%s' -> %s", pages_arg, resolved)
    return resolved

def resolve_page_numbers(requested_1based: Optional[List[int]], total_pages: int) -> Optional[List[int]]:
    if requested_1based is None:
        return None
    resolved = set()
    for n in requested_1based:
        if n < 0:
            resolved.update(range(-n, total_pages + 1))
        elif 1 <= n <= total_pages:
            resolved.add(n)
    out = sorted(resolved)
    logging.debug("Resolved page numbers %s with total=%d -> %s", requested_1based, total_pages, out)
    return out
