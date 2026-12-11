#!/usr/bin/env python
"""The docparse page sets and scorers (benchmate.benchserve.docparse: pages, toolenv), the engine's models (tessdata_best
for tesseract, RapidOCR's PP-OCRv6 ONNX files, docling's layout and table models): network, once."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipelines  # noqa: E402
from benchmate.benchserve.docparse import prepare_page_sets  # noqa: E402


def main():
    cfg = json.loads(os.environ.get("MILABENCH_CONFIG") or "{}")
    rec = cfg.get("docparse") or {}
    prepare_page_sets([p for p in (cfg.get("client") or {}).get("passes") or [] if "docparse" in p])
    if rec.get("engine") == "tesseract" or rec.get("ocr") == "tesseract":
        pipelines.prepare_tessdata()
    if rec.get("engine"):
        pipelines.warm(rec["engine"], rec)


if __name__ == "__main__":
    main()
