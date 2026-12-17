#!/bin/sh
# ocr.sh PAGE.png [URL]: POST a page image to the OCR endpoint and print the text lines (needs python3 for the JSON).
curl -sS "${2:-http://127.0.0.1:8080}/v1/ocr" -H 'content-type: image/png' --data-binary @"${1:?usage: ocr.sh PAGE.png [URL]}" |
  python3 -c 'import json, sys; j = json.load(sys.stdin); print("\n".join(l["text"] for l in j["lines"]) if "lines" in j else j)'
