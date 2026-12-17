#!/usr/bin/env python3
"""layout_client.py PAGE.png [URL] [THRESHOLD]: JSON request to /v1/layout, print one line per box."""
import base64, json, sys, urllib.request

page = sys.argv[1]
url = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080") + "/v1/layout"
body = {"image": base64.b64encode(open(page, "rb").read()).decode()}
if len(sys.argv) > 3:
    body["threshold"] = float(sys.argv[3])
req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=60))
print(f"{r['model']} on {r['backend']}: {len(r['boxes'])} boxes, {r['timings_ms']} ms")
for b in r["boxes"]:
    print(f"{b['score']:.3f} {b['label']:<16} {b['box']}")
