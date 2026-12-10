"""Divide o manifest de pseudo-rotulos por foto (leave-one-photo-out) para a adaptacao de dominio."""
import json
import os
import sys

src = sys.argv[1]
out = sys.argv[2]
items = json.load(open(src))["items"]
photos = sorted({i["source"] for i in items})
os.makedirs(out, exist_ok=True)
for p in photos:
    json.dump(dict(items=[i for i in items if i["source"] != p]), open(os.path.join(out, f"loo_{p}.json"), "w"))
json.dump(dict(items=items), open(os.path.join(out, "all.json"), "w"))
print(photos)
