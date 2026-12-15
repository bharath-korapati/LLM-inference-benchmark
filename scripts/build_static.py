"""Build docs/index.html: the dashboard with recorded results embedded, no server needed."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "results").glob("*.json"))}
if not data:
    raise SystemExit("no results/*.json yet; run python -m infbench.bench first")


def shrink(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: shrink(v) for k, v in x.items()}
    return [shrink(v) for v in x] if isinstance(x, list) else x


page = (root / "infbench" / "web" / "index.html").read_text(encoding="utf-8")
blob = json.dumps(shrink(data), separators=(",", ":")).replace("<", "\\u003c")
head, rest = page.split("/*DATA*/", 1)
tail = rest.split("/*END*/", 1)[1]
out = root / "docs" / "index.html"
out.write_text(head + blob + tail, encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
