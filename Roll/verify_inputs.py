"""Validate local caches against either bundled inventory. No requests or writes."""

from inputs import *
import sys

for filename in sys.argv[1:]:
    data = json.loads(Path(filename).read_text())
    for k, r in data.items():
        p = locate(k)
        digest = r[1] if isinstance(r, list) else r
        if digest in ["absent", "zarr_fill_0"]:
            if not p.exists():
                continue
            if digest == "absent":
                raise ValueError("Formerly absent CT block is now present " + k)
            if not p.with_suffix(".zero").exists() or any(
                blosc.decompress(p.read_bytes())
            ):
                raise ValueError("Expected sparse zero " + k)
        elif not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(k)
    print(filename, len(data), "entries checked")
