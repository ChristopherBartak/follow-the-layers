"""Local-only CT tracing studio. Designed for one operator per run."""

from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from types import SimpleNamespace as Args
import sys, base64, argparse, tempfile, zipfile, io, json, webbrowser
import numpy as np
import tifffile as tif

here = Path(__file__).resolve().parent
for d in ("Stack", "Roll", "Guard", "Competitor", "Consensus", "Trace8", "Seed8"):
    sys.path.insert(0, str(here.parent / d))
from layers import setup, click_indices, write_depth, texture
from fusion import infer, exportmask, context
from decision import alternatives
from suggest import suggest, transport


def pack(a):
    return base64.b64encode(np.ascontiguousarray(a)).decode("ascii")


def load(path):
    if path.is_dir():
        path = path / "input.npz"
    with np.load(path, allow_pickle=False) as data:
        if "volume" in data:
            q = {
                k: data[k]
                for k in [
                    "order",
                    "world_xyz",
                    "volume",
                    "ftl",
                    "sf",
                    "scale",
                    "paired",
                ]
            }
            if not q["paired"]:
                q["sf"] = q["ftl"]
        else:
            # Local Fresh8 cubes only. Intentionally do not open truth or pts.
            if not path.stem.startswith("N") or path.parent.name != "Fresh8":
                raise ValueError(
                    "Use a prepared input.npz, or an N-series evidence crop"
                )
            q = {k: data[k] for k in ["order", "world_xyz", "ftl"]}
            q.update(
                volume=data["ct"].transpose(np.argsort(2 - q["order"])),
                sf=q["ftl"],
                paired=False,
                scale=4,
            )
    if (
        list(q["order"]) not in ([2, 0, 1], [2, 1, 0])
        or q["volume"].shape != (128,) * 3
        or q["volume"].dtype != np.uint8
    ):
        raise ValueError("Expected a supported local CT cube")
    return q


class Session:
    def __init__(self, q):
        self.q = q
        self.raw = q["volume"].transpose(tuple(2 - q["order"]))
        self.ct = context(self.raw)
        self.anchor = None
        self.packet = dict(
            ct=pack(self.raw[2::4].transpose(0, 2, 1)),
            origin=q["world_xyz"].tolist(),
            order=q["order"].tolist(),
            scale=int(q["scale"]),
            paired=bool(q["paired"]),
        )

    def compute(self, body, save=False):
        q = self.q
        world = body["guides"]
        skip = body.get("skip", [])
        clicks = click_indices(q, world) if world else []
        if not isinstance(skip, list) or len(skip) > 9:
            raise ValueError("Check skipped guides")
        for pt in skip:
            if len(pt) != 2 or any(k not in (8, 16, 24) for k in pt):
                raise ValueError("Invalid skipped point")
        if not clicks:
            if save:
                raise ValueError("Add a guide before export")
            return dict(next=suggest(q, [], skip))
        d = infer(q, clicks, self.ct)
        alt, meta = alternatives(q, clicks, self.ct, d)
        if self.anchor != clicks[0]:
            self.field = transport(self.raw, [clicks[0]])[0]
            self.anchor = clicks[0]
        nxt = suggest(q, clicks, skip, field=self.field, ct=self.ct, current=d)
        maps = {
            k: exportmask(v)
            for k, v in [("v6", d["v6"]), ("v7", d["trace"]), ("v8", alt["v8"])]
        }
        z7, z8 = maps["v7"], maps["v8"]
        meta.update(
            next=nxt,
            counts={k: int(np.isfinite(v).sum()) for k, v in maps.items()},
            diff=int(np.sum(abs(z7 - z8) > 5)),
            absent=int(np.sum(np.isfinite(z7) != np.isfinite(z8))),
        )
        if not save:
            meta.update(
                depths={
                    k: np.nan_to_num(v, nan=-1).round(4).tolist()
                    for k, v in maps.items()
                }
            )
            return meta
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            meta.update(
                origin=q["world_xyz"].tolist(),
                order=q["order"].tolist(),
                scale=int(q["scale"]),
                paired=bool(q["paired"]),
                skip=skip,
            )
            (p / "review.json").write_text(json.dumps(meta, indent=1))
            (p / "guides.json").write_text(json.dumps(world, indent=1))
            for k, z in maps.items():
                if not np.isfinite(z).any():
                    continue
                write_depth(p, z, q["world_xyz"], q["order"], int(q["scale"]), k)
                stack, valid = texture(z, self.raw)
                tif.imwrite(
                    p / (k + "_depth.tif"),
                    stack,
                    photometric="minisblack",
                    compression="deflate",
                )
                tif.imwrite(p / (k + "_valid.tif"), valid.astype("u1") * 255)
            (p / "Readme.txt").write_text(
                "Guided local candidates. V7 is the default, V8 is experimental and V6 is a comparison. Missing surfaces have no valid export. The center of each axial stack is page 7. Check every surface in the original scan and check the native coordinate frame before use. No live volume was changed. Guide JSON is in working-level XYZ. Keep generated scan derivatives private under the original data terms."
            )
            result = io.BytesIO()
            with zipfile.ZipFile(
                result, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                for f in p.rglob("*"):
                    if f.is_file():
                        archive.write(f, f.relative_to(p))
            return result.getvalue()


class Handler(BaseHTTPRequestHandler):
    def reply(self, b, kind="application/json", status=200):
        if not isinstance(b, bytes):
            b = json.dumps(b, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(b)

    def allowed(self):
        return (
            self.headers.get("Host") == self.server.local
            and self.headers.get("Origin", "http://" + self.server.local)
            == "http://" + self.server.local
        )

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/":
            return self.reply(
                (here / "studio.html").read_bytes(), "text/html; charset=UTF-8"
            )
        if self.path == "/ct":
            return self.reply(self.server.session.packet)
        if self.path == "/favicon.ico":
            return self.reply(b"", "image/x-icon", 204)
        self.send_error(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        if self.path not in ["/solve", "/save"]:
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 65536:
                raise ValueError("Expected a short JSON guide list")
            payload = json.loads(self.rfile.read(n))
            save = self.path == "/save"
            return self.reply(
                self.server.session.compute(payload, save),
                "application/zip" if save else "application/json",
            )
        except (ValueError, TypeError, KeyError, IndexError) as e:
            return self.reply({"error": str(e)}, status=400)


def launch():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_mutually_exclusive_group(required=True)
    sub.add_argument("--demo", action="store_true")
    sub.add_argument("--input", type=Path)
    cli.add_argument("--port", type=int, default=0)
    cli.add_argument("--no-browser", action="store_true")
    a = cli.parse_args()
    if a.demo:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run"
            setup(
                Args(
                    pair=None,
                    demo=True,
                    origin=[3296, 2048, 6848],
                    axis="y",
                    scale=4,
                    out=path,
                )
            )
            q = load(path)
    else:
        q = load(a.input)
    with HTTPServer(("127.0.0.1", a.port), Handler) as server:
        server.session = Session(q)
        server.local = "127.0.0.1:" + str(server.server_port)
        url = "http://" + server.local + "/"
        print(
            "Open " + url + " in a browser on this computer. Stop with Ctrl+C.",
            flush=True,
        )
        if not a.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    launch()
