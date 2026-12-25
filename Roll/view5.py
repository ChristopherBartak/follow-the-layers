from stitch import *
from PIL import Image
import io, base64, sys


def url(p, dim):
    im = Image.open(p).convert("L")
    im.thumbnail(dim, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=89)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def emit(path):
    files = {}

    def put(p, dim=(1320, 2600)):
        files[str(p.relative_to(out))] = url(p, dim)

    sheets = []
    reft = {r["id"]: r for r in csv.DictReader((out / "identity.csv").open())}
    sizes = {
        r["id"]: float(r["cm2"]) for r in csv.DictReader((out / "sheets.csv").open())
    }
    for row in list(csv.DictReader((out / "ct.csv").open()))[:4]:
        key = row["id"]
        lo, d, m = loadmesh(out / "sheets" / (key + ".npz"))
        uv = np.load(out / "native" / (key + "_uv.npz"))
        Y, X = uv["Y"] * 6 - int(row["offset_y"]), uv["X"] * 6 - int(row["offset_x"])
        p = out / "ct" / (key + ".jpg")
        put(p)
        W, H = Image.open(p).size
        lines = []
        for b in range(35, 59):
            z = b * 128 + 64
            r = (z - 2112) / 6 - lo[0]
            i = int(np.floor(r))
            f = r - i
            if not 0 <= i < m.shape[0]:
                continue
            js = np.where(m[i])[0]
            if not len(js):
                continue

            def interp(v):
                return v[i, js] * (1 - f) + v[i + 1, js] * f

            x = (js + lo[1]) * 6 - 64
            y = interp(d) / 2 - 386
            u, v = interp(X) / W, interp(Y) / H
            ok = (
                (x >= 0)
                & (x < 1664)
                & (y >= 0)
                & (y < 768)
                & (u >= 0)
                & (u < 1)
                & (v >= 0)
                & (v < 1)
            )
            if ok.sum() < 3:
                continue
            lines.append(
                dict(b=b, z=z, pts=np.stack([x, y, u, v], 1)[ok].round(5).tolist())
            )
        ref = reft.get(key)
        sheets.append(
            dict(
                id=key,
                area=round(sizes[key], 2),
                ct=round(float(row["projected_cm2"]), 2),
                lines=lines,
                ref=(
                    "W"
                    + ref["w"]
                    + "  /  "
                    + ("%.1f" % (100 * int(ref["one_all5"]) / int(ref["one_scored"])))
                    + "% within tolerance"
                )
                if ref
                else "Winding unassigned",
            )
        )
    for p in (out / "xy").glob("*.png"):
        put(p, (1664, 768))
    tracks = json.loads((out / "checks/tracks.json").read_text())
    for p in (out / "checks").iterdir():
        if p.suffix in [".jpg", ".png"]:
            put(p, (1152, 960))
    profiles = list(csv.DictReader((out / "profiles.csv").open()))
    data = dict(sheets=sheets, files=files, tracks=tracks, profiles=profiles)
    path.write_text(
        (here5 / "review.html")
        .read_text()
        .replace("/*PAYLOAD*/", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    emit(Path(sys.argv[1]) if len(sys.argv) > 1 else out / "Review.html")
