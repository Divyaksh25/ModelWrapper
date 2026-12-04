"""End-to-end self-check with the mock backend (no GPU; needs the face models from setup.bat).

    python -W ignore -m server.test_app
"""
import base64
import copy
import io
import json
import pathlib
import tempfile
import threading
import time

from fastapi.testclient import TestClient
from PIL import Image

from server import app as app_mod

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = pathlib.Path(__file__).resolve().parent / "testdata"


def data_url(path=None, img=None):
    buf = io.BytesIO()
    (img or Image.open(path)).convert("RGB").save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def wait_for(c, n, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get("/api/state").json()
        if len(s["recent"]) >= n and not s["queue"] and not s["current"]:
            return s
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {n} results")


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        raise SystemExit(1)


def main():
    cfg = copy.deepcopy(app_mod.load_config())
    cfg["server"]["backend"] = "mock"
    cfg["server"]["admin_key"] = "test-key"
    cfg["server"]["open_browser"] = False
    cfg["generation"]["mock_delay"] = 0.2
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp)
        app = app_mod.create_app(cfg, ROOT, outputs=out)
        with TestClient(app, client=("127.0.0.1", 5000)) as local, \
             TestClient(app, client=("192.168.1.50", 5000)) as remote:
            check(local.get("/").status_code == 200 and local.get("/screen").status_code == 200, "pages load")
            check(local.get("/hero.jpg").status_code == 200, "hero sheet served")
            s = local.get("/api/state").json()
            check(s["who"] == cfg["hero"]["who"] and s["recent"] == [], "empty state with who choices")

            r = local.post("/api/capture", json={"image": data_url(img=Image.new("RGB", (800, 600), (90, 90, 90)))})
            check(r.status_code == 400 and "face" in r.json()["error"].lower(), "blank photo rejected: " + r.json()["error"])
            r = local.post("/api/capture", json={"image": "data:image/jpeg;base64,not-an-image"})
            check(r.status_code == 400, "garbage rejected")
            r = remote.post("/api/capture", json={"image": data_url(DATA / "man.jpg")})
            check(r.status_code == 403, "capture from another machine without key refused")

            events = []
            def listen():
                with local.stream("GET", "/api/events") as st:
                    for line in st.iter_lines():
                        if line.startswith("data:"):
                            ev = json.loads(line[5:])
                            events.append(ev["type"])
                            if ev["type"] == "done" and events.count("done") >= 2:
                                return
            th = threading.Thread(target=listen, daemon=True)
            th.start()
            time.sleep(0.3)

            r1 = local.post("/api/capture", json={"image": data_url(DATA / "man.jpg"), "who": "man"})
            r2 = remote.post("/api/capture", json={"image": data_url(DATA / "woman.jpg"), "who": "nonsense"},
                             headers={"X-Admin-Key": "test-key"})
            check(r1.status_code == 200 and r2.status_code == 200, f"two captures queued {r1.json()} {r2.json()}")
            live = local.get(f"/live/{r2.json()['ticket']}.jpg")
            check(live.status_code in (200, 404), "live photo route answers")
            s = wait_for(local, 2)
            th.join(5)
            check("generating" in events and events.count("done") >= 2, f"SSE events: {sorted(set(events))}")
            a, b = s["recent"][1], s["recent"][0]
            check(a["ticket"] < b["ticket"], "FIFO order")
            check(a["who"] == "man" and b["who"] == cfg["hero"]["who"][0], "who chosen / defaulted")
            for p in (a, b):
                for u in (p["selfie_url"], p["hero_url"]):
                    r = local.get(u)
                    check(r.status_code == 200 and Image.open(io.BytesIO(r.content)).size[0] >= 512, f"image {u}")

            check(remote.post("/api/admin/hide", json={"id": a["id"]}).status_code == 403, "remote hide without key refused")
            check(local.post("/api/admin/hide", json={"id": a["id"]}).status_code == 200, "hide")
            check(all(p["id"] != a["id"] for p in remote.get("/api/state").json()["recent"]), "hidden result not listed remotely")
            check(remote.get(a["hero_url"]).status_code == 404, "hidden image not served remotely")
            check(local.get(a["hero_url"]).status_code == 200, "hidden image still visible on the booth")
            local.post("/api/admin/delete", json={"id": a["id"]})
            check(local.get(a["selfie_url"]).status_code == 404, "deleted photo gone")
            local.post("/api/admin/pause")
            local.post("/api/capture", json={"image": data_url(DATA / "man.jpg")})
            s = local.get("/api/state").json()
            check(s["paused"] and len(s["queue"]) == 1, "paused keeps job queued")
            check(local.post("/api/admin/clear").json()["dropped"] == 1, "clear queue")
            local.post("/api/admin/resume")

        # restart: results survive; then delete_all empties the file
        app = app_mod.create_app(cfg, ROOT, outputs=out)
        with TestClient(app, client=("127.0.0.1", 5000)) as local:
            s = local.get("/api/state").json()
            check(len(s["recent"]) == 1, "result survives restart")
            check(local.post("/api/admin/delete_all").json()["deleted"] == 1, "delete all")
            check(local.get("/api/state").json()["recent"] == [], "nothing left")

        cfg["server"]["keep_photos"] = False
        app = app_mod.create_app(cfg, ROOT, outputs=out / "nokeep")
        with TestClient(app, client=("127.0.0.1", 5000)) as local:
            local.post("/api/capture", json={"image": data_url(DATA / "woman.jpg")})
            wait_for(local, 1)
        check(not (out / "nokeep").exists(), "keep_photos = false writes nothing to disk")
    print("ALL OK")


if __name__ == "__main__":
    main()
