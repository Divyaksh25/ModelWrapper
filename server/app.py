"""Hero booth server: the booth page captures a face from the webcam, one GPU turns it into the hero, the screen shows both."""
import asyncio
import base64
import binascii
import contextlib
import hmac
import importlib
import io
import json
import pathlib
import socket
import tomllib

import numpy as np
from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from server import face, hero, worker

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCAL = {"127.0.0.1", "::1", "localhost"}
MAX_UPLOAD = 8 * 2**20


def load_config(root=ROOT):
    return tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))


def decode_image(data_url):
    """data:image/...;base64,... -> RGB array (EXIF-rotated, at most 1600 px), or ValueError."""
    if not isinstance(data_url, str) or len(data_url) > MAX_UPLOAD * 4 // 3 + 100:
        raise ValueError("Image missing or too large")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[-1], validate=True)
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except (binascii.Error, OSError, Image.DecompressionBombError) as e:
        raise ValueError("Not a readable image") from e
    img.thumbnail((1600, 1600))
    return np.asarray(img)


def create_app(cfg, root=ROOT, outputs=None):
    outputs = outputs or root / "outputs"
    keep = bool(cfg["server"].get("keep_photos", True))
    db = worker.DB(outputs / "demo3.db" if keep else None)
    hub = None

    @contextlib.asynccontextmanager
    async def lifespan(app):
        nonlocal hub
        faces = await asyncio.to_thread(face.load, cfg, root)
        hero_ = await asyncio.to_thread(hero.Hero, cfg, root, faces)
        mod = importlib.import_module(f"server.backend_{cfg['server']['backend']}")
        backend = await asyncio.to_thread(mod.Backend, cfg, root)
        if hasattr(backend, "warmup"):
            await asyncio.to_thread(backend.warmup)
        hub = app.state.hub = worker.Hub(cfg, backend, hero_, db)
        hub.faces = faces
        task = asyncio.create_task(worker.run(hub))
        print("Ready.")
        if cfg["server"].get("open_browser"):
            import webbrowser
            port = cfg["server"]["port"]
            webbrowser.open(f"http://localhost:{port}/screen")
            webbrowser.open(f"http://localhost:{port}/")
        yield
        task.cancel()
        db.con.close()

    app = FastAPI(lifespan=lifespan)
    web = root / "web"
    for url, file in (("/", "booth.html"), ("/booth", "booth.html"), ("/screen", "screen.html")):
        app.add_api_route(url, (lambda f: lambda: FileResponse(web / f))(file), include_in_schema=False)
    app.add_api_route("/hero.jpg", lambda: FileResponse(root / cfg["hero"]["sheet"]), include_in_schema=False)
    app.mount("/web", StaticFiles(directory=web), name="web")

    def trusted(request: Request, key: str | None):
        """The booth runs on this PC; anything else needs the admin key."""
        if request.client and request.client.host in LOCAL:
            return True
        return key is not None and hmac.compare_digest(key.encode(), str(cfg["server"]["admin_key"]).encode())

    def require(request, key):
        if not trusted(request, key):
            raise HTTPException(403, "Booth controls work on the demo PC, or with the admin key")

    def err(code, msg):
        return JSONResponse({"error": msg}, status_code=code)

    @app.get("/img/{pair_id}/{name}")
    async def image(pair_id: str, name: str, request: Request, key: str | None = None):
        pair = hub.find(pair_id)
        data = pair and (not pair["hidden"] or trusted(request, key)) and db.image(pair_id, name)
        if not data:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/live/{ticket}.jpg")
    async def live(ticket: int):
        """The photo of a person still waiting or being drawn (not stored yet)."""
        job = next((j for j in hub.jobs + [hub.current] if j and j["ticket"] == ticket), None)
        if not job:
            raise HTTPException(404)
        return Response(job["jpeg"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/capture")
    async def capture(request: Request, body: dict = Body(default={}), x_admin_key: str | None = Header(None)):
        require(request, x_admin_key)
        if len(hub.jobs) >= cfg["server"]["queue_max"]:
            return err(503, "Queue full, wait a moment")
        try:
            rgb = await asyncio.to_thread(decode_image, body.get("image"))
            f = await asyncio.to_thread(hub.faces.analyse, rgb)
        except (ValueError, face.NoFace) as e:
            return err(400, str(e))
        who = body.get("who") if body.get("who") in hub.hero.who else hub.hero.who[0]
        job = {"ticket": hub.next_ticket, "rgb": rgb, "face": f, "who": who,
               "jpeg": await asyncio.to_thread(worker.selfie_jpeg, rgb, f["box"])}
        hub.next_ticket += 1
        hub.jobs.append(job)
        hub.wake.set()
        hub.push_state()
        return {"ticket": job["ticket"], "position": len(hub.jobs)}

    @app.get("/api/state")
    async def state(request: Request, key: str | None = None, x_admin_key: str | None = Header(None)):
        show_all = trusted(request, x_admin_key or key)
        pairs = [p for p in reversed(hub.recent) if show_all or not p["hidden"]]
        return {**hub.state(), "recent": pairs[:24], "keep_photos": keep}

    @app.get("/api/events")
    async def events(request: Request):
        q = asyncio.Queue()
        hub.subscribers.add(q)

        async def stream():
            try:
                yield f"data: {json.dumps({'type': 'state', **hub.state()})}\n\n"
                while True:
                    try:
                        yield f"data: {json.dumps(await asyncio.wait_for(q.get(), 15))}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                hub.subscribers.discard(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def admin(path):
        def wrap(fn):
            async def handler(request: Request, body: dict = Body(default={}),
                              x_admin_key: str | None = Header(None)):
                require(request, x_admin_key)
                result = fn(body) or {}
                hub.push_state()
                return {"ok": True, **result}
            app.add_api_route(f"/api/admin/{path}", handler, methods=["POST"])
            return fn
        return wrap

    @admin("pause")
    def _pause(body):
        hub.paused = True

    @admin("resume")
    def _resume(body):
        hub.paused = False
        hub.wake.set()

    @admin("clear")
    def _clear(body):
        dropped, hub.jobs = hub.jobs, []
        for j in dropped:
            hub.broadcast({"type": "error", "ticket": j["ticket"], "message": "Queue cleared"})
        return {"dropped": len(dropped)}

    def get_pair(body):
        pair = hub.find(body.get("id"))
        if not pair:
            raise HTTPException(404, "No such result")
        return pair

    @admin("hide")
    def _hide(body):
        pair = get_pair(body)
        pair["hidden"] = bool(body.get("hidden", True))
        db.update(pair)
        hub.broadcast({"type": "update", "pair": pair})

    @admin("delete")
    def _delete(body):
        pair = get_pair(body)
        hub.recent.remove(pair)
        db.delete(pair["id"])
        hub.broadcast({"type": "removed", "id": pair["id"]})

    @admin("delete_all")
    def _delete_all(body):
        n, hub.recent = len(hub.recent), []
        db.delete()
        hub.broadcast({"type": "removed", "id": None})
        return {"deleted": n}

    return app


def lan_ips():
    ips = set()
    with contextlib.suppress(OSError):
        ips |= {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main():
    import uvicorn
    cfg = load_config()
    host, port = cfg["server"]["host"], cfg["server"]["port"]
    print(f"\n  booth   http://localhost:{port}/        (on this PC: it uses the webcam)"
          f"\n  screen  http://localhost:{port}/screen  (drag to the projector, press F11)")
    if host == "0.0.0.0":
        for ip in lan_ips():
            print(f"  screen from another device: http://{ip}:{port}/screen")
    print("\nLoading models...")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
