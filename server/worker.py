"""Shared demo state, the SQLite store, and the single FIFO generation worker."""
import asyncio
import datetime
import io
import json
import random
import sqlite3
import time
import traceback

from PIL import Image


class DB:
    """Every result with its selfie and hero image (outputs/demo3.db, or memory only when keep_photos is off).

    Only the event loop thread touches the connection.
    """

    def __init__(self, path=None):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self.con.execute("""CREATE TABLE IF NOT EXISTS pairs (
            id TEXT PRIMARY KEY, created TEXT, data TEXT, selfie BLOB, hero BLOB)""")

    def pairs(self):
        return [json.loads(d) for (d,) in self.con.execute("SELECT data FROM pairs ORDER BY created, rowid")]

    def add(self, pair, selfie, hero):
        with self.con:
            self.con.execute("INSERT INTO pairs VALUES (?, ?, ?, ?, ?)",
                             (pair["id"], pair["created"], json.dumps(pair), selfie, hero))

    def update(self, pair):
        with self.con:
            self.con.execute("UPDATE pairs SET data = ? WHERE id = ?", (json.dumps(pair), pair["id"]))

    def delete(self, pair_id=None):
        with self.con:
            if pair_id is None:
                self.con.execute("DELETE FROM pairs")
            else:
                self.con.execute("DELETE FROM pairs WHERE id = ?", (pair_id,))
        self.con.execute("VACUUM")  # really drop the image bytes from the file

    def image(self, pair_id, name):
        if name not in ("selfie", "hero"):
            return None
        row = self.con.execute(f"SELECT {name} FROM pairs WHERE id = ?", (pair_id,)).fetchone()
        return row and row[0]


class Hub:
    """Everything the HTTP layer and the worker share. One instance per app."""

    def __init__(self, cfg, backend, hero, db):
        self.cfg, self.backend, self.hero, self.db = cfg, backend, hero, db
        self.jobs = []          # waiting: {ticket, rgb, jpeg, face, who}
        self.current = None
        self.recent = db.pairs()
        self.next_ticket = max((p["ticket"] for p in self.recent), default=0) + 1
        self.paused = False
        self.seconds = None     # last generation time, shown on the booth
        self.subscribers = set()
        self.wake = asyncio.Event()

    def broadcast(self, event):
        for q in self.subscribers:
            q.put_nowait(event)

    def state(self):
        return {
            "paused": self.paused, "who": self.hero.who, "seconds": self.seconds,
            "queue": [{"ticket": j["ticket"], "position": i + 1} for i, j in enumerate(self.jobs)],
            "current": self.current and self.current["ticket"],
        }

    def push_state(self):
        self.broadcast({"type": "state", **self.state()})

    def find(self, pair_id):
        return next((p for p in self.recent if p["id"] == pair_id), None)


def jpeg(img, quality=90):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def selfie_jpeg(rgb, box):
    """A square crop around the face for the screen, so selfie and hero frame the same way."""
    img = Image.fromarray(rgb)
    x, y, w, h = (float(v) for v in box)
    side = min(max(w, h) * 2.6, img.width, img.height)
    cx, cy = x + w / 2, y + h * 0.62
    left = min(max(cx - side / 2, 0), img.width - side)
    top = min(max(cy - side / 2, 0), img.height - side)
    return jpeg(img.crop((int(left), int(top), int(left + side), int(top + side))).resize((768, 768)))


async def run(hub):
    while True:
        while hub.paused or not hub.jobs:
            hub.wake.clear()
            await hub.wake.wait()
        hub.current = hub.jobs.pop(0)
        hub.push_state()
        try:
            pair = await process(hub, hub.current)
            hub.recent.append(pair)
            hub.broadcast({"type": "done", "pair": pair})
        except Exception as e:  # never let one job kill the worker
            traceback.print_exc()
            hub.broadcast({"type": "error", "ticket": hub.current["ticket"], "message": f"Something went wrong: {e}"})
        hub.current = None
        hub.push_state()


async def process(hub, job):
    ticket = job["ticket"]
    now = datetime.datetime.now()
    pid = f"{now:%Y%m%d-%H%M%S}-{ticket}"
    seed = int(hub.cfg["generation"].get("seed") or random.randint(1, 2**31 - 1))
    hub.broadcast({"type": "generating", "ticket": ticket})
    t = time.perf_counter()
    init = await asyncio.to_thread(hub.hero.composite, job["rgb"], job["face"]["lm"])
    prompt = hub.hero.prompt(job["who"])
    hero = await asyncio.to_thread(hub.backend.generate, init, prompt, job["face"]["vec"], seed)
    hero = await asyncio.to_thread(hub.hero.finish, hero)
    hub.seconds = round(time.perf_counter() - t, 1)
    pair = {"id": pid, "ticket": ticket, "who": job["who"], "seed": seed, "seconds": hub.seconds,
            "selfie_url": f"/img/{pid}/selfie", "hero_url": f"/img/{pid}/hero",
            "hidden": False, "created": now.isoformat(timespec="seconds")}
    hub.db.add(pair, job["jpeg"], await asyncio.to_thread(jpeg, hero, 92))
    return pair
