# CLAUDE.md — hero booth summit demo

Guidance for working on this folder. Operator instructions live in `README.md`.

## What this is

A webcam booth at the demo PC. A person's photo is turned into the hero from `assets/hero_sheet.jpg` (yellow-and-blue painted superhero with a translucent visor) and the projector shows photo → hero side by side.

Pipeline per photo (`server/worker.py: process`):

1. `face.FaceEncoder.analyse`: YuNet (OpenCV) finds the largest face and 5 landmarks; ArcFace (buffalo_l `w600k_r50.onnx`, onnxruntime, CPU) gives the 512-d identity vector. Done at capture time so "no face" is answered immediately.
2. `hero.Hero.composite`: the face is aligned by its landmarks onto the hero bust (cut from the sheet by `[hero] box`, padded square), blended with a soft oval, and the hero's visor (its blue pixels near the eyes) is laid back over it at `[hero] visor`.
3. `backend_sdxl`: SDXL-Lightning 4-step UNet, **img2img** at `strength` 0.75 (= 3 steps), guidance 0, with **IP-Adapter FaceID SDXL** fed the ArcFace vector. ~3.5 s, 7.2 GB peak on the RTX 5060 Ti 8 GB.

Why the composite: plain FaceID on the untouched bust kept the hero's mustache and drifted skin tone (identity similarity ~0.45). Pasting the real face first carries beard, skin tone and face shape into the init image (~0.65–0.77). The FaceID LoRA was tried: slower (near the VRAM limit) and no better, so it is not used. FaceID Plus v2 would need the 2.5 GB CLIP ViT-H encoder, which does not fit beside everything else on 8 GB.

## Hard rules

- **Self-contained** except the SDXL weights, which are read from `[models] sdxl_dir` (default `../demo2/models`, shared to save 7 GB). Do not import code from demo2 or the parent repo; copy logic in.
- **Offline at runtime**: no CDN, no remote fonts, models loaded with `HF_HUB_OFFLINE=1`.
- **Real people's faces**: delete must really delete (`DB.delete` runs `VACUUM`); `keep_photos = false` must write nothing to disk (in-memory SQLite). Do not log or store embeddings.
- **No insightface package**: it needs a C++ compiler on Windows. `face.py` reproduces its detection-free part (norm_crop + ArcFace preprocessing) with OpenCV and onnxruntime.
- **8 GB VRAM**: text encoders run on the CPU (fp32) on 6–8.5 GB cards, as in demo2. Anything new on the GPU must fit under ~7.3 GB allocated, or Windows spills into shared memory and a 3.5 s image takes over a minute.
- No mentions of AI tools in code, comments, README or commit messages; no co-author or attribution trailers in commits.

## Layout

```
config.toml            every setting
server/app.py          FastAPI app, routes, startup, `python -m server.app`
server/worker.py       Hub (queue, SSE broadcast), single FIFO worker, SQLite store (DB)
server/face.py         YuNet + ArcFace (ONNX); `python -m server.face a.jpg b.jpg` prints similarity
server/hero.py         base portrait, landmarks, visor mask, composite(); `python -m server.hero photo.jpg`
server/models.py       model paths and `--download`
server/backend_sdxl.py Lightning img2img + IP-Adapter FaceID
server/backend_mock.py posterised composite after a delay (no GPU)
server/test_app.py     end-to-end self-check with the mock backend
server/testdata/       two synthetic (generated) test faces
web/                   booth.html/js (presenter, webcam), screen.html/js (projector), style.css, fonts, logo
outputs/demo3.db       results with both images as BLOBs (gitignored)
```

## Contracts

**Backend** (`server/backend_<name>.py`, chosen by `[server] backend`):

```python
class Backend:
    def __init__(self, cfg: dict, root: pathlib.Path): ...
    def generate(self, init: PIL.Image.Image, prompt: str, face_vec: np.ndarray, seed: int) -> PIL.Image.Image: ...
    def warmup(self) -> None: ...   # optional
```

**HTTP**: `POST /api/capture {image: dataURL, who}` → `{ticket, position}` or 400 (no face / bad image) / 403 / 503. `GET /api/state`, `GET /api/events` (SSE: `state`, `generating`, `done`, `error`, `update`, `removed`). `GET /img/{id}/{selfie|hero}`, `GET /live/{ticket}.jpg` (photo of a queued or in-progress job), `GET /hero.jpg`. Admin under `/api/admin/*`: `pause`, `resume`, `clear`, `hide {id, hidden}`, `delete {id}`, `delete_all`.

Capture and admin routes are allowed from localhost (the booth runs on the demo PC, and `getUserMedia` needs localhost or HTTPS anyway) or with header `X-Admin-Key`. Hidden results are not listed or served to other machines.

## Checks (run after a change)

```bash
python -W ignore -m server.test_app                          # mock backend, end to end
python -m server.face server/testdata/man.jpg server/testdata/woman.jpg
python -m server.hero server/testdata/man.jpg                # writes outputs/composite.png
```

## Known gaps

- Measured on the RTX 5060 Ti 8 GB with synthetic faces only; no real webcam photos yet.
- Glasses on the person fight with the visor; profile shots and heavy hats align poorly (YuNet landmarks).
- IP-Adapter FaceID and the insightface ArcFace weights are published for non-commercial research use. Check that the event use is acceptable.
