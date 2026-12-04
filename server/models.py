"""Where the model files live, and fetching them.

    python -m server.models --download   # once, with internet; skips files already on disk
    python -m server.models              # lists what is present or missing

The SDXL weights are the ones demo2 uses ([models] sdxl_dir). If that folder already has them,
nothing is downloaded for SDXL.
"""
import pathlib

# Only what the pipeline loads: Lightning replaces the base UNet and the fp16-fix VAE replaces its VAE.
TEXT = ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors"]

# Face models that are not on the Hub under a stable repo as single files get a direct URL.
URLS = {
    "face_detector": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "arcface": "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
}


def repo_dir(cfg, root, key, where="sdxl_dir"):
    """<dir>/<org>--<name> for the repo id in cfg[models][key]."""
    m = cfg["models"]
    return pathlib.Path(root) / m.get(where, "models") / m[key].replace("/", "--")


def face_file(cfg, root, key):
    return pathlib.Path(root) / cfg["models"].get("dir", "models") / cfg["models"][key]


def plan(cfg, root):
    """[(local dir, repo, allow patterns, required files)] for the Hub downloads."""
    m = cfg["models"]
    return [
        (repo_dir(cfg, root, "base"), m["base"], TEXT + ["unet/config.json"],
         ["unet/config.json", "text_encoder/model.fp16.safetensors",
          "text_encoder_2/model.fp16.safetensors", "tokenizer/vocab.json"]),
        (repo_dir(cfg, root, "lightning_repo"), m["lightning_repo"], [m["lightning_unet"]], [m["lightning_unet"]]),
        (repo_dir(cfg, root, "vae"), m["vae"], ["config.json", "diffusion_pytorch_model.safetensors"],
         ["config.json", "diffusion_pytorch_model.safetensors"]),
        (repo_dir(cfg, root, "faceid_repo", "dir"), m["faceid_repo"], [m["faceid"]], [m["faceid"]]),
    ]


def missing(cfg, root, face_only=False):
    out = [str(face_file(cfg, root, k)) for k in URLS if not face_file(cfg, root, k).is_file()]
    if not face_only:
        out += [str(d / f) for d, _, _, req in plan(cfg, root) for f in req if not (d / f).is_file()]
    return out


def download(cfg, root):
    import urllib.request
    from huggingface_hub import snapshot_download
    for d, repo, allow, req in plan(cfg, root):
        if all((d / f).is_file() for f in req):
            print(f"{repo}: already in {d}")
            continue
        print(f"Downloading {repo} -> {d}")
        snapshot_download(repo, local_dir=d, allow_patterns=allow)
    for key, url in URLS.items():
        f = face_file(cfg, root, key)
        if f.is_file():
            print(f"{f.name}: already there")
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {f.name}")
        tmp = f.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(f)
    gone = missing(cfg, root)
    if gone:
        raise SystemExit(f"still missing: {gone}")
    print("All models present.")


if __name__ == "__main__":
    import sys
    import tomllib
    root = pathlib.Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    if "--download" in sys.argv:
        download(cfg, root)
    else:
        gone = missing(cfg, root)
        print("\n".join(f"missing: {g}" for g in gone) or "All models present.")
