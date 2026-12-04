"""The hero base portrait and the face composite that the image model repaints.

The neutral bust is cut from the character sheet and padded to a square. The person's face is aligned
onto the hero's face by its five landmarks, blended in with a soft oval, and the hero's translucent
visor is laid back over it. The image model then repaints this composite in the sheet's style, so the
person's beard, skin tone and face shape survive while the costume, visor and painting style stay.

    python -m server.hero selfie.jpg     # writes outputs/composite.png (no GPU needed)
"""
import pathlib

import numpy as np
from PIL import Image


class Hero:
    def __init__(self, cfg, root, faces):
        import cv2
        self.cv2 = cv2
        h, g = cfg["hero"], cfg["generation"]
        self.size = int(g.get("size", 1024))
        self.visor = float(h.get("visor", 0.8))
        self.visor_after = float(h.get("visor_after", 0.5))
        self.prompt_tpl = h["prompt"]
        self.who = list(h.get("who", ["person"]))
        sheet = Image.open(pathlib.Path(root) / h["sheet"]).convert("RGB")
        crop = sheet.crop(tuple(h["box"]))
        side = max(crop.size)
        sq = Image.new("RGB", (side, side), tuple(h.get("background", [255, 255, 255])))
        sq.paste(crop, ((side - crop.width) // 2, side - crop.height))  # bust sits on the bottom edge
        self.base = sq.resize((self.size, self.size), Image.LANCZOS)
        self.base_np = np.asarray(self.base).astype(np.float32)

        # The painted face is found like a photo one, at a lower confidence threshold.
        _, self.lm, _ = faces.detect(np.asarray(self.base), threshold=0.3)
        self.eye = float(np.linalg.norm(self.lm[1] - self.lm[0]))
        c = self.lm.mean(0)
        oval = np.zeros((self.size, self.size), np.float32)
        cv2.ellipse(oval, (int(c[0]), int(c[1] + 0.25 * self.eye)),
                    (int(1.15 * self.eye), int(1.6 * self.eye)), 0, 0, 360, 1.0, -1)
        self.oval = cv2.GaussianBlur(oval, (0, 0), self.eye * 0.15)[..., None]
        visor = self._visor()
        self.visor_mask = visor * self.visor
        self.visor_glass = visor * self.visor_after
        # flat visor colour: blending the sheet's pixels would also bring back the hero's own eyes
        self.visor_tint = self.base_np[visor[..., 0] > 0.5].mean(0) if (visor > 0.5).any() else np.array([60, 140, 210.0])

    def _visor(self):
        """The visor's blue pixels in a box around the eyes, smoothed."""
        r, g, b = (self.base_np[..., i] for i in range(3))
        blue = ((b > r + 25) & (b > g + 5)).astype(np.float32)
        box = np.zeros_like(blue)
        e, lm = self.eye, self.lm
        box[int(lm[:2, 1].min() - 0.5 * e):int(lm[:2, 1].max() + 0.45 * e),
            int(lm[0, 0] - 1.3 * e):int(lm[1, 0] + 1.3 * e)] = 1
        m = self.cv2.morphologyEx(blue * box, self.cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        return self.cv2.GaussianBlur(m, (0, 0), 3)[..., None]

    def finish(self, img: Image.Image) -> Image.Image:
        """Lay the hero's visor over the generated image as translucent glass: the model sometimes paints
        it away, and img2img keeps the geometry, so the sheet's visor still lines up."""
        if self.visor_after <= 0:
            return img
        out = np.asarray(img.convert("RGB").resize((self.size, self.size))).astype(np.float32)
        out = out * (1 - self.visor_glass) + self.visor_tint * self.visor_glass
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))

    def prompt(self, who=None):
        return self.prompt_tpl.format(who=who if who in self.who else self.who[0])

    def composite(self, selfie: np.ndarray, lm: np.ndarray) -> Image.Image:
        cv2 = self.cv2
        m, _ = cv2.estimateAffinePartial2D(lm, self.lm, method=cv2.LMEDS)
        warped = cv2.warpAffine(selfie, m, (self.size, self.size), borderMode=cv2.BORDER_REPLICATE)
        out = warped * self.oval + self.base_np * (1 - self.oval)
        out = out * (1 - self.visor_mask) + self.base_np * self.visor_mask
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    import sys
    import tomllib
    from server import face
    root = pathlib.Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    faces = face.load(cfg, root)
    hero = Hero(cfg, root, faces)
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    hero.base.save(out / "hero_base.png")
    print("hero face landmarks", hero.lm.round().tolist(), "-> outputs/hero_base.png")
    if len(sys.argv) > 1:
        rgb = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
        _, lm, _ = faces.detect(rgb)
        hero.composite(rgb, lm).save(out / "composite.png")
        print("-> outputs/composite.png")
