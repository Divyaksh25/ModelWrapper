"""No-GPU stand-in: returns the face composite with a posterised 'painted' look after a delay."""
import time

from PIL import ImageFilter, ImageOps


class Backend:
    def __init__(self, cfg, root):
        self.delay = float(cfg["generation"].get("mock_delay", 1.5))

    def generate(self, init, prompt, face_vec, seed):
        time.sleep(self.delay)
        return ImageOps.posterize(init.filter(ImageFilter.ModeFilter(7)), 4)
