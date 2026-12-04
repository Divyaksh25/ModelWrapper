"""Face finding and identity embedding, without the insightface package (it needs a C++ compiler on Windows).

YuNet (OpenCV) finds the face and five landmarks; the face is aligned to the standard 112x112 ArcFace
template and ArcFace (buffalo_l w600k_r50, ONNX on the CPU) turns it into the 512-number identity vector
IP-Adapter FaceID was trained on. This mirrors insightface's FaceAnalysis + norm_crop.

    python -m server.face photo.jpg     # prints what it finds
"""
import os
import pathlib
import threading

import numpy as np

# insightface arcface_dst: eye (image left), eye (image right), nose tip, mouth corners
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class NoFace(ValueError):
    pass


class FaceEncoder:
    def __init__(self, detector: pathlib.Path, arcface: pathlib.Path):
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        import cv2
        import onnxruntime as ort
        self.cv2 = cv2
        self.lock = threading.Lock()
        self.det = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), 0.7, 0.3, 5000)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.rec = ort.InferenceSession(str(arcface), opts, providers=["CPUExecutionProvider"])
        self.rec_input = self.rec.get_inputs()[0].name

    def detect(self, rgb: np.ndarray, threshold=0.7):
        """Largest face as (box x,y,w,h, landmarks 5x2, score), or raise NoFace."""
        h, w = rgb.shape[:2]
        bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
        with self.lock:  # one detector object, used from several threads
            self.det.setInputSize((w, h))
            self.det.setScoreThreshold(threshold)
            _, faces = self.det.detect(bgr)
        if faces is None or not len(faces):
            raise NoFace("No face found. Look at the camera, good light, nothing covering the face.")
        f = max(faces, key=lambda r: r[2] * r[3])
        box = f[:4]
        if box[2] < 0.08 * w:
            raise NoFace("Face too small. Step closer to the camera.")
        lm = f[4:14].reshape(5, 2).astype(np.float32)
        # YuNet: right eye, left eye (of the person), nose, right mouth, left mouth = image left first
        return box, lm, float(f[14])

    def align(self, rgb, lm):
        m, _ = self.cv2.estimateAffinePartial2D(lm, ARCFACE_DST, method=self.cv2.LMEDS)
        return self.cv2.warpAffine(rgb, m, (112, 112), borderValue=0)

    def embedding(self, rgb, lm):
        """Unit-length 512-d ArcFace vector of the face at these landmarks."""
        crop = self.align(rgb, lm).astype(np.float32)
        blob = ((crop - 127.5) / 127.5).transpose(2, 0, 1)[None]  # RGB, NCHW, [-1, 1] like insightface
        v = self.rec.run(None, {self.rec_input: blob})[0][0]
        return v / np.linalg.norm(v)

    def analyse(self, rgb: np.ndarray):
        """{box, lm, vec} for the largest face, or raise NoFace."""
        box, lm, _ = self.detect(rgb)
        return {"box": box, "lm": lm, "vec": self.embedding(rgb, lm)}


def load(cfg, root):
    m = cfg["models"]
    d = pathlib.Path(root) / m.get("dir", "models")
    return FaceEncoder(d / m["face_detector"], d / m["arcface"])


if __name__ == "__main__":
    import sys
    import tomllib
    from PIL import Image
    root = pathlib.Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    enc = load(cfg, root)
    vecs = []
    for p in sys.argv[1:]:
        try:
            f = enc.analyse(np.asarray(Image.open(p).convert("RGB")))
            vecs.append(f["vec"])
            print(p, "face at", [int(x) for x in f["box"]])
        except NoFace as e:
            print(p, e)
    for i in range(1, len(vecs)):
        print(f"similarity 1 vs {i + 1}: {float(vecs[0] @ vecs[i]):.3f}  (same person is usually > 0.4)")
