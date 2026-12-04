"""SDXL-Lightning img2img + IP-Adapter FaceID on a CUDA GPU: repaints the face composite as the hero."""
import logging
import re
import threading

from server import models

log = logging.getLogger(__name__)


def cudnn_fp16_ok(torch):
    """Some cuDNN builds give NaN for fp16 convs on GTX 16xx cards (all-black images). Probe once."""
    x = torch.randn(1, 320, 64, 64, device="cuda", dtype=torch.float16)
    w = torch.randn(320, 320, 3, 3, device="cuda", dtype=torch.float16) * 0.02
    return bool(torch.isfinite(torch.nn.functional.conv2d(x, w, padding=1)).all())


class Backend:
    def __init__(self, cfg, root):
        import torch
        from diffusers import (AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline,
                               StableDiffusionXLPipeline, UNet2DConditionModel)
        from safetensors.torch import load_file

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available (check the NVIDIA driver)")
        gone = models.missing(cfg, root)
        if gone:
            raise RuntimeError(f"models missing, run setup.bat: {gone}")
        g, m = cfg["generation"], cfg["models"]
        self.strength = float(g.get("strength", 0.75))
        self.face_scale = float(g.get("face_scale", 1.0))
        self.lock = threading.Lock()
        self.torch = torch
        fp16 = torch.float16
        if not cudnn_fp16_ok(torch):
            log.warning("cuDNN returns NaN for fp16 convolutions on this GPU: cuDNN disabled")
            torch.backends.cudnn.enabled = False
        vram = torch.cuda.get_device_properties(0).total_memory
        low_vram = vram < 6 * 2**30
        # 6-8.5 GB cards (RTX 4060 / 5060 Ti 8 GB, also driving the display): UNet + text encoders overflow
        # and Windows silently spills into shared memory (~20x slower). Run the text encoders on the CPU.
        cpu_text = not low_vram and vram <= 8.5 * 2**30

        base = models.repo_dir(cfg, root, "base")
        vae = AutoencoderKL.from_pretrained(models.repo_dir(cfg, root, "vae"), dtype=fp16)
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base / "unet")).to(fp16)
        # Load on the CPU; moving to CUDA once avoids holding two UNet copies on the card.
        unet.load_state_dict(load_file(models.repo_dir(cfg, root, "lightning_repo") / m["lightning_unet"], device="cpu"))
        full = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, vae=vae, dtype=fp16, variant="fp16")
        step = re.search(r"(\d+)step", m["lightning_unet"])
        self.steps = int(step.group(1)) if step else 4  # Lightning UNets are distilled for a fixed step count
        sched = EulerDiscreteScheduler.from_config(full.scheduler.config, timestep_spacing="trailing")
        if cpu_text or low_vram:
            full.text_encoder.to(torch.float32)  # fp32 on the CPU: fp16 CPU kernels are slow or missing
            full.text_encoder_2.to(torch.float32)
            self.enc = full
            encoders = dict(text_encoder=None, text_encoder_2=None)
        else:
            self.enc = None
            encoders = dict(text_encoder=full.text_encoder, text_encoder_2=full.text_encoder_2)
        pipe = StableDiffusionXLImg2ImgPipeline(
            vae=full.vae, unet=full.unet, scheduler=sched, tokenizer=full.tokenizer,
            tokenizer_2=full.tokenizer_2, requires_aesthetics_score=False, **encoders)
        pipe.load_ip_adapter(str(models.repo_dir(cfg, root, "faceid_repo", "dir")), subfolder="",
                             weight_name=m["faceid"], image_encoder_folder=None)
        pipe.set_ip_adapter_scale(self.face_scale)
        if low_vram:
            log.warning("GPU under 6 GB: using sequential CPU offload (slow)")
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")
            torch.cuda.empty_cache()
        if vram <= 8.5 * 2**30:
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def generate(self, init, prompt, face_vec, seed):
        torch = self.torch
        with self.lock, torch.inference_mode():
            if self.enc is None:
                text = {"prompt": prompt}
            else:
                e = self.enc.encode_prompt(prompt, device="cpu", do_classifier_free_guidance=False)
                text = {"prompt_embeds": e[0].to("cuda", torch.float16),
                        "pooled_prompt_embeds": e[2].to("cuda", torch.float16)}
            ident = torch.as_tensor(face_vec, dtype=torch.float16, device="cuda").reshape(1, 1, -1)
            return self.pipe(
                **text, image=init, strength=self.strength, num_inference_steps=self.steps,
                guidance_scale=0.0, ip_adapter_image_embeds=[ident],
                generator=torch.Generator("cuda").manual_seed(int(seed)),
            ).images[0]

    def warmup(self):
        import numpy as np
        from PIL import Image
        self.generate(Image.new("RGB", (1024, 1024), (200, 180, 160)), "a portrait", np.ones(512) / 512**0.5, 1)
