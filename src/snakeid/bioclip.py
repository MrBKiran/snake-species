"""BioCLIP 2 (ViT-L/14, MIT licence) through open_clip, loaded from a local folder so nothing is fetched at run time.

Get the folder once (about 1.7 GB):
  hf download imageomics/bioclip-2 open_clip_model.safetensors open_clip_config.json tokenizer.json \
      tokenizer_config.json vocab.json merges.txt special_tokens_map.json --local-dir models/bioclip-2
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

WEIGHTS = "open_clip_model.safetensors"


class BioClip:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        import open_clip
        import torch

        path = Path(model_dir)
        if not (path / WEIGHTS).is_file():
            raise FileNotFoundError(f"{path / WEIGHTS} is missing; see snakeid/bioclip.py for the download command")
        source = f"local-dir:{path.resolve().as_posix()}"
        model, _, self.preprocess = open_clip.create_model_and_transforms(source, device=device)
        self.model = model.eval()
        self.tokenizer = open_clip.get_tokenizer(source)
        self.torch, self.device, self.batch_size = torch, device, 8
        self.logit_scale = float(model.logit_scale.exp().item())
        self.name = f"bioclip-2:{(path / WEIGHTS).stat().st_size}"

    def _autocast(self):
        kind = "cuda" if self.device.startswith("cuda") else "cpu"
        return self.torch.autocast(kind, enabled=kind == "cuda")

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Unit embeddings, one row per photo. Phone photos are turned upright first (EXIF orientation)."""
        rows = []
        with self.torch.inference_mode(), self._autocast():
            for start in range(0, len(images), self.batch_size):
                chosen = images[start : start + self.batch_size]
                batch = self.torch.stack([self.preprocess(ImageOps.exif_transpose(i).convert("RGB")) for i in chosen])
                rows.append(self.model.encode_image(batch.to(self.device), normalize=True).float().cpu().numpy())
        return np.concatenate(rows)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        rows = []
        with self.torch.inference_mode(), self._autocast():
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenizer(texts[start : start + batch_size]).to(self.device)
                rows.append(self.model.encode_text(tokens, normalize=True).float().cpu().numpy())
        return np.concatenate(rows)
