"""The web app on a Hugging Face ZeroGPU Space; space/deploy.py uploads it with everything it needs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src")]

import spaces  # noqa: E402  (ZeroGPU: must be imported before torch)
from huggingface_hub import snapshot_download  # noqa: E402

import app as ui  # noqa: E402  (app/app.py)
from snakeid.paths import MODELS_DIR, PROCESSED_DIR  # noqa: E402
from snakeid.predictor import load_predictor  # noqa: E402

snapshot_download(
    "imageomics/bioclip-2",
    local_dir=MODELS_DIR / "bioclip-2",
    allow_patterns=["open_clip_model.safetensors", "open_clip_config.json", "*token*", "vocab.json", "merges.txt"],
)
head = MODELS_DIR / "linear_head.npz"
assert head.is_file(), "the trained head was not uploaded"
predictor = load_predictor(PROCESSED_DIR, MODELS_DIR / "bioclip-2", "cuda", head)
predictor.encoder.encode_images = spaces.GPU(predictor.encoder.encode_images)  # a GPU is lent per photo only
ui.build_ui(predictor).launch(max_file_size="20mb", **ui.LOOK)
