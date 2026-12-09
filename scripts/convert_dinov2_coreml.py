"""Convert the Mac learner's DINOv2-small encoder to Core ML for the iPhone app.

The phone then measures the same 384-dimensional CLS feature as `perception._encode`, so recognition
uses the reference calibration and memories taught on the phone and the Mac share one feature space.
This is developer-side provisioning (like `make setup`); the app never downloads a model.

Usage (coremltools is not a project dependency; install it anywhere and put it on PYTHONPATH):
    uv pip install --target /tmp/cml coremltools
    PYTHONPATH=/tmp/cml uv run --no-sync python scripts/convert_dinov2_coreml.py [--check IMAGE]

Writes ios/App/Models/DINOv2Small.mlpackage (gitignored).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ios/App/Models/DINOv2Small.mlpackage"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"  # the revision `make setup` provisions
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Encoder(torch.nn.Module):
    """RGB in [0, 1] at 224 × 224 → normalized CLS token, as `perception._encode` returns it."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, image):
        hidden = self.model(pixel_values=(image - self.mean) / self.std).last_hidden_state
        cls = hidden[:, 0]
        return cls / (cls.norm(dim=-1, keepdim=True) + 1e-8)


def main():
    import coremltools as ct
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path, help="compare Core ML and PyTorch features on this image")
    args = parser.parse_args()
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small", revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained("facebook/dinov2-small", revision=REVISION, local_files_only=True,
                                      attn_implementation="eager").eval()
    # The input size is fixed, so the interpolated position embeddings are a constant. Compute them
    # once with the model's own code and freeze them; the dynamic interpolation does not trace.
    embeddings = model.embeddings
    with torch.inference_mode():
        tokens = torch.zeros(1, 1 + (224 // 14) ** 2, model.config.hidden_size)
        fixed = embeddings.interpolate_pos_encoding(tokens, 224, 224).clone()
    embeddings.interpolate_pos_encoding = lambda *_args, **_kw: fixed
    encoder = Encoder(model).eval()
    example = torch.rand(1, 3, 224, 224)
    traced = torch.jit.trace(encoder, example)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=(1, 3, 224, 224), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="features")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
    )
    mlmodel.short_description = "DINOv2-small CLS features (facebook/dinov2-small, Apache-2.0), as Grounded Memory's Mac learner measures them."
    mlmodel.user_defined_metadata["encoder"] = "dinov2-small:" + REVISION
    mlmodel.user_defined_metadata["revision"] = REVISION
    OUT.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(OUT))
    print("wrote", OUT.relative_to(ROOT))
    if args.check:
        rgb = Image.open(args.check).convert("RGB")
        # The Mac pipeline: the processor resizes the short side to 256 and centre-crops 224.
        inputs = processor(images=rgb, return_tensors="pt")
        with torch.inference_mode():
            reference = model(**inputs).last_hidden_state[0, 0].numpy()
        reference /= np.linalg.norm(reference)
        pixels = inputs["pixel_values"][0].numpy() * np.array(STD)[:, None, None] + np.array(MEAN)[:, None, None]
        same_input = Image.fromarray((np.clip(pixels, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8))
        got = np.asarray(mlmodel.predict({"image": same_input})["features"]).reshape(-1)
        print(json.dumps(dict(cosine_to_pytorch=float(reference @ got / np.linalg.norm(got)), dims=int(got.shape[0]))))


if __name__ == "__main__":
    main()
