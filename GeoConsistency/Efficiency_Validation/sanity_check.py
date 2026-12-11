
import time
import torch
import psutil

from functools import partial
from torch import nn

from models.R2Former_cpu import R2Former
from models.GAViT_cpu import R2Former as GAViT

torch.manual_seed(42)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

DEVICE = torch.device("cpu")

CONFIGS = [
    {
        "name": "R2Former",
        "model": R2Former,
        "num_local": 500,
        "num_corr": 5,
        "depth": 6,
    },
    {
        "name": "GAViT basic_1",
        "model": GAViT,
        "num_local": 250,
        "num_corr": 3,
        "depth": 2,
    },
]


def test_model(config):
    print("\n" + "=" * 60)
    print("Model:", config["name"])
    print("Local patches:", config["num_local"])
    print("Num corr:", config["num_corr"])

    n = config["num_local"]

    model = config["model"](
        img_size=(224, 224),
        decoder_embed_dim=32,
        decoder_depth=config["depth"],
        decoder_num_heads=4,
        decoder_mlp_ratio=4.,
        decoder_norm_layer=partial(
            nn.LayerNorm, eps=1e-6
        ),
        embed_dim=32,
        num_classes=2,
        num_patches=2 * n,
        input_dim=256,
        num_corr=config["num_corr"],
    ).to(DEVICE).eval()

    params = sum(
        p.numel() for p in model.parameters()
    )

    print("Parameters:", params)

    # Synthetic global descriptors
    x_global = torch.randn(1, 256)
    y_global = torch.randn(1, 256)

    # Coordinates + attention + local descriptors
    x_local = torch.cat([
        torch.rand(1, n, 3),
        torch.randn(1, n, 128),
    ], dim=-1)

    y_local = torch.cat([
        torch.rand(1, n, 3),
        torch.randn(1, n, 128),
    ], dim=-1)

    print("Global input:", x_global.shape)
    print("Local input:", x_local.shape)

    with torch.inference_mode():
        start = time.perf_counter()

        local_score, final_score = model(
            x_global,
            x_local,
            y_global,
            y_local,
        )

        elapsed = time.perf_counter() - start

    print("Local score shape:", local_score.shape)
    print("Final score shape:", final_score.shape)
    print("Local score:", local_score)
    print("Final score:", final_score)

    assert local_score.shape == (1, 2)
    assert final_score.shape == (1,)
    assert torch.isfinite(local_score).all()
    assert torch.isfinite(final_score).all()

    print(f"Forward time: {elapsed * 1000:.3f} ms")
    print("Forward test: PASSED")


if __name__ == "__main__":
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)
    print("Threads:", torch.get_num_threads())

    print(
        "Available RAM:",
        round(
            psutil.virtual_memory().available / 1024**3,
            2
        ),
        "GB"
    )

    for config in CONFIGS:
        test_model(config)

    print("\nAll sanity checks passed.")

