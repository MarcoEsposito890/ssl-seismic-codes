"""Parameters and multiply-accumulate operations (MAC) of the encoder for one window.

Counted: patch embedding, linear layers and attention products. Not counted: LayerNorm,
softmax, GELU, bias and positional additions, pooling.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sslseis import config  # noqa: E402
from sslseis.models import build_encoder  # noqa: E402


def encoder_macs(encoder) -> dict[str, int]:
    d, t = encoder.embed_dim, encoder.num_patches
    n = t + 1                                                   # patches + CLS
    layers = encoder.blocks.layers
    hidden = layers[0].linear1.out_features
    return {
        "patch embedding": encoder.n_channels * encoder.patch_size * d * t,
        "attention projections": len(layers) * 4 * d * d * n,   # Q, K, V, output
        "attention products": len(layers) * 2 * n * n * d,      # Q K^T and A V
        "feed-forward": len(layers) * 2 * d * hidden * n,
    }


def main() -> None:
    cfg = config.load_config()
    n_samples = int(round(cfg.data.window_seconds * cfg.data.sampling_rate))
    encoder = build_encoder(cfg, n_channels=len(cfg.data.component_order), n_samples=n_samples)
    macs = encoder_macs(encoder)
    print(f"{'parameters':28s}{encoder.n_parameters():>14,}")
    for name, value in macs.items():
        print(f"{'MAC, ' + name:28s}{value:>14,}")
    print(f"{'MAC, total':28s}{sum(macs.values()):>14,}")


if __name__ == "__main__":
    main()
