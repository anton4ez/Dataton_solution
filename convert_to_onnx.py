"""
Конвертация обученной модели в ONNX для инференса.

Использование:
    python convert_to_onnx.py \
        --checkpoint experiments/ecapa1024_aam/model_best.pt \
        --config configs/train_augmented.json \
        --output checkpoints/model_best.onnx \
        --chunk_seconds 6.0
"""

import argparse
import json
import os

import torch
import numpy as np

from src.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="checkpoints/model.onnx")
    parser.add_argument("--chunk_seconds", type=float, default=6.0)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    model = build_model(cfg, num_classes=None)
    state = torch.load(args.checkpoint, map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in state.items()
             if not k.startswith("classifier")}
    model.load_state_dict(state, strict=False)
    model.eval()

    sample_rate = cfg["sample_rate"]
    chunk_len = int(sample_rate * args.chunk_seconds)
    dummy_input = torch.randn(1, chunk_len)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        input_names=["waveform"],
        output_names=["embedding"],
        dynamic_axes={
            "waveform": {0: "batch_size", 1: "seq_len"},
            "embedding": {0: "batch_size"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"[INFO] ONNX model saved to {args.output}")

    # Verify
    import onnxruntime as ort
    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"waveform": dummy_input.numpy()})[0]
    print(f"[INFO] ONNX output shape: {out.shape} | L2-norm: {np.linalg.norm(out[0]):.4f}")


if __name__ == "__main__":
    main()
