"""Export the trained network to ONNX for the Pi, and check the export.

Usage:
    python export_onnx.py --ckpt checkpoints/search_model.pt --out checkpoints/search_model.onnx
"""
import argparse

import numpy as np
import onnxruntime as ort
import torch

from features import N_FEATURES
from model import FrontierScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/search_model.pt")
    ap.add_argument("--out", default="checkpoints/search_model.onnx")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["state_dict"]
    model = FrontierScorer(N_FEATURES, sd["mean"], sd["std"])
    model.load_state_dict(sd)
    model.eval()

    x = torch.rand(5, N_FEATURES) * 3   # 5 example frontiers; the real number can vary
    try:
        # newer PyTorch exporter (needs: pip install onnxscript)
        n = torch.export.Dim("n_frontiers", min=1, max=256)
        torch.onnx.export(model, (x,), args.out, input_names=["features"],
                          output_names=["scores"], dynamic_shapes={"x": {0: n}}, dynamo=True)
    except Exception as e:  # fall back to the older exporter
        print(f"new exporter failed ({type(e).__name__}), using the older one")
        torch.onnx.export(model, (x,), args.out, input_names=["features"],
                          output_names=["scores"], opset_version=17,
                          dynamic_axes={"features": {0: "n"}, "scores": {0: "n"}}, dynamo=False)

    # check: ONNX Runtime must give the same scores as PyTorch, for any number of frontiers
    sess = ort.InferenceSession(args.out)
    for k in (1, 7, 16):
        xk = torch.rand(k, N_FEATURES) * 3
        ref = model(xk).detach().numpy()
        out = sess.run(None, {"features": xk.numpy()})[0]
        print(f"{k:2d} frontiers: max difference {np.abs(ref - out).max():.2e}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
