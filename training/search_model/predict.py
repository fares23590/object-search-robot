"""Run the search model the way the Pi will: numpy + onnxruntime only, no PyTorch.

Usage (example with 3 made-up frontiers):
    python predict.py --model checkpoints/search_model.onnx
"""
import argparse

import numpy as np
import onnxruntime as ort

from features import FEATURES

CONFIDENCE_FALLBACK = 0.6


class SearchModel:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def choose(self, frontiers):
        """frontiers: (k, n_features) array -> (best index, confidence, ask_gemini)."""
        x = np.asarray(frontiers, dtype=np.float32)
        scores = self.sess.run(None, {"features": x})[0]
        p = np.exp(scores - scores.max())
        p /= p.sum()
        best = int(p.argmax())
        return best, float(p[best]), bool(p[best] < CONFIDENCE_FALLBACK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/search_model.onnx")
    args = ap.parse_args()
    model = SearchModel(args.model)

    # dist, size, area, hint, turn, seen, visits
    frontiers = [
        [1.0, 0.8, 2.0, 0.05, 0.3, 0.7, 1],   # near, but already looked at
        [3.5, 1.5, 9.0, 0.80, 1.2, 0.1, 0],   # far, but a table is there
        [2.0, 1.0, 4.0, 0.20, 2.5, 0.2, 0],   # behind the robot
    ]
    best, conf, ask = model.choose(frontiers)
    print("features:", ", ".join(FEATURES))
    print(f"go to frontier {best} (confidence {conf:.0%}){' -> ask Gemini' if ask else ''}")


if __name__ == "__main__":
    main()
