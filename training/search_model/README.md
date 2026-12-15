# Search model

A small neural network (features → 64 → 64 → 1) that scores each frontier
(edge of the explored map) so the robot can pick where to search next.
It is trained on the laptop to copy a teacher's choices (knowledge distillation),
then exported to ONNX and run on the Pi with onnxruntime.

Right now the teacher is a hand-written rule with randomness (`make_dataset.py`),
so the whole pipeline works before the robot does. Later, Gemini's choices
from the simulator or the robot replace it, in the same `.npz` format.

## Files
| File | What it does |
| --- | --- |
| `features.py` | The 7 features describing one frontier (same on laptop and Pi) |
| `make_dataset.py` | Makes training decisions with the placeholder teacher |
| `model.py` | The network, with feature normalisation built in |
| `train.py` | Trains it and compares it with nearest-frontier and random choice |
| `export_onnx.py` | Exports to ONNX and checks it gives the same scores |
| `predict.py` | Runs the model like the Pi will: numpy + onnxruntime, no PyTorch |
| `visualise.py` | Draws decisions as pretend maps: teacher's pick, network's pick, confidence |

## Run (laptop, inside the project's virtual environment)
```bash
cd training/search_model
pip install onnxscript            # once, for the ONNX exporter
python make_dataset.py --n 20000
python train.py
python export_onnx.py
python predict.py
python visualise.py               # -> figures/search_decisions.png
```
`data/`, `checkpoints/` and `figures/` are not committed to Git.

## What to expect with the placeholder teacher
The teacher is deliberately noisy, so nothing can agree with it every time.
A simple check gave about 67% agreement on unseen decisions, against about 38%
for always picking the nearest frontier and about 16% for a random pick.
