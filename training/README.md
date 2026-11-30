# Training

All training runs on Google Colab or the laptop; trained models are exported to ONNX for the Pi. Model files are not committed (see .gitignore); keep them in Google Drive and note the version here.

| Folder | Model | Method |
| --- | --- | --- |
| `detector/` | Object detector | Fine-tune YOLOE on labelled photos; split by room |
| `rl_policy/` | Driving policy | PPO (Stable-Baselines3) in the 2D simulator |
| `search_model/` | Small search model | Distillation: a scorer network learns Gemini's choices (cross-entropy) |

## Model versions

| Date | Model | Version | Key result |
| --- | --- | --- | --- |
| | | | |
