# 2D driving simulator (navsim)

A Gymnasium environment for training the RL driving policy: random rooms with
furniture, a simulated 36-ray lidar, and tracked (skid-steer) motion. A PPO
policy from Stable-Baselines3 learns to drive to a goal without crashing.

## What is simulated
| Part | Model | Randomised each episode |
| --- | --- | --- |
| Room | 4–8 m walls, 3–8 box obstacles; goal always reachable (grid flood fill) | layout |
| Lidar | 36 rays (every 10°), 6 m range, noise and dropouts | noise 5–30 mm |
| Robot | 0.15 m radius, 0.4 m/s, 2 rad/s, acceleration limits | motor gain ±20%, turn slip 0–30%, 0–200 ms delay |

Randomising the physics each episode (domain randomisation) makes the policy
robust, so it is more likely to work on the real robot.

## Policy input and output
- **Observation (41):** 36 lidar ranges, goal distance, sin/cos of goal bearing, current speed and turn rate
- **Action (2):** forward speed and turn-rate commands, each -1..1
- **Reward:** +10 per metre closer to the goal, +10 on arrival, -10 on a crash,
  -0.01 per step, small penalties for getting within 35 cm of obstacles and for jerky commands

## Install (inside the project's virtual environment)
```bash
pip install -r requirements-navsim.txt
```

## Run (from this sim/ folder)
```bash
python watch.py --random                  # what an untrained robot does
python watch.py --baseline                # the classical hand-written controller
python train.py --steps 50000 --name quicktest              # quick check, a few minutes
python train.py --steps 1000000 --name ppo_v1 --watch 50000 # real run, test drive every 50k steps
python watch.py --model runs/ppo_v1/best_model.zip
python evaluate.py --model runs/ppo_v1/best_model.zip --episodes 100
python watch.py --model runs/ppo_v1/best_model.zip --gif figures/ppo_v1.gif --episodes 3
```
## Graphics
| Command | Makes |
| --- | --- |
| `python watch.py ...` | Live window: room, lidar rays and hits, path, and a dashboard with speeds, left/right track speeds, reward, a lidar radar view and this episode's physics |
| `python figures.py --run ppo_v1` | `figures/ppo_v1_learning.png` (success rate and drive time during training), `ppo_v1_comparison.png` (outcomes of PPO vs baseline vs random, needs `evaluate.py` first), `ppo_v1_paths.png` (both drivers' paths on the same rooms) |
| `python compare.py --model runs/ppo_v1/best_model.zip` | `figures/compare.gif`: PPO and the baseline driving the same rooms side by side; use `--out figures/compare.mp4` for a sharper video |

If no window opens (WSL without a display), use `--gif` and open the file in Windows.
With TensorBoard installed (`pip install tensorboard`), `tensorboard --logdir runs/tensorboard`
shows the learning curves.

## Changing the reward (v2 and later)
```bash
python train.py --steps 1000000 --name ppo_v2 --crash-penalty 20 --near-dist 0.5 --watch 100000
python evaluate.py --model runs/ppo_v1/best_model.zip --model runs/ppo_v2/best_model.zip --episodes 100
python figures.py --run ppo_v2 --eval "results/eval_ppo_v1+ppo_v2.csv"
```
Each run saves its settings in `runs/<name>/settings.json`, so you can always tell what changed.

## Evaluation
`evaluate.py` runs every driver on the same 100 rooms (seeds 100000+), which training never uses.
Results go to `results/eval_<run>.csv`. Before any training, on 40 unseen rooms:

| Driver | Success | Crash | Timeout |
| --- | --- | --- | --- |
| Classical baseline | 62% | 0% | 38% |
| Random actions | 0% | 55% | 45% |

The baseline never crashes but often gets stuck behind furniture. The PPO policy
should beat its success rate and time to goal.
