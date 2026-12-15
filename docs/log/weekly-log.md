# Weekly log

Copy the template for each week. Keep it short; it becomes your report's evidence.

## Template

### Week N (dates)

- **Done:**
- **Results / measurements:**
- **Problems and how I fixed them:**
- **Next week:**
- **Photos / videos:** (put files in docs/images/)

---

## Week 1

- **Done:**
- **Results / measurements:**
- **Problems and how I fixed them:**
- **Next week:**

## 15 Dec 2026 — Search model pipeline (placeholder teacher)
- 7 features per frontier; 20,000 synthetic decisions from a rule-based teacher with noise
- MLP 7→64→64→1, softmax + cross-entropy, Adam lr 1e-3, 40 epochs, CPU
- Test agreement: 60.7% (nearest frontier 36.3%, random 16.1%)
- 45.6% of decisions below 0.6 confidence (caused by teacher noise)
- Exported to ONNX: max difference vs PyTorch 2.9e-06; predict.py picks the high-hint frontier at 98%
- Limitation: teacher is a hand-written rule, not Gemini yet
- Set up WSL push access to GitHub with a fine-grained token
- Next: frontier visualiser, then 2D driving simulator

## 15 Dec 2026 — RL driving policy in simulation
- navsim: random rooms, 36-ray lidar, tracked motion; randomised gain, slip, delay, lidar noise
- Evaluated on 300 unseen rooms (seeds 100000+), randomisation on
- PPO v1 (1M steps): 84% success, 16% crash, 0% timeout, 9.4 s
- PPO v2 (crash penalty 20, near-distance 0.5 m): 84% success, 10% crash, 6% timeout, 10.0 s
- Classical baseline: 69% success, 0% crash, 31% timeout, 11.1 s
- Finding: larger crash penalty cut crashes 16% -> 10% at equal success (p ~ 0.03)
- Next: more seeds; safety filter to remove the remaining crashes
