# 2D simulator

A Gymnasium environment for training the RL driving policy: random rooms, simulated lidar rays, and the robot's measured motor model.

Plan:

1. Room generator (random walls and obstacles)
2. Lidar ray casting (36 rays, one every 10°) with measured noise
3. Differential-drive motion using the motor model from the firmware tests
4. Reward: progress to goal, arrival bonus, collision penalty, time penalty, smoothness penalty
5. Randomisation: lidar noise and dropouts, motor gain ±20%, 50–200 ms delay, wheel slip
