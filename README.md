# Object-Search Robot

A low-cost autonomous mobile robot that finds an object you name ("find my keys"). It maps a room with lidar, looks for the object with a camera, decides where to search next with AI, and drives there safely.

**Status:** in development (week 1 of 12).

## How it works

| Part | Runs on | Job |
| --- | --- | --- |
| Real-time control | Raspberry Pi Pico (C++) | Wheel-speed PID at 100 Hz, encoders, IMU, EKF odometry, watchdog |
| Thinking | Raspberry Pi 4 (ROS 2 Jazzy, Python) | SLAM Toolbox mapping, Nav2, object detector, search agent, RL driving policy, safety filter |
| Link | USB cable | micro-ROS between the Pico and the Pi |
| Development | Laptop | Code, training (Google Colab), RViz |

## The three AI models I train

1. **Object detector:** YOLOE fine-tuned on my own photos, tested on a room it never saw.
2. **Driving policy:** trained from scratch with reinforcement learning (PPO) in a 2D simulator, then transferred to the real robot.
3. **Small search model:** learns to copy the search decisions of a large vision-language model (Gemini Robotics ER 2) by distillation, so most decisions run offline on the Pi.

## Hardware

- Raspberry Pi 4 (2 GB) and Raspberry Pi Pico
- LDROBOT D100 360° lidar
- USB webcam (Groov-e 1080p, used at 640×480)
- ICM-20948 IMU
- Two encoder gearmotors, motor driver, two ball casters (converted kit chassis)
- 2S2P 18650 Li-ion pack, 5 A fuse, switch, 5 A buck converter

Full parts list: [docs/hardware.md](docs/hardware.md). Wiring and pin map: [docs/wiring.md](docs/wiring.md).

## Repository layout

```
firmware/pico/     C++ firmware for the Pico (Pico SDK)
ros2_ws/src/       ROS 2 packages that run on the Pi
sim/               2D simulator for reinforcement learning
training/          Detector fine-tuning, RL training, search-model training
docs/              Hardware, wiring, setup notes, weekly log
scripts/           Helper scripts
data/              Local datasets and recordings (not committed)
```

## Getting started

1. Set up the Pi: [docs/setup-pi.md](docs/setup-pi.md)
2. Build the Pico motor test: [firmware/pico/README.md](firmware/pico/README.md)

## Results

To be added: PID step responses, odometry error, map accuracy, detector accuracy before and after fine-tuning, and the main search experiment (frontier exploration vs Gemini agent vs distilled model, 30 searches each).

## Milestones

- [ ] Week 3: drives under PID control
- [ ] Week 6: maps a room and navigates to goals
- [ ] Week 7: core loop finds objects with the fine-tuned detector
- [ ] Week 10: all three AI models running on the robot
- [ ] Week 12: experiments, report and demo video
