# ROS 2 packages (run on the Raspberry Pi)

Planned packages; create each with `ros2 pkg create` as you reach it.

| Package | Contents | Checklist phase |
| --- | --- | --- |
| `searchbot_description` | URDF with the body, wheels, lidar, camera and IMU positions | Weeks 4–6 |
| `searchbot_bringup` | Launch files: micro-ROS agent, lidar driver, camera, robot_state_publisher | Weeks 4–6 |
| `searchbot_navigation` | SLAM Toolbox and Nav2 configuration | Weeks 4–6 |
| `searchbot_perception` | Object detector node and placing detections on the map | Weeks 5–8 |
| `searchbot_policy` | RL driving policy node | Weeks 3–9 |
| `searchbot_search` | Frontier detection, Gemini agent, small search model | Weeks 7–10 |
| `searchbot_safety` | Safety filter between every controller and the wheels | Weeks 7–10 |

Build:

```bash
cd ~/object-search-robot/ros2_ws
colcon build --symlink-install
source install/setup.bash
```
