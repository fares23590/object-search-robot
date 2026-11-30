# Raspberry Pi 4 setup

## 1. Flash the operating system

1. Install Raspberry Pi Imager on your laptop.
2. Choose **Ubuntu Server 24.04 LTS (64-bit)**.
3. In Imager's settings, set the hostname (for example `searchbot`), username, password, Wi-Fi and enable SSH.
4. Flash the microSD card, put it in the Pi and power it on.

## 2. Connect from your laptop

```bash
ssh <username>@searchbot.local
sudo apt update && sudo apt full-upgrade -y
```

## 3. Extra memory headroom (2 GB Pi)

```bash
sudo apt install -y zram-tools
```

## 4. Install ROS 2 Jazzy (base)

Follow the official instructions for Ubuntu 24.04 at docs.ros.org (Jazzy > Installation > Ubuntu deb packages) and install `ros-jazzy-ros-base`, not the desktop version. Then:

```bash
echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

Packages you will need later:

```bash
sudo apt install -y ros-jazzy-slam-toolbox ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
  ros-jazzy-v4l2-camera ros-jazzy-robot-state-publisher ros-jazzy-teleop-twist-keyboard \
  v4l-utils python3-colcon-common-extensions git
```

## 5. Check the webcam

```bash
v4l2-ctl --list-devices
v4l2-ctl --list-formats-ext
ros2 run v4l2_camera v4l2_camera_node --ros-args -p image_size:="[640,480]"
```

Look for MJPEG at 640×480. View the image in RViz on your laptop.

## 6. Check the laptop and Pi see each other

On the Pi: `ros2 run demo_nodes_cpp talker`
On the laptop: `ros2 run demo_nodes_py listener`

If the laptop hears nothing, put both on a phone hotspot or travel router; university Wi-Fi often blocks device-to-device traffic. Both must use the same `ROS_DOMAIN_ID`.

## 7. Get this repository onto the Pi

```bash
git clone https://github.com/<your-username>/object-search-robot.git
```
