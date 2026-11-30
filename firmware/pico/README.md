# Pico firmware

C++ firmware for the Raspberry Pi Pico, using the Pico SDK.

## Current program: motor and encoder test

`src/main.cpp` spins each motor forwards and backwards at 40% and prints encoder counts every 100 ms. **Run it with the wheels off the ground.**

## Build

1. Install the Pico SDK (the official "Raspberry Pi Pico" VS Code extension sets it up for you), or set `PICO_SDK_PATH` yourself.
2. Copy `pico_sdk_import.cmake` from `$PICO_SDK_PATH/external/` into this folder.
3. Build:

```bash
mkdir build && cd build
cmake ..
make -j4
```

## Flash

1. Hold the BOOTSEL button while plugging the Pico in by USB. It appears as a drive called RPI-RP2.
2. Copy `build/motor_test.uf2` onto that drive. The Pico restarts and runs it.
3. Open a serial monitor (for example `screen /dev/ttyACM0 115200`, or the VS Code serial monitor) to see the counts.

## What to check

- Each wheel spins the right way; if not, swap that motor's two wires.
- Counts go up when driving forward and down in reverse, on both sides.
- Write down the counts per wheel turn; you need it for wheel speed and odometry.

## Next

1. Wheel-speed calculation and a 100 Hz PID loop
2. Full 4x encoder decoding with PIO
3. IMU over I2C and EKF odometry
4. micro-ROS: /cmd_vel in, /odom and /imu out, plus the watchdog
