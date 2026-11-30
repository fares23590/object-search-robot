# Wiring and pin map

Updated for the Raspberry Pi Pico (replacing the ESP32 in the original plan). Check every pin against the official Pico pinout before soldering.

## Power

| From | To | Notes |
| --- | --- | --- |
| Battery + | 5 A inline fuse, then rocker switch | Fuse as close to the battery as possible |
| Switched battery + | Motor driver VM | 470 µF capacitor (16 V or more) across VM and GND |
| Switched battery + | Buck converter IN+ | |
| Buck converter OUT (5.1 V) | Raspberry Pi 4 USB-C | Set 5.1 V with a multimeter **before** connecting the Pi |
| Raspberry Pi USB | Pico micro-USB | Powers the Pico and carries micro-ROS |
| Raspberry Pi USB | Lidar USB adapter | Powers the lidar and carries scans |
| Raspberry Pi USB | Webcam | |
| All grounds | One common point by the buck converter | |

## Pico pin map

| Signal | Pico pin (GPIO) | Connects to |
| --- | --- | --- |
| Left motor PWM | GP2 | Motor driver PWMA |
| Left motor direction 1 | GP3 | Motor driver AIN1 |
| Left motor direction 2 | GP4 | Motor driver AIN2 |
| Right motor PWM | GP6 | Motor driver PWMB |
| Right motor direction 1 | GP7 | Motor driver BIN1 |
| Right motor direction 2 | GP8 | Motor driver BIN2 |
| Driver standby | GP9 | Motor driver STBY (plus 10 kΩ to GND) |
| Left encoder A, B | GP10, GP11 | Left motor encoder |
| Right encoder A, B | GP12, GP13 | Right motor encoder |
| IMU SDA, SCL (I2C0) | GP16, GP17 | ICM-20948 |
| Battery monitor (optional) | GP26 (ADC0) | 30 kΩ / 10 kΩ divider from battery + |
| 3.3 V out | 3V3(OUT), pin 36 | Motor driver VCC, IMU VIN, encoder VCC |
| Ground | Any GND pin | Common ground |

## Rules

- The Pico's pins take **3.3 V at most**. Power the encoders and IMU from 3V3(OUT) so their signals stay at 3.3 V.
- Never connect the battery directly to the Pi, the Pico or any sensor.
- Motors are rated 6 V and the pack gives up to 8.4 V, so the firmware caps PWM duty at 80%.
- Swap a motor's two wires if its wheel spins the wrong way.
