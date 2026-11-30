cmake_minimum_required(VERSION 3.13)

# Copy pico_sdk_import.cmake from $PICO_SDK_PATH/external/ into this folder first
include(pico_sdk_import.cmake)

project(robot_firmware C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(motor_test src/main.cpp)
target_link_libraries(motor_test pico_stdlib hardware_pwm)

# Print over USB, not the UART pins
pico_enable_stdio_usb(motor_test 1)
pico_enable_stdio_uart(motor_test 0)

pico_add_extra_outputs(motor_test)
