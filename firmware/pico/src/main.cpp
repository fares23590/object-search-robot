// Motor and encoder test for the Raspberry Pi Pico.
// Spins each motor in turn and prints encoder counts over USB serial.
// SAFETY: run this with the robot's wheels off the ground.
// Pin map: see docs/wiring.md

#include <cmath>
#include <cstdio>

#include "hardware/gpio.h"
#include "hardware/pwm.h"
#include "pico/stdlib.h"

// Motor driver (TB6612FNG)
constexpr uint PIN_PWMA = 2, PIN_AIN1 = 3, PIN_AIN2 = 4;  // left motor
constexpr uint PIN_PWMB = 6, PIN_BIN1 = 7, PIN_BIN2 = 8;  // right motor
constexpr uint PIN_STBY = 9;

// Encoders
constexpr uint PIN_ENC_L_A = 10, PIN_ENC_L_B = 11;
constexpr uint PIN_ENC_R_A = 12, PIN_ENC_R_B = 13;

constexpr uint PIN_LED = 25;  // onboard LED on the original Pico

// 125 MHz system clock / 5000 = 25 kHz PWM, above hearing range
constexpr uint16_t PWM_TOP = 4999;
// Motors are rated 6 V; the pack gives up to 8.4 V, so cap the duty cycle
constexpr float MAX_DUTY = 0.8f;

volatile int32_t enc_left = 0;
volatile int32_t enc_right = 0;

// Counts rising edges of channel A and uses channel B for direction.
// This is simple 1x decoding; switch to the Pico's PIO for full 4x decoding later.
void encoder_isr(uint gpio, uint32_t /*events*/) {
    if (gpio == PIN_ENC_L_A) {
        enc_left += gpio_get(PIN_ENC_L_B) ? -1 : 1;
    } else if (gpio == PIN_ENC_R_A) {
        enc_right += gpio_get(PIN_ENC_R_B) ? 1 : -1;  // mirrored side
    }
}

void setup_pwm(uint pin) {
    gpio_set_function(pin, GPIO_FUNC_PWM);
    uint slice = pwm_gpio_to_slice_num(pin);
    pwm_set_wrap(slice, PWM_TOP);
    pwm_set_gpio_level(pin, 0);
    pwm_set_enabled(slice, true);
}

void setup_output(uint pin) {
    gpio_init(pin);
    gpio_set_dir(pin, GPIO_OUT);
    gpio_put(pin, 0);
}

void setup_input(uint pin) {
    gpio_init(pin);
    gpio_set_dir(pin, GPIO_IN);
    gpio_pull_up(pin);
}

// command: -1.0 (full reverse) to +1.0 (full forward)
void set_motor(uint pwm_pin, uint in1, uint in2, float command) {
    if (command > MAX_DUTY) command = MAX_DUTY;
    if (command < -MAX_DUTY) command = -MAX_DUTY;
    gpio_put(in1, command > 0.0f);
    gpio_put(in2, command < 0.0f);
    auto level = static_cast<uint16_t>(std::fabs(command) * (PWM_TOP + 1));
    pwm_set_gpio_level(pwm_pin, level);
}

void stop_motors() {
    set_motor(PIN_PWMA, PIN_AIN1, PIN_AIN2, 0.0f);
    set_motor(PIN_PWMB, PIN_BIN1, PIN_BIN2, 0.0f);
}

// Runs one motor at a given command for a duration, printing counts every 100 ms
void run_test(const char* name, uint pwm, uint in1, uint in2, float command, int ms) {
    printf("\n%s at %.0f%%\n", name, command * 100.0f);
    enc_left = 0;
    enc_right = 0;
    set_motor(pwm, in1, in2, command);
    for (int t = 0; t < ms; t += 100) {
        sleep_ms(100);
        gpio_put(PIN_LED, !gpio_get(PIN_LED));
        printf("t=%4d ms  left=%6ld  right=%6ld\n", t + 100,
               static_cast<long>(enc_left), static_cast<long>(enc_right));
    }
    stop_motors();
    sleep_ms(1000);
}

int main() {
    stdio_init_all();
    sleep_ms(3000);  // time to open the serial monitor

    setup_output(PIN_LED);
    setup_output(PIN_AIN1);
    setup_output(PIN_AIN2);
    setup_output(PIN_BIN1);
    setup_output(PIN_BIN2);
    setup_output(PIN_STBY);
    setup_pwm(PIN_PWMA);
    setup_pwm(PIN_PWMB);

    setup_input(PIN_ENC_L_A);
    setup_input(PIN_ENC_L_B);
    setup_input(PIN_ENC_R_A);
    setup_input(PIN_ENC_R_B);
    gpio_set_irq_enabled_with_callback(PIN_ENC_L_A, GPIO_IRQ_EDGE_RISE, true, &encoder_isr);
    gpio_set_irq_enabled(PIN_ENC_R_A, GPIO_IRQ_EDGE_RISE, true);

    gpio_put(PIN_STBY, 1);  // enable the motor driver
    printf("Pico motor test starting. Wheels off the ground!\n");

    while (true) {
        run_test("Left forward", PIN_PWMA, PIN_AIN1, PIN_AIN2, 0.4f, 2000);
        run_test("Left reverse", PIN_PWMA, PIN_AIN1, PIN_AIN2, -0.4f, 2000);
        run_test("Right forward", PIN_PWMB, PIN_BIN1, PIN_BIN2, 0.4f, 2000);
        run_test("Right reverse", PIN_PWMB, PIN_BIN1, PIN_BIN2, -0.4f, 2000);
        printf("\nTest cycle done. Repeating in 5 s.\n");
        sleep_ms(5000);
    }
}
