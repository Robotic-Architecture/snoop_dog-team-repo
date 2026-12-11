"""Optional stationary IMU noise estimated from a recorded Snoop hold.

Source: logs/hold_binary_20hz_timing_20261209.jsonl, 600 valid samples.
Standard deviations are in sensor axes. The Gaussian approximation is not a
measurement of latency, drift, motion vibration, or cross-axis correlation.
"""
import numpy as np

ACCEL_STD_M_S2=np.array([.0650713,.0211123,.0153608])
GYRO_STD_RAD_S=np.array([.0014581,.0018806,.0019852])
# Median acquisition offsets from the same 600 stationary binary samples.
SERVO_OFFSETS_US=np.array([559,1089,1613,2135,2652,3176,3697,4224,4756,5292,5826,6352])
IMU_OFFSET_US=8871

# 200 passive samples from logs/live_shadow_joint_window_firmware_20261211.json.
# This opt-in profile includes interleaved IMU reads while motors are disarmed;
# it is not a measurement of timing during gait or of host-to-action latency.
WINDOW_SERVO_OFFSETS_US=np.array([600,3751,4282,4810,5345,5872,8938,9483,10017,10557,11095,14166])
WINDOW_IMU_OFFSET_US=14172


def add_stationary_noise(rng, acceleration, gyro):
    return (np.asarray(acceleration)+rng.normal(0.,ACCEL_STD_M_S2),
            np.asarray(gyro)+rng.normal(0.,GYRO_STD_RAD_S))
