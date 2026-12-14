import numpy as np
import pytest

from training.analyze_puppy_trace import integrate_body_yaw


def test_gyro_integration_uses_timestamps_bias_and_counter_rollover():
    stamps = [(0xffff0000 + offset) & 0xffffffff for offset in (0, 50000, 100000)]
    states = [{'t_us': stamp, 'imu_us': 0, 'gyro': [0., 0., 1.2]} for stamp in stamps]
    angle, duration = integrate_body_yaw(states, np.eye(3), [0., 0., .2])
    assert angle == pytest.approx(.1)
    assert duration == pytest.approx(.1)
    states[-1]['t_us'] = states[-2]['t_us']
    with pytest.raises(ValueError, match='timestamp'):
        integrate_body_yaw(states, np.eye(3), [0., 0., .2])
