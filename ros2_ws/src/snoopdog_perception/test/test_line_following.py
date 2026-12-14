"""Pure state and image tests; never command hardware."""
import cv2
import numpy as np

from snoopdog_perception.red_line import RedLine, detect_red_line
from snoopdog_perception.line_follower import Steering


def aligned():
    return RedLine(.3, .3992, .22, .02, 100)


def test_search_left_until_line_is_reacquired():
    s = Steering()
    assert s.command(1, line_available=False)[:2] == (0., 0.)
    for _ in range(3): s.observe(aligned())
    assert s.command(2)[:2] == (.1, 0.)
    s.observe(None)
    assert s.command(3, line_available=False)[:2] == (0., .8)
    assert s.command(3.2, line_available=False, camera_fresh=False)[:2] == (0., 0.)
    assert s.command(3.9, line_available=False)[:2] == (0., .8)
    for _ in range(3): s.observe(aligned())
    assert s.command(4)[:2] == (.1, 0.)


def test_corner_is_left_and_search_has_limit():
    for direction in (-1, 1):
        image = np.full((480, 640, 3), 80, np.uint8)
        cv2.line(image, (300, 455), (300, 365), (255, 0, 0), 16)
        cv2.line(image, (300, 365), (300 + direction*150, 365), (255, 0, 0), 16)
        corner, _ = detect_red_line(image)
        assert corner and corner.corner_direction == direction
        s = Steering()
        for _ in range(3): s.observe(corner)
        s.command(10)
        assert s.searching == (direction == -1)
        if direction == -1:
            s.observe(None)
            assert s.command(11, line_available=False)[:2] == (0., .8)
            assert s.command(26, line_available=False)[:2] == (0., 0.)
            s.observe(aligned()); s.observe(aligned())
            assert s.command(27)[:2] == (.1, 0.)


def test_small_corrections_are_spaced():
    s = Steering(); s.observe(RedLine(.52, .51, .52, .02, 100))
    assert s.command(10)[:2] == (0., -.8)
    assert s.command(10.2)[:2] == (.1, 0.)
    assert s.command(10.8)[:2] == (.1, 0.)
    assert s.command(11.01)[:2] == (0., -.8)


def test_short_near_line_detected_and_distant_corner_does_not_trigger():
    image = np.full((480, 640, 3), 80, np.uint8)
    cv2.line(image, (300, 455), (300, 350), (255, 0, 0), 16)
    line, _ = detect_red_line(image)
    assert line is not None and line.corner_direction == 0


def test_search_can_reacquire_new_line_on_the_right():
    s = Steering()
    for _ in range(3): s.observe(aligned())
    s.observe(None)
    assert s.command(2, line_available=False)[:2] == (0., .8)
    right = RedLine(.85, .787, .93, .02, 100)
    s.observe(right); s.observe(right)
    assert s.command(2.7)[:2] == (0., -.8)
    image = np.full((480, 640, 3), 80, np.uint8)
    cv2.line(image, (300, 455), (300, 285), (255, 0, 0), 16)
    cv2.line(image, (300, 285), (150, 285), (255, 0, 0), 16)
    line, _ = detect_red_line(image)
    assert line is not None and line.corner_direction == 0


def test_line_near_center_does_not_cancel_position_error():
    # Real post-corner frame: the old combined error was near zero even
    # though the line was still far to the right of the desired position.
    s = Steering()
    s.observe(RedLine(.37, .370, .373, .02, 100))
    assert s.command(10)[:2] == (0., -.8)
