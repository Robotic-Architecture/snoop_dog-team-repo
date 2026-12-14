"""Byte relay between stdin/stdout and the Pi UART; it creates no commands.

Run with the Pi's existing Python containing pyserial. The RL firmware must
provide its own watchdog because a broken SSH connection is not an actuator
acknowledgement.
"""
import argparse
import os
import select
import sys

import serial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyAMA0')
    args = parser.parse_args()
    port = serial.Serial(port=None, baudrate=115200, timeout=0, write_timeout=.2,
                         exclusive=True)
    port.dtr = False
    port.rts = False
    port.port = args.port
    port.open()
    try:
        while True:
            ready, _, _ = select.select([sys.stdin.fileno(), port.fileno()], [], [], .1)
            if sys.stdin.fileno() in ready:
                payload = os.read(sys.stdin.fileno(), 4096)
                if not payload:
                    break
                if port.write(payload) != len(payload):
                    raise OSError('short UART write')
                port.flush()
            if port.fileno() in ready:
                payload = os.read(port.fileno(), 4096)
                if payload:
                    offset = 0
                    while offset < len(payload):
                        offset += os.write(sys.stdout.fileno(), payload[offset:])
    finally:
        port.close()


if __name__ == '__main__':
    main()
