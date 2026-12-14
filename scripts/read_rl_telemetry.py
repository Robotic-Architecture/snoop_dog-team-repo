"""Read the experimental T=702 telemetry; never sends actuator commands."""
import argparse
import json
import time

import serial


def acquire(port, count, period):
    link = serial.Serial(port=None, baudrate=115200, timeout=.1, write_timeout=.3,
                         exclusive=True)
    link.dtr = False
    link.rts = False
    link.port = port
    link.open()
    try:
        link.reset_input_buffer()
        for seq in range(count):
            start = time.monotonic()
            link.write((json.dumps({'T': 702, 'seq': seq})+'\n').encode())
            link.flush()
            deadline = start+1.0
            while time.monotonic() < deadline:
                try:
                    message = json.loads(link.readline())
                except (ValueError, UnicodeDecodeError):
                    continue
                if message.get('T') == -702 and message.get('seq') == seq:
                    message['host_roundtrip_ms'] = (time.monotonic()-start)*1000
                    print(json.dumps(message, allow_nan=False), flush=True)
                    break
            else:
                raise TimeoutError(f'no telemetry response for request {seq}')
            time.sleep(max(0., period-(time.monotonic()-start)))
    finally:
        link.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--period', type=float, default=.1)
    args = parser.parse_args()
    if args.count < 1 or args.period <= 0:
        parser.error('count and period must be positive')
    acquire(args.port, args.count, args.period)


if __name__ == '__main__':
    main()
