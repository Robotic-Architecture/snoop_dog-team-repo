#!/usr/bin/env python3
"""Send the stock stop command after all other serial owners are stopped."""
import argparse
import time
import serial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyAMA0')
    args = parser.parse_args()
    port = serial.Serial(port=None, baudrate=115200, timeout=.1, write_timeout=.3, exclusive=True)
    port.dtr = False; port.rts = False; port.port = args.port
    port.open()
    try:
        command = b'{"T":111,"FB":0,"LR":0}\n'
        for _ in range(5):
            if port.write(command) != len(command):
                raise IOError('short write to controller')
            port.flush()
            time.sleep(.05)
    finally:
        port.close()
    print('Ordre d’arrêt constructeur écrit sur l’UART (sans acquittement ESP32).', flush=True)


if __name__ == '__main__':
    main()
