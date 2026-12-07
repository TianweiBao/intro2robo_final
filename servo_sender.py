import time
import serial

PORT = "COM16"     # Change to your Arduino's port.
BAUD_RATE = 9600  # Must match the Arduino sketch.


class ServoSender:
    """Keep a serial connection open while a Python loop sends servo commands."""

    def __init__(self, port=PORT, baud_rate=BAUD_RATE):
        self._arduino = serial.Serial(
            port, baud_rate, timeout=1, write_timeout=1
        )
        time.sleep(2)  # Allow time for the Arduino to reset.
        self._arduino.reset_input_buffer()

    def send_command(self, command):
        """Send 0 or 1 and return the Arduino's reply, if any."""
        return send_command(self._arduino, command)

    def close(self):
        self._arduino.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def send_command(arduino, command):
    """Send 0 or 1 through an open serial connection and return its reply."""
    if command not in (0, 1):
        raise ValueError("Command must be 0 or 1.")

    arduino.write(f"{command}\n".encode("ascii"))
    return arduino.readline().decode("ascii", errors="replace").strip()