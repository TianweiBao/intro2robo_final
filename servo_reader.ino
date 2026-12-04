#include <Servo.h>

Servo myServo;

const byte SERVO_PIN = 2;                // Servo signal wire.
const int SERVO_ANGLES[] = {0, 180};  // Commands 0, 1, 2.

void setup() {
  Serial.begin(9600);  // Must match Python's BAUD_RATE.

  myServo.attach(SERVO_PIN);
  myServo.write(SERVO_ANGLES[0]);  // Start at 90 degrees.
}

void loop() {
  if (Serial.available() == 0) return;

  char received = Serial.read();

  // Ignore the line endings sent by Python or Serial Monitor.
  if (received == '\n' || received == '\r') return;

  // Convert the ASCII character into a numeric index.
  byte command = received - '0';
  int angle = SERVO_ANGLES[command];

  myServo.write(angle);
