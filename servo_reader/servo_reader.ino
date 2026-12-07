#include <Servo.h>

Servo pipetteServo;

const byte SERVO_PIN = 2;

// Conservative starting positions—calibrate these.
const int RELEASE_US = 800;
const int PRESS_US   = 2200;

int currentPosition = RELEASE_US;

void moveSmoothly(int target) {
  int direction = (target > currentPosition) ? 5 : -5;

  while (currentPosition != target) {
    currentPosition += direction;

    if (direction > 0 && currentPosition > target) {
      currentPosition = target;
    }

    if (direction < 0 && currentPosition < target) {
      currentPosition = target;
    }

    pipetteServo.writeMicroseconds(currentPosition);
    delay(10);
  }
}

void setup() {
  Serial.begin(9600);

  pipetteServo.attach(SERVO_PIN, 500, 2500);
  pipetteServo.writeMicroseconds(RELEASE_US);
  delay(1000);
}

void loop() {
  if (Serial.available() == 0) {
    return;
  }

  char command = Serial.read();

  if (command == '1') {
    moveSmoothly(PRESS_US);
    delay(500);

    moveSmoothly(RELEASE_US);
    delay(500);

    Serial.println("Cycle complete");
  }
}
