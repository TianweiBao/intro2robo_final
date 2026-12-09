#include <Servo.h>
#include <stdlib.h>
#include <string.h>

// Same pin and endpoints as servo_reader.ino. These are commanded pulse widths,
// not encoder measurements or a measured liquid-volume calibration.
Servo pipetteServo;
const byte SERVO_PIN = 2;
const int RELEASE_US = 800;
const int PRESS_US = 2400;
int currentPosition = RELEASE_US;
int targetPosition = RELEASE_US;
unsigned long lastStep = 0;
bool moving = false;
unsigned long activeId = 0, completedId = 0;
char activeVerb[12] = "", completedVerb[12] = "";
char inputLine[48];
byte inputLength = 0;
bool overflowed = false;

void reply(const char *kind, unsigned long id, const char *verb) {
  Serial.print(kind); Serial.print(' '); Serial.print(id); Serial.print(' ');
  Serial.print(verb); Serial.print(' '); Serial.println(currentPosition);
}

void acceptLine(char *line) {
  if (!strcmp(line, "HELLO")) {
    Serial.println("OK HELLO PIPETTE_POC_V1"); return;
  }
  char *space = strchr(line, ' ');
  if (!space) { reply("ERR", 0, "PROTOCOL"); return; }
  *space = '\0';
  char *end;
  unsigned long id = strtoul(line, &end, 10);
  const char *verb = space + 1;
  if (!*line || *end || !id || strlen(verb) > 11) {
    reply("ERR", id, "PROTOCOL"); return;
  }
  if (!strcmp(verb, "HELLO")) {
    Serial.print("OK "); Serial.print(id); Serial.println(" HELLO PIPETTE_POC_V1"); return;
  }
  if (!strcmp(verb, "STATUS")) { reply("OK", id, moving ? "MOVING" : "IDLE"); return; }
  if (!strcmp(verb, "STOP")) {
    if (moving) reply("ERR", activeId, "STOPPED");
    moving = false; targetPosition = currentPosition;
    reply("OK", id, "STOP"); return;
  }
  if (id == completedId && !strcmp(verb, completedVerb)) {
    reply("OK", id, verb); return; // Repeated request cannot replay movement.
  }
  if (moving) { reply("ERR", id, "BUSY"); return; }
  if (id <= completedId) { reply("ERR", id, "OLD_ID"); return; }
  if (!strcmp(verb, "PREPARE") || !strcmp(verb, "DISPENSE")) targetPosition = PRESS_US;
  else if (!strcmp(verb, "ASPIRATE") || !strcmp(verb, "RESET")) targetPosition = RELEASE_US;
  else { reply("ERR", id, "UNKNOWN_COMMAND"); return; }
  activeId = id; strcpy(activeVerb, verb); moving = true;
  lastStep = millis();
}

void setup() {
  Serial.begin(9600);
  pipetteServo.attach(SERVO_PIN, 500, 2500);
  pipetteServo.writeMicroseconds(RELEASE_US);
  Serial.println("READY PIPETTE_POC_V1");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (overflowed) reply("ERR", 0, "LINE_TOO_LONG");
      else { inputLine[inputLength] = '\0'; if (inputLength) acceptLine(inputLine); }
      inputLength = 0; overflowed = false;
    } else if (inputLength < sizeof(inputLine)-1 && !overflowed) inputLine[inputLength++] = c;
    else overflowed = true;
  }
  if (moving && millis()-lastStep >= 10) {
    lastStep = millis();
    int delta = targetPosition-currentPosition;
    if (delta > 5) delta = 5;
    if (delta < -5) delta = -5;
    currentPosition += delta;
    pipetteServo.writeMicroseconds(currentPosition);
    if (currentPosition == targetPosition) {
      moving = false; completedId = activeId; strcpy(completedVerb, activeVerb);
      reply("OK", activeId, activeVerb);
    }
  }
}
