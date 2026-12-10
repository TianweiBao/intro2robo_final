#include <Servo.h>
#include <stdlib.h>
#include <string.h>

// Same pin and endpoints as servo_reader.ino. These are commanded pulse widths,
// not encoder measurements or a measured liquid-volume calibration.
Servo pipetteServo;
const byte SERVO_PIN = 2;
const int RELEASE_US = 800;
const int PRESS_US = 2400;
// Servo state: commanded pulse now, target pulse, time of last step, and whether a stroke is running.
int currentPosition = RELEASE_US;
int targetPosition = RELEASE_US;
unsigned long lastStep = 0;
bool moving = false;
// Request id/verb of the stroke in progress and of the last completed stroke (to ignore repeats).
unsigned long activeId = 0, completedId = 0;
char activeVerb[12] = "", completedVerb[12] = "";
// Serial line buffer.
char inputLine[48];
byte inputLength = 0;
bool overflowed = false;

// Send one reply line: "<OK|ERR> <id> <verb> <current pulse us>".
void reply(const char *kind, unsigned long id, const char *verb) {
  Serial.print(kind); Serial.print(' '); Serial.print(id); Serial.print(' ');
  Serial.print(verb); Serial.print(' '); Serial.println(currentPosition);
}

// Parse one command line "<id> <VERB>" (or bare "HELLO") and start the matching stroke.
void acceptLine(char *line) {
  // Bare HELLO: handshake without an id.
  if (!strcmp(line, "HELLO")) {
    Serial.println("OK HELLO PIPETTE_POC_V1"); return;
  }
  char *space = strchr(line, ' ');
  // Every other command needs "<id> <VERB>".
  if (!space) { reply("ERR", 0, "PROTOCOL"); return; }
  *space = '\0';
  char *end;
  unsigned long id = strtoul(line, &end, 10);
  const char *verb = space + 1;
  // The id must be a positive number and the verb must fit the buffer.
  if (!*line || *end || !id || strlen(verb) > 11) {
    reply("ERR", id, "PROTOCOL"); return;
  }
  // Handshake with an id.
  if (!strcmp(verb, "HELLO")) {
    Serial.print("OK "); Serial.print(id); Serial.println(" HELLO PIPETTE_POC_V1"); return;
  }
  // Report whether a stroke is running.
  if (!strcmp(verb, "STATUS")) { reply("OK", id, moving ? "MOVING" : "IDLE"); return; }
  // STOP: hold the servo where it is and cancel the running stroke.
  if (!strcmp(verb, "STOP")) {
    // Tell the host the running stroke was cut short.
    if (moving) reply("ERR", activeId, "STOPPED");
    moving = false; targetPosition = currentPosition;
    reply("OK", id, "STOP"); return;
  }
  // A resend of the last finished command is acknowledged but not repeated.
  if (id == completedId && !strcmp(verb, completedVerb)) {
    reply("OK", id, verb); return; // Repeated request cannot replay movement.
  }
  // Only one stroke at a time.
  if (moving) { reply("ERR", id, "BUSY"); return; }
  // Ids must increase; stale requests are refused.
  if (id <= completedId) { reply("ERR", id, "OLD_ID"); return; }
  // PREPARE/DISPENSE press the plunger; ASPIRATE/RESET release it; anything else is refused.
  if (!strcmp(verb, "PREPARE") || !strcmp(verb, "DISPENSE")) targetPosition = PRESS_US;
  else if (!strcmp(verb, "ASPIRATE") || !strcmp(verb, "RESET")) targetPosition = RELEASE_US;
  else { reply("ERR", id, "UNKNOWN_COMMAND"); return; }
  activeId = id; strcpy(activeVerb, verb); moving = true;
  lastStep = millis();
}

// Start serial, attach the servo and move it to the released position.
void setup() {
  Serial.begin(9600);
  pipetteServo.attach(SERVO_PIN, 500, 2500);
  pipetteServo.writeMicroseconds(RELEASE_US);
  Serial.println("READY PIPETTE_POC_V1");
}

// Main loop: read serial commands, then step the servo toward its target.
void loop() {
  // Read every waiting character into the line buffer.
  while (Serial.available()) {
    char incoming = Serial.read();
    // Ignore carriage returns (Windows line endings).
    if (incoming == '\r') continue;
    // End of line: run the command, or report an over-long line.
    if (incoming == '\n') {
      if (overflowed) reply("ERR", 0, "LINE_TOO_LONG");
      else { inputLine[inputLength] = '\0'; if (inputLength) acceptLine(inputLine); }
      inputLength = 0; overflowed = false;
    // Otherwise store the character, or flag the line as too long.
    } else if (inputLength < sizeof(inputLine)-1 && !overflowed) inputLine[inputLength++] = incoming;
    else overflowed = true;
  }
  // Every 10 ms move at most 5 us toward the target (a slow, smooth stroke).
  if (moving && millis()-lastStep >= 10) {
    lastStep = millis();
    int delta = targetPosition-currentPosition;
    // Limit the step size in both directions.
    if (delta > 5) delta = 5;
    if (delta < -5) delta = -5;
    currentPosition += delta;
    pipetteServo.writeMicroseconds(currentPosition);
    // Target reached: the stroke is complete, so reply to the host.
    if (currentPosition == targetPosition) {
      moving = false; completedId = activeId; strcpy(completedVerb, activeVerb);
      reply("OK", activeId, activeVerb);
    }
  }
}
