/*
 * Singing Servo — ESP32 Firmware
 * Controls 5 NEMA-17 steppers via DRV8825 drivers to play musical tones.
 * Uses ESP32 LEDC PWM peripheral to generate step pulses at audio frequencies.
 *
 * Wiring (DRV8825):
 *   Motor 0: STEP=18, DIR=19, EN=23
 *   Motor 1: STEP=16, DIR=17, EN=23 (shared enable)
 *   Motor 2: STEP=4,  DIR=5,  EN=23
 *   Motor 3: STEP=25, DIR=26, EN=23
 *   Motor 4: STEP=32, DIR=33, EN=23
 *
 *   DRV8825 SLEEP/RESET → 3.3V
 *   DRV8825 EN          → GPIO23 (active LOW, shared)
 *   MS1/MS2/MS3         → GND (full-step mode for loudest tone)
 *   VMOT                → 12V (or 9V)
 *   GND                 → common ground
 *
 * Serial Protocol (115200 baud, newline terminated):
 *   PING                         → PONG
 *   SONG_START                   → clears event buffer, responds OK
 *   EVENT <time_ms> <motor> <hz> → queue a frequency event (hz=0 = silence)
 *                                   responds ACK every 50 events
 *   SONG_END                     → READY (song loaded, awaiting PLAY)
 *   PLAY                         → start playback
 *   STOP                         → stop all motors
 */

#include <Arduino.h>
#include <vector>

// ─── Pin definitions ─────────────────────────────────────────────────────────
#define NUM_MOTORS 5
#define EN_PIN     23   // shared ENABLE (active LOW)

const uint8_t STEP_PINS[NUM_MOTORS] = {18, 16,  4, 25, 32};
const uint8_t DIR_PINS[NUM_MOTORS]  = {19, 17,  5, 26, 33};

// LEDC channels (one per motor)
const uint8_t LEDC_CHANNELS[NUM_MOTORS] = {0, 1, 2, 3, 4};
#define LEDC_RESOLUTION 8   // 8-bit: better frequency granularity
#define LEDC_DUTY       128 // 50% duty at 8-bit resolution
#define MIN_FREQ        20  // Hz — below this, silence the motor
#define ACK_INTERVAL    50  // send ACK every N events during upload

// ─── Event structure ─────────────────────────────────────────────────────────
struct MotorEvent {
  uint32_t time_ms;
  uint8_t  motor;
  uint32_t freq_hz;
};

// ─── State ───────────────────────────────────────────────────────────────────
std::vector<MotorEvent> events;
size_t   eventIndex   = 0;
bool     playing      = false;
bool     songLoaded   = false;
bool     loading      = false;
uint32_t playStart    = 0;
uint32_t songDuration = 0;  // ms
uint32_t eventCount   = 0;  // count during upload
uint32_t currentFreq[NUM_MOTORS] = {0};

// ─── Helpers ─────────────────────────────────────────────────────────────────
void setMotorFreq(uint8_t motor, uint32_t freq_hz) {
  if (motor >= NUM_MOTORS) return;
  if (freq_hz == currentFreq[motor]) return;  // skip redundant updates
  currentFreq[motor] = freq_hz;

  uint8_t ch = LEDC_CHANNELS[motor];
  if (freq_hz < MIN_FREQ) {
    ledcWrite(ch, 0);   // silence
  } else {
    ledcSetup(ch, freq_hz, LEDC_RESOLUTION);
    ledcAttachPin(STEP_PINS[motor], ch);
    ledcWrite(ch, LEDC_DUTY);   // 50% duty → continuous stepping
  }
}

void stopAllMotors() {
  for (uint8_t i = 0; i < NUM_MOTORS; i++) {
    ledcWrite(LEDC_CHANNELS[i], 0);
    currentFreq[i] = 0;
  }
  playing = false;
}

void clearSong() {
  stopAllMotors();
  events.clear();
  eventIndex   = 0;
  songLoaded   = false;
  loading      = false;
  songDuration = 0;
  eventCount   = 0;
}

// ─── Serial command parser ────────────────────────────────────────────────────
void handleCommand(const String& line) {
  if (line == "PING") {
    Serial.println("PONG");

  } else if (line == "SONG_START") {
    clearSong();
    loading = true;
    events.reserve(2000);  // pre-allocate to reduce reallocs
    Serial.println("OK");

  } else if (line.startsWith("EVENT ")) {
    if (!loading) { Serial.println("ERR not loading"); return; }
    // EVENT <time_ms> <motor> <freq_hz>
    int a = line.indexOf(' ', 6);
    int b = line.indexOf(' ', a + 1);
    if (a < 0 || b < 0) { Serial.println("ERR bad EVENT"); return; }
    uint32_t t   = (uint32_t)line.substring(6, a).toInt();
    uint8_t  m   = (uint8_t)line.substring(a + 1, b).toInt();
    uint32_t hz  = (uint32_t)line.substring(b + 1).toInt();
    if (m >= NUM_MOTORS) { Serial.println("ERR bad motor"); return; }
    events.push_back({t, m, hz});
    if (t > songDuration) songDuration = t;
    eventCount++;
    if (eventCount % ACK_INTERVAL == 0) {
      Serial.println("ACK");
    }

  } else if (line == "SONG_END") {
    loading = false;
    // Sort events by time
    std::sort(events.begin(), events.end(), [](const MotorEvent& a, const MotorEvent& b) {
      return a.time_ms < b.time_ms;
    });
    songLoaded = true;
    Serial.println("READY");

  } else if (line == "PLAY") {
    if (!songLoaded) { Serial.println("ERR no song"); return; }
    eventIndex = 0;
    playStart  = millis();
    playing    = true;
    Serial.println("PLAYING");

  } else if (line == "STOP") {
    stopAllMotors();
    Serial.println("STOPPED");

  } else {
    Serial.println("ERR unknown cmd");
  }
}

// ─── Setup ───────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.setRxBufferSize(1024);  // larger RX buffer for upload bursts

  // Configure enable pin
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, LOW);  // enable all drivers

  // Configure direction pins and init LEDC channels
  for (uint8_t i = 0; i < NUM_MOTORS; i++) {
    pinMode(DIR_PINS[i], OUTPUT);
    digitalWrite(DIR_PINS[i], LOW);

    // Init LEDC channel silenced
    ledcSetup(LEDC_CHANNELS[i], 1000, LEDC_RESOLUTION);
    ledcAttachPin(STEP_PINS[i], LEDC_CHANNELS[i]);
    ledcWrite(LEDC_CHANNELS[i], 0);
  }

  Serial.println("SINGING_SERVO_READY");
}

// ─── Main loop ───────────────────────────────────────────────────────────────
void loop() {
  // Read serial commands
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() > 0) {
      handleCommand(line);
    }
  }

  // Playback engine
  if (playing) {
    uint32_t elapsed = millis() - playStart;

    // Dispatch all events up to current time
    while (eventIndex < events.size() && events[eventIndex].time_ms <= elapsed) {
      MotorEvent& e = events[eventIndex];
      setMotorFreq(e.motor, e.freq_hz);
      eventIndex++;
    }

    // Song finished
    if (eventIndex >= events.size() && elapsed > songDuration + 200) {
      stopAllMotors();
      Serial.println("DONE");
    }
  }
}
