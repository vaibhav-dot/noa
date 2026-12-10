#include <esp_arduino_version.h>
#include <stdarg.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>

// ---------------------------------------------------------------------------
// Output: every line goes to USB serial (when a computer is attached) AND to
// Bluetooth LE, so the headband runs untethered on its LiPo battery.
// BLE uses the Nordic UART Service (NUS): the laptop subscribes to TX
// notifications and gets the same CSV text as over USB. Lines are sent in
// 20-byte chunks (the smallest BLE payload) and reassembled at '\n' on the
// laptop, so it works whatever packet size (MTU) the two ends agree on.
// Both photodiodes are on ADC1 pins (D10 = GPIO9, D2 = GPIO3), which the radio
// does not use, so Bluetooth does not block the readings.
// ---------------------------------------------------------------------------
const char *BLE_NAME = "NOA-Headband";
#define NUS_SERVICE "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define NUS_TX      "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
const size_t BLE_CHUNK = 20;
const char *HEADER = "t_ms,A_dark,A_740,A_850,B_dark,B_740,B_850,seq";

BLECharacteristic *txChar = nullptr;
volatile bool bleConnected = false;
volatile bool headerDue = false;   // send the CSV header to each new BLE client
volatile uint32_t connectedAt = 0; // header waits until the laptop has subscribed
uint32_t seq = 0;                  // frame counter: gaps = lost frames

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *s) override {
    bleConnected = true;
    headerDue = true;
    connectedAt = millis();
  }
  void onDisconnect(BLEServer *s) override { bleConnected = false; s->startAdvertising(); }
};

void bleBegin() {
  BLEDevice::init(BLE_NAME);
  BLEDevice::setMTU(185);
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ServerCallbacks());
  BLEService *service = server->createService(NUS_SERVICE);
  txChar = service->createCharacteristic(NUS_TX, BLECharacteristic::PROPERTY_NOTIFY);
  txChar->addDescriptor(new BLE2902());
  service->start();
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(NUS_SERVICE);
  adv->setScanResponse(true);
  BLEDevice::startAdvertising();
}

void bleSend(const char *buf, size_t n) {
  if (!bleConnected || txChar == nullptr) return;
  for (size_t i = 0; i < n; i += BLE_CHUNK) {
    size_t k = (n - i < BLE_CHUNK) ? (n - i) : BLE_CHUNK;
    txChar->setValue((uint8_t *)(buf + i), k);
    txChar->notify();
  }
}

// printf to USB (only if a computer is listening, so it never blocks on battery) and BLE
void emitf(const char *fmt, ...) {
  char buf[160];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n <= 0) return;
  if (n >= (int)sizeof(buf)) n = sizeof(buf) - 1;
  if (Serial) Serial.write((const uint8_t *)buf, n);
  bleSend(buf, n);
}

void emitln(const char *s) { emitf("%s\n", s); }

const int LED_740 = D8;
const int LED_850 = D9;
const int PD_A = D10;   // short channel (8 mm)
const int PD_B = D2;    // long channel (30 mm)

const uint32_t WINDOW_US = 20000;  // 20 ms = one 50 Hz mains cycle (use 16667 for 60 Hz)
const uint32_t SETTLE_US = 1500;

// LED brightness in percent (100 = fully on), set separately for each
// photodiode: one LED lights both, but the 8 mm photodiode (A) gets far more
// light than the 30 mm one (B). When A and B differ, that LED is flashed twice
// per frame, once at each level. Aim for LED-on readings of 300-2500 mV:
// lower a value if its reading sits at ~3100 mV (the ADC ceiling).
const uint32_t BRIGHT_740_A = 100;
const uint32_t BRIGHT_740_B = 100;
const uint32_t BRIGHT_850_A = 25;    // 40 % still clipped A_850 62 % of the time (P02, 2026-12-04)
const uint32_t BRIGHT_850_B = 100;   // 30 mm channel needs all the light it can get

// PWM well above the photodiode amplifier's bandwidth, so each reading sees the
// average light. The ESP32-S3 core clocks LEDC from the 40 MHz crystal, so 8-bit
// PWM must stay below 40 MHz / 256 = 156 kHz (250 kHz failed and left the LEDs off).
const uint32_t PWM_HZ = 100000;
const uint8_t PWM_BITS = 8;
bool pwmOk = true;   // false -> PWM setup failed; LEDs are switched fully on/off instead

uint32_t duty(uint32_t percent) {
  return percent * (1u << PWM_BITS) / 100;   // 100 % = 256 = always on
}

// LEDC API changed in ESP32 Arduino core 3.x; support both
bool ledAttach(int pin, int channel) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  return ledcAttach(pin, PWM_HZ, PWM_BITS);
#else
  if (ledcSetup(channel, PWM_HZ, PWM_BITS) == 0) return false;
  ledcAttachPin(pin, channel);
  return true;
#endif
}

void ledDetach(int pin) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcDetach(pin);
#else
  ledcDetachPin(pin);
#endif
  pinMode(pin, OUTPUT);
}

void ledSet(int pin, int channel, uint32_t value) {
  if (!pwmOk) {
    digitalWrite(pin, value > 0 ? HIGH : LOW);
    return;
  }
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, value);
#else
  ledcWrite(channel, value);
#endif
}

void ledsOff() {
  ledSet(LED_740, 0, 0);
  ledSet(LED_850, 1, 0);
}

void readBoth(float &a, float &b) {
  uint32_t start = micros();
  uint32_t n = 0;
  uint64_t sumA = 0, sumB = 0;
  while (micros() - start < WINDOW_US) {
    sumA += analogReadMilliVolts(PD_A);
    sumB += analogReadMilliVolts(PD_B);
    n++;
  }
  a = (float)sumA / n;
  b = (float)sumB / n;
}

// Light one LED at `percent`, read both photodiodes, switch it off
void lit(int pin, int channel, uint32_t percent, float &a, float &b) {
  ledSet(pin, channel, duty(percent));
  delayMicroseconds(SETTLE_US);
  readBoth(a, b);
  ledSet(pin, channel, 0);
}

// Reading for photodiode A at levelA and photodiode B at levelB (one flash if equal)
void measure(int pin, int channel, uint32_t levelA, uint32_t levelB, float &a, float &b) {
  float unused;
  lit(pin, channel, levelA, a, b);
  if (levelB != levelA) lit(pin, channel, levelB, unused, b);
}

void setup() {
  Serial.begin(115200);
  bleBegin();
  pwmOk = ledAttach(LED_740, 0) && ledAttach(LED_850, 1);
  if (!pwmOk) {             // never leave the LEDs dark: fall back to full on/off
    ledDetach(LED_740);
    ledDetach(LED_850);
  }
  ledsOff();
  analogReadResolution(12);
  analogSetPinAttenuation(PD_A, ADC_11db);
  analogSetPinAttenuation(PD_B, ADC_11db);
  delay(1500);
  if (pwmOk) {
    emitf("# brightness 740 A=%lu%% B=%lu%%, 850 A=%lu%% B=%lu%%\n",
                  (unsigned long)BRIGHT_740_A, (unsigned long)BRIGHT_740_B,
                  (unsigned long)BRIGHT_850_A, (unsigned long)BRIGHT_850_B);
  } else {
    emitln("# WARNING: PWM setup failed - LEDs running at full brightness");
  }
  emitln(HEADER);
}

void loop() {
  float dA, dB, a740, b740, a850, b850;

  // A laptop connected over Bluetooth: send the header once it has had time to
  // subscribe to notifications (anything sent before that is silently dropped)
  if (headerDue && millis() - connectedAt > 1500) {
    headerDue = false;
    emitln(HEADER);
  }

  ledsOff();
  delayMicroseconds(SETTLE_US);
  readBoth(dA, dB);

  measure(LED_740, 0, BRIGHT_740_A, BRIGHT_740_B, a740, b740);
  measure(LED_850, 1, BRIGHT_850_A, BRIGHT_850_B, a850, b850);

  emitf("%lu,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%lu\n",
        (unsigned long)millis(), dA, a740, a850, dB, b740, b850, (unsigned long)seq++);
}
