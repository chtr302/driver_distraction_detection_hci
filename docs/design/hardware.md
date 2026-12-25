---
status: stub
last-reviewed: 2026-10-18
---
# Hardware

## Scope
Raspberry Pi 4, OV5647 camera + 2 IR lamps, LED/buzzer GPIO (`wakeguard/config.py`; LED active-low, buzzer active-high through a MOSFET since 2026-12-05), ESP32 powering the IR lamps (decided 2026-11-06). The vibration motors are dropped with no replacement: alerts are the LED and the buzzer only. Under study: how the Pi talks to the ESP32, and where the lamp current comes from.
- Buzzer: **active** buzzer (team lead, 2026-11-28): on/off only, no volume or pitch control. Alert levels are told
  apart by rhythm alone (`wakeguard/io/patterns.py`); the app has no volume setting.
- Buzzer switch (2026-12-05, team lead): the 3-pin buzzer board (sounds when I/O is LOW) beeped on its own whenever
  no program drove GPIO23 (boot, app stopped, Pi shut down). It is now powered through an **MKE-M06 MOSFET module**
  (AO4406, 3.3 V logic, SIG HIGH = load on): Pi pin 2 (5V) -> M06 5V, pin 9 -> M06 GND (was pin 6 until the fan took it; team lead 2026-12-07), pin 16 (GPIO23) -> M06 SIG;
  M06 output + -> buzzer VCC, output - -> buzzer GND; buzzer I/O -> Pi pin 9 (GND, shared with the M06 GND). `BUZZER_ACTIVE_HIGH = True`.
  Tested on the Pi: GPIO23 undriven -> silent, LOW -> silent, HIGH -> sound (team lead listening).
  Trade-off: if the Pi hangs or loses power the buzzer is silent, not stuck on; a hung app is the watchdog's job (SPEC T1).
  The module's own SIG pull-down is not documented; the undriven test passing is the evidence.
- Fan (30 mm, Pi box): pin 4 (5V) and pin 6 (GND), always on (team lead, 2026-12-07).
- LED RGB: common anode on pin 1 (3V3); R/G/B on GPIO17/27/22 (pins 11/13/15) through 1 kΩ, active-low.
- Screen on the Pi for the driver's feedback buttons ("Hữu ích" / "Báo sai"), being designed (2026-11-06). Model and connection not chosen.
- Risk: 2 lamps x 3 W is ~1.8 A at 3.3 V, above what a typical ESP32 board's 3.3 V regulator supplies (~1 A, board not checked). Safer: lamp current from a separate 5 V buck, ESP32 only switches/dims it through a MOSFET. Lamp current not measured.

## Findings (bring-up, 2026-10-26)
- OS: Raspberry Pi OS on Debian 13 (trixie), kernel 6.18. Camera needs `camera_auto_detect=0` + `dtoverlay=ov5647` in `/boot/firmware/config.txt`
  (auto-detect found nothing, forced overlay gives a clear probe error).
  Out of date since the reflash (Pi OS Lite trixie, 2026-12-05): `camera_auto_detect=1` finds the ov5647, no overlay needed.
- Camera: OV5647, 3.6 mm lens, 67° FOV, "night vision" variant. Sees IR (no IR-cut in the dark).
  Daylight/indoor image has a pink cast; libcamera ships `ov5647_noir.json` tuning.
  Mounted upside down (2026-12-16): `PI_CAMERA_ROTATION = 180` in `wakeguard/config.py`; the sensor flips the
  readout (`rpicam-vid --rotation 180` / picamera2 `Transform`), so no CPU cost. Set it to 0 if the camera is remounted.
- **IR lamps must not be powered from the camera board.** With the 2 IR lamps mounted (powered through the
  camera's 3.3 V screw holes): first the sensor failed to probe (`ov5647_read: i2c read error ... = -5`,
  `get_throttled=0x50000`), later the Pi did not boot at all on its supply. Without the lamps: camera probes,
  640x480 at 62.5 fps available, `get_throttled=0x0`.
  Vendor docs confirm the lamps are 3 W 850 nm LEDs fed from the camera 3.3 V rail.

## Network (Pi as access point)
The car has no Wi-Fi, so the Pi hosts its own network for the dashboard / collector UI (system stays offline).
- NetworkManager profile `pi-ap`: SSID `Pi 4` (password kept outside the repo), WPA2-AES (`rsn`/`ccmp`), **5 GHz channel 36**, `ipv4.method shared`,
  Pi at **10.42.0.1/24**. Wi-Fi country `VN`.
- 5 GHz on purpose: the Pi 4 Wi-Fi and Bluetooth share one chip/antenna, and the ESP32 was then planned as a Bluetooth haptic unit (dropped 2026-11-06; 5 GHz is kept) (2.4 GHz).
  Coexistence not measured yet. Fallback if a client cannot see channel 36: `wifi.band bg wifi.channel 6`.
- Dev setup: `autoconnect-priority -10`, so known networks (home Wi-Fi, phone hotspot) win and the AP is the fallback.
  Product setup: only `pi-ap`, always on.
- Verified 2026-10-26: `nmcli connection up pi-ap` → wlan0 `type AP`, `channel 36 (5180 MHz)`, 10.42.0.1 (ran 5 min, then fell back to home Wi-Fi as scripted). Verified 2026-10-31 at a cafe (no known network): the Pi came up as AP on its own, a Mac joined with
  IP 10.42.0.219, collector status/page/preview answered over the AP (status in 29 ms).
- Known UX risk: phones may leave a Wi-Fi without internet; users must choose "stay connected".

## Open questions
- IR lamp power: separate 3.3 V buck from the 5 V supply (shared GND), optional GPIO MOSFET switch. Lamp current not measured.
- Pi power supply model/rating: unknown; must be 5 V 3 A.
- Rest: TODO (team).
