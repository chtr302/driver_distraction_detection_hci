# Product app screenshots (U2 + U3), 2026-12-05

`<screen>_<width>_<theme>.png`, headless Brave at 390x844 and 1280x800. Compare with `docs/mockups/mobile-app.html`
and `docs/mockups/laptop-app.html`.

Sources:
- Live app on the S04 recording (`--video`, default arm A2): device, home-calibrating, calibration, drivers,
  settings, home-no-trip, disconnected.
- Same recording with arm **A1** forced by a helper outside the repo: home-l1, history, trip-detail, trip-reviewed.
  On the A2 run, A2 did not fire (its 120 s share peaked at 29% against the 30% threshold).
- `synthetic-*`: made-up status and trip data, for states the recording does not reach.
- home-no-trip was taken before its alert-card text changed to "Chưa có chuyến đang chạy."; the synthetic-learning
  shot was taken before the learning card got the L1-only wording and the update count.

## Visible differences from the mockups
All screens
- Larger type and touch targets than the 300 px mockup frames; no drawn phone or laptop bezel.

Device check
- Each row has a detail line; states "! chú ý" and "chưa rõ" (IR lamps and power are not measured yet), no "52°C".
- Shown on the first visit of a browser session, then reachable from Cài đặt (and the laptop sidebar).

Home
- The current trip's alert list sits below the buttons on the phone too (the mockup draws it on the laptop only).
- The status card also shows the alert message, "đã tắt tiếng nhẹ", and a calibration bar with a link.
- Without a running trip the main button is "Hiệu chuẩn để bắt đầu chuyến" (a trip starts only after calibration).
- "Kết thúc chuyến", driver change and recalibration ask for confirmation.
- Laptop: the chart collects samples while the page is open (the server keeps 60 s), so it fills from the right;
  the three top cards stretch to equal height.

Calibration
- Only "Thấy mặt" (no gates for light, head and eyes until C1 / T7), plus one line of explanation.

History and trip detail
- A running trip is marked "đang chạy"; older dates are dd/mm.
- A reviewed alert has a "đổi" link (the latest answer wins).
- L3 is labelled "Ngủ gật kéo dài"; the closure length shows "≥" until the eyes reopen.

Drivers (no drawn mockup)
- Profile list, "Tạo và chọn", "Hiệu chuẩn lại", and the learning card when `/api/status` has `learning`.

Settings
- A second line under each switch; device state is a count ("1 mục cần chú ý"), not "Tốt", while anything is unknown.

Laptop sidebar
- "Thiết bị: …" without a temperature.
