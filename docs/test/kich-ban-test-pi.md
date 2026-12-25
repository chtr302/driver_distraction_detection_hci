# Kịch bản test toàn hệ thống trên Pi (E05_DDD)

Soạn 05/12/2026 cho buổi test sáng 06/12. Mục tiêu:
1. Xác nhận mọi tầng cảnh báo chạy đúng trên phần cứng thật.
2. Lấy số liệu và nhật ký làm bằng chứng cho chương 3 (mục 3.6).
3. Tập kịch bản trước khi quay video demo.

Mỗi bước ghi **Đạt / Không đạt** và giờ thực hiện vào bảng kết quả cuối file. Giờ ghi lại dùng để đối chiếu với nhật ký.

## 0. Chuẩn bị (khoảng 5 phút)

| Việc | Cách làm | Kiểm tra |
|---|---|---|
| Nguồn | Bộ nguồn chính hãng 5,1 V – 3 A, **không** dùng cổng Macbook | |
| Dây | LED RGB (chân 11, 13, 15, chân chung 3,3 V ở chân 1); còi qua MKE-M06 (SIG chân 16, 5V chân 2, GND chân 6; I/O còi xuống chân 9) | |
| Đèn IR | **Không cắm** (chưa có mạch hạ áp) | |
| Camera | Ngang tầm mắt, cách mặt 50–70 cm, nhìn thẳng; phòng đủ sáng | |
| Điện thoại | Cùng Wi-Fi với Pi | |
| Bấm giờ | Đồng hồ bấm giây trên điện thoại (cần cho L2, L3) | |

Lệnh chạy, gõ trên Mac:

```bash
ssh -4 e05-ptit@e05-ptit.local
cd ~/wakeguard
.venv/bin/python -m wakeguard.app --backend rpicam --profile <ten_nguoi_test> 2>&1 | tee /tmp/test_$(date +%H%M).log   # camera lắp ngược: config.py đã xoay sẵn (PI_CAMERA_ROTATION), không thêm --rotate
```

Mở trên điện thoại: `http://192.168.1.241:5051/`. Nếu IP đổi: chạy `hostname -I` trên Pi để xem.

## 1. Khởi động và hiệu chuẩn

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 1.1 | Chạy lệnh trên | Đèn chạy qua đỏ → xanh lá → xanh dương rồi tắt; còi bíp 1 tiếng rất ngắn. Màn hình in `self-test passed (outputs: GpioDriver)` |
| 1.2 | Mở trang **Hiệu chuẩn** trên điện thoại | Có hình camera, khung xanh quanh mặt, chấm ở hai mắt; vòng tiến độ chạy |
| 1.3 | Ngồi nhìn thẳng, mắt mở bình thường, **30 giây** | Khoảng giây 31: trạng thái chuyển sang **Đang giám sát**; log có `events ['calibrated']`; trang chủ hiện chuyến đi đang chạy |
| 1.4 | Trang **Cài đặt → Tình trạng thiết bị** | Camera: đang gửi hình; LED/còi: đã nhận lệnh lúc khởi động; đèn IR và nguồn: "chưa rõ" (đúng, vì chưa đo) |

## 2. Trạng thái bình thường, kiểm tra báo sai

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 2.1 | Ngồi bình thường, chớp mắt tự nhiên, nói chuyện, **2 phút** | Không có cảnh báo nào; đèn không đỏ, không vàng |
| 2.2 | Chớp mắt nhanh liên tục 10 giây | Không có cảnh báo L2 (mỗi lần nhắm < 2 s) |

## 3. Cảnh báo ngủ gật L2 và L3 (quan trọng nhất)

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 3.1 | Nhắm mắt **khoảng 2,5 giây** rồi mở | Từ giây thứ 2: đèn **đỏ**, còi **bíp nhanh lặp lại**; mở mắt khoảng 1 giây thì dừng. Log có `events ['L2']` |
| 3.2 | Nghỉ 10 giây, nhắm mắt **khoảng 4 giây** | Từ giây thứ 2: L2; từ giây thứ 3: **kêu liên tục** (L3). Mở mắt khoảng 2 giây thì dừng. Log có `L2`, `L3` |
| 3.3 | Nhắm mắt **khoảng 7 giây** | Như 3.2; thêm thông báo "(không phản hồi)" trên điện thoại. Log có `unresponsive` |
| 3.4 | Bấm **Tắt tiếng cảnh báo nhẹ** rồi lặp lại 3.1 | L2 **vẫn kêu** (không tắt tiếng được) |
| 3.5 | Bấm bật lại tiếng | |

Lưu ý: nhắm mắt **tự nhiên, đầu thẳng**. Cúi đầu sát xuống thì có thể mất mặt và ra cảnh báo "không thấy mặt" thay cho L2.

## 4. Không thấy mặt, mất tập trung

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 4.1 | Rời khỏi khung hình **15 giây**, rồi quay lại | Sau 10 giây: đèn **xanh dương**, 1 tiếng bíp, thông báo không thấy mặt. Quay lại: về bình thường. Log có `no_face`, rồi `face_back` |
| 4.2 | Quay đầu sang bên (nhìn gương) **5 giây** | **Không kêu** (luật mất tập trung đang tắt tiếng); log vẫn có `distraction` |

## 5. Lỗi camera (FAULT)

**Không rút cáp camera khi Pi đang chạy.** Giả lập lỗi bằng cách dừng tiến trình đọc camera, chạy ở cửa sổ SSH thứ hai:

```bash
pkill -x rpicam-vid
```

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 5.1 | Chạy lệnh trên | Sau khoảng 2 giây: đèn **trắng**, thông báo "không giám sát được", log có `FAULT`. Khoảng 5 giây sau app tự mở lại camera và quay về giám sát |

## 6. Cảnh báo buồn ngủ L1 (khó tạo bằng diễn)

L1 cần ít nhất 30% số khung trong 2 phút (với cánh tay A2) được đánh giá buồn ngủ. Trang **Tài xế** hiện cánh tay đang dùng (A1 là 20% trong 1 phút).

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 6.1 | **3 phút**: chớp mắt thật chậm, mí mắt sụp nửa chừng, thỉnh thoảng gật nhẹ; **không nhắm quá 2 giây** | Nếu đạt: đèn **vàng**, 3 tiếng bíp, thông báo nghỉ ngơi. Biểu đồ mức buồn ngủ trên trang chủ đi lên |
| 6.2 | Ghi lại dù đạt hay không | Không đạt **không phải lỗi**: L1 được thiết kế để ít báo sai. Ghi lại để báo cáo trung thực |

## 7. Kết thúc chuyến, đánh giá cảnh báo, học tăng cường

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 7.1 | Trang chủ → **Kết thúc chuyến** | Chuyến hiện trong **Lịch sử**, có đủ các cảnh báo L2/L3 (và L1 nếu có) của buổi test |
| 7.2 | Mở chuyến, đánh giá từng cảnh báo: **Đúng** | Đánh giá được lưu; nếu có L1 thì log có `rl_update` |
| 7.3 | Trang **Tài xế** → xem phần học tăng cường | Hiện cánh tay và xác suất chọn từng cánh tay |

## 8. Hiệu năng và tắt máy

| # | Thao tác | Kết quả đúng |
|---|---|---|
| 8.1 | Cả buổi test (khoảng 20 phút): đọc nguồn, nhiệt độ ở cửa sổ SSH thứ hai: `vcgencmd get_throttled; vcgencmd measure_temp` | `throttled=0x0`; nhiệt độ ghi lại (chưa có ngưỡng; đo để báo cáo) |
| 8.2 | Bấm **Ctrl+C** ở cửa sổ chạy app | Còi tắt ngay; dòng cuối in `processed N frames, median … ms, p95 … ms`. Ghi lại hai số này |
| 8.3 | `pinctrl get 23` | `lo` (còi không kẹt) |

## 9. Lấy bằng chứng sau buổi test

Chạy trên Pi. In tóm tắt chuyến mới nhất (chỉ đọc, không sửa gì):

```bash
cd ~/wakeguard && .venv/bin/python - <<'EOF'
import json, glob
f = sorted(glob.glob("logs/trip_*.jsonl"))[-1]
print(f)
for line in open(f, encoding="utf-8"):
    r = json.loads(line)
    if r["type"] in ("event", "user", "rl_choice", "rl_update", "review", "trip_end"):
        print(r.get("t"), r["type"], r.get("events") or r.get("action") or r.get("arm") or r.get("value") or "",
              r.get("closed_s", ""))
EOF
```

Chép về Mac (chạy trên Mac):

```bash
scp -4 e05-ptit@e05-ptit.local:'~/wakeguard/logs/trip_2026120*.jsonl' ~/Downloads/
scp -4 e05-ptit@e05-ptit.local:/tmp/test_*.log ~/Downloads/
```

## Bảng kết quả

| # | Giờ | Đạt / Không | Ghi chú (thấy gì, nghe gì) |
|---|---|---|---|
| 1.1 | | | |
| 1.2 | | | |
| 1.3 | | | |
| 1.4 | | | |
| 2.1 | | | |
| 2.2 | | | |
| 3.1 | | | |
| 3.2 | | | |
| 3.3 | | | |
| 3.4 | | | |
| 4.1 | | | |
| 4.2 | | | |
| 5.1 | | | |
| 6.1 | | | |
| 7.1 | | | |
| 7.2 | | | |
| 7.3 | | | |
| 8.1 | | | |
| 8.2 | | | |
| 8.3 | | | |
