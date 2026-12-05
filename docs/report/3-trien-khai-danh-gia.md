# CHƯƠNG 3. TRIỂN KHAI VÀ ĐÁNH GIÁ

## 3.1. Môi trường triển khai

[Bảng 3.x. Cấu hình thiết bị]

| Thành phần | Cấu hình |
|---|---|
| Máy tính nhúng | Raspberry Pi 4 Model B, 4 GB RAM, chỉ dùng CPU (4 nhân Cortex-A72) |
| Hệ điều hành | Raspberry Pi OS Lite 64 bit (Debian 13), nhân Linux 6.18 |
| Phần mềm | Python 3.13.5, numpy 2.5.5, ONNX Runtime 1.32 (CPU), OpenCV 5.1, Flask 3.1 |
| Camera | OV5647 bản quan sát ban đêm, 640×480 |
| Đầu ra | LED RGB, còi chủ động qua MOSFET MKE-M06 |
| Nguồn | Bộ nguồn chính hãng 5,1 V – 3 A |

- Mã chạy trên thiết bị (`wakeguard/`) cùng các mô hình ONNX được chép lên Pi; thư viện được cài trong một môi trường
  Python riêng.
- Toàn bộ bộ kiểm thử chạy được trên Pi, gồm cả bài hồi quy so đầu ra của toàn hệ thống với bản đã duyệt; ngày 05/12
  đạt 115 bài, 1 bài bỏ qua.
- Thiết bị không cần Internet khi chạy; điện thoại kết nối qua Wi-Fi riêng của thiết bị.
- **[CẦN BỔ SUNG]:** cấu hình điểm phát Wi-Fi trên bản cài đặt mới, và dịch vụ tự khởi động khi cấp nguồn.

## 3.2. Hiệu năng thời gian thực

Yêu cầu: xử lý kịp **12 khung/giây**, tức **không quá 83 ms mỗi khung**. Đây là tốc độ mô hình GRU được huấn luyện;
mọi luật cảnh báo tính theo giây, nên điều quan trọng là xử lý xong mỗi khung trước khi khung sau tới.

[Bảng 3.x. Thời gian xử lý trên Pi 4, video thử S04 dài 232 giây, 2.424 khung]

| Công đoạn | Trung vị | Phân vị 95 |
|---|---|---|
| Mô hình khuôn mặt (cả ba mô hình) | 59,5 ms | 61,7 ms |
| — trong đó: mô hình 478 điểm mốc | 46,9 ms | |
| — trong đó: mô hình blendshape | 6,1 ms | |
| — trong đó: tính toán hình học, tiền xử lý | 4,7 ms | |
| Đặc trưng + 3 mô hình GRU + luật cảnh báo | 1,5 ms | 1,5 ms |
| **Toàn bộ một khung (ứng dụng thật, đầu vào là video)** | **61,2 ms** | **63,1 ms** |

**Đánh giá:**
- Ứng dụng giữ được 12,0–12,2 khung/giây; nhiệt độ chip không quá 57 °C; không lần nào sụt áp.
- Thời gian dư khoảng 22 ms mỗi khung. Độ trễ thêm vào một cảnh báo khoảng 0,06 giây, nhỏ so với 2 giây nhắm mắt cần
  để kích hoạt L2.
- Phần lớn thời gian nằm ở mô hình khuôn mặt; GRU và các luật chỉ chiếm khoảng 2,5%.

**Các cách tăng tốc đã thử và bị loại:**
- *Lượng tử hóa INT8 mô hình điểm mốc:* chậm hơn (65,1 so với 46,9 ms) và sai lệch điểm mắt tới 9,8 px (trung vị) trên
  ảnh 256 px.
- *Thay đổi số luồng tính toán:* 1 luồng mất 93,9 ms; 3 luồng 59,3 ms; mặc định (một luồng mỗi nhân) 57,7 ms. Giữ mặc
  định.

**Với camera thật** (05/12/2026, người ngồi trước camera, 2 phút):
- trung vị 65,1 ms, phân vị 95 là 69,4 ms;
- không sụt áp;
- nhiệt độ tăng từ 49 lên 52 °C sau 2 phút. Cần đo dài hơn trước khi đóng hộp.

**Ảnh hưởng của hình camera trên điện thoại** (đầu vào là video có mặt người, mỗi cấu hình 60 giây):

| Cấu hình | Trung vị | Phân vị 95 |
|---|---|---|
| Không mở hình camera | 61,1 ms | 62,8 ms |
| Mở hình camera (11,6 ảnh/giây gửi tới điện thoại) | 61,3 ms | 63,4 ms |

Hình camera chỉ làm phân vị 95 tăng thêm 0,6 ms. Có một lần đo trực tiếp trước đó cho phân vị 95 là 89,4 ms nhưng không
lặp lại được. Nguyên nhân chưa xác định; nhiều khả năng là các khung bị mất dấu mặt rồi phải dò lại, vì lúc đó tài xế đang
dùng điện thoại và ra vào khung hình.

## 3.3. Đánh giá mô hình GRU

**Cách đánh giá.**
- Chia theo người (mục 1.7.4): mỗi kết quả là của người mà mô hình chưa từng thấy.
- Chỉ số:
  - AUC theo khung;
  - tỉ lệ sự kiện buồn ngủ được phát hiện (độ nhạy theo sự kiện);
  - độ trễ phát hiện;
  - số lần báo sai mỗi giờ trên dữ liệu tỉnh táo.
- Mốc so sánh **B0** là luật ngưỡng `eyeBlink` theo từng người, được chỉnh trên cùng cách chia dữ liệu.

[Bảng 3.x. So sánh các cấu hình huấn luyện, trung bình ± độ lệch chuẩn trên 3 hạt giống]

| Chỉ số | B0 | A | B | C | D |
|---|---|---|---|---|---|
| NTHU, AUC theo khung | 0,742 | 0,876 ± 0,014 | 0,949 ± 0,005 | 0,947 ± 0,016 | 0,924 ± 0,005 |
| NTHU, tỉ lệ sự kiện phát hiện | 0,667 | 0,658 ± 0,084 | 0,839 ± 0,024 | **0,950 ± 0,000** | 0,853 ± 0,064 |
| NTHU, độ trễ phát hiện (s) | 14,6 | 3,6 ± 3,9 | 5,8 ± 0,2 | **0,9 ± 0,4** | 2,3 ± 2,1 |
| NTHU 18 người, AUC theo chuỗi | 0,760 | 0,946 ± 0,006 | 0,990 ± 0,003 | 0,988 ± 0,002 | 0,991 ± 0,003 |
| SUST (xe thật), AUC theo đoạn | 0,722 | 0,655 ± 0,015 | 0,650 ± 0,012 | **0,720 ± 0,014** | 0,720 ± 0,003 |
| UTA, AUC mức mệt mỏi (cửa sổ 60 s) | – | 0,724 ± 0,011 | 0,758 ± 0,010 | 0,755 ± 0,013 | – |

**Nhận xét:**
- Mô hình GRU vượt rõ luật ngưỡng B0 trên NTHU: AUC 0,95 so với 0,74; độ trễ phát hiện dưới 1 giây so với 14,6 giây.
- Thêm NTHU 18 người (B so với A) cải thiện mạnh trên NTHU.
- Thêm dữ liệu xe thật SUST (C so với B) đưa AUC trên SUST từ 0,65 lên 0,72. Mức này chỉ ngang luật B0; SUST là nguồn
  khó nhất vì mỗi đoạn chỉ 10 giây và mô hình phải bắt đầu "lạnh".
- Ở ngưỡng ban đầu, mọi cấu hình (kể cả B0) báo sai 15–90 lần/giờ trên dữ liệu tỉnh táo. Vì vậy bước chọn điểm vận
  hành (mục 2.1.4) là cần thiết.

**Chọn điểm vận hành:**
- Tìm trên lưới: hệ số làm mượt α, ngưỡng δ, cách tích lũy.
- Mục tiêu: độ nhạy lớn nhất trong một giới hạn số lần báo sai mỗi giờ, tính trên 12,3 giờ dữ liệu tỉnh táo.
- Để có con số trung thực, quy tắc được chọn trên 5 phần chia và chấm điểm trên phần thứ 6.

[Bảng 3.x. Độ nhạy / số lần báo sai mỗi giờ theo giới hạn, chọn trên 5 phần và chấm trên phần thứ 6]

| Giới hạn báo sai/giờ | A (gộp 3) | B (gộp 3) | C, 1 mô hình | **C (gộp 3)** | D (gộp 3) |
|---|---|---|---|---|---|
| 2 | 0,35 / 2,3 | 0,45 / 2,9 | 0,35–0,39 / 2,1–2,5 | 0,41 / 2,8 | 0,32 / 1,9 |
| 4 | 0,43 / 4,8 | 0,52 / 6,2 | 0,40–0,49 / 4,4–4,8 | 0,54 / 4,5 | 0,52 / 4,1 |
| 6 | 0,47 / 6,0 | 0,55 / 7,3 | 0,48–0,56 / 5,8–6,2 | **0,62 / 5,5** | 0,54 / 5,8 |
| 10 | 0,52 / 10,1 | 0,62 / 9,5 | 0,58–0,64 / 8,7–11,3 | 0,65 / 8,8 | 0,61 / 10,1 |

- Gộp 3 mô hình tăng độ nhạy thêm khoảng 0,06 so với một mô hình, ở cùng mức báo sai, với chi phí rất nhỏ (GRU chỉ
  chiếm 1,5 ms mỗi khung cho cả ba mô hình và luật).
- Cấu hình chọn (C, gộp 3, giới hạn 6/giờ):
  - phát hiện 87,5% sự kiện buồn ngủ của NTHU;
  - 85% chuỗi buồn ngủ của NTHU 18 người đạt cảnh báo;
  - báo sai 1,5 lần/giờ (NTHU 18 người), 2,8 lần/giờ (SUST), 6,7 lần/giờ (UTA).

## 3.4. Đánh giá các tầng luật cảnh báo

Các luật được đánh giá trên điểm số ngoài phần huấn luyện, cùng 12,3 giờ dữ liệu tỉnh táo; độ nhạy là tỉ lệ chuỗi
buồn ngủ đạt tới tầng đó.

[Bảng 3.x. Luật cảnh báo so với giá trị tham khảo của Euro NCAP [14]]

| Luật | Báo sai / giờ | Chuỗi buồn ngủ NTHU 18 người đạt | Video buồn ngủ UTA đạt | Tham khảo Euro NCAP (báo sai/giờ; độ nhạy) |
|---|---|---|---|---|
| Phương án "bể điểm" ban đầu (mức vàng) | 5,67 | 0,86 | chưa đo | – |
| L1 (120 s; 2,0; 30%) | 0,49 | 0,60 | 0,21 | buồn ngủ: 0,5; 40% |
| L1, chọn trên 5 phần, chấm trên phần còn lại | 0,97 | 0,59 | 0,19 | |
| L2 (nhắm mắt ≥ 2,0 s) | 0,16 | 0,51 | 0,38 | ngủ gật ngắn: 0,01; 40% |
| L3 (nhắm mắt ≥ 3,0 s) | 0,00 | 0,32 | 0,28 | ngủ: 0,005; 40% |
| **L1 hoặc L2** | **0,65** | **0,71** | **0,43** | |

**Nhận xét:**
- Thiết kế phân tầng giảm số lần báo sai so với phương án "bể điểm" khoảng 9 lần (5,67 xuống 0,65 mỗi giờ).
- L1 đạt mức tham khảo cho buồn ngủ trên dữ liệu chọn tham số. Ước lượng trung thực (chọn và chấm trên phần khác nhau)
  là khoảng 1 lần báo sai mỗi giờ.
- Kết hợp L1 và L2 đạt 43% video buồn ngủ của UTA, gần giá trị tham khảo 40%; trên NTHU đạt 71%.
- Kiểm tra phần mềm thật: chạy lại luật của mã chạy trên thiết bị trên cùng điểm số cho kết quả L1 trùng khớp hoàn
  toàn với bản tham chiếu ở tất cả 2.370 phiên.

**Mất tập trung:**
- Trên video tỉnh táo trong nhà, luật quay đầu báo 0–0,8 lần/giờ. Trên dữ liệu xe thật SUST thì lên **19,2 lần/giờ**,
  vì trong xe tài xế thường quay đầu nhìn gương và ngã rẽ.
- Vì vậy luật này hiện chỉ ghi nhật ký, chưa phát cảnh báo. Hướng tiếp theo là dùng hướng nhìn của mắt thay cho góc đầu.

**Giới hạn của các con số:**
- 12,3 giờ dữ liệu tỉnh táo chỉ phân giải được khoảng 0,08 lần/giờ (một sự kiện), nên chưa kiểm chứng được mức
  0,01 và 0,005 lần/giờ cho L2, L3; cần hơn 100 giờ lái tỉnh táo.
- Không có bản ghi nào dài quá khoảng 10 phút, nên hành vi trong chuyến lái dài chưa được kiểm chứng.
- Dữ liệu đều là phòng thí nghiệm, tại nhà hoặc đoạn ngắn trong xe; chưa đo trên camera của thiết bị gắn trong xe.

## 3.5. Đánh giá lớp học tăng cường

Vì chưa có dữ liệu lái thật kèm phản hồi của tài xế, lớp học tăng cường được đánh giá bằng **mô phỏng ngoại tuyến**
trên dữ liệu đã ghi.

**Thiết lập mô phỏng:**
- 65 người (18 NTHU, 47 UTA), 361 bản ghi, 22,8 giờ.
- Mỗi chuyến 30 phút ghép từ các bản ghi của một người.
- Tình huống "đường thật": bản ghi buồn ngủ chiếm 10% (khoảng 1,1 cảnh báo mỗi giờ).
- Tài xế mô phỏng bấm đánh giá đúng sự thật với xác suất $p$.
- Mỗi lần chạy mô phỏng 500 giờ, 20 hạt giống.
- Bảng phần thưởng trong mô phỏng: bỏ sót bị phạt −5, báo sai bị phạt −1.

**Ai có điều gì để học:**
- 26 người có cánh tay tốt nhất không phải A2;
- 6 người có A2 là tốt nhất;
- 33 người (đều thuộc UTA) cho kết quả như nhau ở cả bốn cánh tay.

[Bảng 3.x. Thời gian để lớp học ổn định ở cánh tay tốt nhất, 26 người có cánh tay tốt nhất khác A2]

| Xác suất bấm đánh giá $p$ | Số giờ lái để ổn định (trung vị [tứ phân vị]) | Tỉ lệ lần chạy ổn định trong 20 / 50 / 400 giờ |
|---|---|---|
| 0,3 | 2 [1; 5] | 88 / 93 / 96% |
| 0,6 | 1 [1; 4] | 93 / 96 / 96% |
| 1,0 | 1 [1; 2] | 94 / 96 / 96% |

**Độ nhạy của kết quả với các giả định:**
- Bỏ phần thưởng từ sự kiện nhắm mắt (chỉ dựa vào nút bấm): cần 13 giờ.
- Chỉ dựa vào nút bấm và buồn ngủ hiếm (2% bản ghi): cần 51 giờ; 14% số lần chạy chưa ổn định sau 400 giờ.

**So với luôn dùng A2** (trên cùng dữ liệu): báo sai 0,33 so với 0,65 lần/giờ; tỉ lệ đạt cảnh báo 0,62 so với 0,52.

**Kết luận trung thực:**
- Các con số trên là **trong mẫu**: cánh tay được học và chấm trên cùng bản ghi, và bản ghi ngắn (trung vị 1,6 phút)
  được lặp lại hàng trăm giờ.
- Kiểm tra tách biệt trên NTHU (học trên một nửa bản ghi, chấm trên nửa còn lại): lựa chọn cá nhân hóa cho kết quả
  ngang với việc **cố định A1**, tức chưa chứng minh được lợi ích của việc học so với một lựa chọn cố định tốt hơn.
- Lớp học vẫn được đưa vào sản phẩm theo đúng mục tiêu đề tài. Thiết kế giới hạn an toàn (mục 2.1.7) bảo đảm lớp học
  không làm hệ thống kém an toàn hơn: nó chỉ chọn giữa bốn bộ tham số đã đo, và không bao giờ chạm tới L2/L3.
- Bảng phần thưởng trong sản phẩm (bỏ sót bị phạt −1) khác bảng mô phỏng (−5), nên thời gian ổn định ở trên không áp
  dụng trực tiếp. Đánh giá lợi ích thật cần các chuyến lái dài kèm phản hồi thật.

## 3.6. Kiểm thử tích hợp trên thiết bị

Ngày 05/12/2026, hệ thống được lắp và chạy trên phần cứng thật:

[Bảng 3.x. Kết quả kiểm thử trên thiết bị]

| Hạng mục | Cách kiểm tra | Kết quả |
|---|---|---|
| Camera | Liệt kê camera, chụp ảnh, đo độ nét | Nhận OV5647; sau khi chỉnh nét, độ nét tăng từ 9 lên 47, mô hình nhận mặt ở mọi khung |
| Đèn LED | Bật lần lượt đỏ, xanh lá, xanh dương, vàng, trắng | Đạt sau khi nối chân chung 3,3 V |
| Còi qua MOSFET | Chân bỏ trống / mức thấp / mức cao | Im / im / kêu, đúng thiết kế |
| 7 nhịp còi | Phát qua bộ điều khiển đầu ra của ứng dụng | Đủ 7 nhịp |
| Toàn hệ thống | Chạy ứng dụng với camera thật | Tự kiểm tra đạt → hiệu chuẩn xong ở giây 31,5 → giám sát; lớp học tăng cường chọn cánh tay cho hồ sơ mới; nhật ký chuyến đi ghi đủ |
| Ứng dụng web | Mở trên điện thoại qua mạng nội bộ | Trạng thái cập nhật trực tiếp; hình camera ở màn hiệu chuẩn đạt 11,6 ảnh/giây |
| Tắt an toàn | Gửi tín hiệu dừng ở các thời điểm 0,6 / 1,2 / 2,0 / 2,5 / 4 giây sau khi khởi động | Không lỗi; chân còi luôn về mức thấp |

**Rà soát mã độc lập.** Một lượt rà soát mã toàn bộ phần chạy trên thiết bị phát hiện 2 lỗi nghiêm trọng:
- một yêu cầu từ điện thoại có trường thừa làm dừng vòng lặp camera;
- tệp hồ sơ tài xế hỏng (do mất điện khi đang ghi) làm chương trình không khởi động được.

Cùng với đó là các lỗi khiến còi có thể bị kẹt khi tắt chương trình. Tất cả đã được sửa và có bài kiểm thử riêng. Lượt
rà soát thứ hai, trên chính bản sửa, phát hiện thêm một lỗi mới (hai tên tài xế trùng tệp làm mất hồ sơ); lỗi này cũng
đã được sửa. Bộ kiểm thử hiện có 146 bài, chạy tự động trước mỗi lần lưu mã.

## 3.7. Giao diện người dùng

**[CẦN BỔ SUNG: chèn ảnh chụp]**
- [Hình 3.x: Trang chủ trên điện thoại khi đang giám sát.]
- [Hình 3.x: Màn hiệu chuẩn có hình camera, khung mặt và điểm mắt.]
- [Hình 3.x: Chi tiết một chuyến đi, nơi tài xế đánh giá từng cảnh báo.]
- [Hình 3.x: Giao diện trên máy tính.]

## 3.8. So sánh với các mô hình khác

**[CẦN BỔ SUNG: kết quả của thành viên phụ trách so sánh mô hình.]**

Điều kiện để bảng so sánh công bằng (đã thống nhất):
- cùng tập video, cùng nhãn, cùng chỉ số cho mọi mô hình;
- không mô hình nào được huấn luyện trên tập so sánh; nếu có thì phải ghi rõ;
- mỗi video bắt đầu bằng khoảng 30 giây tài xế tỉnh táo, để mô hình GRU hiệu chuẩn;
- đo thời gian trên cùng một máy.

Công cụ chạy mô hình của nhóm trên video: `lab/eval/run_video.py`. Công cụ xuất mỗi video một tệp CSV gồm quyết định và
thời gian xử lý của từng khung.

## 3.9. Hạn chế

- **Dữ liệu:** dữ liệu huấn luyện chủ yếu quay trong phòng thí nghiệm hoặc tại nhà; dữ liệu xe thật chỉ có đoạn 10 giây.
  Chưa có bản ghi trong xe bằng chính thiết bị.
- **Báo sai:** chưa đủ giờ dữ liệu để kiểm chứng mức báo sai rất thấp mà Euro NCAP gợi ý cho L2 và L3.
- **Học tăng cường:** lợi ích mới được thể hiện trong mô phỏng trong mẫu; bảng phần thưởng của sản phẩm là tạm thời.
- **Hiệu chuẩn:** phương án hiệu chuẩn chặt hơn (lọc khung đạt chuẩn, kiểu Face ID) đã được thử nhưng chưa đưa vào sản
  phẩm, vì còn 3/10 phiên tự thu bị từ chối và một phiên cho cảnh báo sai.
- **Phần cứng:** đèn hồng ngoại chưa lắp; chưa có cơ chế tự khởi động và giám sát chương trình (watchdog); chưa đo nhiệt
  độ khi chạy lâu trong hộp kín.
- **Mất tập trung:** luật quay đầu báo sai nhiều trong xe thật nên chưa bật.
