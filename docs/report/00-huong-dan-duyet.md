# Bản thảo báo cáo: hướng dẫn duyệt

Soạn ngày 05/12/2026 (Claude) để team lead duyệt trước khi đưa lên Google Doc "BKDK2_E05", tab Final.
Mọi số liệu lấy từ tài liệu thiết kế trong repo (`docs/design/*.md`) và các lần đo ghi trong đó; không có số nào
viết theo trí nhớ. Chỗ chưa có dữ liệu được ghi rõ **[CẦN BỔ SUNG]**.

## Những mục được soạn và việc cần làm với từng mục

| Mục trong báo cáo | Hiện trạng trên Doc | Việc làm | Phần trong bản thảo |
|---|---|---|---|
| 1.3.3 | "Mạng Attention-GRU đa nhiệm" (sai: mô hình không có attention) | **Thay toàn bộ**, đổi tên thành "Mạng nơ-ron hồi quy và mạng GRU" | 1.3.3 |
| 1.3.4 | "Học tăng cường cho quyết định cảnh báo" (sai: RL không quyết định cảnh báo) | **Thay toàn bộ**, đổi tên thành "Học tăng cường và bài toán bandit nhiều lựa chọn" | 1.3.4 |
| 1.4 | "Kiến trúc hệ thống đề xuất" (chưa đọc lại nội dung hiện tại) | **Đề xuất thay**, đối chiếu với bản đang có | 1.4 |
| 1.7 | "Bộ dữ liệu CSV và chuẩn bị huấn luyện" (chỉ nói dữ liệu tự thu) | **Thay toàn bộ**, giữ ý "CSV" vì mọi nguồn đều được trích thành CSV từng khung | 1.7 |
| 2.1 | "Phần mềm" | **Viết mới** (thiết kế phần mềm, gồm phần GRU của nhóm chuyển từ 1.3.3 sang) | 2.1 |
| 2.2.x | Phần cứng (thành viên khác viết) | **Chỉ bổ sung** các điểm đã thay đổi khi lắp thật ngày 05/12 | 2.2 (bổ sung) |
| Chương 3 | Trống | **Viết mới** | Chương 3 |
| Kết luận và kiến nghị | Chưa đọc | **Đề xuất** | Kết luận |

## Những mục chưa soạn nhưng nên kiểm lại
- **1.3.6 Phản hồi đa phương thức, 1.5 Danh mục thiết bị, 1.6 Lắp đặt**: động cơ rung đã bị bỏ (06/11/2026); còi là
  còi chủ động (chỉ bật/tắt), phân biệt mức cảnh báo bằng nhịp; nếu các mục này còn nhắc rung hoặc âm lượng thì cần sửa.
- **2.2.6 Đấu nối ESP32–MOSFET với hai đèn IR**: chưa lắp được (thiếu mạch hạ áp 5 V → 3,3 V); nên ghi là thiết kế,
  chưa kiểm thử.
- **Mở đầu, 1.1, 1.2**: tên sản phẩm nay là **E05_DDD**.

## Quy ước
- Tài liệu tham khảo đánh số chung [1]–[17] ở cuối bản thảo; khi chép sang Doc cần đánh lại theo danh mục chung.
- `[Hình x.y: ...]` và `[Bảng x.y]`: số thứ tự đánh lại khi chép. Hình vẽ theo khung chung đã duyệt
  (`docs/diagrams/report/`, màu của app, đầu hình "E05_DDD | tên hình | logo PTIT").
- Thuật ngữ: giữ tên tiếng Anh trong ngoặc lần đầu xuất hiện.
