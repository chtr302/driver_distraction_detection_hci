# KẾT LUẬN VÀ KIẾN NGHỊ

## Kết luận

Đồ án đã xây dựng E05_DDD, một thiết bị giám sát buồn ngủ của tài xế chạy hoàn toàn ngoại tuyến trên Raspberry Pi 4.

- **Hoạt động thời gian thực trên CPU nhúng.** Hệ thống xử lý 12 khung hình mỗi giây, mỗi khung khoảng 61 ms (giới hạn
  83 ms). Toàn bộ chuỗi chạy trên thiết bị: camera → điểm mốc khuôn mặt → mô hình GRU → luật cảnh báo → đèn, còi.
- **Mô hình chuỗi GRU nhỏ (12.418 tham số), huấn luyện trên bốn bộ dữ liệu công khai.**
  - Trên người chưa từng thấy, mô hình vượt rõ luật ngưỡng cơ sở: AUC theo khung 0,95 so với 0,74 trên NTHU-DDD; phát
    hiện 95% sự kiện buồn ngủ với độ trễ dưới 1 giây.
  - Mức nền riêng của từng tài xế và bước chọn điểm vận hành đưa số lần báo sai về mức có thể dùng được.
- **Cảnh báo phân tầng theo định nghĩa của Euro NCAP.** Buồn ngủ kéo dài (L1), ngủ gật ngắn (L2) và ngủ (L3) là các
  mức riêng; L2 và L3 không tắt tiếng được.
  - Trên 12,3 giờ dữ liệu tỉnh táo, L1 và L2 cộng lại báo sai 0,65 lần/giờ và đạt 43–71% chuỗi buồn ngủ, gần các giá
    trị tham khảo cho cảnh báo buồn ngủ.
  - So với phương án ban đầu, số lần báo sai giảm khoảng 9 lần.
- **Học tăng cường được tích hợp vào sản phẩm** dưới dạng bài toán bandit với lấy mẫu Thompson. Lớp này chọn riêng cho
  từng tài xế một trong bốn bộ tham số cảnh báo đã kiểm chứng, có giới hạn an toàn rõ ràng: không bao giờ chạm tới cảnh
  báo nguy hiểm.
  - Mô phỏng cho thấy lớp học hội tụ trong vài giờ lái với phần lớn người có điều cần học.
  - Lợi ích thực tế chưa được kiểm chứng ngoài mô phỏng.
- **Sản phẩm hoàn chỉnh cho người dùng:** ứng dụng web cho điện thoại, hồ sơ nhiều tài xế, lịch sử và đánh giá từng
  cảnh báo, kiểm tra thiết bị, hình camera để lắp đặt. Phần mềm có các cơ chế bảo vệ cho phần liên quan an toàn: tệp an
  toàn bị khóa, kiểm thử hồi quy toàn hệ thống, chịu lỗi khi mất điện, và đã qua rà soát mã độc lập.

## Kiến nghị và hướng phát triển

1. **Thu dữ liệu trong xe bằng chính thiết bị**, có nhãn theo thang KSS và nhãn "mắt trên đường / ngoài đường". Đây là
   điều kiện để:
   - đánh giá đúng điều kiện sử dụng;
   - kiểm chứng mức báo sai của L2/L3 (cần hơn 100 giờ lái tỉnh táo);
   - bật cảnh báo mất tập trung.
2. **Hoàn thiện phần cứng:**
   - lắp đèn hồng ngoại với nguồn riêng qua mạch hạ áp;
   - dịch vụ tự khởi động và cơ chế giám sát chương trình (watchdog), để còi không kẹt khi chương trình treo;
   - đo nhiệt độ khi chạy lâu trong hộp kín.
3. **Học tăng cường:**
   - khớp bảng phần thưởng với mục tiêu (cân bằng giữa báo sai và bỏ sót);
   - đánh giá trên các chuyến lái dài kèm phản hồi thật của tài xế;
   - sau đó mới mở rộng sang chọn hành động theo ngữ cảnh.
4. **Hiệu chuẩn chặt hơn:** chỉ lấy các khung đạt chuẩn, bỏ qua khung xấu, tự thử lại; đã có thiết kế và đánh giá ban
   đầu.
5. **Hướng nhìn của mắt** thay cho góc quay đầu để phát hiện mất tập trung.
