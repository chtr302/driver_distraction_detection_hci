<!-- Tệp ghép tự động từ các tệp riêng trong docs/report/; sửa ở tệp riêng rồi ghép lại. -->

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

---

# 1.3.3. Mạng nơ-ron hồi quy và mạng GRU

## a) Dữ liệu chuỗi thời gian và mạng nơ-ron hồi quy

Buồn ngủ khi lái xe không thể hiện qua một khung hình đơn lẻ mà qua diễn biến theo thời gian: chớp mắt chậm dần, mí mắt
sụp kéo dài, đầu gật rồi ngẩng lên. Cùng một hình ảnh mắt nhắm có thể là một cái chớp mắt bình thường (khoảng một phần
mười giây) hoặc dấu hiệu ngủ gật (vài giây); chỉ khi xét chuỗi các khung hình liên tiếp mới phân biệt được hai trường
hợp. Vì vậy bài toán phù hợp với các mô hình xử lý dữ liệu chuỗi thời gian.

Mạng nơ-ron hồi quy (Recurrent Neural Network, RNN) xử lý chuỗi đầu vào $x_1, x_2, \dots, x_T$ lần lượt từng bước. Tại
bước $t$, mạng nhận đầu vào hiện tại $x_t$ và trạng thái ẩn của bước trước $h_{t-1}$, rồi tính trạng thái ẩn mới:

$$h_t = \tanh\left(W x_t + U h_{t-1} + b\right)$$

Trạng thái ẩn $h_t$ đóng vai trò "bộ nhớ" tóm tắt những gì mạng đã thấy từ đầu chuỗi đến thời điểm $t$. Cùng một bộ
tham số $W, U, b$ được dùng lại ở mọi bước, nên mạng xử lý được chuỗi có độ dài bất kỳ. Mạng được huấn luyện bằng lan
truyền ngược theo thời gian (Backpropagation Through Time): chuỗi được "trải" thành một mạng nhiều tầng, mỗi tầng là một
bước thời gian dùng chung tham số, rồi gradient của hàm mất mát được lan truyền ngược qua tất cả các bước.

Hạn chế chính của RNN cơ bản là khó học các phụ thuộc xa. Khi huấn luyện bằng lan truyền ngược theo thời gian, gradient
được nhân liên tiếp qua nhiều bước nên có xu hướng tiêu biến (tiến về 0) hoặc bùng nổ, khiến mạng gần như không học
được mối liên hệ giữa các sự kiện cách nhau nhiều bước [1]. Với tốc độ 12 khung hình mỗi giây, một khoảng 10 giây đã là
120 bước, đủ dài để vấn đề này xuất hiện.

## b) Cơ chế cổng: LSTM và GRU

Để khắc phục, Hochreiter và Schmidhuber đề xuất LSTM (Long Short-Term Memory) [2], dùng các "cổng" học được để quyết
định thông tin nào được giữ lại, ghi thêm hay đưa ra ở mỗi bước. LSTM có ba cổng (quên, vào, ra) và một ô nhớ riêng
bên cạnh trạng thái ẩn.

GRU (Gated Recurrent Unit) do Cho và cộng sự đề xuất năm 2014 [3] là phiên bản gọn hơn: chỉ hai cổng và không có ô nhớ
riêng. Các cổng dùng hàm sigmoid $\sigma(a) = 1/(1 + e^{-a})$, cho giá trị trong khoảng $(0, 1)$, nên mỗi phần tử của
cổng hoạt động như một "van" mở từ 0 (đóng) đến 1 (mở hoàn toàn); trạng thái ứng viên dùng hàm
$\tanh(a) = (e^{a} - e^{-a})/(e^{a} + e^{-a})$, cho giá trị trong khoảng $(-1, 1)$. Tại bước $t$, với $\odot$ là phép
nhân từng phần tử:

$$z_t = \sigma\left(W_z x_t + U_z h_{t-1} + b_z\right) \qquad \text{(cổng cập nhật)}$$
$$r_t = \sigma\left(W_r x_t + U_r h_{t-1} + b_r\right) \qquad \text{(cổng đặt lại)}$$
$$\tilde{h}_t = \tanh\left(W_h x_t + U_h \left(r_t \odot h_{t-1}\right) + b_h\right) \qquad \text{(trạng thái ứng viên)}$$
$$h_t = z_t \odot h_{t-1} + \left(1 - z_t\right) \odot \tilde{h}_t$$

- Cổng đặt lại $r_t$ quyết định phần nào của trạng thái cũ được dùng khi tính trạng thái ứng viên. Khi $r_t$ gần 0,
  mạng "quên" quá khứ và tính $\tilde{h}_t$ chủ yếu từ đầu vào hiện tại.
- Cổng cập nhật $z_t$ trộn trạng thái cũ với trạng thái ứng viên. Khi $z_t$ gần 1, trạng thái được giữ gần như nguyên
  vẹn qua nhiều bước; nhờ đó gradient có đường truyền ngắn qua thời gian và mạng học được phụ thuộc xa.

[Hình 1.x: Cấu tạo một ô GRU. Trạng thái trước $h_{t-1}$ và đầu vào $x_t$ được ghép để tính cổng đặt lại $r_t$ và cổng
cập nhật $z_t$; đường màu xanh là đường giữ trạng thái qua các bước. Tệp gốc: `docs/diagrams/report/fig-1-gru-cell.html`.]

Với đầu vào $m$ chiều và trạng thái ẩn $n$ chiều, GRU có ba nhóm trọng số (cho $z$, $r$, $\tilde{h}$), còn LSTM có
bốn nhóm (ba cổng và ô nhớ); với cùng kích thước, GRU có khoảng ba phần tư số tham số của LSTM. Thực nghiệm của Chung
và cộng sự [4] trên mô hình hóa âm nhạc và tín hiệu tiếng nói cho thấy cả hai loại đơn vị có cổng đều vượt RNN cơ bản,
và GRU cho kết quả tương đương LSTM.

## c) So sánh với mô hình dựa trên cơ chế chú ý (attention)

Transformer [5] thay phép hồi quy bằng cơ chế tự chú ý (self-attention): mỗi vị trí trong chuỗi được tính từ tất cả các
vị trí còn lại. Cách này song song hóa tốt khi huấn luyện và rất mạnh trên các chuỗi dài, nhưng chi phí tính toán tăng
theo bình phương độ dài cửa sổ và mô hình phải lưu toàn bộ cửa sổ quan sát. Ngược lại, RNN và GRU xử lý từng bước với
một trạng thái có kích thước cố định, nên chi phí mỗi khung hình không đổi và không cần lưu lại các khung đã qua.

Bảng 1.x. So sánh ba họ mô hình chuỗi trong bối cảnh suy luận trực tuyến trên thiết bị nhúng.

| Tiêu chí | RNN cơ bản | GRU / LSTM | Transformer (self-attention) |
|---|---|---|---|
| Học phụ thuộc xa | Kém (tiêu biến gradient) [1] | Tốt nhờ cổng [2], [3] | Tốt |
| Bộ nhớ khi suy luận | Một vector trạng thái | Một vector trạng thái (LSTM thêm ô nhớ) | Toàn bộ cửa sổ quan sát |
| Chi phí mỗi bước mới | Cố định | Cố định | Tăng theo độ dài cửa sổ |
| Xử lý từng khung khi luồng hình đang chạy | Tự nhiên | Tự nhiên | Phải tính lại trên cửa sổ trượt |
| Số tham số (cùng kích thước ẩn) | Ít nhất | GRU khoảng 3/4 LSTM | Nhiều nhất |

Với hệ thống chạy trên CPU của máy tính nhúng, phải ra quyết định ở từng khung hình trong khi luồng hình đang chạy,
GRU là lựa chọn cân bằng giữa khả năng ghi nhớ theo thời gian và chi phí tính toán.

## d) Mô hình chuỗi trong phát hiện buồn ngủ

Các nghiên cứu về phát hiện buồn ngủ từ camera đã sớm dùng thông tin theo thời gian. Bộ dữ liệu NTHU-DDD đi kèm một mô
hình phân cấp theo thời gian dựa trên mạng niềm tin sâu [6]. Bộ dữ liệu UTA-RLDD, gồm video tài xế ở các mức tỉnh táo
khác nhau quay trong điều kiện thực tế, được công bố cùng một mô hình chuỗi làm mốc so sánh [7].

Đầu vào của các mô hình này thường là đặc trưng hình học tính từ điểm mốc trên khuôn mặt thay vì ảnh thô. Đặc trưng phổ
biến nhất là tỉ lệ khung mắt (Eye Aspect Ratio, EAR) của Soukupová và Čech [8]. Với sáu điểm mốc $p_1, \dots, p_6$ quanh
một mắt ($p_1$, $p_4$ là hai khóe mắt; $p_2$, $p_3$ ở mí trên; $p_5$, $p_6$ ở mí dưới):

$$\mathrm{EAR} = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2\,\lVert p_1 - p_4 \rVert}$$

EAR gần như không đổi khi mắt mở và giảm nhanh về gần 0 khi mắt nhắm. Tuy nhiên một giá trị EAR đơn lẻ không phân biệt
được cái chớp mắt với giấc ngủ gật; chính các tác giả [8] cũng phân loại chớp mắt trên một cửa sổ nhiều khung hình liên
tiếp. Điều này một lần nữa cho thấy vai trò của mô hình chuỗi.

Trên cơ sở đó, đồ án dùng một mạng GRU nhỏ nhận chuỗi đặc trưng của mắt và đầu theo từng khung hình. Kiến trúc cụ thể,
dữ liệu huấn luyện và cách chuyển đầu ra của mô hình thành cảnh báo được trình bày ở chương thiết kế.

---

# 1.3.4. Học tăng cường và bài toán bandit nhiều lựa chọn

## a) Học tăng cường

Học tăng cường (Reinforcement Learning, RL) nghiên cứu cách một tác tử (agent) học hành động qua tương tác với môi
trường [9]. Tại mỗi bước, tác tử quan sát trạng thái, chọn một hành động, rồi nhận một phần thưởng (reward) là con số
cho biết hành động đó tốt hay xấu. Không có ai chỉ ra hành động đúng; tác tử phải tự rút ra từ phần thưởng nhận được.
Mục tiêu là tìm một chính sách (policy), tức cách chọn hành động, sao cho tổng phần thưởng về lâu dài là lớn nhất.

Bài toán tổng quát được mô tả bằng quá trình quyết định Markov (Markov Decision Process): hành động không chỉ đem lại
phần thưởng mà còn làm thay đổi trạng thái tiếp theo, nên tác tử phải tính đến hệ quả về sau của mỗi lựa chọn [9].

## b) Bài toán bandit nhiều lựa chọn

Bài toán bandit nhiều lựa chọn (multi-armed bandit) là trường hợp đơn giản nhất của học tăng cường: chỉ có một trạng
thái, hành động không làm thay đổi môi trường [9]. Tác tử có $K$ lựa chọn (còn gọi là "cánh tay", arm); mỗi lần chọn
cánh tay $k$, nó nhận một phần thưởng ngẫu nhiên từ một phân phối mà nó không biết trước. Tên gọi xuất phát từ hình ảnh
một người chơi đứng trước nhiều máy đánh bạc, mỗi máy có tỉ lệ thắng riêng.

Khó khăn cốt lõi là cân bằng giữa **khai thác** (exploitation), tức chọn cánh tay đang có vẻ tốt nhất, và **khám phá**
(exploration), tức thử các cánh tay khác để biết thêm về chúng. Chỉ khai thác thì có thể mãi mắc kẹt ở một lựa chọn
kém vì đánh giá ban đầu sai; khám phá quá nhiều thì lãng phí. Chất lượng một chiến lược thường đo bằng độ hối tiếc
(regret): phần thưởng bị mất so với việc luôn chọn cánh tay tốt nhất ngay từ đầu. Lai và Robbins [12] chứng minh độ
hối tiếc tối thiểu có thể đạt được tăng theo logarit của số lượt chơi, và đây là mốc để đánh giá các thuật toán bandit.

## c) Lấy mẫu Thompson

Lấy mẫu Thompson (Thompson sampling) là một trong những cách giải bài toán bandit lâu đời nhất, đề xuất từ năm 1933 [10],
và vẫn được dùng rộng rãi nhờ đơn giản và hiệu quả [11]. Ý tưởng: thay vì giữ một ước lượng cố định cho mỗi cánh tay,
thuật toán giữ một **phân phối niềm tin** (posterior) về chất lượng của nó; mỗi lượt, nó rút một mẫu ngẫu nhiên từ
phân phối của từng cánh tay và chọn cánh tay có mẫu lớn nhất.

Với phần thưởng dạng thành công/thất bại, phân phối niềm tin thường dùng là phân phối Beta. Cánh tay $k$ được mô tả
bởi $\mathrm{Beta}(\alpha_k, \beta_k)$, có kỳ vọng $\alpha_k / (\alpha_k + \beta_k)$:

1. Mỗi lượt, rút $\theta_k \sim \mathrm{Beta}(\alpha_k, \beta_k)$ cho mọi $k$ và chọn $k^{*} = \arg\max_k \theta_k$.
2. Nếu kết quả là thành công, tăng $\alpha_{k^{*}}$ thêm 1; nếu thất bại, tăng $\beta_{k^{*}}$ thêm 1.

Cách này tự cân bằng khám phá và khai thác: cánh tay ít dữ liệu có phân phối rộng nên vẫn có cơ hội được chọn; khi
dữ liệu tích lũy, phân phối thu hẹp và thuật toán dần chọn chủ yếu cánh tay tốt nhất. Giá trị $\alpha_k, \beta_k$ ban
đầu (prior) cho phép đưa hiểu biết sẵn có vào, ví dụ nghiêng về một cánh tay mặc định đã được kiểm chứng.

## d) Vì sao bandit phù hợp với việc cá nhân hóa cảnh báo

Mỗi tài xế có mức chớp mắt, tư thế đầu và thói quen khác nhau, nên một bộ ngưỡng cảnh báo cố định có thể quá nhạy với
người này nhưng quá chậm với người khác. Cá nhân hóa có thể đặt thành bài toán bandit: mỗi "cánh tay" là một bộ tham
số cảnh báo đã được kiểm chứng trước, phần thưởng đến từ phản hồi của tài xế ("cảnh báo đúng" / "báo sai") và từ các
sự kiện nhắm mắt kéo dài. So với học tăng cường đầy đủ, bandit phù hợp hơn vì:

- việc chọn bộ tham số không làm thay đổi trạng thái buồn ngủ của tài xế, nên không cần mô hình chuyển trạng thái;
- phản hồi rất thưa (vài lần mỗi giờ lái), không đủ để học một chính sách phức tạp;
- tập hành động nhỏ và đã được giới hạn trước, nên thuật toán không thể chọn một cấu hình nguy hiểm chưa được kiểm chứng.

Cách đồ án áp dụng lấy mẫu Thompson, gồm các cánh tay, bảng phần thưởng và giới hạn an toàn, được trình bày ở
chương thiết kế (mục 2.1).

---

# 1.4. Kiến trúc hệ thống đề xuất

<!-- Ghi chú cho người duyệt: chưa đọc lại nội dung 1.4 hiện có trên Doc. Đây là bản đề xuất theo hệ thống đã chạy
trên Pi ngày 05/12; đối chiếu và giữ lại phần nào của bản cũ còn đúng. -->

Hệ thống E05_DDD là một thiết bị độc lập đặt trong xe, chạy hoàn toàn ngoại tuyến trên Raspberry Pi 4. Mỗi giây, hệ
thống xử lý 12 khung hình từ camera hồng ngoại hướng vào mặt tài xế và quyết định có cần cảnh báo hay không. Kiến trúc
gồm năm khối nối tiếp và hai khối hỗ trợ:

[Hình 1.x: Kiến trúc tổng quan của E05_DDD: camera → nhận diện khuôn mặt → mô hình GRU → các luật cảnh báo → bộ phân xử
→ đèn LED, còi, ứng dụng web; lớp học tăng cường điều chỉnh luật cảnh báo nhẹ (L1); máy trạng thái bao quanh toàn bộ.]

1. **Thu nhận hình ảnh.** Camera OV5647 (bản quan sát ban đêm, nhìn được ánh sáng hồng ngoại) cùng hai đèn hồng ngoại
   850 nm (đang hoàn thiện phần cấp nguồn, mục 2.2). Ảnh 640×480 được chuyển sang ảnh xám, giống dữ liệu huấn luyện.
2. **Nhận diện khuôn mặt.** Mô hình Face Landmarker của MediaPipe [16], chạy bằng ONNX Runtime, cho 478 điểm mốc 3D,
   52 hệ số biểu cảm (blendshape) và ma trận tư thế đầu. Từ đó hệ thống tính 13 đặc trưng thô của mắt và đầu.
3. **Mô hình GRU.** Ba mô hình GRU nhỏ (gộp trung bình) ước lượng mức buồn ngủ ở từng khung, sau khi trừ mức nền riêng
   của tài xế lấy trong 30 giây hiệu chuẩn đầu chuyến.
4. **Các luật cảnh báo, chạy song song:**
   - L1 – buồn ngủ: trạng thái kéo dài, xét trên cửa sổ 60–120 giây;
   - L2 – ngủ gật ngắn (microsleep): mắt nhắm liên tục từ 2 giây;
   - L3 – ngủ: mắt nhắm liên tục từ 3 giây (từ 6 giây: không phản hồi);
   - giám sát hệ thống: mất mặt quá 10 giây, camera ngừng gửi hình, xử lý chậm.
5. **Bộ phân xử và đầu ra.** Khi nhiều luật cùng kích hoạt, bộ phân xử chọn một lệnh theo thứ tự ưu tiên
   (L3 > L2 > lỗi thiết bị > mất tập trung > L1 > mất mặt > hiệu chuẩn > bình thường), rồi điều khiển đèn LED RGB và còi
   với một nhịp riêng cho mỗi mức. Cảnh báo L2 và L3 không thể tắt tiếng.

Hai khối hỗ trợ:

- **Lớp học tăng cường** chọn một trong bốn bộ tham số đã kiểm chứng cho L1, riêng cho từng tài xế, dựa trên phản hồi
  của họ. Lớp này không có đường nào tác động tới L2, L3 hay các ngưỡng an toàn.
- **Ứng dụng web** chạy ngay trên Pi, tài xế mở bằng điện thoại qua mạng Wi-Fi riêng của thiết bị: xem trạng thái,
  hiệu chuẩn, xem lại chuyến đi và đánh giá từng cảnh báo. Mọi quyết định được ghi vào nhật ký chuyến đi.

Toàn bộ được bao bởi một máy trạng thái (khởi động → tự kiểm tra → hiệu chuẩn → giám sát, cùng các trạng thái suy giảm
và lỗi), để hệ thống luôn báo cho tài xế biết khi nó không giám sát được, thay vì im lặng.

Các mức cảnh báo được thiết kế theo định nghĩa của Euro NCAP (giao thức Driver Engagement 2026 [13]) và quy định
(EU) 2021/1341 [15]: buồn ngủ là một trạng thái kéo dài nhiều phút, còn nhắm mắt 1–2 giây (microsleep) và từ 3 giây
(sleep) là các mức riêng, khẩn cấp hơn. Chi tiết thiết kế ở chương 2.

---

# 1.7. Bộ dữ liệu và chuẩn bị huấn luyện

## 1.7.1. Tổng quan các nguồn dữ liệu

Mô hình được huấn luyện và đánh giá trên bốn bộ dữ liệu công khai, cộng với dữ liệu nhóm tự thu. Mỗi nguồn đóng một
vai trò khác nhau, vì không bộ nào một mình có đủ nhãn từng khung, nhiều người và điều kiện lái xe thật.

[Bảng 1.x. Các nguồn dữ liệu]

| Nguồn | Quy mô | Điều kiện quay | Nhãn | Vai trò |
|---|---|---|---|---|
| NTHU-DDD [6], bản có nhãn từng khung | 4 người, 66.521 khung | Phòng thí nghiệm, ban ngày, diễn lại buồn ngủ | Buồn ngủ / tỉnh, **từng khung** | Dạy và đo phát hiện từng giai đoạn buồn ngủ |
| NTHU-DDD, tập 18 người | 18 người, 356 phiên, 359.156 khung (12 khung/giây) | Như trên, gồm cả ban đêm hồng ngoại | Nhãn chuyển động đầu từng khung; nhãn buồn ngủ theo kịch bản | Thêm người; nhãn yếu theo cả chuỗi |
| SUST-DDD [17] | 2.074 đoạn 10 giây (975 buồn ngủ / 1.099 tỉnh), 19 tài xế | **Xe thật**, điện thoại đặt trong xe | Một nhãn cho mỗi đoạn (3 người bỏ phiếu) | Nguồn duy nhất quay trong xe thật |
| UTA-RLDD [7] | 48 người, 143 video khoảng 10 phút (4 trong 5 phần chia chính thức) | Tại nhà, webcam/điện thoại | Tự đánh giá cho cả video: tỉnh / buồn ngủ | Mức mệt mỏi kéo dài nhiều phút |
| Dữ liệu tự thu | 10 phiên, 9 người | Trong nhà, theo kịch bản | Nhãn theo từng bước kịch bản | Kiểm tra toàn hệ thống; **chưa dùng huấn luyện** |

Dữ liệu tự thu chưa được đưa vào huấn luyện vì hai lý do: số lượng nhỏ, và phạm vi đồng ý của người tham gia chưa bao
gồm việc tải dữ liệu lên máy chủ huấn luyện. Ngoài ra, khi thu, camera đặt cao hơn mắt khiến người tham gia nhìn xuống:
hệ số nhắm mắt `eyeBlink` lúc mắt mở có trung vị 0,43, so với 0,21 trên NTHU-DDD. Từ đó nhóm rút ra yêu cầu lắp đặt:
camera phải nhìn thẳng vào mặt, ngang hoặc thấp hơn tầm mắt.

## 1.7.2. Trích xuất thành dữ liệu CSV theo từng khung

Mọi nguồn đều đi qua cùng một quy trình, để mô hình thấy cùng một loại số liệu lúc huấn luyện và lúc chạy trên Pi:

1. Video được lấy mẫu lại về khoảng **12 khung/giây** và chuyển sang ảnh xám (giống camera hồng ngoại).
2. Mỗi khung chạy qua Face Landmarker [16].
3. Toàn bộ đầu ra thô được ghi vào **một tệp CSV cho mỗi phiên**, mỗi dòng một khung, gồm **1.513 cột**:
   - số thứ tự khung, thời điểm `t_ms`, cờ `face_found`;
   - 478 điểm mốc × 3 tọa độ (`lm000_x` … `lm477_z`);
   - 53 hệ số blendshape (`bs_…`);
   - 16 phần tử ma trận tư thế đầu (`tf_r0c0` … `tf_r3c3`);
   - nhãn (`label`), nguồn nhãn và các cột phụ (độ sáng, thời gian xử lý).
   Mỗi phiên còn có một tệp `.meta.json` đi kèm (người, nguồn, kích thước ảnh gốc).
4. Khi nạp dữ liệu, chương trình tính **13 đặc trưng thô** từ các cột trên:
   - 8 blendshape của mắt: `eyeBlink`, `eyeSquint`, `eyeWide`, `eyeLookDown`, mỗi loại hai mắt;
   - tỉ lệ khung mắt EAR [8] của hai mắt;
   - ba góc đầu (cúi/ngẩng, quay ngang, nghiêng).

   Cùng một đoạn mã tính đặc trưng được dùng cho cả huấn luyện và thiết bị.

Lưu toàn bộ đầu ra thô, thay vì chỉ 13 đặc trưng, cho phép thử đặc trưng mới mà không phải chạy lại mô hình khuôn mặt.
Ví dụ, nhóm đã thử thêm góc mí mắt và tốc độ chớp mắt; cả hai không cải thiện kết quả nên không giữ lại.

[Bảng 1.x. Một số cột của tệp CSV, trích 4 khung liên tiếp của tệp `UTA11_drowsy.csv`]

| frame_idx | t_ms | face_found | bs_eyeBlinkLeft | bs_eyeBlinkRight | bs_eyeLookDownLeft | tf_r0c0 | label |
|---|---|---|---|---|---|---|---|
| 600 | 50376 | 1 | 0.0501 | 0.0980 | 0.1965 | 0.9670 | drowsy |
| 601 | 50457 | 1 | 0.0494 | 0.0871 | 0.2007 | 0.9672 | drowsy |
| 602 | 50523 | 1 | 0.0410 | 0.0931 | 0.1993 | 0.9673 | drowsy |
| 603 | 50585 | 1 | 0.0441 | 0.0908 | 0.1847 | 0.9676 | drowsy |

Ví dụ trên cũng minh họa lý do nhãn theo video không được dùng làm nhãn từng khung: các khung này nằm trong video
"buồn ngủ" nhưng mắt vẫn mở (`eyeBlink` dưới 0,1).

Tổng cộng có 2.600 tệp CSV. Bộ dữ liệu thô của NTHU, SUST và UTA đã được xóa sau khi trích xuất (để giải phóng ổ
đĩa); trích xuất lại (ví dụ khi đổi mô hình khuôn mặt) cần tải lại dữ liệu gốc.

## 1.7.3. Nhãn và cách dùng từng loại nhãn

- **Nhãn từng khung (NTHU-DDD, 4 người):** dùng trực tiếp làm đích cho từng khung. Nhãn của bộ này là *trạng thái* buồn
  ngủ (chớp chậm, mí sụp, gật đầu), không phải "mắt đang nhắm": chỉ 16% khung buồn ngủ có mắt nhắm.
- **Nhãn yếu theo chuỗi (NTHU-DDD 18 người):** ở 4 người có nhãn từng khung, tỉ lệ khung buồn ngủ là 88,5% trong kịch
  bản "buồn ngủ", 71,6% trong "chớp chậm kèm gật đầu" và chỉ 0,5% trong "tỉnh táo". Vì vậy chuỗi "buồn ngủ" được dùng
  như một **túi** (bag) mang nhãn 1, không gán nhãn 1 cho mọi khung; khung gật đầu được gán buồn ngủ, khung quay đầu
  sang bên được gán tỉnh.
- **Nhãn theo đoạn (SUST-DDD):** mỗi đoạn 10 giây là một túi với nhãn bỏ phiếu của đoạn.
- **Nhãn theo video (UTA-RLDD):** không bao giờ dùng làm nhãn từng khung (phần lớn khung trong video "buồn ngủ" trông
  vẫn tỉnh); chỉ dùng cho nhánh "mệt mỏi" của mô hình, xét trên cửa sổ 60 giây.
- **Mức nền riêng:** đặc trưng của mắt và góc đầu được trừ đi mức nền của chính người đó, lấy từ đoạn tỉnh táo đầu tiên
  (khoảng 30 giây), giống cách thiết bị hiệu chuẩn đầu mỗi chuyến. Với SUST, mức nền lấy theo từng lần đặt điện thoại vì
  cùng một người có thể quay ở nhiều vị trí.

## 1.7.4. Chia dữ liệu theo người và quy trình huấn luyện

- **Đơn vị chia là con người**, không phải khung hình: mọi khung của một người nằm trọn trong cùng một phần. Chia ngẫu
  nhiên theo khung sẽ cho kết quả đẹp giả tạo, vì các khung liền nhau của cùng một người gần như giống hệt nhau.
- Đánh giá bằng **6 phần chia ngoài theo người** (mỗi người có nhãn từng khung của NTHU nằm ở một phần riêng); bên trong
  mỗi phần, **3 phần chia trong** dùng để chọn số vòng huấn luyện, nhiệt độ hiệu chỉnh và ngưỡng. Một tài xế SUST
  (SUST16, không có đoạn tỉnh táo nào để lấy mức nền) chỉ dùng để kiểm tra.
- Danh tính tài xế trong SUST không có sẵn; nhóm gán lại 19 người bằng cách xem ảnh khuôn mặt từng đoạn, khớp với số
  lượng người (3 nữ, 16 nam) mà bộ dữ liệu công bố.
- Huấn luyện chạy trên Kaggle (GPU T4), không chạy trên máy cá nhân: mỗi cấu hình 3 lần với 3 hạt giống ngẫu nhiên, mỗi
  lần 10–16 phút; mô hình cuối cùng khoảng 3 phút mỗi hạt giống.

---

# 2.1. Phần mềm

## 2.1.1. Tổ chức mã nguồn

Mã nguồn chia làm hai phần, ranh giới giữa hai phần cũng là ranh giới triển khai:

- **`wakeguard/`**: phần chạy trên thiết bị, là mã duy nhất được chép lên Raspberry Pi. Chỉ dùng numpy, ONNX Runtime,
  OpenCV và Flask. Phần này **không được phép** dùng PyTorch, pandas hay thư viện MediaPipe gốc; một bài kiểm thử tự
  động chặn mọi lần nhập sai.
- **`lab/`**: phần chạy trên máy phát triển: trích xuất dữ liệu, huấn luyện, đánh giá, công cụ thu dữ liệu.

Mô hình được huấn luyện bằng PyTorch rồi xuất sang định dạng ONNX; thiết bị chỉ chạy tệp ONNX bằng ONNX Runtime trên CPU.
Nhờ vậy thiết bị không cần cài thư viện học sâu nặng, và hành vi trên Pi giống hệt hành vi đã đo trên máy phát triển.

[Bảng 2.x. Các mô-đun chính của phần chạy trên thiết bị]

| Mô-đun | Vai trò |
|---|---|
| `vision/` | Đọc camera, chạy mô hình khuôn mặt, tính đặc trưng |
| `model/` | Ba mô hình GRU, độ lệch riêng của tài xế, làm mượt |
| `rules/` | Luật nhắm mắt, L1, L2/L3, mất tập trung, giám sát thiết bị, bộ phân xử |
| `state_machine.py` | Máy trạng thái của hệ thống |
| `learning/` | Lớp học tăng cường (lấy mẫu Thompson) |
| `io/` | Đèn LED, còi, nhịp còi |
| `events/` | Nhật ký chuyến đi |
| `web/` | Ứng dụng web cho điện thoại |
| `app.py` | Vòng lặp chính 12 khung/giây, nối các mô-đun trên |

## 2.1.2. Luồng xử lý mỗi khung hình

Vòng lặp chính xử lý **12 khung mỗi giây**, tức mỗi khung có tối đa 83 ms. Con số 12 khung/giây được chọn vì đó là
tốc độ mà mô hình GRU được huấn luyện, và mọi luật cảnh báo đều tính theo giây.

[Hình 2.x: Luồng xử lý một khung hình, từ camera tới đèn/còi.]

1. **Đọc camera.** Tiến trình `rpicam-vid` của hệ điều hành gửi ảnh 640×480 liên tục; một luồng đọc chỉ giữ ảnh mới
   nhất, để vòng lặp không bao giờ xử lý ảnh cũ. Ảnh được chuyển sang ảnh xám.
2. **Mô hình khuôn mặt** (ONNX Runtime) gồm ba mô hình chạy nối tiếp:
   - **bộ dò khuôn mặt** BlazeFace, trên ảnh thu nhỏ 128×128;
   - **mô hình 478 điểm mốc**, trên vùng mặt 256×256;
   - **mô hình blendshape**.
   Vùng mặt của khung trước được dùng lại cho khung sau, nên bộ dò gần như không phải chạy khi tài xế ngồi yên.
3. **Đặc trưng.** Từ 13 đặc trưng thô, trừ đi mức nền của tài xế, cộng thêm tốc độ cúi/ngẩng đầu và cờ "có thấy mặt",
   được **15 đầu vào** cho mô hình. Khi mất mặt, mọi đầu vào bằng 0 và cờ bằng 0, mô hình vẫn chạy tiếp.
4. **Mô hình GRU** cho mức buồn ngủ đã làm mượt (mục 2.1.3, 2.1.4).
5. **Các luật cảnh báo** chạy song song (mục 2.1.5).
6. **Bộ phân xử** chọn một lệnh duy nhất, rồi lệnh đó điều khiển đèn LED và còi.
7. Kết quả được đẩy tới ứng dụng web và ghi vào nhật ký chuyến đi.

## 2.1.3. Mô hình GRU của đồ án

[Hình 2.x: Kiến trúc mô hình: 15 đầu vào → Linear 15→32 + GELU → GRU 48 → hai nhánh đầu ra.]

**Kiến trúc.** Mỗi khung, vector 15 đầu vào được chuẩn hóa (trung bình và độ lệch chuẩn tính trên người huấn luyện,
lưu ngay trong mô hình). Sau đó vector đi qua:
- một lớp tuyến tính 15→32 với hàm kích hoạt GELU;
- một lớp **GRU 48 đơn vị** (mục 1.3.3).

Từ trạng thái ẩn của GRU tách ra **hai nhánh đầu ra**:
- **nhánh giai đoạn buồn ngủ** (episode): "tài xế có đang ở trong một giai đoạn buồn ngủ không", phản ứng trong vài
  giây, huấn luyện bằng nhãn từng khung và nhãn túi;
- **nhánh mệt mỏi** (fatigue): "đoạn này có thuộc video buồn ngủ không", thay đổi theo phút, huấn luyện bằng nhãn
  theo video của UTA-RLDD, lấy trung bình logit trên cửa sổ 60 giây.

Hai nhánh tách riêng vì nếu dùng chung một nhánh cho cả hai loại nhãn, mô hình sẽ bị kéo về phía "video buồn ngủ thì
khung nào cũng buồn ngủ" và báo động liên tục. Tổng số tham số là **12.418**. Thiết bị chỉ dùng nhánh giai đoạn buồn ngủ.

**Không dùng cơ chế chú ý (attention).** Mô hình cần chạy từng bước một trên CPU của Pi, mỗi khung một lần gọi, với
trạng thái có kích thước cố định (mục 1.3.3). Nhóm chưa thử nghiệm biến thể có attention, nên báo cáo không đưa ra so
sánh độ chính xác với kiến trúc đó.

**Hàm mất mát.**
- Khung có nhãn riêng dùng entropy chéo nhị phân (binary cross-entropy).
- Chuỗi chỉ có nhãn chung được xử lý như một túi: so nhãn của túi với **trung bình 50% logit cao nhất** trong túi.
  Dùng 50% cao nhất, không dùng mọi khung, vì 12–28% khung của một chuỗi "buồn ngủ" thực ra là lúc tỉnh; ép mọi khung
  thành buồn ngủ sẽ dạy mô hình rằng một cái chớp mắt bình thường cũng là buồn ngủ.

**Lựa chọn dữ liệu huấn luyện.** Bốn cấu hình được so sánh, mỗi cấu hình 3 hạt giống:
- A: chỉ NTHU có nhãn từng khung;
- B: A + NTHU 18 người;
- C: B + SUST;
- D: C nhưng bỏ nhánh mệt mỏi.

Cấu hình **C** được chọn vì độ nhạy tốt nhất ở mọi mức giới hạn báo sai từ 4 lần/giờ trở lên, và là cấu hình duy nhất
có dữ liệu xe thật (kết quả ở chương 3).

**Mô hình cuối cùng.**
- 3 mô hình cấu hình C (3 hạt giống) huấn luyện trên mọi người trừ SUST16 (giữ lại để kiểm tra).
- Mỗi mô hình có ngưỡng riêng: 2,60 / 3,06 / 2,82 logit.
- Mỗi mô hình được xuất thành một tệp ONNX **53 kB**, nhận $(x_t, h_{t-1})$ và trả về $(p_t, h_t)$, để thiết bị gọi
  đúng một lần mỗi khung.
- Đầu ra ONNX khớp với PyTorch tới sai số 3,6·10⁻⁶.

## 2.1.4. Từ đầu ra mô hình đến quyết định từng khung

Đầu ra thô của mô hình không dùng trực tiếp được, vì mức nền thay đổi theo từng người: ở lần huấn luyện đầu, một ngưỡng
chung khiến hai người không bao giờ vượt ngưỡng, còn một người vượt ngưỡng 66% thời gian lúc tỉnh. Quyết định từng khung
vì vậy đi qua bốn bước:

[Hình 2.x: Chuỗi xử lý từ logit của mô hình tới quyết định "buồn ngủ" của từng khung.]

1. **Độ lệch riêng của tài xế:** trong 30 giây hiệu chuẩn đầu chuyến (tài xế tỉnh táo), lấy **trung vị logit** của mỗi
   mô hình làm độ lệch $o$.
2. **Chuẩn hóa:** $z = \text{logit} - o - \tau$, với $\tau$ là ngưỡng riêng của mô hình; lấy trung bình $z$ của 3 mô hình.
3. **Làm mượt** bằng trung bình trượt hàm mũ (EMA) với hệ số $\alpha = 0{,}12$ (khoảng 0,7 giây ở 12 khung/giây).
4. **Quyết định:** khung được coi là buồn ngủ khi giá trị đã làm mượt vượt $\delta = 2{,}0$.

Hai tham số $\alpha$ và $\delta$ được chọn bằng tìm kiếm trên dữ liệu ngoài phần huấn luyện, với mục tiêu độ nhạy lớn
nhất trong giới hạn khoảng 6 lần báo sai mỗi giờ (chương 3). Hiệu chuẩn phải được làm khi tài xế tỉnh táo: kiểm tra
trên NTHU, hiệu chuẩn trên đoạn tỉnh táo cho 95% chuỗi buồn ngủ đạt mức cảnh báo, còn hiệu chuẩn ngay trên đoạn buồn
ngủ chỉ cho 34%.

## 2.1.5. Các tầng luật cảnh báo

Thiết kế cảnh báo theo định nghĩa của Euro NCAP [13], [14] và quy định (EU) 2021/1341 [15]:
- buồn ngủ là một **trạng thái kéo dài** (mức KSS từ 8 trở lên, hoặc tương đương);
- nhắm mắt ngắn (microsleep) và ngủ là **các mức riêng, khẩn cấp hơn**;
- độ nhạy phát hiện không được để người dùng tự chỉnh.

Một phương án trước đó (một "bể điểm" chung cho mọi tín hiệu) bị loại sau khi đo: nó báo sai khoảng 5,7 lần/giờ,
gấp 11 lần giá trị tham khảo cho cảnh báo buồn ngủ.

[Bảng 2.x. Các tầng cảnh báo]

| Tầng | Điều kiện kích hoạt | Đèn và còi | Tắt tiếng |
|---|---|---|---|
| **L1 – buồn ngủ** | Trong cửa sổ 120 giây, ít nhất 30% số khung có mặt được đánh giá buồn ngủ; cửa sổ phải có mặt ít nhất một nửa thời gian; sau đó nghỉ 5 phút | Vàng; 3 tiếng bíp ngắn một lần; thông báo "nghỉ ngơi" giữ trên màn hình | Được (chỉ tắt tiếng bíp) |
| **L2 – ngủ gật ngắn** | Mắt nhắm liên tục từ 2,0 giây | Đỏ; bíp nhanh lặp lại tới khi mắt mở 1 giây | **Không** |
| **L3 – ngủ** | Mắt nhắm liên tục từ 3,0 giây (từ 6 giây: thêm thông báo "không phản hồi") | Đỏ; kêu liên tục tới khi mắt mở 2 giây | **Không** |
| Mất tập trung | Quay đầu quá 25° ngang hoặc cúi quá 20° so với tư thế hiệu chuẩn, cộng dồn 3 giây | Chỉ ghi nhật ký, chưa phát cảnh báo (xem chương 3) | Không |
| Mất mặt | Không thấy mặt quá 10 giây | Xanh dương; một tiếng bíp, tối đa 5 phút một lần | Không áp dụng |
| Lỗi thiết bị | Camera không gửi hình trong 2 giây | Trắng; thông báo "không giám sát được" | Không áp dụng |

**Định nghĩa "mắt nhắm"**, dùng chung cho L2 và L3: cả hai `eyeBlink` cao hơn mức nền của tài xế ít nhất 0,3 **và**
cả hai EAR thấp hơn 0,7 lần EAR nền. Ngưỡng tính tương đối theo từng người, không dùng giá trị tuyệt đối, vì giá trị
`eyeBlink` tuyệt đối phụ thuộc vị trí camera (mục 1.7.1).

**Các điểm an toàn:**
- L2 và L3 chạy ngay từ khung đầu tiên, kể cả trong lúc hiệu chuẩn, với mức nền trung bình của dân số cho tới khi hiệu
  chuẩn xong.
- Mọi ngưỡng tính theo giây, không theo số khung, nên Pi có chậm đi thì hành vi vẫn giữ nguyên.
- Khi nhiều tầng cùng kích hoạt, bộ phân xử chọn theo thứ tự ưu tiên: L3 > L2 > lỗi thiết bị > mất tập trung > L1 >
  mất mặt > hiệu chuẩn > bình thường.

**Còi chủ động và nhịp còi.** Còi chỉ bật hoặc tắt được, không đổi được cao độ hay âm lượng, nên mỗi mức được phân biệt
bằng một nhịp riêng (7 nhịp):
- 3 tiếng bíp ngắn cho L1;
- một tiếng bíp cho thông báo;
- một tiếng dài 1 giây cho lỗi thiết bị;
- một tiếng rất ngắn khi tự kiểm tra lúc khởi động;
- hai tiếng rồi nghỉ, lặp lại, cho mất tập trung;
- bíp nhanh lặp lại cho L2;
- kêu liên tục cho L3.

## 2.1.6. Máy trạng thái và hiệu chuẩn

[Hình 2.x: Máy trạng thái: khởi động → tự kiểm tra → hiệu chuẩn → giám sát ↔ suy giảm; lỗi.]

- **Tự kiểm tra:** mô hình đã nạp, camera gửi được khung đầu tiên trong 3 giây, đèn chạy qua các màu và còi bíp một
  tiếng để người dùng nghe thấy.
- **Hiệu chuẩn (30 giây):** tài xế nhìn thẳng và tỉnh táo; thiết bị lấy mức nền của mắt, tư thế đầu và độ lệch của mô
  hình. Nếu thấy mặt dưới 50% thời gian, hiệu chuẩn tự bắt đầu lại.
- **Giám sát:** mọi tầng luật hoạt động.
- **Suy giảm:** không thấy mặt quá lâu, hoặc xử lý chậm dưới 8 khung/giây; hệ thống luôn báo cho tài xế, không im lặng.
- **Lỗi:** camera ngừng gửi hình.

Một chuyến đi bắt đầu khi hiệu chuẩn xong. Chuyến đi kết thúc khi tài xế bấm "Kết thúc chuyến", khi đổi tài xế, hoặc
khi tắt thiết bị.

## 2.1.7. Lớp học tăng cường trong sản phẩm

Lớp học tăng cường áp dụng lấy mẫu Thompson (mục 1.3.4) để chọn **bộ tham số của L1** cho từng tài xế.

[Bảng 2.x. Bốn bộ tham số (cánh tay) của L1, đo trên dữ liệu ngoài phần huấn luyện]

| Cánh tay | Cửa sổ, ngưỡng δ, tỉ lệ khung | Báo sai / giờ | Tỉ lệ chuỗi buồn ngủ NTHU đạt cảnh báo | Tỉ lệ video buồn ngủ UTA đạt cảnh báo |
|---|---|---|---|---|
| A1 | 60 s; 2,0; 20% | 0,89 | 0,72 | 0,23 |
| **A2 (mặc định)** | 120 s; 2,0; 30% | 0,49 | 0,60 | 0,21 |
| A3 | 60 s; 3,0; 10% | 0,41 | 0,58 | 0,17 |
| A4 | 120 s; 3,0; 30% | 0,08 | 0,40 | 0,15 |

**Cách hoạt động:**
- **Tính toán:** cả bốn cánh tay chạy trên mọi khung, nhưng chỉ cánh tay được chọn mới phát cảnh báo. Nhờ vậy mỗi phản
  hồi cho biết cùng lúc cánh tay nào "đã báo" và cánh tay nào "im lặng".
- **Chọn:** đầu mỗi chuyến, rút một mẫu từ phân phối Beta của mỗi cánh tay và chọn cánh tay có mẫu lớn nhất.
- **Trạng thái niềm tin ban đầu:** A2 là Beta(7, 3), ba cánh tay còn lại là Beta(5, 5). Khi chưa có phản hồi nào, A2
  được chọn khoảng 67% số chuyến.
- **Lưu trữ:** phân phối của mỗi tài xế nằm trong hồ sơ của người đó; phân phối được cập nhật và lưu sau mỗi phản hồi.

[Bảng 2.x. Phần thưởng cho từng cánh tay. "Đã báo" nghĩa là cánh tay có cảnh báo trong khoảng ±300 giây quanh sự kiện.]

| Tín hiệu | Cánh tay đã báo | Cánh tay im lặng |
|---|---|---|
| Tài xế đánh giá một cảnh báo L1 là "đúng" | +1 | 0 |
| Tài xế đánh giá một cảnh báo L1 là "sai" | −1 | +1 |
| Có cảnh báo L2/L3 (nhắm mắt thật, không cần bấm nút) | +1 | −1 |

Bảng phần thưởng này là **tạm thời**: chưa được khớp với dữ liệu, và khác bảng dùng trong mô phỏng (chương 3).

**Giới hạn an toàn:**
- Lớp học chỉ trả về **tên** một trong bốn cánh tay đã được đo trước, nằm trong khoảng cho phép:
  - cửa sổ 60–120 giây;
  - $\delta$ 2,0–3,0;
  - tỉ lệ khung 10–50%.
- Lớp học không có đường nào tác động tới L2, L3, định nghĩa "mắt nhắm", bộ phân xử hay quy tắc tắt tiếng. Có bài kiểm
  thử khẳng định L2 vẫn kích hoạt ở 2,0 giây và L3 ở 3,0 giây với từng cánh tay.
- Nếu một lần cập nhật bị lỗi, lỗi được ghi lại và việc giám sát vẫn chạy tiếp.

## 2.1.8. Ứng dụng web và nhật ký chuyến đi

**Ứng dụng web** chạy ngay trên Pi (Flask). Tài xế mở bằng trình duyệt điện thoại qua Wi-Fi riêng có mật khẩu của
thiết bị; không cần Internet và không có thư viện ngoài.

- **Các màn hình:**
  - trang chủ: trạng thái hiện tại, mức buồn ngủ trong 10 phút, các nút thao tác;
  - lịch sử chuyến đi và chi tiết từng chuyến, nơi tài xế đánh giá từng cảnh báo là "đúng" hay "sai";
  - hồ sơ tài xế;
  - hiệu chuẩn;
  - cài đặt;
  - kiểm tra thiết bị.
- **Cập nhật trực tiếp:** trạng thái được đẩy tới điện thoại liên tục bằng Server-Sent Events.
- **Thiết kế cho điện thoại trước**, có giao diện tối tự động từ 18:00 đến 06:00.
- **Màu có nghĩa:** chỉ dùng xanh dương (bình thường), vàng hổ phách (cảnh báo nhẹ) và đỏ (nguy hiểm).

**Hình camera.**
- Màn hiệu chuẩn hiện hình camera (ảnh xám như mô hình nhìn thấy, kèm khung mặt và điểm mắt) để chỉnh góc camera; có
  nút ẩn hình.
- Trang chủ chỉ hiện hình khi người dùng bật tùy chọn "Xem camera", mặc định tắt.
- Hình chỉ nằm trong bộ nhớ, không bao giờ ghi ra đĩa hay vào nhật ký, và chỉ được tạo khi có điện thoại đang xem.

**Một luồng duy nhất ghi trạng thái.** Mọi thao tác từ điện thoại (tắt tiếng, hiệu chuẩn lại, đổi tài xế, đánh giá
cảnh báo) chỉ được **xếp hàng**; vòng lặp camera là nơi duy nhất thực hiện chúng và ghi nhật ký. Cách này tránh xung
đột giữa các luồng mà không cần khóa phức tạp.

**Nhật ký chuyến đi.**
- Mỗi chuyến là một tệp JSONL, mỗi dòng là một sự kiện: chuyển trạng thái, cảnh báo, lệnh đèn/còi, thao tác của tài
  xế, lựa chọn và cập nhật của lớp học tăng cường, tổng kết cuối chuyến.
- Nhật ký **chỉ ghi quyết định**, không ghi ảnh hay điểm mốc khuôn mặt.
- Mỗi sự kiện được ghi ngay xuống đĩa, nên mất điện chỉ mất tối đa dòng đang ghi.

## 2.1.9. Đảm bảo an toàn của phần mềm

Vì đây là phần mềm liên quan đến an toàn, nhóm áp dụng các biện pháp sau:

- **Tệp an toàn được khóa:** các tệp chứa luật L2/L3, bộ phân xử, nhịp còi, máy trạng thái, cùng các tham số an toàn,
  được lưu mã băm (SHA-256). Mọi thay đổi làm bài kiểm thử thất bại cho tới khi người duyệt xác nhận.
- **Kiểm thử hồi quy toàn bộ hệ thống:** đầu vào khuôn mặt của các video ghi sẵn được "đóng băng"; mọi thay đổi mã
  phải cho ra đúng các cảnh báo như bản đã duyệt. Bài kiểm thử chạy tự động trước mỗi lần lưu mã (146 bài kiểm thử tại
  thời điểm viết).
- **Chịu lỗi:** những tình huống sau không được làm dừng việc giám sát:
  - một thao tác lỗi gửi từ điện thoại;
  - tệp hồ sơ hỏng do mất điện;
  - lỗi ghi nhật ký;
  - lỗi tạo hình camera.
  Khi tắt chương trình, còi luôn được tắt trước tiên. Các trường hợp này được phát hiện qua rà soát mã ngày 05/12/2026
  và đã có bài kiểm thử riêng (chương 3).

---

# 2.2. Phần cứng: các điểm cần bổ sung hoặc sửa

<!-- Ghi chú cho người duyệt: mục 2.2 do thành viên khác viết. Đây KHÔNG phải bản thay thế, chỉ là các điểm đã thay
đổi khi lắp và chạy thật trên Pi ngày 05/12/2026; chèn vào đúng tiểu mục (gợi ý ở mỗi đoạn). -->

## Gợi ý chèn vào 2.2.5 "Đấu nối Raspberry Pi 4 với các thiết bị"

[Bảng 2.x. Chân GPIO đã dùng (đánh số BCM / số chân vật lý)]

| Thiết bị | GPIO (BCM) | Chân vật lý | Ghi chú |
|---|---|---|---|
| LED đỏ | 17 | 11 | LED RGB chung cực dương, chân chung nối 3,3 V (chân 1); mức thấp = sáng |
| LED xanh lá | 27 | 13 | như trên |
| LED xanh dương | 22 | 15 | như trên |
| Còi (qua MOSFET MKE-M06) | 23 | 16 | mức cao = kêu |
| Nguồn cho mạch MOSFET | 5 V | 2 | |
| Mát | GND | 6, 9 | chân 9 dùng cho chân I/O của mạch còi |

**Còi được điều khiển qua MOSFET.**
- *Vấn đề:* mạch còi 3 chân ban đầu kêu khi chân điều khiển ở mức thấp. Mỗi khi không có chương trình nào giữ chân
  GPIO23 (lúc Pi khởi động, khi chương trình dừng, khi Pi đã tắt), còi tự kêu.
- *Cách sửa:* cấp và ngắt nguồn của cả mạch còi qua mô-đun MOSFET kênh N **MKE-M06** (AO4406, nhận mức logic 3,3 V,
  chân SIG ở mức cao thì tải được cấp điện).
  - Chân I/O của mạch còi nối cố định xuống mát, nên mạch còi kêu bất cứ khi nào có nguồn.
  - MOSFET quyết định có cấp nguồn hay không.
- *Kết quả kiểm tra trên Pi:* chân GPIO23 bỏ trống (giống lúc Pi tắt) thì còi im; mức thấp thì còi im; mức cao thì còi
  kêu.
- *Đánh đổi:* nếu Pi treo hoặc mất điện thì còi im thay vì kêu loạn. Phát hiện chương trình bị treo là việc của cơ chế
  giám sát (watchdog), xem phần kiến nghị.

[Hình 2.x: Sơ đồ đấu nối Pi → MKE-M06 → mạch còi.]

## Gợi ý chèn vào 2.2.3 "Cụm camera, đèn IR và cảnh báo"

- **Camera OV5647**, bản quan sát ban đêm, ống kính 3,6 mm, góc nhìn 67°. Với hệ điều hành Raspberry Pi OS Lite 64 bit
  (Debian 13, cài lại tháng 12/2026), camera được tự nhận, không cần khai báo thêm trong `config.txt`.
- Camera không có kính lọc hồng ngoại, nên ảnh ban ngày ngả màu hồng. Hệ thống dùng ảnh xám nên màu không ảnh hưởng.
- Ống kính phải **chỉnh nét bằng tay** sau khi lắp. Khi bàn giao, ảnh rất mờ (độ nét đo bằng phương sai Laplacian:
  khoảng 9); sau khi chỉnh lên khoảng 47 thì mô hình nhận mặt ổn định. Màn hiệu chuẩn của ứng dụng hiện hình camera để
  làm việc này.

## Gợi ý sửa 2.2.6 "Đấu nối ESP32–MOSFET với hai đèn IR"

- Mỗi đèn hồng ngoại gồm một LED 3 W bước sóng 850 nm, một quang trở (đèn chỉ sáng khi trời tối) và một biến trở chỉnh
  ngưỡng; hai lỗ vít để cấp nguồn. Board đèn không ghi điện áp; theo tài liệu hãng, đèn lấy nguồn 3,3 V từ board camera.
- **Không được cấp nguồn đèn từ board camera.** Đã thử: camera mất kết nối (lỗi đọc I²C), Pi báo sụt áp
  (`get_throttled = 0x50000`), rồi không khởi động được. Hai đèn × 3 W ở 3,3 V là khoảng 1,8 A, vượt khả năng của đường
  3,3 V trên Pi.
- Phương án đã chọn: lấy nguồn 5 V của bộ nguồn chính hãng (5,1 V – 3 A), qua một mô-đun MOSFET riêng, qua mạch hạ áp
  5 V → 3,3 V loại từ 3 A trở lên, rồi tới hai đèn.
  - Nguồn thử nghiệm đo được: Pi chạy ứng dụng đầy đủ 2 phút, có mặt người, không sụt áp lần nào.
  - Ước tính tổng dòng khi có đèn: 2,3–2,7 A, sát giới hạn 3 A, nên phải thử từng đèn một, vừa thử vừa theo dõi cờ sụt áp.
- **Trạng thái:** chưa lắp, đang chờ mạch hạ áp. Nên ghi mục này là thiết kế, chưa kiểm thử.

## Bộ nguồn

Bộ nguồn USB-C chính hãng KSA-15E-051300HE (5,1 V – 3,0 A). Cấp nguồn từ cổng USB-C của máy tính xách tay đủ cho riêng
Pi, nhưng không nên dùng khi có thêm đèn hồng ngoại.

---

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

---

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

---

# TÀI LIỆU THAM KHẢO (đánh số tạm, dùng chung cho toàn bản thảo)

<!-- Kiểm ngày 05/12/2026: [1]-[3], [6], [7], [10]-[12] qua Crossref (DOI); [4], [5] trên arXiv; [8] trên trang kỷ yếu
CVWW 2016; [9] trên trang MIT Press; [13] trên trang Euro NCAP; [16] trên trang Google AI Edge.
[14], [15] lấy từ tài liệu thiết kế của nhóm (scoring-water-tank.md), CHƯA kiểm lại bản gốc.
[17] CHƯA có thông tin bài báo gốc của SUST-DDD: cần bổ sung. -->

[1] Y. Bengio, P. Simard, P. Frasconi, "Learning long-term dependencies with gradient descent is difficult," *IEEE
Transactions on Neural Networks*, vol. 5, no. 2, pp. 157–166, 1994. doi:10.1109/72.279181

[2] S. Hochreiter, J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
doi:10.1162/neco.1997.9.8.1735

[3] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio, "Learning Phrase
Representations using RNN Encoder–Decoder for Statistical Machine Translation," in *Proc. EMNLP 2014*, pp. 1724–1734.
doi:10.3115/v1/D14-1179

[4] J. Chung, C. Gulcehre, K. Cho, Y. Bengio, "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence
Modeling," arXiv:1412.3555, 2014.

[5] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, "Attention Is All
You Need," in *Advances in Neural Information Processing Systems 30*, 2017. arXiv:1706.03762

[6] C.-H. Weng, Y.-H. Lai, S.-H. Lai, "Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network," in
*Computer Vision – ACCV 2016 Workshops*, LNCS, Springer, 2017, pp. 117–133. doi:10.1007/978-3-319-54526-4_9

[7] R. Ghoddoosian, M. Galib, V. Athitsos, "A Realistic Dataset and Baseline Temporal Model for Early Drowsiness
Detection," in *Proc. IEEE/CVF CVPR Workshops*, 2019, pp. 178–187. doi:10.1109/CVPRW.2019.00027

[8] T. Soukupová, J. Čech, "Real-Time Eye Blink Detection using Facial Landmarks," in *Proc. 21st Computer Vision Winter
Workshop (CVWW)*, Rimske Toplice, Slovenia, 2016.

[9] R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA: MIT Press, 2018.
ISBN 978-0-262-03924-6.

[10] W. R. Thompson, "On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two
Samples," *Biometrika*, vol. 25, no. 3–4, pp. 285–294, 1933. doi:10.1093/biomet/25.3-4.285

[11] D. J. Russo, B. Van Roy, A. Kazerouni, I. Osband, Z. Wen, "A Tutorial on Thompson Sampling," *Foundations and
Trends in Machine Learning*, vol. 11, no. 1, pp. 1–96, 2018. doi:10.1561/2200000070

[12] T. L. Lai, H. Robbins, "Asymptotically efficient adaptive allocation rules," *Advances in Applied Mathematics*,
vol. 6, no. 1, pp. 4–22, 1985. doi:10.1016/0196-8858(85)90002-8

[13] Euro NCAP, *Safe Driving – Driver Engagement*, Protocol, Version 1.1, October 2025 (implementation January 2026).

[14] Euro NCAP, *Technical Bulletin SD-201*, Version 1.1, October 2025. **[cần kiểm lại tên và phiên bản theo bản gốc]**

[15] European Commission, Commission Delegated Regulation (EU) 2021/1341 (driver drowsiness and attention warning
systems). **[cần kiểm lại tên đầy đủ theo bản gốc]**

[16] Google AI Edge, "Face Landmarker," MediaPipe Solutions documentation,
https://developers.google.com/mediapipe/solutions/vision/face_landmarker (truy cập 05/12/2026).

[17] **[CẦN BỔ SUNG: bài báo gốc của bộ dữ liệu SUST-DDD]**

---
