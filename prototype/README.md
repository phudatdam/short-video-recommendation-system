# Prototype gợi ý video ngắn

Giao diện web cho hệ gợi ý hai pha: **P(mở video)** và **độ sâu xem sau khi mở**; điểm xếp hạng là
`p_click × (0,2 + 0,8 × ŝ)`. Người chấm có thể vào với vai **người dùng đã có lịch sử** (lấy từ dữ liệu thật) hoặc
**người dùng mới hoàn toàn**. Mọi lượt mở/xem được ghi log theo định dạng dữ liệu gốc và cập nhật hồ sơ ngay lập tức.

## Chuẩn bị
Cần các file sau (do `scripts/prepare_data.py`, `scripts/download.py`, `scripts/train.py` tạo), mặc định trong `../tsinghua_dataset/`:

| Cần | Mặc định |
|---|---|
| Bảng sạch (interactions, videos, users, video_tags, categories, `wt_transform.pkl`) | `processed/` |
| Mô hình hai pha (`train.py`) | `processed/b1/models.pkl` |
| Danh mục video đã xác minh | `processed/prototype_catalog_verified.csv` |
| File video | `mp4_sample/<raw_video_id>.mp4` |
| (tuỳ chọn) tiêu đề tiếng Việt: CSV hai cột `pid,title_vi` (ô trống thì dùng tiêu đề gốc) | `processed/catalog_titles_vi.csv` |
| (tuỳ chọn) tên category tiếng Việt | `root_category_names_vi_todo.csv` (cột `category_name_vi`) |

```bash
python tools/check_consistency.py --processed ../tsinghua_dataset/processed   # nên in PASS
python app.py                                   # mở http://127.0.0.1:5000
```
Mặc định ứng dụng dùng `../tsinghua_dataset`; nếu dữ liệu ở nơi khác, đặt biến môi trường `DATA_FOLDER` trước khi chạy.
Có thể chỉ đường dẫn từng phần: `python app.py --processed ... --models ... --catalog ... --mp4 ... --port 5000`.
Khởi động mất khoảng một đến vài phút do dựng bảng thống kê từ 1 triệu tương tác.

## Luồng sử dụng
1. **Người dùng cũ:** chọn nhân vật mẫu (nhiều/vừa/ít lịch sử) hoặc nhập `user_id`. Hồ sơ lấy từ log thật.
2. **Người dùng mới:** không cần nhập gì, bấm “Bắt đầu ngay” để vào với hồ sơ trống. Nếu muốn, có thể chọn vài nhóm nội dung, giới tính, nhóm tuổi (đều tuỳ chọn). Nhóm đã chọn được xem như vài lượt mở giả, chỉ ảnh hưởng hồ sơ người dùng và được cộng nhẹ điểm, giảm dần khi có lượt xem thật.
3. Lưới 12 video: rê chuột để xem trước (tối đa 7 giây), bấm để mở. Cửa sổ xem ghi thời gian xem thật; thích/lưu/theo dõi/không thích.
4. Đóng cửa sổ hoặc làm mới: toàn bộ lượt hiển thị (kể cả không mở, kèm thời gian dừng ở thẻ) được ghi về `logs/events.csv`.
5. Hồ sơ bên phải và gợi ý lần sau cập nhật ngay. Mỗi thẻ có lý do gợi ý ("Bạn hay mở video thuộc nhóm …", "Bạn từng xem tác giả này", "Nhiều người xem video này lâu", "Khám phá: video ít được hiển thị").
6. Công tắc **Chế độ gợi ý** so sánh mô hình hai pha với "Phổ biến" và "Ngẫu nhiên"; chế độ được ghi vào log để phân tích.

## Học liên tục
- **Cập nhật thống kê tức thời:** mỗi lượt log cập nhật thống kê video, tác giả, category, tag và hồ sơ người dùng (`recsys_features.OnlineSource`); lần xếp hạng kế tiếp dùng ngay.
- **Huấn luyện lại định kỳ:** `python tools/retrain.py --processed ... --logs logs --out logs/models_retrained.pkl`, rồi
  `POST /api/admin/reload` với `{"path": ".../models_retrained.pkl"}` để nạp vào server đang chạy.
- **Nhất quán huấn luyện và phục vụ:** `tools/check_consistency.py` so đặc trưng online với offline (kể cả khi có sự kiện mới).

## Định dạng log (`logs/events.csv`)
`user_id, pid, exposed_time, p_date, hour, click, watch_time, cvm_like, comment, follow, collect, forward, hate, author_id,
duration, root_id, leaf_cat, mode, explore, p_click, s_hat, wt_pct_click, created_at`.

Lượt không mở có `watch_time` là thời gian dừng ở thẻ (tối đa 10 giây), đúng cách dữ liệu gốc ghi.

`p_date` và `hour` được quy theo UTC+8 (cùng múi giờ với dữ liệu gốc) từ `exposed_time`, không phụ thuộc múi giờ của máy chạy; đặc trưng giờ khi xếp hạng cũng dùng múi giờ này. Log tạo bởi bản cũ có thể lệch: chạy `python tools/fix_log_timezone.py --logs logs` một lần để sửa (có sao lưu).
Cửa sổ xem hỗ trợ đủ các phản hồi: thích, lưu, theo dõi, không thích, bình luận (chỉ ghi nhận có bình luận, không lưu nội dung) và chia sẻ (mô phỏng).

## Cấu trúc
```
app.py                 Flask: API và phục vụ video
recsys_runtime.py      kho trạng thái, xếp hạng, giải thích, ghi log
recsys_features.py     đặc trưng as-of dùng chung offline/online (cả scripts/train.py cũng dùng)
recsys_common.py       hằng số và hàm dùng chung với scripts/
static/index.html      giao diện
tools/check_consistency.py, tools/retrain.py
tests/test_app.py      kiểm thử toàn bộ API (python tests/test_app.py <processed>)
```
