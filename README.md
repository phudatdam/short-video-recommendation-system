# Hệ gợi ý video ngắn

Hệ thống gợi ý video ngắn dựa trên bộ dữ liệu
[Short-video dataset (WWW 2025)](https://github.com/tsinghua-fib-lab/ShortVideo_dataset), gồm:
phân tích dữ liệu, mô hình hai pha, và một web prototype cho phép người chấm vào vai người dùng đã có lịch sử
hoặc người dùng mới hoàn toàn. Mọi lượt xem được ghi log theo đúng định dạng dữ liệu gốc và cập nhật hồ sơ ngay lập tức.

## Cấu trúc repo

```
.
├── README.md
├── notebooks/           # phân tích các phát hiện về dữ liệu
├── scripts/             # dựng toàn bộ dữ liệu và mô hình
├── prototype/           # ứng dụng web, xem prototype/README.md
└── tsinghua_dataset/    # dữ liệu tải về và các bảng đã xử lý
```

## Yêu cầu môi trường

Chạy từ gốc repo:

```bash
pip install -r requirements.txt
```

- Chạy `eda.ipynb` cần thêm `jupyter`, `matplotlib`, `seaborn`, `scipy`.
- Kiểm chứng thời lượng video (trong `train.py`) cần `ffprobe` hoặc `opencv-python`.

## Dữ liệu

Tạo thư mục `tsinghua_dataset/` ở gốc repo và đặt vào hai file lấy từ bản Dropbox (đường dẫn trong
[README của dataset](https://github.com/tsinghua-fib-lab/ShortVideo_dataset)):

| File | Nội dung |
|---|---|
| `interaction.csv` | log tương tác đầy đủ (10.000 user, 153.561 video, 7 ngày) |
| `categories_cn_en.csv` | bảng category |

Các file còn lại do script tạo hoặc tải:

| File/thư mục | Do đâu | Dùng cho |
|---|---|---|
| `items_final_fixed.json` (~320 MB) | `prepare_data.py` tự thử tải; nếu không tải được thì báo lỗi, tải thủ công từ [LiweiDeng/SCOPE-Bench trên Hugging Face](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench) vào thư mục dữ liệu | bảng ánh xạ `pid` → video/ASR/mp4 đã sửa lệch ID |
| `processed/` | `prepare_data.py`, `train.py` | bảng sạch, danh mục video, mô hình (`processed/b1/`) |
| `mp4_sample/<raw_video_id>.mp4` | `download.py` | video cho prototype (khoảng 250 video, ước tính ~1,5 GB) |
| `root_category_names_vi_todo.csv` (tuỳ chọn) | tự điền cột `category_name_vi` | tên category tiếng Việt cho `eda.ipynb` và prototype |

Lưu ý: dữ liệu và video thuộc nhà sáng tạo trên nền tảng gốc; kiểm tra điều khoản sử dụng của dataset trước khi chia sẻ. Không đăng lại video, và cân nhắc xoá output chứa dòng dữ liệu thô khỏi notebook trước khi commit.

## Dựng dữ liệu và mô hình

Chạy lần lượt từ gốc repo:

```bash
# 1. làm sạch dữ liệu, chọn video, ghi processed/files_to_download.txt
python scripts/prepare_data.py
# 2. tải video
python scripts/download.py --username videodata --password ShortVideo@10000
# 3. kiểm chứng video, huấn luyện, đánh giá
python scripts/train.py
```

| Script | Làm gì | Đầu ra chính |
|---|---|---|
| `prepare_data.py` | đọc `interaction.csv`, tách bảng, tạo nhãn, chia train/val/test theo ngày; nối `pid` với video; chọn ~250 video | `processed/*` (bảng sạch, `wt_transform.pkl`, `catalog_link`, `items_map`), `prototype_candidates.csv`, `files_to_download.txt` |
| `download.py` | tải các video trong `processed/files_to_download.txt` vào `mp4_sample/` | `mp4_sample/*.mp4` |
| `train.py` | so thời lượng mp4 với log, ghi danh mục đã xác minh; huấn luyện hai pha và các đối chứng, bootstrap, độ quan trọng đặc trưng, phát lại theo ngày, cold-start | `processed/prototype_catalog_verified.csv`, `processed/b1/models.pkl` và các CSV kết quả |
| `experiment_session.py` | (thí nghiệm) thêm đặc trưng ngắn hạn trong phiên, huấn luyện lại và so với mô hình gốc có khoảng tin cậy; kết quả được đọc ở Phần 5 của `domain_analysis.ipynb` | `processed/b1/exp_session_*.csv` |
| `experiment_beyond_accuracy.py` | (thí nghiệm) đánh giá ngoài độ chính xác: coverage, diversity, novelty của M1 so với phổ biến, lai, ngẫu nhiên; đánh đổi NDCG@10 – diversity theo hệ số phạt trùng category và tỉ lệ khám phá của prototype; chỉ dùng `models.pkl` có sẵn, không huấn luyện | `processed/b1/exp_beyond_*.csv`, `exp_beyond_tradeoff.png` |

## Chạy prototype

```bash
cd prototype
python tools/check_consistency.py --processed ../tsinghua_dataset/processed   # kỳ vọng PASS
python app.py                                                                 # mở http://127.0.0.1:5000
```

Chi tiết trong [`prototype/README.md`](prototype/README.md).

## Tái lập và kiểm thử

- `python prototype/tests/test_app.py tsinghua_dataset/processed` kiểm thử toàn bộ API (phiên, gợi ý, ghi log, khởi động lại, huấn luyện lại, nạp mô hình).
- `python prototype/tools/check_consistency.py --processed tsinghua_dataset/processed` kiểm tra đặc trưng online bằng đặc trưng offline (kể cả sau khi có sự kiện mới).

## Tài liệu tham khảo

- Dataset: *A Large-scale Dataset with Behavior, Attributes, and Content of Mobile Short-video Platform* (WWW 2025), [arXiv:2502.05922](https://arxiv.org/abs/2502.05922),
  repo [tsinghua-fib-lab/ShortVideo_dataset](https://github.com/tsinghua-fib-lab/ShortVideo_dataset).
- Bảng ánh xạ ID đã sửa: SCOPE-Bench, [huggingface.co/datasets/LiweiDeng/SCOPE-Bench](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench).
- Giáo trình: Jannach et al., *Recommender Systems: An Introduction*.
