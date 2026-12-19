# Khung báo cáo cuối kỳ

## Nhóm thực hiện

| Mã số sinh viên | Họ và tên |
| --- | --- |
| 20250386E | Lương Trung Kiên |
| 20241617E | Hà Vĩnh Phước |
| 20260079E | Nguyễn Văn Tuấn Tú |

Đây là ghi chú làm việc cho nhóm. Các số liệu, bảng và hình đã kiểm chứng nằm trong [evidence.md](evidence.md); khi thay đổi pipeline, chạy lại lệnh xuất bằng chứng trước khi viết bản nộp.

## 1. Đặt vấn đề và mục tiêu

- Bài toán: phân loại trạng thái hỏng máy (`No Failure`, `TWF`, `HDF`, `PWF`, `OSF`) tại một bản ghi cảm biến của bộ dữ liệu AI4I 2020.
- Mục tiêu MLOps: tái tạo dữ liệu, nhãn và huấn luyện bằng DVC, theo dõi thí nghiệm và đăng ký mô hình bằng MLflow, đóng gói API, kiểm tra tự động, giám sát dữ liệu đầu vào và phân bố dự đoán.
- Phạm vi: demo trên dữ liệu mô phỏng; không dự báo remaining useful life và không triển khai ở nhà máy thật.

## 2. Dữ liệu và phương pháp

- Nguồn: UCI AI4I 2020, DOI 10.24432/C5HS5C, CC BY 4.0. SHA-256 của tệp CSV ở `evidence.md`.
- Gán nhãn từ các cờ chế độ hỏng: nhiều cờ thì theo thứ tự ưu tiên TWF > HDF > PWF > OSF; chỉ RNF thì `No Failure`; `Machine failure = 1` không có cờ thì loại (9 bản ghi). Còn 9.991 bản ghi.
- Sáu đặc trưng đầu vào; các cờ chế độ hỏng chỉ dùng tạo nhãn, không bao giờ là đầu vào.
- Chia phân tầng theo trạng thái 64% train, 16% validation, 20% test với seed 42.
- Ba mô hình có cân bằng lớp: Logistic Regression, Random Forest, XGBoost. Quy tắc quyết định: cảnh báo khi 1 − P(No Failure) ≥ ngưỡng (chọn theo F2 trên validation), rồi gọi tên chế độ có xác suất lớn nhất. Chọn mô hình theo macro-F1 trên validation.

## 3. Kiến trúc và quy trình vận hành

```mermaid
flowchart LR
    UCI[UCI AI4I CSV] --> Prepare[DVC prepare: gán 5 trạng thái]
    Prepare --> Train[DVC train]
    Params[params.yaml] --> Train
    Train --> Model[model.joblib]
    Train --> Ref[reference.csv]
    Train --> MLflow[MLflow runs + Model Registry @champion]
    Model --> API[FastAPI trong Docker]
    API --> Log[predictions.jsonl]
    Ref --> Monitor[Giám sát]
    Log --> Monitor
    Batch[CSV dữ liệu mới] --> Monitor
    Monitor --> Report[monitoring JSON + evidence]
    Git[GitHub Actions] --> Tests[ruff, pytest, dvc dag, docker build]
```

- DVC: năm stage, tham số trong `params.yaml`, metric `scores.json`, plots ma trận nhầm lẫn và đường F2; cache cục bộ, chưa có remote.
- MLflow: SQLite cục bộ mặc định hoặc tracking server trong docker-compose; mô hình được chọn đăng ký với alias `champion`, tag commit Git và MD5 dữ liệu.
- API: `/health`, `/model-info`, `/predict`, `/predict/batch`; ghi nhật ký dự đoán cho monitor.

## 4. Thực nghiệm và kết quả

- Bảng so sánh ba mô hình trên validation, chỉ số theo trạng thái và ma trận nhầm lẫn 5×5 trên test trong `evidence.md`.
- Điểm chính: HDF/PWF/OSF có F1 ≈ 0,84–0,86; TWF gần như không phân biệt được (giới hạn của dữ liệu); khi đã cảnh báo, mô hình gọi đúng chế độ 50/51 lần.
- Demo drift: lô 500 bản ghi giữ nguyên trả `ok`, lô bị thay đổi ba đặc trưng trả `alert` đúng ba đặc trưng đó.
- Demo tái tạo: `dvc repro` → `dvc metrics show` → MLflow UI (Models) → API → monitor trên nhật ký API.

## 5. Thảo luận và giới hạn

- Lớp hỏng rất nhỏ; accuracy và weighted-F1 không đủ để đánh giá; chỉ số theo lớp dao động mạnh.
- Bộ dữ liệu mô phỏng, chế độ hỏng sinh bởi quy tắc ngưỡng; nhãn tại thời điểm hiện tại, không phải dự báo trước.
- Thứ tự ưu tiên gán nhãn là lựa chọn của nhóm; xác suất không hiệu chuẩn.
- Chưa có DVC remote, cổng so sánh trước khi chuyển alias `champion`, lịch huấn luyện lại hay triển khai API công khai.

## 6. Nguồn tham khảo

- [UCI AI4I 2020 Dataset](https://archive.ics.uci.edu/dataset/601/ai4i).
- [MLflow Tracking](https://mlflow.org/docs/latest/tracking/) và [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/).
- [DVC User Guide](https://doc.dvc.org/user-guide).
- [XGBoost Installation Guide](https://xgboost.readthedocs.io/en/latest/install.html).
