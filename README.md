# MLOps System for Predictive Maintenance: Classification of Machine Failure States

Phân loại **trạng thái hỏng** của máy công nghiệp từ thông số vận hành, gồm không hỏng hoặc một trong bốn chế độ hỏng, kèm một quy trình MLOps chạy lại được từ dữ liệu tới API dự đoán và giám sát.

## Đề xuất đề tài

**A. Mục tiêu.** Xây dựng pipeline tải dữ liệu, gán nhãn trạng thái hỏng, huấn luyện và so sánh mô hình, lưu thí nghiệm, đăng ký mô hình tốt nhất, cung cấp API dự đoán và giám sát dữ liệu đầu vào. Đây là bài tập MLOps; dữ liệu mô phỏng không đủ để triển khai trong nhà máy thật.

**B. Framework và cách tích hợp.** [DVC](https://doc.dvc.org/user-guide) định nghĩa pipeline năm stage (`download → prepare → train → monitor_demo → report`), theo dõi tham số trong `params.yaml`, metric và đồ thị. [MLflow](https://mlflow.org/docs/latest/tracking/) ghi tham số, chỉ số của từng lần huấn luyện và đăng ký mô hình được chọn vào **Model Registry** với alias `champion`. FastAPI phục vụ dự đoán; Docker và docker-compose đóng gói API cùng MLflow server; GitHub Actions chạy lint, test và build Docker.

**C. Dữ liệu.** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) của UCI, gồm 10.000 bản ghi mô phỏng với loại sản phẩm, nhiệt độ không khí và quy trình, tốc độ quay, mô-men xoắn, độ mòn dụng cụ, nhãn `Machine failure` và năm cờ chế độ hỏng `TWF, HDF, PWF, OSF, RNF`. Dữ liệu được tải từ UCI bằng script, không lưu bản sao trong Git. DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), giấy phép CC BY 4.0.

**D. Mô hình.** Logistic Regression (mốc so sánh), Random Forest và XGBoost, đều có cân bằng lớp. Mô hình được chọn theo **macro-F1** trên tập validation. Tập test chỉ dùng một lần cho báo cáo cuối.

**Môi trường:** Python 3.11–3.13, Docker (tùy chọn), chạy trên máy cá nhân, không cần GPU hay dịch vụ đám mây.

## Bài toán: năm trạng thái hỏng

| Trạng thái | Ý nghĩa | Số bản ghi |
| --- | --- | ---: |
| `No Failure` | Không hỏng | 9.661 |
| `TWF` | Tool wear failure: hỏng do mòn dụng cụ | 46 |
| `HDF` | Heat dissipation failure: hỏng do tản nhiệt | 115 |
| `PWF` | Power failure: hỏng do công suất | 91 |
| `OSF` | Overstrain failure: hỏng do quá tải | 78 |

Quy tắc gán nhãn nằm trong `features.assign_failure_states` (stage `prepare`) và có test cho từng nhánh:

- Bản ghi có nhiều cờ chế độ hỏng (23 bản ghi) lấy chế độ đầu tiên theo thứ tự ưu tiên `TWF > HDF > PWF > OSF`.
- Bản ghi chỉ có `RNF` (18 bản ghi) được xếp vào `No Failure`, vì RNF ngẫu nhiên theo thiết kế, không học được, và các bản ghi này có `Machine failure = 0`.
- Bản ghi `Machine failure = 1` nhưng không có cờ nào (9 bản ghi) bị loại; danh sách UDI ghi trong `artifacts/label_summary.json`.

Chỉ sáu đặc trưng (`Type` và năm cảm biến) được dùng để dự đoán. `UDI`, `Product ID` và các cờ chế độ hỏng **không bao giờ** là đầu vào: các cờ chỉ dùng để tạo nhãn, đưa vào đầu vào sẽ làm rò rỉ đáp án.

**Quy tắc quyết định** (`decision.py`, dùng chung cho đánh giá và API): cảnh báo khi `1 − P(No Failure) ≥ ngưỡng`; khi cảnh báo, trạng thái là chế độ hỏng có xác suất lớn nhất, ngược lại là `No Failure`. Ngưỡng được chọn trên validation để tối đa F2 của cảnh báo, tức ưu tiên phát hiện lỗi.

## Thiết kế

```text
UCI CSV ─download─► raw CSV ─prepare─► 5 trạng thái ─train─► 3 mô hình ─► MLflow runs + Model Registry (@champion)
                                                         │
                         params.yaml ───────────────────►│──► model.joblib, metrics.json, scores.json, plots
                                                         ▼
                              reference.csv ─► monitor ◄─ lô CSV / logs/predictions.jsonl ◄─ FastAPI (/predict, /predict/batch)
                                                  │
                                                  ▼
                                        monitoring JSON ─report─► reports/evidence.md + hình
```

## Kết quả chạy thử

Với seed 42: train 6.393, validation 1.599, test 1.999 bản ghi (chia phân tầng theo trạng thái).

| Mô hình (validation) | Macro-F1 | Macro PR-AUC | Recall cảnh báo | Precision cảnh báo |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0,625 | 0,653 | 0,830 | 0,423 |
| Random Forest | 0,644 | 0,718 | 0,925 | 0,495 |
| **XGBoost** | **0,793** | **0,785** | 0,849 | 0,849 |

XGBoost được chọn với ngưỡng 0,87. Trên test: **macro-F1 0,732**, F1 theo trạng thái là HDF 0,840, PWF 0,857, OSF 0,839, TWF 0,133. Cảnh báo gộp đạt precision 0,785 và recall 0,773 (51 lỗi được cảnh báo, 15 bỏ sót, 14 cảnh báo nhầm). Khi đã cảnh báo, mô hình gọi đúng chế độ hỏng ở 50/51 trường hợp. TWF gần như không phân biệt được vì hỏng do mòn dụng cụ xảy ra ngẫu nhiên trong khoảng hao mòn 200–240 phút. Số liệu đầy đủ ở `artifacts/metrics.json` và [`reports/evidence.md`](reports/evidence.md).

## Chạy trên máy cá nhân

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[train,report,dev]"
python -m pytest
dvc repro
```

`dvc repro` chạy cả năm stage: tải dữ liệu, gán nhãn, huấn luyện và đăng ký mô hình, demo giám sát, xuất bằng chứng. Các stage gọi `python` từ `PATH`, nên cần kích hoạt môi trường ảo trước. Sau đó:

```powershell
dvc metrics show                      # chỉ số chính (artifacts/scores.json)
dvc plots show                        # ma trận nhầm lẫn test, đường F2 theo ngưỡng
dvc params diff; dvc metrics diff     # so sánh với commit trước
dvc exp run --set-param train.selection_metric=macro_average_precision
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Mở MLflow tại `http://127.0.0.1:5000`: experiment `predictive-maintenance-failure-state` chứa ba run; mục **Models** chứa `predictive-maintenance-failure-state` với alias `champion`. Mỗi run có tag commit Git và MD5 dữ liệu. Có thể nạp mô hình đã đăng ký bằng `mlflow.pyfunc.load_model("models:/predictive-maintenance-failure-state@champion")`; kết quả trả về là xác suất năm trạng thái.

`dvc.lock` được đưa vào Git; cache DVC ở máy cá nhân và chưa cấu hình remote. Khi clone repository, stage `download` sẽ lấy lại dữ liệu gốc từ UCI.

## API

```powershell
uvicorn predictive_maintenance.api:app --host 127.0.0.1 --port 8000
```

| Endpoint | Mô tả |
| --- | --- |
| `GET /health` | 200 nếu mô hình nạp được, 503 nếu thiếu hoặc không khớp hợp đồng |
| `GET /model-info` | Tên, phiên bản Registry, run MLflow, ngưỡng, danh sách trạng thái |
| `POST /predict` | Một bản ghi → trạng thái, xác suất từng trạng thái, cảnh báo |
| `POST /predict/batch` | `{"readings": [...]}`, tối đa 1.000 bản ghi |

```powershell
$body = @{type='L'; air_temperature=302.5; process_temperature=310.9; rotational_speed=1310; torque=59.0; tool_wear=120} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
# predicted_state: HDF, alert: True, state_probabilities: {...}, model_version: predictive-maintenance-failure-state/<n>
```

Mỗi dự đoán được ghi vào `logs/predictions.jsonl` (đổi đường dẫn bằng `PREDICTION_LOG`, để trống để tắt). Lỗi ghi log không làm hỏng dự đoán.

## Docker và docker-compose

Image chỉ cài các thư viện phục vụ API, dùng bản [XGBoost chỉ chạy CPU](https://xgboost.readthedocs.io/en/latest/install.html#minimal-installation-cpu-only), chạy bằng user không có quyền root và có `HEALTHCHECK`. Các phiên bản trong `requirements-api.txt` khớp môi trường đã tạo `model.joblib`.

```powershell
docker build -t predictive-maintenance-api .
docker run --rm -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" -v "${PWD}/logs:/app/logs" predictive-maintenance-api
```

`docker-compose.yml` chạy API cùng một **MLflow tracking server** dùng chung, có proxy artifact:

```powershell
docker compose up -d mlflow
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
dvc repro --force train
docker compose up -d --build api
```

## Giám sát

Bước huấn luyện lưu sáu đặc trưng của **tập train** vào `artifacts/reference.csv`. Monitor nhận một lô CSV **hoặc** nhật ký dự đoán `.jsonl` của API, so sánh từng đặc trưng với tham chiếu và xuất báo cáo JSON. Với đặc trưng số, monitor cảnh báo khi thống kê KS ≥ 0,20 và p-value < 0,01; với `Type`, khi khoảng cách total variation ≥ 0,10. Các ngưỡng này nằm trong `params.yaml` và là ngưỡng demo. Monitor cũng đếm giá trị thiếu hoặc không hợp lệ. Khi đầu vào là nhật ký API, báo cáo có thêm tỷ lệ từng trạng thái dự đoán, tỷ lệ cảnh báo và các phiên bản mô hình.

Stage `monitor_demo` tạo hai lô 500 bản ghi từ tập test. Lô thứ hai được cố ý tăng nhiệt độ, mô-men xoắn và đổi tỷ lệ loại sản phẩm. Kết quả: `normal.json` là `ok`; `drifted.json` là `alert` ở `Type`, nhiệt độ không khí và mô-men xoắn, đúng ba đặc trưng bị sửa. Với dữ liệu riêng:

```powershell
python -m predictive_maintenance.monitor --current logs/predictions.jsonl --output artifacts/monitoring/live.json
```

Monitor chỉ phát hiện thay đổi phân phối đầu vào và phân bố dự đoán. Nó chưa đo được chất lượng dự đoán khi chưa có nhãn thật và không tự động huấn luyện lại mô hình.

## CI

`.github/workflows/ci.yml` gồm ba job:

- `lint`: chạy ruff.
- `test`: chạy 19 test, gồm hợp đồng gán nhãn, quy tắc quyết định, API, giám sát và một lượt huấn luyện đầu-cuối trên dữ liệu tổng hợp có kiểm tra Model Registry; sau đó chạy `dvc dag`.
- `docker`: build image và kiểm tra container khởi động, trả 503 khi chưa có mô hình.

## Bằng chứng cho báo cáo

[Báo cáo LaTeX](output/pdf/bao_cao_MLOps_bao_tri_du_doan.pdf) nằm trong `output/pdf/`; mã nguồn và hướng dẫn biên dịch ở [`latex-report/`](latex-report/README.md). Stage `report` (`python -m predictive_maintenance.report`) tính lại dự đoán từ mô hình đã lưu, đối chiếu ma trận nhầm lẫn 5×5 và macro-F1 với `metrics.json`, rồi ghi [`reports/evidence.md`](reports/evidence.md), `evidence.json` và hai hình trong `reports/figures/`. Nếu số liệu không khớp, lệnh dừng với lỗi. Các tệp nhỏ này được đưa vào Git; dữ liệu gốc và mô hình nằm ngoài Git.

## Đánh giá và giới hạn

Nhóm báo cáo macro-F1, macro-F1 của bốn chế độ hỏng, balanced accuracy, macro PR-AUC, precision, recall, F1 theo từng trạng thái, ma trận nhầm lẫn và các chỉ số của cảnh báo gộp trên tập test. Các lớp hỏng rất nhỏ (test chỉ có 9 bản ghi TWF), nên chỉ số theo lớp dao động mạnh. Kết quả trên dữ liệu mô phỏng có thể cao hơn nhiều so với dữ liệu vận hành thật, vì HDF, PWF và OSF được sinh bởi quy tắc ngưỡng trên chính các đặc trưng đầu vào. API phân loại trạng thái tại bản ghi đầu vào, không dự báo thời gian còn lại trước khi máy hỏng.
