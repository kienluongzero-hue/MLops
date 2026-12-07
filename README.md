# Predictive Maintenance MLOps

Dự đoán khả năng máy công nghiệp bị hỏng từ thông số vận hành, đồng thời xây dựng một quy trình có thể chạy lại từ dữ liệu đến API dự đoán.

## Đề xuất đề tài

**A. Mục tiêu.** Xây dựng pipeline tải và kiểm tra dữ liệu, huấn luyện và so sánh mô hình, lưu kết quả thí nghiệm, đóng gói mô hình tốt nhất, rồi cung cấp API dự đoán. Đây là bài tập MLOps; dữ liệu mô phỏng không đủ để triển khai trong nhà máy thật.

**B. Framework và cách tích hợp.** [MLflow](https://mlflow.org/docs/latest/tracking/) ghi tham số và chỉ số đánh giá của từng lần huấn luyện, đồng thời lưu artifact của mô hình được chọn. [DVC](https://doc.dvc.org/user-guide) định nghĩa hai bước `download` và `train` trong `dvc.yaml`, theo dõi phiên bản dữ liệu và sản phẩm của pipeline. FastAPI phục vụ dự đoán; Docker đóng gói API.

**C. Dữ liệu ban đầu.** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) của UCI, gồm 10.000 bản ghi mô phỏng. Mỗi bản ghi có loại sản phẩm, nhiệt độ không khí và quy trình, tốc độ quay, mô-men xoắn, độ mòn dụng cụ. Nhãn là `Machine failure`. Dữ liệu được tải từ UCI bằng script, không lưu bản sao trực tiếp trong Git. Nguồn: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), giấy phép CC BY 4.0.

**D. Mô hình dự kiến.** Logistic Regression (mốc so sánh), Random Forest và XGBoost. Mô hình được chọn bằng PR-AUC trung bình của cross-validation 5 fold lặp 3 lần trên 80% dữ liệu (Random Forest và XGBoost được tune nhẹ bằng `RandomizedSearchCV`); xác suất của mô hình thắng được hiệu chỉnh nếu điều đó giảm Brier score. Tập test 20% chỉ dùng một lần để báo cáo cuối cùng.

**Môi trường:** Python 3.12–3.13, Docker, chạy trên máy cá nhân; không cần GPU hay dịch vụ đám mây.

## Thiết kế

```text
UCI CSV → kiểm tra dữ liệu → tách test 20% → CV + tune + hiệu chỉnh + chọn ngưỡng
                                               ↓
                              MLflow: tham số, chỉ số, mô hình
                                               ↓
                              model.joblib + metrics.json → FastAPI
                              reference.csv + dữ liệu mới → báo cáo giám sát
```

Chỉ sáu đặc trưng cảm biến và loại sản phẩm được dùng để dự đoán. `UDI`, `Product ID` là định danh; `TWF`, `HDF`, `PWF`, `OSF`, `RNF` là các nhãn nguyên nhân hỏng và không được dùng làm đặc trưng vì làm rò rỉ đáp án. Dữ liệu không có mốc thời gian thực tế để đánh giá dự báo trước theo thời gian; phép chia stratified được dùng cho bài toán phân loại bản ghi hiện tại.

## Kết quả chạy thử

Với seed 42, tỷ lệ hỏng là 3,39%. Dữ liệu chia thành 8.000 bản ghi phát triển (cross-validation, tune, hiệu chỉnh, chọn ngưỡng) và 2.000 test. PR-AUC cross-validation (trung bình ± độ lệch chuẩn): Logistic Regression **0,441 ± 0,043**, Random Forest **0,759 ± 0,036**, XGBoost **0,787 ± 0,039**. XGBoost được chọn, hiệu chỉnh isotonic (Brier out-of-fold 0,0151 → 0,0130) với ngưỡng cảnh báo 0,20 chọn trên dự đoán out-of-fold; trên test đạt PR-AUC **0,841** (khoảng tin cậy bootstrap 95%: 0,759–0,909), precision **0,688** (0,581–0,788), recall **0,809** (0,700–0,898): 55 lỗi phát hiện, 13 lỗi bỏ sót, 25 cảnh báo nhầm. Số liệu đầy đủ được tạo lại ở `artifacts/metrics.json`; số liệu trước cải tiến lưu ở `reports/baseline_metrics.json`.

## Chạy nhanh (Linux / macOS / WSL)

```bash
make setup        # tạo .venv và cài phụ thuộc (khoảng 2-3 phút)
make train        # dvc repro: tải dữ liệu UCI -> validate -> train -> package (khoảng 2-3 phút, cần mạng)
make test         # pytest + coverage (khoảng 1 phút)
make lint         # ruff
make api          # http://127.0.0.1:8000  (tài liệu tương tác ở /docs)
make monitor-demo # giám sát lô bình thường và lô dịch chuyển
make docker       # build và chạy container (cần artifacts/ đã huấn luyện)
```

Các lệnh `make` tự dùng `.venv` nên không cần `source .venv/bin/activate`. Lệnh `dvc pull` chỉ dùng được trên máy đã tạo remote `../dvc-store`; với bản clone mới hãy chạy `make train`, kết quả giống hệt (đã kiểm tra: cùng số liệu test).

Tham số (seed, kích thước chia, siêu tham số mô hình, ngưỡng giám sát) nằm trong `params.yaml`; DVC chỉ chạy lại stage bị ảnh hưởng khi bạn đổi chúng, ví dụ `dvc exp run -S models.xgboost.max_depth=6`. Dùng `dvc metrics show` và `dvc params diff` để so sánh. File tải về được kiểm tra SHA-256 theo `data.sha256`; nếu UCI đổi dữ liệu, bước `download` dừng với lỗi rõ ràng. Số liệu baseline trước cải tiến lưu ở `reports/baseline_metrics.json`.

## Chạy trên máy cá nhân (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[train,report,dev]"
python -m predictive_maintenance.data
python -m predictive_maintenance.train
python -m pytest
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Mở MLflow tại `http://127.0.0.1:5000`. Mô hình được chọn lưu ở `artifacts/model.joblib`, kết quả ở `artifacts/metrics.json`. Để chạy bằng DVC trong môi trường ảo đã kích hoạt: `dvc repro`. `dvc.lock` được đưa vào Git; bộ nhớ đệm DVC hiện ở máy cá nhân và chưa cấu hình remote. Khi clone repository, bước `download` sẽ lấy lại dữ liệu gốc từ UCI.

```powershell
uvicorn predictive_maintenance.api:app --host 127.0.0.1 --port 8000
```

Gọi API mẫu:

```powershell
$body = @{type='L'; air_temperature=298.1; process_temperature=308.6; rotational_speed=1551; torque=42.8; tool_wear=0} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

Chạy API bằng Docker sau khi đã huấn luyện:

Image chỉ cài các thư viện phục vụ API và dùng bản [XGBoost chỉ chạy CPU](https://xgboost.readthedocs.io/en/latest/install.html#minimal-installation-cpu-only). Các phiên bản trong `requirements-api.txt` khớp môi trường đã tạo `model.joblib`.

```powershell
docker build -t predictive-maintenance-api .
docker run --rm -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" predictive-maintenance-api
```

## Truy vết, API và dự đoán theo lô

- `dvc repro` chạy `download → validate → train → package`. Stage `package` ghi `artifacts/model_card.json`: `model_version` (= 8 ký tự đầu của git SHA + 8 ký tự đầu của MD5 dữ liệu), môi trường (Python, thư viện, CPU), khoảng giá trị đầu vào đã thấy khi huấn luyện và các chỉ số.
- Mỗi run MLflow gắn tag `git_sha`, `git_dirty`, `data_md5`; mô hình được chọn được đăng ký trong Model Registry (`predictive-maintenance`, alias `champion`). Nạp lại bằng `mlflow.pyfunc.load_model("models:/predictive-maintenance@champion")` (lưu ý: `predict` của pyfunc dùng ngưỡng 0,5, còn API dùng ngưỡng đã chọn).
- API (`make api`): `GET /health` (còn sống), `GET /ready` (mô hình nạp được và khớp hợp đồng đặc trưng, thư viện cùng phiên bản chính), `POST /predict`, `POST /predict/batch` (tối đa 1.000 dòng). Phản hồi có `model_version` và `out_of_range` (đặc trưng ngoài khoảng đã thấy khi huấn luyện; chỉ là cờ, không từ chối).
- Dự đoán theo lô không cần HTTP: `python -m predictive_maintenance.predict --input in.csv --output out.csv`.
- Xác suất sau hiệu chỉnh isotonic có thể bằng đúng 0 hoặc 1 ở hai đầu; đó là đặc tính của isotonic, không phải lỗi.

## Giám sát nâng cao và vận hành

- **Đặc trưng:** mỗi biến số có KS, p-value và **PSI** (dải theo phân vị tập tham chiếu, ngưỡng 0,2); `Type` dùng total variation. Cảnh báo khi KS+p-value hoặc PSI vượt ngưỡng.
- **Điểm dự đoán:** với `--model artifacts/model.joblib`, monitor chấm điểm lô mới và so với điểm out-of-fold (`artifacts/oof_scores.csv`) bằng PSI theo dải xác suất cố định (0,01/0,05/0,2/0,5) và tỷ lệ cảnh báo (lệch quá 2 lần là cảnh báo). Dải cố định được dùng vì xác suất sau hiệu chỉnh dồn gần 0 nên phân vị/KS quá nhạy (một lô bình thường từng bị báo nhầm).
- **Lịch sử và cảnh báo:** `--log-mlflow` ghi mỗi báo cáo vào experiment `monitoring`; `--fail-on-alert` thoát mã 2 để lịch chạy/CI nhận biết. `make monitor-demo` chạy cả hai lô demo.
- **API:** `GET /metrics` (Prometheus: số yêu cầu, độ trễ, quyết định, đầu vào ngoài khoảng, phiên bản mô hình); mỗi yêu cầu có `x-request-id` và một dòng log JSON.
- **docker-compose:** `make compose` chạy API + Prometheus (`:9090`, năm luật cảnh báo trong `monitoring/alerts.yml`). Dùng `docker build` trước vì `docker compose up --build` cần plugin buildx, vốn không có sẵn ở mọi máy. MLflow UI: `make mlflow-ui`.
- Model card dạng Markdown được sinh ở `artifacts/MODEL_CARD.md` (stage `package`).

## Kiểm thử và CI

- `make test` (62 test, coverage ≥ 80%), `make lint`, `pre-commit install` để chạy ruff và các kiểm tra tệp trước mỗi commit.
- CI (`.github/workflows/ci.yml`): ma trận Ubuntu/Windows × Python 3.12/3.13 có cache pip, lint, coverage; sau đó chạy toàn bộ pipeline trên dữ liệu tổng hợp với `params.ci.yaml` (`PARAMS_FILE=params.ci.yaml`), rồi build Docker và gọi API thật.
- `cml.yml` huấn luyện lại trên mỗi pull request và comment bảng kết quả; `docker-publish.yml` đẩy image lên GHCR (tag = commit SHA) khi push vào `main`. Kết quả trên dữ liệu tổng hợp chỉ kiểm tra pipeline, không đánh giá chất lượng mô hình.

## Giám sát dữ liệu đầu vào

Bước huấn luyện lưu đúng sáu đặc trưng của **tập train** vào `artifacts/reference.csv`. Công cụ giám sát nhận một CSV dữ liệu mới có cùng sáu cột, so sánh từng đặc trưng với tập tham chiếu rồi xuất báo cáo JSON. Với đặc trưng số, cảnh báo khi thống kê Kolmogorov–Smirnov ≥ 0,20 và p-value < 0,01; với `Type`, cảnh báo khi khoảng cách total variation ≥ 0,10. Báo cáo cũng ghi số giá trị thiếu hoặc không hợp lệ. Đây là các ngưỡng demo, cần hiệu chỉnh nếu có dữ liệu vận hành thật.

Tạo hai lô demo từ phần dữ liệu đã giữ lại sau khi chia train/test. Lô thứ hai được cố ý tăng nhiệt độ, mô-men xoắn và thay đổi tỷ lệ loại sản phẩm:

```powershell
python -m predictive_maintenance.simulate --output data/monitoring/normal.csv
python -m predictive_maintenance.monitor --current data/monitoring/normal.csv --output artifacts/monitoring/normal.json
python -m predictive_maintenance.simulate --drift --output data/monitoring/drifted.csv
python -m predictive_maintenance.monitor --current data/monitoring/drifted.csv --output artifacts/monitoring/drifted.json
```

Để giám sát dữ liệu mới, thay `--current` bằng đường dẫn CSV thực tế. Công cụ này chỉ phát hiện thay đổi phân phối đầu vào; nó chưa đo được chất lượng dự đoán khi chưa có nhãn thật và không tự động huấn luyện lại mô hình. Dữ liệu demo không được dùng để chọn mô hình hoặc điều chỉnh ngưỡng đánh giá trên tập test.

Khi chạy thử với 500 bản ghi mỗi lô, `normal.json` có trạng thái `ok`; `drifted.json` có trạng thái `alert` ở `Type`, nhiệt độ không khí và mô-men xoắn, đúng ba đặc trưng được sửa trong lô demo.

## Bằng chứng cho báo cáo

Bản [báo cáo LaTeX 50 trang](output/pdf/bao_cao_MLOps_bao_tri_du_doan.pdf) nằm trong `output/pdf/`; mã nguồn và hướng dẫn biên dịch ở [`latex-report/`](latex-report/README.md). Các bảng, hình trong báo cáo được tạo từ dữ liệu và hiện vật thực nghiệm, có kiểm tra dấu băm và ma trận nhầm lẫn trước khi biên dịch.

Sau khi chạy `dvc repro` và bốn lệnh demo giám sát ở trên, tạo số liệu và biểu đồ có thể đưa vào báo cáo:

```powershell
python -m predictive_maintenance.report
```

Lệnh này đối chiếu mô hình đã lưu với PR-AUC và ma trận nhầm lẫn trong `metrics.json`; nếu số liệu không khớp, lệnh dừng với lỗi. Kết quả được lưu trong [`reports/evidence.md`](reports/evidence.md), [`reports/evidence.json`](reports/evidence.json) và hai hình PNG ở `reports/figures/`. [Khung báo cáo](reports/report_outline.md) ghi lại cấu trúc trình bày và các giới hạn cần nêu. Các tệp nhỏ này được đưa vào Git để nhóm có thể dùng lại khi làm báo cáo hoặc slide; dữ liệu gốc và mô hình vẫn nằm ngoài Git.

## Đánh giá và giới hạn

Nhóm báo cáo prevalence của lỗi, precision, recall, F1, average precision (PR-AUC) và ROC-AUC trên tập test, kèm khoảng tin cậy bootstrap 95% (test chỉ có 68 ca hỏng nên khoảng này khá rộng). Ngưỡng cảnh báo được chọn trên dự đoán out-of-fold để tối đa F2 với ràng buộc precision ≥ 0,5, ưu tiên phát hiện lỗi. Kết quả trên dữ liệu mô phỏng có thể cao hơn nhiều so với dữ liệu vận hành thật. API trả xác suất cho trạng thái tại bản ghi đầu vào, không dự báo thời gian còn lại trước khi máy hỏng.
