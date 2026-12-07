# KẾ HOẠCH TRIỂN KHAI CHI TIẾT

Dựa trên `SPEC-improvements.md`. Mỗi bước nhỏ, có file chạm tới, lệnh kiểm chứng và tiêu chí xong. Thực hiện tuần tự; mỗi pha kết thúc bằng một commit/PR chạy được.

## TRẠNG THÁI THỰC HIỆN (cập nhật 2026-12-08)

| Pha | Trạng thái | Ghi chú |
|---|---|---|
| 0 Baseline | Xong | `reports/baseline_metrics.json` |
| 1 Nền tảng | Xong | params, validate, DVC remote cục bộ, Docker non-root, Makefile |
| 2 Đánh giá | Xong | CV 5×3, ngưỡng OOF, tune, hiệu chỉnh, CI bootstrap; báo cáo LaTeX đã sửa |
| 3 Truy vết | Xong | model card, MLflow tag + Registry, ModelBundle kiểm tra phiên bản |
| 4 Vận hành | Xong phần chạy được cục bộ | PSI, drift điểm dự đoán, /metrics, log JSON, compose + Prometheus, CI/CML/publish |
| Slide S1–S13 | Xong | S4 (branch protection) và việc chạy workflow trên GitHub cần làm trên GitHub |

Chưa làm / chưa kiểm chứng: workflow chạy trên GitHub (đặc biệt ma trận Windows, quyền `packages: write`), biên dịch PDF báo cáo (máy không có LaTeX), MLflow server dùng chung, Grafana/kênh gửi cảnh báo, nested CV, remote DVC dùng chung.

## Quyết định mặc định (đổi nếu bạn muốn khác)

| Câu hỏi trong spec | Mặc định đề xuất | Lý do |
|---|---|---|
| Phụ thuộc mới | `pyyaml`, `ruff`, `pytest-cov`, `prometheus-client`. **Không** dùng optuna, dùng `RandomizedSearchCV` | Ít phụ thuộc, đủ cho bài học |
| DVC remote | Thư mục cục bộ `../dvc-store` | Không cần tài khoản |
| MLflow | Giữ SQLite, bật Model Registry cục bộ | Không cần server |
| Dữ liệu CI | Sinh dữ liệu tổng hợp cùng schema | CI không phụ thuộc mạng UCI |
| Báo cáo LaTeX | Cập nhật sau pha 2 (bước 2.8) | Số liệu sẽ đổi |
| Python | 3.12 ở mọi nơi | Khớp `.venv` và CI hiện tại |

Quy ước nhánh: mỗi pha một nhánh `improve/phase-N`, hợp nhất vào `main` khi toàn bộ tiêu chí xong của pha đó đạt.

---

## PHA 0 — Đường cơ sở (0,5 giờ)

Ghi lại trạng thái hiện tại để so sánh trước/sau.

| Bước | Việc | Kiểm chứng |
|---|---|---|
| 0.1 | `git checkout -b improve/phase-0` | — |
| 0.2 | Chạy pipeline hiện tại: `source .venv/bin/activate && dvc repro` (cần mạng để tải UCI) | `artifacts/metrics.json` tồn tại |
| 0.3 | Lưu bản sao `artifacts/metrics.json` thành `reports/baseline_metrics.json` và commit | File có `test.average_precision` ≈ 0,825 |
| 0.4 | Chạy `python -m pytest -q` | 7 passed |
| 0.5 | Chạy thử API thật: `uvicorn predictive_maintenance.api:app` + `curl /predict` | Trả `failure_probability` |

**Xong khi:** có số liệu baseline được commit để so sánh sau mỗi pha.

---

## PHA 1 — Nền tảng tái lập (ước tính 1 ngày)

Mục tiêu: một lệnh chạy được từ máy sạch; đổi tham số thì DVC chạy lại đúng stage.

### 1.1 Tách cấu hình ra `params.yaml`
- **Tạo** `params.yaml` (nội dung ở spec 3.1; thêm `data.sha256`).
- **Tạo** `src/predictive_maintenance/config.py` với `load_params()`.
- **Sửa** `pyproject.toml`: thêm `pyyaml>=6,<7` vào `dependencies`.
- **Sửa** `train.py`: `candidates()` đọc siêu tham số từ params; `splits.py` đọc `seed`, `test_size`; `monitor.py` đọc ngưỡng KS/TV/min_rows.
- **Kiểm chứng:** `pytest` vẫn xanh; `dvc repro` cho metrics trùng baseline (cùng seed, cùng tham số).

### 1.2 Kiểm tra hash dữ liệu tải về
- **Sửa** `data.py`: tính SHA-256 `content`, so với `params["data"]["sha256"]`; khác thì `raise ValueError` nêu cả hai giá trị. Thêm retry 3 lần (backoff 1s, 2s, 4s) cho `urlopen`.
- Lấy hash từ file hiện có: `sha256sum data/raw/ai4i2020.csv`.
- **Test mới** `tests/test_data.py`: mock `urllib.request.urlopen`; ca hash sai → lỗi; zip thiếu `ai4i2020.csv` → lỗi; ca đúng → ghi file.
- **Kiểm chứng:** `pytest tests/test_data.py`.

### 1.3 Stage `validate` và khai báo DVC đầy đủ
- **Tạo** `src/predictive_maintenance/validate.py`: kiểm tra schema, null, giá trị `Type`, khoảng giá trị cảm biến, tỷ lệ hỏng trong [1 %, 10 %]; ghi `reports/data_validation.json`.
- **Sửa** `dvc.yaml`: thêm stage `validate`; `train` khai báo `params:` và `metrics: [artifacts/metrics.json: {cache: false}]`; `deps` trỏ cả thư mục `src/predictive_maintenance` thay vì liệt kê từng file.
- **Kiểm chứng:** `dvc repro`, rồi sửa `params.yaml` (ví dụ `models.xgboost.max_depth: 5`) và `dvc repro` chỉ chạy lại `train`; `dvc metrics show` và `dvc params diff` có dữ liệu.

### 1.4 DVC remote cục bộ
- `dvc remote add -d local-storage ../dvc-store` rồi `dvc push`.
- **Kiểm chứng:** xoá `data/raw` và `artifacts`, chạy `dvc pull` → phục hồi đủ.
- Ghi lệnh vào README.

### 1.5 Thống nhất Python 3.12 và Dockerfile an toàn
- **Sửa** `pyproject.toml`: `requires-python = ">=3.12,<3.14"`.
- **Viết lại** `Dockerfile` theo spec 3.9 (3.12-slim, user không phải root, `HEALTHCHECK`, cache lớp phụ thuộc).
- **Sửa** `.dockerignore`: loại `.venv`, `latex-report`, `output`, `reports`, `data`, `mlruns`, `.git`.
- **Kiểm chứng:** `docker build -t pm-api . && docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" pm-api`; `docker ps` hiện `healthy`; `docker exec <id> id -u` ≠ 0.

### 1.6 Makefile và README đa nền tảng
- **Tạo** `Makefile`: `setup`, `data`, `train`, `test`, `lint`, `api`, `docker`, `report`, `clean`.
- **Sửa** `README.md`: hai khối lệnh "Linux/macOS/WSL" và "Windows PowerShell".
- **Kiểm chứng:** `make setup && make test` trên WSL.

**Xong pha 1 khi:** `make setup && dvc repro && make test` chạy sạch trên bản clone mới; `dvc pull` hoạt động; container chạy không phải root và `healthy`; số liệu khớp baseline.

---

## PHA 2 — Độ tin cậy của đánh giá (ước tính 1,5 ngày)

Mục tiêu: kết quả có khoảng tin cậy, ngưỡng không bị overfit, xác suất đã hiệu chỉnh.

### 2.1 Tách `evaluate.py`
- **Tạo** `evaluate.py`: chuyển `evaluate()` và `choose_threshold()` ra khỏi `train.py`; thêm `bootstrap_ci()` và `oof_predictions()` (spec 3.2).
- `choose_threshold` nhận thêm `min_precision`: chọn ngưỡng tối đa F2 trong số ngưỡng có precision ≥ `min_precision`; nếu không ngưỡng nào đạt thì trả về ngưỡng tối đa F2 kèm cảnh báo.
- **Test** `tests/test_evaluate.py`: ngưỡng trên dữ liệu đồ chơi biết trước đáp án; bootstrap CI chứa giá trị điểm và hẹp dần khi tăng n.

### 2.2 Cross-validation lặp để chọn mô hình
- **Sửa** `splits.py`: giữ `split_dataset` cho test 20 %; thêm `develop_split()` trả về phần 80 % còn lại.
- **Sửa** `train.py`: với mỗi ứng viên chạy `RepeatedStratifiedKFold(5×3)` trên 80 %, ghi PR-AUC mean ± std vào MLflow (`cv_ap_mean`, `cv_ap_std`).
- Quy tắc chọn: mô hình có mean cao nhất; nếu mô hình đơn giản hơn nằm trong 1 std thì chọn nó (thứ tự độ phức tạp: LR < RF < XGBoost).
- **Kiểm chứng:** MLflow UI hiện 15 giá trị CV mỗi mô hình; `metrics.json` có `cv` với mean/std.

### 2.3 Ngưỡng từ dự đoán out-of-fold
- Sau khi chọn mô hình, gom dự đoán OOF của toàn bộ 80 %, gọi `choose_threshold` trên đó (không dùng validation đơn lẻ nữa).
- **Kiểm chứng:** ngưỡng ghi trong `metrics.json` kèm `threshold_source: "oof"`.

### 2.4 Tune siêu tham số nhẹ
- **Sửa** `params.yaml`: thêm `search: {n_iter: 20, space: {...}}` cho RF và XGBoost.
- **Sửa** `train.py`: bọc RF/XGBoost bằng `RandomizedSearchCV(scoring="average_precision", cv=3, random_state=seed)` bên trong vòng CV ngoài (nested) — hoặc, để giảm thời gian, chỉ tune trên một lần split CV rồi cố định.
- Đặt `scale_pos_weight` cho XGBoost = n_neg/n_pos.
- **Kiểm chứng:** thời gian `dvc repro` < 10 phút trên WSL; tham số tốt nhất được log vào MLflow.

### 2.5 Hiệu chỉnh xác suất
- Bọc mô hình thắng bằng `CalibratedClassifierCV(method=params.calibration.method, cv=5)`.
- Ghi `brier_before`, `brier_after`, và `calibration_curve` vào `artifacts/calibration.csv` (khai báo là DVC plot).
- Nếu hiệu chỉnh làm Brier tệ hơn thì giữ mô hình chưa hiệu chỉnh (quyết định tự động, ghi lý do vào `metrics.json`).
- **Test:** trên dữ liệu tổng hợp, xác suất sau hiệu chỉnh nằm trong [0,1] và Brier không tăng quá 5 %.

### 2.6 Test cho huấn luyện và chia dữ liệu
- **Tạo** `tests/conftest.py` với fixture `synthetic_frame` (500–2000 dòng cùng schema, tỷ lệ hỏng ~3,5 %).
- **Tạo** `tests/test_splits.py` (không giao nhau, stratify sai số < 0,5 điểm %, tái lập theo seed) và `tests/test_train.py` (artifact đủ, schema `metrics.json`, tái lập hai lần chạy).
- **Tạo** `src/predictive_maintenance/synthetic.py` sinh dữ liệu giả (dùng lại ở CI, pha 4).
- **Kiểm chứng:** `pytest --cov=predictive_maintenance` ≥ 80 %.

### 2.7 So sánh trước/sau
- Chạy `dvc metrics diff` giữa baseline và pha 2; chép bảng vào `reports/phase2_comparison.md`.
- Ghi nhận trung thực nếu mô hình thắng đổi (ví dụ RF thắng XGBoost) hoặc recall giảm.

### 2.8 Cập nhật báo cáo
- Chạy `python -m predictive_maintenance.report`, rồi `python latex-report/generate_assets.py`.
- Sửa các chương `05_modeling.tex`, `07_results.tex` và README ở những chỗ ghi số cũ; thêm đoạn nói về CV và khoảng tin cậy.
- Biên dịch lại PDF (`latex-report/build.ps1` hoặc `latexmk` trên WSL nếu đã cài).
- **Kiểm chứng:** `grep -rn "0,825\|0,794" latex-report README.md` không còn số cũ không có chú thích.

**Xong pha 2 khi:** `metrics.json` có CV mean/std, CI 95 % cho test, Brier trước/sau; coverage ≥ 80 %; báo cáo khớp số mới.

---

## PHA 3 — Truy vết và đóng gói model (ước tính 1 ngày)

### 3.1 Model bundle có metadata
- **Tạo** `package.py`: ghi `artifacts/model.joblib` (model, threshold, features) và `artifacts/model_card.json` (version = `<git_sha[:8]>-<data_md5[:8]>`, phiên bản sklearn/xgboost, khoảng giá trị đặc trưng từ tập train, metrics).
- Thêm stage `package` vào `dvc.yaml`, `outs: [artifacts/model_card.json]`.
- **Test:** model card chứa đủ khoá; `features` trùng `FEATURES`.

### 3.2 MLflow truy vết đầy đủ
- **Sửa** `train.py`: `mlflow.set_tags({git_sha, data_md5})`; `log_params` toàn bộ `params.yaml` (phẳng hoá); `mlflow.sklearn.log_model` kèm `signature` và `input_example`; đăng ký vào Registry `predictive-maintenance`, gán alias `champion`.
- Nếu working tree bẩn (có thay đổi chưa commit), gắn tag `git_dirty=true`.
- **Kiểm chứng:** `mlflow ui` → run có tag, Registry có phiên bản, `mlflow.pyfunc.load_model("models:/predictive-maintenance@champion")` dự đoán được.

### 3.3 Kiểm tra hợp lệ khi nạp
- **Tạo** `src/predictive_maintenance/bundle.py` với `ModelBundle.load(path)`: kiểm tra `features`, kiểm tra phiên bản sklearn khớp (lệch minor → cảnh báo, lệch major → lỗi).
- **Sửa** `api.py` dùng `ModelBundle`.
- **Test:** bundle sai features → `/ready` trả 503 kèm lý do.

**Xong pha 3 khi:** từ `model_version` trong phản hồi API truy ra đúng commit, hash dữ liệu và run MLflow; bundle lệch schema bị từ chối.

---

## PHA 4 — Vận hành, giám sát, CI (ước tính 1,5 ngày)

### 4.1 Nâng cấp API
- **Sửa** `api.py`: `lifespan` nạp model; `GET /health` (liveness), `GET /ready` (model hợp lệ); `POST /predict` thêm `model_version`, `out_of_range`; `POST /predict/batch` giới hạn 1.000 dòng.
- Log JSON mỗi request (request id, độ trễ, xác suất, quyết định) bằng middleware.
- `GET /metrics` (prometheus-client): `predictions_total{decision}`, `request_latency_seconds`.
- **Test** `tests/test_api_integration.py`: nạp model thật từ fixture session; kiểm tra batch, out-of-range, 503 thiếu artifact, định dạng `/metrics`.

### 4.2 Giám sát nâng cao
- **Sửa** `monitor.py`: thêm PSI (10 bin theo phân vị của reference), ngưỡng `psi_threshold` từ params.
- **Sửa** `train.py`/`package.py`: lưu `artifacts/reference_scores.csv` (điểm dự đoán OOF) và `reference_meta.json` (`model_version`).
- `monitor.py` so sánh phân phối điểm của lô mới (KS) và tỷ lệ cảnh báo; từ chối so sánh nếu `model_version` khác (cờ `--force` để bỏ qua).
- Log báo cáo vào MLflow experiment `monitoring`.
- **Test:** PSI = 0 với cùng phân phối, > 0,2 với lô lệch (`simulate --drift`).

### 4.3 docker-compose
- **Tạo** `docker-compose.yml`: dịch vụ `api` (mount `artifacts` read-only) và `mlflow` (UI trên cổng 5000, mount `mlflow.db`).
- **Kiểm chứng:** `docker compose up -d` rồi `curl localhost:8000/ready`.

### 4.4 CI/CD
- **Viết lại** `.github/workflows/ci.yml` gồm ba job (spec 3.10): `lint-test` (ruff + pytest cov), `pipeline-smoke` (dữ liệu tổng hợp → train → report), `docker` (build + smoke `/health` và `/predict`).
- **Tạo** `ruff` config trong `pyproject.toml`, `.pre-commit-config.yaml`, `.github/dependabot.yml`.
- Job lịch tuần chạy `dvc repro` với dữ liệu UCI thật.
- **Kiểm chứng:** mở PR thử, cả ba job xanh; cố ý làm hỏng một test để thấy CI đỏ rồi hoàn tác.

### 4.5 Sinh `requirements-api.txt` từ `pyproject.toml`
- Dùng `uv pip compile pyproject.toml -o requirements-api.txt` (hoặc `pip-compile`) trong `make lock`; CI kiểm tra file không lệch (`make lock && git diff --exit-code`).

### 4.6 Hoàn thiện tài liệu
- **Tạo** `MODEL_CARD.md` (sinh từ `model_card.json`), `CONTRIBUTING.md` ngắn, cập nhật README với kiến trúc mới và sơ đồ `dvc dag --md`.

**Xong pha 4 khi:** CI xanh ba job; `/metrics` có số liệu; monitor báo drift cả điểm dự đoán; `docker compose up` chạy được toàn bộ.

---

## Tổng hợp rủi ro khi triển khai

| Rủi ro | Cách giảm |
|---|---|
| Thời gian train tăng (CV 15 lần × tune) | Đặt `n_iter` nhỏ, `n_jobs=-1`; thêm `params.fast: true` cho CI dùng 2 fold |
| Mô hình thắng đổi so với báo cáo cũ | Chủ động ghi vào bước 2.7–2.8, không giấu |
| `dvc repro` trên máy khác ra số khác (BLAS, phiên bản) | Cố định pin; test tái lập cho phép sai số 1e-6 |
| Nested CV quá chậm | Phương án B: tune trên một fold rồi cố định (đã nêu ở 2.4) |
| Hiệu chỉnh làm xấu mô hình khi ít ca dương | Quyết định tự động theo Brier (2.5) |
| Đổi `requires-python` làm hỏng người dùng 3.11 | Ghi chú trong README; chấp nhận vì môi trường thực tế là 3.12 |

## Danh sách kiểm tra cuối (Definition of Done)

- [ ] `make setup && dvc repro && make test` xanh trên bản clone mới
- [ ] `dvc pull` phục hồi dữ liệu và artifact từ remote
- [ ] `metrics.json` có CV mean/std, CI 95 %, Brier, `threshold_source`
- [ ] API trả `model_version`; version truy ra commit + data hash + MLflow run
- [ ] CI 3 job xanh; coverage ≥ 80 %; ruff sạch
- [ ] Docker chạy không root, `healthy`, smoke test qua
- [ ] Monitor có PSI và drift điểm dự đoán
- [ ] README, báo cáo LaTeX và `MODEL_CARD.md` khớp số liệu mới

---

## PHỤ LỤC — Đối chiếu với slide môn học (`OneDrive_1_8-12-2026.zip`, 22 file)

Đã đọc các bài: Reproducibility (2_1), Configuration (2_3), Debugging ML (3_1), Unit testing (4_1_1), CI (4_1), GitHub Actions (4_2), Pre-commit (4_2), Auto Docker (4_2), Continuous ML/CML (4_2), Deployment (6_2), Monitoring (7). Các bài Docker, Cloud, Scaling, Big data chỉ liếc qua.

### Đã khớp với dự án (pha 1–2)
| Slide | Dự án |
|---|---|
| Reproducibility level 1: cấu hình đưa vào file, có version control | `params.yaml` + DVC `params:` (thay cho Hydra; cùng ý tưởng, ít phụ thuộc hơn) |
| Reproducibility level 2: quản lý gói/môi trường | `pyproject.toml` pin phiên bản, `.venv`, Docker |
| Data testing, model testing, training testing | `test_data.py`, `test_validate.py`, `test_train.py`, `test_pipeline_end_to_end.py` |
| Seed everything | `seed` trong `params.yaml`, test tái lập |
| Coverage | `pytest-cov`, 87% |

### Việc nên bổ sung (đã có trong pha 3–4 hoặc mới)
| # | Từ slide | Việc làm | Pha |
|---|---|---|---|
| S1 | Pre-commit | `.pre-commit-config.yaml` (ruff, trailing-whitespace, end-of-file-fixer, check-yaml, check-added-large-files); chạy `pre-commit run --all-files` | 4 (đã có ở 4.4) |
| S2 | GitHub Actions: matrix + cache | Matrix Python 3.12/3.13 × ubuntu/windows; `cache: pip`; so sánh thời gian có/không cache | 4 |
| S3 | GitHub Actions: coverage | Upload coverage (Codecov hoặc artifact), đặt ngưỡng `--cov-fail-under=80` | 4 |
| S4 | Branch protection | Bắt buộc CI xanh trước khi merge vào `main` (cấu hình trên GitHub, không phải code) | 4 |
| S5 | Auto Docker | Workflow build và push image lên GHCR/Docker Hub, tag bằng `$GITHUB_SHA`, secrets cho token; thêm bước `docker run` + smoke test | 4 (mở rộng 4.4) |
| S6 | CML | Workflow chạy train trên PR (dữ liệu tổng hợp) và comment bảng `dvc metrics diff` + hình `model_evaluation.png` lên PR | 4 (mới) |
| S7 | Debugging ML: overfit một batch nhỏ | Test: huấn luyện trên ~50 dòng, AP train ≈ 1; nếu không thì pipeline có lỗi | 3 (mới, rẻ) |
| S8 | Unit testing: `parametrize`, `hypothesis` | Parametrize theo `Type` và theo từng mô hình; hypothesis cho `MachineReading` | 3–4 |
| S9 | Debugging: cProfile | Đo thời gian suy luận và đặt ngân sách độ trễ (ví dụ p95 < 50 ms cho một bản ghi) trong test hiệu năng | 4 |
| S10 | Deployment: batch vs online | Đã có `/predict/batch` (4.1); thêm CLI `predict_batch` đọc CSV, ghi CSV để dùng không cần HTTP | 4 |
| S11 | Monitoring: 3 nhóm số liệu (vận hành, dự đoán, đặc trưng) | Vận hành: `/metrics` (độ trễ, thông lượng); dự đoán: drift điểm + tỷ lệ cảnh báo (4.2); đặc trưng: PSI + KS (đã có KS) | 4 |
| S12 | Monitoring: schema bằng pydantic, cảnh báo, dashboard | Giữ schema trong `MachineReading`; thêm ngưỡng cảnh báo gửi qua log/webhook; tùy chọn Grafana đọc `/metrics` | 4 (tùy chọn) |
| S13 | Reproducibility: ghi lại phần cứng/môi trường | `model_card.json` ghi phiên bản Python, thư viện, hệ điều hành, CPU | 3 |
| S14 | Documentation (bài 11) | Chưa đọc kỹ; cân nhắc docstring + mkdocs nếu bài yêu cầu | sau |

Ghi chú: S1–S4 và S11–S12 trùng ý với kế hoạch gốc; S5–S10 và S13 là bổ sung mới. Slide dùng Hydra cho cấu hình; dự án giữ `params.yaml` vì DVC theo dõi trực tiếp (`dvc params diff`, `dvc exp`). Nếu giảng viên yêu cầu Hydra, có thể thêm một lớp mỏng đọc `params.yaml` qua OmegaConf mà không đổi DVC.
