# Reinforcement Learning with Gymnasium on a SageMaker Training Job

## Cấu trúc dự án (Tuần 1–2)
| Đường dẫn | Công dụng |
|---|---|
| `src/train.py` | Train DQN/PPO (SB3 + Gymnasium), `CsvEvalCallback`, in `[METRIC]`, quay video `.mp4`, hỗ trợ `--n-envs` |
| `src/requirements.txt` | Dependencies cài trong SageMaker Script Mode container |
| `infra/common.py` | Cấu hình chung (`us-east-1`, bucket name, tags `Project`/`Owner`) |
| `infra/setup_s3.py` | Tạo S3 bucket (private, SSE-S3, tag, 4 thư mục `code/`, `outputs/`, `videos/`, `reports/`) |
| `infra/launch_job.py` | Đóng gói `src/` -> upload S3 -> tạo SageMaker Training Job (`ml.c5.xlarge`, `MaxRuntime <= 3600`) |
| `infra/download_results.py` | Tải `model.tar.gz` & `output.tar.gz`, kiểm tra `model.zip`, `eval_logs.csv`, `.mp4` |
| `infra/cleanup.py` | Dừng Training Job đang chạy (`rl-*`), tùy chọn xóa bucket cuối đợt |
| `docs/architecture.md` | Mô tả & sơ đồ kiến trúc hệ thống |
| `docs/worklog.md` | Nhật ký làm việc theo tuần |
| `docs/week2_report.md` | Mẫu báo cáo Tuần 2 |

## 1. Cài môi trường local
**Windows (PowerShell):**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python check_setup.py
```

**Linux / macOS:**
```bash
bash setup.sh
source venv/bin/activate
```

## 2. Credentials Learner Lab (mỗi lần Start Lab)
Vào *AWS Details -> AWS CLI -> Show*, dán vào `~/.aws/credentials` (có `aws_session_token`), và `~/.aws/config` gồm `region = us-east-1`.
Kiểm tra: `python check_setup.py`.

## 3. Test local (Tuần 2)
```powershell
python src/train.py --algo dqn --env-id CartPole-v1 --total-timesteps 5000 --seed 0
python src/train.py --algo ppo --env-id CartPole-v1 --total-timesteps 5000 --seed 0
```
Kết quả trong `output/`: `model/model.zip`, `eval_logs.csv`, `train_monitor.monitor.csv`, `videos/*.mp4`, `best_model/`, `eval_npz/`, `config.json`.

## 4. Chạy trên SageMaker (Tuần 2)
```powershell
# 1. Tạo S3 bucket (1 lần)
python infra/setup_s3.py --owner 24110045

# 2. Kiểm tra request không tốn tiền
python infra/launch_job.py --dry-run

# 3. Chạy thử 1 job nhỏ
python infra/launch_job.py --algo dqn --env-id CartPole-v1 --total-timesteps 5000 --owner 24110045 --wait

# 4. Chạy đủ ma trận 2 thuật toán x 2 môi trường (tuần tự)
python infra/launch_job.py --matrix --total-timesteps 50000 --owner 24110045

# 5. Tải & kiểm tra kết quả, đẩy video/CSV lên S3
python infra/download_results.py --job-name <TEN_JOB> --upload

# 6. Dọn dẹp cuối mỗi phiên
python infra/cleanup.py
```
