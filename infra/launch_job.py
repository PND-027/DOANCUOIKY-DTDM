"""Đóng gói code -> upload S3 code/ -> tạo SageMaker Training Job (CreateTrainingJob qua boto3).

Ví dụ:
    # chạy thử nhỏ, chờ kết quả
    python infra/launch_job.py --algo dqn --env-id CartPole-v1 --total-timesteps 5000 --owner 24110045 --wait
    # ma trận 2 thuật toán x 2 môi trường (chạy tuần tự để tránh vượt quota)
    python infra/launch_job.py --matrix --total-timesteps 50000 --owner 24110045
    # xem request mà không gọi AWS
    python infra/launch_job.py --dry-run
"""
import argparse
import json
import re
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

from botocore.exceptions import ClientError

from common import bucket_name, get_account_id, get_region, get_session, tag_list

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMAGE_URI = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.1.0-cpu-py310"
MATRIX = [
    ("dqn", "CartPole-v1"),
    ("ppo", "CartPole-v1"),
    ("dqn", "Acrobot-v1"),
    ("ppo", "Acrobot-v1"),
]
# Regex đọc từ dòng "[METRIC] timesteps=1000 eval_mean_reward=190.00 ..." trong src/train.py
METRIC_DEFINITIONS = [
    {"Name": "timesteps", "Regex": r"\[METRIC\].*? timesteps=([0-9]+)"},
    {"Name": "eval_mean_reward", "Regex": r"eval_mean_reward=(-?[0-9\.]+)"},
    {"Name": "eval_std_reward", "Regex": r"eval_std_reward=(-?[0-9\.]+)"},
    {"Name": "eval_mean_ep_length", "Regex": r"eval_mean_ep_length=(-?[0-9\.]+)"},
]


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    ap.add_argument("--env-id", default="CartPole-v1")
    ap.add_argument("--matrix", action="store_true", help="Chạy 2 thuật toán x 2 môi trường")
    ap.add_argument("--total-timesteps", type=int, default=50000)
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-freq", type=int, default=5000)
    ap.add_argument("--n-eval-episodes", type=int, default=5)
    ap.add_argument("--video-episodes", type=int, default=2)
    ap.add_argument("--region", default=None)
    ap.add_argument("--owner", default="student", help="Giá trị tag Owner")
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--role-arn", default=None, help="Mặc định: LabRole của account hiện tại")
    ap.add_argument("--instance-type", default="ml.c5.xlarge")
    ap.add_argument("--volume-gb", type=int, default=10)
    ap.add_argument("--max-runtime", type=int, default=3600, help="Giây, tối đa 3600")
    ap.add_argument("--wait", action="store_true", help="Chờ job xong (matrix luôn chờ)")
    ap.add_argument("--dry-run", action="store_true", help="In request, không gọi AWS")
    return ap.parse_args(argv)


def job_name(algo, env_id, seed):
    base = re.sub(r"[^a-z0-9-]", "-", f"rl-{algo}-{env_id}-s{seed}".lower())
    stamp = datetime.now(timezone.utc).strftime("%m%d-%H%M%S")
    return f"{base}-{stamp}"[:63].rstrip("-")


def package_code():
    """Tạo sourcedir.tar.gz gồm src/train.py và src/requirements.txt."""
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    path = build / "sourcedir.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        tar.add(ROOT / "src" / "train.py", arcname="train.py")
        tar.add(ROOT / "src" / "requirements.txt", arcname="requirements.txt")
    return path


def wait_for(sm, name, region):
    print(f"Console: https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/jobs/{name}")
    last = None
    while True:
        d = sm.describe_training_job(TrainingJobName=name)
        status, secondary = d["TrainingJobStatus"], d.get("SecondaryStatus")
        if (status, secondary) != last:
            print(f"[{datetime.now():%H:%M:%S}] {name}: {status} / {secondary}", flush=True)
            last = (status, secondary)
        if status in ("Completed", "Failed", "Stopped"):
            if status == "Failed":
                print("FailureReason:", d.get("FailureReason"))
            print(f"Billable seconds: {d.get('BillableTimeInSeconds')}")
            return status
        time.sleep(30)


def launch_one(a, sess, region, acct, bucket, role, algo, env_id):
    name = job_name(algo, env_id, a.seed)
    src = package_code()
    key = f"code/{name}/sourcedir.tar.gz"
    s3_uri = f"s3://{bucket}/{key}"

    hp = {
        # Script mode của SageMaker container
        "sagemaker_program": json.dumps("train.py"),
        "sagemaker_submit_directory": json.dumps(s3_uri),
        "sagemaker_region": json.dumps(region),
        "sagemaker_container_log_level": "20",
        # Tham số của train.py
        "algo": json.dumps(algo),
        "env-id": json.dumps(env_id),
        "total-timesteps": str(a.total_timesteps),
        "n-envs": str(a.n_envs),
        "seed": str(a.seed),
        "eval-freq": str(a.eval_freq),
        "n-eval-episodes": str(a.n_eval_episodes),
        "video-episodes": str(a.video_episodes),
    }
    request = {
        "TrainingJobName": name,
        "AlgorithmSpecification": {
            "TrainingImage": IMAGE_URI.format(region=region),
            "TrainingInputMode": "File",
            "MetricDefinitions": METRIC_DEFINITIONS,
        },
        "RoleArn": role,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/outputs/"},
        "ResourceConfig": {
            "InstanceType": a.instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": a.volume_gb,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": a.max_runtime},
        "HyperParameters": hp,
        "Tags": tag_list(a.owner),
    }

    if a.dry_run:
        print(f"--- DRY RUN: {name} ---")
        print(json.dumps(request, indent=2))
        with tarfile.open(src) as tar:
            print("sourcedir.tar.gz gồm:", tar.getnames())
        return "DryRun"

    try:
        sess.client("s3").upload_file(str(src), bucket, key)
    except (ClientError, Exception) as e:  # noqa: BLE001
        sys.exit(f"Upload S3 thất bại ({e}). Đã chạy 'python infra/setup_s3.py' chưa?")
    print(f"[OK] Đã upload code -> {s3_uri}")

    sm = sess.client("sagemaker")
    sm.create_training_job(**request)
    print(f"[OK] Đã tạo Training Job: {name}")
    print(f"     Output sẽ ở: s3://{bucket}/outputs/{name}/output/")
    print(f"     CloudWatch log group: /aws/sagemaker/TrainingJobs (stream bắt đầu bằng {name})")

    if a.wait or a.matrix:
        return wait_for(sm, name, region)
    return "Submitted"


def main(argv=None):
    a = parse_args(argv)
    if a.max_runtime > 3600:
        sys.exit("MaxRuntime không được vượt quá 3600 giây (yêu cầu đề tài).")
    region = get_region(a.region)
    sess = get_session(region)
    try:
        acct = get_account_id(sess)
    except Exception as e:  # noqa: BLE001
        if not a.dry_run:
            sys.exit(f"Không gọi được AWS ({e}). Dán lại credentials Learner Lab (README mục 2).")
        acct = "123456789012"
        print("[WARN] Không có credentials, dùng Account ID giả cho dry-run.")

    bucket = a.bucket or bucket_name(acct, region)
    role = a.role_arn or f"arn:aws:iam::{acct}:role/LabRole"
    print(f"Account: {acct} | Region: {region} | Bucket: {bucket} | Role: {role}")

    runs = MATRIX if a.matrix else [(a.algo, a.env_id)]
    results = []
    for algo, env_id in runs:
        status = launch_one(a, sess, region, acct, bucket, role, algo, env_id)
        results.append((algo, env_id, status))

    print("\n=== Tổng kết ===")
    for algo, env_id, status in results:
        print(f"{algo:4s} {env_id:14s} {status}")


if __name__ == "__main__":
    main()
