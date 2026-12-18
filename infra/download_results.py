"""Tải & kiểm tra output của một Training Job (model.zip, eval_logs.csv, .mp4).

    python infra/download_results.py --job-name rl-dqn-cartpole-v1-s0-1217-101010 --upload
--upload: đẩy video lên s3://bucket/videos/<job>/ và CSV/config lên s3://bucket/reports/<job>/
"""
import argparse
import tarfile
from pathlib import Path

from common import bucket_name, get_account_id, get_region, get_session


def safe_extract(tar_path, dest):
    dest = Path(dest).resolve()
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if not (dest / m.name).resolve().is_relative_to(dest):
                raise RuntimeError(f"Đường dẫn không an toàn trong tar: {m.name}")
        tar.extractall(dest)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-name", required=True)
    ap.add_argument("--region", default=None)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args(argv)

    region = get_region(a.region)
    sess = get_session(region)
    bucket = a.bucket or bucket_name(get_account_id(sess), region)
    s3 = sess.client("s3")
    base = Path(a.out) / a.job_name
    base.mkdir(parents=True, exist_ok=True)

    for tar_name, sub in [("model.tar.gz", "model"), ("output.tar.gz", "data")]:
        key = f"outputs/{a.job_name}/output/{tar_name}"
        local = base / tar_name
        s3.download_file(bucket, key, str(local))
        safe_extract(local, base / sub)
        print(f"[OK] {key} -> {base / sub}")

    # Kiểm tra file bắt buộc
    checks = {
        "model.zip": list((base / "model").rglob("model.zip")),
        "eval_logs.csv": list((base / "data").rglob("eval_logs.csv")),
        "video .mp4": list((base / "data").rglob("*.mp4")),
    }
    print("\n=== Kiểm tra output ===")
    for label, found in checks.items():
        print(f"{'[OK]  ' if found else '[THIẾU]'} {label}: {len(found)} file")

    if a.upload:
        for f in checks["video .mp4"]:
            s3.upload_file(str(f), bucket, f"videos/{a.job_name}/{f.name}")
        for pattern in ["eval_logs.csv", "train_monitor.monitor.csv", "config.json"]:
            for f in (base / "data").rglob(pattern):
                s3.upload_file(str(f), bucket, f"reports/{a.job_name}/{f.name}")
        print(f"[OK] Đã upload video -> videos/{a.job_name}/ và báo cáo -> reports/{a.job_name}/")


if __name__ == "__main__":
    main()
