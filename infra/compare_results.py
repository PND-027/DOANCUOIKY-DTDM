"""Đối chiếu eval_logs.csv với CloudWatch Metrics và so sánh DQN vs PPO.

    python infra/download_results.py --job-name <JOB>   # tải từng job trước
    python infra/compare_results.py
"""
import csv
from datetime import timedelta
from pathlib import Path

from common import get_region, get_session


def main():
    sess = get_session(get_region())
    sm, cw = sess.client("sagemaker"), sess.client("cloudwatch")
    print("| Job | Timesteps | Reward cuối | Reward tốt nhất | Số điểm CSV/CW | Khớp |")
    print("|---|---|---|---|---|---|")
    for path in sorted(Path("results").glob("*/data/**/eval_logs.csv")):
        job = path.relative_to("results").parts[0]
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        r = [float(x["mean_reward"]) for x in rows]
        d = sm.describe_training_job(TrainingJobName=job)
        points = cw.get_metric_statistics(
            Namespace="/aws/sagemaker/TrainingJobs",
            MetricName="eval_mean_reward",
            Dimensions=[{"Name": "TrainingJobName", "Value": job}],
            StartTime=d["CreationTime"] - timedelta(minutes=5),
            EndTime=d["LastModifiedTime"] + timedelta(minutes=10),
            Period=300,
            Statistics=["SampleCount", "Minimum", "Maximum"],
        )["Datapoints"]
        n = int(sum(p["SampleCount"] for p in points))
        ok = (
            n == len(r)
            and abs(min(p["Minimum"] for p in points) - min(r)) <= 0.01
            and abs(max(p["Maximum"] for p in points) - max(r)) <= 0.01
        )
        print(f"| {job} | {rows[-1]['timesteps']} | {r[-1]:.2f} | {max(r):.2f} "
              f"| {len(r)}/{n} | {'OK' if ok else 'LỆCH'} |")


if __name__ == "__main__":
    main()
