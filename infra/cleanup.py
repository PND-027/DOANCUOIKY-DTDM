"""Dọn tài nguyên sau mỗi phiên làm việc (kiểm soát chi phí Learner Lab).

    python infra/cleanup.py                       # dừng các Training Job đang chạy (tên bắt đầu bằng 'rl-')
    python infra/cleanup.py --delete-bucket --yes # xóa toàn bộ object + bucket (chỉ khi đã tải kết quả!)
"""
import argparse

from common import bucket_name, get_account_id, get_region, get_session


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=None)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--delete-bucket", action="store_true")
    ap.add_argument("--yes", action="store_true", help="Xác nhận xóa bucket")
    a = ap.parse_args(argv)

    region = get_region(a.region)
    sess = get_session(region)
    sm = sess.client("sagemaker")

    stopped = 0
    for page in sm.get_paginator("list_training_jobs").paginate(
        StatusEquals="InProgress", NameContains="rl-"
    ):
        for j in page["TrainingJobSummaries"]:
            sm.stop_training_job(TrainingJobName=j["TrainingJobName"])
            print(f"[OK] Đã gửi lệnh dừng: {j['TrainingJobName']}")
            stopped += 1
    print(f"Training job đang chạy đã dừng: {stopped}")

    if a.delete_bucket:
        bucket = a.bucket or bucket_name(get_account_id(sess), region)
        if not a.yes:
            raise SystemExit(f"Thêm --yes để xác nhận xóa s3://{bucket} và toàn bộ nội dung.")
        b = sess.resource("s3").Bucket(bucket)
        b.objects.all().delete()
        b.delete()
        print(f"[OK] Đã xóa bucket {bucket}")


if __name__ == "__main__":
    main()
