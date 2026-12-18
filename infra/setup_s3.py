"""Tạo S3 bucket: private, SSE-S3, tag Project/Owner, 4 thư mục code/ outputs/ videos/ reports/.

    python infra/setup_s3.py --owner 24110045
"""
import argparse

from botocore.exceptions import ClientError

from common import bucket_name, get_account_id, get_region, get_session, tag_list

FOLDERS = ["code/", "outputs/", "videos/", "reports/"]


def step(label, fn):
    try:
        fn()
        print(f"[OK]   {label}")
    except ClientError as e:
        print(f"[WARN] {label}: {e.response['Error']['Code']} - {e.response['Error']['Message']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=None)
    ap.add_argument("--owner", default="student", help="Giá trị tag Owner (vd: MSSV trưởng nhóm)")
    ap.add_argument("--bucket", default=None, help="Mặc định: rl-sagemaker-<account>-<region>")
    a = ap.parse_args(argv)

    region = get_region(a.region)
    sess = get_session(region)
    acct = get_account_id(sess)
    bucket = a.bucket or bucket_name(acct, region)
    s3 = sess.client("s3")
    print(f"Account: {acct} | Region: {region} | Bucket: {bucket}")

    try:
        s3.head_bucket(Bucket=bucket)
        print("[OK]   Bucket đã tồn tại, bỏ qua bước tạo")
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        kwargs = {"Bucket": bucket}
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
        print("[OK]   Đã tạo bucket")

    step("Chặn public access", lambda: s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True,
            "BlockPublicPolicy": True, "RestrictPublicBuckets": True,
        }))
    step("Mã hóa SSE-S3 (AES256)", lambda: s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}))
    step("Gắn tag Project/Owner", lambda: s3.put_bucket_tagging(
        Bucket=bucket, Tagging={"TagSet": tag_list(a.owner)}))
    for f in FOLDERS:
        step(f"Tạo thư mục {f}", lambda f=f: s3.put_object(Bucket=bucket, Key=f, Body=b""))

    print(f"\nXong. Dùng bucket: s3://{bucket}/")


if __name__ == "__main__":
    main()
