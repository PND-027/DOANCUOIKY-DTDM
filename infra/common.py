"""Hàm dùng chung cho các script AWS."""
import os
import sys

import boto3

ALLOWED_REGIONS = {"us-east-1", "us-west-2"}  # ràng buộc Learner Lab
PROJECT_TAG = "RL-Gymnasium-SageMaker"


def get_region(arg=None):
    region = (
        arg
        or os.environ.get("AWS_DEFAULT_REGION")
        or boto3.session.Session().region_name
        or "us-east-1"
    )
    if region not in ALLOWED_REGIONS:
        sys.exit(f"Region '{region}' không được phép. Chỉ dùng: {sorted(ALLOWED_REGIONS)}")
    return region


def get_session(region):
    return boto3.session.Session(region_name=region)


def get_account_id(sess):
    return sess.client("sts").get_caller_identity()["Account"]


def bucket_name(account_id, region):
    return f"rl-sagemaker-{account_id}-{region}"


def tag_list(owner):
    return [{"Key": "Project", "Value": PROJECT_TAG}, {"Key": "Owner", "Value": owner}]
