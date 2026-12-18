"""Kiểm tra thư viện + AWS credentials (Learner Lab)."""
import importlib

for name in ["gymnasium", "stable_baselines3", "boto3", "sagemaker", "moviepy", "torch"]:
    mod = importlib.import_module(name)
    print(f"[OK] {name:18s} {getattr(mod, '__version__', '')}")

import boto3
try:
    ident = boto3.client("sts").get_caller_identity()
    print("[OK] AWS identity:", ident["Arn"])
    print("     Region:", boto3.session.Session().region_name)
except Exception as e:  # noqa: BLE001
    print("[!!] Chưa gọi được AWS:", e)
    print("     -> Cấu hình credentials Learner Lab (xem README.md mục 2).")
