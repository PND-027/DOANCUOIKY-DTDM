#!/usr/bin/env bash
# Chạy: bash setup.sh
set -e

echo "== 1. Kiểm tra Python =="
python3 --version
python3 -c "import sys; assert sys.version_info >= (3, 9), 'Cần Python >= 3.9'"

echo "== 2. Tạo venv =="
python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate        # Windows: venv\Scripts\activate

echo "== 3. Cài thư viện =="
pip install --upgrade pip
pip install -r requirements.txt

echo "== 4. Kiểm tra import =="
python check_setup.py
