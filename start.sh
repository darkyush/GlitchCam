#!/bin/bash
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
    echo "در حال ساخت محیط مجازی و نصب پیش‌نیازها..."
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
fi
echo "در حال اجرای برنامه..."
.venv/bin/python main.py
