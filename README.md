🚀 نحوه نصب و اجرا (برای همه سیستم‌عامل‌ها)

پروژه را دانلود و از حالت فشرده خارج کنید. سپس ترمینال (یا CMD در ویندوز) را در پوشه اصلی پروژه باز کنید و دستورات زیر را به ترتیب اجرا کنید:
1. ساخت محیط مجازی (Virtual Environment)

    در لینوکس / مک:
    bash

    python3 -m venv .venv

    در ویندوز:
    bash

    python -m venv .venv

2. فعال‌سازی محیط مجازی

    در لینوکس / مک:
    bash

    source .venv/bin/activate

    در ویندوز (CMD):
    bash

    .venv\Scripts\activate

    (در ویندوز اگر از PowerShell استفاده می‌کنید، ممکن است نیاز به اجرای Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass داشته باشید)

3. نصب پیش‌نیازها
bash

pip install -r requirements.txt

4. اجرای برنامه
bash

python main.py

🛠️ ساختار پروژه
text

GlitchCam/
├── main.py               # فایل اصلی برنامه
├── glitchcam/            # ماژول‌های برنامه
├── requirements.txt      # لیست کتابخانه‌های مورد نیاز
└── README.md             # همین فایل

❓ عیب‌یابی

    خطای venv در لینوکس: دستور sudo apt install python3-venv را اجرا کنید.

    خطای pip یا کتابخانه‌ها: مطمئن شوید محیط مجازی فعال است (در ابتدای خط ترمینال عبارت (.venv) را می‌بینید).

    در ویندوز python شناخته نمی‌شود: پایتون را دوباره نصب کنید و تیک Add Python to PATH را بزنید.
