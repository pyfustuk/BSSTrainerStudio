# -*- coding: utf-8 -*-
"""
gdrive_helper.py — автоматичне завантаження, перевірка підпису Google LLC та підключення
Google Drive for Desktop прямо з BSSTrainer Studio (без ручного пошуку інсталятора!).
"""
import os
from pathlib import Path
import string
import subprocess
import tempfile
import urllib.request

SHARED_ROOT_ID = "1mZLRgAU8jg0oNhB9M3vf1xMQE-Owj6-I"
SHARED_ROOT_URL = f"https://drive.google.com/drive/folders/{SHARED_ROOT_ID}"
SHARED_INCOMING_ID = "1dbUEyGyFdr5BAZcg6qOO93jIJjBcXTo3"
SHARED_INCOMING_URL = f"https://drive.google.com/drive/folders/{SHARED_INCOMING_ID}"
GOOGLE_DRIVE_SETUP_URL = "https://dl.google.com/drive-file-stream/GoogleDriveSetup.exe"

MY_DRIVE_NAMES = ("Мой диск", "Мій диск", "My Drive", "Google Drive")


def find_gdrive_fs_exe():
    for base in (
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ):
        root = Path(base) / "Google" / "Drive File Stream"
        if root.exists():
            hits = sorted(root.rglob("GoogleDriveFS.exe"), reverse=True)
            if hits:
                return str(hits[0])
    return ""


def detect_gdrive_root_and_hub():
    """Повертає (drive_root_str, bss_dataset_str)."""
    found_root = ""
    for letter in string.ascii_uppercase:
        drv = Path(f"{letter}:\\")
        if not drv.exists():
            continue
        for md in MY_DRIVE_NAMES:
            md_path = drv / md
            if md_path.exists():
                if not found_root:
                    found_root = str(md_path)
                hub = md_path / "BSS_Dataset"
                if hub.exists():
                    return str(md_path), str(hub)
    return found_root, ""


def probe_hub_status(cfg):
    """
    Повертає (state, title, detail):
      'ok' | 'needs_shortcut' | 'needs_login' | 'needs_install' | 'error'
    """
    saved = str(cfg.get("shared_hub_dir", "") or "").strip()
    root, auto_hub = detect_gdrive_root_and_hub()
    target = auto_hub or (saved if saved and Path(saved).exists() else "")

    if target and Path(target).exists():
        try:
            probe_f = Path(target) / ".bss_write_probe"
            probe_f.write_text("ok", encoding="utf-8")
            probe_f.unlink(missing_ok=True)
            cfg["shared_hub_dir"] = target
            inc = Path(target) / "incoming"
            if inc.exists():
                cfg["gdrive_incoming"] = str(inc)
            cfg["gdrive_gold_backup"] = str(Path(target) / "gold_dataset")
            return (
                "ok",
                "Google Диск підключено!",
                f"Спільна папка команди активна та готова до запису:\n{target}\n\n"
                "Тепер у «⇄ Команда (Git)» працює синхронізація кадрів, Git-граф і спільні версії моделей!",
            )
        except Exception as exc:
            return (
                "error",
                "Немає прав запису в папку",
                f"Папка знайдена ({target}), але Google Диск не дав записати тест:\n{exc}\n\n"
                "Переконайся, що власник видав твоїй Gmail-пошті права «Редактор».",
            )

    if root:
        return (
            "needs_shortcut",
            "Залишився 1 крок: додати ярлик BSS_Dataset",
            f"Google Диск знайдено ({root}), але ще немає ярлика BSS_Dataset!\n\n"
            "1. Скинь свою Gmail-пошту власнику, щоб отримати доступ.\n"
            "2. Натисни «Відкрити BSS_Dataset» нижче.\n"
            "3. У браузері: натисни на назву BSS_Dataset → «Організувати» → «Додати ярлик» → «Мій диск».\n"
            "4. Через кілька секунд цей статус сам стане ЗЕЛЕНИМ!",
        )

    if find_gdrive_fs_exe():
        return (
            "needs_login",
            "Google Диск встановлено — увійди у свій Gmail",
            "Програма Google Drive for Desktop вже є на твоєму ПК.\n\n"
            "Натисни «Запустити Google Диск» нижче та увійди у свою Gmail-пошту.\n"
            "Після входу статус оновиться сам!",
        )

    return (
        "needs_install",
        "Google Диск ще не встановлено",
        "Натисни «Встановити Google Диск» — програма САМА завантажить офіційний\n"
        "інсталятор Google (~263 МБ), перевірить цифровий підпис Google LLC і запустить його.\n\n"
        "Після встановлення просто увійди у свою Gmail-пошту (і скинь її власнику для доступу!).",
    )


def verify_google_signature(exe_path):
    cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    esc = str(exe_path).replace("'", "''")
    ps = f"$s = Get-AuthenticodeSignature -LiteralPath '{esc}'; Write-Output \"$($s.Status)|$($s.SignerCertificate.Subject)\""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20, creationflags=cf)
        out = (r.stdout or "").strip()
        if out.startswith("Valid|") and "google" in out.lower():
            return True, out
        return False, out or (r.stderr or "").strip()
    except Exception as exc:
        return False, str(exc)


def download_and_launch_gdrive(on_progress=None):
    exe = find_gdrive_fs_exe()
    if exe:
        if on_progress:
            on_progress("Запускаю Google Диск...", 0.5)
        try:
            subprocess.Popen([exe])
            return "needs_login", "Google Диск запущено", "Увійди у свою Gmail-пошту у вікні Google Диска — статус сам стане зеленим!"
        except Exception as exc:
            return "error", "Не вдалося запустити Google Диск", str(exc)

    dst = Path(tempfile.gettempdir()) / "GoogleDriveSetup.exe"
    try:
        req = urllib.request.Request(GOOGLE_DRIVE_SETUP_URL, headers={"User-Agent": "BSSTrainerStudio/2.4"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            last_p = -1
            with dst.open("wb") as fp:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    fp.write(chunk)
                    got += len(chunk)
                    if on_progress and total > 0:
                        pct = int(got * 100 / total)
                        if pct != last_p:
                            last_p = pct
                            on_progress(f"Завантажую Google Диск: {got / 1048576:.0f} / {total / 1048576:.0f} МБ ({pct}%)", got / total)
    except Exception as exc:
        dst.unlink(missing_ok=True)
        return "error", "Помилка завантаження Google Диска", str(exc)

    if not dst.exists() or dst.stat().st_size < 50 * 1024 * 1024:
        dst.unlink(missing_ok=True)
        return "error", "Файл завантажився не повністю", "Перевір інтернет та спробуй ще раз."
    with dst.open("rb") as fp:
        if fp.read(2) != b"MZ":
            dst.unlink(missing_ok=True)
            return "error", "Пошкоджений файл інсталятора", "Спробуй завантажити ще раз."

    if on_progress:
        on_progress("Перевіряю цифровий підпис Google LLC...", 0.99)
    ok_sig, sig_info = verify_google_signature(dst)
    if not ok_sig:
        dst.unlink(missing_ok=True)
        return "error", "Підпис Google LLC не підтверджено", f"Файл видалено з міркувань безпеки.\n{sig_info[:180]}"

    if on_progress:
        on_progress("Запускаю офіційний інсталятор Google Диска...", 1.0)
    try:
        os.startfile(str(dst))
        return "needs_login", "Інсталятор запущено!", "Заверши встановлення Google Диска та увійди у свою Gmail — статус сам оновиться!"
    except Exception as exc:
        return "error", "Не вдалося запустити інсталятор", str(exc)
