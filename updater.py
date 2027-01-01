# -*- coding: utf-8 -*-
"""
updater.py — безпечне автооновлення BSSTrainer Studio з GitHub (pyfustuk/BSSTrainerStudio).
  * Завантажує main.zip, перевіряє синтаксис УСІХ .py через py_compile,
    робить бекап у _backup_before_update/, НЕ чіпає config.json, staging/, gold_dataset/,
    weights/, runs/, .venv/, hard_examples.json та інші дані користувача!
  * При будь-якій помилці автоматично відкочує бекап.
"""
import io
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile

REPO = "pyfustuk/BSSTrainerStudio"
BRANCH = "main"
VERSION_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/version.json"
ZIP_URL = f"https://github.com/{REPO}/archive/refs/heads/{BRANCH}.zip"

UPDATE_ALLOW_EXTS = {".py", ".vbs", ".bat", ".ps1", ".md", ".json"}
PROTECTED_NAMES = {"config.json", "hard_examples.json", "mistakes_log.jsonl", "processed_registry.json"}
PROTECTED_DIRS = {
    "staging", "gold_dataset", "weights", "runs", ".venv", "_pip_cache", "_tmp",
    "_backup_before_update", ".git", "__pycache__", "team_commits_local",
}


def _parse_ver(v):
    parts = []
    for tok in str(v or "0").strip().lstrip("v").split("."):
        try:
            parts.append(int(tok))
        except Exception:
            parts.append(0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def get_local_version(base_dir):
    vp = Path(base_dir) / "version.json"
    if not vp.exists():
        return "0.0.0"
    try:
        return str(json.loads(vp.read_text(encoding="utf-8")).get("version", "0.0.0"))
    except Exception:
        return "0.0.0"


def check_for_update(base_dir, timeout_s=8):
    local_v = get_local_version(base_dir)
    try:
        bust_url = f"{VERSION_URL}?t={int(time.time())}"
        req = urllib.request.Request(bust_url, headers={"User-Agent": "BSSTrainerStudio-Updater", "Cache-Control": "no-cache", "Pragma": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        remote_v = str(data.get("version", "0.0.0"))
        return {
            "ok": True,
            "has_update": _parse_ver(remote_v) > _parse_ver(local_v),
            "local": local_v,
            "remote": remote_v,
            "notes": str(data.get("notes", "")),
            "error": "",
        }
    except Exception as exc:
        return {"ok": False, "has_update": False, "local": local_v, "remote": local_v, "notes": "", "error": str(exc)}


def apply_update(base_dir, on_status=None):
    base = Path(base_dir).resolve()
    backup_dir = base / "_backup_before_update"
    tmp_dir = Path(tempfile.mkdtemp(prefix="bsstr_upd_"))
    try:
        if on_status:
            on_status("Завантажую оновлення з GitHub...")
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "BSSTrainerStudio-Updater"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        if len(raw) < 2000:
            return False, "Архів оновлення порожній або пошкоджений.", ""

        if on_status:
            on_status("Перевіряю синтаксис файлів...")
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = zf.namelist()
            if not names:
                return False, "Порожній архів.", ""
            top_prefix = names[0].split("/")[0] + "/"
            staged = []
            for info in zf.infolist():
                if info.is_dir() or not info.filename.startswith(top_prefix):
                    continue
                rel = info.filename[len(top_prefix):]
                rel_parts = Path(rel).parts
                if not rel_parts or any(pt in PROTECTED_DIRS for pt in rel_parts):
                    continue
                fname = rel_parts[-1]
                if fname in PROTECTED_NAMES or Path(fname).suffix.lower() not in UPDATE_ALLOW_EXTS:
                    continue
                target = tmp_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))
                staged.append((rel, target))

        if not staged:
            return False, "Немає файлів для оновлення.", ""

        for rel, tp in staged:
            if tp.suffix.lower() == ".py":
                py_compile.compile(str(tp), doraise=True)

        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        backup_dir.mkdir(parents=True, exist_ok=True)
        applied = []
        try:
            for rel, tp in staged:
                dst = base / rel
                if dst.exists():
                    bk = backup_dir / rel
                    bk.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, bk)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tp, dst)
                applied.append(rel)
        except Exception as exc:
            for rel in applied:
                bk = backup_dir / rel
                dst = base / rel
                if bk.exists():
                    shutil.copy2(bk, dst)
            return False, f"Помилка під час заміни, виконано відкат: {exc}", ""

        new_v = get_local_version(base)
        return True, f"Оновлено до v{new_v}! Перезапускаю...", new_v
    except Exception as exc:
        return False, f"Помилка оновлення: {exc}", ""
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def restart_app(base_dir):
    vbs = Path(base_dir) / "start_trainer.vbs"
    if vbs.exists():
        subprocess.Popen(["wscript.exe", str(vbs)], cwd=str(base_dir))
