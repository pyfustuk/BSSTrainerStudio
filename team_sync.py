# -*- coding: utf-8 -*-
"""
team_sync.py — Git-подібна командна синхронізація BSSTrainer Studio без конфліктів!
  * Кожен учасник пише ТІЛЬКИ у власну гілку (папку) на спільному Google Диску:
      <BSS_Dataset>/team_labels/<nick>/   — перевірені кадри + YOLO .txt + hard_examples + stats.json
      <BSS_Dataset>/team_weights/<nick>_best.pt + <nick>_meta.json
  * Під час «Забрати прогрес команди» файли колег копіюються у власний gold_dataset
    із префіксом <teammate>__<file>, тож чужий і свій прогрес НІКОЛИ не затирають один одного!
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import string
import time

BASE_DIR = Path(__file__).resolve().parent


def sanitize_nick(raw, fallback="friend"):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    return s[:24] or fallback


def detect_shared_hub(cfg=None):
    """Автоматично знаходить папку BSS_Dataset на Google Диску (будь-яка літера та мова ОС)."""
    if cfg:
        custom = str(cfg.get("shared_hub_dir", "") or "").strip()
        if custom and Path(custom).exists():
            return Path(custom)
    # Спершу перевіряємо папку над gdrive_incoming
    if cfg:
        inc = str(cfg.get("gdrive_incoming", "") or "").strip()
        if inc and Path(inc).exists():
            return Path(inc).parent
    my_drive_names = ("Мой диск", "Мій диск", "My Drive", "Google Drive")
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        if not root.exists():
            continue
        for md in my_drive_names:
            cand = root / md / "BSS_Dataset"
            if cand.exists():
                return cand
    # Фолбек: локальна папка-хаб поруч (для офлайн-обміну флешкою/архівом)
    return None


def _ensure_hub_dirs(hub):
    lbl_root = Path(hub) / "team_labels"
    wt_root = Path(hub) / "team_weights"
    lbl_root.mkdir(parents=True, exist_ok=True)
    wt_root.mkdir(parents=True, exist_ok=True)
    return lbl_root, wt_root


def push_my_progress(cfg, only_verified=True):
    """
    Вивантажує ТІЛЬКИ ТВОЇ перевірені кадри, помилки та best.pt у твою ізольовану папку:
      <hub>/team_labels/<nick>/  та  <hub>/team_weights/<nick>_best.pt
    Чужі папки НІКОЛИ не чіпаються!
    """
    hub = detect_shared_hub(cfg)
    if hub is None:
        return False, "Не знайдено спільну папку BSS_Dataset на Google Диску. Вкажи шлях у налаштуваннях або підключи Google Диск.", {}
    lbl_root, wt_root = _ensure_hub_dirs(hub)
    nick = sanitize_nick(cfg.get("nick", "friend"))
    my_dir = lbl_root / nick
    my_imgs = my_dir / "images"
    my_lbls = my_dir / "labels"
    my_imgs.mkdir(parents=True, exist_ok=True)
    my_lbls.mkdir(parents=True, exist_ok=True)

    st = Path(cfg["staging_dir"])
    mp = st / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    he_path = BASE_DIR / "hard_examples.json"
    he = json.loads(he_path.read_text(encoding="utf-8")) if he_path.exists() else {"frames": {}}
    hist_path = Path(cfg["weights_dir"]) / "history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {"runs": []}

    pushed = 0
    ver_names = []
    # Копіюємо з staging (тільки verified)
    for fn, m in meta.items():
        if only_verified and not m.get("verified"):
            continue
        src_i = st / "images" / fn
        src_l = st / "labels" / f"{Path(fn).stem}.txt"
        if not src_i.exists():
            continue
        ver_names.append(fn)
        dst_i = my_imgs / fn
        dst_l = my_lbls / f"{Path(fn).stem}.txt"
        if not dst_i.exists() or dst_i.stat().st_size != src_i.stat().st_size:
            shutil.copy2(src_i, dst_i)
            pushed += 1
        if src_l.exists():
            shutil.copy2(src_l, dst_l)
        else:
            dst_l.write_text("", encoding="utf-8")

    # Копіюємо власний hard_examples.json
    if he_path.exists():
        shutil.copy2(he_path, my_dir / "hard_examples.json")

    best_pt = Path(cfg["weights_dir"]) / "best.pt"
    best_ver = hist.get("best_version") or "—"
    m50 = 0.0
    m95 = float(hist.get("best_map50_95", 0.0) or 0.0)
    for r in hist.get("runs", []):
        if r.get("version") == best_ver:
            m50 = float(r.get("map50", 0.0) or 0.0)
            m95 = float(r.get("map50_95", m95) or m95)
            break

    if best_pt.exists():
        dst_pt = wt_root / f"{nick}_best.pt"
        if not dst_pt.exists() or dst_pt.stat().st_mtime < best_pt.stat().st_mtime or dst_pt.stat().st_size != best_pt.stat().st_size:
            shutil.copy2(best_pt, dst_pt)

    wt_meta = {
        "nick": nick,
        "verified": len(ver_names),
        "hard_frames": len(he.get("frames", {})),
        "best_version": best_ver,
        "map50": round(m50, 4),
        "map50_95": round(m95, 4),
        "has_pt": best_pt.exists(),
        "updated": time.strftime("%Y-%m-%d %H:%M"),
    }
    (wt_root / f"{nick}_meta.json").write_text(json.dumps(wt_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (my_dir / "stats.json").write_text(json.dumps(wt_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, f"Відправлено прогрес «{nick}»: {len(ver_names)} перевірених ({pushed} нових файлів) у {hub}", wt_meta


def pull_team_progress(cfg):
    """
    Забирає перевірені кадри ВСІХ колег з <hub>/team_labels/<other>/ у власний gold_dataset
    з префіксом <other>__<filename> (0 конфліктів, 0 перезаписів твого прогресу!).
    """
    hub = detect_shared_hub(cfg)
    if hub is None:
        return False, "Не знайдено спільну папку BSS_Dataset на Google Диску.", {}
    lbl_root, _wt_root = _ensure_hub_dirs(hub)
    my_nick = sanitize_nick(cfg.get("nick", "friend"))
    gd = Path(cfg["gold_dataset_dir"])
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (gd / sub).mkdir(parents=True, exist_ok=True)
    val_ratio = float(cfg.get("val_ratio", 0.15))

    pulled = 0
    mates = []
    for mate_dir in sorted(lbl_root.iterdir()):
        if not mate_dir.is_dir():
            continue
        mate_nick = sanitize_nick(mate_dir.name)
        if mate_nick == my_nick:
            continue
        m_imgs = mate_dir / "images"
        m_lbls = mate_dir / "labels"
        if not m_imgs.exists():
            continue
        m_cnt = 0
        for img_p in sorted(list(m_imgs.glob("*.jpg")) + list(m_imgs.glob("*.png"))):
            pref_name = f"{mate_nick}__{img_p.name}"
            h = int(hashlib.md5(pref_name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            split = "val" if h < val_ratio else "train"
            dst_i = gd / "images" / split / pref_name
            dst_l = gd / "labels" / split / f"{Path(pref_name).stem}.txt"
            if not dst_i.exists() or dst_i.stat().st_size != img_p.stat().st_size:
                shutil.copy2(img_p, dst_i)
                pulled += 1
                m_cnt += 1
            src_l = m_lbls / f"{img_p.stem}.txt"
            if src_l.exists():
                shutil.copy2(src_l, dst_l)
            else:
                dst_l.write_text("", encoding="utf-8")
        mates.append({"nick": mate_nick, "new_frames": m_cnt})
    return True, f"Синхронізовано від команди: +{pulled} нових кадрів (учасників: {len(mates)}).", {"pulled": pulled, "mates": mates}


def get_team_summary(cfg):
    hub = detect_shared_hub(cfg)
    if hub is None:
        return None, []
    wt_root = hub / "team_weights"
    if not wt_root.exists():
        return hub, []
    rows = []
    for mp in sorted(wt_root.glob("*_meta.json")):
        try:
            rows.append(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            continue
    rows.sort(key=lambda r: float(r.get("map50_95", 0.0) or 0.0), reverse=True)
    return hub, rows


def pull_best_team_weights(cfg, target_nick):
    """Завантажує найкращі ваги колеги у weights/team_<nick>.pt (і копіює в best.pt ТІЛЬКИ якщо користувач підтвердив)."""
    hub = detect_shared_hub(cfg)
    if hub is None:
        return False, "Google Диск не знайдено."
    src = hub / "team_weights" / f"{sanitize_nick(target_nick)}_best.pt"
    if not src.exists():
        return False, f"Файл ваг {src.name} не знайдено."
    dst = Path(cfg["weights_dir"]) / f"team_{sanitize_nick(target_nick)}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True, f"Завантажено у {dst}"
