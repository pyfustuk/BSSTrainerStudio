# -*- coding: utf-8 -*-
"""
team_sync.py — Git-подібна командна синхронізація BSSTrainer Studio v2.4 без конфліктів:
  * Окремі папки даних на Google Диску:
      <BSS_Dataset>/team_labels/<nick>/
      <BSS_Dataset>/team_weights/<nick>_best.pt, <nick>_vN.pt, <nick>_meta.json
  * НЕПЕРЕЗАПИСУВАНА історія комітів (кожен коміт — окремий крихітний JSON):
      <BSS_Dataset>/team_commits/<ts>_<nick>_<kind>.json
    Тому двоє людей можуть працювати одночасно — 0 конфліктів і 0 втрачених комітів!
  * Спільна нумерація версій (tag v1, v2, v3, v4, v5...) — бере max по локальній історії ТА хабу.
  * Візуальний граф гілок:
      - основна гілка main (жовта лінія + зелені теги v1/v2/v3/v4...)
      - особиста гілка кожного учасника (user/<nick>), з якої йде стрілка злиття у main!
  * Можливість повернутися (rollback) до будь-якого збереженого тега vN.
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
    if cfg:
        custom = str(cfg.get("shared_hub_dir", "") or "").strip()
        if custom and Path(custom).exists():
            return Path(custom)
        inc = str(cfg.get("gdrive_incoming", "") or "").strip()
        if inc and Path(inc).exists():
            return Path(inc).parent
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        if not root.exists():
            continue
        for md in ("Мой диск", "Мій диск", "My Drive", "Google Drive"):
            cand = root / md / "BSS_Dataset"
            if cand.exists():
                return cand
    return None


def _ensure_hub_dirs(hub):
    lbl_root = Path(hub) / "team_labels"
    wt_root = Path(hub) / "team_weights"
    cm_root = Path(hub) / "team_commits"
    for d in (lbl_root, wt_root, cm_root):
        d.mkdir(parents=True, exist_ok=True)
    return lbl_root, wt_root, cm_root


def append_commit(cfg, kind, branch, author, label, frames=0, hard=0, version="", map50=None, map95=None,
                  parents=None, pt_ref="", promoted=None):
    """
    Записує один коміт у локальний журнал (local_commits.jsonl) та у спільний хаб Google Диска
    (окремим файлом team_commits/<id>.json — нуль гонок!).
    """
    ts_ms = int(time.time() * 1000)
    nick = sanitize_nick(author or (cfg or {}).get("nick", "friend"))
    cid = f"{ts_ms}_{nick}_{kind}"
    if version:
        cid += f"_{version}"
    obj = {
        "id": cid,
        "ts": ts_ms,
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "kind": kind,  # "push" | "merge" | "train"
        "branch": branch,  # "main" | "user/<nick>"
        "author": nick,
        "label": label,
        "frames": int(frames or 0),
        "hard": int(hard or 0),
        "version": str(version or ""),
        "map50": round(float(map50), 4) if map50 is not None else None,
        "map95": round(float(map95), 4) if map95 is not None else None,
        "parents": list(parents or []),
        "pt_ref": str(pt_ref or ""),
        "promoted": promoted,
    }
    # Локальна копія (працює навіть офлайн)
    loc_dir = BASE_DIR / "team_commits_local"
    loc_dir.mkdir(parents=True, exist_ok=True)
    (loc_dir / f"{cid}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    hub = detect_shared_hub(cfg)
    if hub is not None:
        _, _, cm_root = _ensure_hub_dirs(hub)
        (cm_root / f"{cid}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return obj


def load_all_commits(cfg):
    """Збирає всі коміти (локальні + Google Диск), прибирає дублікати, сортує за часом."""
    merged = {}
    loc_dir = BASE_DIR / "team_commits_local"
    if loc_dir.exists():
        for p in loc_dir.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                merged[d["id"]] = d
            except Exception:
                continue
    hub = detect_shared_hub(cfg)
    if hub is not None:
        cm_root = Path(hub) / "team_commits"
        if cm_root.exists():
            for p in cm_root.glob("*.json"):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    merged[d["id"]] = d
                except Exception:
                    continue
    items = list(merged.values())
    items.sort(key=lambda c: (int(c.get("ts", 0)), c.get("id", "")))
    return items


def next_version_number(cfg):
    """Глобально-безпечний наступний номер моделі (v1, v2, v3, v4, v5...) без колізій із другом!"""
    max_n = 0
    hist_p = Path(cfg["weights_dir"]) / "history.json"
    if hist_p.exists():
        try:
            hist = json.loads(hist_p.read_text(encoding="utf-8"))
            for r in hist.get("runs", []):
                m = re.match(r"v(\d+)$", str(r.get("version", "")).strip())
                if m:
                    max_n = max(max_n, int(m.group(1)))
        except Exception:
            pass
    for c in load_all_commits(cfg):
        m = re.match(r"v(\d+)$", str(c.get("version", "")).strip())
        if m:
            max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def seed_local_history_commits(cfg):
    """Один раз переносить наявні v1/v2/v3 з history.json у граф комітів, щоб лінія росла від самого початку."""
    existing = load_all_commits(cfg)
    ex_vers = {c.get("version") for c in existing if c.get("kind") == "train"}
    hist_p = Path(cfg["weights_dir"]) / "history.json"
    if not hist_p.exists():
        return 0
    hist = json.loads(hist_p.read_text(encoding="utf-8"))
    nick = sanitize_nick(cfg.get("nick", "kvireeeesss"))
    added = 0
    base_ts = int(time.time() * 1000) - 3600 * 1000
    for i, r in enumerate(hist.get("runs", [])):
        ver = str(r.get("version", ""))
        if not ver or ver in ex_vers:
            continue
        ts_fake = base_ts + i * 600_000
        cid = f"{ts_fake}_{nick}_train_{ver}"
        obj = {
            "id": cid,
            "ts": ts_fake,
            "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(ts_fake / 1000)),
            "kind": "train",
            "branch": "main",
            "author": nick,
            "label": f"tag {ver}",
            "frames": int(r.get("train", 0)) + int(r.get("val", 0)),
            "hard": 0,
            "version": ver,
            "map50": round(float(r.get("map50", 0.0)), 4),
            "map95": round(float(r.get("map50_95", 0.0)), 4),
            "parents": [],
            "pt_ref": f"{ver}.pt",
            "promoted": bool(r.get("promoted")),
        }
        loc_dir = BASE_DIR / "team_commits_local"
        loc_dir.mkdir(parents=True, exist_ok=True)
        (loc_dir / f"{cid}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        hub = detect_shared_hub(cfg)
        if hub is not None:
            _, wt_root, cm_root = _ensure_hub_dirs(hub)
            (cm_root / f"{cid}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
            src_pt = Path(cfg["weights_dir"]) / f"{ver}.pt"
            if src_pt.exists():
                dst_pt = wt_root / f"{ver}.pt"
                if not dst_pt.exists():
                    shutil.copy2(src_pt, dst_pt)
        added += 1
    return added


def push_my_progress(cfg, only_verified=True):
    hub = detect_shared_hub(cfg)
    if hub is None:
        return False, "Не знайдено спільну папку BSS_Dataset на Google Диску.", {}
    lbl_root, wt_root, _cm_root = _ensure_hub_dirs(hub)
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
        if best_ver.startswith("v"):
            ver_src = Path(cfg["weights_dir"]) / f"{best_ver}.pt"
            if ver_src.exists() and not (wt_root / f"{best_ver}.pt").exists():
                shutil.copy2(ver_src, wt_root / f"{best_ver}.pt")

    wt_meta = {
        "nick": nick,
        "verified": len(ver_names),
        "hard_frames": len(he.get("frames", {})),
        "best_version": best_ver,
        "map50": round(m50, 4),
        "map50_95": round(m95, 4),
        "has_pt": best_pt.exists(),
        "updated": time.strftime("%Y-%m-%d %H:%M"),
        "updated_ts": int(time.time() * 1000),
    }
    (wt_root / f"{nick}_meta.json").write_text(json.dumps(wt_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (my_dir / "stats.json").write_text(json.dumps(wt_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if pushed > 0 or not any(c.get("kind") == "push" and c.get("author") == nick for c in load_all_commits(cfg)):
        lbl_txt = f"+{pushed}" if pushed > 0 else f"{len(ver_names)}"
        append_commit(
            cfg,
            kind="push",
            branch=f"user/{nick}",
            author=nick,
            label=f"{nick} ({lbl_txt})",
            frames=pushed if pushed > 0 else len(ver_names),
            hard=len(he.get("frames", {})),
            version=best_ver if best_ver != "—" else "",
            map50=m50 if best_pt.exists() else None,
            map95=m95 if best_pt.exists() else None,
            pt_ref=f"{nick}_best.pt" if best_pt.exists() else "",
        )
    return True, f"Відправлено «{nick}»: {len(ver_names)} перевірених (+{pushed} нових) у {hub}", wt_meta


def count_unpulled_team_frames(cfg):
    """Швидкий легкий підрахунок нових кадрів і нових моделей у колег (для зеленого індикатора!)."""
    hub = detect_shared_hub(cfg)
    if hub is None:
        return 0, 0
    lbl_root = hub / "team_labels"
    if not lbl_root.exists():
        return 0, 0
    my_nick = sanitize_nick(cfg.get("nick", "friend"))
    gd = Path(cfg["gold_dataset_dir"])
    local_tr = {p.name for p in (gd / "images/train").glob("*.*")} if (gd / "images/train").exists() else set()
    local_va = {p.name for p in (gd / "images/val").glob("*.*")} if (gd / "images/val").exists() else set()
    local_all = local_tr | local_va

    new_frames = 0
    new_models = 0
    wt_root = hub / "team_weights"
    hist_p = Path(cfg["weights_dir"]) / "history.json"
    my_best = -1.0
    if hist_p.exists():
        try:
            my_best = float(json.loads(hist_p.read_text(encoding="utf-8")).get("best_map50_95", -1.0))
        except Exception:
            pass

    for mate_dir in lbl_root.iterdir():
        if not mate_dir.is_dir():
            continue
        mate_nick = sanitize_nick(mate_dir.name)
        if mate_nick == my_nick:
            continue
        m_imgs = mate_dir / "images"
        if m_imgs.exists():
            for p in m_imgs.glob("*.*"):
                if p.suffix.lower() in (".jpg", ".png") and f"{mate_nick}__{p.name}" not in local_all:
                    new_frames += 1
        mp = wt_root / f"{mate_nick}_meta.json"
        if mp.exists():
            try:
                mm = json.loads(mp.read_text(encoding="utf-8"))
                if mm.get("has_pt") and float(mm.get("map50_95", -1.0)) > my_best + 0.002:
                    new_models += 1
            except Exception:
                pass
    return new_frames, new_models


def pull_team_progress(cfg):
    hub = detect_shared_hub(cfg)
    if hub is None:
        return False, "Не знайдено спільну папку BSS_Dataset на Google Диску.", {}
    lbl_root, _wt_root, _cm_root = _ensure_hub_dirs(hub)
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
        if m_cnt > 0:
            # Фіксуємо злиття гілки друга в основну лінію main!
            append_commit(
                cfg,
                kind="merge",
                branch="main",
                author=my_nick,
                label=f"merge {mate_nick} (+{m_cnt})",
                frames=m_cnt,
                parents=[f"user/{mate_nick}"],
            )
        mates.append({"nick": mate_nick, "new_frames": m_cnt})
    return True, f"Зібрано від команди: +{pulled} нових кадрів (учасників: {len(mates)}).", {"pulled": pulled, "mates": mates}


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


def pull_best_team_weights(cfg):
    """Знаходить найкращий .pt серед команди та безпечно копіює його в weights/best.pt (з бекапом)."""
    hub, rows = get_team_summary(cfg)
    if hub is None or not rows:
        return False, "У хабі команди ще немає моделей .pt."
    best_row = next((r for r in rows if r.get("has_pt")), None)
    if not best_row:
        return False, "Не знайдено жодного .pt у team_weights/."
    src = hub / "team_weights" / f"{sanitize_nick(best_row['nick'])}_best.pt"
    if not src.exists():
        return False, f"Файл {src.name} не знайдено."
    wdir = Path(cfg["weights_dir"])
    cur_best = wdir / "best.pt"
    if cur_best.exists():
        shutil.copy2(cur_best, wdir / "best_before_team_pull.pt")
    shutil.copy2(src, cur_best)
    return True, f"Завантажено найкращу модель команди: {best_row['nick']} ({best_row.get('best_version','?')}, mAP50={best_row.get('map50',0)*100:.1f}%, 50-95={best_row.get('map50_95',0)*100:.1f}%)"


def rollback_to_version(cfg, version_or_pt):
    """Безпечно повертає weights/best.pt до вибраної історичної версії (v1, v2, v3, v4...) з бекапом."""
    wdir = Path(cfg["weights_dir"])
    hub = detect_shared_hub(cfg)
    cand_name = version_or_pt if str(version_or_pt).endswith(".pt") else f"{version_or_pt}.pt"
    src = wdir / cand_name
    if not src.exists() and hub is not None:
        hsrc = hub / "team_weights" / cand_name
        if hsrc.exists():
            shutil.copy2(hsrc, src)
    if not src.exists():
        return False, f"Файл ваг {cand_name} не знайдено ні локально, ні на Google Диску."
    cur_best = wdir / "best.pt"
    if cur_best.exists():
        shutil.copy2(cur_best, wdir / "best_before_rollback.pt")
    shutil.copy2(src, cur_best)
    hist_p = wdir / "history.json"
    if hist_p.exists():
        hist = json.loads(hist_p.read_text(encoding="utf-8"))
        hist["best_version"] = Path(cand_name).stem
        for r in hist.get("runs", []):
            if r.get("version") == Path(cand_name).stem:
                hist["best_map50_95"] = r.get("map50_95", hist.get("best_map50_95", 0.0))
        hist_p.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, f"Активну модель best.pt повернуто до {cand_name}! (стара збережена як best_before_rollback.pt)"
