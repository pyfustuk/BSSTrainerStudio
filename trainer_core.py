# -*- coding: utf-8 -*-
"""
trainer_core.py — ядро BSSTrainer Studio:
  * Умная нарезка видео (.mp4 / .zip из Google Диска / папка) с учётом реального FPS из manifest.json,
    лимитом бюджета кадров (--max-frames), удалением дублей (dHash) и размытия (Laplacian).
  * Пред-разметка:
      - холодный старт через открытый CV-детектор AntChallengeAI (token, ant, fire, mower);
      - Active Learning через текущий best.pt (автоматически сортирует спорные кадры в начало!).
  * «Золотое ядро» (gold_dataset/images|labels/{train,val}):
      - детерминированный split train/val (без утечки кадров между выборками);
      - очистка всего временного мусора (staging/) после сохранения/обучения.
  * Реальное обучение YOLOv8n (локально через .venv на диске D: с RTX 3050 или 1-клик Colab T4 .ipynb),
    честное версионирование weights/v1.pt, v2.pt... и повышение до best.pt ТОЛЬКО если mAP50-95 выше!
  * Экспорт ONNX напрямую в AntChallengeAI/models/ant_yolo.onnx.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import cv2
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
CFG_PATH = BASE_DIR / "config.json"
REGISTRY_PATH = BASE_DIR / "processed_registry.json"
HISTORY_PATH = BASE_DIR / "weights" / "history.json"
HARD_EXAMPLES_PATH = BASE_DIR / "hard_examples.json"
MISTAKES_LOG_PATH = BASE_DIR / "mistakes_log.jsonl"


def load_cfg():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    cfg.setdefault("nick", "friend")
    cfg.setdefault("shared_hub_dir", "")
    for k in ("gold_dataset_dir", "staging_dir", "weights_dir", "runs_dir", "ant_ai_dir", "ant_onnx_target", "ml_venv_python"):
        raw = str(cfg.get(k, "") or "").strip()
        if raw and not Path(raw).is_absolute():
            cfg[k] = str((BASE_DIR / raw).resolve())
    for k in ("gold_dataset_dir", "staging_dir", "weights_dir", "runs_dir"):
        Path(cfg[k]).mkdir(parents=True, exist_ok=True)
    return cfg


def save_cfg(cfg):
    CFG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def imread_unicode(path):
    p = Path(path)
    if not p.exists():
        return None
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img, jpg_quality=92):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(max(70, min(100, jpg_quality)))] if ext in (".jpg", ".jpeg") else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ok, enc = cv2.imencode(ext, img, params)
    if ok:
        enc.tofile(str(p))
    return ok


def dhash(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def blur_score(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def load_registry():
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"processed": {}}


def save_registry(reg):
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def source_key(path):
    p = Path(path)
    st = p.stat()
    return f"{p.name}:{st.st_size}"


def collect_sources(paths):
    """Разворачивает список файлов/папок в отсортированный список .mp4 и .zip."""
    out = []
    seen = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() in (".mp4", ".zip"):
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        elif p.is_dir():
            for ext in ("*.mp4", "*.zip"):
                for fp in sorted(p.rglob(ext)):
                    rp = str(fp.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        out.append(fp)
    return out


def _effective_fps_from_manifest(manifest_bytes_or_path, cap_fps):
    try:
        if isinstance(manifest_bytes_or_path, (bytes, bytearray)):
            m = json.loads(manifest_bytes_or_path.decode("utf-8", errors="ignore"))
        else:
            mp = Path(manifest_bytes_or_path)
            if not mp.exists():
                return float(cap_fps or 30.0), False
            m = json.loads(mp.read_text(encoding="utf-8"))
        dur = float(m.get("duration_s", 0.0) or 0.0)
        vf = int(m.get("video_frames", 0) or 0)
        if dur > 1.0 and vf > 5:
            return max(1.0, vf / dur), True
    except Exception:
        pass
    return float(cap_fps or 30.0), False


def slice_sources_to_staging(
    sources,
    cfg,
    max_frames=300,
    every_s=0.5,
    max_hamming=3,
    min_blur=35.0,
    jpg_quality=92,
    skip_processed=True,
    on_progress=None,
):
    """
    Нарезает выбранные .mp4/.zip в staging/images/ и пишет staging/meta.json.
    Из .zip видео временно распаковывается и сразу удаляется после нарезки.
    """
    staging = Path(cfg["staging_dir"])
    img_dir = staging / "images"
    lbl_dir = staging / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    meta_path = staging / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    reg = load_registry()

    all_srcs = collect_sources(sources)
    if skip_processed:
        todo = [s for s in all_srcs if source_key(s) not in reg.get("processed", {})]
    else:
        todo = list(all_srcs)

    if not todo:
        return {"ok": True, "kept": 0, "dups": 0, "blurry": 0, "skipped_sources": len(all_srcs), "message": "Все выбранные видео уже были обработаны раньше."}

    per_src_budget = max(1, int(np.ceil(max_frames / len(todo)))) if max_frames > 0 else 0
    total_kept = 0
    total_dups = 0
    total_blur = 0
    hashes = []

    # Инициализируем dHash из уже лежащих в staging кадров
    for ef in sorted(img_dir.glob("*.jpg"))[-120:]:
        im = imread_unicode(ef)
        if im is not None:
            hashes.append(dhash(im))

    for s_idx, src in enumerate(todo, 1):
        if max_frames > 0 and total_kept >= max_frames:
            break
        remaining_global = max_frames - total_kept if max_frames > 0 else 0
        src_cap = min(per_src_budget, remaining_global) if max_frames > 0 else 0

        if on_progress:
            on_progress(f"[{s_idx}/{len(todo)}] Сканую {src.name}...", (s_idx - 1) / len(todo), True)

        tmp_dir = None
        mp4_path = src
        manifest_src = src.parent / "manifest.json"
        stem_base = src.stem

        try:
            if src.suffix.lower() == ".zip":
                tmp_dir = Path(tempfile.mkdtemp(prefix="bss_vid_"))
                with zipfile.ZipFile(src, "r") as zf:
                    mp4s = [n for n in zf.namelist() if n.lower().endswith(".mp4")]
                    if not mp4s:
                        continue
                    mp4_member = mp4s[0]
                    info_m = zf.getinfo(mp4_member)
                    total_bytes = max(1, info_m.file_size)
                    target_mp4 = tmp_dir / Path(mp4_member).name
                    copied = 0
                    last_u = 0.0
                    with zf.open(mp4_member) as r, open(target_mp4, "wb") as w:
                        while True:
                            chunk = r.read(1024 * 1024)
                            if not chunk:
                                break
                            w.write(chunk)
                            copied += len(chunk)
                            now_t = time.monotonic()
                            if on_progress and (now_t - last_u >= 0.30 or copied >= total_bytes):
                                last_u = now_t
                                frac = ((s_idx - 1) + 0.25 * (copied / total_bytes)) / len(todo)
                                on_progress(
                                    f"[{s_idx}/{len(todo)}] Розпаковка {src.name}: {copied / 1048576:.0f}/{total_bytes / 1048576:.0f} МБ",
                                    frac,
                                    False,
                                )
                    mp4_path = target_mp4
                    mans = [n for n in zf.namelist() if n.lower().endswith("manifest.json")]
                    manifest_src = zf.read(mans[0]) if mans else Path("__none__")

            cap = cv2.VideoCapture(str(mp4_path))
            if not cap.isOpened():
                continue
            cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
            total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            eff_fps, from_man = _effective_fps_from_manifest(manifest_src, cap_fps)

            step = max(1, int(round(eff_fps * max(0.1, float(every_s)))))
            if src_cap > 0 and total_est > 0:
                budget_step = max(1, int(total_est // max(1, int(src_cap * 1.3))))
                step = max(step, budget_step)

            idx = 0
            src_kept = 0
            last_p = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    if src_cap > 0 and src_kept >= src_cap:
                        break
                    bscore = blur_score(frame) if min_blur > 0 else 999.0
                    if min_blur > 0 and bscore < min_blur:
                        total_blur += 1
                    else:
                        h = dhash(frame)
                        if any(int(np.count_nonzero(h != old)) <= max_hamming for old in hashes[-250:]):
                            total_dups += 1
                        else:
                            hashes.append(h)
                            ts_ms = int(idx / eff_fps * 1000)
                            fname = f"{stem_base[:42]}_{src_kept + 1:04d}_{ts_ms:07d}ms.jpg"
                            fpath = img_dir / fname
                            if imwrite_unicode(fpath, frame, jpg_quality=jpg_quality):
                                src_kept += 1
                                total_kept += 1
                                meta[fname] = {
                                    "source": src.name,
                                    "ts_ms": ts_ms,
                                    "blur": round(bscore, 1),
                                    "eff_fps": round(eff_fps, 2),
                                    "from_manifest": from_man,
                                    "uncertainty": 0.5,
                                    "bucket": "uncertain",
                                    "prelabeled": False,
                                    "verified": False,
                                }
                idx += 1
                now_t = time.monotonic()
                if on_progress and (now_t - last_p >= 0.30):
                    last_p = now_t
                    vid_frac = min(1.0, idx / max(1, total_est)) if total_est > 0 else 0.0
                    if src_cap > 0:
                        vid_frac = max(vid_frac, min(1.0, src_kept / src_cap))
                    base_p = 0.25 if src.suffix.lower() == ".zip" else 0.0
                    overall = ((s_idx - 1) + base_p + (1.0 - base_p) * vid_frac) / len(todo)
                    pct = int(round(vid_frac * 100))
                    on_progress(
                        f"[{s_idx}/{len(todo)}] Нарізка {pct}% • кадр {idx}/{total_est or '?'} • відібрано {total_kept}/{max_frames or '∞'} • дублі {total_dups} • мило {total_blur}",
                        overall,
                        False,
                    )
            cap.release()
            reg.setdefault("processed", {})[source_key(src)] = {
                "name": src.name,
                "kept": src_kept,
                "eff_fps": round(eff_fps, 2),
            }
        finally:
            if tmp_dir and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    save_registry(reg)
    if on_progress:
        on_progress(f"Готово: {total_kept} кадрів (дублі: {total_dups}, мило: {total_blur})", 1.0, True)
    return {
        "ok": True,
        "kept": total_kept,
        "dups": total_dups,
        "blurry": total_blur,
        "sources_processed": len(todo),
        "skipped_sources": len(all_srcs) - len(todo),
    }


def read_yolo_labels(label_path):
    """Возвращает [(cls_id, cx, cy, w, h), ...] в [0..1]."""
    lp = Path(label_path)
    if not lp.exists():
        return []
    boxes = []
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            try:
                c = int(float(parts[0]))
                cx, cy, w, h = (float(x) for x in parts[1:5])
                if 0.002 < w <= 1.0 and 0.002 < h <= 1.0:
                    boxes.append((c, cx, cy, w, h))
            except Exception:
                continue
    return boxes


def write_yolo_labels(label_path, boxes):
    lp = Path(label_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in boxes:
        c, cx, cy, w, h = item[0], item[1], item[2], item[3], item[4]
        cx = max(0.0, min(1.0, float(cx)))
        cy = max(0.0, min(1.0, float(cy)))
        w = max(0.002, min(1.0, float(w)))
        h = max(0.002, min(1.0, float(h)))
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    lp.write_text("\n".join(lines), encoding="utf-8")


def _box_meta_path(cfg, stem):
    d = Path(cfg["staging_dir"]) / "boxes_meta"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{stem}.json"


def read_rich_boxes(cfg, stem):
    """
    Повертає список dict: [{"cls", "cx", "cy", "w", "h", "source": "ai"|"user", "conf": float|None}].
    Якщо boxes_meta ще немає, мігрує з YOLO .txt (позначає source='ai').
    """
    mp = _box_meta_path(cfg, stem)
    if mp.exists():
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    lbl_p = Path(cfg["staging_dir"]) / "labels" / f"{stem}.txt"
    raw = read_yolo_labels(lbl_p)
    return [
        {"cls": int(c), "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h), "source": "ai", "conf": None}
        for c, cx, cy, w, h in raw
    ]


def write_rich_boxes(cfg, stem, rich_boxes):
    """Зберігає і YOLO .txt (чистий формат для навчання), і boxes_meta (AI червоний vs USER синій)."""
    mp = _box_meta_path(cfg, stem)
    cleaned = []
    for b in rich_boxes:
        cleaned.append({
            "cls": int(b["cls"]),
            "cx": round(max(0.0, min(1.0, float(b["cx"]))), 6),
            "cy": round(max(0.0, min(1.0, float(b["cy"]))), 6),
            "w": round(max(0.002, min(1.0, float(b["w"]))), 6),
            "h": round(max(0.002, min(1.0, float(b["h"]))), 6),
            "source": "user" if b.get("source") == "user" else "ai",
            "conf": round(float(b["conf"]), 3) if b.get("conf") is not None else None,
        })
    mp.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    lbl_p = Path(cfg["staging_dir"]) / "labels" / f"{stem}.txt"
    write_yolo_labels(lbl_p, [(b["cls"], b["cx"], b["cy"], b["w"], b["h"]) for b in cleaned])


def _iou(a, b):
    ax0, ay0 = a["cx"] - a["w"] * 0.5, a["cy"] - a["h"] * 0.5
    ax1, ay1 = a["cx"] + a["w"] * 0.5, a["cy"] + a["h"] * 0.5
    bx0, by0 = b["cx"] - b["w"] * 0.5, b["cy"] - b["h"] * 0.5
    bx1, by1 = b["cx"] + b["w"] * 0.5, b["cy"] + b["h"] * 0.5
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / max(1e-9, ua)


def load_hard_examples():
    if HARD_EXAMPLES_PATH.exists():
        try:
            return json.loads(HARD_EXAMPLES_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"frames": {}, "total_mistakes": 0}


def record_mistake_feedback(cfg, fname, initial_ai_boxes, final_boxes):
    """
    Порівнює початкові червоні рамки ШІ з фінальними (де користувач виправив/домалював сині).
    Запам'ятовує кадр як hard_example (під час навчання отримує x3 вагу!).
    """
    ai_init = [b for b in (initial_ai_boxes or []) if b.get("source", "ai") == "ai"]
    matched_ai = set()
    missed = 0
    recls = 0
    for fb in final_boxes:
        best_i, best_iou = -1, 0.0
        for i, ab in enumerate(ai_init):
            v = _iou(fb, ab)
            if v > best_iou:
                best_iou, best_i = v, i
        if best_i >= 0 and best_iou >= 0.35:
            matched_ai.add(best_i)
            if int(fb["cls"]) != int(ai_init[best_i]["cls"]):
                recls += 1
        elif fb.get("source") == "user":
            missed += 1
    false_pos = len(ai_init) - len(matched_ai)
    has_mistake = (false_pos > 0) or (missed > 0) or (recls > 0)
    if not has_mistake:
        return {"recorded": False, "false_pos": 0, "missed": 0, "reclassified": 0}

    he = load_hard_examples()
    he.setdefault("frames", {})[fname] = {
        "false_pos": false_pos,
        "missed": missed,
        "reclassified": recls,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    he["total_mistakes"] = int(he.get("total_mistakes", 0)) + 1
    HARD_EXAMPLES_PATH.write_text(json.dumps(he, ensure_ascii=False, indent=2), encoding="utf-8")

    rec = {"frame": fname, "false_pos": false_pos, "missed": missed, "reclassified": recls, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(MISTAKES_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"recorded": True, **rec}


def retry_predict_frame(cfg, image_path, attempt=0):
    """
    Кнопка «Спробувати знову»: проганяє РЕАЛЬНУ модель на одному кадрі з іншим порогом/масштабом/TTA.
    Повертає (ok, ai_boxes, desc).
    """
    best_pt = Path(cfg["weights_dir"]) / "best.pt"
    ip = Path(image_path)
    if not ip.exists():
        return False, [], "Кадр не знайдено."
    profiles = [
        {"conf": 0.30, "imgsz": 640, "augment": False, "label": "стандарт (conf 0.30)"},
        {"conf": 0.20, "imgsz": 640, "augment": True, "label": "TTA + нижчий поріг (conf 0.20)"},
        {"conf": 0.14, "imgsz": 960, "augment": False, "label": "детально 960px (conf 0.14)"},
        {"conf": 0.45, "imgsz": 640, "augment": True, "label": "строгий (conf 0.45 + TTA)"},
    ]
    prof = profiles[attempt % len(profiles)]
    env = check_ml_env(cfg)
    if best_pt.exists() and env.get("ultralytics"):
        py = get_ml_python(cfg)
        script = (
            "import json, sys\n"
            "from ultralytics import YOLO\n"
            "m = YOLO(sys.argv[1])\n"
            "r = m.predict(sys.argv[2], conf=float(sys.argv[3]), imgsz=int(sys.argv[4]), augment=(sys.argv[5]=='1'), verbose=False)[0]\n"
            "out = []\n"
            "if r.boxes is not None and len(r.boxes):\n"
            " for c, cf, (x, y, w, h) in zip(r.boxes.cls.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.xywhn.cpu().tolist()):\n"
            "  out.append({'cls': int(c), 'cx': round(x,6), 'cy': round(y,6), 'w': round(w,6), 'h': round(h,6), 'source': 'ai', 'conf': round(float(cf), 3)})\n"
            "print(json.dumps(out))\n"
        )
        try:
            txt = subprocess.check_output(
                [py, "-c", script, str(best_pt), str(ip), str(prof["conf"]), str(prof["imgsz"]), "1" if prof["augment"] else "0"],
                text=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            boxes = json.loads(txt.strip().splitlines()[-1])
            return True, boxes, f"best.pt • {prof['label']}: знайдено {len(boxes)}"
        except Exception as exc:
            return False, [], f"Помилка YOLO: {exc}"

    # Фолбек на CV-детектор до появи best.pt
    vis, cap_cfg = _load_ant_vision(cfg.get("ant_ai_dir", ""))
    if vis is None:
        return False, [], "Ще немає best.pt (навчи v1.pt)."
    bgr = imread_unicode(ip)
    if bgr is None:
        return False, [], "Не вдалося прочитати кадр."
    cl = float((cap_cfg or {}).get("crop_left", 0.02))
    cr = float((cap_cfg or {}).get("crop_right", 0.98))
    ct = float((cap_cfg or {}).get("crop_top", 0.10))
    cb = float((cap_cfg or {}).get("crop_bottom", 0.85))
    H, W = bgr.shape[:2]
    crop = bgr[int(H * ct):int(H * cb), int(W * cl):int(W * cr)]
    work_w = [800, 960, 640][attempt % 3]
    small = cv2.resize(crop, (work_w, max(64, int(crop.shape[0] * work_w / max(1, crop.shape[1])))), interpolation=cv2.INTER_AREA)
    st = vis.analyze(small, now=time.time())
    cls_to_id = {c: i for i, c in enumerate(cfg["classes"])}
    boxes = []
    for d in st.detections:
        if d.kind in ("token", "token_hi") and "token" in cls_to_id:
            cid = cls_to_id["token"]
        elif d.kind == "ant" and "ant" in cls_to_id:
            cid = cls_to_id["ant"]
        elif d.kind == "fire" and "fire" in cls_to_id:
            cid = cls_to_id["fire"]
        else:
            continue
        boxes.append({
            "cls": cid,
            "cx": round(cl + float(d.x) * (cr - cl), 6),
            "cy": round(ct + float(d.y) * (cb - ct), 6),
            "w": round(float(d.w) * (cr - cl), 6),
            "h": round(float(d.h) * (cb - ct), 6),
            "source": "ai",
            "conf": round(min(0.95, float(getattr(d, "score", 0.6)) / 2.2), 3),
        })
    return True, boxes, f"CV ({work_w}px, до навчання v1.pt): знайдено {len(boxes)}"


def _load_ant_vision(ant_ai_dir):
    """Подгружает существующий открытый CV-детектор AntChallengeAI для черновой разметки."""
    adir = Path(ant_ai_dir)
    if not (adir / "ant_vision.py").exists():
        return None, None
    if str(adir) not in sys.path:
        sys.path.insert(0, str(adir))
    import ant_vision  # noqa: E402
    cfg_y = {}
    cp = adir / "config.yaml"
    if cp.exists():
        cfg_y = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
    # Отключаем ONNX внутри пред-разметчика, чтобы брать чистые CV-гипотезы при холодном старте
    cfg_y.setdefault("vision", {})["onnx_model"] = "__none__"
    return ant_vision.AntVision(cfg_y, adir), cfg_y.get("capture", {})


def get_ml_python(cfg):
    vp = Path(cfg.get("ml_venv_python", ""))
    if vp.exists():
        return str(vp)
    return sys.executable


def check_ml_env(cfg):
    """Проверяет, установлены ли torch (CUDA?) и ultralytics в рабочем Python."""
    py = get_ml_python(cfg)
    code = (
        "import json\n"
        "res = {'python': '', 'torch': None, 'cuda': False, 'gpu': '', 'ultralytics': None, 'onnx': False}\n"
        "import sys; res['python'] = sys.executable\n"
        "try:\n"
        " import torch; res['torch'] = torch.__version__; res['cuda'] = bool(torch.cuda.is_available())\n"
        " if res['cuda']: res['gpu'] = torch.cuda.get_device_name(0)\n"
        "except Exception: pass\n"
        "try:\n"
        " import ultralytics; res['ultralytics'] = ultralytics.__version__\n"
        "except Exception: pass\n"
        "try:\n"
        " import onnx; res['onnx'] = True\n"
        "except Exception: pass\n"
        "print(json.dumps(res))\n"
    )
    try:
        out = subprocess.check_output([py, "-c", code], text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return json.loads(out.strip().splitlines()[-1])
    except Exception as exc:
        return {"python": py, "torch": None, "cuda": False, "gpu": "", "ultralytics": None, "onnx": False, "error": str(exc)}


def _emit(on_progress, msg, frac, log_line=True):
    if not on_progress:
        return
    try:
        on_progress(msg, frac, log_line)
    except TypeError:
        on_progress(msg, frac)


def prelabel_staging(cfg, mode="auto", on_progress=None):
    """
    Авторозмітка кадрів у staging/images (пропускає вже verified=True!):
      * 'yolo' — weights/best.pt (Active Learning: розділяє confident / uncertain / empty!).
      * 'cv'   — AntChallengeAI/ant_vision.py (холодний старт без .pt).
      * 'auto' — якщо є best.pt та ultralytics, бере 'yolo', інакше 'cv'.
    """
    staging = Path(cfg["staging_dir"])
    img_dir = staging / "images"
    lbl_dir = staging / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    meta_path = staging / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not imgs:
        return {"ok": False, "message": "У staging/images немає кадрів. Спочатку наріж відео."}

    todo_imgs = [p for p in imgs if not meta.get(p.name, {}).get("verified")]
    if not todo_imgs:
        return {"ok": True, "mode": "none", "frames": 0, "boxes": 0, "confident": 0, "uncertain": 0, "empty": 0, "message": "Усі кадри вже перевірено!"}

    best_pt = Path(cfg["weights_dir"]) / "best.pt"
    classes = cfg["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}

    use_mode = mode
    if use_mode == "auto":
        env = check_ml_env(cfg)
        use_mode = "yolo" if (best_pt.exists() and env.get("ultralytics")) else "cv"

    total_boxes = 0
    cnt_conf = cnt_unc = cnt_emp = 0

    if use_mode == "yolo" and best_pt.exists():
        py = get_ml_python(cfg)
        low_c = float(cfg.get("al_low_conf", 0.20))
        high_c = float(cfg.get("al_high_conf", 0.65))
        _emit(on_progress, f"Active Learning: прогін {len(todo_imgs)} кадрів через best.pt...", 0.1, True)
        todo_list_p = staging / "_todo_prelabel.json"
        todo_list_p.write_text(json.dumps([str(p) for p in todo_imgs], ensure_ascii=False), encoding="utf-8")
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from ultralytics import YOLO\n"
            "model = YOLO(sys.argv[1])\n"
            "imgs = [Path(x) for x in json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))]\n"
            "lbl_dir = Path(sys.argv[3]); low_c = float(sys.argv[4]); high_c = float(sys.argv[5])\n"
            "out = {}\n"
            "for p in imgs:\n"
            " r = model.predict(str(p), conf=low_c, verbose=False)[0]\n"
            " lines = []; rich = []; unc = 0.08; has_low = False\n"
            " if r.boxes is not None and len(r.boxes):\n"
            "  confs = r.boxes.conf.cpu().tolist(); clss = r.boxes.cls.cpu().tolist(); xywhn = r.boxes.xywhn.cpu().tolist()\n"
            "  for c, cf, (x, y, w, h) in zip(clss, confs, xywhn):\n"
            "   lines.append(f'{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}')\n"
            "   rich.append({'cls': int(c), 'cx': round(x,6), 'cy': round(y,6), 'w': round(w,6), 'h': round(h,6), 'source': 'ai', 'conf': round(float(cf), 3)})\n"
            "   if cf < high_c:\n"
            "    has_low = True\n"
            "    d = 1.0 - abs(cf - 0.48) * 2.0\n"
            "    if d > unc: unc = d\n"
            " bucket = 'empty' if not lines else ('uncertain' if has_low else 'confident')\n"
            " (lbl_dir / (p.stem + '.txt')).write_text('\\n'.join(lines), encoding='utf-8')\n"
            " out[p.name] = {'boxes': len(lines), 'uncertainty': round(float(unc), 3), 'bucket': bucket, 'rich': rich}\n"
            "print(json.dumps(out))\n"
        )
        try:
            res_txt = subprocess.check_output(
                [py, "-c", script, str(best_pt), str(todo_list_p), str(lbl_dir), str(low_c), str(high_c)],
                text=True,
                timeout=600,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            todo_list_p.unlink(missing_ok=True)
        info_map = json.loads(res_txt.strip().splitlines()[-1])
        for fn, st in info_map.items():
            # Переносимо YOLO .txt у boxes_meta з source='ai'
            total_boxes += st["boxes"]
            bkt = st["bucket"]
            if bkt == "confident":
                cnt_conf += 1
            elif bkt == "uncertain":
                cnt_unc += 1
            else:
                cnt_emp += 1
            entry = meta.setdefault(fn, {})
            entry["prelabeled"] = True
            entry["prelabel_src"] = "best.pt"
            entry["uncertainty"] = st["uncertainty"]
            entry["bucket"] = bkt
            # Заповнюємо boxes_meta червоними AI-рамками з реальним conf%
            stem_f = Path(fn).stem
            rich_b = st.get("rich")
            if rich_b is None:
                raw_b = read_yolo_labels(lbl_dir / f"{stem_f}.txt")
                rich_b = [{"cls": int(c), "cx": float(x), "cy": float(y), "w": float(w), "h": float(h), "source": "ai", "conf": None}
                          for c, x, y, w, h in raw_b]
            _box_meta_path(cfg, stem_f).write_text(json.dumps(rich_b, ensure_ascii=False, indent=2), encoding="utf-8")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        _emit(on_progress, f"Готово (best.pt): впевнені={cnt_conf}, спірні={cnt_unc}, порожні={cnt_emp}", 1.0, True)
        return {"ok": True, "mode": "yolo", "frames": len(todo_imgs), "boxes": total_boxes,
                "confident": cnt_conf, "uncertain": cnt_unc, "empty": cnt_emp}

    # Холодний старт через AntChallengeAI/ant_vision.py
    vis, cap_cfg = _load_ant_vision(cfg.get("ant_ai_dir", ""))
    if vis is None:
        return {"ok": False, "message": "AntChallengeAI/ant_vision.py не знайдено."}
    cl = float((cap_cfg or {}).get("crop_left", 0.02))
    cr = float((cap_cfg or {}).get("crop_right", 0.98))
    ct = float((cap_cfg or {}).get("crop_top", 0.10))
    cb = float((cap_cfg or {}).get("crop_bottom", 0.85))
    work_w = int((cap_cfg or {}).get("work_width", 800))

    last_p = 0.0
    for i, fp in enumerate(todo_imgs, 1):
        lbl_p = lbl_dir / f"{fp.stem}.txt"
        bgr = imread_unicode(fp)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        x0, x1 = int(W * cl), int(W * cr)
        y0, y1 = int(H * ct), int(H * cb)
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        scale = work_w / max(1, crop.shape[1])
        small = cv2.resize(crop, (work_w, max(64, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        st = vis.analyze(small, now=float(i) * 0.25)
        boxes = []
        for d in st.detections:
            if d.kind in ("token", "token_hi") and "token" in cls_to_id:
                cid = cls_to_id["token"]
            elif d.kind == "ant" and "ant" in cls_to_id:
                cid = cls_to_id["ant"]
            elif d.kind == "fire" and "fire" in cls_to_id:
                cid = cls_to_id["fire"]
            else:
                continue
            fcx = cl + float(d.x) * (cr - cl)
            fcy = ct + float(d.y) * (cb - ct)
            fw = float(d.w) * (cr - cl)
            fh = float(d.h) * (cb - ct)
            boxes.append((cid, fcx, fcy, fw, fh))
        rich_cv = [
            {"cls": int(cid), "cx": float(fcx), "cy": float(fcy), "w": float(fw), "h": float(fh), "source": "ai", "conf": None}
            for cid, fcx, fcy, fw, fh in boxes
        ]
        write_rich_boxes(cfg, fp.stem, rich_cv)
        total_boxes += len(boxes)
        # На холодному старті CV-евристика не дає 100% гарантії, тому кадри з рамками -> 'uncertain' на швидку перевірку
        bkt = "uncertain" if (boxes or st.rewards_open) else "empty"
        if bkt == "uncertain":
            cnt_unc += 1
        else:
            cnt_emp += 1
        entry = meta.setdefault(fp.name, {})
        entry["prelabeled"] = True
        entry["prelabel_src"] = "ant_vision_cv"
        entry["uncertainty"] = 0.85 if st.rewards_open else (0.65 if boxes else 0.28)
        entry["bucket"] = bkt
        now_t = time.monotonic()
        if on_progress and (now_t - last_p >= 0.25 or i == len(todo_imgs)):
            last_p = now_t
            pct = int(round(i * 100 / len(todo_imgs)))
            _emit(on_progress, f"Авторозмітка CV {pct}% • {i}/{len(todo_imgs)} • рамок: {total_boxes}", i / len(todo_imgs), i == len(todo_imgs))

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "mode": "cv", "frames": len(todo_imgs), "boxes": total_boxes,
            "confident": cnt_conf, "uncertain": cnt_unc, "empty": cnt_emp}


def write_data_yaml(cfg):
    gd = Path(cfg["gold_dataset_dir"])
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (gd / sub).mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(gd).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(cfg["classes"])},
    }
    yp = gd / "data.yaml"
    yp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return yp


def promote_staging_to_gold(cfg, only_verified=True):
    """Переносить перевірені кадри зі staging у компактне «золоте ядро» (85/15 + oversample помилок у train)."""
    staging = Path(cfg["staging_dir"])
    img_dir = staging / "images"
    lbl_dir = staging / "labels"
    meta_path = staging / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    he = load_hard_examples().get("frames", {})
    oversample = max(1, int(cfg.get("hard_oversample", 3)))
    gd = Path(cfg["gold_dataset_dir"])
    write_data_yaml(cfg)

    val_ratio = float(cfg.get("val_ratio", 0.15))
    # Прибираємо старі копії hard*_ щоб не накопичувався дубльований шум при зміні hard_oversample
    for old_h in list((gd / "images" / "train").glob("hard*_*")):
        old_h.unlink(missing_ok=True)
    for old_h in list((gd / "labels" / "train").glob("hard*_*")):
        old_h.unlink(missing_ok=True)
    added = 0
    hard_added = 0
    for fp in sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))):
        if only_verified and not meta.get(fp.name, {}).get("verified"):
            continue
        lp = lbl_dir / f"{fp.stem}.txt"
        h = int(hashlib.md5(fp.name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "val" if h < val_ratio else "train"
        dst_img = gd / "images" / split / fp.name
        dst_lbl = gd / "labels" / split / f"{fp.stem}.txt"
        shutil.copy2(fp, dst_img)
        if lp.exists():
            shutil.copy2(lp, dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")
        added += 1
        # Кадри з помилками ШІ отримують додаткові копії ТІЛЬКИ у train (модель запам'ятовує помилки!)
        if split == "train" and fp.name in he and oversample > 1:
            for k in range(1, oversample):
                shutil.copy2(fp, gd / "images" / "train" / f"hard{k}_{fp.name}")
                shutil.copy2(dst_lbl, gd / "labels" / "train" / f"hard{k}_{fp.stem}.txt")
                hard_added += 1
    stats = gold_stats(cfg)
    stats["added"] = added
    stats["hard_copies"] = hard_added
    return stats


def gold_stats(cfg):
    gd = Path(cfg["gold_dataset_dir"])
    tr = len(list((gd / "images" / "train").glob("*.*"))) if (gd / "images" / "train").exists() else 0
    va = len(list((gd / "images" / "val").glob("*.*"))) if (gd / "images" / "val").exists() else 0
    sz_mb = sum(p.stat().st_size for p in gd.rglob("*") if p.is_file()) / (1024 * 1024) if gd.exists() else 0.0
    return {"train": tr, "val": va, "total": tr + va, "size_mb": round(sz_mb, 1)}


def backup_gold_to_gdrive(cfg):
    """Копирует компактное «золотое ядро» на Google Диск (навсегда, ~0.5–1.5 ГБ)."""
    src = Path(cfg["gold_dataset_dir"])
    dst = Path(cfg.get("gdrive_gold_backup", ""))
    if not dst.parent.exists():
        return False, "Google Диск не подключён."
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for p in src.rglob("*"):
        if p.is_file():
            rel = p.relative_to(src)
            tgt = dst / rel
            tgt.parent.mkdir(parents=True, exist_ok=True)
            if not tgt.exists() or tgt.stat().st_size != p.stat().st_size:
                shutil.copy2(p, tgt)
                copied += 1
    return True, f"Синхронизировано на Google Диск: {copied} новых файлов."


def cleanup_staging(cfg):
    """Удаляет ВСЕ временные кадры из staging/ (мусор), не трогая gold_dataset и weights!"""
    staging = Path(cfg["staging_dir"])
    freed = 0
    removed = 0
    if staging.exists():
        for p in staging.rglob("*"):
            if p.is_file():
                freed += p.stat().st_size
                removed += 1
        shutil.rmtree(staging, ignore_errors=True)
    (staging / "images").mkdir(parents=True, exist_ok=True)
    (staging / "labels").mkdir(parents=True, exist_ok=True)
    return {"removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 1)}


def load_history():
    if HISTORY_PATH.exists():
        try:
            return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"best_version": None, "best_map50_95": -1.0, "runs": []}


def save_history(hist):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_results_csv(csv_path):
    p = Path(csv_path)
    if not p.exists():
        return 0.0, 0.0
    best_50, best_95 = 0.0, 0.0
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items() if k}
            try:
                m50 = float(row.get("metrics/mAP50(B)", 0.0))
                m95 = float(row.get("metrics/mAP50-95(B)", 0.0))
                if m95 >= best_95:
                    best_95 = m95
                    best_50 = m50
            except Exception:
                continue
    return round(best_50, 4), round(best_95, 4)


def run_training(cfg, epochs=60, imgsz=640, batch=8, fine_tune=True, auto_cleanup=True, on_log=None):
    """
    Запускает настоящее обучение YOLOv8n через subprocess (D:\\ venv если есть).
    Сохраняет weights/vN.pt и повышает до best.pt ТОЛЬКО если mAP50-95 выше прежнего!
    """
    stats = gold_stats(cfg)
    if stats["train"] < 5 or stats["val"] < 1:
        return {"ok": False, "message": f"Мало данных в золотом ядре (train={stats['train']}, val={stats['val']}). Разметь хотя бы 20+ кадров."}
    env = check_ml_env(cfg)
    if not env.get("ultralytics"):
        return {"ok": False, "message": "Не установлены torch/ultralytics! Нажми кнопку установки ML на диск D:."}

    yaml_p = write_data_yaml(cfg)
    wdir = Path(cfg["weights_dir"])
    wdir.mkdir(parents=True, exist_ok=True)
    hist = load_history()
    try:
        from team_sync import next_version_number as _nvn
        next_n = _nvn(cfg)
    except Exception:
        next_n = len(hist.get("runs", [])) + 1
    run_name = f"v{next_n}"
    base_pt = str(wdir / "best.pt") if (fine_tune and (wdir / "best.pt").exists()) else "yolov8n.pt"
    device = "0" if env.get("cuda") else "cpu"

    py = get_ml_python(cfg)
    script = (
        "from ultralytics import YOLO; import sys\n"
        "m = YOLO(sys.argv[1])\n"
        "m.train(data=sys.argv[2], epochs=int(sys.argv[3]), imgsz=int(sys.argv[4]), "
        "batch=int(sys.argv[5]), device=sys.argv[6], project=sys.argv[7], name=sys.argv[8], "
        "exist_ok=True, workers=2, amp=True, cos_lr=True, patience=20, verbose=False)\n"
    )
    if on_log:
        on_log(f"Старт {run_name}: base={Path(base_pt).name}, device={device}, epochs={epochs}, imgsz={imgsz}, batch={batch}")
    proc = subprocess.Popen(
        [py, "-c", script, base_pt, str(yaml_p), str(epochs), str(imgsz), str(batch), device, cfg["runs_dir"], run_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    for line in proc.stdout:
        ln = line.strip()
        if ln and on_log:
            on_log(ln[:160])
    rc = proc.wait()
    if rc != 0:
        return {"ok": False, "message": f"Обучение завершилось с кодом {rc}."}

    run_dir = Path(cfg["runs_dir"]) / run_name
    cand_pt = run_dir / "weights" / "best.pt"
    if not cand_pt.exists():
        return {"ok": False, "message": "Не найден weights/best.pt после обучения."}

    ver_pt = wdir / f"{run_name}.pt"
    shutil.copy2(cand_pt, ver_pt)
    m50, m95 = _parse_results_csv(run_dir / "results.csv")
    # Чесне порівняння old best.pt vs нова версія НА ОДНОМУ Й ТОМУ САМОМУ val-наборі!
    old_best_pt = wdir / "best.pt"
    prev_m50 = None
    prev_m95 = None
    if old_best_pt.exists():
        try:
            eval_script = (
                "from ultralytics import YOLO; import sys, json\n"
                "m = YOLO(sys.argv[1])\n"
                "r = m.val(data=sys.argv[2], imgsz=int(sys.argv[3]), batch=int(sys.argv[4]), device=sys.argv[5], workers=0, verbose=False)\n"
                "print('VAL_JSON:' + json.dumps({'m50': round(float(r.box.map50),4), 'm95': round(float(r.box.map),4)}))\n"
            )
            ev_out = subprocess.check_output(
                [py, "-c", eval_script, str(old_best_pt), str(yaml_p), str(imgsz), str(batch), device],
                text=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for ln in ev_out.splitlines():
                if ln.startswith("VAL_JSON:"):
                    ev = json.loads(ln[9:])
                    prev_m50, prev_m95 = ev["m50"], ev["m95"]
                    break
        except Exception:
            pass
    cmp_base = prev_m95 if prev_m95 is not None else float(hist.get("best_map50_95", -1.0))
    promoted = (m95 >= cmp_base) or not old_best_pt.exists()
    if promoted:
        shutil.copy2(ver_pt, old_best_pt)
        hist["best_version"] = run_name
        hist["best_map50_95"] = m95

    rec = {
        "version": run_name,
        "base": Path(base_pt).name,
        "epochs": epochs,
        "imgsz": imgsz,
        "train": stats["train"],
        "val": stats["val"],
        "map50": m50,
        "map50_95": m95,
        "prev_same_val_map50": prev_m50,
        "prev_same_val_map50_95": prev_m95,
        "promoted": promoted,
        "weights": str(ver_pt),
    }
    hist.setdefault("runs", []).append(rec)
    save_history(hist)
    try:
        from team_sync import append_commit as _ac, detect_shared_hub as _dsh, _ensure_hub_dirs as _ehd
        _ac(
            cfg,
            kind="train",
            branch="main",
            author=cfg.get("nick", "friend"),
            label=f"tag {run_name}",
            frames=int(stats["train"]) + int(stats["val"]),
            version=run_name,
            map50=m50,
            map95=m95,
            pt_ref=f"{run_name}.pt",
            promoted=promoted,
        )
        _hub = _dsh(cfg)
        if _hub is not None:
            _, _wt, _ = _ehd(_hub)
            shutil.copy2(ver_pt, _wt / f"{run_name}.pt")
    except Exception:
        pass
    freed = cleanup_staging(cfg) if auto_cleanup else {"freed_mb": 0.0}
    return {"ok": True, "record": rec, "promoted": promoted, "freed_mb": freed["freed_mb"]}


def export_best_to_onnx(cfg):
    best_pt = Path(cfg["weights_dir"]) / "best.pt"
    if not best_pt.exists():
        return False, "Сначала обучи модель (weights/best.pt не найден)."
    py = get_ml_python(cfg)
    target = Path(cfg["ant_onnx_target"])
    target.parent.mkdir(parents=True, exist_ok=True)
    script = (
        "from ultralytics import YOLO; import sys, shutil\n"
        "m = YOLO(sys.argv[1])\n"
        "p = m.export(format='onnx', imgsz=int(sys.argv[3]), simplify=True, dynamic=False)\n"
        "shutil.copy2(p, sys.argv[2])\n"
        "print('ONNX_OK:', sys.argv[2])\n"
    )
    try:
        subprocess.check_output(
            [py, "-c", script, str(best_pt), str(target), str(cfg.get("default_imgsz", 640))],
            text=True,
            timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True, f"Экспортировано в {target}"
    except Exception as exc:
        return False, f"Ошибка экспорта ONNX: {exc}"


def generate_colab_notebook(cfg):
    """Создаёт 1-клик Jupyter ноутбук для бесплатного обучения на Google Colab T4 (16 ГБ VRAM)."""
    out = BASE_DIR / "BSS_YOLO_Colab_T4.ipynb"
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "accelerator": "GPU"},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# BSS Ant Challenge — обучение YOLOv8n на бесплатной T4 (16 ГБ VRAM)\n", "1. Включи GPU: `Runtime → Change runtime type → T4 GPU`\n", "2. Запусти ячейки по порядку — веса `best.pt` (~6 МБ) сохранятся прямо на твой Google Диск."]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from google.colab import drive\n", "drive.mount('/content/drive')\n", "!pip -q install ultralytics\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
                "import shutil, yaml\n",
                "from pathlib import Path\n",
                "src = Path('/content/drive/MyDrive/BSS_Dataset/gold_dataset')\n",
                "dst = Path('/content/gold_dataset')\n",
                "if dst.exists(): shutil.rmtree(dst)\n",
                "shutil.copytree(src, dst)\n",
                "yp = dst / 'data.yaml'\n",
                "d = yaml.safe_load(yp.read_text())\n",
                "d['path'] = str(dst)\n",
                "yp.write_text(yaml.safe_dump(d, allow_unicode=True))\n",
                "print('Ready:', sum(1 for _ in (dst/'images/train').glob('*.*')), 'train /', sum(1 for _ in (dst/'images/val').glob('*.*')), 'val')\n"
            ]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
                "from ultralytics import YOLO\n",
                "base = '/content/drive/MyDrive/BSS_Dataset/weights/best.pt'\n",
                "model = YOLO(base if Path(base).exists() else 'yolov8n.pt')\n",
                f"model.train(data='/content/gold_dataset/data.yaml', epochs=80, imgsz={int(cfg.get('default_imgsz', 640))}, batch=32, device=0, project='/content/runs', name='bss')\n",
                "Path('/content/drive/MyDrive/BSS_Dataset/weights').mkdir(parents=True, exist_ok=True)\n",
                "shutil.copy2('/content/runs/bss/weights/best.pt', '/content/drive/MyDrive/BSS_Dataset/weights/best_colab.pt')\n",
                "print('SAVED -> Google Drive: BSS_Dataset/weights/best_colab.pt')\n"
            ]},
        ],
    }
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
