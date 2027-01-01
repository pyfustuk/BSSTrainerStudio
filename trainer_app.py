# -*- coding: utf-8 -*-
"""
BSSTrainer Studio v2.0 — жива музично-студійна панель навчання ШІ (D:\\макросв1):
  * Тема Velvet Music Dark (як сучасний музичний плеєр: глибокий обсидіан, #1ED760 смарагд,
    анімований еквалайзер, бокове меню, нижній «плеєр-док» із круглою кнопкою ✓!).
  * Подвійна підсвітка рамок:
      - ЧЕРВОНИЙ (#FF3B5C) — пропозиції ШІ («ШІ • token 78%»)
      - СИНІЙ    (#3B82F6) — твої ручні правки («ТИ • token»)
  * Кнопка «↻ Спробувати знову» — реально перескановує кадр іншим порогом / масштабом / TTA,
    НЕ затираючи твої сині рамки!
  * Пам'ять помилок (hard_examples.json + ×3 oversample у train): видалена червона рамка
    чи домальована синя запам'ятовується і отримує ×3 вагу на наступному донавчанні!
"""
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox
import webbrowser

import customtkinter as ctk
from PIL import Image, ImageTk
try:
    import psutil
except Exception:
    psutil = None

from brain_export import export_brain_html
from gdrive_helper import (
    SHARED_ROOT_URL,
    download_and_launch_gdrive,
    probe_hub_status,
)
from team_sync import (
    count_unpulled_team_frames,
    detect_shared_hub,
    get_team_summary,
    load_all_commits,
    next_version_number,
    pull_best_team_weights,
    pull_team_progress,
    push_my_progress,
    rollback_to_version,
    sanitize_nick,
    seed_local_history_commits,
)
from trainer_core import (
    BASE_DIR,
    backup_gold_to_gdrive,
    check_ml_env,
    cleanup_staging,
    export_best_to_onnx,
    generate_colab_notebook,
    gold_stats,
    imread_unicode,
    load_cfg,
    load_hard_examples,
    load_history,
    prelabel_staging,
    promote_staging_to_gold,
    read_rich_boxes,
    record_mistake_feedback,
    retry_predict_frame,
    run_training,
    save_cfg,
    slice_sources_to_staging,
    write_rich_boxes,
)
from updater import apply_update, check_for_update, get_local_version, restart_app

# Палітра Velvet Music Dark
BG = "#09090E"
SIDE = "#0E0E16"
CARD = "#14141F"
CARD_HOV = "#1D1D2C"
INSET = "#0A0A12"
LINE = "#252538"
TXT = "#F5F6FA"
MUT = "#8E8FA8"

ACC_GREEN = "#1ED760"
ACC_GREEN_H = "#1FDF69"
ACC_GREEN_D = "#159E45"
ACC_VIOLET = "#8B5CF6"
ACC_VIOLET_D = "#6D28D9"
ACC_AMBER = "#F59E0B"
ACC_SKY = "#38BDF8"

AI_RED = "#FF3B5C"
USER_BLUE = "#3B82F6"

VIEW_SLICE = "slice"
VIEW_LABEL = "label"
VIEW_TRAIN = "train"
VIEW_BRAIN = "brain"
VIEW_DRIVE = "drive"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class BSSTrainerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.cfg = load_cfg()
        self.classes = self.cfg["classes"]

        self._local_ver = get_local_version(BASE_DIR)
        self._update_info = None
        self.title(f"BSSTrainer Studio v{self._local_ver}  •  Командне навчання ШІ")
        self.geometry("1320x820")
        self.minsize(1100, 700)
        self.configure(fg_color=BG)

        self._cur_view = VIEW_LABEL
        self._sources = []
        self._frame_files = []
        self._meta = {}
        self._cur_idx = 0
        self._cur_boxes = []
        self._initial_ai_boxes = []
        self._retry_attempt = 0
        self._sel_box = -1
        self._hover_box = -1
        self._undo_stack = []
        self._cur_cls = 0
        self._pil_img = None
        self._tk_img = None
        self._img_rect = (0, 0, 1, 1)
        self._drag_start = None
        self._drag_rect_id = None
        self._busy = False
        self._eq_phase = 0.0
        self._hw_stats = {"gpu": 0.0, "vram_u": 0, "vram_t": 4096, "temp": 0, "watts": 0.0, "cpu": 0.0, "ram_u": 0.0, "ram_t": 16.0, "has_gpu": False}
        self._closing = False

        self._build_layout()
        self._load_staging_frames()
        self._refresh_all_stats()
        self._switch_view(VIEW_LABEL)
        self._bind_hotkeys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._animate_eq()
        threading.Thread(target=self._hw_poll_loop, daemon=True).start()
        threading.Thread(target=self._auto_check_update, daemon=True).start()
        threading.Thread(target=self._team_poll_loop, daemon=True).start()

    def _build_layout(self):
        # Ліве меню як у музичному плеєрі
        self.sidebar = ctk.CTkFrame(self, fg_color=SIDE, width=228, corner_radius=0, border_width=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        sep = ctk.CTkFrame(self, fg_color=LINE, width=1, corner_radius=0)
        sep.pack(side="left", fill="y")

        brand = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=18, pady=(20, 16))
        logo = ctk.CTkLabel(
            brand, text="♪", font=ctk.CTkFont("Segoe UI", 20, "bold"),
            fg_color=ACC_GREEN, text_color="#09090E", corner_radius=12, width=40, height=40,
        )
        logo.pack(side="left", padx=(0, 10))
        bt = ctk.CTkFrame(brand, fg_color="transparent")
        bt.pack(side="left")
        ctk.CTkLabel(bt, text="BSS AI", font=ctk.CTkFont("Segoe UI", 18, "bold"), text_color=TXT).pack(anchor="w")
        ctk.CTkLabel(bt, text=f"Studio v{self._local_ver}", font=ctk.CTkFont("Consolas", 10, "bold"), text_color=ACC_GREEN).pack(anchor="w")

        self._nav_btns = {}
        nav_items = [
            (VIEW_SLICE, "✂   Нарізка відео"),
            (VIEW_LABEL, "✎   Студія розмітки"),
            (VIEW_TRAIN, "⚡   Навчання і ваги"),
            (VIEW_BRAIN, "◈   3D Мозок"),
            (VIEW_DRIVE, "☁   Google Диск"),
        ]
        for key, label in nav_items:
            b = ctk.CTkButton(
                self.sidebar,
                text=label,
                anchor="w",
                height=42,
                corner_radius=12,
                fg_color="transparent",
                hover_color=CARD_HOV,
                text_color=MUT,
                font=ctk.CTkFont("Segoe UI", 13, "bold"),
                command=lambda k=key: self._switch_view(k),
            )
            b.pack(fill="x", padx=12, pady=3)
            self._nav_btns[key] = b

        self.btn_team = ctk.CTkButton(
            self.sidebar, text="⇄   Команда (Git)", anchor="w", height=38, corner_radius=12,
            fg_color="#1A2136", hover_color="#283558", text_color=ACC_SKY,
            font=ctk.CTkFont("Segoe UI", 12, "bold"), command=self._open_team_dialog,
        )
        self.btn_team.pack(fill="x", padx=12, pady=(12, 3))
        self.btn_update = ctk.CTkButton(
            self.sidebar, text="↻   Оновити програму", anchor="w", height=38, corner_radius=12,
            fg_color="#1B2030", hover_color="#2A334C", text_color=TXT,
            border_width=1, border_color=LINE,
            font=ctk.CTkFont("Segoe UI", 12, "bold"), command=self._cmd_update,
        )
        self.btn_update.pack(fill="x", padx=12, pady=(4, 2))

        # Картка «Зараз у деці» (живий статус) знизу меню
        deck = ctk.CTkFrame(self.sidebar, fg_color=CARD, corner_radius=14, border_width=1, border_color=LINE)
        deck.pack(side="bottom", fill="x", padx=12, pady=14)

        self.eq_canvas = tk.Canvas(deck, width=180, height=30, bg=CARD, highlightthickness=0)
        self.eq_canvas.pack(padx=12, pady=(12, 4))

        self.lbl_deck_state = ctk.CTkLabel(deck, text="● ГОТОВИЙ", font=ctk.CTkFont("Consolas", 11, "bold"), text_color=ACC_GREEN)
        self.lbl_deck_state.pack(anchor="w", padx=12)
        self.lbl_deck_model = ctk.CTkLabel(deck, text="Модель: best.pt (—)", font=ctk.CTkFont("Segoe UI", 11), text_color=TXT)
        self.lbl_deck_model.pack(anchor="w", padx=12, pady=(4, 0))
        self.lbl_deck_gold = ctk.CTkLabel(deck, text="Ядро: 0 кадрів", font=ctk.CTkFont("Segoe UI", 11), text_color=MUT)
        self.lbl_deck_gold.pack(anchor="w", padx=12)
        self.lbl_deck_err = ctk.CTkLabel(deck, text="Помилок у пам’яті: 0", font=ctk.CTkFont("Segoe UI", 11, "bold"), text_color=AI_RED)
        self.lbl_deck_err.pack(anchor="w", padx=12, pady=(0, 4))
        self.lbl_deck_hw = ctk.CTkLabel(deck, text="GPU: —  CPU: —", font=ctk.CTkFont("Consolas", 10), text_color=ACC_SKY)
        self.lbl_deck_hw.pack(anchor="w", padx=12, pady=(0, 8))
        # (в компактному режимі не перевищуємо висоту вікна)
        self.btn_deck_retrain = ctk.CTkButton(
            deck, text="⚡  Довчити (0 нових)", height=36, corner_radius=18,
            fg_color=CARD_HOV, hover_color=ACC_GREEN_H, text_color=TXT,
            font=ctk.CTkFont("Segoe UI", 11, "bold"), command=self._cmd_quick_retrain,
        )
        self.btn_deck_retrain.pack(fill="x", padx=12, pady=(0, 12))

        # Контейнер праворуч для 4 сторінок
        self.stage = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.stage.pack(side="left", fill="both", expand=True)

        self.views = {
            VIEW_SLICE: ctk.CTkFrame(self.stage, fg_color=BG),
            VIEW_LABEL: ctk.CTkFrame(self.stage, fg_color=BG),
            VIEW_TRAIN: ctk.CTkFrame(self.stage, fg_color=BG),
            VIEW_BRAIN: ctk.CTkFrame(self.stage, fg_color=BG),
            VIEW_DRIVE: ctk.CTkFrame(self.stage, fg_color=BG),
        }
        self._build_slice_view(self.views[VIEW_SLICE])
        self._build_label_view(self.views[VIEW_LABEL])
        self._build_train_view(self.views[VIEW_TRAIN])
        self._build_brain_view(self.views[VIEW_BRAIN])
        self._build_drive_view(self.views[VIEW_DRIVE])

    def _switch_view(self, key):
        self._cur_view = key
        for k, f in self.views.items():
            f.pack_forget()
        self.views[key].pack(fill="both", expand=True, padx=14, pady=12)
        for k, b in self._nav_btns.items():
            if k == key:
                b.configure(fg_color=CARD_HOV, text_color=ACC_GREEN)
            else:
                b.configure(fg_color="transparent", text_color=MUT)
        if key == VIEW_LABEL:
            self.after(40, self._redraw_canvas)
        if key == VIEW_TRAIN:
            self._refresh_all_stats()
        if key == VIEW_DRIVE:
            self._refresh_drive_status()

    def _cmd_clear_ai_boxes(self):
        if not self._frame_files:
            return
        removed = sum(1 for b in self._cur_boxes if b.get("source", "ai") != "user")
        if removed == 0:
            self._toast("На кадрі й так немає червоних рамок ШІ", MUT)
            return
        self._cur_boxes = [b for b in self._cur_boxes if b.get("source") == "user"]
        self._sel_box = -1
        self._hover_box = -1
        self._save_current_labels(mark_verified=False)
        self._refresh_box_list()
        self._redraw_canvas()
        self._toast(f"Очищено {removed} червоних рамок — малюй чисто з 0 синіми!", ACC_SKY)

    def _auto_check_update(self, manual=False):
        info = check_for_update(BASE_DIR)
        self._update_info = info
        try:
            if not self._closing and self.winfo_exists():
                self.after(0, lambda: self._apply_update_ui(info, manual=manual))
        except Exception:
            pass

    def _apply_update_ui(self, info, manual=False):
        if info.get("has_update"):
            rv = info.get("remote", "")
            self.btn_update.configure(text=f"⬇   Оновити до v{rv}", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E", border_color=ACC_GREEN)
            self._toast(f"Доступне оновлення BSSTrainer v{rv}!", ACC_GREEN)
            if manual:
                notes = info.get("notes", "")
                if messagebox.askyesno(
                    f"Оновити програму до v{rv}?",
                    f"Зараз: v{info.get('local')}  →  Нова: v{rv}\n\n"
                    f"Що нового:\n{notes}\n\n"
                    "Завантажиться ЛИШЕ код (~60 КБ).\n"
                    "Твій .venv, PyTorch, фото, розмітка, ваги та config.json залишаться на місці!\n\n"
                    "Оновити й перезапустити зараз?",
                ):
                    self._run_update_download()
        elif manual:
            if info.get("ok"):
                messagebox.showinfo(
                    "Оновлення програми",
                    f"У тебе вже найновіша версія: v{info.get('local')}!\n\n"
                    "Коли вийде нова — кнопка «Оновити програму» сама стане зеленою та завантажить лише код (~60 КБ), нічого перекачувати заново не треба.",
                )
            else:
                messagebox.showwarning("Оновлення", f"Не вдалося перевірити GitHub:\n{info.get('error', '')}")

    def _cmd_update(self):
        if self._busy:
            self._toast("Спочатку дочекайся завершення задачі!", ACC_AMBER)
            return
        if self._update_info and self._update_info.get("has_update"):
            self._apply_update_ui(self._update_info, manual=True)
            return
        self._toast("Перевіряю оновлення на GitHub...", ACC_SKY)
        threading.Thread(target=lambda: self._auto_check_update(manual=True), daemon=True).start()

    def _run_update_download(self):
        self._set_busy(True, "ОНОВЛЕННЯ", ACC_GREEN)
        self.btn_update.configure(state="disabled", text="Оновлюю код...")

        def worker():
            ok, msg, _nv = apply_update(BASE_DIR, on_status=lambda s: self.after(0, lambda t=s: self._toast(t, ACC_SKY)))
            if ok:
                self.after(300, lambda: (self._toast(msg, ACC_GREEN), restart_app(BASE_DIR), self._on_close()))
            else:
                self.after(0, lambda: (
                    self._set_busy(False, "ГОТОВИЙ", ACC_GREEN),
                    self.btn_update.configure(state="normal", text="↻   Оновити програму"),
                    messagebox.showerror("Оновлення", msg),
                ))

        threading.Thread(target=worker, daemon=True).start()

    def _team_poll_loop(self):
        try:
            seed_local_history_commits(self.cfg)
        except Exception:
            pass
        while not self._closing:
            try:
                nf, nm = count_unpulled_team_frames(self.cfg)
                if not self._closing and self.winfo_exists():
                    def _upd_badge(n_f=nf, n_m=nm):
                        if n_f > 0 or n_m > 0:
                            parts = []
                            if n_f > 0:
                                parts.append(f"+{n_f}")
                            if n_m > 0:
                                parts.append("★PT")
                            self.btn_team.configure(
                                text=f"⇄  Команда ({' '.join(parts)})",
                                fg_color=ACC_GREEN_D, hover_color=ACC_GREEN, text_color="#FFFFFF",
                            )
                        else:
                            self.btn_team.configure(
                                text="⇄   Команда (Git)",
                                fg_color="#1A2136", hover_color="#283558", text_color=ACC_SKY,
                            )
                    self.after(0, _upd_badge)
            except Exception:
                pass
            for _ in range(15):
                if self._closing:
                    return
                time.sleep(1.0)

    def _open_team_dialog(self):
        seed_local_history_commits(self.cfg)
        dlg = ctk.CTkToplevel(self)
        dlg.title("⇄  Командний Git-граф і версії моделей (v1 → v2 → v3 → v4...)")
        dlg.geometry("980x640")
        dlg.minsize(820, 560)
        dlg.configure(fg_color=BG)
        dlg.transient(self)
        dlg.grab_set()

        card = ctk.CTkFrame(dlg, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        card.pack(fill="both", expand=True, padx=14, pady=14)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(14, 6))
        ctk.CTkLabel(hdr, text="⇄  Git-граф команди", font=ctk.CTkFont("Segoe UI", 19, "bold"), text_color=TXT).pack(side="left")
        nxt_v = next_version_number(self.cfg)
        ctk.CTkLabel(hdr, text=f"  наступний тег: v{nxt_v}  ", fg_color="#173828", text_color=ACC_GREEN,
                     corner_radius=10, font=ctk.CTkFont("Consolas", 11, "bold"), height=24).pack(side="left", padx=12)

        hub_det = detect_shared_hub(self.cfg)
        ctk.CTkLabel(hdr, text=f"Хаб: {hub_det}" if hub_det else "Google Диск не знайдено",
                     font=ctk.CTkFont("Consolas", 10), text_color=ACC_GREEN if hub_det else AI_RED).pack(side="right")

        bar = ctk.CTkFrame(card, fg_color="transparent")
        bar.pack(fill="x", padx=18, pady=(4, 10))
        ctk.CTkLabel(bar, text="Мій нік:", text_color=MUT).pack(side="left", padx=(0, 6))
        ent_nick = ctk.CTkEntry(bar, width=148, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        ent_nick.insert(0, str(self.cfg.get("nick", "friend")))
        ent_nick.pack(side="left", padx=(0, 12))

        # Інтерактивний Git-граф (Canvas + горизонтальна прокрутка)
        gwrap = ctk.CTkFrame(card, fg_color=INSET, corner_radius=12, border_width=1, border_color=LINE, height=270)
        gwrap.pack(fill="x", padx=18, pady=(0, 10))
        gwrap.pack_propagate(False)
        hsb = tk.Scrollbar(gwrap, orient="horizontal", bg=CARD, troughcolor=INSET)
        hsb.pack(side="bottom", fill="x")
        gcv = tk.Canvas(gwrap, bg=INSET, highlightthickness=0, xscrollcommand=hsb.set)
        gcv.pack(fill="both", expand=True, padx=4, pady=(4, 0))
        hsb.configure(command=gcv.xview)

        # Нижній блок: Інспектор вузла (ліворуч) + Таблиця команди (праворуч)
        bot = ctk.CTkFrame(card, fg_color="transparent")
        bot.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        insp = ctk.CTkFrame(bot, fg_color=INSET, corner_radius=12, border_width=1, border_color=LINE, width=360)
        insp.pack(side="left", fill="y", padx=(0, 10))
        insp.pack_propagate(False)
        lbl_ins_t = ctk.CTkLabel(insp, text="Клікни на кружок у графі", font=ctk.CTkFont("Segoe UI", 13, "bold"), text_color=TXT)
        lbl_ins_t.pack(anchor="w", padx=14, pady=(12, 4))
        lbl_ins_b = ctk.CTkLabel(insp, text="Жовта лінія = main (загальна гілка)\nЗелений прапорець = tag v1/v2/v3/v4...\nБлакитний / рожевий = гілки учасників!",
                                 font=ctk.CTkFont("Consolas", 11), text_color=MUT, justify="left", anchor="nw")
        lbl_ins_b.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        sel_commit = {"obj": None}
        btn_rollback = ctk.CTkButton(insp, text="↩  Повернутися до цієї версії", height=36, corner_radius=18,
                                     fg_color=ACC_AMBER, hover_color="#FBBF24", text_color="#09090E",
                                     font=ctk.CTkFont("Segoe UI", 12, "bold"), state="disabled")
        btn_rollback.pack(fill="x", padx=14, pady=(0, 12))

        box = ctk.CTkTextbox(bot, fg_color=INSET, border_width=1, border_color=LINE, corner_radius=12, font=ctk.CTkFont("Consolas", 11))
        box.pack(side="left", fill="both", expand=True)

        node_hits = []
        BRANCH_PALETTE = ["#38BDF8", "#E879F9", "#34D399", "#FB923C", "#A78BFA"]

        def select_node(c_obj):
            sel_commit["obj"] = c_obj
            lbl_ins_t.configure(text=f"{c_obj.get('label', '?')}  •  {c_obj.get('branch', '')}")
            lines = [
                f"Автор:     {c_obj.get('author', '?')}",
                f"Час:       {c_obj.get('time', '—')}",
                f"Тип:       {c_obj.get('kind', '?')}",
                f"Кадрів:    {c_obj.get('frames', 0)}",
            ]
            if c_obj.get("hard"):
                lines.append(f"Помилок:   {c_obj.get('hard')}")
            if c_obj.get("map50") is not None:
                lines.append(f"mAP50:     {c_obj['map50'] * 100:.1f}%")
            if c_obj.get("map95") is not None:
                lines.append(f"mAP50-95:  {c_obj['map95'] * 100:.1f}%")
            if c_obj.get("promoted") is True:
                lines.append("Статус:    ★ стала best.pt!")
            elif c_obj.get("promoted") is False:
                lines.append("Статус:    збережена окремо")
            lbl_ins_b.configure(text="\n".join(lines), text_color=TXT)
            can_rb = bool(c_obj.get("pt_ref")) and c_obj.get("kind") == "train"
            btn_rollback.configure(state="normal" if can_rb else "disabled")
            draw_graph()

        def do_rollback():
            c_obj = sel_commit.get("obj")
            if not c_obj or not c_obj.get("pt_ref"):
                return
            ver_pt = c_obj["pt_ref"]
            if not messagebox.askyesno("Повернутися до версії", f"Зробити {ver_pt} активною моделлю best.pt?\n(Поточна best.pt збережеться як best_before_rollback.pt)"):
                return
            ok, msg = rollback_to_version(self.cfg, ver_pt)
            box.insert("end", f"\n[ROLLBACK] {msg}\n")
            box.see("end")
            self._refresh_all_stats()
            if ok:
                messagebox.showinfo("Готово", msg)

        btn_rollback.configure(command=do_rollback)

        def draw_graph():
            gcv.delete("all")
            node_hits.clear()
            commits = load_all_commits(self.cfg)
            if not commits:
                gcv.create_text(280, 120, text="Ще немає комітів — натисни «↑ Відправити мій» або навчи модель!", fill=MUT, font=("Segoe UI", 12))
                return

            authors = []
            for c in commits:
                if c.get("branch", "").startswith("user/") and c["branch"] not in authors:
                    authors.append(c["branch"])
            my_br = f"user/{sanitize_nick(self.cfg.get('nick', 'friend'))}"
            if my_br not in authors:
                authors.insert(0, my_br)

            # Розташування доріжок: user[0] зверху, main по центру, user[1..] знизу (як на Git Flow!)
            lanes = {"main": 135}
            lane_cols = {"main": "#FACC15"}
            for idx, br in enumerate(authors):
                if idx == 0:
                    lanes[br] = 56
                else:
                    lanes[br] = 212 + (idx - 1) * 52
                lane_cols[br] = BRANCH_PALETTE[idx % len(BRANCH_PALETTE)]

            step_x = 132
            left_pad = 198
            total_w = max(920, left_pad + len(commits) * step_x + 120)
            total_h = max(250, max(lanes.values()) + 54)
            gcv.configure(scrollregion=(0, 0, total_w, total_h))

            # Горизонтальні лінії-доріжки + підписи зліва
            for br, ly in lanes.items():
                col = lane_cols[br]
                gcv.create_line(left_pad - 22, ly, total_w - 40, ly, fill=col, width=3, dash=(6, 4) if br != "main" else ())
                gcv.create_rectangle(10, ly - 14, left_pad - 30, ly + 14, fill="#191928", outline=col, width=1.5)
                short_br = br if len(br) <= 18 else br[:17] + "…"
                gcv.create_text(18, ly, anchor="w", text=short_br, fill=col, font=("Consolas", 10, "bold"))

            coords = []
            last_on_branch = {}
            for i, c in enumerate(commits):
                cx = left_pad + i * step_x + 30
                br = c.get("branch", "main")
                cy = lanes.get(br, 135)
                coords.append((c, cx, cy))
                # Стрілка злиття із гілки друга у main
                if c.get("kind") == "merge":
                    for par_br in c.get("parents", []):
                        if par_br in last_on_branch:
                            px, py = last_on_branch[par_br]
                            gcv.create_line(px + 14, py, cx - 16, cy, fill=lane_cols.get(par_br, "#E879F9"),
                                            width=2.5, arrow=tk.LAST, smooth=True)
                # Стрілка від main до release tag / від push до push
                elif br in last_on_branch:
                    px, py = last_on_branch[br]
                    gcv.create_line(px + 16, py, cx - 16, cy, fill=lane_cols.get(br, "#FACC15"),
                                    width=2.5, arrow=tk.LAST)
                last_on_branch[br] = (cx, cy)

            # Малюємо кружки-коміти і зелені прапорці tag v1/v2/v3/v4...
            sel_id = sel_commit["obj"]["id"] if sel_commit.get("obj") else None
            for c, cx, cy in coords:
                br = c.get("branch", "main")
                kind = c.get("kind", "")
                if kind == "train":
                    fill_c = ACC_GREEN
                    r = 18
                elif kind == "merge":
                    fill_c = "#FACC15"
                    r = 16
                else:
                    fill_c = lane_cols.get(br, "#38BDF8")
                    r = 18

                if c["id"] == sel_id:
                    gcv.create_oval(cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6, outline="#FFFFFF", width=2.5)
                gcv.create_oval(cx - r, cy - r, cx + r, cy + r, fill=fill_c, outline="#09090E", width=2.5)
                short_in = c.get("version", "") if kind == "train" else ("⇄" if kind == "merge" else f"+{c.get('frames',0)}")
                gcv.create_text(cx, cy, text=short_in, fill="#09090E", font=("Consolas", 8, "bold"))

                if kind == "train":
                    # Зелений прапорець tag vN (як на схемі користувача!)
                    tag_t = f"tag {c.get('version','?')}"
                    gcv.create_rectangle(cx - 32, cy + r + 6, cx + 32, cy + r + 26, fill=ACC_GREEN_D, outline=ACC_GREEN, width=1.5)
                    gcv.create_text(cx, cy + r + 16, text=tag_t, fill="#FFFFFF", font=("Consolas", 9, "bold"))
                    if c.get("map50") is not None:
                        gcv.create_text(cx, cy - r - 12, text=f"{c['map50']*100:.0f}%", fill=ACC_GREEN, font=("Consolas", 9, "bold"))
                else:
                    lbl_y = cy - r - 11 if cy < 135 else cy + r + 12
                    gcv.create_text(cx, lbl_y, text=c.get("label", "")[:18], fill=TXT, font=("Segoe UI", 8, "bold"))
                node_hits.append((c, cx, cy, r + 8))

            gcv.xview_moveto(1.0)

        def on_graph_click(e):
            gx = gcv.canvasx(e.x)
            gy = gcv.canvasy(e.y)
            for c, cx, cy, hr in node_hits:
                if (gx - cx) ** 2 + (gy - cy) ** 2 <= hr * hr:
                    select_node(c)
                    break

        gcv.bind("<ButtonPress-1>", on_graph_click)

        def refresh_board():
            box.delete("1.0", "end")
            hub, rows = get_team_summary(self.cfg)
            if hub is None:
                box.insert("end", "Google Диск (BSS_Dataset) не знайдено.\n")
            else:
                box.insert("end", f"{'НІК':<16} {'КАДРІВ':>6} {'ПОМ.':>5} {'ТЕГ':>5} {'mAP50':>7} {'50-95':>7}\n")
                box.insert("end", "-" * 50 + "\n")
                for r in rows:
                    box.insert("end", f"{r.get('nick','?'):<16} {r.get('verified',0):>6} {r.get('hard_frames',0):>5} {r.get('best_version','—'):>5} {r.get('map50',0)*100:>6.1f}% {r.get('map50_95',0)*100:>6.1f}%\n")
                if not rows:
                    box.insert("end", "Поки немає записів команди.\n")
            draw_graph()

        def save_nick():
            self.cfg["nick"] = sanitize_nick(ent_nick.get(), "friend")
            save_cfg(self.cfg)

        def do_push():
            save_nick()
            self._save_current_labels(mark_verified=False)
            ok, msg, _ = push_my_progress(self.cfg, only_verified=True)
            box.insert("end", f"\n[PUSH] {msg}\n")
            box.see("end")
            refresh_board()
            if ok:
                self._toast("Прогрес відправлено у гілку!", ACC_GREEN)

        def do_pull():
            save_nick()
            ok, msg, _ = pull_team_progress(self.cfg)
            box.insert("end", f"\n[PULL] {msg}\n")
            box.see("end")
            refresh_board()
            if ok:
                self._refresh_all_stats()
                self._toast(msg, ACC_SKY)

        def do_pull_best_pt():
            ok, msg = pull_best_team_weights(self.cfg)
            box.insert("end", f"\n[MODEL] {msg}\n")
            box.see("end")
            self._refresh_all_stats()
            if ok:
                messagebox.showinfo("Модель команди", msg)

        ctk.CTkButton(bar, text="↑  Відправити мій", height=34, corner_radius=17, fg_color=ACC_GREEN,
                      hover_color=ACC_GREEN_H, text_color="#09090E", font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=do_push).pack(side="left", padx=(0, 6))
        ctk.CTkButton(bar, text="↓  Забрати команду", height=34, corner_radius=17, fg_color=ACC_VIOLET_D,
                      hover_color=ACC_VIOLET, font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=do_pull).pack(side="left", padx=4)
        ctk.CTkButton(bar, text="★  Взяти кращий .pt", height=34, corner_radius=17, fg_color=ACC_AMBER,
                      hover_color="#FBBF24", text_color="#09090E", font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=do_pull_best_pt).pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Оновити", height=34, corner_radius=17, fg_color=CARD_HOV,
                      hover_color="#2A2A40", command=refresh_board).pack(side="right")

        refresh_board()
        # Авто-вибираємо останній tag vN
        all_c = load_all_commits(self.cfg)
        last_t = next((c for c in reversed(all_c) if c.get("kind") == "train"), all_c[-1] if all_c else None)
        if last_t:
            select_node(last_t)

    def _on_close(self):
        self._closing = True
        self.destroy()

    def _make_hw_tile(self, parent, col, title, val, color):
        f = ctk.CTkFrame(parent, fg_color=INSET, corner_radius=10, border_width=1, border_color=LINE, height=64)
        f.grid(row=0, column=col, sticky="ew", padx=4)
        f.pack_propagate(False)
        ctk.CTkLabel(f, text=title, font=ctk.CTkFont("Segoe UI", 9, "bold"), text_color=MUT).pack(anchor="w", padx=10, pady=(6, 0))
        lv = ctk.CTkLabel(f, text=val, font=ctk.CTkFont("Consolas", 13, "bold"), text_color=color)
        lv.pack(anchor="w", padx=10)
        pb = ctk.CTkProgressBar(f, height=6, corner_radius=3, progress_color=color, fg_color="#1D1D2C")
        pb.set(0)
        pb.pack(fill="x", padx=10, pady=(2, 6))
        return lv, pb

    def _hw_poll_loop(self):
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        while not self._closing:
            gpu_u = 0.0
            vram_u = 0
            vram_t = 4096
            temp_c = 0
            watts = 0.0
            has_gpu = False
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=2.5, creationflags=no_win,
                ).strip().splitlines()[0]
                parts = [x.strip() for x in out.split(",")]
                if len(parts) >= 5:
                    gpu_u = float(parts[0])
                    vram_u = int(float(parts[1]))
                    vram_t = max(1, int(float(parts[2])))
                    temp_c = int(float(parts[3]))
                    watts = float(parts[4]) if parts[4] not in ("", "[N/A]", "N/A") else 0.0
                    has_gpu = True
            except Exception:
                pass
            cpu_u = 0.0
            ram_u = 0.0
            ram_t = 16.0
            if psutil is not None:
                try:
                    cpu_u = float(psutil.cpu_percent(interval=None))
                    vm = psutil.virtual_memory()
                    ram_u = vm.used / (1024 ** 3)
                    ram_t = max(1.0, vm.total / (1024 ** 3))
                except Exception:
                    pass
            st = {"gpu": gpu_u, "vram_u": vram_u, "vram_t": vram_t, "temp": temp_c, "watts": watts,
                  "cpu": cpu_u, "ram_u": ram_u, "ram_t": ram_t, "has_gpu": has_gpu}
            self._hw_stats = st
            try:
                if not self._closing and self.winfo_exists():
                    self.after(0, lambda s=st: self._apply_hw_ui(s))
            except Exception:
                break
            time.sleep(1.0)

    def _hw_col(self, frac):
        return ACC_GREEN if frac < 0.65 else (ACC_AMBER if frac < 0.85 else AI_RED)

    def _apply_hw_ui(self, s):
        if self._closing:
            return
        if s["has_gpu"]:
            gf = max(0.0, min(1.0, s["gpu"] / 100.0))
            vf = max(0.0, min(1.0, s["vram_u"] / max(1, s["vram_t"])))
            tf = max(0.0, min(1.0, (s["temp"] - 30.0) / 60.0))
            gc, vc, tc = self._hw_col(gf), self._hw_col(vf), self._hw_col(tf)
            self.hw_gpu[0].configure(text=f"{s['gpu']:.0f}%", text_color=gc)
            self.hw_gpu[1].configure(progress_color=gc)
            self.hw_gpu[1].set(gf)
            self.hw_vram[0].configure(text=f"{s['vram_u']} / {s['vram_t']} MB", text_color=vc)
            self.hw_vram[1].configure(progress_color=vc)
            self.hw_vram[1].set(vf)
            self.hw_temp[0].configure(text=f"{s['temp']}°C • {s['watts']:.0f}W", text_color=tc)
            self.hw_temp[1].configure(progress_color=tc)
            self.hw_temp[1].set(tf)
            self.lbl_deck_hw.configure(text=f"GPU {s['gpu']:.0f}% • {s['vram_u']}MB • {s['temp']}°C")
        else:
            self.hw_gpu[0].configure(text="н/д", text_color=MUT)
            self.lbl_deck_hw.configure(text=f"CPU {s['cpu']:.0f}% • RAM {s['ram_u']:.1f}GB")
        cf = max(0.0, min(1.0, s["cpu"] / 100.0))
        cc = self._hw_col(cf)
        self.hw_cpu[0].configure(text=f"{s['cpu']:.0f}% • {s['ram_u']:.1f}/{s['ram_t']:.0f} GB", text_color=cc)
        self.hw_cpu[1].configure(progress_color=cc)
        self.hw_cpu[1].set(cf)

    def _animate_eq(self):
        self._eq_phase += 0.28 if self._busy else 0.06
        c = self.eq_canvas
        c.delete("all")
        bars = 14
        bw = 9
        gap = 4
        for i in range(bars):
            amp = (0.35 + 0.65 * abs(math.sin(self._eq_phase + i * 0.55))) if self._busy else (0.14 + 0.14 * abs(math.sin(self._eq_phase + i * 0.45)))
            h = max(3, int(amp * 26))
            x0 = 2 + i * (bw + gap)
            y0 = 28 - h
            col = ACC_GREEN if self._busy else "#2D3148"
            c.create_rectangle(x0, y0, x0 + bw, 28, fill=col, outline="")
        self.after(70, self._animate_eq)

    # ---------- 1. НАРІЗКА ----------
    def _build_slice_view(self, p):
        ctk.CTkLabel(p, text="Нарізка та відбір кадрів", font=ctk.CTkFont("Segoe UI", 24, "bold"), text_color=TXT).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(p, text="Усе зберігається в D:\\макросв1 — відео нарізається, дублі та мило викидаються, рамки ШІ ставляться самі",
                     font=ctk.CTkFont("Segoe UI", 12), text_color=MUT).pack(anchor="w", pady=(0, 12))

        c1 = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        c1.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(c1, text="1. Джерела відео (.mp4 / .zip)", font=ctk.CTkFont("Segoe UI", 14, "bold"), text_color=TXT).pack(anchor="w", padx=18, pady=(14, 8))
        r1 = ctk.CTkFrame(c1, fg_color="transparent")
        r1.pack(fill="x", padx=18, pady=(0, 10))
        ctk.CTkButton(r1, text="Вибрати відео / ZIP", height=38, corner_radius=19, fg_color=CARD_HOV, hover_color="#2A2A40",
                      command=self._pick_source_files, width=176).pack(side="left", padx=(0, 8))
        ctk.CTkButton(r1, text="Вибрати папку", height=38, corner_radius=19, fg_color=CARD_HOV, hover_color="#2A2A40",
                      command=self._pick_source_dir, width=142).pack(side="left", padx=(0, 8))
        ctk.CTkButton(r1, text="●  Google Диск (incoming)", height=38, corner_radius=19,
                      fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                      font=ctk.CTkFont("Segoe UI", 12, "bold"), command=self._pick_gdrive_incoming, width=228).pack(side="left", padx=(0, 8))
        ctk.CTkButton(r1, text="Очистити", height=38, corner_radius=19, fg_color="#262638", hover_color="#34344C",
                      command=lambda: (self._sources.clear(), self._update_sources_label()), width=108).pack(side="right")
        self.lbl_sources = ctk.CTkLabel(c1, text="Поки нічого не вибрано.", font=ctk.CTkFont("Consolas", 11),
                                        text_color=MUT, anchor="w", justify="left")
        self.lbl_sources.pack(fill="x", padx=18, pady=(0, 14))

        c2 = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        c2.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(c2, text="2. Параметри відбору", font=ctk.CTkFont("Segoe UI", 14, "bold"), text_color=TXT).pack(anchor="w", padx=18, pady=(14, 10))
        g = ctk.CTkFrame(c2, fg_color="transparent")
        g.pack(fill="x", padx=18, pady=(0, 12))
        ctk.CTkLabel(g, text="Ліміт кадрів:", text_color=MUT).grid(row=0, column=0, padx=(0, 6))
        self.ent_budget = ctk.CTkEntry(g, width=82, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_budget.insert(0, "250")
        self.ent_budget.grid(row=0, column=1, padx=(0, 18))
        ctk.CTkLabel(g, text="Крок (сек):", text_color=MUT).grid(row=0, column=2, padx=(0, 6))
        self.ent_every = ctk.CTkEntry(g, width=68, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_every.insert(0, "0.5")
        self.ent_every.grid(row=0, column=3, padx=(0, 18))
        ctk.CTkLabel(g, text="Різкість:", text_color=MUT).grid(row=0, column=4, padx=(0, 6))
        self.ent_blur = ctk.CTkEntry(g, width=68, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_blur.insert(0, "35")
        self.ent_blur.grid(row=0, column=5, padx=(0, 18))
        self.var_skip_done = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(g, text="Пропускати оброблені", variable=self.var_skip_done, fg_color=ACC_GREEN, checkmark_color="#09090E").grid(row=0, column=6, padx=(0, 14))
        self.var_auto_prelabel = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(g, text="Авторозмітити одразу", variable=self.var_auto_prelabel, fg_color=ACC_VIOLET).grid(row=0, column=7)

        ar = ctk.CTkFrame(c2, fg_color="transparent")
        ar.pack(fill="x", padx=18, pady=(0, 16))
        ctk.CTkButton(ar, text="▶  Нарізати", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                      height=42, width=164, corner_radius=21, font=ctk.CTkFont("Segoe UI", 13, "bold"),
                      command=self._cmd_slice).pack(side="left", padx=(0, 10))
        ctk.CTkButton(ar, text="✦  Авторозмітити (best.pt / CV)", fg_color=ACC_VIOLET_D, hover_color=ACC_VIOLET,
                      height=42, width=254, corner_radius=21, font=ctk.CTkFont("Segoe UI", 13, "bold"),
                      command=self._cmd_prelabel).pack(side="left", padx=(0, 10))
        ctk.CTkButton(ar, text="Очистити тимчасові", fg_color="#3B1520", hover_color=AI_RED,
                      height=42, width=176, corner_radius=21, command=self._cmd_cleanup).pack(side="right")

        self.lbl_prog_txt = ctk.CTkLabel(p, text="Прогрес: очікування", font=ctk.CTkFont("Consolas", 12, "bold"), text_color=ACC_GREEN, anchor="w")
        self.lbl_prog_txt.pack(fill="x", padx=4, pady=(2, 4))
        self.pb_slice = ctk.CTkProgressBar(p, height=12, corner_radius=6, progress_color=ACC_GREEN, fg_color=CARD)
        self.pb_slice.set(0)
        self.pb_slice.pack(fill="x", pady=(0, 10))

        self.txt_slice_log = ctk.CTkTextbox(p, fg_color=CARD, border_width=1, border_color=LINE, corner_radius=14, font=ctk.CTkFont("Consolas", 12))
        self.txt_slice_log.pack(fill="both", expand=True)
        self._log_slice("Готово! Вибери відео / ZIP → натисни «▶ Нарізати» (прогрес іде в реальному часі).")

    # ---------- 2. СТУДІЯ РОЗМІТКИ (RED AI vs BLUE USER + PLAYER DOCK) ----------
    def _build_label_view(self, p):
        # Верхня легка смужка з легендою кольорів
        top = ctk.CTkFrame(p, fg_color=CARD, corner_radius=14, border_width=1, border_color=LINE, height=48)
        top.pack(fill="x", pady=(0, 8))
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="Студія розмітки", font=ctk.CTkFont("Segoe UI", 15, "bold"), text_color=TXT).pack(side="left", padx=16)

        leg = ctk.CTkFrame(top, fg_color="transparent")
        leg.pack(side="left", padx=14)
        ctk.CTkLabel(leg, text="  ● ШІ (червоний)  ", fg_color="#3A1520", text_color=AI_RED,
                     corner_radius=10, font=ctk.CTkFont("Segoe UI", 11, "bold"), height=24).pack(side="left", padx=4)
        ctk.CTkLabel(leg, text="  ● ТИ (синій)  ", fg_color="#132544", text_color=USER_BLUE,
                     corner_radius=10, font=ctk.CTkFont("Segoe UI", 11, "bold"), height=24).pack(side="left", padx=4)

        self.lbl_toast = ctk.CTkLabel(top, text="", font=ctk.CTkFont("Segoe UI", 11, "bold"), text_color=ACC_AMBER)
        self.lbl_toast.pack(side="right", padx=10)
        self.btn_top_retrain = ctk.CTkButton(
            top, text="⚡ Довчити (+0)", height=30, width=158, corner_radius=15,
            fg_color=ACC_VIOLET_D, hover_color=ACC_VIOLET, text_color="#FFFFFF",
            font=ctk.CTkFont("Segoe UI", 11, "bold"), command=self._cmd_quick_retrain,
        )
        self.btn_top_retrain.pack(side="right", padx=(8, 12))
        ctk.CTkButton(
            top, text="З 0 (без ШІ)", height=30, width=106, corner_radius=15,
            fg_color=CARD_HOV, hover_color="#2A2A40", text_color=TXT,
            font=ctk.CTkFont("Segoe UI", 11, "bold"), command=self._cmd_clear_ai_boxes,
        ).pack(side="right", padx=(4, 4))

        # Основна зона (полотно + компактна права колонка)
        mid = ctk.CTkFrame(p, fg_color="transparent")
        mid.pack(fill="both", expand=True)

        right = ctk.CTkFrame(mid, fg_color=CARD, width=238, corner_radius=16, border_width=1, border_color=LINE)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)

        ctk.CTkLabel(right, text="Клас для малювання (1–6)", font=ctk.CTkFont("Segoe UI", 12, "bold"), text_color=MUT).pack(anchor="w", padx=14, pady=(12, 6))
        self._cls_btns = []
        cls_grid = ctk.CTkFrame(right, fg_color="transparent")
        cls_grid.pack(fill="x", padx=10)
        for i, name in enumerate(self.classes):
            b = ctk.CTkButton(
                cls_grid, text=f"{i + 1}. {name}", height=30, corner_radius=9, anchor="w",
                fg_color=USER_BLUE if i == 0 else CARD_HOV,
                hover_color=USER_BLUE,
                text_color="#FFFFFF" if i == 0 else TXT,
                font=ctk.CTkFont("Segoe UI", 11, "bold"),
                command=lambda idx=i: self._select_class(idx),
            )
            b.pack(fill="x", pady=2)
            self._cls_btns.append(b)

        ctk.CTkLabel(right, text="Рамки на кадрі", font=ctk.CTkFont("Segoe UI", 12, "bold"), text_color=MUT).pack(anchor="w", padx=14, pady=(10, 4))
        self.box_list = tk.Listbox(
            right, bg=INSET, fg=TXT, selectbackground=USER_BLUE, selectforeground="#FFFFFF",
            borderwidth=0, highlightthickness=1, highlightbackground=LINE, highlightcolor=USER_BLUE,
            font=("Consolas", 10), activestyle="none",
        )
        self.box_list.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.box_list.bind("<<ListboxSelect>>", self._on_listbox_sel)

        ctk.CTkButton(right, text="Видалити рамку (Del)", fg_color="#3B1520", hover_color=AI_RED,
                      height=32, corner_radius=10, command=self._delete_selected_box).pack(fill="x", padx=12, pady=2)
        ctk.CTkButton(right, text="Видалити кадр (сміття)", fg_color="#2A1D12", hover_color=ACC_AMBER,
                      height=32, corner_radius=10, command=self._delete_current_frame).pack(fill="x", padx=12, pady=2)
        ctk.CTkButton(right, text="★  У золоте ядро", fg_color=ACC_GREEN_D, hover_color=ACC_GREEN,
                      height=38, corner_radius=12, font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=self._cmd_promote_gold).pack(fill="x", padx=12, pady=(6, 12))

        canvas_card = ctk.CTkFrame(mid, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        canvas_card.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_card, bg=INSET, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_down)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_up)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_rclick)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

        # Нижній «Player Dock» як у музичному додатку!
        dock = ctk.CTkFrame(p, fg_color=CARD, corner_radius=20, border_width=1, border_color=LINE, height=78)
        dock.pack(fill="x", pady=(8, 0))
        dock.pack_propagate(False)

        dl = ctk.CTkFrame(dock, fg_color="transparent", width=230)
        dl.pack(side="left", fill="y", padx=(18, 0))
        dl.pack_propagate(False)
        self.lbl_frame_info = ctk.CTkLabel(dl, text="Кадр 0 / 0", font=ctk.CTkFont("Segoe UI", 14, "bold"), text_color=TXT, anchor="w")
        self.lbl_frame_info.pack(anchor="w", pady=(16, 0))
        self.lbl_unc = ctk.CTkLabel(dl, text="—", font=ctk.CTkFont("Consolas", 11), text_color=ACC_AMBER, anchor="w")
        self.lbl_unc.pack(anchor="w")

        dc = ctk.CTkFrame(dock, fg_color="transparent")
        dc.pack(side="left", expand=True)
        ctk.CTkButton(dc, text="⏮", width=44, height=44, corner_radius=22, fg_color=CARD_HOV, hover_color="#2E2E44",
                      font=ctk.CTkFont("Segoe UI", 16), command=lambda: self._step_frame(-1)).pack(side="left", padx=6)
        ctk.CTkButton(dc, text="↻  Спробувати знову", width=168, height=40, corner_radius=20,
                      fg_color="#3B1520", hover_color=AI_RED, text_color="#FFFFFF",
                      font=ctk.CTkFont("Segoe UI", 12, "bold"), command=self._cmd_retry_ai).pack(side="left", padx=6)
        ctk.CTkButton(dc, text="✓", width=56, height=56, corner_radius=28,
                      fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                      font=ctk.CTkFont("Segoe UI", 24, "bold"), command=self._verify_and_next).pack(side="left", padx=10)
        ctk.CTkButton(dc, text="⏭", width=44, height=44, corner_radius=22, fg_color=CARD_HOV, hover_color="#2E2E44",
                      font=ctk.CTkFont("Segoe UI", 16), command=lambda: self._step_frame(1)).pack(side="left", padx=6)

        dr = ctk.CTkFrame(dock, fg_color="transparent")
        dr.pack(side="right", padx=16)
        self.cmb_filter = ctk.CTkOptionMenu(
            dr, values=["Усі", "Спірні", "Впевнені", "Порожні", "Неперевірені"],
            width=126, height=34, corner_radius=17, fg_color=CARD_HOV, button_color="#2D2D46",
            command=lambda _v: self._load_staging_frames(),
        )
        self.cmb_filter.set("Усі")
        self.cmb_filter.pack(side="left", padx=4)
        ctk.CTkButton(dr, text="Схвалити всі ОК", width=132, height=34, corner_radius=17,
                      fg_color=ACC_VIOLET_D, hover_color=ACC_VIOLET, font=ctk.CTkFont("Segoe UI", 11, "bold"),
                      command=self._approve_all_confident).pack(side="left", padx=4)

    # ---------- 3. НАВЧАННЯ ----------
    def _build_train_view(self, p):
        ctk.CTkLabel(p, text="Навчання та пам’ять помилок", font=ctk.CTkFont("Segoe UI", 24, "bold"), text_color=TXT).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(p, text="Кожна виправлена помилка (червоний → синій) отримує ×3 вагу при донавчанні, щоб ШІ не повторював її!",
                     font=ctk.CTkFont("Segoe UI", 12), text_color=MUT).pack(anchor="w", pady=(0, 12))

        top = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        top.pack(fill="x", pady=(0, 10))
        self.lbl_ml_env = ctk.CTkLabel(top, text="Перевіряю PyTorch / CUDA / ultralytics...", font=ctk.CTkFont("Consolas", 12, "bold"), text_color=ACC_AMBER)
        self.lbl_ml_env.pack(anchor="w", padx=18, pady=(14, 4))
        self.lbl_gold = ctk.CTkLabel(top, text="Золоте ядро: —", font=ctk.CTkFont("Segoe UI", 12), text_color=MUT)
        self.lbl_gold.pack(anchor="w", padx=18, pady=(0, 10))

        er = ctk.CTkFrame(top, fg_color="transparent")
        er.pack(fill="x", padx=18, pady=(0, 12))
        ctk.CTkLabel(er, text="Епохи:", text_color=MUT).pack(side="left", padx=(0, 6))
        self.ent_ep = ctk.CTkEntry(er, width=64, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_ep.insert(0, str(self.cfg.get("default_epochs", 60)))
        self.ent_ep.pack(side="left", padx=(0, 14))
        ctk.CTkLabel(er, text="imgsz:", text_color=MUT).pack(side="left", padx=(0, 6))
        self.ent_imgsz = ctk.CTkEntry(er, width=68, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_imgsz.insert(0, str(self.cfg.get("default_imgsz", 640)))
        self.ent_imgsz.pack(side="left", padx=(0, 14))
        ctk.CTkLabel(er, text="batch:", text_color=MUT).pack(side="left", padx=(0, 6))
        self.ent_batch = ctk.CTkEntry(er, width=54, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        self.ent_batch.insert(0, str(self.cfg.get("default_batch", 8)))
        self.ent_batch.pack(side="left", padx=(0, 16))
        self.var_ft = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(er, text="Донавчати від best.pt", variable=self.var_ft, fg_color=ACC_GREEN, checkmark_color="#09090E").pack(side="left", padx=(0, 14))
        self.var_autoclean = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(er, text="Чистити staging після", variable=self.var_autoclean, fg_color=ACC_VIOLET).pack(side="left")

        br = ctk.CTkFrame(top, fg_color="transparent")
        br.pack(fill="x", padx=18, pady=(0, 16))
        ctk.CTkButton(br, text="⚡  Навчати / довчити (RTX 3050)", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                      height=42, width=262, corner_radius=21, font=ctk.CTkFont("Segoe UI", 13, "bold"),
                      command=self._cmd_train).pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="☁  Бекап ядра → Диск", height=42, width=192, corner_radius=21,
                      fg_color=CARD_HOV, hover_color="#2A2A40", command=self._cmd_backup_gold).pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="Colab T4", fg_color=ACC_VIOLET_D, hover_color=ACC_VIOLET,
                      height=42, width=116, corner_radius=21, command=self._cmd_colab).pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="Експорт ONNX → AntAI", fg_color=ACC_AMBER, hover_color="#FBBF24", text_color="#09090E",
                      height=42, width=184, corner_radius=21, font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=self._cmd_export_onnx).pack(side="left", padx=(0, 8))

        # Живий монітор заліза (RTX 3050 GPU / VRAM / Temp / W + CPU / RAM)
        hw = ctk.CTkFrame(p, fg_color=CARD, corner_radius=14, border_width=1, border_color=LINE)
        hw.pack(fill="x", pady=(0, 10))
        hw_row = ctk.CTkFrame(hw, fg_color="transparent")
        hw_row.pack(fill="x", padx=14, pady=10)
        for ci in range(4):
            hw_row.grid_columnconfigure(ci, weight=1)
        self.hw_gpu = self._make_hw_tile(hw_row, 0, "GPU RTX 3050", "— %", ACC_GREEN)
        self.hw_vram = self._make_hw_tile(hw_row, 1, "VRAM ВІДЕОПАМ'ЯТЬ", "— / — MB", ACC_VIOLET)
        self.hw_temp = self._make_hw_tile(hw_row, 2, "ТЕМП. / ПОТУЖНІСТЬ", "— °C • — W", ACC_AMBER)
        self.hw_cpu = self._make_hw_tile(hw_row, 3, "CPU / RAM", "— % • — GB", ACC_SKY)

        mid = ctk.CTkFrame(p, fg_color="transparent")
        mid.pack(fill="both", expand=True)
        self.txt_hist = ctk.CTkTextbox(mid, width=410, fg_color=CARD, border_width=1, border_color=LINE, corner_radius=14, font=ctk.CTkFont("Consolas", 11))
        self.txt_hist.pack(side="left", fill="y", padx=(0, 10))
        self.txt_train_log = ctk.CTkTextbox(mid, fg_color=INSET, border_width=1, border_color=LINE, corner_radius=14, font=ctk.CTkFont("Consolas", 11))
        self.txt_train_log.pack(side="left", fill="both", expand=True)

    # ---------- 4. 3D МОЗОК ----------
    def _build_brain_view(self, p):
        ctk.CTkLabel(p, text="3D Мозок нейромережі", font=ctk.CTkFont("Segoe UI", 24, "bold"), text_color=TXT).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(p, text="Справжні ваги .pt, жива теплокарта активацій 14×14, ядро 3×3 та ΔW до/після донавчання (100% офлайн)",
                     font=ctk.CTkFont("Segoe UI", 12), text_color=MUT).pack(anchor="w", pady=(0, 12))

        c = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        c.pack(fill="x", pady=(0, 10))
        form = ctk.CTkFrame(c, fg_color="transparent")
        form.pack(fill="x", padx=18, pady=(16, 8))
        def_pt = Path(self.cfg["weights_dir"]) / "best.pt"
        if not def_pt.exists():
            alt = Path(self.cfg["weights_dir"]) / "yolov8n.pt"
            if alt.exists():
                def_pt = alt
        self.ent_pt = self._add_path_row(form, "Модель (.pt):", str(def_pt), [("PyTorch weights", "*.pt")])
        self.ent_prev_pt = self._add_path_row(form, "Попередня .pt (ΔW, опц.):", "", [("PyTorch weights", "*.pt")])
        self.ent_test_img = self._add_path_row(form, "Скріншот для активацій:", "", [("Images", "*.jpg *.png")])

        ar = ctk.CTkFrame(c, fg_color="transparent")
        ar.pack(fill="x", padx=18, pady=(8, 16))
        ctk.CTkButton(ar, text="◈  Побудувати та відкрити 3D-мозок", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                      height=44, width=310, corner_radius=22, font=ctk.CTkFont("Segoe UI", 13, "bold"),
                      command=self._cmd_open_brain).pack(side="left", padx=(0, 14))
        self.lbl_brain_status = ctk.CTkLabel(ar, text="", font=ctk.CTkFont("Consolas", 11), text_color=MUT)
        self.lbl_brain_status.pack(side="left")

        info = ctk.CTkTextbox(p, fg_color=CARD, border_width=1, border_color=LINE, corner_radius=14, font=ctk.CTkFont("Consolas", 12))
        info.pack(fill="both", expand=True)
        info.insert("end", (
            "Підказка:\n"
            "  • Вкажи best.pt (або базовий yolov8n.pt) + будь-який кадр з Ant Challenge.\n"
            "  • У 3D-вікні обертай нейромережу мишкою, клікай по будь-якому нейрону-кульці.\n"
            "  • Праворуч відкриються справжні ваги, гістограма, ядро фільтра 3×3 і жива теплокарта 14×14.\n"
            "  • Щоб побачити, як мозок порозумнішав після помилок — обери v1.pt у полі «Попередня .pt» та v2.pt зверху!\n"
        ))
        info.configure(state="disabled")

    # ---------- 5. GOOGLE ДИСК ----------
    def _build_drive_view(self, p):
        ctk.CTkLabel(p, text="Підключення Google Диска", font=ctk.CTkFont("Segoe UI", 24, "bold"), text_color=TXT).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(p, text="Якщо Google Диск ще не встановлено — програма сама завантажить офіційний інсталятор, перевірить підпис Google LLC і підключиться до BSS_Dataset!",
                     font=ctk.CTkFont("Segoe UI", 12), text_color=MUT).pack(anchor="w", pady=(0, 12))

        card = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        card.pack(fill="x", pady=(0, 10))
        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(16, 6))
        self.lbl_drv_pill = ctk.CTkLabel(hdr, text="  ● ПЕРЕВІРКА  ", font=ctk.CTkFont("Consolas", 11, "bold"),
                                         fg_color="#1E293B", text_color=ACC_AMBER, corner_radius=10, height=26)
        self.lbl_drv_pill.pack(side="left", padx=(0, 12))
        self.lbl_drv_title = ctk.CTkLabel(hdr, text="Перевіряю Google Диск...", font=ctk.CTkFont("Segoe UI", 17, "bold"), text_color=TXT)
        self.lbl_drv_title.pack(side="left")

        self.lbl_drv_detail = ctk.CTkLabel(card, text="Зачекай секунду...", font=ctk.CTkFont("Segoe UI", 12),
                                           text_color=MUT, justify="left", anchor="w", wraplength=820)
        self.lbl_drv_detail.pack(fill="x", padx=18, pady=(4, 12))

        self.pb_drv = ctk.CTkProgressBar(card, height=10, corner_radius=5, progress_color=ACC_GREEN, fg_color=INSET)
        self.pb_drv.set(0)
        self.pb_drv.pack(fill="x", padx=18, pady=(0, 4))
        self.lbl_drv_prog = ctk.CTkLabel(card, text="", font=ctk.CTkFont("Consolas", 11), text_color=ACC_SKY, anchor="w")
        self.lbl_drv_prog.pack(fill="x", padx=18, pady=(0, 12))

        br = ctk.CTkFrame(card, fg_color="transparent")
        br.pack(fill="x", padx=18, pady=(0, 16))
        self.btn_drv_main = ctk.CTkButton(br, text="⬇  Встановити / Запустити Google Диск", height=42, width=286, corner_radius=21,
                                          fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E",
                                          font=ctk.CTkFont("Segoe UI", 13, "bold"), command=self._cmd_install_drive)
        self.btn_drv_main.pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="↗  Відкрити BSS_Dataset", height=42, width=210, corner_radius=21,
                      fg_color=ACC_VIOLET_D, hover_color=ACC_VIOLET, font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=lambda: webbrowser.open(SHARED_ROOT_URL)).pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="Обрати папку...", height=42, width=148, corner_radius=21,
                      fg_color=CARD_HOV, hover_color="#2A2A40", command=self._cmd_pick_hub_manual).pack(side="left", padx=(0, 8))
        ctk.CTkButton(br, text="⇄  Git-граф", height=42, width=130, corner_radius=21,
                      fg_color=USER_BLUE, hover_color="#2563EB", font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      command=self._open_team_dialog).pack(side="right")

        guide = ctk.CTkFrame(p, fg_color=CARD, corner_radius=16, border_width=1, border_color=LINE)
        guide.pack(fill="both", expand=True)
        ctk.CTkLabel(guide, text="Як підключитися за 4 прості кроки", font=ctk.CTkFont("Segoe UI", 14, "bold"), text_color=TXT).pack(anchor="w", padx=18, pady=(14, 8))
        ctk.CTkLabel(
            guide,
            text=(
                "1. Натисни «⬇ Встановити Google Диск» (якщо вже стоїть — кнопка просто запустить його).\n"
                "2. Увійди у свій Gmail у вікні Google Диска.\n"
                "3. Надішли свій Gmail власнику (Богдану), щоб він видав права «Редактор» на папку BSS_Dataset.\n"
                "4. Натисни «↗ Відкрити BSS_Dataset» → у браузері натисни на назву папки → «Організувати» → «Додати ярлик» → «Мій диск».\n\n"
                "Щойно ярлик з'явиться — ця вкладка АВТОМАТИЧНО стане ЗЕЛЕНОЮ (● ПІДКЛЮЧЕНО),\n"
                "і синхронізація команди (⇄ Команда (Git)) запрацює без жодних додаткових налаштувань!"
            ),
            font=ctk.CTkFont("Segoe UI", 12), text_color=MUT, justify="left", anchor="nw",
        ).pack(fill="both", expand=True, padx=18, pady=(0, 14))
        self._drive_busy = False
        self.after(2000, self._drive_poll_tick)

    def _drive_poll_tick(self):
        if self._closing:
            return
        if self._cur_view == VIEW_DRIVE and not getattr(self, "_drive_busy", False):
            self._refresh_drive_status()
        self.after(3000, self._drive_poll_tick)

    def _refresh_drive_status(self):
        def worker():
            st, ttl, dtl = probe_hub_status(self.cfg)
            if st == "ok":
                save_cfg(self.cfg)
            try:
                if not self._closing and self.winfo_exists():
                    self.after(0, lambda: self._apply_drive_ui(st, ttl, dtl))
            except Exception:
                pass
        threading.Thread(target=worker, daemon=True).start()

    def _apply_drive_ui(self, st, ttl, dtl):
        if st == "ok":
            self.lbl_drv_pill.configure(text="  ● ПІДКЛЮЧЕНО  ", fg_color="#123824", text_color=ACC_GREEN)
            self.lbl_drv_title.configure(text=ttl, text_color=ACC_GREEN)
            self.btn_drv_main.configure(text="✓  Google Диск OK", fg_color=ACC_GREEN_D, hover_color=ACC_GREEN, text_color="#FFFFFF")
            self.pb_drv.set(1.0)
        elif st == "needs_shortcut":
            self.lbl_drv_pill.configure(text="  ● ПОТРІБЕН ЯРЛИК  ", fg_color="#3A2D12", text_color=ACC_AMBER)
            self.lbl_drv_title.configure(text=ttl, text_color=ACC_AMBER)
            self.btn_drv_main.configure(text="Перевірити знову", fg_color=ACC_AMBER, hover_color="#FBBF24", text_color="#09090E")
        elif st == "needs_login":
            self.lbl_drv_pill.configure(text="  ● УВІЙДИ В GMAIL  ", fg_color="#3A2D12", text_color=ACC_AMBER)
            self.lbl_drv_title.configure(text=ttl, text_color=ACC_AMBER)
            self.btn_drv_main.configure(text="▶  Запустити Google Диск", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E")
        elif st == "error":
            self.lbl_drv_pill.configure(text="  ● ПОМИЛКА  ", fg_color="#3B1520", text_color=AI_RED)
            self.lbl_drv_title.configure(text=ttl, text_color=AI_RED)
            self.btn_drv_main.configure(text="↻  Повторити", fg_color=AI_RED, hover_color="#FF5573", text_color="#FFFFFF")
        else:
            self.lbl_drv_pill.configure(text="  ● НЕ ВСТАНОВЛЕНО  ", fg_color="#1E293B", text_color=ACC_SKY)
            self.lbl_drv_title.configure(text=ttl, text_color=TXT)
            self.btn_drv_main.configure(text="⬇  Встановити Google Диск", fg_color=ACC_GREEN, hover_color=ACC_GREEN_H, text_color="#09090E")
        self.lbl_drv_detail.configure(text=dtl)

    def _cmd_install_drive(self):
        if getattr(self, "_drive_busy", False):
            return
        self._drive_busy = True
        self.lbl_drv_prog.configure(text="Починаю перевірку Google Диска...")
        self.pb_drv.set(0.05)

        def on_p(msg, frac):
            if not self._closing and self.winfo_exists():
                self.after(0, lambda m=msg, f=frac: (self.lbl_drv_prog.configure(text=m), self.pb_drv.set(max(0.0, min(1.0, float(f))))))

        def worker():
            st, ttl, dtl = download_and_launch_gdrive(on_progress=on_p)
            self._drive_busy = False
            if not self._closing and self.winfo_exists():
                self.after(0, lambda: (self._apply_drive_ui(st, ttl, dtl), self.lbl_drv_prog.configure(text="")))
        threading.Thread(target=worker, daemon=True).start()

    def _cmd_pick_hub_manual(self):
        d = filedialog.askdirectory(title="Обери папку BSS_Dataset на Google Диску")
        if d:
            self.cfg["shared_hub_dir"] = d
            save_cfg(self.cfg)
            self._refresh_drive_status()

    def _add_path_row(self, parent, label, val, ftypes):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=4)
        ctk.CTkLabel(row, text=label, width=210, anchor="w", text_color=MUT).pack(side="left")
        ent = ctk.CTkEntry(row, height=34, fg_color=INSET, border_color=LINE, corner_radius=10)
        if val:
            ent.insert(0, val)
        ent.pack(side="left", fill="x", expand=True, padx=8)
        ctk.CTkButton(row, text="Огляд", width=86, height=34, corner_radius=10, fg_color=CARD_HOV, hover_color="#2A2A40",
                      command=lambda: self._browse_into(ent, ftypes)).pack(side="left")
        return ent

    def _browse_into(self, ent, ftypes):
        p = filedialog.askopenfilename(filetypes=ftypes)
        if p:
            ent.delete(0, "end")
            ent.insert(0, p)

    # ---------- ДІЇ ----------
    def _log_slice(self, msg):
        self.txt_slice_log.insert("end", msg + "\n")
        self.txt_slice_log.see("end")

    def _log_train(self, msg):
        self.txt_train_log.insert("end", msg + "\n")
        self.txt_train_log.see("end")

    def _toast(self, msg, color=ACC_AMBER):
        self.lbl_toast.configure(text=msg, text_color=color)

    def _set_busy(self, busy, label="ГОТОВИЙ", color=ACC_GREEN):
        self._busy = busy
        self.lbl_deck_state.configure(text=f"● {label}", text_color=color)

    def _count_pending_edits(self):
        hist = load_history()
        runs = hist.get("runs", [])
        last_total = int(runs[-1].get("train", 0)) + int(runs[-1].get("val", 0)) if runs else 0
        ver_cnt = sum(1 for v in self._meta.values() if v.get("verified"))
        he_cnt = len(load_hard_examples().get("frames", {}))
        # Показуємо скільки перевірених кадрів додалося поверх попереднього прогону (або кількість помилок!)
        last_ver = int(hist.get("last_verified_count", last_total))
        new_ver = max(0, ver_cnt - last_ver)
        return new_ver, he_cnt, ver_cnt

    def _refresh_all_stats(self):
        gs = gold_stats(self.cfg)
        hist = load_history()
        he = load_hard_examples()
        bv = hist.get("best_version") or "немає"
        bm = hist.get("best_map50_95", -1.0)
        bm_txt = f"{bm:.3f}" if bm >= 0 else "—"
        err_cnt = len(he.get("frames", {}))
        new_ver, _he_cnt, ver_cnt = self._count_pending_edits()
        self.lbl_deck_model.configure(text=f"Модель: {bv} (mAP {bm_txt})")
        self.lbl_deck_gold.configure(text=f"Ядро: {gs['total']} ({gs['size_mb']} МБ)")
        self.lbl_deck_err.configure(text=f"Помилок у пам’яті: {err_cnt}")
        if new_ver > 0 or err_cnt > 0:
            lbl_btn = f"⚡ Довчити (+{new_ver} • {err_cnt} пом.)"
            self.btn_deck_retrain.configure(text=lbl_btn, fg_color=ACC_GREEN, text_color="#09090E", hover_color=ACC_GREEN_H)
            self.btn_top_retrain.configure(text=lbl_btn, fg_color=ACC_GREEN, text_color="#09090E", hover_color=ACC_GREEN_H, width=212)
        else:
            self.btn_deck_retrain.configure(text="⚡ Довчити (0 нових)", fg_color=CARD_HOV, text_color=MUT, hover_color="#2A2A40")
            self.btn_top_retrain.configure(text="⚡ Довчити (0)", fg_color=CARD_HOV, text_color=MUT, hover_color="#2A2A40", width=136)
        self.lbl_gold.configure(text=f"Золоте ядро: {gs['train']} train / {gs['val']} val (усього {gs['total']}, {gs['size_mb']} МБ) • перевірено: {ver_cnt} • помилок (×3): {err_cnt}")

        self.txt_hist.delete("1.0", "end")
        self.txt_hist.insert("end", "=== ІСТОРІЯ ВАГІВ ===\n")
        for r in reversed(hist.get("runs", [])):
            star = " ★ BEST" if r.get("promoted") else ""
            self.txt_hist.insert("end", f"{r['version']} | {r['train']}+{r['val']} | mAP50={r['map50']:.3f} | 50-95={r['map50_95']:.3f}{star}\n")
        if not hist.get("runs"):
            self.txt_hist.insert("end", "Поки немає навчених версій.\n")
        threading.Thread(target=self._check_env_bg, daemon=True).start()

    def _cmd_quick_retrain(self):
        if self._busy:
            self._toast("Зараз уже йде процес...", ACC_AMBER)
            return
        self._save_current_labels(mark_verified=False)
        new_ver, err_cnt, ver_cnt = self._count_pending_edits()
        if not messagebox.askyesno(
            "Швидке донавчання на правках",
            f"Перевірено кадрів: {ver_cnt} (нових: +{new_ver})\n"
            f"Помилок у пам’яті (×3 вага): {err_cnt}\n\n"
            "Зараз перенесу всі правки у золоте ядро, довчу нову версію моделі на RTX 3050 (30 епох, batch=4),\n"
            "оновлю рамки на решті кадрів та перезберу 3D-мозок (ΔW до/після)?"
        ):
            return
        self._set_busy(True, "ДОВЧАЮ", ACC_GREEN)
        self._switch_view(VIEW_TRAIN)
        self.txt_train_log.delete("1.0", "end")

        def worker():
            from trainer_core import load_history as _lh, save_history as _sh
            old_best = Path(self.cfg["weights_dir"]) / "best.pt"
            prev_copy = Path(self.cfg["weights_dir"]) / "_prev_for_diff.pt"
            if old_best.exists():
                import shutil
                shutil.copy2(old_best, prev_copy)
            st = promote_staging_to_gold(self.cfg, only_verified=True)
            self.after(0, lambda: self._log_train(f"Ядро оновлено: {st['train']} train / {st['val']} val (+{st.get('hard_copies', 0)} копій помилок ×3)"))
            res = run_training(self.cfg, epochs=30, imgsz=int(self.ent_imgsz.get() or 640), batch=int(self.ent_batch.get() or 4),
                               fine_tune=True, auto_cleanup=False,
                               on_log=lambda s: self.after(0, lambda t=s: self._log_train(t)))
            if res.get("ok"):
                hist = _lh()
                hist["last_verified_count"] = ver_cnt
                _sh(hist)
                self.after(0, lambda: self._log_train("Перескановую неперевірені кадри новою моделлю..."))
                pre = prelabel_staging(self.cfg, mode="yolo", on_progress=lambda m, p, lg=True: self.after(0, lambda t=m: self._log_train(t)))
                self.after(0, lambda: self._log_train(f"Active Learning: {pre}"))
                if old_best.exists():
                    imgs = sorted((Path(self.cfg["staging_dir"]) / "images").glob("*.jpg"))
                    t_img = str(imgs[0]) if imgs else None
                    export_brain_html(str(old_best), BASE_DIR / "brain_3d.html", str(prev_copy) if prev_copy.exists() else None, t_img, ml_python=self.cfg.get("ml_venv_python"))
            self.after(0, lambda: (self._done_train(res), self._load_staging_frames()))

        threading.Thread(target=worker, daemon=True).start()

    def _check_env_bg(self):
        env = check_ml_env(self.cfg)
        if env.get("ultralytics") and env.get("torch"):
            dev = f"CUDA: {env['gpu']}" if env.get("cuda") else "CPU"
            txt = f"ML готовий: PyTorch {env['torch']} ({dev}) • ultralytics {env['ultralytics']}"
            col = ACC_GREEN
        else:
            txt = "PyTorch / ultralytics не знайдено у .venv на D:\\макросв1."
            col = ACC_AMBER
        try:
            if self.winfo_exists():
                self.after(0, lambda: self.lbl_ml_env.configure(text=txt, text_color=col))
        except Exception:
            pass

    def _pick_source_files(self):
        for p in filedialog.askopenfilenames(filetypes=[("Відео / Архів", "*.mp4 *.zip")]):
            if p not in self._sources:
                self._sources.append(p)
        self._update_sources_label()

    def _pick_source_dir(self):
        d = filedialog.askdirectory()
        if d and d not in self._sources:
            self._sources.append(d)
            self._update_sources_label()

    def _pick_gdrive_incoming(self):
        gd = self.cfg.get("gdrive_incoming", "")
        if gd and Path(gd).exists():
            if gd not in self._sources:
                self._sources.append(gd)
            self._update_sources_label()
            self._log_slice(f"Додано Google Диск: {gd}")
        else:
            messagebox.showwarning("Google Диск", f"Папку не знайдено:\n{gd}")

    def _update_sources_label(self):
        self.lbl_sources.configure(text="Поки нічого не вибрано." if not self._sources else "\n".join(self._sources[:4]))

    def _cmd_slice(self):
        if self._busy or not self._sources:
            if not self._sources:
                messagebox.showinfo("Нарізка", "Спочатку вибери відео, ZIP або папку.")
            return
        budget = max(1, int(self.ent_budget.get() or 250))
        every = max(0.1, float(self.ent_every.get() or 0.5))
        blur = max(0.0, float(self.ent_blur.get() or 0.0))
        skip = bool(self.var_skip_done.get())
        auto_pre = bool(self.var_auto_prelabel.get())
        self._set_busy(True, "НАРІЗКА", ACC_GREEN)
        self.pb_slice.set(0.02)

        def on_p(msg, frac, log_line=True):
            self.after(0, lambda: (
                self.lbl_prog_txt.configure(text=msg),
                self.pb_slice.set(max(0.0, min(1.0, float(frac)))),
                self._log_slice(msg) if log_line else None,
            ))

        def worker():
            res = slice_sources_to_staging(self._sources, self.cfg, max_frames=budget, every_s=every,
                                           min_blur=blur, skip_processed=skip, on_progress=on_p)
            pre = None
            if auto_pre and res.get("ok"):
                self.after(0, lambda: self._set_busy(True, "АВТОРОЗМІТКА", ACC_VIOLET))
                pre = prelabel_staging(self.cfg, mode="auto", on_progress=on_p)
            self.after(0, lambda: self._done_slice(res, pre))

        threading.Thread(target=worker, daemon=True).start()

    def _done_slice(self, res, pre=None):
        self._set_busy(False, "ГОТОВИЙ", ACC_GREEN)
        self.pb_slice.set(1.0)
        msg = f"Готово: +{res.get('kept', 0)} кадрів (дублі: {res.get('dups', 0)}, мило: {res.get('blurry', 0)})."
        if pre and pre.get("ok"):
            msg += f" | {pre.get('mode')}: впевнені={pre.get('confident', 0)}, спірні={pre.get('uncertain', 0)}, порожні={pre.get('empty', 0)}."
        self.lbl_prog_txt.configure(text=msg)
        self._log_slice(msg)
        self._load_staging_frames()

    def _cmd_prelabel(self):
        if self._busy:
            return
        self._set_busy(True, "АВТОРОЗМІТКА", ACC_VIOLET)

        def on_p(msg, frac, log_line=True):
            self.after(0, lambda: (
                self.lbl_prog_txt.configure(text=msg),
                self.pb_slice.set(max(0.0, min(1.0, float(frac)))),
                self._log_slice(msg) if log_line else None,
            ))

        def worker():
            res = prelabel_staging(self.cfg, mode="auto", on_progress=on_p)
            self.after(0, lambda: self._done_slice({"kept": 0, "dups": 0, "blurry": 0}, res))

        threading.Thread(target=worker, daemon=True).start()

    def _cmd_cleanup(self):
        if not messagebox.askyesno("Очищення", "Видалити тимчасові кадри зі staging/?\n(Золоте ядро, пам’ять помилок та ваги НЕ чіпаються!)"):
            return
        res = cleanup_staging(self.cfg)
        self._log_slice(f"Очищено {res['removed_files']} файлів ({res['freed_mb']} МБ).")
        self._load_staging_frames()

    # ---------- СТУДІЯ РОЗМІТКИ ----------
    def _load_staging_frames(self):
        st = Path(self.cfg["staging_dir"])
        img_dir = st / "images"
        mp = st / "meta.json"
        self._meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) if img_dir.exists() else []
        flt = self.cmb_filter.get() if hasattr(self, "cmb_filter") else "Усі"
        if flt == "Спірні":
            files = [p for p in files if self._meta.get(p.name, {}).get("bucket") == "uncertain"]
        elif flt == "Впевнені":
            files = [p for p in files if self._meta.get(p.name, {}).get("bucket") == "confident"]
        elif flt == "Порожні":
            files = [p for p in files if self._meta.get(p.name, {}).get("bucket") == "empty"]
        elif flt == "Неперевірені":
            files = [p for p in files if not self._meta.get(p.name, {}).get("verified")]
        files.sort(key=lambda p: (
            1 if self._meta.get(p.name, {}).get("verified") else 0,
            0 if self._meta.get(p.name, {}).get("bucket") == "uncertain" else 1,
            -float(self._meta.get(p.name, {}).get("uncertainty", 0.5)),
            p.name,
        ))
        self._frame_files = files
        self._cur_idx = min(self._cur_idx, max(0, len(files) - 1))
        self._open_current_frame()

    def _open_current_frame(self):
        self._sel_box = -1
        self._hover_box = -1
        self._undo_stack.clear()
        self._retry_attempt = 0
        if not self._frame_files:
            self._pil_img = None
            self._cur_boxes = []
            self._initial_ai_boxes = []
            self.lbl_frame_info.configure(text="Кадр 0 / 0")
            self.lbl_unc.configure(text="Спочатку наріж відео")
            self.box_list.delete(0, "end")
            self.canvas.delete("all")
            return
        fp = self._frame_files[self._cur_idx]
        bgr = imread_unicode(fp)
        self._pil_img = Image.fromarray(bgr[:, :, ::-1]) if bgr is not None else None
        self._cur_boxes = read_rich_boxes(self.cfg, fp.stem)
        self._initial_ai_boxes = [dict(b) for b in self._cur_boxes if b.get("source", "ai") == "ai"]
        m = self._meta.get(fp.name, {})
        ver_cnt = sum(1 for f in self._frame_files if self._meta.get(f.name, {}).get("verified"))
        vmark = "  ✓" if m.get("verified") else ""
        self.lbl_frame_info.configure(text=f"Кадр {self._cur_idx + 1} / {len(self._frame_files)}{vmark}")
        bmap = {"confident": "Впевнений", "uncertain": "Спірний", "empty": "Порожній"}
        bl = bmap.get(m.get("bucket", ""), "—")
        self.lbl_unc.configure(text=f"{bl} • перевірено {ver_cnt}/{len(self._frame_files)}")
        self._refresh_box_list()
        self._redraw_canvas()

    def _save_current_labels(self, mark_verified=False):
        if not self._frame_files:
            return
        fp = self._frame_files[self._cur_idx]
        write_rich_boxes(self.cfg, fp.stem, self._cur_boxes)
        if mark_verified:
            fb = record_mistake_feedback(self.cfg, fp.name, self._initial_ai_boxes, self._cur_boxes)
            if fb.get("recorded"):
                self._toast(f"Запам’ятав помилку ШІ! (зайві: {fb['false_pos']}, пропущені: {fb['missed']}, клас: {fb['reclassified']})", ACC_GREEN)
            else:
                self._toast("Кадр підтверджено ✓", ACC_GREEN)
            mp = Path(self.cfg["staging_dir"]) / "meta.json"
            disk_meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
            entry = disk_meta.setdefault(fp.name, dict(self._meta.get(fp.name, {})))
            entry["verified"] = True
            self._meta[fp.name] = entry
            mp.write_text(json.dumps(disk_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            self._refresh_all_stats()

    def _cmd_retry_ai(self):
        if not self._frame_files or self._busy:
            return
        fp = self._frame_files[self._cur_idx]
        att = self._retry_attempt
        self._retry_attempt += 1
        self._toast(f"ШІ пробує знову (спроба #{att + 1})...", ACC_AMBER)
        self._set_busy(True, "ПЕРЕВІРКА", ACC_VIOLET)

        def worker():
            ok, ai_boxes, desc = retry_predict_frame(self.cfg, fp, attempt=att)
            self.after(0, lambda: self._done_retry(ok, ai_boxes, desc))

        threading.Thread(target=worker, daemon=True).start()

    def _done_retry(self, ok, ai_boxes, desc):
        self._set_busy(False, "ГОТОВИЙ", ACC_GREEN)
        if not ok:
            self._toast(desc, AI_RED)
            return
        # Зберігаємо ВСІ твої сині рамки (source=='user'), замінюємо тільки червоні пропозиції ШІ!
        user_kept = [b for b in self._cur_boxes if b.get("source") == "user"]
        self._cur_boxes = ai_boxes + user_kept
        self._initial_ai_boxes = [dict(b) for b in ai_boxes]
        self._sel_box = -1
        self._save_current_labels(mark_verified=False)
        self._refresh_box_list()
        self._redraw_canvas()
        self._toast(desc + " (сині твої рамки збережено!)", ACC_SKY)

    def _verify_and_next(self):
        if not self._frame_files:
            return
        self._save_current_labels(mark_verified=True)
        if self._cur_idx < len(self._frame_files) - 1:
            self._cur_idx += 1
        self._open_current_frame()

    def _step_frame(self, delta):
        if not self._frame_files:
            return
        self._save_current_labels(mark_verified=False)
        self._cur_idx = max(0, min(len(self._frame_files) - 1, self._cur_idx + delta))
        self._open_current_frame()

    def _approve_all_confident(self):
        mp = Path(self.cfg["staging_dir"]) / "meta.json"
        disk_meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        cnt = 0
        for name, m in disk_meta.items():
            if m.get("bucket") == "confident" and not m.get("verified"):
                m["verified"] = True
                cnt += 1
        mp.write_text(json.dumps(disk_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._meta = disk_meta
        self._toast(f"Схвалено впевнених кадрів: {cnt}" if cnt else "Поки немає впевнених (з’являться після v1.pt)", ACC_GREEN if cnt else ACC_AMBER)
        self._load_staging_frames()

    def _select_class(self, idx):
        self._cur_cls = idx
        for i, b in enumerate(self._cls_btns):
            b.configure(fg_color=USER_BLUE if i == idx else CARD_HOV, text_color="#FFFFFF" if i == idx else TXT)
        # Якщо вибрана рамка — перекласифікуємо її у СИНЮ твою!
        if 0 <= self._sel_box < len(self._cur_boxes):
            self._cur_boxes[self._sel_box]["cls"] = idx
            self._cur_boxes[self._sel_box]["source"] = "user"
            self._save_current_labels(mark_verified=False)
            self._refresh_box_list()
            self._redraw_canvas()
            self._toast(f"Перекласифіковано → {self.classes[idx]} (ТИ)", USER_BLUE)

    def _refresh_box_list(self):
        self.box_list.delete(0, "end")
        for i, b in enumerate(self._cur_boxes):
            c = int(b["cls"])
            nm = self.classes[c] if 0 <= c < len(self.classes) else f"c{c}"
            who = "ТИ" if b.get("source") == "user" else "ШІ"
            cf = f" {int(b['conf']*100)}%" if b.get("conf") is not None else ""
            self.box_list.insert("end", f"[{who}] {nm}{cf}")
            self.box_list.itemconfig(i, fg=USER_BLUE if b.get("source") == "user" else AI_RED)
        if 0 <= self._sel_box < len(self._cur_boxes):
            self.box_list.selection_set(self._sel_box)

    def _on_listbox_sel(self, _evt):
        sel = self.box_list.curselection()
        self._sel_box = int(sel[0]) if sel else -1
        self._redraw_canvas()

    def _delete_selected_box(self):
        if 0 <= self._sel_box < len(self._cur_boxes):
            removed = self._cur_boxes.pop(self._sel_box)
            self._undo_stack.append(removed)
            self._sel_box = -1
            self._hover_box = -1
            self._save_current_labels(mark_verified=False)
            self._refresh_box_list()
            self._redraw_canvas()
            if removed.get("source") != "user":
                self._toast("Хибну рамку ШІ прибрано (Ctrl+Z — повернути • ✓ — запам’ятати)", AI_RED)
            else:
                self._toast("Твою рамку прибрано (Ctrl+Z — повернути)", ACC_SKY)

    def _undo_delete(self):
        if not self._undo_stack:
            return
        restored = self._undo_stack.pop()
        self._cur_boxes.append(restored)
        self._sel_box = len(self._cur_boxes) - 1
        self._save_current_labels(mark_verified=False)
        self._refresh_box_list()
        self._redraw_canvas()
        self._toast("Повернув рамку (Undo)!", ACC_GREEN)

    def _delete_current_frame(self):
        if not self._frame_files:
            return
        fp = self._frame_files[self._cur_idx]
        fp.unlink(missing_ok=True)
        (Path(self.cfg["staging_dir"]) / "labels" / f"{fp.stem}.txt").unlink(missing_ok=True)
        (Path(self.cfg["staging_dir"]) / "boxes_meta" / f"{fp.stem}.json").unlink(missing_ok=True)
        mp = Path(self.cfg["staging_dir"]) / "meta.json"
        disk_meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        disk_meta.pop(fp.name, None)
        mp.write_text(json.dumps(disk_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._meta = disk_meta
        self._frame_files.pop(self._cur_idx)
        self._cur_idx = min(self._cur_idx, max(0, len(self._frame_files) - 1))
        self._open_current_frame()

    def _redraw_canvas(self):
        self.canvas.delete("all")
        if self._pil_img is None:
            return
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self._pil_img.size
        scale = min(cw / iw, ch / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self._img_rect = (ox, oy, dw, dh)
        resized = self._pil_img.resize((dw, dh), Image.BILINEAR)
        self._tk_img = ImageTk.PhotoImage(resized)
        self.canvas.create_image(ox, oy, anchor="nw", image=self._tk_img)

        for i, b in enumerate(self._cur_boxes):
            c, cx, cy, w, h = int(b["cls"]), b["cx"], b["cy"], b["w"], b["h"]
            x0, y0 = ox + (cx - w * 0.5) * dw, oy + (cy - h * 0.5) * dh
            x1, y1 = ox + (cx + w * 0.5) * dw, oy + (cy + h * 0.5) * dh
            is_user = b.get("source") == "user"
            is_hov = (i == self._hover_box)
            col = USER_BLUE if is_user else AI_RED
            if is_hov:
                self.canvas.create_rectangle(x0 - 2, y0 - 2, x1 + 2, y1 + 2, outline="#FDE047", width=3, dash=(6, 3))
            lw = 4 if (i == self._sel_box or is_hov) else 3
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=col, width=lw)
            nm = self.classes[c] if 0 <= c < len(self.classes) else f"c{c}"
            who = "ТИ" if is_user else "ШІ"
            cf = f" {int(b['conf']*100)}%" if (not is_user and b.get("conf") is not None) else ""
            tag = f"{who} • {nm}{cf}" + ("  [ПКМ ✕]" if is_hov else "")
            ty0 = max(oy, y0 - 19)
            tag_w = int(len(tag) * 6.8 + 10)
            tx0 = max(ox, min(x0, ox + dw - tag_w))
            fill_tag = "#CA8A04" if is_hov else col
            self.canvas.create_rectangle(tx0, ty0, tx0 + tag_w, ty0 + 19, fill=fill_tag, outline="")
            self.canvas.create_text(tx0 + 5, ty0 + 9.5, anchor="w", text=tag, fill="#FFFFFF", font=("Segoe UI", 9, "bold"))

    def _canvas_to_norm(self, x, y):
        ox, oy, dw, dh = self._img_rect
        return max(0.0, min(1.0, (x - ox) / max(1, dw))), max(0.0, min(1.0, (y - oy) / max(1, dh)))

    def _hit_box(self, nx, ny):
        """Повертає НАЙМЕНШУ за площею рамку під курсором (щоб велика рамка не заважала прибрати дрібну!)."""
        best_i = -1
        best_area = 999.0
        for i, b in enumerate(self._cur_boxes):
            if (b["cx"] - b["w"] * 0.5) <= nx <= (b["cx"] + b["w"] * 0.5) and (b["cy"] - b["h"] * 0.5) <= ny <= (b["cy"] + b["h"] * 0.5):
                area = b["w"] * b["h"]
                if area < best_area:
                    best_area = area
                    best_i = i
        return best_i

    def _on_canvas_motion(self, e):
        if self._drag_start is not None or self._pil_img is None:
            return
        hi = self._hit_box(*self._canvas_to_norm(e.x, e.y))
        if hi != self._hover_box:
            self._hover_box = hi
            self.canvas.configure(cursor="X_cursor" if hi >= 0 else "crosshair")
            self._redraw_canvas()

    def _on_canvas_leave(self, _e):
        if self._hover_box != -1:
            self._hover_box = -1
            self.canvas.configure(cursor="crosshair")
            self._redraw_canvas()

    def _on_canvas_down(self, e):
        if self._pil_img is not None:
            self._drag_start = (e.x, e.y)

    def _on_canvas_drag(self, e):
        if self._drag_start is None:
            return
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            self._drag_start[0], self._drag_start[1], e.x, e.y,
            outline=USER_BLUE, width=3, dash=(5, 2),
        )

    def _on_canvas_up(self, e):
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        if self._drag_start is None or self._pil_img is None:
            return
        sx, sy = self._drag_start
        self._drag_start = None
        if abs(e.x - sx) < 6 or abs(e.y - sy) < 6:
            nx, ny = self._canvas_to_norm(e.x, e.y)
            self._sel_box = self._hit_box(nx, ny)
            self._refresh_box_list()
            self._redraw_canvas()
            return
        x0, y0 = self._canvas_to_norm(min(sx, e.x), min(sy, e.y))
        x1, y1 = self._canvas_to_norm(max(sx, e.x), max(sy, e.y))
        w, h = x1 - x0, y1 - y0
        if w > 0.008 and h > 0.008:
            self._cur_boxes.append({
                "cls": self._cur_cls, "cx": (x0 + x1) * 0.5, "cy": (y0 + y1) * 0.5,
                "w": w, "h": h, "source": "user", "conf": None,
            })
            self._sel_box = len(self._cur_boxes) - 1
            self._save_current_labels(mark_verified=False)
            self._refresh_box_list()
            self._redraw_canvas()
            self._toast(f"Додано твою рамку (синя): {self.classes[self._cur_cls]}", USER_BLUE)

    def _on_canvas_rclick(self, e):
        hi = self._hit_box(*self._canvas_to_norm(e.x, e.y))
        if hi >= 0:
            self._sel_box = hi
            self._delete_selected_box()
            # Одразу підсвічуємо наступну рамку під курсором (зручно швидко чистити пачки багів!)
            self._hover_box = self._hit_box(*self._canvas_to_norm(e.x, e.y))
            self.canvas.configure(cursor="X_cursor" if self._hover_box >= 0 else "crosshair")
            self._redraw_canvas()

    def _bind_hotkeys(self):
        self.bind("<Delete>", lambda _e: self._hotkey("del"))
        self.bind("<Left>", lambda _e: self._hotkey("prev"))
        self.bind("<Right>", lambda _e: self._hotkey("next"))
        self.bind("<space>", lambda _e: self._hotkey("verify"))
        self.bind("<Return>", lambda _e: self._hotkey("verify"))
        self.bind("a", lambda _e: self._hotkey("prev"))
        self.bind("d", lambda _e: self._hotkey("next"))
        self.bind("r", lambda _e: self._hotkey("retry"))
        self.bind("<Control-z>", lambda _e: self._hotkey("undo"))
        self.bind("<Control-Z>", lambda _e: self._hotkey("undo"))
        for i in range(min(6, len(self.classes))):
            self.bind(str(i + 1), lambda _e, idx=i: self._hotkey_cls(idx))

    def _hotkey_cls(self, idx):
        if self._cur_view == VIEW_LABEL and not isinstance(self.focus_get(), tk.Entry):
            self._select_class(idx)

    def _hotkey(self, act):
        if self._cur_view != VIEW_LABEL or isinstance(self.focus_get(), tk.Entry):
            return
        if act == "del":
            self._delete_selected_box()
        elif act == "prev":
            self._step_frame(-1)
        elif act == "next":
            self._step_frame(1)
        elif act == "verify":
            self._verify_and_next()
        elif act == "retry":
            self._cmd_retry_ai()
        elif act == "undo":
            self._undo_delete()

    def _cmd_promote_gold(self):
        self._save_current_labels(mark_verified=False)
        st = promote_staging_to_gold(self.cfg, only_verified=True)
        messagebox.showinfo("Золоте ядро", f"Додано кадрів: {st['added']} (підсилених помилок ×3: +{st.get('hard_copies', 0)})\nУсього: {st['train']} train / {st['val']} val ({st['size_mb']} МБ)")
        self._refresh_all_stats()

    # ---------- НАВЧАННЯ ----------
    def _cmd_train(self):
        if self._busy:
            return
        ep = max(1, int(self.ent_ep.get() or 60))
        imgsz = max(320, int(self.ent_imgsz.get() or 640))
        batch = max(1, int(self.ent_batch.get() or 8))
        ft = bool(self.var_ft.get())
        ac = bool(self.var_autoclean.get())
        promote_staging_to_gold(self.cfg, only_verified=True)
        self._set_busy(True, "НАВЧАННЯ", ACC_GREEN)
        self.txt_train_log.delete("1.0", "end")

        def worker():
            res = run_training(self.cfg, epochs=ep, imgsz=imgsz, batch=batch, fine_tune=ft, auto_cleanup=ac,
                               on_log=lambda s: self.after(0, lambda t=s: self._log_train(t)))
            self.after(0, lambda: self._done_train(res))

        threading.Thread(target=worker, daemon=True).start()

    def _done_train(self, res):
        self._set_busy(False, "ГОТОВИЙ", ACC_GREEN)
        if res.get("ok"):
            from trainer_core import save_history as _sh
            hist = load_history()
            hist["last_verified_count"] = sum(1 for v in self._meta.values() if v.get("verified"))
            _sh(hist)
            rec = res["record"]
            msg = f"Готово {rec['version']}! mAP50={rec['map50']:.3f}, mAP50-95={rec['map50_95']:.3f}. "
            if rec.get("prev_same_val_map50_95") is not None:
                msg += f"(було на тому ж val: {rec['prev_same_val_map50_95']:.3f}). "
            msg += "★ Підвищено до best.pt!" if res["promoted"] else "Старий best.pt точніший — залишено!"
            self._log_train(msg)
            messagebox.showinfo("Навчання завершено", msg)
        else:
            self._log_train("ПОМИЛКА: " + res.get("message", ""))
            messagebox.showerror("Навчання", res.get("message", ""))
        self._refresh_all_stats()

    def _cmd_backup_gold(self):
        ok, msg = backup_gold_to_gdrive(self.cfg)
        self._log_train(msg)
        messagebox.showinfo("Google Диск", msg) if ok else messagebox.showwarning("Google Диск", msg)

    def _cmd_colab(self):
        p = generate_colab_notebook(self.cfg)
        self._log_train(f"Ноутбук Colab T4: {p}")
        messagebox.showinfo("Google Colab T4", f"Збережено:\n{p}")

    def _cmd_export_onnx(self):
        ok, msg = export_best_to_onnx(self.cfg)
        self._log_train(msg)
        messagebox.showinfo("ONNX", msg) if ok else messagebox.showerror("ONNX", msg)

    # ---------- 3D МОЗОК ----------
    def _cmd_open_brain(self):
        pt = self.ent_pt.get().strip() or None
        prev_pt = self.ent_prev_pt.get().strip() or None
        img = self.ent_test_img.get().strip() or None
        self.lbl_brain_status.configure(text="Зчитую справжні ваги...", text_color=ACC_AMBER)

        def worker():
            ok, out_html, info = export_brain_html(pt, BASE_DIR / "brain_3d.html", prev_pt, img, ml_python=self.cfg.get("ml_venv_python"))
            self.after(0, lambda: self._done_brain(ok, out_html, info))

        threading.Thread(target=worker, daemon=True).start()

    def _done_brain(self, ok, out_html, info):
        if ok:
            if info.get("has_model"):
                self.lbl_brain_status.configure(text=f"OK: {info['model_name']} • {info['total_params']:,} ваг • {info['layers']} шарів", text_color=ACC_GREEN)
            else:
                self.lbl_brain_status.configure(text="Порожній режим (.pt не знайдено)", text_color=ACC_AMBER)
            webbrowser.open(out_html.resolve().as_uri())
        else:
            self.lbl_brain_status.configure(text=f"Помилка: {info.get('error', '')[:80]}", text_color=AI_RED)


if __name__ == "__main__":
    app = BSSTrainerApp()
    app.mainloop()
