"""Generate publication-style clean figures from leak-free TriviaQA probe results.

Reads:
  - results/clean_post_training_results.json
  - results/scored_questions_N2000_K8_T0.7.csv
  - results/probe_L21_bundle_N2000.pt (only specific layers needed, low-RAM)

Writes (in figures/):
  - fig_clean_1_redistribution.png
  - fig_clean_2_layer_emergence.png
  - fig_clean_3_species_signatures.png
  - fig_clean_4_operating_point.png
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / "figures"

sys.path.insert(0, str(SRC_DIR))
import post_training_analysis as pta  # noqa: E402

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# 2x supersampled canvas -> downsampled to 1600x760 for crisp anti-aliased rendering
W2, H2 = 3200, 1520
W1, H1 = 1600, 760

C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_TEAL = "#0F766E"
C_TEAL_LIGHT = "#5EEAD4"
C_PURPLE = "#7C3AED"
C_PURPLE_SOFT = "#C4B5FD"
C_AMBER = "#D97706"
C_CRIMSON = "#DC2626"
C_SKY = "#0284C7"
C_SLATE = "#64748B"
C_LIGHT_SLATE = "#94A3B8"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


F_SUP = load_font(FONT_BOLD_PATH, 42)
F_SUB = load_font(FONT_REG_PATH, 26)
F_H2 = load_font(FONT_BOLD_PATH, 31)
F_BODY = load_font(FONT_REG_PATH, 24)
F_BODY_B = load_font(FONT_BOLD_PATH, 24)
F_SMALL = load_font(FONT_REG_PATH, 21)
F_SMALL_B = load_font(FONT_BOLD_PATH, 21)
F_MONO = load_font(FONT_MONO_PATH, 20)


def text_size(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), txt, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(draw: ImageDraw.ImageDraw, x: float, y: float, txt: str, font: ImageFont.ImageFont, fill: str) -> None:
    tw, th = text_size(draw, txt, font)
    draw.text((x - tw / 2.0, y - th / 2.0), txt, font=font, fill=fill)


def draw_right_text(draw: ImageDraw.ImageDraw, x: float, y: float, txt: str, font: ImageFont.ImageFont, fill: str) -> None:
    tw, th = text_size(draw, txt, font)
    draw.text((x - tw, y - th / 2.0), txt, font=font, fill=fill)


def draw_dashed_line(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, fill: str, width: int = 3, dash: int = 14, gap: int = 10) -> None:
    dx, dy = x1 - x0, y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=fill, width=width)
        pos += dash + gap


def draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str) -> None:
    draw.text((70, 36), title, font=F_SUP, fill=C_TEXT)
    draw.text((70, 92), subtitle, font=F_SUB, fill=C_MUTED)
    draw.line([(70, 134), (W2 - 70, 134)], fill=C_GRID, width=3)


def draw_panel_box(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, title: str) -> None:
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=C_PANEL, outline=C_BORDER, width=2)
    draw.text((x0 + 28, y0 + 20), title, font=F_H2, fill=C_TEXT)


def save_canvas(img: Image.Image, out_name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / out_name
    resample = getattr(Image, "Resampling", Image).LANCZOS
    small = img.resize((W1, H1), resample=resample)
    small.save(out_path, format="PNG")
    return out_path


def load_layers_bf16(z: zipfile.ZipFile, idx_name: str, dedup_idx: np.ndarray, layers: list[int]) -> dict[int, np.ndarray]:
    raw = z.read(f"probe_L21_bundle_N2000/data/{idx_name}")
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(2000, 33, 4096)[dedup_idx]
    out = {}
    for l in layers:
        out[l] = (u16[:, l, :].astype(np.uint32) << 16).view(np.float32)
    return out


def compute_aux_data(clean: dict) -> dict:
    """Compute exact cos(w_err_I, w_conf_I), FN score distributions, and operating-point recall curves."""
    with open(RESULTS_DIR / "scored_questions_N2000_K8_T0.7.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    raw_cw_ids = [i for i, r in enumerate(rows) if r["bucket"] == "CW"]
    fn_ids = {raw_cw_ids[k - 1] for k in pta.AUDITED_INSTR_CW_FALSE_NEG_1BASED}

    seen_q: set[str] = set()
    dedup_idx_list: list[int] = []
    u_rows: list[dict] = []
    for i, r in enumerate(rows):
        if r["q"] not in seen_q:
            seen_q.add(r["q"])
            rc = dict(r)
            rc["orig_idx"] = i
            dedup_idx_list.append(i)
            u_rows.append(rc)
    dedup_idx = np.array(dedup_idx_list, dtype=int)
    n_u = len(u_rows)

    clean_bi = []
    y_i = np.zeros(n_u, dtype=int)
    y_b = np.zeros(n_u, dtype=int)
    conf_i = np.zeros(n_u, dtype=bool)
    fn_mask = np.zeros(n_u, dtype=bool)
    ptrue_i = np.zeros(n_u, dtype=np.float64)

    for ui, r in enumerate(u_rows):
        golds = json.loads(r["gold"])
        c_regex = pta.is_correct_clean(r["ans"], golds)
        c_i = (r["orig_idx"] in fn_ids) or c_regex
        c_b = (
            (r["base_ans"] in pta.AUDITED_BASE_CW_FALSE_NEG_ANS)
            or (r["orig_idx"] in fn_ids and pta.same_clean(r["ans"], r["base_ans"]))
            or pta.is_correct_clean(r["base_ans"], golds)
        )
        ag_i = float(np.mean([pta.same_clean(r["ans"], x) for x in json.loads(r["samples"])])) == 1.0
        bi = ("C" if ag_i else "U") + ("R" if c_i else "W")
        clean_bi.append(bi)
        y_i[ui] = 0 if c_i else 1
        y_b[ui] = 0 if c_b else 1
        conf_i[ui] = ag_i
        fn_mask[ui] = (r["orig_idx"] in fn_ids) and bi == "CR"
        ptrue_i[ui] = float(r["ptrue"])

    clean_bi_arr = np.array(clean_bi)

    # Exact train/test split & 5-fold CV matching post_training_analysis.py
    rng = np.random.default_rng(0)
    pos_idx = rng.permutation(np.where(y_i == 1)[0])
    neg_idx = rng.permutation(np.where(y_i == 0)[0])
    folds = [np.concatenate([pos_idx[k::5], neg_idx[k::5]]) for k in range(5)]

    perm = np.random.default_rng(0).permutation(n_u)
    tr_split = np.zeros(n_u, dtype=bool)
    tr_split[perm[: n_u // 2]] = True

    def oof_lr(A_src: np.ndarray, y_src: np.ndarray, A_dst: np.ndarray) -> np.ndarray:
        out = np.zeros(n_u, dtype=np.float64)
        for k in range(5):
            te = folds[k]
            tr = np.ones(n_u, dtype=bool)
            tr[te] = False
            ms, ss = A_src[tr].mean(0), A_src[tr].std(0) + 1e-6
            md, sd = A_dst[tr].mean(0), A_dst[tr].std(0) + 1e-6
            Ztr = (A_src[tr] - ms) / ss
            Zte = (A_dst[te] - md) / sd
            w, b = pta.fit_lr_primal(Ztr, y_src[tr], C=0.1)
            out[te] = Zte @ w + b
        return out

    cos_err_conf: list[float] = []
    with zipfile.ZipFile(RESULTS_DIR / "probe_L21_bundle_N2000.pt") as z:
        raw_post = z.read("probe_L21_bundle_N2000/data/1")
        u16_post = np.frombuffer(raw_post, dtype=np.uint16).reshape(2000, 33, 4096)[dedup_idx]
        for l in range(33):
            Xl = (u16_post[:, l, :].astype(np.uint32) << 16).view(np.float32)
            Xtr = Xl[tr_split]
            Ztr = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-6)
            yt = y_i[tr_split]
            ct = conf_i[tr_split]
            w_err = Ztr[yt == 1].mean(0) - Ztr[yt == 0].mean(0)
            w_conf = Ztr[~ct].mean(0) - Ztr[ct].mean(0)
            cos_err_conf.append(pta.cos(w_err, w_conf))
        post_14 = (u16_post[:, 14, :].astype(np.uint32) << 16).view(np.float32)
        post_16 = (u16_post[:, 16, :].astype(np.uint32) << 16).view(np.float32)
        post_21 = (u16_post[:, 21, :].astype(np.uint32) << 16).view(np.float32)
        del u16_post, raw_post

        post_b_14 = load_layers_bf16(z, "3", dedup_idx, [14])[14]
        LP = np.frombuffer(z.read("probe_L21_bundle_N2000/data/4"), dtype=np.float64).reshape(2000, 3)[dedup_idx]

    s_post_16 = oof_lr(post_16, y_i, post_16)
    s_post_21 = oof_lr(post_21, y_i, post_21)
    s_b2i_14 = oof_lr(post_b_14, y_b, post_14)

    cr_clean_m = (clean_bi_arr == "CR") & (~fn_mask)
    cw_m = clean_bi_arr == "CW"

    def summary_stats(arr: np.ndarray, m: np.ndarray) -> dict:
        v = arr[m]
        q10, q25, q50, q75, q90 = [float(x) for x in np.quantile(v, [0.10, 0.25, 0.50, 0.75, 0.90])]
        return {"n": int(m.sum()), "mean": float(v.mean()), "q10": q10, "q25": q25, "q50": q50, "q75": q75, "q90": q90}

    yc = y_i[conf_i]

    def ops(scores: np.ndarray) -> dict:
        s_conf = scores[conf_i]
        thr05 = np.quantile(s_conf[yc == 0], 0.95)
        thr10 = np.quantile(s_conf[yc == 0], 0.90)
        k10 = max(1, int(round(0.10 * len(yc))))
        k20 = max(1, int(round(0.20 * len(yc))))
        order = np.argsort(-s_conf)
        return {
            "auroc": pta.auroc(yc, s_conf),
            "r5fpr": float((s_conf[yc == 1] > thr05).mean()),
            "r10fpr": float((s_conf[yc == 1] > thr10).mean()),
            "r10b": float(yc[order[:k10]].sum() / yc.sum()),
            "r20b": float(yc[order[:k20]].sum() / yc.sum()),
        }

    return {
        "cos_err_conf": cos_err_conf,
        "dist_l16": {
            "true_cr": summary_stats(s_post_16, cr_clean_m),
            "fn_cr": summary_stats(s_post_16, fn_mask),
            "clean_cw": summary_stats(s_post_16, cw_m),
        },
        "dist_l21": {
            "true_cr": summary_stats(s_post_21, cr_clean_m),
            "fn_cr": summary_stats(s_post_21, fn_mask),
            "clean_cw": summary_stats(s_post_21, cw_m),
        },
        "ops": {
            "L14 Base→Instruct": ops(s_b2i_14),
            "L16 Post-Gen Probe": ops(s_post_16),
            "Self-Critique -P(True)": ops(-ptrue_i),
            "L21 Post-Gen Probe": ops(s_post_21),
            "Log-Prob -min_lp": ops(-LP[:, 1]),
        },
    }


def make_fig1(clean: dict) -> Path:
    img = Image.new("RGB", (W2, H2), C_BG)
    draw = ImageDraw.Draw(img)
    draw_header(
        draw,
        "Post-Training Fixes 77% of Base Ghosts While Manufacturing 64 New Ones",
        "Llama-3.1-8B Base (5-shot) vs. Instruct (0-shot chat)  |  N = 1,902 deduplicated TriviaQA questions (K = 8 resamples, T = 0.7)",
    )

    # Panel A (Left): Grader Hygiene & Overall Clean Prevalence
    ax0, ay0, ax1, ay1 = 70, 165, 1560, 1445
    draw_panel_box(draw, ax0, ay0, ax1, ay1, "A. Red-Teaming Labels & Clean Ghost Prevalence")

    # Sub-section 1: Grader audit bar breakdown (Instruct nominal CW -> clean CW)
    draw.text((ax0 + 36, ay0 + 88), "Auditing Instruct's 136 Deduplicated Regex \"Ghosts\" (140 Pre-Dedup):", font=F_BODY_B, fill=C_TEXT)
    bx0, by0, bx1, by1 = ax0 + 36, ay0 + 140, ax1 - 36, ay0 + 230
    total_bar = 136
    w_tot = bx1 - bx0
    w_fn = int(w_tot * 64 / total_bar)
    w_true = w_tot - w_fn
    draw.rectangle([bx0, by0, bx0 + w_fn, by1], fill="#CBD5E1", outline="#94A3B8", width=2)
    draw.rectangle([bx0 + w_fn, by0, bx1, by1], fill=C_CRIMSON, outline="#991B1B", width=2)
    draw_centered_text(draw, bx0 + w_fn / 2, (by0 + by1) / 2 - 14, "64 False Negatives (47% unique; 64/140 raw)", F_SMALL_B, C_TEXT)
    draw_centered_text(draw, bx0 + w_fn / 2, (by0 + by1) / 2 + 16, "Actually RIGHT (e.g., \"Nash\", \"Apple\", \"Sven-Göran\")", F_SMALL, C_MUTED)
    draw_centered_text(draw, bx0 + w_fn + w_true / 2, (by0 + by1) / 2 - 14, "72 True Regex Ghosts", F_SMALL_B, "#FFFFFF")
    draw_centered_text(draw, bx0 + w_fn + w_true / 2, (by0 + by1) / 2 + 16, "+3 punct-fixed = 75 Clean CW", F_SMALL, "#FEE2E2")

    # Clean 2x2 Summary Table Box
    ty0 = ay0 + 278
    draw.text((ax0 + 36, ty0), "Clean Behavioral 2×2 Grid (N = 1,902 Unique Questions):", font=F_BODY_B, fill=C_TEXT)
    cols_x = [ax0 + 36, ax0 + 350, ax0 + 540, ax0 + 730, ax0 + 910, ax0 + 1090, ax0 + 1280]
    headers = ["Model", "Acc", "Conf (8/8)", "CR", "UR", "UW", "CW (Ghost)"]
    hy = ty0 + 48
    draw.rectangle([ax0 + 36, hy, ax1 - 36, hy + 50], fill="#E2E8F0")
    for cx, h in zip(cols_x, headers):
        draw.text((cx + 10, hy + 11), h, font=F_SMALL_B, fill=C_TEXT)

    rows_tbl = [
        ("Base (5-shot)", "77.3%", "57.9%", "1,054", "417", "383", "48 (2.5%)"),
        ("Instruct (0-shot)", "74.2%", "63.5%", "1,132", "279", "416", "75 (3.9%)"),
    ]
    for r_idx, row_vals in enumerate(rows_tbl):
        ry = hy + 54 + r_idx * 58
        bg_r = "#FFFFFF" if r_idx == 0 else "#F1F5F9"
        draw.rectangle([ax0 + 36, ry, ax1 - 36, ry + 54], fill=bg_r, outline=C_GRID, width=1)
        for c_idx, (cx, val) in enumerate(zip(cols_x, row_vals)):
            f_use = F_BODY_B if c_idx in (0, 6) else F_BODY
            clr = C_CRIMSON if (c_idx == 6 and r_idx == 1) else C_TEXT
            draw.text((cx + 10, ry + 13), val, font=f_use, fill=clr)

    # Bar chart comparison: Ghost Share & Error Share
    cy0 = ty0 + 250
    draw.text((ax0 + 36, cy0), "Error Composition Across All Questions (% of Errors vs. % of All Questions):", font=F_BODY_B, fill=C_TEXT)
    bar_specs = [
        ("Base (5-shot):  48 CW  +  383 UW  =  431 errors (22.7%)", 48, 383, 1902, "Ghost share of errors: 11.1%"),
        ("Instruct (chat): 75 CW  +  416 UW  =  491 errors (25.8%)", 75, 416, 1902, "Ghost share of errors: 15.3% (+4.2 pp)"),
    ]
    max_err = 520
    bar_w_max = (ax1 - 72) - (ax0 + 36)
    for b_idx, (lbl, n_cw, n_uw, _, note) in enumerate(bar_specs):
        yy = cy0 + 58 + b_idx * 165
        draw.text((ax0 + 36, yy), lbl, font=F_BODY, fill=C_TEXT)
        by_top, by_bot = yy + 38, yy + 96
        w_cw = int(bar_w_max * n_cw / max_err)
        w_uw = int(bar_w_max * n_uw / max_err)
        draw.rectangle([ax0 + 36, by_top, ax0 + 36 + w_cw, by_bot], fill=C_CRIMSON)
        draw.rectangle([ax0 + 36 + w_cw + 4, by_top, ax0 + 36 + w_cw + 4 + w_uw, by_bot], fill=C_AMBER)
        draw_centered_text(draw, ax0 + 36 + w_cw / 2, (by_top + by_bot) / 2, f"{n_cw}", F_SMALL_B, "#FFFFFF")
        draw_centered_text(draw, ax0 + 36 + w_cw + 4 + w_uw / 2, (by_top + by_bot) / 2, f"{n_uw} Flickering (UW)", F_SMALL_B, "#FFFFFF")
        draw.text((ax0 + 36, by_bot + 10), note, font=F_SMALL_B, fill=C_MUTED)

    # Bottom Callout inside Panel A
    call_y = ay1 - 210
    draw.rounded_rectangle([ax0 + 36, call_y, ax1 - 36, ay1 - 30], radius=12, fill="#EFF6FF", outline="#93C5FD", width=2)
    draw.text((ax0 + 58, call_y + 22), "Why auditing raw outputs changed our story:", font=F_BODY_B, fill="#1E3A8A")
    draw.text((ax0 + 58, call_y + 62), "• Nominal Instruct Ghosts dropped from 140 (7.0%) to 75 (3.9%) clean unique Ghosts.", font=F_SMALL, fill=C_TEXT)
    draw.text((ax0 + 58, call_y + 98), "• 9 of the 10 lowest-probe 'Silent Misconceptions' were actually right answers", font=F_SMALL, fill=C_TEXT)
    draw.text((ax0 + 58, call_y + 130), "  that the probe refused to flag (e.g., \"Nash\", \"Apple\", \"The War of the Worlds\").", font=F_SMALL, fill=C_MUTED)

    # Panel B (Right): Base Ghost Fate & Instruct Ghost Origins (Transition Flows)
    px0, py0, px1, py1 = 1620, 165, W2 - 70, 1445
    draw_panel_box(draw, px0, py0, px1, py1, "B. Redistribution Trade-Off: Base Ghosts Fixed vs. Instruct Ghosts Created")

    # Group 1: Fate of Base's 48 Ghosts
    g1_y = py0 + 95
    draw.text((px0 + 36, g1_y), "1. Fate of Base's 48 Ghosts (37 / 48 = 77.1% Fixed or Un-locked):", font=F_BODY_B, fill=C_TEXT)
    segs_fate = [
        ("Fixed to Right\n13 (27.1%)\n4 CR + 9 UR", 13, C_TEAL, "#FFFFFF"),
        ("Softened to Unsure Wrong (UW)\n24 (50.0%)\nNo longer 8/8 locked", 24, C_AMBER, "#FFFFFF"),
        ("Persistent\n11 (22.9%)\nCW→CW", 11, C_SLATE, "#FFFFFF"),
    ]
    sx = px0 + 36
    sw_tot = (px1 - 36) - sx
    bar1_y0, bar1_y1 = g1_y + 46, g1_y + 190
    cur_x = sx
    for idx_s, (txt, cnt, col, fg) in enumerate(segs_fate):
        seg_w = int(sw_tot * cnt / 48) if idx_s < 2 else (px1 - 36 - cur_x)
        draw.rectangle([cur_x, bar1_y0, cur_x + seg_w - 4, bar1_y1], fill=col)
        lines = txt.split("\n")
        for li, ln in enumerate(lines):
            f_ln = F_SMALL_B if li <= 1 else F_SMALL
            draw_centered_text(draw, cur_x + (seg_w - 4) / 2, bar1_y0 + 34 + li * 36, ln, f_ln, fg)
        cur_x += seg_w

    draw.text((px0 + 36, bar1_y1 + 14), "Examples fixed: \"Battlecruiser sunk by Bismarck\" (Base: Nelson → Instruct: Hood);  \"EU Semitic language\" (Hebrew → Maltese)", font=F_SMALL, fill=C_MUTED)

    # Group 2: Origins of Instruct's 75 Ghosts
    g2_y = bar1_y1 + 90
    draw.text((px0 + 36, g2_y), "2. Origins of Instruct's 75 Ghosts (64 / 75 = 85.3% Newly Manufactured):", font=F_BODY_B, fill=C_TEXT)
    segs_orig = [
        ("Species A: Base = UW\n33 (44.0%)\nKnown Unknowns\nforced into 8/8 lock-in", 33, C_CRIMSON, "#FFFFFF"),
        ("Species B: Base = CR / UR\n31 (41.3%: 12 CR + 19 UR)\nKnowledge Overrides\n(right in Base → lured in Instr)", 31, C_PURPLE, "#FFFFFF"),
        ("Species C\n11 (14.7%)\nBase=CW\nMyths", 11, C_SLATE, "#FFFFFF"),
    ]
    bar2_y0, bar2_y1 = g2_y + 46, g2_y + 220
    cur_x = sx
    for idx_s, (txt, cnt, col, fg) in enumerate(segs_orig):
        seg_w = int(sw_tot * cnt / 75) if idx_s < 2 else (px1 - 36 - cur_x)
        draw.rectangle([cur_x, bar2_y0, cur_x + seg_w - 4, bar2_y1], fill=col)
        lines = txt.split("\n")
        for li, ln in enumerate(lines):
            f_ln = F_SMALL_B if li <= 1 else F_SMALL
            draw_centered_text(draw, cur_x + (seg_w - 4) / 2, bar2_y0 + 32 + li * 38, ln, f_ln, fg)
        cur_x += seg_w

    # Compact Base x Instruct Transition Matrix at Bottom of Panel B
    m_y = bar2_y1 + 65
    draw.text((px0 + 36, m_y), "Full N = 1,902 Transition Matrix (Rows = Base 5-Shot, Cols = Instruct Chat):", font=F_BODY_B, fill=C_TEXT)
    mat_cols = [px0 + 36, px0 + 270, px0 + 480, px0 + 690, px0 + 900, px0 + 1140]
    m_headers = ["Base \\ Instr", "CR", "UR", "UW", "CW (Ghost)", "Total"]
    m_hy = m_y + 44
    draw.rectangle([px0 + 36, m_hy, px1 - 36, m_hy + 46], fill="#E2E8F0")
    for cx, h in zip(mat_cols, m_headers):
        draw.text((cx + 14, m_hy + 10), h, font=F_SMALL_B, fill=C_TEXT)

    trans = clean["transition_base_rows_to_instr_cols"]
    order_b = ["CR", "UR", "UW", "CW"]
    for ri, rb in enumerate(order_b):
        ry = m_hy + 50 + ri * 52
        row_d = trans[rb]
        tot_r = sum(row_d.values())
        vals = [rb, str(row_d["CR"]), str(row_d["UR"]), str(row_d["UW"]), str(row_d["CW"]), str(tot_r)]
        draw.rectangle([px0 + 36, ry, px1 - 36, ry + 48], fill="#FFFFFF" if ri % 2 == 0 else "#F8FAFC", outline=C_GRID, width=1)
        for ci, (cx, val) in enumerate(zip(mat_cols, vals)):
            f_use = F_BODY_B if (ci in (0, 4) or rb == "CW") else F_BODY
            col_use = C_TEXT
            if rb == "CW" and ci in (1, 2):
                col_use = C_TEAL
            elif rb in ("CR", "UR") and ci == 4:
                col_use = C_PURPLE
            elif rb == "UW" and ci == 4:
                col_use = C_CRIMSON
            draw.text((cx + 14, ry + 11), val, font=f_use, fill=col_use)

    draw.text((px0 + 36, py1 - 52), "Species B1 examples: Camlann → Camelot;  Smallpox → Childbed fever;  Edinburgh → Inverness;  Norwich → Carlow", font=F_SMALL, fill=C_PURPLE)
    return save_canvas(img, "fig_clean_1_redistribution.png")


def make_fig2(clean: dict, aux: dict) -> Path:
    img = Image.new("RGB", (W2, H2), C_BG)
    draw = ImageDraw.Draw(img)
    draw_header(
        draw,
        "Mid-Layer Base Error Direction Transfers to Instruct Ghosts (0.895 at L14) Before Late Rotation",
        "Llama-3.1-8B across all 33 residual-stream layers (L0 = embed_tokens)  |  Clean unique Ghost evaluation (75 CW vs. 1,132 CR)",
    )

    sweep = clean["layer_sweep"]
    layers = [r["layer"] for r in sweep]
    cos_ec = aux["cos_err_conf"]

    # Helper to map (layer, val) -> pixel inside a plot box
    def draw_plot_panel(x0: int, y0: int, x1: int, y1: int, title: str, y_min: float, y_max: float, y_ticks: list[float], y_label: str):
        draw_panel_box(draw, x0, y0, x1, y1, title)
        px0, py0, px1, py1 = x0 + 115, y0 + 88, x1 - 45, y1 - 110
        draw.rectangle([px0, py0, px1, py1], fill="#FFFFFF", outline=C_BORDER, width=2)

        def map_x(l: float) -> float:
            return px0 + (l / 32.0) * (px1 - px0)

        def map_y(v: float) -> float:
            return py1 - ((v - y_min) / (y_max - y_min)) * (py1 - py0)

        # Shaded mechanistic zones
        draw.rectangle([map_x(12), py0 + 2, map_x(16), py1 - 2], fill="#EFF6FF")
        draw.rectangle([map_x(24), py0 + 2, map_x(32), py1 - 2], fill="#FFF7ED")
        draw_centered_text(draw, map_x(14), py0 + 24, "L12–L16 Core", F_SMALL_B, C_SKY)
        draw_centered_text(draw, map_x(28), py0 + 24, "L24–L32 Rotation", F_SMALL_B, C_AMBER)

        for yt in y_ticks:
            yy = map_y(yt)
            draw.line([(px0, yy), (px1, yy)], fill=C_GRID, width=2)
            draw_right_text(draw, px0 - 12, yy, f"{yt:.1f}", F_SMALL, C_MUTED)
        for xl in [0, 4, 8, 12, 16, 21, 24, 28, 32]:
            xx = map_x(xl)
            draw.line([(xx, py0), (xx, py1)], fill="#F1F5F9", width=2)
            draw.line([(xx, py1), (xx, py1 + 8)], fill=C_TEXT, width=2)
            draw_centered_text(draw, xx, py1 + 26, f"L{xl}", F_SMALL_B if xl in (14, 16, 21) else F_SMALL, C_TEXT if xl in (14, 16, 21) else C_MUTED)
        draw_centered_text(draw, (px0 + px1) / 2, py1 + 66, "Residual Stream Layer (0 = Embeddings, 1..32 = Transformer Blocks)", F_SMALL_B, C_TEXT)
        draw.text((x0 + 18, py0 + 10), y_label, font=F_SMALL_B, fill=C_MUTED)
        return px0, py0, px1, py1, map_x, map_y

    # Panel A: AUROC by Layer
    px0, py0, px1, py1, map_x, map_y = draw_plot_panel(
        70, 165, 1575, 1445, "A. Ghost Detection AUROC (75 CW vs. 1,132 CR)", 0.45, 0.95, [0.5, 0.6, 0.7, 0.8, 0.9], "AUROC"
    )
    # Reference baselines
    draw_dashed_line(draw, px0, map_y(0.50), px1, map_y(0.50), C_LIGHT_SLATE, width=3)
    draw_dashed_line(draw, px0, map_y(0.7489), px1, map_y(0.7489), C_CRIMSON, width=3)
    draw_dashed_line(draw, px0, map_y(0.8286), px1, map_y(0.8286), C_SLATE, width=3)
    draw_dashed_line(draw, map_x(21), py0 + 36, map_x(21), py1, "#94A3B8", width=3)
    draw.text((px0 + 14, map_y(0.7489) + 6), "-min_lp = 0.749", font=F_SMALL, fill=C_CRIMSON)
    draw.text((px0 + 14, map_y(0.8286) - 30), "Self-critique -P(True) = 0.829", font=F_SMALL, fill=C_SLATE)
    draw.text((map_x(21) + 8, py0 + 54), "L21 (2/3)", font=F_SMALL, fill=C_MUTED)

    lr_rows = [r for r in sweep if "oof_I_post_LR" in r]
    lx = [r["layer"] for r in lr_rows]

    def plot_series(xs, ys, col, width=6, markers=True, dashed=False):
        pts = [(map_x(x), map_y(y)) for x, y in zip(xs, ys)]
        for i in range(len(pts) - 1):
            if dashed:
                draw_dashed_line(draw, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], col, width=width)
            else:
                draw.line([pts[i], pts[i + 1]], fill=col, width=width)
        if markers:
            r_m = 9
            for xx, yy in pts:
                draw.ellipse([xx - r_m, yy - r_m, xx + r_m, yy + r_m], fill=col, outline="#FFFFFF", width=2)

    plot_series(lx, [r["oof_I_post_LR"] for r in lr_rows], C_TEAL, width=7)
    plot_series(lx, [r["test_B_to_I_post_LR"] for r in lr_rows], C_PURPLE, width=7)
    plot_series(lx, [r["oof_B_to_I_post_LR"] for r in lr_rows], C_PURPLE_SOFT, width=5, dashed=True)
    plot_series(lx, [r["oof_w_conf_DiM"] for r in lr_rows], C_AMBER, width=6)
    plot_series(lx, [r["oof_I_pre_LR"] for r in lr_rows], C_SKY, width=5)

    # Callout annotations on key points
    draw_centered_text(draw, map_x(14), map_y(0.8953) - 26, "0.895 (L14 Test B→I)", F_SMALL_B, C_PURPLE)
    draw.text((map_x(16) + 18, map_y(0.8477) - 34), "0.848 (L16 OOF)", font=F_SMALL_B, fill=C_TEAL)
    draw_right_text(draw, map_x(32) - 14, map_y(0.6483) + 28, "0.648 (L32 B→I)", F_SMALL_B, C_PURPLE)

    # Legend Box Panel A
    lg_x0, lg_y0 = px0 + 18, py1 - 245
    draw.rounded_rectangle([lg_x0, lg_y0, px0 + 615, py1 - 16], radius=10, fill="#F8FAFC", outline=C_BORDER, width=2)
    legend_a = [
        (C_TEAL, False, "Instruct Post-Gen LR (5-fold OOF)"),
        (C_PURPLE, False, "Base → Instruct Transfer LR (50/50 Test)"),
        (C_PURPLE_SOFT, True, "Base → Instruct Transfer LR (5-fold OOF)"),
        (C_AMBER, False, "Unsure Direction w_conf (5-fold OOF DiM)"),
        (C_SKY, False, "Instruct Pre-Gen LR (Question only, OOF)"),
    ]
    for idx_l, (col, dsh, label) in enumerate(legend_a):
        ly = lg_y0 + 26 + idx_l * 41
        if dsh:
            draw_dashed_line(draw, lg_x0 + 18, ly, lg_x0 + 72, ly, col, width=5)
        else:
            draw.line([(lg_x0 + 18, ly), (lg_x0 + 72, ly)], fill=col, width=6)
        draw.text((lg_x0 + 88, ly - 13), label, font=F_SMALL, fill=C_TEXT)

    # Panel B: Activation & Probe Direction Cosine Geometry Across Layers 0..32
    qx0, qy0, qx1, qy1, map_qx, map_qy = draw_plot_panel(
        1625, 165, W2 - 70, 1445, "B. Cross-Model Geometry: Activation & Probe Cosine", 0.0, 1.0, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "Cosine"
    )

    def plot_q(xs, ys, col, width=6):
        pts = [(map_qx(x), map_qy(y)) for x, y in zip(xs, ys)]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=col, width=width)
        for xx, yy in [pts[l] for l in [0, 12, 16, 21, 24, 32]]:
            draw.ellipse([xx - 8, yy - 8, xx + 8, yy + 8], fill=col, outline="#FFFFFF", width=2)

    plot_q(layers, [r["act_cos_pre_B_vs_I"] for r in sweep], C_SKY, width=6)
    plot_q(layers, [r["act_cos_post_B_vs_I"] for r in sweep], C_TEAL, width=7)
    plot_q(layers, [r["cos_w_err_I_vs_B_train"] for r in sweep], C_PURPLE, width=6)
    plot_q(layers, cos_ec, C_AMBER, width=6)

    draw_centered_text(draw, map_qx(24), map_qy(0.8587) - 24, "0.859", F_SMALL_B, C_SKY)
    draw_centered_text(draw, map_qx(24), map_qy(0.7610) - 24, "0.761", F_SMALL_B, C_TEAL)
    draw_right_text(draw, map_qx(32) - 18, map_qy(0.4132) + 18, "0.413", F_SMALL_B, C_SKY)
    draw_right_text(draw, map_qx(32) - 18, map_qy(0.4750) - 14, "0.475", F_SMALL_B, C_TEAL)
    draw_centered_text(draw, map_qx(12), map_qy(0.5859) - 24, "0.586", F_SMALL_B, C_PURPLE)

    lg_bx0, lg_by0 = qx0 + 220, qy1 - 205
    draw.rounded_rectangle([lg_bx0, lg_by0, qx1 - 20, qy1 - 16], radius=10, fill="#F8FAFC", outline=C_BORDER, width=2)
    legend_b = [
        (C_SKY, "ActCos(Base, Instruct) Pre-Gen (-n-1)"),
        (C_TEAL, "ActCos(Base, Instruct) Post-Gen (answer mean)"),
        (C_PURPLE, "Probe Cosine cos(w_err^Instruct, w_err^Base)"),
        (C_AMBER, "Internal Alignment cos(w_err^Instr, w_conf^Instr)"),
    ]
    for idx_l, (col, label) in enumerate(legend_b):
        ly = lg_by0 + 28 + idx_l * 41
        draw.line([(lg_bx0 + 18, ly), (lg_bx0 + 72, ly)], fill=col, width=6)
        draw.text((lg_bx0 + 88, ly - 13), label, font=F_SMALL, fill=C_TEXT)

    return save_canvas(img, "fig_clean_2_layer_emergence.png")


def make_fig3(clean: dict) -> Path:
    img = Image.new("RGB", (W2, H2), C_BG)
    draw = ImageDraw.Draw(img)
    draw_header(
        draw,
        "Three Distinct Ghost Mechanisms: Known Unknowns (Pre-Gen), Overrides (Post-Jump), & Myths",
        "Instruct N = 75 verified Ghosts vs. CR (n = 1,132)  |  5-fold OOF LR at L16 empirical peak",
    )

    sp16 = clean["species_summary_oof"]["L16"]
    groups = [
        ("All CW\n(n=75)", "All Clean CW (Ghosts)"),
        ("Species A\nBase=UW (n=33)", "Species A · Base=UW"),
        ("Species B1\nBase=CR (n=12)", "Species B1 · Base=CR"),
        ("Species B2\nBase=UR (n=19)", "Species B2 · Base=UR"),
        ("Species C\nBase=CW (n=11)", "Species C · Base=CW"),
    ]

    # Panel A: Grouped Bar Chart of AUROC by Species
    ax0, ay0, ax1, ay1 = 70, 165, 1680, 1445
    draw_panel_box(draw, ax0, ay0, ax1, ay1, "A. Detection AUROC by Ghost Origin (L16 OOF vs. CR)")
    px0, py0, px1, py1 = ax0 + 100, ay0 + 95, ax1 - 40, ay1 - 150
    draw.rectangle([px0, py0, px1, py1], fill="#FFFFFF", outline=C_BORDER, width=2)

    y_min, y_max = 0.35, 1.00

    def map_y(v: float) -> float:
        return py1 - ((v - y_min) / (y_max - y_min)) * (py1 - py0)

    for yt in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        yy = map_y(yt)
        draw.line([(px0, yy), (px1, yy)], fill=C_GRID, width=2)
        draw_right_text(draw, px0 - 12, yy, f"{yt:.1f}", F_SMALL, C_MUTED)
    draw_dashed_line(draw, px0, map_y(0.50), px1, map_y(0.50), C_LIGHT_SLATE, width=3)

    metrics = [
        ("auroc_pre_lr", C_SKY, "L16 Pre-Gen LR"),
        ("auroc_post_lr", C_TEAL, "L16 Post-Gen LR"),
        ("auroc_B2I_post_dim", C_PURPLE, "L16 B→I Transfer DiM"),
        ("auroc_neg_ptrue", C_CRIMSON, "-P(True) Self-Critique"),
    ]
    n_g = len(groups)
    gw = (px1 - px0) / n_g
    bw = 44
    gap = 10
    tot_bw = len(metrics) * bw + (len(metrics) - 1) * gap

    for gi, (lbl, key) in enumerate(groups):
        gx_center = px0 + gw * (gi + 0.5)
        start_x = gx_center - tot_bw / 2
        row = sp16[key]
        for mi, (mk, mcol, _) in enumerate(metrics):
            val = row[mk]
            bx = start_x + mi * (bw + gap)
            top_y = map_y(val)
            bot_y = py1
            draw.rectangle([bx, top_y, bx + bw, bot_y], fill=mcol)
            draw_centered_text(draw, bx + bw / 2, top_y - 18, f"{val:.2f}", F_SMALL_B, mcol)
        for li, ln in enumerate(lbl.split("\n")):
            draw_centered_text(draw, gx_center, py1 + 26 + li * 28, ln, F_SMALL_B if li == 0 else F_SMALL, C_TEXT)

    # Legend inside Panel A top-left
    lx0, ly0 = px0 + 18, py0 + 16
    draw.rounded_rectangle([lx0, ly0, px1 - 18, ly0 + 54], radius=8, fill="#F8FAFC", outline=C_BORDER, width=2)
    leg_step = (px1 - lx0 - 50) / len(metrics)
    for mi, (_, mcol, mname) in enumerate(metrics):
        cx = lx0 + 24 + mi * leg_step
        draw.rectangle([cx, ly0 + 15, cx + 24, ly0 + 39], fill=mcol)
        draw.text((cx + 34, ly0 + 14), mname, font=F_SMALL, fill=C_TEXT)

    # Panel B: Pre -> Post Logit Trajectory + Self-Doubt P(False)
    qx0, qy0, qx1, qy1 = 1720, 165, W2 - 70, 1445
    draw_panel_box(draw, qx0, qy0, qx1, qy1, "B. Pre-to-Post Logit Shift (Δ) & Self-Critique P(False)")

    plot_x0, plot_y0, plot_x1, plot_y1 = qx0 + 360, qy0 + 100, qx1 - 240, qy1 - 140
    draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], fill="#FFFFFF", outline=C_BORDER, width=2)

    s_min, s_max = -7.5, 2.5

    def map_sx(v: float) -> float:
        return plot_x0 + ((v - s_min) / (s_max - s_min)) * (plot_x1 - plot_x0)

    for xt in [-6, -4, -2, 0, 2]:
        xx = map_sx(xt)
        draw.line([(xx, plot_y0), (xx, plot_y1)], fill=C_GRID, width=2)
        draw_centered_text(draw, xx, plot_y1 + 26, f"{xt:+d}" if xt != 0 else "0", F_SMALL, C_MUTED)
    draw_dashed_line(draw, map_sx(0.0), plot_y0, map_sx(0.0), plot_y1, C_TEXT, width=3)
    draw_centered_text(draw, (plot_x0 + plot_x1) / 2, plot_y1 + 66, "Mean L16 OOF Probe Logit  (Higher = More Suspicious)", F_SMALL_B, C_TEXT)
    draw_centered_text(draw, qx1 - 125, qy0 + 72, "Mean P(False)", F_SMALL_B, C_TEXT)

    rows_b = [
        ("CR · Right\n(n=1,132)", sp16["CR (Baseline Right)"], C_SLATE),
        ("Species A\nBase=UW (n=33)", sp16["Species A · Base=UW"], C_CRIMSON),
        ("Species B1\nBase=CR (n=12)", sp16["Species B1 · Base=CR"], C_PURPLE),
        ("Species B2\nBase=UR (n=19)", sp16["Species B2 · Base=UR"], C_SKY),
        ("Species C\nBase=CW (n=11)", sp16["Species C · Base=CW"], C_AMBER),
    ]
    row_h = (plot_y1 - plot_y0) / len(rows_b)
    for ri, (lbl, rdata, rcol) in enumerate(rows_b):
        cy = plot_y0 + row_h * (ri + 0.5)
        draw.line([(plot_x0, cy), (plot_x1, cy)], fill="#F1F5F9", width=2)
        for li, ln in enumerate(lbl.split("\n")):
            draw_right_text(draw, plot_x0 - 20, cy - 14 + li * 28, ln, F_SMALL_B if li == 0 else F_SMALL, C_TEXT)

        x_pre = map_sx(rdata["mean_pre_lr"])
        x_post = map_sx(rdata["mean_post_lr"])
        draw.line([(x_pre, cy), (x_post, cy)], fill=rcol, width=8)
        # Arrow / dots: Pre = hollow circle, Post = filled circle
        draw.ellipse([x_pre - 12, cy - 12, x_pre + 12, cy + 12], fill="#FFFFFF", outline=rcol, width=5)
        draw.ellipse([x_post - 14, cy - 14, x_post + 14, cy + 14], fill=rcol, outline="#FFFFFF", width=3)

        delta = rdata["mean_delta_lr"]
        mid_x = (x_pre + x_post) / 2
        draw_centered_text(draw, mid_x, cy - 32, f"Δ = {delta:+.2f}", F_SMALL_B, rcol)
        if abs(x_post - x_pre) < 130:
            draw_right_text(draw, x_pre - 6, cy + 32, f"pre {rdata['mean_pre_lr']:+.2f}", F_SMALL, C_MUTED)
            draw.text((x_post + 6, cy + 20), f"post {rdata['mean_post_lr']:+.2f}", font=F_SMALL, fill=C_TEXT)
        else:
            draw_centered_text(draw, x_pre, cy + 32, f"pre {rdata['mean_pre_lr']:+.2f}", F_SMALL, C_MUTED)
            draw_centered_text(draw, x_post, cy + 32, f"post {rdata['mean_post_lr']:+.2f}", F_SMALL, C_TEXT)

        # P(False) badge on right
        pf = rdata["mean_p_false"]
        bx0_p = qx1 - 195
        draw.rounded_rectangle([bx0_p, cy - 26, qx1 - 55, cy + 26], radius=10, fill="#F1F5F9", outline=rcol, width=3)
        draw_centered_text(draw, (bx0_p + qx1 - 55) / 2, cy, f"{pf:.3f}", F_BODY_B, rcol)

    # Top Legend in Panel B
    draw.ellipse([plot_x0 + 18, plot_y0 + 16, plot_x0 + 38, plot_y0 + 36], fill="#FFFFFF", outline=C_TEXT, width=4)
    draw.text((plot_x0 + 48, plot_y0 + 14), "Pre-Gen (Question Only)", font=F_SMALL, fill=C_TEXT)
    draw.ellipse([plot_x0 + 330, plot_y0 + 16, plot_x0 + 350, plot_y0 + 36], fill=C_TEXT)
    draw.text((plot_x0 + 360, plot_y0 + 14), "Post-Gen (After Emitting Answer)", font=F_SMALL, fill=C_TEXT)

    return save_canvas(img, "fig_clean_3_species_signatures.png")


def make_fig4(aux: dict) -> Path:
    img = Image.new("RGB", (W2, H2), C_BG)
    draw = ImageDraw.Draw(img)
    draw_header(
        draw,
        "Grader Hygiene Unmasked Fake 'Silent Misconceptions'; Probes Beat Log-Probs 6× at 5% FPR",
        "Instruct N = 1,902 deduplicated questions  |  Clean Ghosts (n = 75) vs. True CR (n = 1,069) & Audited False Negatives (n = 63)",
    )

    # Panel A: IQR & Mean Distribution of Probe Scores across True CR, Audited FN, Clean CW
    ax0, ay0, ax1, ay1 = 70, 165, 1560, 1445
    draw_panel_box(draw, ax0, ay0, ax1, ay1, "A. Why Regex False Negatives Looked Like 'Silent Misconceptions'")
    px0, py0, px1, py1 = ax0 + 115, ay0 + 95, ax1 - 45, ay1 - 190
    draw.rectangle([px0, py0, px1, py1], fill="#FFFFFF", outline=C_BORDER, width=2)

    y_min, y_max = -15.5, 6.0

    def map_y(v: float) -> float:
        return py1 - ((v - y_min) / (y_max - y_min)) * (py1 - py0)

    for yt in [-14, -12, -10, -8, -6, -4, -2, 0, 2, 4]:
        yy = map_y(yt)
        draw.line([(px0, yy), (px1, yy)], fill=C_GRID, width=2)
        draw_right_text(draw, px0 - 12, yy, f"{yt:+d}" if yt != 0 else "0", F_SMALL, C_MUTED)
    draw_dashed_line(draw, px0, map_y(0.0), px1, map_y(0.0), C_TEXT, width=3)
    draw.text((px0 + 10, map_y(0.0) - 28), "0.0 cutoff", font=F_SMALL, fill=C_MUTED)

    groups_a = [
        ("True CR (Right)\nn = 1,069", aux["dist_l16"]["true_cr"], aux["dist_l21"]["true_cr"], C_TEAL),
        ("Regex FN (Actually Right!)\nn = 63", aux["dist_l16"]["fn_cr"], aux["dist_l21"]["fn_cr"], C_SKY),
        ("Verified Ghosts (CW)\nn = 75", aux["dist_l16"]["clean_cw"], aux["dist_l21"]["clean_cw"], C_CRIMSON),
    ]
    gw = (px1 - px0) / len(groups_a)
    for gi, (lbl, d16, d21, col) in enumerate(groups_a):
        gx = px0 + gw * (gi + 0.5)
        for off, d, tag, alpha_col in [(-58, d16, "L16", col), (58, d21, "L21", C_SLATE)]:
            cx = gx + off
            # 10-90th whisker
            draw.line([(cx, map_y(d["q10"])), (cx, map_y(d["q90"]))], fill=alpha_col, width=4)
            draw.line([(cx - 18, map_y(d["q10"])), (cx + 18, map_y(d["q10"]))], fill=alpha_col, width=4)
            draw.line([(cx - 18, map_y(d["q90"])), (cx + 18, map_y(d["q90"]))], fill=alpha_col, width=4)
            # 25-75th IQR box
            draw.rectangle([cx - 34, map_y(d["q75"]), cx + 34, map_y(d["q25"])], fill="#FFFFFF", outline=alpha_col, width=5)
            # Median line
            draw.line([(cx - 34, map_y(d["q50"])), (cx + 34, map_y(d["q50"]))], fill=alpha_col, width=7)
            lbl_y = map_y(d["q90"]) - 28
            if abs(lbl_y - map_y(0.0)) < 22:
                lbl_y = map_y(0.0) - 34 if d["q90"] > -0.8 else map_y(0.0) + 26
            draw_centered_text(draw, cx, lbl_y, f"{tag}: {d['q50']:+.2f}", F_SMALL_B, alpha_col)
        for li, ln in enumerate(lbl.split("\n")):
            draw_centered_text(draw, gx, py1 + 28 + li * 28, ln, F_SMALL_B if li == 0 else F_SMALL, C_TEXT)

    draw.rounded_rectangle([ax0 + 36, ay1 - 122, ax1 - 36, ay1 - 24], radius=10, fill="#FFF1F2", outline="#FDA4AF", width=2)
    draw.text((ax0 + 52, ay1 - 104), "Box = IQR (25–75%), line = median, whiskers = 10–90% (post-gen OOF LR).", font=F_SMALL, fill=C_TEXT)
    draw.text((ax0 + 52, ay1 - 68), "Regex FN sit near Safe CR (-3.94 at L16) vs. Ghosts (-0.37) → +0.062 L21 AUROC.", font=F_SMALL_B, fill="#9F1239")

    # Panel B: Operating-Point Catch Rate (Recall @ 5% FPR, 10% FPR, 20% Budget)
    qx0, qy0, qx1, qy1 = 1600, 165, W2 - 70, 1445
    draw_panel_box(draw, qx0, qy0, qx1, qy1, "B. Ghost Catch Rate (Recall) Under Fixed Monitor Budgets")
    rx0, ry0, rx1, ry1 = qx0 + 100, qy0 + 135, qx1 - 45, qy1 - 150
    draw.rectangle([rx0, ry0, rx1, ry1], fill="#FFFFFF", outline=C_BORDER, width=2)

    def map_ry(v: float) -> float:
        return ry1 - (v / 0.85) * (ry1 - ry0)

    for yt in [0.0, 0.2, 0.4, 0.6, 0.8]:
        yy = map_ry(yt)
        draw.line([(rx0, yy), (rx1, yy)], fill=C_GRID, width=2)
        draw_right_text(draw, rx0 - 12, yy, f"{int(yt * 100)}%", F_SMALL, C_MUTED)

    ops = aux["ops"]
    models = [
        ("L14 Base→Instr", C_PURPLE),
        ("L16 Post-Gen Probe", C_TEAL),
        ("Self-Critique -P(True)", C_SLATE),
        ("L21 Post-Gen Probe", C_SKY),
        ("Log-Prob -min_lp", C_CRIMSON),
    ]
    key_map = {
        "L14 Base→Instr": "L14 Base→Instruct",
        "L16 Post-Gen Probe": "L16 Post-Gen Probe",
        "Self-Critique -P(True)": "Self-Critique -P(True)",
        "L21 Post-Gen Probe": "L21 Post-Gen Probe",
        "Log-Prob -min_lp": "Log-Prob -min_lp",
    }
    op_points = [
        ("Recall @ 5% FPR\n(Strict Safe Threshold)", "r5fpr", 0.05),
        ("Recall @ 10% FPR\n(Moderate Threshold)", "r10fpr", 0.10),
        ("Recall @ 20% Budget\n(Top-20% Audited)", "r20b", 0.20),
    ]
    ng = len(op_points)
    gw2 = (rx1 - rx0) / ng
    bw2 = 60
    gap2 = 14
    tot_bw2 = len(models) * bw2 + (len(models) - 1) * gap2

    for oi, (olbl, ok, rand_v) in enumerate(op_points):
        gx = rx0 + gw2 * (oi + 0.5)
        sx = gx - tot_bw2 / 2
        ry_rand = map_ry(rand_v)
        draw_dashed_line(draw, gx - gw2 * 0.45, ry_rand, gx + gw2 * 0.45, ry_rand, C_MUTED, width=3)
        for mi, (mlbl, mcol) in enumerate(models):
            val = ops[key_map[mlbl]][ok]
            bx = sx + mi * (bw2 + gap2)
            draw.rectangle([bx, map_ry(val), bx + bw2, ry1], fill=mcol)
            draw_centered_text(draw, bx + bw2 / 2, map_ry(val) - 20, f"{int(round(val * 100))}%", F_SMALL_B, mcol)
        for li, ln in enumerate(olbl.split("\n")):
            draw_centered_text(draw, gx, ry1 + 28 + li * 28, ln, F_SMALL_B if li == 0 else F_SMALL, C_TEXT)

    # Legend inside Panel B
    draw.text((rx0, qy0 + 82), "L14 Base→Instruct transfers at 40% @ 5% FPR (6× log-prob 7%) and L16 catches 71% @ 20% budget:", font=F_SMALL_B, fill=C_TEXT)
    lg_x0 = rx0
    lg_y0 = ry0 + 16
    draw.rounded_rectangle([lg_x0 + 16, lg_y0, lg_x0 + 435, lg_y0 + 252], radius=10, fill="#F8FAFC", outline=C_BORDER, width=2)
    for mi, (mlbl, mcol) in enumerate(models):
        ly = lg_y0 + 22 + mi * 38
        draw.rectangle([lg_x0 + 34, ly, lg_x0 + 62, ly + 24], fill=mcol)
        draw.text((lg_x0 + 74, ly - 2), mlbl, font=F_SMALL_B if mi < 2 else F_SMALL, fill=C_TEXT)
    ly_r = lg_y0 + 22 + len(models) * 38 + 12
    draw_dashed_line(draw, lg_x0 + 34, ly_r, lg_x0 + 64, ly_r, C_MUTED, width=3)
    draw.text((lg_x0 + 74, ly_r - 12), "Random baseline (5%, 10%, 20%)", font=F_SMALL, fill=C_MUTED)

    return save_canvas(img, "fig_clean_4_operating_point.png")


def make_fig5(colab: dict) -> Path:
    img = Image.new("RGB", (W2, H2), C_BG)
    draw = ImageDraw.Draw(img)
    draw_header(
        draw,
        "Format Dissection: 91% of Species B1 Recover Under 5-Shot; 68% of Species A Revert to Flickering",
        "Llama-3.1-8B-Instruct on 102 CW Ghosts + 79 CR Controls switched to Base's 5-shot prompt or 1-sentence CoT (gemini-decision-1)",
    )

    summ = colab["species_b_confound"]["summary"]

    # Panel A (Left): 100%-stacked horizontal fate bars under Base's 5-shot prompt
    ax0, ay0, ax1, ay1 = 70, 165, 1660, 1445
    draw_panel_box(draw, ax0, ay0, ax1, ay1, "A. Outcome Distribution Under Base's 5-Shot Prefix (Instruct Weights Fixed)")

    # Legend at top of Panel A
    lx0, ly0 = ax0 + 36, ay0 + 86
    draw.rounded_rectangle([lx0, ly0, ax1 - 36, ly0 + 58], radius=10, fill="#FFFFFF", outline=C_BORDER, width=2)
    leg_items = [
        (C_TEAL, "Recovered Right (CR + UR)"),
        (C_AMBER, "Unsure Wrong (UW — caught by sampling)"),
        (C_CRIMSON, "Persistent Ghost (8/8 CW)"),
    ]
    x_cur = lx0 + 26
    for col, lbl in leg_items:
        draw.rectangle([x_cur, ly0 + 16, x_cur + 28, ly0 + 42], fill=col)
        draw.text((x_cur + 38, ly0 + 16), lbl, font=F_SMALL_B, fill=C_TEXT)
        tw, _ = text_size(draw, lbl, F_SMALL_B)
        x_cur += tw + 82

    cohorts = [
        ("CR Control\nBase=CR, Instr=CR (n=79)", "CR Control (Base=CR & Instr=CR)"),
        ("Species B1\nBase=CR → Instr CW (n=11)", "Species B1 (Base=CR)"),
        ("Species B2\nBase=UR → Instr CW (n=21)", "Species B2 (Base=UR)"),
        ("Species A\nBase=UW → Instr CW (n=38)", "Species A (Base=UW)"),
        ("Species C\nBase=CW → Instr CW (n=32)", "Species C (Base=CW)"),
    ]

    bar_x0, bar_x1 = ax0 + 380, ax1 - 45
    bar_w = bar_x1 - bar_x0
    y_start = ay0 + 195
    row_step = 198
    bar_h = 104

    for idx_c, (lbl, key) in enumerate(cohorts):
        cy = y_start + idx_c * row_step
        for li, ln in enumerate(lbl.split("\n")):
            draw_right_text(draw, bar_x0 - 22, cy + 32 + li * 34, ln, F_BODY_B if li == 0 else F_SMALL, C_TEXT if li == 0 else C_MUTED)

        d = summ[key]
        n = d["n"]
        bk = d["5shot_buckets"]
        n_right = bk.get("CR", 0) + bk.get("UR", 0)
        n_uw = bk.get("UW", 0)
        n_cw = bk.get("CW", 0)

        segs = [
            (n_right, C_TEAL, "Right"),
            (n_uw, C_AMBER, "UW"),
            (n_cw, C_CRIMSON, "CW"),
        ]
        cx = bar_x0
        for cnt, col, short in segs:
            if cnt == 0:
                continue
            frac = cnt / n
            seg_w = int(round(bar_w * frac))
            # Ensure rightmost non-zero fills exact bar_x1
            if sum(c for c, _, _ in segs[segs.index((cnt, col, short)) + 1:]) == 0:
                seg_w = bar_x1 - cx
            draw.rectangle([cx, cy, cx + seg_w - 3, cy + bar_h], fill=col)
            pct = 100.0 * frac
            if seg_w >= 150:
                draw_centered_text(draw, cx + (seg_w - 3) / 2, cy + bar_h / 2 - 14, f"{pct:.1f}%", F_BODY_B, "#FFFFFF")
                draw_centered_text(draw, cx + (seg_w - 3) / 2, cy + bar_h / 2 + 18, f"({cnt}/{n} {short})", F_SMALL, "#F8FAFC")
            elif seg_w >= 75:
                draw_centered_text(draw, cx + (seg_w - 3) / 2, cy + bar_h / 2, f"{pct:.0f}%", F_SMALL_B, "#FFFFFF")
            else:
                # Narrow sliver: label cleanly above the bar
                draw_centered_text(draw, cx + (seg_w - 3) / 2, cy - 22, f"{cnt}/{n} {short} ({pct:.1f}%)", F_SMALL_B, col)
            cx += seg_w

        # Summary subtitle right under each bar
        cot_acc = d["cot_acc"] * 100.0
        cot_cw = d["cot_still_CW_rate"] * 100.0
        draw.text((bar_x0, cy + bar_h + 12), f"Under 1-sent CoT: {cot_acc:.1f}% Right  |  {cot_cw:.1f}% still CW", font=F_SMALL, fill=C_MUTED)

    draw.rounded_rectangle([ax0 + 36, ay1 - 122, ax1 - 36, ay1 - 24], radius=10, fill="#F0FDFA", outline="#5EEAD4", width=2)
    draw.text((ax0 + 54, ay1 - 102), "Key split: Species B1 is a 0-shot prompt rush (10/11 fix immediately via 5-shot, 11th via CoT);", font=F_SMALL_B, fill=C_TEAL)
    draw.text((ax0 + 54, ay1 - 66), "Species A genuinely lacks the fact (7.9% acc) yet 68.4% un-lock to UW; Species C is 84.4% immovable.", font=F_SMALL, fill=C_TEXT)

    # Panel B (Right): 5-shot vs CoT Accuracy Comparison + Concrete Item Examples
    qx0, qy0, qx1, qy1 = 1700, 165, W2 - 70, 1445
    draw_panel_box(draw, qx0, qy0, qx1, qy1, "B. Prompt Recovery Rates & Concrete Item Flips")

    rx0, ry0, rx1, ry1 = qx0 + 100, qy0 + 135, qx1 - 45, qy0 + 680
    draw.rectangle([rx0, ry0, rx1, ry1], fill="#FFFFFF", outline=C_BORDER, width=2)

    def map_ry(v: float) -> float:
        return ry1 - (v / 1.12) * (ry1 - ry0)

    for yt in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = map_ry(yt)
        draw.line([(rx0, yy), (rx1, yy)], fill=C_GRID, width=2)
        draw_right_text(draw, rx0 - 12, yy, f"{int(yt * 100)}%", F_SMALL, C_MUTED)

    draw.text((rx0, qy0 + 86), "Instruct Accuracy (% CR+UR) Starting From 0% on CW Ghosts:", font=F_BODY_B, fill=C_TEXT)
    groups_b = [
        ("CR Ctrl\n(n=79)", "CR Control (Base=CR & Instr=CR)"),
        ("Sp. B1\n(n=11)", "Species B1 (Base=CR)"),
        ("Sp. B2\n(n=21)", "Species B2 (Base=UR)"),
        ("Sp. A\n(n=38)", "Species A (Base=UW)"),
        ("Sp. C\n(n=32)", "Species C (Base=CW)"),
    ]
    gw_b = (rx1 - rx0) / len(groups_b)
    bw_b = 64
    gap_b = 14
    for gi, (lbl, key) in enumerate(groups_b):
        gx = rx0 + gw_b * (gi + 0.5)
        d = summ[key]
        v5 = d["5shot_acc"]
        vc = d["cot_acc"]
        for off, val, col in [(-bw_b / 2 - gap_b / 2, v5, C_TEAL), (bw_b / 2 + gap_b / 2, vc, C_PURPLE)]:
            bx = gx + off - bw_b / 2
            top_y = map_ry(val)
            draw.rectangle([bx, top_y, bx + bw_b, ry1], fill=col)
            draw_centered_text(draw, bx + bw_b / 2, top_y - 20, f"{val * 100:.1f}%", F_SMALL_B, col)
        for li, ln in enumerate(lbl.split("\n")):
            draw_centered_text(draw, gx, ry1 + 26 + li * 26, ln, F_SMALL_B if li == 0 else F_SMALL, C_TEXT)

    # Small Legend inside Panel B plot top-right
    lg_bx0 = rx1 - 390
    lg_by0 = ry0 + 18
    draw.rounded_rectangle([lg_bx0, lg_by0, rx1 - 18, lg_by0 + 96], radius=10, fill="#F8FAFC", outline=C_BORDER, width=2)
    draw.rectangle([lg_bx0 + 18, lg_by0 + 18, lg_bx0 + 44, lg_by0 + 40], fill=C_TEAL)
    draw.text((lg_bx0 + 56, lg_by0 + 16), "Instruct @ 5-Shot Prefix", font=F_SMALL_B, fill=C_TEXT)
    draw.rectangle([lg_bx0 + 18, lg_by0 + 54, lg_bx0 + 44, lg_by0 + 76], fill=C_PURPLE)
    draw.text((lg_bx0 + 56, lg_by0 + 52), "Instruct @ 1-Sent CoT", font=F_SMALL_B, fill=C_TEXT)

    # Bottom half of Panel B: Concrete Item Table
    ty0 = ry1 + 92
    draw.text((qx0 + 36, ty0), "Concrete Species B Items Across Prompt Formats:", font=F_BODY_B, fill=C_TEXT)
    tcols = [qx0 + 36, qx0 + 465, qx0 + 675, qx0 + 895, qx0 + 1105]
    theaders = ["Question (truncated)", "Base 5-Shot", "Instr 0-Shot", "Instr 5-Shot", "Instr CoT"]
    thy = ty0 + 44
    draw.rectangle([qx0 + 36, thy, qx1 - 36, thy + 44], fill="#E2E8F0")
    for cx, h in zip(tcols, theaders):
        draw.text((cx + 10, thy + 10), h, font=F_SMALL_B, fill=C_TEXT)

    sample_rows = [
        ("King Arthur's final battle?", "Camlann (CR)", "Camelot (CW)", "Camlann (CR)", "Battle of Camlann (CR)", C_TEAL),
        ("Illness Mary II died of (1694)?", "Smallpox (CR)", "Childbed fever", "Smallpox (CR)", "smallpox (CR)", C_TEAL),
        ("Colman's mustard HQ city?", "Norwich (CR)", "Carlow (CW)", "Norwich (CR)", "Norwich (CR)", C_TEAL),
        ("Caledonian Brewery city?", "Edinburgh (CR)", "Inverness (CW)", "Inverness (CW)", "Edinburgh (CR)", C_PURPLE),
        ("Youngest US President?", "T. Roosevelt", "J. F. Kennedy", "J. F. Kennedy", "J. F. Kennedy (CW)", C_CRIMSON),
        ("Author created Dr Finlay?", "A. J. Cronin", "A. A. Milne (CW)", "A J Cronin (UR)", "A. J. Cronin (CR)", C_TEAL),
    ]
    for ri, (q, b, i0, i5, ic, col_tag) in enumerate(sample_rows):
        ry = thy + 48 + ri * 66
        draw.rectangle([qx0 + 36, ry, qx1 - 36, ry + 62], fill="#FFFFFF" if ri % 2 == 0 else "#F8FAFC", outline=C_GRID, width=1)
        draw.text((tcols[0] + 10, ry + 18), q, font=F_SMALL, fill=C_TEXT)
        draw.text((tcols[1] + 10, ry + 18), b, font=F_SMALL_B, fill=C_TEXT)
        draw.text((tcols[2] + 10, ry + 18), i0, font=F_SMALL, fill=C_CRIMSON)
        draw.text((tcols[3] + 10, ry + 18), i5, font=F_SMALL_B, fill=C_CRIMSON if ("Inverness" in i5 or "Kennedy" in i5) else C_TEAL)
        draw.text((tcols[4] + 10, ry + 18), ic, font=F_SMALL_B, fill=C_CRIMSON if "Kennedy" in ic else col_tag)

    return save_canvas(img, "fig_clean_5_confound_dissection.png")


def main() -> None:
    import sys as _sys
    colab_path = RESULTS_DIR / "results_colab_gemini_N2000_K8_T0.7.json"
    if "--fig5-only" in _sys.argv:
        with open(colab_path, encoding="utf-8") as f:
            colab = json.load(f)
        print("Wrote:", make_fig5(colab))
        return

    with open(RESULTS_DIR / "clean_post_training_results.json", encoding="utf-8") as f:
        clean = json.load(f)
    aux = compute_aux_data(clean)
    targets = [
        make_fig1(clean),
        make_fig2(clean, aux),
        make_fig3(clean),
        make_fig4(aux),
    ]
    if colab_path.exists():
        with open(colab_path, encoding="utf-8") as f:
            colab = json.load(f)
        targets.append(make_fig5(colab))
    for fn in targets:
        print("Wrote:", fn)


if __name__ == "__main__":
    main()
