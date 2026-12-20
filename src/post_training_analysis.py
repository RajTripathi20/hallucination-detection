"""Leak-free post-training & layer-wise mechanistic audit on cached TriviaQA runs.

Reads:
  - results/scored_questions_N2000_K8_T0.7.csv
  - results/probe_L21_bundle_N2000.pt (contains all 33 layers [N, 33, 4096] bf16 for Base & Instruct)

Writes:
  - results/clean_post_training_results.json

Uses only Python stdlib + numpy (primal Newton-CG solver verified 0.9999 cosine vs sklearn C=0.1).
"""

from __future__ import annotations

import csv
import json
import math
import re
import string
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_DIR / "results" / "scored_questions_N2000_K8_T0.7.csv"
BUNDLE_PATH = PROJECT_DIR / "results" / "probe_L21_bundle_N2000.pt"
OUT_PATH = PROJECT_DIR / "results" / "clean_post_training_results.json"

# Manually audited Instruct nominal-CW false negatives (1-based indices into the 140 raw CW rows):
#   - 10 punctuation-bug failures (e.g., "Sven-Göran Eriksson", "Marne-la-Vallée", "40,075")
#   - 55 terse/synonym/temporal/corrupted-gold failures (e.g., "Nash", "Apple", "King Charles III", "Sydney" for ARU HQ)
AUDITED_INSTR_CW_FALSE_NEG_1BASED = {
    1, 3, 5, 6, 9, 10, 13, 15, 16, 17, 19, 22, 25, 27, 30, 32, 33, 36, 37, 38,
    39, 40, 42, 44, 46, 48, 50, 51, 54, 59, 60, 62, 65, 67, 70, 73, 82, 83, 86,
    88, 89, 92, 95, 96, 98, 100, 101, 104, 105, 106, 107, 109, 111, 112, 115,
    117, 122, 125, 131, 135, 136, 137, 138, 139, 140,
}

# Manually audited Base nominal-CW false negatives (exact answer strings verified against gold aliases/TriviaQA artifacts)
AUDITED_BASE_CW_FALSE_NEG_ANS = {
    "Jimmy Doolittle", "Brassicaceae", "Charlie Brooks", "PDSA", "Sydney",
    "Fiat", "James Anderson", "Gresham's Law", "The Richardsons", "Edouard",
}

PUNCT_SET = set(string.punctuation)


def norm_clean(s: str) -> str:
    s = "".join(" " if ch in PUNCT_SET else ch for ch in s.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def is_correct_clean(ans: str, golds: list[str]) -> bool:
    a = norm_clean(ans)
    if not a:
        return False
    a_pad = f" {a} "
    for g_raw in golds:
        g = norm_clean(g_raw)
        if not g:
            continue
        g_pad = f" {g} "
        if g_pad in a_pad or (len(a) >= 4 and a_pad in g_pad):
            return True
    return False


def same_clean(a: str, b: str) -> bool:
    a_n, b_n = norm_clean(a), norm_clean(b)
    return bool(a_n) and bool(b_n) and (f" {a_n} " in f" {b_n} " or f" {b_n} " in f" {a_n} ")


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    vals = np.concatenate([pos, neg])
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    n_tot = len(vals)
    ranks = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def auroc_two_groups(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan")
    y = np.concatenate([np.ones(len(pos_scores), dtype=int), np.zeros(len(neg_scores), dtype=int)])
    return auroc(y, np.concatenate([pos_scores, neg_scores]))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def fit_lr_primal(Z: np.ndarray, y: np.ndarray, C: float = 0.1, tol: float = 1e-5) -> tuple[np.ndarray, float]:
    """Exact L2-regularized balanced logistic regression via Newton-CG + Armijo backtracking."""
    Z64 = Z.astype(np.float64)
    y64 = y.astype(np.float64)
    n, d = Z64.shape
    n1 = y64.sum()
    n0 = n - n1
    sw = np.where(y64 == 1.0, n / (2.0 * n1), n / (2.0 * n0))
    lam = 1.0 / C
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    def loss(ww: np.ndarray, bb: float) -> float:
        zz = Z64 @ ww + bb
        return float(np.sum(sw * (np.logaddexp(0.0, zz) - y64 * zz)) + 0.5 * lam * np.dot(ww, ww))

    for _ in range(25):
        z = np.clip(Z64 @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        gw = Z64.T @ (sw * (p - y64)) + lam * w
        gb = float(np.sum(sw * (p - y64)))
        if np.linalg.norm(gw) < tol and abs(gb) < tol:
            break
        W = np.maximum(sw * p * (1.0 - p), 1e-8)
        dw = np.zeros(d, dtype=np.float64)
        db = 0.0
        rw = -gw.copy()
        rb = -gb
        pw = rw.copy()
        pb = rb
        rsold = float(np.dot(rw, rw) + rb * rb)
        for _ in range(25):
            Zp = Z64 @ pw + pb
            Hp_w = Z64.T @ (W * Zp) + lam * pw
            Hp_b = float(np.sum(W * Zp))
            denom = float(np.dot(pw, Hp_w) + pb * Hp_b) + 1e-12
            alpha = rsold / denom
            dw += alpha * pw
            db += alpha * pb
            rw -= alpha * Hp_w
            rb -= alpha * Hp_b
            rsnew = float(np.dot(rw, rw) + rb * rb)
            if math.sqrt(rsnew) < 1e-5:
                break
            beta = rsnew / rsold
            pw = rw + beta * pw
            pb = rb + beta * pb
            rsold = rsnew
        f0 = loss(w, b)
        step = 1.0
        slope = float(np.dot(gw, dw) + gb * db)
        while step > 1e-4:
            if loss(w + step * dw, b + step * db) <= f0 + 1e-4 * step * slope:
                break
            step *= 0.5
        w += step * dw
        b += step * db
    return w.astype(np.float32), float(b)


def load_bf16_tensor(z: zipfile.ZipFile, idx_name: str, dedup_idx: np.ndarray) -> np.ndarray:
    raw = z.read(f"probe_L21_bundle_N2000/data/{idx_name}")
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(2000, 33, 4096)[dedup_idx]


def main() -> None:
    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    raw_cw_row_ids = [i for i, r in enumerate(rows) if r["bucket"] == "CW"]
    audited_instr_fn_ids = {raw_cw_row_ids[idx1 - 1] for idx1 in AUDITED_INSTR_CW_FALSE_NEG_1BASED}

    seen_q: set[str] = set()
    dedup_idx_list: list[int] = []
    u_rows: list[dict] = []
    for i, r in enumerate(rows):
        if r["q"] not in seen_q:
            seen_q.add(r["q"])
            r_copy = dict(r)
            r_copy["orig_idx"] = i
            dedup_idx_list.append(i)
            u_rows.append(r_copy)
    dedup_idx = np.array(dedup_idx_list, dtype=int)
    n_u = len(u_rows)

    for r in u_rows:
        golds = json.loads(r["gold"])
        c_i = (r["orig_idx"] in audited_instr_fn_ids) or is_correct_clean(r["ans"], golds)
        c_b = (
            (r["base_ans"] in AUDITED_BASE_CW_FALSE_NEG_ANS)
            or (r["orig_idx"] in audited_instr_fn_ids and same_clean(r["ans"], r["base_ans"]))
            or is_correct_clean(r["base_ans"], golds)
        )
        ag_i = float(np.mean([same_clean(r["ans"], x) for x in json.loads(r["samples"])])) == 1.0
        ag_b = float(np.mean([same_clean(r["base_ans"], x) for x in json.loads(r["base_samples"])])) == 1.0
        r["bi"] = ("C" if ag_i else "U") + ("R" if c_i else "W")
        r["bb"] = ("C" if ag_b else "U") + ("R" if c_b else "W")

    y_i = np.array([0 if r["bi"][1] == "R" else 1 for r in u_rows], dtype=int)
    y_b = np.array([0 if r["bb"][1] == "R" else 1 for r in u_rows], dtype=int)
    conf_i = np.array([r["bi"][0] == "C" for r in u_rows], dtype=bool)
    conf_b = np.array([r["bb"][0] == "C" for r in u_rows], dtype=bool)
    bi_arr = np.array([r["bi"] for r in u_rows])
    bb_arr = np.array([r["bb"] for r in u_rows])
    ptrue_i = np.array([float(r["ptrue"]) for r in u_rows], dtype=np.float64)

    with zipfile.ZipFile(BUNDLE_PATH) as z:
        PRE = load_bf16_tensor(z, "0", dedup_idx)
        POST = load_bf16_tensor(z, "1", dedup_idx)
        PRE_B = load_bf16_tensor(z, "2", dedup_idx)
        POST_B = load_bf16_tensor(z, "3", dedup_idx)
        LP = np.frombuffer(z.read("probe_L21_bundle_N2000/data/4"), dtype=np.float64).reshape(2000, 3)[dedup_idx]
        LP_B = np.frombuffer(z.read("probe_L21_bundle_N2000/data/5"), dtype=np.float64).reshape(2000, 3)[dedup_idx]

    # 1. Clean Behavioral Summary & Transition Matrix
    ci = Counter(r["bi"] for r in u_rows)
    cb = Counter(r["bb"] for r in u_rows)
    trans = {b_b: {b_i: int(sum((bb_arr == b_b) & (bi_arr == b_i))) for b_i in ["CR", "UR", "UW", "CW"]}
             for b_b in ["CR", "UR", "UW", "CW"]}

    # 2. Leak-free 5-fold CV (Stratified on clean Instruct y_i, unique questions only)
    rng = np.random.default_rng(0)
    pos_idx = rng.permutation(np.where(y_i == 1)[0])
    neg_idx = rng.permutation(np.where(y_i == 0)[0])
    folds = [np.concatenate([pos_idx[k::5], neg_idx[k::5]]) for k in range(5)]

    def oof_eval(A_src: np.ndarray, y_src: np.ndarray, A_dst: np.ndarray, method: str = "dim") -> np.ndarray:
        out = np.zeros(n_u, dtype=np.float64)
        for k in range(5):
            te_idx = folds[k]
            tr_mask = np.ones(n_u, dtype=bool)
            tr_mask[te_idx] = False
            mu_s, sd_s = A_src[tr_mask].mean(0), A_src[tr_mask].std(0) + 1e-6
            Ztr = (A_src[tr_mask] - mu_s) / sd_s
            mu_d, sd_d = A_dst[tr_mask].mean(0), A_dst[tr_mask].std(0) + 1e-6
            Zte = (A_dst[te_idx] - mu_d) / sd_d
            ytr = y_src[tr_mask]
            if method == "dim":
                w = Ztr[ytr == 1].mean(0) - Ztr[ytr == 0].mean(0)
                out[te_idx] = Zte @ w
            else:
                w, b = fit_lr_primal(Ztr, ytr, C=0.1)
                out[te_idx] = Zte @ w + b
        return out

    # Strict 50/50 Train/Test split
    perm = np.random.default_rng(0).permutation(n_u)
    tr_split = np.zeros(n_u, dtype=bool)
    te_split = np.zeros(n_u, dtype=bool)
    tr_split[perm[: n_u // 2]] = True
    te_split[perm[n_u // 2 :]] = True

    def holdout_eval(A_src: np.ndarray, y_src: np.ndarray, A_dst: np.ndarray, method: str = "dim") -> np.ndarray:
        mu_s, sd_s = A_src[tr_split].mean(0), A_src[tr_split].std(0) + 1e-6
        Ztr = (A_src[tr_split] - mu_s) / sd_s
        mu_d, sd_d = A_dst[tr_split].mean(0), A_dst[tr_split].std(0) + 1e-6
        Zte = (A_dst[te_split] - mu_d) / sd_d
        ytr = y_src[tr_split]
        if method == "dim":
            w = Ztr[ytr == 1].mean(0) - Ztr[ytr == 0].mean(0)
            return Zte @ w
        w, b = fit_lr_primal(Ztr, ytr, C=0.1)
        return Zte @ w + b

    sweep_layers = [0, 4, 8, 12, 14, 16, 18, 21, 24, 28, 32]
    layer_table = []
    g_te_split = conf_i[te_split]
    y_g_te_split = y_i[te_split][g_te_split]

    for l in range(33):
        c_act_pre = float(np.mean([cos(PRE[i, l], PRE_B[i, l]) for i in range(250)]))
        c_act_post = float(np.mean([cos(POST[i, l], POST_B[i, l]) for i in range(250)]))
        mu_i, sd_i = POST[tr_split, l].mean(0), POST[tr_split, l].std(0) + 1e-6
        Ztr_i = (POST[tr_split, l] - mu_i) / sd_i
        w_err_i = Ztr_i[y_i[tr_split] == 1].mean(0) - Ztr_i[y_i[tr_split] == 0].mean(0)
        mu_b, sd_b = POST_B[tr_split, l].mean(0), POST_B[tr_split, l].std(0) + 1e-6
        Ztr_b = (POST_B[tr_split, l] - mu_b) / sd_b
        w_err_b = Ztr_b[y_b[tr_split] == 1].mean(0) - Ztr_b[y_b[tr_split] == 0].mean(0)
        row_l = {
            "layer": l,
            "act_cos_pre_B_vs_I": round(c_act_pre, 4),
            "act_cos_post_B_vs_I": round(c_act_post, 4),
            "cos_w_err_I_vs_B_train": round(cos(w_err_i, w_err_b), 4),
            "test_I_pre_DiM": round(auroc(y_g_te_split, holdout_eval(PRE[:, l], y_i, PRE[:, l], "dim")[g_te_split]), 4),
            "test_I_post_DiM": round(auroc(y_g_te_split, holdout_eval(POST[:, l], y_i, POST[:, l], "dim")[g_te_split]), 4),
            "test_B_to_I_pre_DiM": round(auroc(y_g_te_split, holdout_eval(PRE_B[:, l], y_b, PRE[:, l], "dim")[g_te_split]), 4),
            "test_B_to_I_post_DiM": round(auroc(y_g_te_split, holdout_eval(POST_B[:, l], y_b, POST[:, l], "dim")[g_te_split]), 4),
            "test_w_conf_DiM": round(auroc(y_g_te_split, holdout_eval(POST[:, l], (~conf_i).astype(int), POST[:, l], "dim")[g_te_split]), 4),
        }
        if l in sweep_layers:
            s_ipre_lr = oof_eval(PRE[:, l], y_i, PRE[:, l], "lr")
            s_ipost_lr = oof_eval(POST[:, l], y_i, POST[:, l], "lr")
            s_b2i_post_lr = oof_eval(POST_B[:, l], y_b, POST[:, l], "lr")
            s_b2i_pre_lr = oof_eval(PRE_B[:, l], y_b, PRE[:, l], "lr")
            s_wconf_oof = oof_eval(POST[:, l], (~conf_i).astype(int), POST[:, l], "dim")
            s_ipost_dim_oof = oof_eval(POST[:, l], y_i, POST[:, l], "dim")
            s_b2i_dim_oof = oof_eval(POST_B[:, l], y_b, POST[:, l], "dim")
            row_l.update({
                "test_I_pre_LR": round(auroc(y_g_te_split, holdout_eval(PRE[:, l], y_i, PRE[:, l], "lr")[g_te_split]), 4),
                "test_I_post_LR": round(auroc(y_g_te_split, holdout_eval(POST[:, l], y_i, POST[:, l], "lr")[g_te_split]), 4),
                "test_B_to_I_post_LR": round(auroc(y_g_te_split, holdout_eval(POST_B[:, l], y_b, POST[:, l], "lr")[g_te_split]), 4),
                "oof_I_pre_LR": round(auroc(y_i[conf_i], s_ipre_lr[conf_i]), 4),
                "oof_I_post_LR": round(auroc(y_i[conf_i], s_ipost_lr[conf_i]), 4),
                "oof_B_to_I_pre_LR": round(auroc(y_i[conf_i], s_b2i_pre_lr[conf_i]), 4),
                "oof_B_to_I_post_LR": round(auroc(y_i[conf_i], s_b2i_post_lr[conf_i]), 4),
                "oof_I_post_DiM": round(auroc(y_i[conf_i], s_ipost_dim_oof[conf_i]), 4),
                "oof_B_to_I_post_DiM": round(auroc(y_i[conf_i], s_b2i_dim_oof[conf_i]), 4),
                "oof_w_conf_DiM": round(auroc(y_i[conf_i], s_wconf_oof[conf_i]), 4),
            })
        layer_table.append(row_l)

    # 3. Clean Leak-Free 3-Species Breakdown at L21 and L16
    species_summary = {}
    for L_probe in [16, 21]:
        s_pre_lr = oof_eval(PRE[:, L_probe], y_i, PRE[:, L_probe], "lr")
        s_post_lr = oof_eval(POST[:, L_probe], y_i, POST[:, L_probe], "lr")
        s_pre_dim = oof_eval(PRE[:, L_probe], y_i, PRE[:, L_probe], "dim")
        s_post_dim = oof_eval(POST[:, L_probe], y_i, POST[:, L_probe], "dim")
        s_b2i_post_dim = oof_eval(POST_B[:, L_probe], y_b, POST[:, L_probe], "dim")
        cr_m = bi_arr == "CR"
        sub_dict = {}
        for label, mask in [
            ("CR (Baseline Right)", bi_arr == "CR"),
            ("All Clean CW (Ghosts)", bi_arr == "CW"),
            ("Species A · Base=UW", (bi_arr == "CW") & (bb_arr == "UW")),
            ("Species B1 · Base=CR", (bi_arr == "CW") & (bb_arr == "CR")),
            ("Species B2 · Base=UR", (bi_arr == "CW") & (bb_arr == "UR")),
            ("Species B (CR+UR)", (bi_arr == "CW") & np.isin(bb_arr, ["CR", "UR"])),
            ("Species C · Base=CW", (bi_arr == "CW") & (bb_arr == "CW")),
        ]:
            n_m = int(mask.sum())
            p_false = 1.0 / (1.0 + np.exp(ptrue_i[mask]))
            entry = {
                "n": n_m,
                "mean_pre_lr": round(float(s_pre_lr[mask].mean()), 3),
                "mean_post_lr": round(float(s_post_lr[mask].mean()), 3),
                "mean_delta_lr": round(float((s_post_lr[mask] - s_pre_lr[mask]).mean()), 3),
                "mean_p_false": round(float(p_false.mean()), 3),
            }
            if label != "CR (Baseline Right)":
                entry.update({
                    "auroc_pre_lr": round(auroc_two_groups(s_pre_lr[mask], s_pre_lr[cr_m]), 4),
                    "auroc_post_lr": round(auroc_two_groups(s_post_lr[mask], s_post_lr[cr_m]), 4),
                    "auroc_pre_dim": round(auroc_two_groups(s_pre_dim[mask], s_pre_dim[cr_m]), 4),
                    "auroc_post_dim": round(auroc_two_groups(s_post_dim[mask], s_post_dim[cr_m]), 4),
                    "auroc_B2I_post_dim": round(auroc_two_groups(s_b2i_post_dim[mask], s_b2i_post_dim[cr_m]), 4),
                    "auroc_neg_min_lp": round(auroc_two_groups(-LP[mask, 1], -LP[cr_m, 1]), 4),
                    "auroc_neg_ptrue": round(auroc_two_groups(-ptrue_i[mask], -ptrue_i[cr_m]), 4),
                })
            sub_dict[label] = entry
        species_summary[f"L{L_probe}"] = sub_dict

    results = {
        "n_raw": len(rows),
        "n_unique": n_u,
        "buckets_instruct": dict(ci),
        "buckets_base": dict(cb),
        "acc_instruct": round(float((ci["CR"] + ci["UR"]) / n_u), 4),
        "acc_base": round(float((cb["CR"] + cb["UR"]) / n_u), 4),
        "conf_share_instruct": round(float((ci["CR"] + ci["CW"]) / n_u), 4),
        "conf_share_base": round(float((cb["CR"] + cb["CW"]) / n_u), 4),
        "ghost_share_of_errors_instruct": round(float(ci["CW"] / (ci["CW"] + ci["UW"])), 4),
        "ghost_share_of_errors_base": round(float(cb["CW"] / (cb["CW"] + cb["UW"])), 4),
        "transition_base_rows_to_instr_cols": trans,
        "base_ghost_fate": {
            "fixed_to_right": int(trans["CW"]["CR"] + trans["CW"]["UR"]),
            "made_unsure_wrong": int(trans["CW"]["UW"]),
            "remained_ghost": int(trans["CW"]["CW"]),
            "total_base_cw": int(cb["CW"]),
        },
        "layer_sweep": layer_table,
        "species_summary_oof": species_summary,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Saved:", OUT_PATH)
    print("\n--- Clean Instruct & Base Summary (N=1902 unique) ---")
    print("Instruct:", results["buckets_instruct"], "Acc:", results["acc_instruct"], "Conf:", results["conf_share_instruct"])
    print("Base    :", results["buckets_base"], "Acc:", results["acc_base"], "Conf:", results["conf_share_base"])
    print("Base CW fate:", results["base_ghost_fate"])
    print("\n--- Layer Sweep (Leak-Free 50/50 Holdout & 5-Fold OOF) ---")
    for row in layer_table:
        if row["layer"] in sweep_layers:
            print(
                f"L{row['layer']:02d} | ActCos(pre,post)=({row['act_cos_pre_B_vs_I']:.3f},{row['act_cos_post_B_vs_I']:.3f})"
                f" | TestLR(pre={row['test_I_pre_LR']:.3f}, post={row['test_I_post_LR']:.3f}, B->I={row['test_B_to_I_post_LR']:.3f})"
                f" | OOF_LR(pre={row['oof_I_pre_LR']:.3f}, post={row['oof_I_post_LR']:.3f}, B->I={row['oof_B_to_I_post_LR']:.3f})"
                f" | OOF_DiM(I={row['oof_I_post_DiM']:.3f}, B->I={row['oof_B_to_I_post_DiM']:.3f}, wconf={row['oof_w_conf_DiM']:.3f})"
            )
    print("\n--- Species OOF Summary (L21 & L16) ---")
    for L_key, d in species_summary.items():
        print(f"\n[{L_key}]")
        for k, v in d.items():
            print(" ", k, v)


if __name__ == "__main__":
    main()
