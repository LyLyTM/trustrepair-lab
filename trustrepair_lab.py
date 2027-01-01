"""Census dinh luong headline arXiv:2612.47773 (TrustRepair).

Abstract: up to 21% improvement in trustworthiness metrics, <=1%
perplexity impact, multiple LLMs of varying sizes. Khong in ten/kich
thuoc model, metric nao dat 21%, gia tri tuyet doi, n, CI, kich thuoc
subset, hay chi phi GPU-gio. So hoc Fraction chinh xac o cho duoc.
"""
from fractions import Fraction
import math

GAIN = Fraction(21, 100)      # "up to 21%"
PPL_CAP = Fraction(1, 100)    # "<= 1%" perplexity impact


def relative_vs_pp(baseline):
    """Doc 21% la tuong doi hay diem phan tram, baseline trong [0,1]."""
    b = Fraction(baseline)
    rel = b * (1 + GAIN)
    pp = b + GAIN
    return {
        "baseline": b,
        "relative": rel,
        "relative_pp_gain": rel - b,
        "pp_reading": pp,
        "relative_feasible": rel <= 1,
        "pp_feasible": pp <= 1,
        "error_cut_relative": (rel - b) / (1 - b) if b < 1 else None,
    }


def max_baseline():
    """Baseline lon nhat con chua duoc +21% trong thang [0,1]."""
    return {
        "relative": 1 / (1 + GAIN),   # 100/121 = 0.8264
        "pp": 1 - GAIN,               # 0.79
    }


def grid_mean(cells, other=Fraction(0)):
    """Max 21% tren luoi `cells` o; cac o con lai bang `other`."""
    return (GAIN + (cells - 1) * Fraction(other)) / cells


def ppl_impact(ppl):
    """Perplexity tang toi da 1%: tuyet doi va delta NLL/token."""
    p = Fraction(ppl)
    return {
        "ppl": p,
        "max_new": p * (1 + PPL_CAP),
        "abs_increase": p * PPL_CAP,
        "delta_nll_per_token": math.log(1.01),
    }


def ppl_mean_vs_max(models, worst):
    """Neu <=1% la trung binh: mot model `worst`, phan con lai can bao nhieu."""
    rest = (models * PPL_CAP - Fraction(worst)) / (models - 1)
    return rest


def lower_is_better(baseline):
    """Metric bias/ethics thuong thap-la-tot: giam 21% tuong doi."""
    b = Fraction(baseline)
    return {"baseline": b, "new": b * (1 - GAIN), "abs_drop": b * GAIN}


def subset_compute_ratio(small, large):
    """Subset 'small' khong so: ti le chi phi sua giua hai doc."""
    return Fraction(large) / Fraction(small)


def retrain_speedup(repair_hours, retrain_hours):
    return Fraction(retrain_hours) / Fraction(repair_hours)


def se_diff(p1, p2, n):
    """SE minh hoa chenh hai ti le khong ghep cap, n moi phia."""
    return math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)


def z_gain(baseline, n):
    """z minh hoa cua +21% tuong doi tren metric ti le, n prompt."""
    b = float(baseline)
    new = b * 1.21
    return (new - b) / se_diff(b, new, n)
