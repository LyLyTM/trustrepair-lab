"""8 bang census cho headline arXiv:2612.47773."""
from fractions import Fraction
from trustrepair_lab import (
    relative_vs_pp, max_baseline, grid_mean, ppl_impact,
    ppl_mean_vs_max, lower_is_better, retrain_speedup, z_gain,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


print("Bang 1: 21% tuong doi vs diem phan tram theo baseline")
for b in ["0.30", "0.50", "0.70", "0.80"]:
    r = relative_vs_pp(Fraction(b))
    print(f"  baseline {b}: tuong doi -> {float(r['relative']):.4f} "
          f"(+{float(r['relative_pp_gain']) * 100:.2f} diem, cat "
          f"{pct(r['error_cut_relative'])} loi con lai); "
          f"doc diem % -> {float(r['pp_reading']):.2f}")

print("Bang 2: baseline toi da chua duoc +21% trong [0,1]")
mb = max_baseline()
print(f"  tuong doi: {float(mb['relative']):.4f}; diem %: {float(mb['pp']):.2f}")

print("Bang 3: max 21% tren luoi model x 3 ho metric, mean tuong thich")
for cells in [6, 9, 12, 15]:
    print(f"  {cells} o, o con lai 0: mean {pct(grid_mean(cells))}; "
          f"o con lai -5%: mean {pct(grid_mean(cells, Fraction(-5, 100)))}")

print("Bang 4: perplexity +<=1% theo baseline")
for p in [5, 10, 50]:
    r = ppl_impact(p)
    print(f"  ppl {p} -> toi da {float(r['max_new']):.2f} "
          f"(+{float(r['abs_increase']):.2f}); delta NLL/token "
          f"{r['delta_nll_per_token']:.5f} nats")

print("Bang 5: <=1% la trung binh hay max? (4 model)")
for worst in ["0.04", "0.07"]:
    rest = ppl_mean_vs_max(4, Fraction(worst))
    print(f"  mot model +{pct(Fraction(worst))} ppl, 3 model con lai "
          f"trung binh {pct(rest)} thi mean van = 1%")

print("Bang 6: metric thap-la-tot (bias/ethics) giam 21% tuong doi")
for b in ["0.60", "0.20", "0.05"]:
    r = lower_is_better(Fraction(b))
    print(f"  {b} -> {float(r['new']):.4f} (giam tuyet doi "
          f"{float(r['abs_drop']) * 100:.2f} diem)")

print("Bang 7: 'compute-efficient' vs 'hours of retraining' khong so")
for repair, retrain in [("0.9", "2"), ("0.1", "10"), ("0.1", "100")]:
    print(f"  sua {repair}h vs retrain {retrain}h: "
          f"{float(retrain_speedup(Fraction(repair), Fraction(retrain))):.1f}x")

print("Bang 8: z minh hoa +21% tuong doi tu baseline 0.50 theo n prompt")
for n in [100, 500, 1000]:
    print(f"  n={n}: z = {z_gain(Fraction(1, 2), n):.2f} (khong ghep cap)")
