"""Estimate which signs characterise lab-confirmed T. parva Theileriosis in IDEAL: signs seen in >=30% of positive
episodes AND significantly more often than in other clinical episodes (Fisher exact, p<0.05)."""
import sys, pandas as pd
from scipy.stats import fisher_exact
def estimate(V, min_prev=0.30, alpha=0.05):
    sy = [c for c in V.columns if c not in ("VisitID","CalfID","tparva","recent_calving")]
    pos, oth, out = V[V.tparva == 1], V[V.tparva == 0], []
    for s in sy:
        a, b, c, d = pos[s].sum(), len(pos)-pos[s].sum(), oth[s].sum(), len(oth)-oth[s].sum()
        p = fisher_exact([[a, b], [c, d]])[1]
        if a/len(pos) >= min_prev and a/len(pos) > c/len(oth) and p < alpha:
            out.append((s, round(a/len(pos), 2), round(c/len(oth), 2), p))
    return out
if __name__ == "__main__":
    V = pd.read_csv("data/ideal_all_visits.csv"); R = estimate(V)
    print("positives:", int(V.tparva.sum()), "| other clinical visits:", int((V.tparva == 0).sum()))
    pd.DataFrame([("Theileriosis", s, pv, po, "%.4f" % p, int(V.tparva.sum()), "IDEAL T. parva (RLB) vs other clinical visits") for s, pv, po, p in R],
      columns=["disease","symptom_id","prevalence_in_cases","prevalence_in_other_episodes","fisher_p","n_cases","basis"]).to_csv("data/ideal_profiles.csv", index=False)
    for r in R: print("  %-22s cases %.0f%%  other %.0f%%  p=%.4f" % (r[0], 100*r[1], 100*r[2], r[3]))
