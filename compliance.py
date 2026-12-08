import json, os
H, D = 3600e3, 86400e3
REF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference.json"), encoding="utf-8"))
DRUGS = REF["drugs"]

def public():
    return {k: dict(n=v["n"], m=v.get("m"), e=v.get("e"), dose=v.get("dose"), md=v.get("md"), ban=int(bool(v.get("ban"))),
                    mm=v.get("mrl_milk"), me=v.get("mrl_meat"), src=v.get("src", "")) for k, v in DRUGS.items()}

def calc(ts, now, tests=()):
    r = dict(milk=0, meat=0, ban=0, fl=[])
    for t in ts:
        d = DRUGS[t["d"]]
        if d.get("ban"): r["ban"] = 1; r["fl"].append(d["n"]); continue
        end, f = t["s"] + t["n"] * D, 1.0
        if t["o"] > d["dose"]: f *= 1.5; r["fl"].append("Extra-label dose x1.5 (%s)" % d["n"])
        if t["n"] > d["md"]: f *= 1.25; r["fl"].append("Long course x1.25 (%s)" % d["n"])
        if any(x["d"] == t["d"] and x["s"] < t["s"] and t["s"] - x["s"] < 30 * D for x in ts):
            f *= 1.2; r["fl"].append("Repeat course x1.2 (%s)" % d["n"])
        fm, fe = (t.get("fm") or 0) * H, (t.get("fe") or 0) * D
        if fm > d["m"] * H * f or fe > d["e"] * D * f: r["fl"].append("FARAD/vet interval applied (%s)" % d["n"])
        r["milk"] = max(r["milk"], end + max(d["m"] * H * f, fm))
        r["meat"] = max(r["meat"], end + max(d["e"] * D * f, fe))
    r["mOk"] = int(not r["ban"] and r["milk"] <= now)
    r["eOk"] = int(not r["ban"] and r["meat"] <= now)
    for p, ok in (("milk", "mOk"), ("meat", "eOk")):  # a positive residue test blocks until a later negative test
        last = max((x for x in tests if x["p"] == p), key=lambda x: (x["s"], x.get("id", 0)), default=None)   # id breaks ties when two tests share a millisecond
        r["pos_" + p] = int(bool(last and last["res"] == "pos"))
        if r["pos_" + p]: r[ok] = 0; r["fl"].append("Residue test positive (%s): a later negative test is required" % p)
    return r

LIM = REF["amu_limits"]

def amu_animal(ts, now):
    """Antimicrobial use of one animal in the rolling window, compared with the limits."""
    rs = [t for t in ts if t["s"] >= now - LIM["window_days"] * D]
    checks = [("courses", len(rs), LIM["animal_max_courses"]), ("treatment days", sum(t["n"] for t in rs), LIM["animal_max_days"]),
              ("restricted-drug courses", sum(1 for t in rs if t["d"] in LIM["restricted"]), LIM["restricted_max_courses"])]
    over = ["%s %d (limit %d)" % (n, v, m) for n, v, m in checks if v > m]
    near = ["%s %d of %d" % (n, v, m) for n, v, m in checks if m * LIM["warn_at"] <= v <= m]
    return dict(courses=checks[0][1], days=checks[1][1], status="over" if over else "warn" if near else "ok", reasons=over + near)

def amu_farms(ts, animals, now):
    """Treatment days per animal for each farm in the rolling window."""
    by, out = {}, []
    for aid, farm in animals: by.setdefault(farm, []).append(aid)
    for farm, ids in sorted(by.items()):
        days = sum(t["n"] for t in ts if t["a"] in ids and t["s"] >= now - LIM["window_days"] * D)
        per, m = days / len(ids), LIM["farm_max_days_per_animal"]
        out.append(dict(farm=farm, animals=len(ids), days=days, per=round(per, 2), status="over" if per > m else "warn" if per >= m * LIM["warn_at"] else "ok"))
    return out

VAX = {k: v for k, v in REF["vaccines"].items() if k != "note"}
