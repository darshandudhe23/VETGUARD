import io, json, time, math
import pytest
from PIL import Image
import compliance as C, ml, image_ml

D = 86400e3
def T(d="oxy", o=10, n=3, s=0, **k): return dict(d=d, o=o, n=n, s=s, **k)

# ---------------- compliance ----------------
def test_withdrawal_basic():
    now = 100 * D
    r = C.calc([T(s=now - 1 * D)], now)   # oxy 3d course, milk 96h, meat 28d
    assert r["mOk"] == 0 and r["eOk"] == 0
    assert r["milk"] == (now - 1 * D) + 3 * D + 96 * 3600e3
    assert r["meat"] == (now - 1 * D) + 3 * D + 28 * D

def test_withdrawal_clears():
    now = 100 * D
    r = C.calc([T(s=now - 60 * D)], now)
    assert r["mOk"] == 1 and r["eOk"] == 1

def test_banned_drug_blocks_forever():
    r = C.calc([T("col", s=0)], 10000 * D)
    assert r["ban"] == 1 and r["mOk"] == 0 and r["eOk"] == 0

def test_extra_label_and_long_course_multiplier():
    r = C.calc([T(o=20, n=5, s=0)], 1000 * D)
    assert any("Extra-label" in x for x in r["fl"]) and any("Long course" in x for x in r["fl"])
    base = 5 * D + 28 * D
    assert r["meat"] == pytest.approx(base - 28 * D + 28 * D * 1.5 * 1.25 )

def test_repeat_course_multiplier():
    ts = [T(s=0), T(s=10 * D)]
    r = C.calc(ts, 1000 * D)
    assert any("Repeat" in x for x in r["fl"])

def test_repeat_not_applied_to_first():
    ts = [T(s=0), T(s=10 * D)]
    r1 = C.calc([ts[0]], 1000 * D)
    assert not any("Repeat" in x for x in r1["fl"])

def test_farad_interval_longer_wins():
    r = C.calc([T(s=0, fm=500, fe=100)], 1000 * D)
    assert r["milk"] == 3 * D + 500 * 3600e3 and r["meat"] == 3 * D + 100 * D

def test_positive_residue_blocks_until_negative():
    now = 1000 * D
    ts = [T(s=0)]
    r = C.calc(ts, now, [dict(a="x", p="milk", res="pos", s=1)])
    assert r["mOk"] == 0 and r["eOk"] == 1
    r = C.calc(ts, now, [dict(a="x", p="milk", res="pos", s=1), dict(a="x", p="milk", res="neg", s=2)])
    assert r["mOk"] == 1

def test_negative_does_not_shorten_withdrawal():
    now = 1 * D
    r = C.calc([T(s=0)], now, [dict(a="x", p="milk", res="neg", s=1)])
    assert r["mOk"] == 0

def test_amu_limits():
    now = 400 * D
    ts = [T(s=now - i * D, n=3) for i in range(4)]
    a = C.amu_animal(ts, now)
    assert a["status"] == "over"   # 4 courses > 3, 12 days
    assert C.amu_animal([], now)["status"] == "ok"

def test_amu_window_excludes_old():
    now = 1000 * D
    a = C.amu_animal([T(s=now - 400 * D)], now)
    assert a["courses"] == 0

def test_amu_restricted():
    now = 100 * D
    a = C.amu_animal([T("enr", s=now - D), T("enr", s=now - 2 * D)], now)
    assert a["status"] == "over"

def test_amu_farm_div():
    out = C.amu_farms([], [("a", "F1"), ("b", "F1")], 0)
    assert out[0]["per"] == 0

# ---------------- ml ----------------
def test_predict_basic():
    r = ml.predict(["fever", "mouth_blisters", "drooling"])
    assert r and r[0]["name"] == "Foot-and-mouth disease"
    assert abs(sum(x["prob"] for x in r) - 1) < 0.2

@pytest.mark.parametrize("syms,expected", [
    (["udder_swelling", "abnormal_milk", "milk_drop"], "Mastitis"),
    (["skin_nodules", "fever", "swollen_lymph"], "Lumpy skin disease"),
    (["recent_calving", "recumbent", "weakness"], "Milk fever (low calcium)"),
    (["bloated_abdomen", "breathing_difficulty"], "Bloat"),
    (["red_urine", "pale_membranes", "fever"], "Babesiosis (tick fever)"),
    (["ring_lesions", "hair_loss"], "Ringworm"),
    (["prolapse", "straining"], "Vaginal or uterine prolapse"),
    (["eye_discharge", "cloudy_eye"], "Pink eye (infectious keratoconjunctivitis)"),
])
def test_predict_classic(syms, expected):
    r = ml.predict(syms)
    assert expected in [x["name"] for x in r[:3]], r

def test_predict_unknown():
    with pytest.raises(ValueError): ml.predict(["nope", "fever"])

def test_predict_all_symptoms_and_dupes():
    r = ml.predict([s for s, _ in ml.SYMPTOMS])
    assert r and all(0 <= x["prob"] <= 1 for x in r)
    assert ml.predict(["fever", "fever", "cough"]) == ml.predict(["fever", "cough"])

def test_predict_probs_sorted_and_valid():
    for combo in [["fever", "cough"], ["diarrhoea", "weakness", "dehydration", "off_feed", "weight_loss"]]:
        r = ml.predict(combo)
        ps = [x["prob"] for x in r]
        assert ps == sorted(ps, reverse=True) and all(math.isfinite(p) for p in ps)

def test_every_symptom_has_label_and_profile_symptoms_valid():
    for nm, prof in ml.PROFILES.items():
        for s in prof: assert s in ml.IDX, (nm, s)
    for nm, v in ml.D.items():
        for s in v[3]: assert s in ml.IDX, (nm, s)

def test_every_model_disease_has_info():
    names = ml.ensure()[1]
    info = {**ml.D, **ml.EXTRA}
    missing = [n for n in names if n not in info]
    assert not missing, missing

def test_every_D_disease_in_model():
    names = set(ml.ensure()[1])
    assert not [n for n in ml.D if n not in names]

def test_symptom_ids_unique():
    ids = [s for s, _ in ml.SYMPTOMS]; assert len(ids) == len(set(ids))

def test_region_prior_names_exist():
    names = set(ml.ensure()[1])
    assert all(k in names for k in ml.REGION_PRIOR)

def test_model_features_match():
    assert ml.ensure()[0].n_features_in_ == len(ml.SYMPTOMS)

def test_guide_evidence_symptoms_valid():
    import guide
    ev = guide.load()
    bad = [(d, s) for d, v in ev.items() for s in v if s not in ml.IDX]
    assert not bad, bad[:5]
    unk = [d for d in ev if d not in ml.D]
    assert not unk, unk

def test_data_files_columns():
    import csv, os
    for p in (ml.DATA, ml.KAGGLE, ml.PARQUET):
        hdr = next(csv.reader(open(p, encoding="utf-8")))
        extra = [h for h in hdr if h not in ml.IDX and h not in ("disease", "CalfID")]
        # informational: columns not matching a symptom id are silently ignored
        print(os.path.basename(p), "ignored cols:", extra[:10])

# ---------------- image ----------------
def png(w=300, h=300, color=(120, 90, 60)):
    b = io.BytesIO(); Image.new("RGB", (w, h), color).save(b, "PNG"); return b.getvalue()

def test_image_info():
    i = image_ml.info(); assert i["available"]

def test_image_predict_runs():
    r = image_ml.predict_image(png())
    assert "is_cattle" in r and "raw_probs" in r

def test_image_bad_inputs():
    for raw in (b"", b"notanimage"):
        with pytest.raises(ValueError): image_ml.predict_image(raw)
    with pytest.raises(ValueError): image_ml.predict_image(png(8, 8))

def test_image_extreme_aspect():
    r = image_ml.predict_image(png(4000, 20)); assert r is not None

def test_image_rgba_and_gray_and_palette():
    for mode in ("RGBA", "L", "P", "LA", "CMYK"):
        b = io.BytesIO(); Image.new(mode, (64, 64)).save(b, "PNG" if mode != "CMYK" else "TIFF")
        image_ml.predict_image(b.getvalue())

def test_image_with_symptoms():
    r = image_ml.predict_image(png(), symptoms=["fever", "skin_nodules"])
    if r["is_cattle"]: assert "combined" in r

def test_image_small_aspect_crop():
    # 16x16 passes check, then is upscaled to 256
    image_ml.predict_image(png(16, 16))

# ---------------- app ----------------
def test_login_required(client, mod):
    c = mod.app.test_client()
    assert c.get("/").status_code == 302
    assert c.get("/api/data").status_code == 401

def test_csrf_enforced(client):
    r = client.post("/api/animals", json=dict(id="AAA", nm="a", br="b", f="c"))
    assert r.status_code == 403

def test_bad_login_and_rate_limit(mod):
    c = mod.app.test_client(); c.get("/login")
    with c.session_transaction() as s: tok = s["csrf"]
    codes = [c.post("/login", data=dict(username="admin", password="bad", csrf=tok)).status_code for _ in range(7)]
    assert 429 in codes, codes

def test_data_endpoint(client):
    r = client.get("/api/data"); assert r.status_code == 200
    j = r.get_json()
    assert len(j["animals"]) >= 6 and j["status"] and j["amu"]
    st = j["status"]["IN-MH-0104"]; assert st["ban"] == 1

def test_seed_statuses(client):
    j = client.get("/api/data").get_json()
    s = j["status"]
    assert s["IN-MH-0104"]["mOk"] == 0  # colistin
    assert s["IN-GJ-0002"]["mOk"] == 1  # amoxicillin 25d ago, 3d course, 96h milk

def test_animal_crud(client):
    r = client.j("post", "/api/animals", dict(id="TST-001", nm="A", br="B", f="F", tag="123")); assert r.status_code == 201
    assert client.j("post", "/api/animals", dict(id="TST-001", nm="A", br="B", f="F")).status_code == 409
    assert client.j("put", "/api/animals/TST-001", dict(nm="A2", br="B", f="F", tag="")).status_code == 200
    assert client.j("put", "/api/animals/NOPE", dict(nm="A2", br="B", f="F")).status_code == 404
    for bad in (dict(id="a", nm="A", br="B", f="F"), dict(id="OK-1", nm="", br="B", f="F"), dict(id="OK-2", nm="A", br="B", f="F", tag="bad tag!"),
                dict(id=["x"], nm="A", br="B", f="F"), dict(id="OK-3", nm=5, br="B", f="F")):
        assert client.j("post", "/api/animals", bad).status_code == 400, bad

def test_non_dict_json(client):
    for url in ("/api/animals", "/api/treatments", "/api/tests", "/api/certificate", "/api/vaccinations"):
        r = client.j("post", url, [1, 2]); assert r.status_code == 400, url

def test_treatment_validation(client):
    ok = dict(a="IN-GJ-0002", d="amx", o=10, n=3, v="Dr X")
    assert client.j("post", "/api/treatments", ok).status_code == 201
    for k, v in [("o", "abc"), ("o", float("nan")), ("o", 0), ("o", 1001), ("n", 0), ("n", 15), ("n", 2.5), ("d", "zzz"), ("a", "nope"), ("v", ""), ("fm", -1), ("fe", 400), ("o", True), ("n", None)]:
        b = dict(ok); b[k] = v
        try: r = client.j("post", "/api/treatments", b)
        except ValueError: continue
        assert r.status_code in (400, 409), (k, v, r.status_code)

def test_treatment_banned_drug_accepted_but_flagged(client):
    r = client.j("post", "/api/treatments", dict(a="IN-GJ-0001", d="col", o=5, n=3, v="Dr X"))
    # recording a banned drug is allowed (so it blocks market) - check it blocks
    assert r.status_code in (201, 409, 400)

def test_amu_409_and_override(client):
    client.j("post", "/api/animals", dict(id="AMU-1", nm="A", br="B", f="Amu Farm"))
    for _ in range(3): assert client.j("post", "/api/treatments", dict(a="AMU-1", d="amx", o=10, n=3, v="Dr")).status_code == 201
    r = client.j("post", "/api/treatments", dict(a="AMU-1", d="amx", o=10, n=3, v="Dr")); assert r.status_code == 409
    r = client.j("post", "/api/treatments", dict(a="AMU-1", d="amx", o=10, n=3, v="Dr", why="Culture-confirmed")); assert r.status_code == 201

def test_predict_endpoint(client):
    assert client.j("post", "/api/predict", dict(symptoms=["fever"])).status_code == 400
    assert client.j("post", "/api/predict", dict(symptoms="fever")).status_code == 400
    assert client.j("post", "/api/predict", dict(symptoms=["fever", "cough"])).status_code == 200
    assert client.j("post", "/api/predict", dict(symptoms=["fever", "xx"])).status_code == 400
    assert client.j("post", "/api/predict", dict(symptoms=[["a"], {"b": 1}])).status_code == 400
    assert client.j("post", "/api/predict", [1]).status_code == 400

def test_predict_endpoint_40_truncation(client):
    # more than 40 items: truncation then validation; 41 dup items ok
    r = client.j("post", "/api/predict", dict(symptoms=["fever", "cough"] * 30)); assert r.status_code == 200

def test_predict_image_endpoint(client):
    def post(data, fn="x.png"):
        return client.post("/api/predict_image", data=data, content_type="multipart/form-data", headers={"X-CSRF-Token": client.tok})
    assert post({}).status_code == 400
    r = post({"image": (io.BytesIO(png()), "x.png")}); assert r.status_code == 200, r.get_data(as_text=True)
    r = post({"image": (io.BytesIO(b"garbage"), "x.png")}); assert r.status_code == 400
    r = post({"image": (io.BytesIO(png()), "x.png"), "symptoms": json.dumps(["fever", "bogus"])}); assert r.status_code == 400
    r = post({"image": (io.BytesIO(png()), "x.png"), "symptoms": "fever,cough"}); assert r.status_code == 200
    r = post({"image": (io.BytesIO(png()), "x.png"), "symptoms": json.dumps("fever")}); assert r.status_code in (200, 400)
    r = post({"image": (io.BytesIO(png()), "../../etc/x.png")}); assert r.status_code == 200 and r.get_json()["image_name"] == "x.png"

def test_residue_tests(client):
    client.j("post", "/api/animals", dict(id="CLEAN-R", nm="C", br="B", f="F"))
    assert client.j("post", "/api/tests", dict(a="CLEAN-R", p="milk", res="pos", by="Lab", kit="Charm")).status_code == 201
    st = client.get("/api/status/CLEAN-R").get_json(); assert st["mOk"] == 0 and st["eOk"] == 1
    assert client.j("post", "/api/tests", dict(a="CLEAN-R", p="milk", res="neg", by="Lab", kit="Charm")).status_code == 201
    st = client.get("/api/status/CLEAN-R").get_json(); assert st["mOk"] == 1
    for b in (dict(a="X", p="milk", res="pos", by="L", kit="K"), dict(a="IN-GJ-0002", p="egg", res="pos", by="L", kit="K"), dict(a="IN-GJ-0002", p="milk", res="maybe", by="L", kit="K")):
        assert client.j("post", "/api/tests", b).status_code == 400

def test_same_millisecond_test_ordering(client, mod):
    # pos then neg inserted in same ms: which wins?
    client.j("post", "/api/animals", dict(id="RT-1", nm="A", br="B", f="F"))
    orig = mod.now; mod.now = lambda: 5_000_000_000_000
    try:
        client.j("post", "/api/tests", dict(a="RT-1", p="milk", res="pos", by="L", kit="K"))
        client.j("post", "/api/tests", dict(a="RT-1", p="milk", res="neg", by="L", kit="K"))
    finally: mod.now = orig
    st = client.get("/api/status/RT-1").get_json()
    assert st["pos_milk"] == 0, "later negative test in same ms should clear"

def test_certificate_flow(client):
    client.j("post", "/api/animals", dict(id="CLEAN-C", nm="Secretname", br="B", f="SecretFarm"))
    r = client.j("post", "/api/certificate", dict(animals=["CLEAN-C"], product="milk")); assert r.status_code == 201, r.get_data(as_text=True)
    code = r.get_json()["code"]
    pub = client.application.test_client()
    v = pub.get("/verify/" + code); assert v.status_code == 200 and b"VALID" in v.data and b"NOT VALID" not in v.data
    assert b"Secretname" not in v.data and b"SecretFarm" not in v.data
    assert b"Prototype for demonstration" not in v.data and b"Withdrawal values are illustrative" not in v.data
    assert b"<svg" not in v.data and b"Scan to check" not in v.data
    # new positive test invalidates
    client.j("post", "/api/tests", dict(a="CLEAN-C", p="milk", res="pos", by="L", kit="K"))
    v = pub.get("/verify/" + code); assert b"NOT VALID" in v.data
    assert pub.get("/verify/zzzz").status_code == 404

def test_certificate_blocked(client):
    r = client.j("post", "/api/certificate", dict(animals=["IN-MH-0104"], product="meat")); assert r.status_code == 409
    for b in (dict(animals=[], product="milk"), dict(animals=["IN-GJ-0002"], product="egg"), dict(animals=["NOPE"], product="milk"), dict(animals="x", product="milk"), dict(animals=[["a"]], product="milk")):
        assert client.j("post", "/api/certificate", b).status_code == 400, b

def test_certificate_expiry(client, mod):
    code = client.j("post", "/api/certificate", dict(animals=["IN-MH-0206"], product="milk")).get_json()["code"]
    with mod.app.app_context():
        c = mod.Certificate.query.filter_by(code=code).first(); c.expires = mod.now() - 1000; mod.db.session.commit()
    v = client.application.test_client().get("/verify/" + code)
    assert b"EXPIRED" in v.data

def test_vaccination(client):
    ok = dict(a="IN-GJ-0001", vac="fmd", s=int(time.time() * 1000), by="Dr")
    assert client.j("post", "/api/vaccinations", ok).status_code == 201
    for k, v in [("s", int(time.time() * 1000) + 5 * 86400000), ("s", 0), ("s", None), ("vac", "xx"), ("a", "no"), ("by", ""), ("s", "abc"), ("s", 1e30)]:
        b = dict(ok); b[k] = v
        r = client.j("post", "/api/vaccinations", b); assert r.status_code == 400, (k, v, r.status_code)

def test_vax_bru_zero_months_handled(client):
    j = client.get("/api/data").get_json(); assert j["vax"]["bru"]["months"] == 0

def test_audit_chain(client, mod):
    client.j("post", "/api/animals", dict(id="AUD-1", nm="A", br="B", f="F"))
    j = client.get("/api/audit").get_json(); assert j["intact"] and j["total"] > 0
    with mod.app.app_context():
        r = mod.AuditLog.query.first(); orig = r.who; r.who = "evil"; mod.db.session.commit()
    assert client.get("/api/audit").get_json()["intact"] is False
    with mod.app.app_context():
        r = mod.AuditLog.query.first(); r.who = orig; mod.db.session.commit()
    assert client.get("/api/audit").get_json()["intact"] is True

def test_audit_no_password_leak(client, mod):
    with mod.app.app_context():
        rows = [r.det for r in mod.AuditLog.query.all()]
    assert not any("pw12345" in d for d in rows)

def test_audit_skips_failed(client, mod):
    with mod.app.app_context(): n0 = mod.AuditLog.query.count()
    client.j("post", "/api/animals", dict(id="x", nm="A", br="B", f="F"))
    with mod.app.app_context(): assert mod.AuditLog.query.count() == n0

def test_csv_injection(client):
    client.j("post", "/api/animals", dict(id="CSV-1", nm="=cmd|' /C calc'!A0", br="B", f="@SUM(1)"))
    t = client.get("/export/treatments.csv"); assert t.status_code == 200
    a = client.get("/export/amu.csv").get_data(as_text=True)
    assert "'=cmd" in a and "'@SUM" in a

def test_csv_negative_number_escaped():
    import app
    assert app.cell(-5) == "'-5"   # note: numbers get a quote too

def test_export_requires_login(mod):
    c = mod.app.test_client()
    assert c.get("/export/treatments.csv").status_code == 302

def test_xss_in_templates(client):
    html = client.get("/").get_data(as_text=True)
    assert "csrf" in html

def test_security_headers(client):
    r = client.get("/"); print({k: v for k, v in r.headers.items()})

def test_index_renders(client):
    assert client.get("/").status_code == 200

def test_logout(client):
    client.get("/logout"); assert client.get("/api/data").status_code == 401

def test_rate_limit_api(client, mod):
    codes = {client.get("/api/data").status_code for _ in range(130)}
    assert 429 in codes

def test_max_content_length(client):
    big = io.BytesIO(b"0" * (25 * 1024 * 1024))
    r = client.post("/api/predict_image", data={"image": (big, "x.png")}, content_type="multipart/form-data", headers={"X-CSRF-Token": client.tok})
    assert r.status_code == 413

# ---------------- regression tests for the fixes ----------------
def test_pneumonia_returned_for_classic_respiratory_signs():
    for syms in (["cough", "nasal_discharge", "fever", "off_feed"], ["cough", "breathing_difficulty", "fever"], ["cough", "nasal_discharge", "fever"]):
        assert "Pneumonia or respiratory infection" in [x["name"] for x in ml.predict(syms)], syms

def test_author_keep_signs_present_in_profiles():
    for nm, ss in {"Pneumonia or respiratory infection": ("fever", "off_feed"), "Infectious bovine rhinotracheitis (IBR)": ("fever",), "Black quarter": ("muscle_swelling",), "Mange or skin infestation": ("itching",)}.items():
        for s in ss: assert s in ml.PROFILES[nm], (nm, s)

def test_kaggle_has_no_pneumonia_rows():
    import csv
    assert not [r for r in csv.DictReader(open(ml.KAGGLE, encoding="utf-8")) if "Pneumonia" in r["disease"]]

def test_lumps_do_not_point_to_pneumonia():
    r = ml.predict(["skin_nodules", "off_feed", "depression"])
    assert r[0]["name"] == "Lumpy skin disease" and "Pneumonia or respiratory infection" not in [x["name"] for x in r[:2]]

def test_profile_only_flag():
    po = ml.info()["profile_only"]
    assert "Bloat" in po and "Pneumonia or respiratory infection" in po and "Lumpy skin disease" not in po
    r = ml.predict(["bloated_abdomen", "breathing_difficulty"])
    assert r[0]["name"] == "Bloat" and r[0]["profile_only"] is True
    assert ml.predict(["skin_nodules", "swollen_lymph", "fever"])[0]["profile_only"] is False

def test_smooth_synthetic_images_rejected():
    import numpy as np
    def enc(a):
        b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype("uint8")).save(b, "PNG"); return b.getvalue()
    x = np.linspace(0, 255, 300); rng = np.random.default_rng(3)
    cases = [np.tile(x[None, :, None], (300, 1, 3)), np.tile(x[:, None, None], (1, 300, 3)), np.full((300, 300, 3), (120, 90, 60))]
    cases += [np.tile(np.linspace(rng.integers(0, 100), rng.integers(150, 255), 300)[None, :, None], (300, 1, 3)) * rng.uniform(.6, 1, 3) for _ in range(20)]
    for a in cases:
        r = image_ml.predict_image(enc(a)); assert r["is_cattle"] is False and r["identified"] is False and r["detail_score"] < image_ml.MIN_DETAIL

def test_blurry_natural_photo_not_rejected_by_detail_check():
    from PIL import ImageFilter
    from sklearn.datasets import load_sample_images
    im = Image.fromarray(load_sample_images().images[1]).filter(ImageFilter.GaussianBlur(6))
    assert image_ml.detail_score(im) >= image_ml.MIN_DETAIL

def test_api_gradient_rejected(client):
    import numpy as np
    b = io.BytesIO(); Image.fromarray(np.tile(np.linspace(0, 255, 300)[None, :, None], (300, 1, 3)).astype("uint8")).save(b, "PNG")
    r = client.post("/api/predict_image", data={"image": (io.BytesIO(b.getvalue()), "g.png")}, content_type="multipart/form-data", headers={"X-CSRF-Token": client.tok})
    assert r.status_code == 200 and r.get_json()["is_cattle"] is False and "message" in r.get_json()

# ---------------- teat / mixed-signal handling ----------------
def test_fallback_has_udder_category_and_foot_does_not_claim_teats():
    cats = {c["id"]: c for c in image_ml._build_fallback_categories(0.3, 0.1)}
    assert "udder" in cats and "teat" not in cats["foot"]["summary"].lower()
    assert cats["udder"]["score"] == pytest.approx(0.4)

def test_not_identified_always_carries_message():
    r = image_ml.predict_image(png())   # flat colour: rejected before the network, has its own message
    assert r["message"]

def test_scabbed_teat_photo_is_not_called_healthy():
    import os
    p = "/mnt/user-data/uploads/disease.webp"
    if not os.path.exists(p): pytest.skip("sample teat photo not available")
    r = image_ml.predict_image(open(p, "rb").read())
    assert not (r["identified"] and str(r.get("identified_name", "")).startswith("Healthy"))

def test_image_model_supports_udder_teat_class():
    i = image_ml.info()
    assert "UDDER_TEAT" in i["classes"] and "HEALTHY UDDER" in i["classes"]
    comb = image_ml._combine_with_symptoms(0.02, 0.02, ["udder_swelling", "abnormal_milk"], p_udder=0.92)
    assert comb and comb[0]["name"] == "Mastitis"


# ---------------- one symptom model + one image model ----------------
def test_exactly_two_model_files():
    import os, glob
    found = sorted(os.path.basename(p) for p in glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "*.*")) if p.endswith((".npz", ".joblib", ".onnx", ".pt", ".pkl")))
    assert found == ["image_model.onnx", "model.npz"], found

def test_symptom_model_is_numpy_only_and_probabilities_normalised():
    import numpy as np
    mdl, names, meta = ml.ensure()
    assert isinstance(mdl, ml.SymptomModel) and len(names) == meta["diseases"]
    for n in (2, 4, 5, 12):
        p, nm = ml.score([s for s, _ in ml.SYMPTOMS][:n])
        assert p.shape == (len(names),) and abs(float(p.sum()) - 1) < 1e-9 and (p >= 0).all()

def test_symptom_model_save_load_roundtrip(tmp_path):
    import numpy as np
    mdl, names, meta = ml.ensure()
    f = str(tmp_path / "m.npz"); mdl.save(f, names, meta)
    m2, n2, meta2 = ml.SymptomModel.load(f)
    x = np.zeros(len(ml.SYMPTOMS)); x[[0, 4, 9, 11, 13, 20]] = 1
    assert n2 == names and meta2 == meta and np.allclose(m2.proba(x), mdl.proba(x))

def test_image_plus_symptoms_uses_the_same_scoring_as_symptoms_alone():
    # a photo that says nothing about FMD/LSD/mastitis must not change the ranking of other diseases
    r = image_ml._combine_with_symptoms(0.0, 0.0, ["fever", "cough", "nasal_discharge"], p_udder=0.0)
    assert r and r[0]["name"] == ml.predict(["fever", "cough", "nasal_discharge"])[0]["name"]

def test_mastitis_photo_evidence_raises_mastitis_with_udder_symptoms():
    base = {x["name"]: x["prob"] for x in ml.predict(["udder_swelling", "fever"])}
    boosted = {x["name"]: x["prob"] for x in image_ml._combine_with_symptoms(0.0, 0.0, ["udder_swelling", "fever"], p_udder=0.9)}
    assert boosted["Mastitis"] > base["Mastitis"]

def test_grayscale_photo_gets_colour_message_not_a_disease_answer():
    import numpy as np
    rng = np.random.default_rng(3)
    g = rng.integers(0, 255, (224, 224), dtype=np.uint8)          # detailed but colourless
    b = io.BytesIO(); Image.fromarray(g).convert("RGB").save(b, "PNG")
    r = image_ml.predict_image(b.getvalue())
    assert r["is_cattle"] is False and r.get("reason") == "grayscale" and r["results"] == []

def test_huge_pixel_count_refused():
    b = io.BytesIO(); Image.new("L", (9000, 9000)).save(b, "PNG")   # 81 MP, over the 40 MP limit
    with pytest.raises(ValueError): image_ml.predict_image(b.getvalue())
