import os, re, time, secrets, hashlib, json, csv, io, math, sys, threading
from collections import defaultdict, deque
from functools import wraps
from flask import Flask, request, session, redirect, jsonify, render_template, Response
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.middleware.proxy_fix import ProxyFix
import compliance, ml, image_ml
try:
    import segno
except ImportError:
    segno = None

PROD = os.getenv("VETGUARD_ENV") == "production" or bool(os.getenv("DYNO"))   # DYNO is set on Heroku
def secret_key():
    """SECRET_KEY from the environment. Without it: refuse in production, otherwise create a random key once and keep it in instance/,
    so sessions cannot be forged with a well-known default and survive restarts and several workers."""
    k = os.getenv("SECRET_KEY")
    if k: return k
    if PROD: sys.exit("SECRET_KEY must be set in production (e.g. python -c \"import secrets; print(secrets.token_hex(32))\")")
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instance"); f = os.path.join(d, "secret_key")
    try:
        if os.path.exists(f): return open(f).read().strip()
        os.makedirs(d, exist_ok=True); k = secrets.token_hex(32); open(f, "w").write(k); return k
    except OSError: return secrets.token_hex(32)

app = Flask(__name__)
PROXIES = int(os.getenv("VETGUARD_PROXIES", "1" if os.getenv("DYNO") else "0"))   # number of reverse proxies in front (Heroku: 1)
if PROXIES: app.wsgi_app = ProxyFix(app.wsgi_app, x_for=PROXIES, x_proto=PROXIES, x_host=PROXIES)   # real client IP for the rate limits
app.config.update(SECRET_KEY=secret_key(), SESSION_COOKIE_SECURE=PROD, MAX_CONTENT_LENGTH=24 * 1024 * 1024,
                  SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True,
                  SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", "sqlite:///vetguard.db").replace("postgres://", "postgresql://", 1))
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True); username = db.Column(db.String(60), unique=True); pw = db.Column(db.String(255))
class Animal(db.Model):
    id = db.Column(db.String(20), primary_key=True); nm = db.Column(db.String(60)); br = db.Column(db.String(60)); f = db.Column(db.String(100)); tag = db.Column(db.String(20))
class Treatment(db.Model):
    id = db.Column(db.Integer, primary_key=True); a = db.Column(db.String(20), db.ForeignKey("animal.id"))
    d = db.Column(db.String(10)); o = db.Column(db.Float); n = db.Column(db.Integer); v = db.Column(db.String(80))
    s = db.Column(db.BigInteger); bio = db.Column(db.Boolean, default=False); fm = db.Column(db.Float, default=0); fe = db.Column(db.Float, default=0); why = db.Column(db.String(200))
    def j(self): return dict(a=self.a, d=self.d, o=self.o, n=self.n, v=self.v, s=self.s, bio=int(bool(self.bio)), fm=self.fm or 0, fe=self.fe or 0, why=self.why or "")

class ResidueTest(db.Model):
    id = db.Column(db.Integer, primary_key=True); a = db.Column(db.String(20), db.ForeignKey("animal.id")); p = db.Column(db.String(5))
    kit = db.Column(db.String(60)); res = db.Column(db.String(3)); s = db.Column(db.BigInteger); who = db.Column(db.String(80)); note = db.Column(db.String(200))
    def j(self): return dict(id=self.id, a=self.a, p=self.p, kit=self.kit, res=self.res, s=self.s, who=self.who, note=self.note or "")
class Certificate(db.Model):
    id = db.Column(db.Integer, primary_key=True); code = db.Column(db.String(20), unique=True); product = db.Column(db.String(5))
    ids = db.Column(db.Text); issued = db.Column(db.BigInteger); expires = db.Column(db.BigInteger); who = db.Column(db.String(60))

class Vaccination(db.Model):
    id = db.Column(db.Integer, primary_key=True); a = db.Column(db.String(20), db.ForeignKey("animal.id")); vac = db.Column(db.String(10))
    s = db.Column(db.BigInteger); who = db.Column(db.String(80))
    def j(self): return dict(a=self.a, vac=self.vac, s=self.s, who=self.who)
class AuditLog(db.Model):
    id = db.Column(db.Integer, primary_key=True); s = db.Column(db.BigInteger); who = db.Column(db.String(60)); act = db.Column(db.String(120))
    det = db.Column(db.String(300)); prev = db.Column(db.String(64)); h = db.Column(db.String(64))
    __table_args__ = (db.Index("ix_audit_prev", "prev", unique=True),)   # two rows can never claim the same predecessor, so the chain cannot fork
class RateHit(db.Model):
    id = db.Column(db.Integer, primary_key=True); k = db.Column(db.String(120), index=True); t = db.Column(db.Float, index=True)

now = lambda: int(time.time() * 1000)

def digest(prev, s, who, act, det): return hashlib.sha256("|".join([prev, str(s), who, act, det]).encode()).hexdigest()
_audit_lock = threading.Lock()
def log(act, det=""):
    """Append a hash-chained audit record: each row's hash covers the previous row's hash.
    The lock serialises threads of this process; the unique index on `prev` catches other processes, and the write is retried."""
    act, det, who = act[:120], det[:300], session.get("u", "-")
    with _audit_lock:
        for _ in range(10):
            last = AuditLog.query.order_by(AuditLog.id.desc()).first()
            prev, s = (last.h if last else "0"), now()
            db.session.add(AuditLog(s=s, who=who, act=act, det=det, prev=prev, h=digest(prev, s, who, act, det)))
            try: db.session.commit(); return
            except IntegrityError: db.session.rollback()
        raise RuntimeError("Could not append to the audit log")
tok = lambda: session.setdefault("csrf", secrets.token_hex(16))
_hit_lock = threading.Lock()
def limited(key, n, sec):
    """DB-backed sliding-window rate limiter shared across workers and servers."""
    t0 = time.time()
    cutoff = t0 - sec
    with _hit_lock:
        try:
            RateHit.query.filter(RateHit.t < cutoff).delete(synchronize_session=False)
            cnt = RateHit.query.filter(RateHit.k == key[:120], RateHit.t >= cutoff).count()
            if cnt >= n:
                db.session.commit()
                return True
            db.session.add(RateHit(k=key[:120], t=t0))
            db.session.commit()
            return False
        except Exception:
            db.session.rollback()
            return False

@app.before_request
def guard():
    ip = request.remote_addr or "?"
    if request.path.startswith(("/api", "/verify")) and limited("api:" + ip, 120, 60):
        return jsonify(error="Too many requests. Please slow down."), 429
    if request.method in ("POST", "PUT", "DELETE"):
        sent = (request.headers.get("X-CSRF-Token") or request.form.get("csrf") or "").encode()
        if not session.get("csrf") or not secrets.compare_digest(sent, session["csrf"].encode()):
            if request.path == "/login": return render_template("login.html", err="Session expired. Please try again.", csrf=tok()), 403
            return jsonify(error="Invalid or missing CSRF token. Reload the page."), 403

@app.after_request
def audit(resp):
    if request.method in ("POST", "PUT", "DELETE") and request.path.startswith("/api") and resp.status_code < 400 and "u" in session:
        det = {"image": (request.files["image"].filename or "upload")[:80]} if "image" in request.files else (request.get_json(silent=True) or {})
        log(request.method + " " + request.path, json.dumps(det, ensure_ascii=False))
    return resp

def auth(fn):
    @wraps(fn)
    def w(*a, **k):
        if "u" not in session:
            return (jsonify(error="Login required"), 401) if request.path.startswith("/api") else redirect("/login")
        return fn(*a, **k)
    return w

@app.route("/login", methods=["GET", "POST"])
def login():
    err = None
    if request.method == "POST":
        if limited("login:" + (request.remote_addr or "?"), 5, 60):
            return render_template("login.html", err="Too many attempts. Wait a minute and try again.", csrf=tok()), 429
        u = User.query.filter_by(username=request.form.get("username", "").strip()).first()
        if u and check_password_hash(u.pw, request.form.get("password", "")):
            session.clear(); session["u"] = u.username; tok(); log("login"); return redirect("/")
        err = "Wrong username or password."; log("login failed", request.form.get("username", "")[:60])
    return render_template("login.html", err=err, csrf=tok())

@app.get("/logout")
def logout(): session.clear(); return redirect("/login")

@app.get("/")
@auth
def index(): return render_template("index.html", csrf=tok())

@app.get("/api/data")
@auth
def data():
    ts, t0, an = [t.j() for t in Treatment.query.all()], now(), Animal.query.order_by(Animal.id).all()
    tl = [x.j() for x in ResidueTest.query.all()]
    return jsonify(animals=[dict(id=a.id, nm=a.nm, br=a.br, f=a.f, tag=a.tag or "") for a in an], treatments=ts,
                   drugs=compliance.public(), sym=ml.SYMPTOMS, vax=compliance.VAX, vacc=[v.j() for v in Vaccination.query.all()], tests=tl, model=ml.info(), image_model=image_ml.info(), amu=dict(f=compliance.amu_farms(ts, [(a.id, a.f) for a in an], t0), a={a.id: compliance.amu_animal([t for t in ts if t["a"] == a.id], t0) for a in an}, lim=compliance.LIM), status={a.id: compliance.calc([t for t in ts if t["a"] == a.id], t0, [x for x in tl if x["a"] == a.id]) for a in an})

ID = re.compile(r"^[A-Za-z0-9-]{3,20}$")
def sv(x): return x.strip() if isinstance(x, str) else ""   # JSON can send lists/objects/numbers: never treat them as text or dict keys
def num(x, default=None):
    """Finite float or None. Rejects NaN, Infinity, booleans and non-numbers."""
    if x is None or x == "": return default
    if isinstance(x, bool): return None
    try: v = float(x)
    except (ValueError, TypeError, OverflowError): return None
    return v if math.isfinite(v) else None
def tagv(b):
    t = sv(b.get("tag"))
    return t if re.fullmatch(r"[0-9A-Za-z-]{0,20}", t) else None
def fields(b):
    v = [sv(b.get(k)) for k in ("nm", "br", "f")]
    return (v[0][:60], v[1][:60], v[2][:100]) if all(v) else None

@app.post("/api/animals")
@auth
def add_animal():
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    i = sv(b.get("id")); c = fields(b)
    if not ID.match(i) or not c: return jsonify(error="Tag must be 3-20 letters, digits or hyphens, and name, breed and farm are required"), 400
    tg = tagv(b)
    if tg is None: return jsonify(error="National ID may contain letters, digits and hyphens only (max 20)"), 400
    if db.session.get(Animal, i): return jsonify(error="That tag already exists"), 409
    db.session.add(Animal(id=i, nm=c[0], br=c[1], f=c[2], tag=tg)); db.session.commit(); return jsonify(ok=True), 201

@app.put("/api/animals/<aid>")
@auth
def edit_animal(aid):
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    a, c = db.session.get(Animal, aid), fields(b)
    if not a: return jsonify(error="Animal not found"), 404
    if not c: return jsonify(error="Name, breed and farm are required"), 400
    tg = tagv(b)
    if tg is None: return jsonify(error="National ID may contain letters, digits and hyphens only (max 20)"), 400
    a.nm, a.br, a.f, a.tag = c + (tg,); db.session.commit(); return jsonify(ok=True)

@app.post("/api/treatments")
@auth
def add_treatment():
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    o, fm, fe, n = num(b.get("o")), num(b.get("fm"), 0.0), num(b.get("fe"), 0.0), num(b.get("n"))
    if o is None or n is None or fm is None or fe is None or n != int(n): return jsonify(error="Dose and course length are required and must be numbers"), 400
    n, d, a, v = int(n), sv(b.get("d")), sv(b.get("a")), sv(b.get("v"))
    if d not in compliance.DRUGS or not db.session.get(Animal, a) or not 0 < o <= 1000 or not 1 <= n <= 14 \
       or not 0 <= fm <= 8760 or not 0 <= fe <= 365 or not v:
        return jsonify(error="Check animal, drug, dose, course length, intervals and veterinarian"), 400
    why = sv(b.get("why"))[:200]
    st = compliance.amu_animal([x.j() for x in Treatment.query.filter_by(a=a)] + [dict(d=d, n=n, s=now())], now())
    if st["status"] == "over" and not why:
        return jsonify(error="AMU limit exceeded: " + "; ".join(st["reasons"]) + ". Add a justification to save anyway."), 409
    t = Treatment(a=a, d=d, o=o, n=n, v=v[:80], s=now(), fm=fm, fe=fe, why=why, bio=False)
    db.session.add(t); db.session.commit(); return jsonify(t.j()), 201

@app.get("/api/status/<aid>")
@auth
def status(aid): return jsonify(live(aid))

@app.post("/api/predict")
@auth
def predict():
    body = request.get_json(silent=True)
    ids = body.get("symptoms") if isinstance(body, dict) else None
    if not isinstance(ids, list) or len(set(map(str, ids))) < 2: return jsonify(error="Select at least two symptoms for a more reliable result"), 400
    try: return jsonify(results=ml.predict([str(i) for i in ids[:40]]))
    except ValueError as e: return jsonify(error=str(e)), 400

@app.post("/api/predict_image")
@auth
def predict_image():
    f = request.files.get("image")
    if not f or not f.filename:
        return jsonify(error="Choose or capture a cattle photo first"), 400
    raw = f.read()
    if len(raw) > 20 * 1024 * 1024:
        return jsonify(error="Image must be under 20 MB"), 400
    sym_raw = request.form.get("symptoms", "").strip()
    symptoms = []
    if sym_raw:
        try:
            parsed = json.loads(sym_raw)
            if isinstance(parsed, list):
                symptoms = [str(x) for x in parsed[:40]]
        except ValueError:
            symptoms = [s.strip() for s in sym_raw.split(",") if s.strip()][:40]
    unknown = [s for s in symptoms if s not in ml.IDX]
    if unknown: return jsonify(error="Unknown symptom: " + ", ".join(u[:40] for u in unknown[:3])), 400
    try:
        res = image_ml.predict_image(raw, symptoms=symptoms or None)
        res["image_name"] = os.path.basename(f.filename)[:80]
        return jsonify(res)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RuntimeError as e:
        return jsonify(error=str(e)), 503

def live(aid):
    return compliance.calc([t.j() for t in Treatment.query.filter_by(a=aid)], now(), [x.j() for x in ResidueTest.query.filter_by(a=aid)])

@app.post("/api/tests")
@auth
def add_test():
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    a, p, res, by, kit = sv(b.get("a")), sv(b.get("p")), sv(b.get("res")), sv(b.get("by")), sv(b.get("kit"))
    if not db.session.get(Animal, a) or p not in ("milk", "meat") or res not in ("neg", "pos") or not by or not kit:
        return jsonify(error="Check animal, sample, method, result and tester"), 400
    x = ResidueTest(a=a, p=p, kit=kit[:60], res=res, s=now(), who=by[:80], note=sv(b.get("note"))[:200])
    db.session.add(x); db.session.commit(); return jsonify(x.j()), 201

CERT_HOURS = {"milk": 24, "meat": 72}  # demo validity periods

@app.post("/api/certificate")
@auth
def make_cert():
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    ids, prod = b.get("animals"), sv(b.get("product"))
    if prod not in CERT_HOURS or not isinstance(ids, list) or not 0 < len(ids) <= 200: return jsonify(error="Choose animals and a product"), 400
    ids = list(dict.fromkeys(str(i) for i in ids)); key = "mOk" if prod == "milk" else "eOk"
    for i in ids:
        a = db.session.get(Animal, i)
        if not a: return jsonify(error="Unknown animal " + i), 400
        if not live(i)[key]: return jsonify(error="%s is not cleared for %s, so no certificate can be issued" % (a.nm, prod)), 409
    c = Certificate(code=secrets.token_urlsafe(6), product=prod, ids=",".join(ids), issued=now(), expires=now() + CERT_HOURS[prod] * 3600000, who=session["u"])
    db.session.add(c); db.session.commit(); return jsonify(code=c.code), 201

def qr_svg(u): return segno.make(u, error="m").svg_inline(scale=4, dark="#0c2b2e", border=2) if segno else ""

@app.get("/verify/<code>")
def verify(code):
    c = Certificate.query.filter_by(code=code).first()
    if not c: return render_template("verify.html", c=None), 404
    key, rows = ("mOk" if c.product == "milk" else "eOk"), []
    for i in c.ids.split(","):
        rows.append(dict(id=i, ok=bool(live(i)[key])))   # public page: tag and status only, no animal name or farm
    fmt = lambda ms: time.strftime("%d %b %Y, %H:%M", time.localtime(ms / 1000))
    return render_template("verify.html", c=c, rows=rows, expired=now() > c.expires, valid=all(x["ok"] for x in rows) and now() <= c.expires,
                           issued=fmt(c.issued), until=fmt(c.expires), qr=qr_svg(request.host_url.rstrip("/") + "/verify/" + code))

@app.post("/api/vaccinations")
@auth
def add_vax():
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict): return jsonify(error="Invalid request"), 400
    s = num(b.get("s")); a, vac, by = sv(b.get("a")), sv(b.get("vac")), sv(b.get("by"))
    if s is None: return jsonify(error="Date required"), 400
    s = int(s)
    if not db.session.get(Animal, a) or vac not in compliance.VAX or not by or not now() - 3650 * 86400000 <= s <= now() + 86400000:
        return jsonify(error="Check animal, vaccine, date (not in the future) and who gave it"), 400
    v = Vaccination(a=a, vac=vac, s=s, who=by[:80]); db.session.add(v); db.session.commit(); return jsonify(v.j()), 201

@app.get("/api/audit")
@auth
def audit_log():
    rows, prev, ok = AuditLog.query.order_by(AuditLog.id).all(), "0", True
    for r in rows:
        if r.prev != prev or digest(r.prev, r.s, r.who, r.act, r.det) != r.h: ok = False
        prev = r.h
    return jsonify(intact=ok, total=len(rows), rows=[dict(s=r.s, who=r.who, act=r.act, det=r.det) for r in rows[::-1][:200]])

def cell(v):
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@") else v  # blocks spreadsheet formula injection

def csv_resp(name, rows):
    b = io.StringIO(); w = csv.writer(b)
    for r in rows: w.writerow([cell(c) for c in r])
    return Response(b.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=" + name})

@app.get("/export/treatments.csv")
@auth
def export_treatments():
    an, fmt = {a.id: a for a in Animal.query.all()}, lambda ms: time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))
    rows = [["date", "tag", "animal", "farm", "drug", "dose_mg_per_kg", "course_days", "veterinarian", "amu_limit_justification"]]
    for t in Treatment.query.order_by(Treatment.s).all():
        a = an.get(t.a); rows.append([fmt(t.s), t.a, a.nm if a else "", a.f if a else "", compliance.DRUGS[t.d]["n"], t.o, t.n, t.v, t.why or ""])
    return csv_resp("treatments.csv", rows)

@app.get("/export/amu.csv")
@auth
def export_amu():
    ts, t0 = [t.j() for t in Treatment.query.all()], now()
    rows = [["farm", "tag", "animal", "courses_in_window", "treatment_days", "status", "reasons"]]
    for a in Animal.query.order_by(Animal.f, Animal.id).all():
        x = compliance.amu_animal([t for t in ts if t["a"] == a.id], t0); rows.append([a.f, a.id, a.nm, x["courses"], x["days"], x["status"], "; ".join(x["reasons"])])
    return csv_resp("amu_report.csv", rows)

def seed():
    db.create_all()
    cols = [c["name"] for c in inspect(db.engine).get_columns("treatment")]
    for c, typ in (("fm", "FLOAT DEFAULT 0"), ("fe", "FLOAT DEFAULT 0"), ("why", "VARCHAR(200)")):
        if c not in cols: db.session.execute(text("ALTER TABLE treatment ADD COLUMN %s %s" % (c, typ)))
    if "tag" not in [c["name"] for c in inspect(db.engine).get_columns("animal")]: db.session.execute(text("ALTER TABLE animal ADD COLUMN tag VARCHAR(20)"))
    if "ix_audit_prev" not in [i["name"] for i in inspect(db.engine).get_indexes("audit_log")]:
        try: db.session.execute(text("CREATE UNIQUE INDEX ix_audit_prev ON audit_log (prev)")); db.session.commit()
        except Exception: db.session.rollback(); print("WARNING: could not add the unique index on audit_log.prev (existing duplicate rows?)")
    if not User.query.first():
        pw = os.getenv("ADMIN_PASSWORD")
        if not pw:
            if PROD: sys.exit("ADMIN_PASSWORD must be set in production before the first start")
            pw = "vetguard123"; print("WARNING: using the default admin password (vetguard123). Set ADMIN_PASSWORD before real use.")
        db.session.add(User(username="admin", pw=generate_password_hash(pw)))
    if not Animal.query.first():
        for r in [("IN-GJ-0001","Lakshmi","Gir","Patil Dairy, Pune"),("IN-GJ-0002","Ganga","Sahiwal","Patil Dairy, Pune"),("IN-MH-0103","Kali","Murrah buffalo","Shinde Farm, Satara"),("IN-MH-0104","Gauri","HF crossbred","Shinde Farm, Satara"),("IN-MH-0205","Radha","Jaffarabadi buffalo","Jadhav Farm, Nashik"),("IN-MH-0206","Nandini","Murrah buffalo","Jadhav Farm, Nashik")]:
            db.session.add(Animal(id=r[0], nm=r[1], br=r[2], f=r[3]))
        for a, d, o, ds, v in [("IN-GJ-0001","oxy",10,2,"Dr. Kulkarni"),("IN-MH-0103","enr",5,8,"Dr. Deshmukh"),("IN-MH-0104","col",5,40,"Unknown"),("IN-MH-0205","pen",15,7,"Dr. Kulkarni"),("IN-GJ-0002","amx",10,25,"Dr. Pawar")]:
            db.session.add(Treatment(a=a, d=d, o=o, n=3, v=v, s=now() - int(ds * 86400000), bio=True, fm=0, fe=0))
    if not Vaccination.query.first() and db.session.get(Animal, "IN-GJ-0001") and db.session.get(Animal, "IN-GJ-0002"):
        db.session.add(Vaccination(a="IN-GJ-0001", vac="fmd", s=now() - 200 * 86400000, who="Dr. Pawar"))
        db.session.add(Vaccination(a="IN-GJ-0002", vac="hs", s=now() - 100 * 86400000, who="Dr. Pawar"))
    db.session.commit()

with app.app_context(): seed(); ml.ensure()
if __name__ == "__main__": app.run(debug=os.getenv("FLASK_DEBUG") == "1")
