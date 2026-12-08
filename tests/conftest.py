import os, sys, tempfile, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_d = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_d, "t.db")
os.environ["SECRET_KEY"] = "test"
os.environ["ADMIN_PASSWORD"] = "pw12345"
import app as A

@pytest.fixture()
def mod(): return A

@pytest.fixture()
def client():
    with A.app.app_context(): A.RateHit.query.delete(); A.db.session.commit()
    c = A.app.test_client()
    r = c.get("/login")
    with c.session_transaction() as s: tok = s["csrf"]
    r = c.post("/login", data=dict(username="admin", password="pw12345", csrf=tok))
    assert r.status_code == 302
    with c.session_transaction() as s: c.tok = s["csrf"]
    c.j = lambda m, url, body=None, **k: getattr(c, m)(url, json=body, headers={"X-CSRF-Token": c.tok}, **k)
    return c
