import threading, time

def test_audit_chain_under_concurrency(client, mod):
    N, W = 8, 6
    res = []
    def worker(w):
        c = mod.app.test_client()
        with c.session_transaction() as s: s["u"] = "admin"; s["csrf"] = "t"
        for i in range(N):
            r = c.post("/api/vaccinations", json=dict(a="IN-GJ-0001", vac="hs", s=int(time.time()*1000), by="W%d" % w), headers={"X-CSRF-Token": "t"})
            res.append(r.status_code)
    ts = [threading.Thread(target=worker, args=(w,)) for w in range(W)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert res.count(201) == N * W, {c: res.count(c) for c in set(res)}
    j = client.get("/api/audit").get_json()
    assert j["intact"], "audit chain broken after concurrent writes"
