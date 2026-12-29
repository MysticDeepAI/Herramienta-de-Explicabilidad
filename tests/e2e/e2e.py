"""Pruebas de extremo a extremo contra una API levantada. Ver README.md."""
import json, sys, time, uuid, urllib.request, urllib.error, os
from concurrent.futures import ThreadPoolExecutor
import csv
BASE = os.environ.get("BASE", "http://localhost:8000")
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get("DATA", HERE + "/data")
ENV = {"APP_USER": os.environ.get("APP_USER") or "piloto", "APP_PASSWORD": os.environ["APP_PASSWORD"]}
RESULTS = []; TOKEN = ""

def check(name, cond, detail=""):
    RESULTS.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {str(detail)[:300]}"))

def call(method, path, body=None, files=None, token=None, headers=None, raw=False):
    h = dict(headers or {}); data = None
    t = TOKEN if token is None else token
    if t: h["Authorization"] = "Bearer " + t
    if files:
        b = uuid.uuid4().hex; data = b""
        for name, content in files:
            data += f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + content + b"\r\n"
        data += f"--{b}--\r\n".encode(); h["Content-Type"] = "multipart/form-data; boundary=" + b
    elif body is not None:
        data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + path, data=data, headers=h, method=method), timeout=600) as r:
            c = r.read(); return r.status, c if raw else json.loads(c)
    except urllib.error.HTTPError as e:
        c = e.read()
        try: return e.code, json.loads(c)
        except Exception: return e.code, c

def auth_tests():
    global TOKEN
    check("sin token -> 401", call("POST", "/api/processing/start")[0] == 401)
    check("token falso -> 401", call("POST", "/api/processing/start", token="9999999999.abc=")[0] == 401)
    check("token no ASCII -> 401, sin 500", call("GET", "/api/auth/check", token="9999999999.\xf1")[0] == 401)
    ip = {"X-Forwarded-For": "10.9." + str(int(time.time()) % 250) + ".9"}
    codes = [call("POST", "/api/auth/login", {"username": "piloto", "password": "mala"}, headers=ip)[0] for _ in range(6)]
    check("5 fallos 401 y luego 429", codes == [401]*5 + [429], codes)
    s, r = call("POST", "/api/auth/login", {"username": ENV["APP_USER"], "password": ENV["APP_PASSWORD"]})
    check("login correcto", s == 200 and r.get("token"), s); TOKEN = r.get("token", "")
    check("check con token", call("GET", "/api/auth/check")[0] == 200)
    check("feedback ajeno no legible", call("GET", "/api/feedback")[0] == 403)

def start(name, labels=None, kb=None):
    job = call("POST", "/api/processing/start")[1]["jobId"]
    for kind, f in (("dataset", f"{name}.csv"), ("model", f"{name}.pkl")):
        s, r = call("POST", f"/api/upload/{kind}?jobId={job}", files=[(f, open(f"{DATA}/{f}", "rb").read())])
        assert s == 200, (kind, r)
    t = time.time(); s, conv = call("POST", f"/api/job/{job}/convert")
    check(f"{name}: conversión a ONNX ({time.time()-t:.0f}s)", s == 200, conv)
    if s != 200: raise RuntimeError("conversión")
    if conv["task"] == "regression":
        call("POST", f"/api/job/{job}/labels", {"targetName": "Puntaje", "unit": "pts"})
    else:
        call("POST", f"/api/job/{job}/labels", {"labelMap": {c: f"Clase-{c}" for c in conv["classes_detected"]}})
    return job, conv

def rows(name):
    out = []
    for r in csv.DictReader(open(f"{DATA}/{name}.csv")):
        r.pop("objetivo")
        out.append({k: (v if k == "zona" else float(v)) for k, v in r.items()})
    return out

def explain(job, inst, profile="data-scientist", **kw):
    return call("POST", "/api/explain", {"jobId": job, "instance": inst, "profile": profile, **kw})

def weights(tech, key, field, feats):
    out = {}
    for x in tech[key]:
        hit = [f for f in feats if f in x["feature"]]
        if hit: out[hit[0]] = x[field]
    return out

def model_tests(name, expect_task, n_classes=None):
    job, conv = start(name)
    check(f"{name}: tarea detectada = {expect_task}", conv["task"] == expect_task, conv)
    if n_classes: check(f"{name}: {n_classes} clases", conv["n_classes"] == n_classes, conv)
    feats = list(rows(name)[0])
    strong = {"fuerte": 9.5, "medio": 0.5, "debil": 5.0, "ruido": 5.0}
    inst = {k: strong.get(k, "norte") for k in feats}
    t = time.time(); s, r = explain(job, inst, evaluate_metrics=True); dt = time.time() - t
    check(f"{name}: explain ({dt:.0f}s)", s == 200, r)
    if s != 200: return
    tech = r["technical"]
    print("     pred:", r["label"], "| SHAP", {x['feature']: round(x['contribution'],3) for x in tech['shap']})
    print("     LIME", {x['feature']: round(x['weight'],3) for x in tech['lime']}, "| Anchors", tech["anchors"])
    print("     métricas:", {m['name']: m['value'] for m in tech['metrics']})
    check(f"{name}: SHAP y LIME presentes", tech["shap"] and tech["lime"], tech)
    check(f"{name}: narrativa no vacía", len(r["natural"]) > 30, r["natural"])
    check(f"{name}: métricas de calidad presentes", any(m["name"] == "Infidelity" for m in tech["metrics"]), tech["metrics"])
    if expect_task == "regression":
        check(f"{name}: sin Anchors en regresión", tech["anchors"] == [])
        total = r["base_value"] + sum(x["contribution"] for x in tech["shap"])
        check(f"{name}: SHAP suma la predicción", abs(total - r["predicted_value"]) < 0.05, (total, r["predicted_value"]))
        truth = 3*9.5 - 1.5*0.5 + 0.5*5 + 10
        tol = 0.05 if name == "reg_lineal" else 6
        check(f"{name}: predicción ≈ valor real {truth:.2f}", abs(r["predicted_value"] - truth) < tol, r["predicted_value"])
    else:
        check(f"{name}: etiqueta legible", r["label"].startswith("Clase-"), r["label"])
        check(f"{name}: hay regla Anchor", len(tech["anchors"]) >= 1, tech["anchors"])
        conf = float(next(m["value"] for m in tech["metrics"] if m["name"] == "Confianza").rstrip("%")) / 100
        base = conf - sum(x["contribution"] for x in tech["shap"])
        check(f"{name}: SHAP = puntos de probabilidad coherentes (base {base:.2f})", tech["shap"] and -0.01 <= base <= 1.01, (conf, tech["shap"]))
    for key, field in (("shap", "contribution"), ("lime", "weight")):
        w = weights(tech, key, field, feats)
        if name == "bin_categorica":
            top = sorted(w, key=lambda k: -abs(w[k]))
            check(f"{name}: {key.upper()} incluye zona y fuerte", {"zona", "fuerte"} <= set(top[:2]), w); continue
        check(f"{name}: {key.upper()} 'fuerte' es el mayor y positivo", max(w, key=lambda k: abs(w[k])) == "fuerte" and w["fuerte"] > 0, w)
        check(f"{name}: {key.upper()} 'ruido' casi nulo", abs(w.get("ruido", 0)) < 0.15*abs(w.get("fuerte", 1)), w)
        if key == "shap" and expect_task == "regression":
            check(f"{name}: SHAP 'medio' positivo al estar bajo", w["medio"] > 0, w)
    # repetibilidad con caché y perfiles
    s2, r2 = explain(job, inst, "non-expert")
    check(f"{name}: misma instancia -> mismos números entre perfiles", s2 == 200 and r2["technical"]["shap"] == tech["shap"])
    s3, r3 = explain(job, inst, "domain-expert")
    check(f"{name}: perfil experto responde", s3 == 200 and r3["natural"])
    # recálculo tras otra instancia (estabilidad entre ejecuciones)
    other = dict(inst, fuerte=0.5); s4, r4 = explain(job, other)
    check(f"{name}: cambiar 'fuerte' cambia la predicción", s4 == 200 and r4["prediction"] != r["prediction"], (r.get("prediction"), r4.get("prediction")))
    s5, r5 = explain(job, inst)
    a, b = weights(tech, "shap", "contribution", feats), weights(r5["technical"], "shap", "contribution", feats)
    drift = max(abs(a[k]-b[k]) for k in a) / (max(abs(v) for v in a.values()) or 1)
    check(f"{name}: SHAP estable al recalcular (desvío {drift:.1%})", drift < 0.15, (a, b))
    return job

def cache_metrics_test():
    job, _ = start("reg_lineal"); inst = rows("reg_lineal")[0]
    explain(job, inst)
    s, r = explain(job, inst, evaluate_metrics=True)
    check("métricas pedidas después de una explicación cacheada", any(m["name"] == "Infidelity" for m in r["technical"]["metrics"]), r["technical"]["metrics"])

def wide_test():
    job, _ = start("ancho"); inst = {f"v{i}": 5.0 for i in range(25)}; inst.update(v0=9.5, v1=0.5)
    t = time.time(); s, r = explain(job, inst); dt = time.time() - t
    check(f"25 variables: explain en {dt:.0f}s (<120s)", s == 200 and dt < 120, r)
    w = {x["feature"]: x["contribution"] for x in r["technical"]["shap"]}
    top = sorted(w, key=lambda k: -abs(w[k]))[:2]
    print("     SHAP top:", {k: round(w[k], 3) for k in top}, "| Anchors", r["technical"]["anchors"])
    check("25 variables: SHAP identifica v0 y v1", set(top) == {"v0", "v1"} and w["v0"] > 0 and w["v1"] > 0, {k: w[k] for k in top})

def batch_and_isolation_tests():
    ja, _ = start("bin_logistica"); jb, _ = start("reg_lineal")
    def run(args):
        job, inst, task = args; s, r = explain(job, inst, "non-expert"); return s == 200 and r["task"] == task
    work = [(ja, i, "classification") for i in rows("bin_logistica")[:5]] + [(jb, i, "regression") for i in rows("reg_lineal")[:5]]
    work = [w for pair in zip(work[:5], work[5:]) for w in pair]
    t = time.time()
    with ThreadPoolExecutor(4) as ex: oks = list(ex.map(run, work))
    check(f"lote: 10 casos de 2 sesiones en paralelo ({time.time()-t:.0f}s)", all(oks), oks)
    s, c = call("POST", "/api/chat", {"jobId": ja, "message": "¿Por qué?", "profile": "non-expert", "history": []})
    check("chat responde", s == 200 and c.get("response"), c)
    s, pdf = call("POST", "/api/report/explanation", {"profile": "non-expert", "explanation": "Prueba con tildes: decisión ➔ ≤", "chat_history": [], "usuario": "piloto", "instances": [rows("reg_lineal")[0]]}, raw=True)
    check("reporte PDF", s == 200 and pdf[:4] == b"%PDF", (s, pdf[:200]))

def finish_test():
    job, _ = start("bin_logistica"); explain(job, rows("bin_logistica")[0])
    s, r = call("DELETE", f"/api/job/{job}", token="")
    check("finalizar sin sesión -> 401", s == 401, s)
    s, r = call("DELETE", f"/api/job/{job}")
    check("finalizar análisis borra la sesión", s == 200 and r.get("deleted"), (s, r))
    check("tras finalizar, la sesión ya no existe", explain(job, rows("bin_logistica")[0])[0] == 404)
    check("finalizar dos veces no falla", call("DELETE", f"/api/job/{job}")[0] == 200)
    left = os.popen(f"docker compose exec -T backend ls /shared_uploads/{job} 2>&1").read()
    check("no quedan archivos en el servidor", "No such file" in left, left)

def error_tests():
    check("job inexistente -> 404", explain("job_noexiste", {"a": 1})[0] == 404)
    job = call("POST", "/api/processing/start")[1]["jobId"]
    check("sin archivos -> 400", explain(job, {"a": 1})[0] == 400)
    evil = b"cos\nsystem\n(S'echo hack'\ntR."
    s, r = call("POST", f"/api/upload/model?jobId={job}", files=[("malo.pkl", evil)])
    check("pickle malicioso rechazado", s == 400, (s, r))
    s, r = call("POST", f"/api/upload/model?jobId={job}", files=[("../../fuera.pkl", evil)])
    check("ruta con ../ no escapa", s == 400, (s, r))
    s, r = call("POST", "/api/dataset/schema?jobId=" + job)
    check("método incorrecto -> 405", s == 405, s)

auth_tests()
for fn in [lambda: model_tests("reg_lineal", "regression"), lambda: model_tests("reg_bosque", "regression"),
           lambda: model_tests("bin_logistica", "classification", 2), lambda: model_tests("multi_bosque", "classification", 3),
           lambda: model_tests("bin_categorica", "classification", 2), cache_metrics_test, wide_test, batch_and_isolation_tests, finish_test, error_tests]:
    try: fn()
    except Exception as e: check("excepción en el escenario", False, repr(e))
print(f"\n{sum(RESULTS)}/{len(RESULTS)} pruebas OK")
