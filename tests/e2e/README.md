# Pruebas de extremo a extremo

Modelos sintéticos con verdad conocida (qué variable manda, con qué signo y cuál
no influye) para comprobar que SHAP, LIME y Anchor explican bien, además del
acceso, la concurrencia, el reporte PDF y el rechazo de archivos maliciosos.

```bash
export APP_PASSWORD=$(openssl rand -hex 12)
docker compose up -d --build
docker compose exec -T backend sh -c 'mkdir -p /out && cat > /tmp/m.py && python /tmp/m.py' < tests/e2e/make_models.py
docker compose cp backend:/out/. tests/e2e/data/
python3 tests/e2e/e2e.py
```

No ejecutar contra producción: hace intentos fallidos de acceso y sube un pickle
malicioso de prueba.
