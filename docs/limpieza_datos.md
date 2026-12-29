# Borrado de la información de las sesiones

| Situación | Cuándo se borra |
|---|---|
| El usuario pulsa **Finalizar análisis** | Al momento |
| Cierra la pestaña o deja de usar la herramienta | Tras 2 h sin actividad (`JOB_TTL_SECONDS`) |
| El servidor se apagó y quedaron restos | Pasadas 4 h (`ORPHAN_TTL_SECONDS`) |

El barrido corre al arrancar, cada 15 minutos (`CLEANUP_INTERVAL_SECONDS`) y
cuando lo llama Cloud Scheduler. Cloud Run apaga el servicio sin tráfico, así que
el programador es necesario para que los plazos se cumplan. Crear una sola vez:

```bash
API_URL=$(gcloud run services describe explicabilidad-api --region us-central1 --format='value(status.url)')
gcloud services enable cloudscheduler.googleapis.com
gcloud scheduler jobs create http explicabilidad-limpieza --location us-central1 \
  --schedule "0 * * * *" --uri "$API_URL/api/maintenance/cleanup" --http-method POST \
  --attempt-deadline 300s
```

Los formularios de feedback se conservan: el usuario los envía voluntariamente.

Los documentos subidos a `profilexai_kb` antes de este cambio no tienen fecha y
**no se borran** por defecto. Para eliminarlos (no se puede deshacer), revisar el
corpus y desplegar una vez con `CLEANUP_UNDATED_DOCS=true`.
