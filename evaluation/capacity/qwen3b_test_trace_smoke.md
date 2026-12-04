# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-12-04T01:24:00Z
- **Modelo:** `qwen2.5:3b` (ollama)
- **Total consultas evaluadas:** 10 (0 dev, 10 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 10 | 0 | 10 |
| Acierto de comando total (incluye fallback) | **40.0%** (4/10) | 0.0% | **40.0%** |
| Recall@K del retriever (comando en candidatos) | **80.0%** (8/10) | 0.0% | **80.0%** |
| Acierto dado retrieval exitoso | **50.0%** | 0.0% | **50.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **40.0%** (4/10) | 0.0% (0/0) | **40.0%** (4/10) |
| Respuesta JSON estructuralmente válida | 100.0% (10/10) | 0.0% | 100.0% |
| Selección válida dentro de candidatos | 100.0% (10/10) | 0.0% | 100.0% |
| Acierto del fallback | 0.0% (0/0) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 30.0% (3/10) | 0.0% | 30.0% |
| Fallback | 0.0% (0/10) | 0.0% | 0.0% |
| Latencia media por query | 48.74s | 0.0s | 48.74s |
| Latencia media total (incluye sandbox final) | 48.95s | 0.0s | 48.95s |
| Tokens entrada / salida | 9928 / 433 | 0 / 0 | 9928 / 433 |
| Solicitudes enviadas al proveedor (incluye reintentos) | 10 | 0 | 10 |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.


### Causas del fallback

| Causa | Consultas |
|---|---:|

### Modelos usados por consulta

| Partición | Modelo usado | Consultas |
|---|---|---:|
| test | `qwen2.5:3b` | 10 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| development / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / en | 6 | **33.3%** | 33.3% (2/6) | 0.0% | 33.3% | 35.75s |
| test / es | 4 | **50.0%** | 50.0% (2/4) | 0.0% | 25.0% | 68.22s |
