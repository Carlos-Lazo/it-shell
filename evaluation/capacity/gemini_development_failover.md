# Evaluación de selección estructurada: gemini/gemini-3.8-flash

- **Fecha:** 2026-12-04T00:06:21Z
- **Modelo:** `gemini/gemini-3.8-flash` (gemini)
- **Modelos de respaldo:** gemini/gemini-3.1-flash-lite, gemini/gemini-4-hydrogen
- **Total consultas evaluadas:** 86 (86 dev, 0 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 86 | 86 | 0 |
| Acierto de comando total (incluye fallback) | **57.0%** (49/86) | 57.0% | **0.0%** |
| Recall@K del retriever (comando en candidatos) | **76.7%** (66/86) | 76.7% | **0.0%** |
| Acierto dado retrieval exitoso | **74.2%** | 74.2% | **0.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **50.0%** (1/2) | 50.0% (1/2) | **0.0%** (0/0) |
| Respuesta JSON estructuralmente válida | 2.3% (2/86) | 2.3% | 0.0% |
| Selección válida dentro de candidatos | 2.3% (2/86) | 2.3% | 0.0% |
| Acierto del fallback | 57.1% (48/84) | 57.1% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 22.1% (19/86) | 22.1% | 0.0% |
| Fallback | 97.7% (84/86) | 97.7% | 0.0% |
| Latencia media por query | 7.74s | 7.74s | 0.0s |
| Latencia media total (incluye sandbox final) | 7.91s | 7.91s | 0.0s |
| Tokens entrada / salida | 1660 / 228 | 1660 / 228 | 0 / 0 |
| Solicitudes enviadas al proveedor (incluye reintentos) | 107 | 107 | 0 |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.


### Causas del fallback

| Causa | Consultas |
|---|---:|
| `gemini_request_failed` | 83 |
| `invalid_json` | 1 |

### Modelos usados por consulta

| Partición | Modelo usado | Consultas |
|---|---|---:|
| development | `gemini/gemini-3.1-flash-lite` | 2 |
| development | `gemini/gemini-3.8-flash` | 1 |
| development | `no_model_response` | 83 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 57 | **56.1%** | 100.0% (1/1) | 98.2% | 21.1% | 5.96s |
| development / es | 29 | **58.6%** | 0.0% (0/1) | 96.5% | 24.1% | 11.25s |
| test / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
