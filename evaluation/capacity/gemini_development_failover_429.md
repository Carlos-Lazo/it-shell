# Evaluación de selección estructurada: gemini/gemini-3.8-flash

- **Fecha:** 2026-12-04T00:21:40Z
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
| Acierto de comando total (incluye fallback) | **75.6%** (65/86) | 75.6% | **0.0%** |
| Recall@K del retriever (comando en candidatos) | **76.7%** (66/86) | 76.7% | **0.0%** |
| Acierto dado retrieval exitoso | **98.5%** | 98.5% | **0.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **85.5%** (65/76) | 85.5% (65/76) | **0.0%** (0/0) |
| Respuesta JSON estructuralmente válida | 97.7% (84/86) | 97.7% | 0.0% |
| Selección válida dentro de candidatos | 88.4% (76/86) | 88.4% | 0.0% |
| Acierto del fallback | 0.0% (0/10) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 19.8% (17/86) | 19.8% | 0.0% |
| Fallback | 11.6% (10/86) | 11.6% | 0.0% |
| Latencia media por query | 5.47s | 5.47s | 0.0s |
| Latencia media total (incluye sandbox final) | 5.69s | 5.69s | 0.0s |
| Tokens entrada / salida | 47375 / 3514 | 47375 / 3514 | 0 / 0 |
| Solicitudes enviadas al proveedor (incluye reintentos) | 180 | 180 | 0 |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.


### Causas del fallback

| Causa | Consultas |
|---|---:|
| `gemini_request_failed` | 2 |
| `model_abstained` | 8 |

### Modelos usados por consulta

| Partición | Modelo usado | Consultas |
|---|---|---:|
| development | `gemini/gemini-3.1-flash-lite` | 82 |
| development | `gemini/gemini-4-hydrogen` | 2 |
| development | `no_model_response` | 2 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 57 | **75.4%** | 89.6% (43/48) | 15.8% | 21.1% | 6.57s |
| development / es | 29 | **75.9%** | 78.6% (22/28) | 3.5% | 17.2% | 3.33s |
| test / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
