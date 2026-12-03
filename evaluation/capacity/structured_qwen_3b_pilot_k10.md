# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-11-26T21:32:05Z
- **Modelo:** `qwen2.5:3b` (Ollama)
- **Total consultas evaluadas:** 12 (3 dev, 9 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 12 | 3 | 9 |
| Acierto de comando total (incluye fallback) | **50.0%** (6/12) | 33.3% | **55.6%** |
| Acierto del modelo, selecciones válidas sin fallback | **60.0%** (6/10) | 50.0% (1/2) | **62.5%** (5/8) |
| Respuesta JSON estructuralmente válida | 91.7% (11/12) | 66.7% | 100.0% |
| Selección válida dentro de candidatos | 83.3% (10/12) | 66.7% | 88.9% |
| Acierto del fallback | 0.0% (0/2) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 25.0% (3/12) | 0.0% | 33.3% |
| Fallback | 16.7% (2/12) | 33.3% | 11.1% |
| Latencia media por query | 115.89s | 258.65s | 68.3s |
| Latencia media total (incluye sandbox final) | 116.0s | 258.75s | 68.41s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|
| `model_abstained` | 1 |
| `ollama_request_failed` | 1 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 1 | **100.0%** | 100.0% (1/1) | 0.0% | 0.0% | 73.34s |
| development / es | 2 | **0.0%** | 0.0% (0/1) | 50.0% | 0.0% | 351.31s |
| test / en | 6 | **33.3%** | 40.0% (2/5) | 16.7% | 33.3% | 68.91s |
| test / es | 3 | **100.0%** | 100.0% (3/3) | 0.0% | 33.3% | 67.09s |
