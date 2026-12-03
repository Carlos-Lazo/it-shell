# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-12-03T02:31:07Z
- **Modelo:** `qwen2.5:3b` (Ollama)
- **Total consultas evaluadas:** 86 (86 dev, 0 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `disabled_no_sandbox`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 86 | 86 | 0 |
| Acierto de comando total (incluye fallback) | **63.9%** (55/86) | 63.9% | **0.0%** |
| Recall@K del retriever (comando en candidatos) | **84.9%** (73/86) | 84.9% | **0.0%** |
| Acierto dado retrieval exitoso | **75.3%** | 75.3% | **0.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **63.5%** (54/85) | 63.5% (54/85) | **0.0%** (0/0) |
| Respuesta JSON estructuralmente válida | 100.0% (86/86) | 100.0% | 0.0% |
| Selección válida dentro de candidatos | 98.8% (85/86) | 98.8% | 0.0% |
| Acierto del fallback | 100.0% (1/1) | 100.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 0.0% (0/86) | 0.0% | 0.0% |
| Fallback | 1.2% (1/86) | 1.2% | 0.0% |
| Latencia media por query | 143.08s | 143.08s | 0.0s |
| Latencia media total (incluye sandbox final) | 143.08s | 143.08s | 0.0s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|
| `model_abstained` | 1 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 57 | **66.7%** | 66.7% (38/57) | 0.0% | 0.0% | 143.4s |
| development / es | 29 | **58.6%** | 57.1% (16/28) | 3.5% | 0.0% | 142.44s |
| test / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
