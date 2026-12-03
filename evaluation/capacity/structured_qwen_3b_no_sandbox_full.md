# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-11-29T01:43:47Z
- **Modelo:** `qwen2.5:3b` (Ollama)
- **Total consultas evaluadas:** 122 (86 dev, 36 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `disabled_no_sandbox`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 122 | 86 | 36 |
| Acierto de comando total (incluye fallback) | **59.8%** (73/122) | 62.8% | **52.8%** |
| Acierto del modelo, selecciones válidas sin fallback | **60.5%** (72/119) | 63.5% (54/85) | **52.9%** (18/34) |
| Respuesta JSON estructuralmente válida | 97.5% (119/122) | 98.8% | 94.4% |
| Selección válida dentro de candidatos | 97.5% (119/122) | 98.8% | 94.4% |
| Acierto del fallback | 33.3% (1/3) | 0.0% | 50.0% |
| Comando final terminó en sandbox (exit 0) | 0.0% (0/122) | 0.0% | 0.0% |
| Fallback | 2.5% (3/122) | 1.2% | 5.6% |
| Latencia media por query | 85.65s | 86.84s | 82.82s |
| Latencia media total (incluye sandbox final) | 85.66s | 86.84s | 82.82s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|
| `ollama_request_failed` | 3 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 57 | **61.4%** | 61.4% (35/57) | 0.0% | 0.0% | 87.1s |
| development / es | 29 | **65.5%** | 67.9% (19/28) | 3.5% | 0.0% | 86.34s |
| test / en | 24 | **50.0%** | 50.0% (11/22) | 8.3% | 0.0% | 84.51s |
| test / es | 12 | **58.3%** | 58.3% (7/12) | 0.0% | 0.0% | 79.43s |
