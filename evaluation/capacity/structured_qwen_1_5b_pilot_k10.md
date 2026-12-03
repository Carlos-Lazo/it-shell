# Evaluación de selección estructurada: qwen2.5:1.5b

- **Fecha:** 2026-11-26T20:12:27Z
- **Modelo:** `qwen2.5:1.5b` (Ollama)
- **Total consultas evaluadas:** 12 (3 dev, 9 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 12 | 3 | 9 |
| Acierto de comando total (incluye fallback) | **41.7%** (5/12) | 66.7% | **33.3%** |
| Acierto del modelo, selecciones válidas sin fallback | **33.3%** (3/9) | 100.0% (2/2) | **14.3%** (1/7) |
| Respuesta JSON estructuralmente válida | 100.0% (12/12) | 100.0% | 100.0% |
| Selección válida dentro de candidatos | 75.0% (9/12) | 66.7% | 77.8% |
| Acierto del fallback | 66.7% (2/3) | 0.0% | 100.0% |
| Comando final terminó en sandbox (exit 0) | 25.0% (3/12) | 0.0% | 33.3% |
| Fallback | 25.0% (3/12) | 33.3% | 22.2% |
| Latencia media por query | 23.53s | 26.94s | 22.39s |
| Latencia media total (incluye sandbox final) | 23.57s | 26.99s | 22.43s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|
| `alias_not_in_candidates` | 3 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 1 | **100.0%** | 100.0% (1/1) | 0.0% | 0.0% | 23.48s |
| development / es | 2 | **50.0%** | 100.0% (1/1) | 50.0% | 0.0% | 28.68s |
| test / en | 6 | **33.3%** | 0.0% (0/4) | 33.3% | 33.3% | 22.14s |
| test / es | 3 | **33.3%** | 33.3% (1/3) | 0.0% | 33.3% | 22.9s |
