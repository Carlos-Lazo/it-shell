# Evaluación de selección estructurada: qwen2.5-coder:3b

- **Fecha:** 2026-11-28T17:42:03Z
- **Modelo:** `qwen2.5-coder:3b` (Ollama)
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
| Acierto del modelo, selecciones válidas sin fallback | **41.7%** (5/12) | 66.7% (2/3) | **33.3%** (3/9) |
| Respuesta JSON estructuralmente válida | 100.0% (12/12) | 100.0% | 100.0% |
| Selección válida dentro de candidatos | 100.0% (12/12) | 100.0% | 100.0% |
| Acierto del fallback | 0.0% (0/0) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 25.0% (3/12) | 0.0% | 33.3% |
| Fallback | 0.0% (0/12) | 0.0% | 0.0% |
| Latencia media por query | 67.4s | 78.1s | 63.83s |
| Latencia media total (incluye sandbox final) | 67.45s | 78.16s | 63.88s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 1 | **100.0%** | 100.0% (1/1) | 0.0% | 0.0% | 62.82s |
| development / es | 2 | **50.0%** | 50.0% (1/2) | 0.0% | 0.0% | 85.75s |
| test / en | 6 | **16.7%** | 16.7% (1/6) | 0.0% | 33.3% | 64.77s |
| test / es | 3 | **66.7%** | 66.7% (2/3) | 0.0% | 33.3% | 61.96s |
