# Evaluación de selección estructurada: qwen2.5-coder:1.5b

- **Fecha:** 2026-11-26T21:02:49Z
- **Modelo:** `qwen2.5-coder:1.5b` (Ollama)
- **Total consultas evaluadas:** 12 (3 dev, 9 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 12 | 3 | 9 |
| Acierto de comando total (incluye fallback) | **25.0%** (3/12) | 66.7% | **11.1%** |
| Acierto del modelo, selecciones válidas sin fallback | **25.0%** (3/12) | 66.7% (2/3) | **11.1%** (1/9) |
| Respuesta JSON estructuralmente válida | 100.0% (12/12) | 100.0% | 100.0% |
| Selección válida dentro de candidatos | 100.0% (12/12) | 100.0% | 100.0% |
| Acierto del fallback | 0.0% (0/0) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 25.0% (3/12) | 33.3% | 22.2% |
| Fallback | 0.0% (0/12) | 0.0% | 0.0% |
| Latencia media por query | 42.19s | 49.95s | 39.61s |
| Latencia media total (incluye sandbox final) | 42.25s | 50.01s | 39.67s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 1 | **100.0%** | 100.0% (1/1) | 0.0% | 0.0% | 43.55s |
| development / es | 2 | **50.0%** | 50.0% (1/2) | 0.0% | 50.0% | 53.14s |
| test / en | 6 | **0.0%** | 0.0% (0/6) | 0.0% | 16.7% | 39.33s |
| test / es | 3 | **33.3%** | 33.3% (1/3) | 0.0% | 33.3% | 40.17s |
