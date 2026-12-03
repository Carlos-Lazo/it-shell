# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-12-03T21:36:27Z
- **Modelo:** `qwen2.5:3b` (Ollama)
- **Total consultas evaluadas:** 36 (0 dev, 36 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `disabled_no_sandbox`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 36 | 0 | 36 |
| Acierto de comando total (incluye fallback) | **47.2%** (17/36) | 0.0% | **47.2%** |
| Recall@K del retriever (comando en candidatos) | **80.6%** (29/36) | 0.0% | **80.6%** |
| Acierto dado retrieval exitoso | **58.6%** | 0.0% | **58.6%** |
| Acierto del modelo, selecciones válidas sin fallback | **47.2%** (17/36) | 0.0% (0/0) | **47.2%** (17/36) |
| Respuesta JSON estructuralmente válida | 100.0% (36/36) | 0.0% | 100.0% |
| Selección válida dentro de candidatos | 100.0% (36/36) | 0.0% | 100.0% |
| Acierto del fallback | 0.0% (0/0) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 0.0% (0/36) | 0.0% | 0.0% |
| Fallback | 0.0% (0/36) | 0.0% | 0.0% |
| Latencia media por query | 86.72s | 0.0s | 86.72s |
| Latencia media total (incluye sandbox final) | 86.72s | 0.0s | 86.72s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| development / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / en | 24 | **54.2%** | 54.2% (13/24) | 0.0% | 0.0% | 84.55s |
| test / es | 12 | **33.3%** | 33.3% (4/12) | 0.0% | 0.0% | 91.06s |
