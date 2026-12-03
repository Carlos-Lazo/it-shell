# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-12-02T23:17:01Z
- **Modelo:** `qwen2.5:3b` (Ollama)
- **Total consultas evaluadas:** 1 (1 dev, 0 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `disabled_no_sandbox`
- **Protocolo:** retrieval en código, una respuesta JSON restringida por consulta y validación del alias contra candidatos recuperados.
- **Criterios de aceptación:** no evaluados automáticamente; exit code 0 solo indica que el comando terminó sin error.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 1 | 1 | 0 |
| Acierto de comando total (incluye fallback) | **0.0%** (0/1) | 0.0% | **0.0%** |
| Recall@K del retriever (comando en candidatos) | **0.0%** (0/1) | 0.0% | **0.0%** |
| Acierto dado retrieval exitoso | **0.0%** | 0.0% | **0.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **0.0%** (0/1) | 0.0% (0/1) | **0.0%** (0/0) |
| Respuesta JSON estructuralmente válida | 100.0% (1/1) | 100.0% | 0.0% |
| Selección válida dentro de candidatos | 100.0% (1/1) | 100.0% | 0.0% |
| Acierto del fallback | 0.0% (0/0) | 0.0% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 0.0% (0/1) | 0.0% | 0.0% |
| Fallback | 0.0% (0/1) | 0.0% | 0.0% |
| Latencia media por query | 24.44s | 24.44s | 0.0s |
| Latencia media total (incluye sandbox final) | 24.44s | 24.44s | 0.0s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| development / es | 1 | **0.0%** | 0.0% (0/1) | 0.0% | 0.0% | 24.44s |
| test / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
