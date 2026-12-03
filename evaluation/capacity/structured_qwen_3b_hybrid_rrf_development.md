# Evaluación de selección estructurada: qwen2.5:3b

- **Fecha:** 2026-12-02T23:08:46Z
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
| Acierto de comando total (incluye fallback) | **47.7%** (41/86) | 47.7% | **0.0%** |
| Recall@K del retriever (comando en candidatos) | **84.9%** (73/86) | 84.9% | **0.0%** |
| Acierto dado retrieval exitoso | **56.2%** | 56.2% | **0.0%** |
| Acierto del modelo, selecciones válidas sin fallback | **0.0%** (0/0) | 0.0% (0/0) | **0.0%** (0/0) |
| Respuesta JSON estructuralmente válida | 0.0% (0/86) | 0.0% | 0.0% |
| Selección válida dentro de candidatos | 0.0% (0/86) | 0.0% | 0.0% |
| Acierto del fallback | 47.7% (41/86) | 47.7% | 0.0% |
| Comando final terminó en sandbox (exit 0) | 0.0% (0/86) | 0.0% | 0.0% |
| Fallback | 100.0% (86/86) | 100.0% | 0.0% |
| Latencia media por query | 147.88s | 147.88s | 0.0s |
| Latencia media total (incluye sandbox final) | 147.88s | 147.88s | 0.0s |

Los aciertos totales incluyen fallback; la exactitud del modelo se calcula solo cuando su respuesta JSON fue válida y seleccionó un alias de los candidatos. El sandbox final no evalúa los criterios semánticos de la consulta.

### Causas del fallback

| Causa | Consultas |
|---|---:|
| `ollama_request_failed` | 86 |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto total | Acierto modelo | Fallback | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|---:|---:|
| development / en | 57 | **50.9%** | 0.0% (0/0) | 100.0% | 0.0% | 148.31s |
| development / es | 29 | **41.4%** | 0.0% (0/0) | 100.0% | 0.0% | 147.04s |
| test / en | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
| test / es | 0 | **0.0%** | 0.0% (0/0) | 0.0% | 0.0% | 0.0s |
