# Evaluación de Agente ReAct: qwen2.5:1.5b

- **Fecha:** 2026-11-20T21:23:16Z
- **Modelo:** `qwen2.5:1.5b` (Ollama)
- **Total consultas evaluadas:** 122 (86 dev, 36 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Criterios de aceptación:** no evaluados automáticamente; la tasa de sandbox solo indica que el comando final terminó con exit code 0.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 122 | 86 | 36 |
| Alias/comando seleccionado correcto | **47.5%** (58/122) | 52.3% | **36.1%** |
| Comando propuesto correcto | **47.5%** (58/122) | 52.3% | **36.1%** |
| Tool sandbox de ReAct terminó en exit 0 | 9.0% (11/122) | 10.5% | 5.6% |
| Comando final terminó en sandbox (exit 0) | 19.7% (24/122) | 17.4% | 25.0% |
| Pasos promedio ReAct | 4.7 | 4.66 | 4.81 |
| Latencia media por query | 104.3s | 102.18s | 109.37s |
| Latencia media total (incluye sandbox final) | 104.52s | 102.36s | 109.66s |
| Tasa de fallback | 94.3% | 95.3% | 91.7% |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto de comando | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|
| development / en | 57 | **52.6%** | 17.5% | 102.79s |
| development / es | 29 | **51.7%** | 17.2% | 100.99s |
| test / en | 24 | **41.7%** | 20.8% | 120.34s |
| test / es | 12 | **25.0%** | 33.3% | 87.42s |
