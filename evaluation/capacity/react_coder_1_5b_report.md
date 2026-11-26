# Evaluación de Agente ReAct: qwen2.5-coder:1.5b

- **Fecha:** 2026-11-21T01:17:48Z
- **Modelo:** `qwen2.5-coder:1.5b` (Ollama)
- **Total consultas evaluadas:** 122 (86 dev, 36 test)
- **Modo mock:** `False`
- **Sandbox requerido:** `bubblewrap`
- **Criterios de aceptación:** no evaluados automáticamente; la tasa de sandbox solo indica que el comando final terminó con exit code 0.

## Resumen General

| Métrica | Global | Development | Test |
|---|---:|---:|---:|
| Consultas | 122 | 86 | 36 |
| Alias/comando seleccionado correcto | **45.9%** (56/122) | 51.2% | **33.3%** |
| Comando propuesto correcto | **45.9%** (56/122) | 51.2% | **33.3%** |
| Tool sandbox de ReAct terminó en exit 0 | 1.6% (2/122) | 0.0% | 5.6% |
| Comando final terminó en sandbox (exit 0) | 22.1% (27/122) | 20.9% | 25.0% |
| Pasos promedio ReAct | 4.76 | 4.71 | 4.89 |
| Latencia media por query | 94.61s | 104.59s | 70.77s |
| Latencia media total (incluye sandbox final) | 94.84s | 104.75s | 71.16s |
| Tasa de fallback | 98.4% | 97.7% | 100.0% |

## Desglose por Idioma

| Partición / Idioma | Consultas | Acierto de comando | Sandbox exit 0 | Latencia Media |
|---|---:|---:|---:|---:|
| development / en | 57 | **52.6%** | 19.3% | 106.52s |
| development / es | 29 | **48.3%** | 24.1% | 100.79s |
| test / en | 24 | **37.5%** | 20.8% | 66.58s |
| test / es | 12 | **25.0%** | 33.3% | 79.14s |
