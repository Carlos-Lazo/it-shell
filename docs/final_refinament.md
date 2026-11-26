# Plan de Refinamiento Final: Arquitectura ReAct con smolagents y Verificación en Sandbox

**Fecha:** 2026-11-20  
**Estado:** Fases 1–2 implementadas; protocolo de selección v5 implementado; piloto y benchmark comparativo v5 pendientes
**Línea base actual:** BGE-M3 (FAISS 1024-d) + Reglas / Ollama experimental (54,9% acierto en selección vs 39,3% reglas)

---

## 1. Visión General

El objetivo de esta fase final es transformar la selección experimental de comandos en un **agente resolutor y verificador de comandos CLI** basado en una arquitectura **ReAct (Reasoning + Acting)** ligera utilizando la librería **`smolagents`** (Hugging Face) con un SLM local vía Ollama (`qwen2.5:1.5b`).

Para garantizar la solidez técnica y seguridad del sistema:
1. El agente podrá iterar: razonar sobre la consulta natural, buscar candidatos, verificar banderas/argumentos y **probar el comando en un entorno aislado (Sandbox)** antes de presentarlo al usuario.
2. El sandbox se implementará con **`bwrap` (Bubblewrap)**, aprovechando que ya está disponible en Linux sin requerir privilegios de superusuario (`root`).
3. La propuesta final continuará manteniendo `executable = false` para el usuario final, respetando la filosofía *Safety-First* de IT-Shell.

---

## 2. Arquitectura del Agente ReAct con `smolagents`

```
                                Consulta de Usuario
                                        │
                                        ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │             Orquestador smolagents (ToolCallingAgent)                 │
   │                                                                        │
   │   Modelo: qwen2.5:1.5b (Ollama local / endpoint OpenAI compatible)     │
   │                                                                        │
   │   ┌───────────────┐                                                    │
   │   │ Thought       │ Analiza intención, idioma, argumentos implícitos   │
   │   └───────┬───────┘                                                    │
   │           │                                                            │
   │           ▼                                                            │
   │   ┌───────────────┐     ┌──────────────────────────────────────────┐   │
   │   │ Action (Tool) │ ──► │ 1. search_candidates(query, top_k)      │   │
   │   └───────┬───────┘     │ 2. inspect_command_syntax(alias)         │   │
   │           │             │ 3. test_in_sandbox(command, test_files)  │   │
   │           ▼             └──────────────────┬───────────────────────┘   │
   │   ┌───────────────┐                        │                           │
   │   │ Observation   │ ◄──────────────────────┘                           │
   │   └───────┬───────┘                                                    │
   │           │                                                            │
   │           ▼                                                            │
   │       ¿Cumple criterio o max_steps alcanzado?                          │
   │       ├── NO ──► Siguiente ciclo Thought -> Action                     │
   │       └── SÍ ──► Salida estructurada Final Answer                      │
   └────────────────────────────────────┬───────────────────────────────────┘
                                        │
                                        ▼
                   ProposalValidator + ResponseFormatter
                         (executable = false garantizado)
```

### 2.1 Catálogo de Herramientas (`@tool`)
El espacio de acciones se mantiene intencionalmente compacto (3 herramientas) para evitar saturar el contexto de un SLM de 1.5B:

1. **`search_candidates(query: str, top_k: int = 5) -> str`**:
   - Consulta el índice denso FAISS con `BAAI/bge-m3` (o BM25/híbrido si está habilitado).
   - Devuelve una lista resumida: `alias`, `command`, `intent` sintetizado y score de similitud.
2. **`inspect_command_syntax(alias: str) -> str`**:
   - Recupera el documento YAML del corpus correspondiente.
   - Devuelve la sinopsis oficial de la man page, flags principales y el ejemplo representativo (no el texto completo para proteger la ventana de contexto).
3. **`test_in_sandbox(command: str, fixture_type: str = "default") -> str`**:
   - Ejecuta el comando en el sandbox `bwrap` contra un entorno descartable en memoria.
   - Devuelve código de salida (`exit_code`), `stderr` si falló y reporte de modificaciones en el filesystem (archivos/directorios creados).

---

## 3. Flujo de Datos y Comparativa de Modelos: Qwen2.5-1.5B vs. Qwen2.5-Coder-1.5B

### 3.1 Clarificación del Rol del LLM y los Datos del Corpus
El rol del LLM en el flujo ReAct es:
1. **Estructurar la consulta del usuario:** Analizar el lenguaje natural, detectar el idioma, la intención funcional (`intent`) y los parámetros o rutas indicados.
2. **Consultar los índices vectoriales:** Recuperar los identificadores (`aliases`) más relevantes mediante el índice BGE-M3 (y BM25 si aplica).
3. **Cargar los documentos del corpus estructurado:** A partir de los aliases obtenidos, el motor recupera del corpus YAML los registros puntuales que contienen:
   - `intent`: la función concreta del comando.
   - `command`: el comando y sus banderas estándar.
   - `example`: el caso de uso representativo documentado.

> **Nota sobre el tamaño del contexto:** En IT-Shell, el corpus **ya está curado y estructurado** en registros YAML concisos (~5 a 10 líneas por alias), por lo que las herramientas nunca inyectan páginas `man` crudas de cientos de líneas. Esto garantiza que un modelo de 1.5B opere con un contexto limpio, enfocado y libre de distracciones o saturación de ventana.

### 3.2 Comparativa Planificada: `qwen2.5:1.5b` frente a `qwen2.5-coder:1.5b`
Se evaluará formalmente en igualdad de condiciones el desempeño de ambos modelos de 1.5B en el bucle ReAct:

| Característica | `qwen2.5:1.5b` (Instruct General) | `qwen2.5-coder:1.5b` (Especializado en Código) |
|---|---|---|
| **Enfoque de entrenamiento** | Conversacional general, seguimiento de instrucciones y traducción bilingüe. | Código fuente, scripts de terminal (Bash/POSIX), invocación de APIs y CLI. |
| **Poder esperado en IT-Shell** | Gran comprensión de consultas coloquiales en español y síntesis explicativa natural. | Mayor precisión en ensamblado de flags complejas (`-p`, `-f`, `-r`), pipes y redirecciones. |
| **Tamaño y RAM** | ~986 MB (~1,2 GB RAM en CPU). | ~986 MB (~1,2 GB RAM en CPU). |
| **Métricas a comparar** | 1. Exactitud del comando seleccionado y del comando propuesto.<br>2. Latencia, pasos ReAct y tasa de fallback.<br>3. Exit code de la ejecución final en Bubblewrap, reportado como señal de ejecución, no como cumplimiento funcional. |

**Límite de medición:** los criterios de aceptación de `plain_source.yaml` son
texto libre y todavía no se evalúan automáticamente. Un exit code 0 no prueba
que el comando haya cumplido la intención ni que sus argumentos sean correctos.
Los informes separan el intento/resultado de sandbox de la exactitud del
comando y etiquetan esos criterios como no evaluados.

---

## 4. ¿Qué va en el System Prompt vs. Qué se impone por Código?

| Aspecto | En el System Prompt (Instrucción al Modelo) | En el Código / Framework (Guardrail Estricto) |
|---|---|---|
| **Estrategia ReAct** | "Razona paso a paso antes de actuar. Si dudas de los argumentos, prueba con `test_in_sandbox`." | N/A |
| **Límite de pasos** | "Intenta resolver en el menor número de pasos posible." | `agent.max_steps = 3` corta la ejecución físicamente. |
| **Fallback** | N/A | Intercepta excepciones de red/timeout/JSON y recurre a FAISS Top-1 de inmediato. |
| **Seguridad de Ejecución** | "No propongas comandos destructivos sin advertir." | `bwrap` usa namespaces, desactiva la red y monta las rutas del sistema como solo lectura; el workspace de prueba es temporal. No se debe interpretar como una garantía de seguridad absoluta. |
| **Propuesta Final** | "Explica claramente en español el comando propuesto." | `proposal.executable = False` inmutable en Python. |

---

## 5. Implementación del Sandbox con `bwrap` (Bubblewrap)

### 5.1 ¿Por qué `bwrap` frente a `isolate`?
* `isolate` es la herramienta de la IOI: excelente pero exige privilegios de superusuario (`setuid root`) y compilación manual.
* `bwrap` ya está instalado en el sistema (`/usr/bin/bwrap`) y opera usando **namespaces de usuario no privilegiados**.

### 5.2 Configuración Segura de `bwrap`
El comando ejecutado en el sandbox se encapsula con:
```bash
bwrap \
  --ro-bind /usr /usr \
  --ro-bind /bin /bin \
  --ro-bind /lib /lib \
  --ro-bind /lib64 /lib64 \
  --proc /proc \
  --dev /dev \
  --unshare-net \
  --unshare-all \
  --tmpfs /tmp \
  --chdir /tmp \
  --timeout 2 \
  sh -c "<comando_a_probar>"
```
* **Red:** Desconectada (`--unshare-net`). Imposible descargar malware o acceder a la red local.
* **Sistema:** Solo lectura (`--ro-bind`). Imposible alterar archivos del sistema operativo o del usuario.
* **Espacio de trabajo:** Espacio temporal en memoria RAM (`/tmp`). Se descarta inmediatamente al terminar.
* **Límite de tiempo:** Timeout estricto de 2 segundos para evitar comandos que cuelguen esperando entrada del usuario (ej. editores o prompts interactivos).

---

## 6. Estado de las Fases

1. **Fase 1: Módulo Sandbox (`semantic_search_engine/sandbox/`) — completada**
   - `BubblewrapSandbox` ejecuta propuestas en un workspace temporal y sin red.
   - La evaluación real exige Bubblewrap y falla cerrada si el backend o los
     namespaces no están disponibles; `isolated_tempdir` no se considera un
     sandbox de seguridad.
   - Las pruebas validan ejecución y rechazo/fallo cuando el aislamiento no
     está disponible.
2. **Fase 2: Integración de `smolagents` y tools — completada**
   - `ReactCommandAgent` integra retrieval, inspección de sintaxis y prueba en
     sandbox, con fallback determinista ante errores del modelo.
   - Las respuestas finales sin el campo obligatorio `Comando:` se rechazan.
   - La ejecución de la tool se registra separada de la ejecución final que
     hace el evaluador.
3. **Fase 3: Evaluación de selección de comandos — protocolo v4 ejecutado; protocolo v5 listo para piloto**
   - Se comparan `qwen2.5:1.5b` y `qwen2.5-coder:1.5b` sobre las 122 consultas
     revisadas (86 development y 36 test).
   - El evaluador registra exactitud del comando seleccionado y propuesto,
     fallbacks, pasos, latencias, resultados de sandbox y hashes de
     procedencia. Los checkpoints permiten reanudar una ejecución compatible.
   - Qwen obtuvo 58/122 (47,5 %) de acierto y 13/36 (36,1 %) en test; Coder,
     56/122 (45,9 %) y 12/36 (33,3 %) en test. Los fallbacks fueron 115/122
     (94,3 %) y 120/122 (98,4 %), respectivamente.
   - Los logs muestran fallos reiterados al generar llamadas de herramienta
     compatibles: nombres no disponibles, argumentos fuera del esquema y JSON
     malformado. Por ello, la exactitud total está dominada por el fallback
     BGE Top-1 y no mide limpiamente la capacidad ReAct del modelo.
   - El protocolo v4 queda como evidencia histórica: sus informes completos
     están en `evaluation/capacity/react_1_5b_report.md` y
     `evaluation/capacity/react_coder_1_5b_report.md`.
   - El protocolo v5 elimina el tool-calling libre: Python obtiene Top-5,
     Ollama realiza una selección JSON de un turno y el programa valida el
     alias contra los candidatos. El comando canónico se carga del corpus.
   - Pendiente: ejecutar el piloto de 12 consultas por modelo y revisar
     respuestas válidas/fallbacks antes de correr las 122 consultas. Los
     comandos están en `evaluation/README.md`.
   - No se mide cumplimiento funcional de criterios en lenguaje natural; no
     comparar esa medida con las métricas de retrieval previas.
4. **Fase 4: Consolidación e Informe Final — pendiente**
   - Validar el protocolo v5 con el piloto y correr ambas evaluaciones completas.
   - Comparar exactitud condicionada a selección válida del modelo contra la
     exactitud del fallback, además del resultado combinado.
   - Añadir fixtures/aserciones funcionales para criterios de aceptación; el
     exit code de sandbox no prueba que la intención se haya cumplido.
   - Documentar conclusiones finales tras una ejecución reproducible del
     protocolo corregido.
