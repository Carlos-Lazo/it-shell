# Plan de Refinamiento Final: Selección estructurada y Verificación en Sandbox

**Actualizado:** 2026-12-03
**Estado:** Evaluación estructurada completa para Qwen 3B; cierre limitado a este modelo y retrieval denso
**Línea base de cierre:** BGE-M3 denso, Top-10 + selección JSON estructurada de `qwen2.5:3b`

> **Cierre en progreso:** Qwen 3B denso es la línea base local ya medida, no la
> evaluación final del producto. Antes de cerrar se construirá una evaluación
> funcional guiada por trazas y criterios específicos de cada tarea, se
> generalizará la integración de proveedores externos y se correrá Gemini en
> vivo con el mismo retrieval y protocolo. La comparación completa de los dos
> modelos 1.5B y la generación de paráfrasis siguen fuera del alcance. El
> prototipo ReAct con tool-calling descrito originalmente abajo es histórico;
> la evaluación estructurada actual es de un turno.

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
3. **Fase 3: Evaluación estructurada — completada para Qwen 3B**
   - La corrida densa completa evaluó 122 consultas con Top-10:
     73/122 correctas (59,8 %), 19/36 en test (52,8 %), JSON válido en
     119/122 (97,5 %), 3 fallbacks y latencia media de 85,65 s/query.
   - El experimento híbrido RRF obtuvo 55/86 (63,9 %) en development y
     17/36 (47,2 %) en test; combinado, 72/122 (59,0 %). No supera la línea
     densa en el resultado total ni en test, por lo que FAISS denso se conserva.
   - Los pilotos de 12 consultas para los modelos 1.5B son exploratorios y no
     se presentan como una comparación completa.
   - Los informes son `evaluation/capacity/structured_qwen_3b_no_sandbox_full.md`,
     `evaluation/capacity/structured_qwen_3b_hybrid_rrf_development_local.md`
     y `evaluation/capacity/structured_qwen_3b_hybrid_rrf_test_local.md`.
4. **Fase 4: Evaluación funcional y consolidación — en progreso**
   - El informe registra una comparación reproducible de dense vs. RRF y
     conserva las métricas de selección contra las etiquetas actuales; estas
     no descartan alternativas funcionalmente equivalentes no anotadas.
   - Se está construyendo una traza por tarea con criterios de aceptación,
     candidatos, respuesta del proveedor, validaciones y resultados observables.
   - Un juez de modelo emitirá una valoración por criterio; sus resultados se
     calibrarán con revisión humana y no se tratarán como verdad de referencia.
   - La integración se generalizará mediante adaptadores para proveedores
     externos; el siguiente benchmark en vivo usará Gemini con el mismo
     retrieval y protocolo que la línea base local.
   - Las paráfrasis no son requisito inmediato: el RRF end-to-end no mejoró la
     selección final, aunque BM25 con paráfrasis mostró señal en una muestra
     exploratoria.
   - La verificación funcional no se reduce a `exit code 0`; se requieren
     criterios y, cuando se pueda, fixtures con efectos esperados.
