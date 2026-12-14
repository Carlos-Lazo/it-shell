# IT Shell

## Búsqueda semántica y planificación de comandos CLI

IT Shell es un proyecto académico que estudia cómo recuperar comandos de línea
de comandos a partir de solicitudes en lenguaje natural y cómo presentar
propuestas revisables para tareas simples y compuestas. El sistema recupera
candidatos desde un corpus documental, ordena alternativas, identifica algunos
parámetros faltantes y advierte sobre patrones sensibles.

**IT Shell no ejecuta comandos.** Sus resultados son propuestas informativas
para revisión humana. La validación determinista ayuda a detectar ciertos
problemas, pero no demuestra que una propuesta sea funcionalmente correcta o
segura en todos los entornos.

## Objetivos y componentes

El proyecto explora un flujo de búsqueda y planificación modular:

1. **Preparación del corpus:** crawlers y herramientas de clasificación
   organizan documentación de comandos en registros YAML con categoría, alias,
   intención, comando y ejemplos. El clasificador léxico TF-IDF está
   implementado en Go.
2. **Representación y recuperación:** un encoder Sentence Transformers genera
   embeddings de las intenciones. FAISS recupera los aliases más cercanos;
   BM25 e índices híbridos se implementaron como alternativas experimentales.
3. **Planificación:** el analizador normaliza consultas y el planner basado en
   reglas separa conectores explícitos en pasos.
4. **Selección y validación:** el pipeline resuelve los aliases, aplica
   umbrales, conserva alternativas y señala parámetros faltantes o patrones
   que requieren atención.
5. **Presentación:** los resultados pueden emitirse para CLI, terminal,
   Markdown o JSON. Hay un servidor MCP y un selector opcional basado en
   modelos de lenguaje.

El modo predeterminado es determinista. Los asistentes opcionales seleccionan
entre candidatos recuperados; la propuesta final continúa sujeta a validación
y no se ejecuta. Más detalles de arquitectura están en la
[documentación del motor](semantic_search_engine/README.md).

## Evaluación

Los resultados siguientes pertenecen a protocolos y conjuntos distintos. No
deben interpretarse como una única comparación de calidad end-to-end.

| Experimento | Datos y resultado | Qué mide y qué no |
|---|---|---|
| Retrieval oficial | 160 consultas en inglés: FAISS obtuvo MRR 0,5377, Hit@5 0,7125 y Hit@10 0,8000. BM25 obtuvo MRR 0,2408, Hit@5 0,2687 y Hit@10 0,3125. | Recuperación de comandos relevantes. FAISS se mantiene como baseline; estas métricas no evalúan argumentos ni ejecución. |
| Selección bilingüe | 122 consultas: con el mismo retrieval BGE-M3, selección correcta de 39,3% con reglas y 54,9% con Ollama. En el conjunto test de 36 consultas: 27,8% y 44,4%, respectivamente. | Coincidencia del comando seleccionado con las etiquetas. No valida argumentos ni el flujo completo; Ollama tuvo mayor latencia media y un fallback. |
| Selección estructurada y RRF | En el benchmark estructurado de Qwen 3B: 73/122 (59,8%) de selección correcta, 19/36 (52,8%) en test, 3 fallbacks y latencia media reportada de 85,65 s. El híbrido RRF obtuvo 72/122 (59,0%) frente a 73/122 (59,8%) con retrieval denso. | Resultados experimentales de selección. El índice RRF no superó el baseline denso. La tasa de acierto no prueba utilidad funcional. |

El piloto del juez funcional Qwen 3B sobre 10 tareas no tuvo casos con
`verified_success`; sus salidas incompletas o inconclusas no se consideran una
métrica de producto. Los experimentos ReAct con modelos de 1.5B presentaron
tasas de fallback de 94,3% y 98,4%, por lo que sus resultados están dominados
por la ruta de respaldo y no permiten atribuir el acierto al razonamiento del
modelo.

La métrica de selección compara el comando escogido con anotaciones exactas;
una alternativa potencialmente válida que no está etiquetada también puede
contar como incorrecta. No se ha demostrado mediante evaluación funcional
aislada que las propuestas produzcan todos los efectos solicitados.

Consulta los [protocolos, resultados y límites detallados](evaluation/README.md),
el [benchmark de retrieval](evaluation/retrieval_benchmark_v2.json) y la
[comparación bilingüe](evaluation/capacity/bge_ollama_comparison.md).

## Reproducir localmente

Requisitos: Python 3.10 o superior y [`uv`](https://docs.astral.sh/uv/).
Desde la raíz del repositorio:

```bash
uv sync --locked --extra dev
uv run it-shell "List files in a directory"
uv run it-shell "find large log files" --format markdown
```

El primer uso puede requerir descargar el modelo de embeddings configurado.
Para usar el selector local opcional con Ollama:

```bash
ollama pull qwen2.5:1.5b
uv run it-shell "crear los directorios padre que falten en /tmp/reportes" \
  --assistant ollama
```

## Guía para la comisión

La [guía de uso de la demo](docs/lightning_ai_studio.md) explica cómo probar
Baseline, Ollama local y Groq desde la interfaz ya iniciada.

Validaciones y pruebas:

```bash
uv run pytest -q
uv run python -m dataset_builder.corpus.validate_corpus --check
uv run python -m dataset_builder.corpus.audit_sources
```

La suite automatizada cubre componentes y contratos; no ejecuta comandos ni
prueba por sí sola el cumplimiento semántico de cada solicitud. La guía para
usar el servidor MCP está en [docs/mcp_integration_guide.md](docs/mcp_integration_guide.md).

## Corpus, reproducibilidad y licencias

El snapshot actual contiene 30.287 documentos en 14 categorías. El manifiesto
registra conteos y hashes para el corpus y los artefactos de búsqueda. Esta
comprobación de integridad no sustituye la trazabilidad de cada texto fuente:
la revisión histórica exacta del texto utilizado en los vectores BGE no se
puede verificar de forma independiente.

La procedencia y licencia aplicable de todas las fuentes del corpus no están
resueltas. **La publicación pública del corpus y de sus índices permanece
pendiente de la auditoría**; el uso académico no concede por sí mismo permisos
de redistribución. Consulta la [auditoría de procedencia y licencias](docs/auditoria_licencias_corpus.md)
y el [estado del corpus](dataset_builder/corpus/README.md).

El código original está bajo GPL-3.0-or-later. La documentación original del
proyecto está bajo CC BY 4.0, con las exclusiones indicadas en su
[aviso de licencia](docs/LICENSE-DOCUMENTATION.md). Ninguna de esas licencias
se extiende automáticamente al corpus o a material de terceros.

## Documentación relacionada

- [Evaluación y reproducibilidad](evaluation/README.md)
- [Estado técnico del proyecto](docs/estado_proyecto.txt)
- [Arquitectura del motor](semantic_search_engine/README.md)
- [Construcción del corpus e índices](dataset_builder/README.md)
- [Auditoría de licencias del corpus](docs/auditoria_licencias_corpus.md)
