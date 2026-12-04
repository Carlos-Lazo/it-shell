# Evaluaciones de retrieval — Fase 2

Esta carpeta contiene los benchmarks de retrieval, reranking y búsqueda léxica
o híbrida. Los comandos de esta guía se ejecutan desde la raíz del repositorio.
El conjunto de evaluación principal es `evaluation/evaluation_v2_queries.json`
(160 consultas en inglés).

La línea base determinista y un piloto exploratorio de precisión end-to-end están
documentados en [`precision_baseline_v1.md`](precision_baseline_v1.md). El piloto
no tiene etiquetas adjudicadas ni sustituye el benchmark controlado de retrieval.
El diseño y estado del benchmark end-to-end se describe en
[`precision_benchmark_v1.md`](precision_benchmark_v1.md); sus anotaciones deben
revisarse antes de calcular métricas de calidad del producto.

## Requisitos y artefactos

Los benchmarks usan el entorno virtual del indexer, que debe tener instaladas
las dependencias de evaluación e indexación:

```bash
dataset_builder/indexer/.venv/bin/pip install \
  -r evaluation/requirements.txt \
  -r dataset_builder/indexer/requirements.txt
```

También deben existir estos artefactos locales:

- Índice FAISS: `dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss`
- Aliases FAISS: `dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy`
- Índice BM25: `dataset_builder/indexer/artifacts/bm25_indexs_v2/`
- Corpus: `dataset_builder/corpus/`

Si es necesario reconstruir el índice BM25, desde la raíz:

```bash
PYTHONPATH=. dataset_builder/indexer/.venv/bin/python \
  dataset_builder/indexer/bm25_indexer.py \
  --corpus dataset_builder/corpus \
  --output dataset_builder/indexer/artifacts/bm25_indexs_v2 \
  --threads 4
```

Para probar la representación enriquecida sin modificar el índice histórico
`bm25_indexs_v2`, construí un índice independiente con el comando, hasta 256
caracteres de intención y el ejemplo dentro del campo buscable:

```bash
dataset_builder/indexer/.venv/bin/python \
  dataset_builder/indexer/bm25_indexer.py \
  --corpus dataset_builder/corpus \
  --output dataset_builder/indexer/artifacts/bm25_indexs_v4_enriched \
  --threads 4 \
  --representation enriched
```

La opción `--representation command` conserva el comportamiento anterior. Para
comparar la variante enriquecida sobre Debian 12, solo con development y
validation:

```bash
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/capture_precision_pilot.py \
  --queries evaluation/precision_benchmark_v1.json \
  --config evaluation/debian12_hybrid_enriched_precision.yaml \
  --split development \
  --split validation \
  --output evaluation/precision_benchmark_v1_debian12_hybrid_enriched_devval_iteration_2.json
```

Para ejecución offline, los modelos de Sentence Transformers y Cross-Encoder
deben estar ya disponibles en la caché local. `HF_HUB_OFFLINE=1` y
`TRANSFORMERS_OFFLINE=1` evitan descargas durante el benchmark.

## Baseline FAISS y rerankers

El benchmark oficial de retrieval usa `evaluation/evaluation_v2_queries.json`
(160 consultas). Antes de medir, validá y registrá el snapshot de corpus,
vectores, aliases e índice:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/create_snapshot_manifest.py
```

El manifiesto `evaluation/retrieval_snapshot_v2.json` incluye conteos, hashes
SHA-256 y comprobaciones de alineación de FAISS, BM25 y corpus. Ejecutá el
baseline FAISS sobre el mismo snapshot:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_retrieval.py
```

La recuperación de candidatos usa Top-15 para que el baseline FAISS y BM25
compartan el mismo corte antes de calcular métricas hasta @10. El resultado
queda en `evaluation/retrieval_benchmark_v2.json`. Para generar el tablero HTML:

```bash
dataset_builder/indexer/.venv/bin/python evaluation/visualize_metrics.py
```

El archivo generado es `evaluation/retrieval_metrics_v2.html`.

## Comparación de retrieval para consultas por capacidad

Las consultas revisadas en `evaluation/capacity/plain_source.yaml` pueden
compararse entre FAISS, BM25 y búsqueda híbrida sobre las particiones
`development` y `test`, sin modificar el benchmark histórico ni su snapshot:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/evaluate_capacity_retrieval.py
```

El informe queda en `evaluation/capacity/retrieval_comparison.json`. La
selección de `alpha` ocurre solo con `development`: se prueban 0.25, 0.5 y
0.75, maximizando en orden Hit@10, MRR y nDCG@10; los empates prefieren 0.5.
Después se compara el híbrido seleccionado con FAISS y BM25 en
`test`. La prueba no interviene en la selección. El JSON contiene métricas por
método, partición y categoría, resultados por consulta y hashes de procedencia.

La relevancia se puntúa a nivel de comando: todos los aliases indexados cuyo
comando coincide con el de la capacidad cuentan como relevantes. El índice
BM25 debe corresponder al corpus actual; por defecto se usa
`dataset_builder/indexer/artifacts/bm25_indexs_v2/`.
Ese índice conserva la representación legacy basada en nombres de comando; sus
resultados no deben generalizarse a los índices enriquecidos con intenciones o
frases de búsqueda.

### Comparación de MPNet y BGE-M3 en las capacidades revisadas

Para comparar los dos encoders con las mismas 122 consultas, etiquetas y
universo de aliases, ejecuta:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/compare_capacity_embeddings.py
```

El informe queda en `evaluation/capacity/embedding_model_comparison.json`.
MPNet se filtra al universo de aliases compartidos antes de aplicar el Top-K;
la relevancia se limita también a ese universo. El informe separa
`development` y `test` y muestra métricas en inglés y español dentro de cada
partición. No se seleccionan parámetros usando `test`.

Los índices pueden tener dimensiones distintas: MPNet usa 768 y BGE-M3 1024;
cada consulta se codifica con el encoder correspondiente a su índice. Aunque
los aliases BGE coinciden con el subconjunto compartido, el artefacto de
vectores BGE no registra hashes de los textos fuente. Por eso no puede
confirmarse de forma independiente que sus embeddings se generaron a partir de
la revisión exacta del corpus actual; el JSON deja constancia de esta
limitación.

### Comparación BGE-M3 + reglas frente a BGE-M3 + Ollama

Este primer benchmark aísla la selección de candidatos: ambos métodos reciben
exactamente los mismos resultados de retrieval BGE-M3 para la consulta original,
con `top-k=15`, etiquetas y umbral fijos. `rules` elige el candidato elegible de
mayor rango; Ollama selecciona dentro del mismo conjunto. Se excluyen
deliberadamente la reformulación de consultas, el análisis de pasos y la
generación de explicaciones para atribuir diferencias solo al selector.

Con Ollama local disponible y `qwen2.5:1.5b` descargado:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/compare_bge_ollama.py
```

Los informes quedan en `evaluation/capacity/bge_ollama_comparison.json` y
`evaluation/capacity/bge_ollama_comparison.md`. Hit@k/MRR y cobertura de
candidatos son compartidos por diseño; la métrica comparativa es la exactitud
del comando seleccionado, desglosada por partición e idioma. El informe también
registra latencia del selector, llamadas/fallbacks de Ollama, digest del modelo
y hashes del índice, aliases, corpus y consultas. El test se evalúa una vez con
configuración fija y no se usa para elegir parámetros. La selección se puntúa
por comando: no valida completamente los argumentos ni ejecuta propuestas. Se
guarda un checkpoint reanudable durante la ejecución y se elimina al completar
exitosamente.

El benchmark falla explícitamente si Ollama/modelo no están disponibles o el
índice no es BGE-M3 de 1024 dimensiones; no sustituye Ollama por el mock. La
procedencia BGE tiene una limitación: el archivo de vectores no registra hashes
de los textos fuente y no permite identificar de manera independiente su
revisión exacta.

#### Resultados de la ejecución actual

En las 122 consultas, la selección por reglas acertó 48 (39,3 %) y Ollama
acertó 67 (54,9 %), una diferencia de +15,6 puntos porcentuales. En el test
fijo de 36 consultas, las cifras fueron 10/36 (27,8 %) y 16/36 (44,4 %),
respectivamente. El retrieval compartido alcanzó Hit@15 de 84,4 % y MRR de
0,524; estos valores no miden una diferencia entre selectores. La latencia
media total reportada fue 7,22 s para reglas y 20,45 s para Ollama.

Se registró una llamada de fallback entre las 122 consultas: `networking.tar::3`
(development, inglés). La llamada no produjo una selección válida y se conservó
el primer candidato elegible (`mksquashfs`), que no coincide con la etiqueta
`tar`; este caso cuenta como selección incorrecta en el resultado de Ollama.
El informe no conserva la causa de ese error, por lo que no se atribuye a un
fallo específico del modelo o del servicio. Las métricas completas, los
desgloses por idioma/partición y la procedencia están en el informe JSON y
Markdown indicados arriba. Estos resultados describen esta muestra y no validan
la corrección integral de argumentos ni la ejecución segura de comandos.

### Evaluación de selección estructurada

El protocolo estructurado actual (v7) hace retrieval en Python y entrega los
candidatos al proveedor elegido en una única llamada con respuesta JSON. El
modelo devuelve `selected_index` y `explanation`; el programa valida el índice y
obtiene el comando canónico del corpus. No hay tool-calling ni reintentos de
razonamiento. Si el proveedor falla, el JSON no cumple el esquema o el índice no
está en rango, se conserva el primer candidato y se registra una causa de
fallback. `--candidate-count` controla la cantidad de candidatos; el valor por
defecto es 5.

El evaluador puede ejecutar la propuesta canónica en Bubblewrap. Si se solicita
un sandbox real y Bubblewrap o sus namespaces no están disponibles, la
evaluación falla; no degrada silenciosamente a un directorio temporal.
`--no-sandbox` permite medir solo la selección, sin intentar ejecutar el comando.

El informe separa la exactitud del alias/comando seleccionado de la del
comando propuesto (ambas a nivel del nombre base, no de sus argumentos).
Se reportan por separado: validez de la respuesta JSON, alias válido dentro de
los candidatos, exactitud del modelo solo cuando selecciona sin fallback,
exactitud del fallback, exactitud global, causa de fallback y latencia. El
símbolo de consola refleja solo el acierto del comando contra la etiqueta.

#### Resultado de cierre: Qwen 3B con retrieval denso

La corrida completa de Qwen 3B con Top-10, sin sandbox, evaluó 122 consultas:

| Métrica | Resultado |
|---|---:|
| Acierto total | 73/122 (59,8 %) |
| Acierto en test | 19/36 (52,8 %) |
| JSON válido | 119/122 (97,5 %) |
| Fallback | 3/122 (2,5 %) |
| Latencia media | 85,65 s/query |

Informe: [`structured_qwen_3b_no_sandbox_full.md`](capacity/structured_qwen_3b_no_sandbox_full.md).
El resultado es una evaluación de selección, no una validación de argumentos ni
de cumplimiento funcional.

El experimento RRF obtuvo 55/86 (63,9 %) en development y 17/36 (47,2 %) en
test; combinado, 72/122 (59,0 %). No supera la línea densa (73/122, 59,8 %;
19/36, 52,8 % en test), por lo que no se adopta como retrieval predeterminado.
Informes: [`development`](capacity/structured_qwen_3b_hybrid_rrf_development_local.md)
y [`test`](capacity/structured_qwen_3b_hybrid_rrf_test_local.md).

La comparación completa de los dos modelos 1.5B queda fuera del alcance actual.
Los pilotos de 12 consultas son exploratorios; no permiten declarar un ganador.
El siguiente hito de evaluación es correr Gemini en vivo con el mismo retrieval,
protocolo y conjunto de consultas usado para Ollama.

#### Proveedores externos y evaluación funcional con juez

El evaluador acepta Ollama y proveedores externos soportados por LiteLLM. Para
Gemini se puede usar `--provider gemini --model gemini-3.8-flash`; para otros
proveedores, `--provider litellm --model proveedor/modelo` (por ejemplo,
`openai/gpt-4o`). La clave se lee desde una variable de entorno y nunca se
escribe en el reporte. `--api-base` es opcional para endpoints personalizados.
Los proveedores/modelos fuera del catálogo LiteLLM requieren un adaptador. Para
Gemini, ante HTTP 503 se prueban hasta cinco solicitudes por modelo, esperando
1, 2, 4 y 8 segundos entre intentos. El orden predeterminado es
`gemini-3.8-flash`, `gemini-3.1-flash-lite` y `gemini-4-hydrogen`; si se
configura otro modelo principal, ese va primero y se omite de los respaldos si
aparece repetido. Ante HTTP 429 se cambia inmediatamente al siguiente modelo,
sin reintentar el modelo cuya cuota se agotó. Otros proveedores LiteLLM
reintentan cinco veces el mismo modelo ante HTTP 503. Los errores distintos de
503/429 no activan failover. El reporte registra el modelo usado por consulta y
el total de solicitudes al proveedor.

El reporte estructurado incluye una traza por consulta: contexto y criterios
de aceptación de la capacidad, candidatos recuperados, salida del modelo,
validaciones y resultado observable del sandbox. Los criterios proceden de
`plain_source.yaml`; no se registra razonamiento interno del modelo. El
contenido de la consulta y la traza pueden contener datos sensibles: revisalos
antes de enviarlos a un proveedor externo.

Ejemplo de corrida de desarrollo con Gemini:

```bash
PYTHONPATH=. dataset_builder/indexer/.venv/bin/python \
  evaluation/evaluate_react_pipeline.py \
  --provider gemini \
  --model gemini-3.8-flash \
  --api-key-env GEMINI_API_KEY \
  --partition development \
  --output evaluation/capacity/gemini_development.json \
  --markdown-output evaluation/capacity/gemini_development.md
```

Luego se puede pedir una evaluación post-hoc de esas trazas:

```bash
PYTHONPATH=. dataset_builder/indexer/.venv/bin/python \
  evaluation/evaluate_functional_judge.py \
  --input-report evaluation/capacity/gemini_development.json \
  --provider gemini \
  --model gemini-3.8-flash \
  --api-key-env GEMINI_API_KEY \
  --partition development \
  --output evaluation/capacity/gemini_functional_judgement.json
```

Para el juez se puede elegir un proveedor distinto del evaluado, usando
`--provider litellm`, `--model proveedor/modelo` y `--api-key-env`. El juez
devuelve una valoración estructurada por criterio, pero no es una verdad de
referencia: debe calibrarse contra revisión humana. `verified_success` requiere
evidencia funcional observable; un código de salida 0 por sí solo no alcanza.
Con Ollama, el juez permite configurar el límite de salida por consulta con
`--max-output-tokens` (1024 por defecto), porque la evidencia por criterio
requiere más salida que la selección normal de un comando. La evidencia y el
resumen se mantienen concisos para reducir el riesgo de truncar el JSON. El
script reconcilia el resultado del modelo con el sandbox: un timeout produce
`inconclusive`; un comando no exitoso con un error explícito en `stderr` produce
`failed`, y sin ese error queda `inconclusive`. En ambos casos los criterios
individuales quedan `inconclusive`. `verified_success` requiere ejecución
exitosa, todos los criterios satisfechos y que el informe indique
`acceptance_criteria_status: automatically_evaluated`. El resultado original
del modelo, sus estados por criterio y el motivo de cualquier ajuste se
conservan en cada juicio. Si el modelo devuelve una cantidad o estructura
incorrecta de resultados por criterio, estos se guardan como `inconclusive` y el
juez continúa con las demás consultas.

#### Comparación opcional futura: modelos 1.5B

Si luego se decide completar esa comparación, primero se puede correr un piloto
de 12 consultas por modelo, con archivos distintos de los resultados ReAct:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/evaluate_react_pipeline.py \
  --model qwen2.5:1.5b \
  --limit 12 \
  --output evaluation/capacity/structured_qwen_1_5b_pilot.json \
  --markdown-output evaluation/capacity/structured_qwen_1_5b_pilot.md

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/evaluate_react_pipeline.py \
  --model qwen2.5-coder:1.5b \
  --limit 12 \
  --output evaluation/capacity/structured_coder_1_5b_pilot.json \
  --markdown-output evaluation/capacity/structured_coder_1_5b_pilot.md
```

Revisá que ambos pilotos tengan respuestas JSON válidas, alias seleccionados
solo dentro de los candidatos y sin fallbacks por formato/alias. Si el contrato
se sostiene en los 12 casos, corré el benchmark completo (122 consultas) con
estos comandos:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/evaluate_react_pipeline.py \
  --model qwen2.5:1.5b \
  --output evaluation/capacity/structured_qwen_1_5b_evaluation.json \
  --markdown-output evaluation/capacity/structured_qwen_1_5b_report.md

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/evaluate_react_pipeline.py \
  --model qwen2.5-coder:1.5b \
  --output evaluation/capacity/structured_coder_1_5b_evaluation.json \
  --markdown-output evaluation/capacity/structured_coder_1_5b_report.md
```

Los checkpoints se guardan tras cada consulta y solo se reanudan si coinciden
modelo/digest, corpus, índice, consultas y protocolo. Repetí el mismo comando
tras una interrupción; no reutilices checkpoints de protocolo v4. Para cambiar
el endpoint o el timeout por solicitud, usa `--ollama-url` o `--model-timeout`.

**Límite funcional:** el reporte distingue si el comando propuesto terminó con
código 0 dentro de Bubblewrap. No interpreta automáticamente los criterios de
aceptación en lenguaje natural de `plain_source.yaml`; exit code 0 no prueba que
el resultado cumpla el objetivo, que los argumentos sean correctos ni que el
comando sea funcionalmente adecuado. Los criterios deben convertirse en
aserciones y fixtures explícitos antes de publicar una tasa de cumplimiento
funcional.

#### Resultados históricos de ReAct con tool-calling (protocolo v4)

Las dos ejecuciones completas usaron Ollama 0.40.13, Bubblewrap y las mismas
122 consultas (86 development, 36 test), el mismo índice y corpus. Los informes
con los datos por consulta y la procedencia son:
[`react_1_5b_report.md`](capacity/react_1_5b_report.md) /
[`react_1_5b_evaluation.json`](capacity/react_1_5b_evaluation.json) y
[`react_coder_1_5b_report.md`](capacity/react_coder_1_5b_report.md) /
[`react_coder_1_5b_evaluation.json`](capacity/react_coder_1_5b_evaluation.json).

| Modelo | Comando correcto | Test | Fallback | Sandbox final exit 0 | Latencia media |
|---|---:|---:|---:|---:|---:|
| `qwen2.5:1.5b` | 58/122 (47,5 %) | 13/36 (36,1 %) | 115/122 (94,3 %) | 24/122 (19,7 %) | 104,30 s |
| `qwen2.5-coder:1.5b` | 56/122 (45,9 %) | 12/36 (33,3 %) | 120/122 (98,4 %) | 27/122 (22,1 %) | 94,61 s |

El alto fallback es el hallazgo principal: la exactitud total describe sobre
todo el fallback determinista BGE Top-1, no una comparación limpia de la
capacidad de razonamiento de los dos SLM. En el registro de consola aparecen
llamadas a herramientas inexistentes (por ejemplo, `ss` o `hostname`),
argumentos con tipos incompatibles con el esquema y respuestas que no contienen
un objeto JSON de llamada válido o que concatenan varias llamadas. `smolagents`
reintenta hasta agotar los pasos; la respuesta final suele no contener el campo
`Comando:` requerido por el agente y entonces se activa el fallback. El JSON
guarda la causa final del fallback, pero no siempre la primera excepción de
parseo; el registro de consola aporta ejemplos del fallo de protocolo.

En la consola, `✓`/`✗` indican exclusivamente acierto/error del comando base
frente a la etiqueta de referencia; no indican éxito de sandbox. Por ejemplo,
una línea puede mostrar `✓` junto a `sandbox_exit=1`. Además, el promedio de
pasos cuenta entradas de `agent.memory.steps` y puede incluir pasos internos o
de recuperación: no debe interpretarse como promedio de llamadas válidas a
herramientas ni compararse directamente con `max_steps=3`.

Como contexto, la comparación previa aislada de BGE-M3 + Ollama obtuvo
67/122 (54,9 %) y 16/36 (44,4 %) en test. No es una comparación estrictamente
equivalente: aquel benchmark medía selección dentro de un conjunto fijo de
candidatos, mientras ReAct incluye llamadas a herramientas, formato de
respuesta y fallback. Los resultados actuales no permiten concluir que el
modelo Coder sea mejor; Qwen general queda ligeramente por encima en exactitud
de comando, con una tasa de fallback algo menor, pero ambos modelos muestran
una falla severa de integración con el protocolo de herramientas.

#### Piloto del juez funcional Qwen 3B

El piloto ordenado de 10 tareas
(`capacity/qwen3b_judgement_smoke_10_ordered.json`) terminó con 6 resultados
`failed`, 3 `inconclusive` y 1 `plausible_unverified`; no hubo ningún
`verified_success`. En 8/10 tareas la respuesta del juez no respetó la cantidad
o forma requerida de resultados por criterio. El código conserva esas
respuestas como evidencia diagnóstica y las marca `inconclusive`, pero este
piloto no valida el juez ni permite publicar una tasa de cumplimiento funcional.

La suite automatizada de IT Shell no sustituye la revisión de las tareas ni
convierte las anotaciones del juez en ground truth. Para reportar cumplimiento
funcional se necesitan criterios convertidos en aserciones verificables y
revisión humana de los casos no automatizables.

`evaluate_reranker.py` evalúa a la vez FAISS puro y un Cross-Encoder sobre los
candidatos iniciales. El JSON generado contiene `baseline_summary` y
`reranked_summary`; por eso la ejecución MiniLM también proporciona las métricas
del baseline que usa el informe consolidado.

Se usa `--initial-top-k 15` para mantener la configuración evaluada. Cada modelo
se guarda en un archivo independiente:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_reranker.py \
  --queries evaluation/evaluation_v2_queries.json \
  --corpus dataset_builder/corpus \
  --index dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss \
  --aliases dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy \
  --initial-top-k 15 \
  --cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output evaluation/reranker_benchmark_v2_top15.json
```

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_reranker.py \
  --queries evaluation/evaluation_v2_queries.json \
  --corpus dataset_builder/corpus \
  --index dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss \
  --aliases dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy \
  --initial-top-k 15 \
  --cross-encoder cross-encoder/stsb-distilroberta-base \
  --output evaluation/reranker_benchmark_distilroberta.json
```

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_reranker.py \
  --queries evaluation/evaluation_v2_queries.json \
  --corpus dataset_builder/corpus \
  --index dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss \
  --aliases dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy \
  --initial-top-k 15 \
  --cross-encoder BAAI/bge-reranker-base \
  --output evaluation/reranker_benchmark_bge.json
```

## BM25 con Pyserini/Lucene

La ejecución compara BM25 con FAISS dentro del mismo benchmark y exporta ambas
mediciones al JSON:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_bm25_hybrid.py \
  --mode bm25 \
  --queries evaluation/evaluation_v2_queries.json \
  --corpus dataset_builder/corpus \
  --bm25-index dataset_builder/indexer/artifacts/bm25_indexs_v2 \
  --faiss-index dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss \
  --aliases dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy \
  --initial-top-k 15 \
  --output evaluation/bm25_benchmark_v2_top15.json
```

## Búsqueda híbrida BM25 + dense

`--alpha 0.5` da el mismo peso a las puntuaciones normalizadas de BM25 y FAISS.
El nombre de salida debe ser `hybrid_benchmark_top15.json` para que
`compare_all.py` lo tome como artefacto preferido:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
dataset_builder/indexer/.venv/bin/python evaluation/evaluate_bm25_hybrid.py \
  --mode hybrid \
  --alpha 0.5 \
  --queries evaluation/evaluation_v2_queries.json \
  --corpus dataset_builder/corpus \
  --bm25-index dataset_builder/indexer/artifacts/bm25_indexs_v2 \
  --faiss-index dataset_builder/indexer/artifacts/all-mpnet-base-v2/index.faiss \
  --aliases dataset_builder/indexer/artifacts/all-mpnet-base-v2/aliases.npy \
  --initial-top-k 15 \
  --output evaluation/hybrid_benchmark_v2_top15.json
```

## Generación del informe comparativo completo

Después de ejecutar los benchmarks, genera la tabla Markdown y el JSON unificado:

```bash
python3 evaluation/compare_all.py
```

Para validar las entradas y ver la tabla sin sobrescribir los informes:

```bash
python3 evaluation/compare_all.py --dry-run
```

Los resultados quedan en:

- `evaluation/comparative_table.md`: tabla comparativa compacta.
- `evaluation/comparative_all.json`: métricas, latencias y marca de comparabilidad.
- `evaluation/conclusiones_fase_2.txt`: interpretación y decisión para cerrar la fase.

Todas las evaluaciones nuevas deben usar `evaluation/evaluation_v2_queries.json`
y un snapshot registrado. Los artefactos BM25 e híbrido existentes son
resultados históricos; para compararlos con el baseline actual, repetí sus
evaluaciones con el mismo snapshot de corpus, índices, aliases y relevancias.

## Benchmark de precisión end-to-end — Debian 12

La captura de precisión usa únicamente las 12 categorías de comandos del corpus
Debian 12. Docker y Git se mantienen en el corpus y en los índices, pero se
excluyen de esta ejecución y deben medirse como dominios separados. La
configuración dedicada valida además que el índice, aliases y corpus locales
existan:

```bash
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/capture_precision_pilot.py \
  --queries evaluation/precision_benchmark_v1.json \
  --config evaluation/debian12_precision.yaml \
  --output evaluation/precision_benchmark_v1_debian12_baseline.json
```

El capturador rechaza una configuración cuyo `allowed_categories` no coincida
con el dominio declarado por el benchmark. Las anotaciones siguen pendientes de
revisión humana, por lo que la captura no debe interpretarse como métricas de
calidad adjudicadas. El procedimiento completo está en
[`precision_benchmark_v1.md`](precision_benchmark_v1.md).

## Prueba de frases de búsqueda curadas para BM25

La prueba añade paráfrasis breves a siete aliases Debian, sin editar el corpus ni
añadirlas a las descripciones largas de los manuales. Las frases están en
[`bm25_search_phrases_debian12.json`](bm25_search_phrases_debian12.json).
Construí un índice independiente `bm25_indexs_v5_curated`, preservando las
versiones anteriores:

```bash
PYTHONPATH=. dataset_builder/indexer/.venv/bin/python \
  dataset_builder/indexer/bm25_indexer.py \
  --corpus dataset_builder/corpus \
  --output dataset_builder/indexer/artifacts/bm25_indexs_v5_curated \
  --threads 4 \
  --representation curated \
  --search-phrases evaluation/bm25_search_phrases_debian12.json
```

La configuración híbrida de prueba está en
[`debian12_hybrid_curated_precision.yaml`](debian12_hybrid_curated_precision.yaml).
Para reproducir solo development y validation, excluyendo holdout:

```bash
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/capture_precision_pilot.py \
  --queries evaluation/precision_benchmark_v1.json \
  --config evaluation/debian12_hybrid_curated_precision.yaml \
  --split development \
  --split validation \
  --output evaluation/precision_benchmark_v1_debian12_hybrid_curated_devval_iteration_1.json
```

La captura registra los hashes del índice y del archivo de frases, y no produce
métricas de precisión hasta que las etiquetas sean adjudicadas.

## Generar paráfrasis con Ollama

El generador lee YAML del corpus, consulta Ollama registro por registro y guarda
un JSON por archivo YAML, con el mismo nombre base y el formato
`alias: [frases]`. Por defecto usa el corpus reducido
`dataset_builder/corpus/ollama_corpus`, el modelo `qwen2.5:3b` y escribe los
resultados en `evaluation/ollama/corpus_paraphrases/` (por ejemplo,
`filesystem.yaml` produce `filesystem.json`). Primero conviene probar una
muestra pequeña:

```bash
python3 evaluation/ollama/generate_paraphrases_.py --limit 10
```

Para continuar luego con los registros restantes, sin repetir los aliases ya
guardados:

```bash
python3 evaluation/ollama/generate_paraphrases_.py --resume
```

Las respuestas inválidas y los timeouts de red se reintentan dos veces con una
pausa creciente; `--retries` permite cambiar el número de intentos y `--timeout`
el límite en segundos por petición. Cada alias se guarda inmediatamente en su
JSON, para que un corte no haga perder el último bloque. Si se agotan los
reintentos por timeout/conexión, el alias y el error se guardan en un archivo
lateral como `filesystem.errors.json` y el proceso se detiene. Al volver a
ejecutar con `--resume`, se saltean los aliases completados y se reintenta el
primero que quedó pendiente.

Se pueden indicar otro archivo o directorio YAML, modelo y salida con
`--corpus`, `--model` y `--output-dir`. La generación es local, pero las frases
producidas deben revisarse antes de usarlas en un índice o benchmark; los
archivos generados no modifican el corpus ni las frases curadas. La generación
de paráfrasis es opcional y no es requisito para el cierre de la evaluación
Qwen 3B descrita arriba.

Si el nodo no tiene Ollama disponible, `--manage-ollama` permite que Python
descargue el binario oficial en una caché de usuario, inicie el servicio y
descargue el modelo. Requiere que el nodo permita descargas externas y ejecución
de binarios en el espacio del usuario. Si el servidor devuelve un error HTTP,
el HTML corresponde a la respuesta del servidor/proxy, no a un error de sintaxis
Python. El mensaje muestra el código HTTP, tipo de contenido y URL, omitiendo el
cuerpo de la página para evitar volcados extensos.

El modelo recibe solo el campo `intent`; `command` y `example` no se envían,
para que las variantes sean paráfrasis de la intención y no del ejemplo de CLI.
`--resume` continúa cada categoría desde su JSON y conserva los aliases ya
generados. Para regenerarlos desde cero, usá otro `--output-dir`.

## Índice BM25 enriquecido con paráfrasis de Ollama

Para medir el efecto de las paráfrasis sin cambiar la representación base,
construí dos índices independientes sobre el mismo corpus Debian 12:

- `enriched`: comando + intención (hasta 256 caracteres) + ejemplo.
- `enriched_paraphrases`: el mismo contenido, más las paráfrasis de cada alias.

Prepará el corpus filtrado desde la raíz del repositorio:

```bash
mkdir -p /tmp/it-shell-corpus-debian12
find dataset_builder/corpus -maxdepth 1 -type f -name '*.yaml' \
  ! -name 'docker.yaml' ! -name 'git.yaml' \
  -exec cp {} /tmp/it-shell-corpus-debian12/ \;
```

El directorio resultante contiene los 12 YAML Debian, sin Docker ni Git. El
corpus y los dos archivos de paráfrasis deben estar disponibles en el cluster:
[`filesystem.json`](ollama/corpus_paraphrases_intent_only/filesystem.json) y
[`networking.json`](ollama/corpus_paraphrases_intent_only/networking.json).
Las listas vacías se aceptan como abstenciones; las frases repetidas dentro de
un alias se deduplican conservando el orden. Para las categorías incluidas en
los archivos JSON, el indexador comprueba que todos los aliases del corpus
tengan una entrada y que no existan aliases desconocidos.

Desde la raíz del repositorio, construí los índices en directorios nuevos:

```bash
PYTHONPATH=. python dataset_builder/indexer/bm25_indexer.py \
  --corpus /tmp/it-shell-corpus-debian12 \
  --output /ruta/indices/bm25_debian12_enriched_base \
  --threads 4 \
  --representation enriched

PYTHONPATH=. python dataset_builder/indexer/bm25_indexer.py \
  --corpus /tmp/it-shell-corpus-debian12 \
  --output /ruta/indices/bm25_debian12_enriched_paraphrases \
  --threads 4 \
  --representation enriched_paraphrases \
  --search-phrases \
    evaluation/ollama/corpus_paraphrases_intent_only/filesystem.json \
    evaluation/ollama/corpus_paraphrases_intent_only/networking.json
```

No se regeneran embeddings ni FAISS. Conservá las rutas de salida separadas y
registrá los hashes del corpus y de ambos JSON junto con los resultados para
que la comparación sea reproducible.

## Comparar índices BM25 con y sin paráfrasis

Con los dos índices construidos, ejecutá la comparación pareada para las 16
consultas de `filesystem` y las 16 de `networking`. Reporta BM25 puro y, como
resultado secundario, BM25+FAISS (`alpha=0.5`), con métricas por categoría,
deltas por consulta y hashes de los índices/corpus:

```bash
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
  dataset_builder/indexer/.venv/bin/python evaluation/compare_bm25_paraphrases.py \
  --corpus /tmp/it-shell-corpus-debian12 \
  --base-index dataset_builder/indexer/artifacts/bm25_debian12_enriched_base_lucene9 \
  --paraphrase-index dataset_builder/indexer/artifacts/bm25_debian12_enriched_paraphrases_lucene9 \
  --output evaluation/bm25_paraphrase_comparison_debian12.json
```

El benchmark no modifica los índices ni usa el holdout de precisión end-to-end.
Con 16 consultas por categoría, los resultados son exploratorios y no bastan
por sí solos para afirmar una mejora general.

## Pruebas funcionales de índices

Con los artefactos requeridos ya creados, se pueden ejecutar las pruebas de
BM25 y del buscador híbrido:

```bash
dataset_builder/indexer/.venv/bin/python -m pytest tests/test_bm25.py -v
dataset_builder/indexer/.venv/bin/python -m pytest tests/test_hybrid.py -v
```
