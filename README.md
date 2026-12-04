# IT Shell

### Del lenguaje natural a propuestas de comandos CLI, listas para revisar

IT Shell es un prototipo de asistente que ayuda a descubrir comandos y planificar
tareas de terminal usando solicitudes en lenguaje natural. En lugar de exigir
que el usuario recuerde nombres y opciones, recupera herramientas relevantes,
organiza tareas compuestas en pasos y presenta propuestas con alternativas y
advertencias.

> **Diseñado para mantener a la persona al mando:** IT Shell no ejecuta
> comandos. Sus resultados son sugerencias que deben revisarse antes de usarse;
> la validación reduce algunos errores, pero no garantiza que cada comando sea
> adecuado para todos los entornos.

## Qué aporta

- **Descubrimiento semántico:** busca por intención, no solo por coincidencia
  literal con el nombre del comando.
- **Tareas de varios pasos:** convierte solicitudes compuestas en propuestas
  ordenadas y más fáciles de inspeccionar.
- **Respuestas transparentes:** presenta candidatos, alternativas y señales
  cuando falta información o la recuperación no es suficientemente sólida.
- **Asistencia configurable:** combina un modo determinista con selección
  opcional mediante modelos de lenguaje.
- **Integración:** ofrece una CLI y una interfaz MCP para clientes compatibles.
- **Enfoque seguro:** propone y valida; no ejecuta acciones en el sistema.

## Ejemplo

```bash
uv run it-shell "find files and then compress them"
```

La respuesta propone pasos y comandos para revisar. También puede solicitarse
una salida en Markdown o JSON:

```bash
uv run it-shell "find large log files" --format markdown
uv run it-shell "find large log files" --format json
```

## Resultados experimentales

En un benchmark de retrieval de 160 consultas, el índice semántico FAISS obtuvo
**MRR 0,5377** y **Hit@10 0,8000**. En el mismo benchmark, BM25 obtuvo MRR
0,2408 y Hit@10 0,3125; por eso FAISS se mantiene como configuración
predeterminada.

Una evaluación independiente de selección de comandos en 122 consultas
bilingües registró 39,3% de selecciones correctas con reglas y 54,9% con
Ollama. Esa prueba mide si se eligió el comando etiquetado entre los candidatos;
no valida argumentos ni demuestra la calidad funcional del flujo completo.
Los resultados son experimentales, dependen de sus conjuntos de prueba y no
constituyen una garantía de rendimiento en producción.

Consulta los [protocolos, límites y resultados detallados](evaluation/README.md)
y la [comparación bilingüe](evaluation/capacity/bge_ollama_comparison.md).

## Qué demuestra el proyecto

IT Shell reúne recuperación semántica, planificación, selección asistida por
modelos, validación determinista e integración mediante MCP en una herramienta
de línea de comandos. El proyecto también incluye evaluaciones comparativas de
retrieval y selección, con resultados y limitaciones documentados.

Es un prototipo de investigación y portafolio, no un producto listo para
despliegues críticos. Se recomienda revisar las propuestas y validar su
comportamiento en el entorno previsto antes de utilizarlas.

## Probarlo localmente

Requisitos: Python 3.10 o superior y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run it-shell "List files in a directory"
```

El primer uso puede necesitar descargar el modelo de embeddings configurado.
Para habilitar el selector local opcional con Ollama:

```bash
ollama pull qwen2.5:1.5b
uv run it-shell "crear los directorios padre que falten en /tmp/reportes" \
  --assistant ollama
```

También se puede iniciar la interfaz MCP con `it-shell-mcp`; consulta la
[guía de integración](docs/mcp_integration_guide.md).

## Licencias y datos

El código original está bajo **GPL-3.0-or-later**. La documentación original
del proyecto está bajo **CC BY 4.0**, con las exclusiones descritas en su
[aviso de licencia](docs/LICENSE-DOCUMENTATION.md). El corpus y sus índices
contienen material de terceros y no están cubiertos automáticamente por esas
licencias. Su publicación pública está pendiente de completar la auditoría de
procedencia y derechos; consulta el [estado del corpus](dataset_builder/corpus/README.md).

## Más información

- [Evaluaciones y reproducibilidad](evaluation/README.md)
- [Motor de búsqueda y planificación](semantic_search_engine/README.md)
- [Construcción del corpus e índices](dataset_builder/README.md)
- [Auditoría de procedencia y licencias](docs/auditoria_licencias_corpus.md)
