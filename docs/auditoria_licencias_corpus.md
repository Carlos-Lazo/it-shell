# Auditoría de procedencia y licencias del corpus

## Resultado

**Estado: bloqueado para redistribución.** Se identificaron las rutas de
generación y una fuente general para las 14 categorías, pero no se pudo
establecer la procedencia y licencia aplicable a cada registro con la evidencia
que conserva el repositorio. La auditoría no asigna licencias por analogía ni
interpreta que la licencia del crawler cubra el contenido extraído.

El inventario detallado está en
[`dataset_builder/corpus/sources.csv`](../dataset_builder/corpus/sources.csv).
Para reproducir el control:

```bash
uv run python dataset_builder/corpus/audit_sources.py
uv run python dataset_builder/corpus/audit_sources.py --strict
```

El modo estricto debe fallar mientras exista alguna categoría sin procedencia,
licencia o permiso de redistribución verificados.

## Evidencia observada

| Grupo | Evidencia verificable | Información que falta |
|---|---|---|
| 12 categorías Debian | `corpus_generator.py` enumera comandos locales con `compgen -c`, consulta `man <comando>` y extrae texto. El clasificador Go asigna luego la categoría. | Host y fecha exactos, paquetes/versiones instalados, ruta de cada página man, fuente upstream y licencia por registro. El CSV fuente no está versionado y no aporta esa relación. |
| Docker (2.714 registros) | El crawler usa la referencia de Docker CLI y conserva una URL por página; el generador pone esa URL en `example`. El `LICENSE` de la rama actual del repositorio oficial `docker/docs` declara Apache-2.0. | No se registró la revisión descargada. La licencia de la rama actual no demuestra por sí sola los términos de la revisión histórica de cada página ni sus atribuciones. |
| Git (160 registros) | El generador consume `git_commands_list.csv`. | El CSV no retiene URL upstream, versión ni licencia; el generador no puede preservar datos que no existen en sus filas. |

Los CSV de origen están ignorados por Git y no aparecen en el historial de
ninguna rama inspeccionada. El CSV Debian disponible localmente solo conserva
comando, opción y descripción; no identifica el paquete ni el archivo man. El
CSV Git solo conserva comando y descripción. El CSV Docker conserva URLs, pero
no la revisión de los documentos.

La documentación histórica menciona un crawler de Linux man-pages, pero la
cadena de generación de los 14 YAML revisados no demuestra que esa fuente se
haya usado. Por eso no se atribuye contenido a ese proyecto.

## Transformaciones conocidas

- Debian: extrae descripciones, sinopsis y opciones de páginas man locales;
  después clasifica las filas con el vocabulario TF-IDF. La transformación no
  elimina ni registra la procedencia individual de cada texto.
- Docker: extrae descripciones, opciones y enlaces de las páginas de
  referencia de CLI.
- Git: transforma descripciones del CSV en registros YAML; no conserva
  información de origen individual.

El registro `sources.csv` es una matriz de evidencia y estado, no una
certificación legal. Actualmente las 14 filas están como `partial`,
`unverified` y `not_cleared`.

## Consecuencia de distribución

- La licencia GPL-3.0-or-later del proyecto se limita al código original.
- No generar ni distribuir el paquete `it-shell-data`, índices derivados o un
  release que incluya el corpus hasta completar la auditoría.
- El corpus YAML y los artefactos FAISS ya están rastreados en Git. La pausa de
  nuevos paquetes no revoca ni elimina su disponibilidad histórica; no se
  reescribió el historial.
- La publicación en Agensi continúa pausada.

Para desbloquear la distribución se necesita recuperar la revisión exacta y el
origen de cada documento, mapear licencias/atribuciones a nivel de fuente,
añadir los avisos y textos de licencia aplicables y volver a ejecutar el
control estricto. Si esa trazabilidad no puede recuperarse, se debe excluir o
reemplazar el contenido no verificable antes de empaquetar.
