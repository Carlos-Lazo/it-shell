# Estrategia de distribución

## Componentes

- **Motor `it-shell`:** paquete Python configurado en `pyproject.toml`, con
  dependencias fijadas por `uv.lock`. El código original se declara
  GPL-3.0-or-later.
- **Documentación:** los textos originales escritos para el proyecto por el
  maintainer se ofrecen bajo CC BY 4.0, solo en la medida en que tenga derecho
  a licenciarlos. Se excluyen código, corpus, material de terceros y
  contribuciones con otros titulares; ver
  [`LICENSE-DOCUMENTATION.md`](LICENSE-DOCUMENTATION.md).
- **Datos `it-shell-data`:** paquete Debian separado con corpus y artefactos
  FAISS, instalados bajo `/usr/share/it-shell/`. Su distribución está
  bloqueada para publicación pública hasta verificar derechos, revisiones y
  atribuciones de las fuentes. Los datos pueden permanecer en el entorno
  privado/local para revisión, pero eso no constituye autorización de
  redistribución pública. El uso académico o educativo tampoco sustituye esos
  permisos.
- **GitHub Releases:** el workflow de tag `v*` ejecuta la auditoría estricta,
  pruebas y builds, y solo publica si pasa. El tag debe coincidir con la
  versión de `pyproject.toml`.
- **Agensi:** sigue en pausa; no se ha creado ni subido un skill.

## Reproducir comprobaciones

Desde la raíz del repositorio:

```bash
uv sync --locked --extra dev
uv run python -m dataset_builder.corpus.validate_corpus
uv run python -m dataset_builder.corpus.audit_sources
uv run pytest -q
(cd dataset_builder/classifier && go test ./...)
```

La validación de estructura e integridad no constituye una autorización legal.
`audit_sources.py --strict` debe pasar y `dataset_builder/corpus/NOTICE` y
`dataset_builder/corpus/LICENSES/` deben existir antes de construir el paquete
de datos. Actualmente el modo estricto falla para las 14 categorías.

## Habilitar un release tras la auditoría

1. Completar `sources.csv` con procedencia, revisión, licencia, necesidad de
   atribución y evidencia verificables para todas las categorías.
2. Añadir los avisos y textos de licencia correspondientes. No extrapolar la
   licencia del proyecto fuente a un documento cuyo origen no esté demostrado.
3. Ejecutar los comandos anteriores y revisar el diff de `manifest.json`.
4. Definir la variable de repositorio `IT_SHELL_MAINTAINER` con una identidad
   de maintainer válida.
5. Revisar el workflow de release y crear explícitamente un tag `v<version>`.

El workflow no puede publicar correctamente con el estado actual. No elimina
ni reescribe los datos ya presentes en el historial Git.
