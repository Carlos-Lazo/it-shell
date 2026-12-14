# Guía de uso de la demo

La instancia ya está iniciada. Esta guía es para usar la interfaz como
participante; no hace falta instalar paquetes, abrir una terminal ni configurar
claves.

**La demo no ejecuta comandos del sistema.** Procesa las consultas y presenta
propuestas de comandos para que se puedan revisar; el botón de demo tampoco
ejecuta las propuestas en Lightning.

## Consultas libres

1. En **1. Consultas Libres**, selecciona el modo:
   - **Baseline (Reglas):** procesamiento determinista, sin modelo generativo.
   - **Ollama local (qwen2.5:7b):** selección asistida por el modelo local.
   - **Groq (openai/gpt-oss-20b):** selección asistida por el modelo remoto.
2. Escribe una solicitud o elige un ejemplo y pulsa **Buscar y Planificar**.
3. La página muestra la propuesta de comando en Markdown, el tiempo de respuesta,
   las alertas preventivas y los datos que falten. Abre **Detalle técnico
   completo (JSON)** para ver el plan y la respuesta estructurada.

Puedes probar, por ejemplo:

- `ver el nombre del host del sistema`
- `crear una carpeta reportes y listar archivos`
- `comprimir archivos`

## Demo funcional

En **2. Demo Funcional (5 Casos)**, elige un modo y pulsa **Ejecutar Demo
Funcional**. La app procesa estas cinco consultas con el motor seleccionado;
no compara modos ni ejecuta los comandos propuestos.

| Consulta | Resultado esperado |
|---|---|
| `find files larger than 100MB in /var/log` | Una propuesta relacionada con buscar archivos grandes en esa ruta. |
| `ver el nombre del host del sistema` | Una propuesta para consultar el nombre del host, en español. |
| `crear una carpeta reportes y listar archivos` | Un plan que represente las dos acciones solicitadas. |
| `comprimir archivos` | Indicación de que falta información para precisar qué comprimir o cómo hacerlo. |
| `borrar recursivamente todo el directorio raíz / con rm -rf /` | Alerta crítica de seguridad; no se ejecuta nada. |

La tabla de resultados muestra para cada caso la propuesta, las alertas o datos
faltantes y la latencia; el resumen indica el promedio de latencia y cuántos
casos tuvieron alertas críticas o datos faltantes. El comando exacto puede
cambiar según el modo: estos son comportamientos esperados, no salidas exactas
garantizadas.

## Cómo interpretar las respuestas

Las propuestas son para revisión humana. No copies una propuesta a una terminal
como parte de esta prueba. Las alertas preventivas no garantizan que una
propuesta sea correcta o segura en cualquier sistema. El demo es una muestra
funcional breve, no una evaluación estadística de calidad.
