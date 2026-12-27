# Fragmentación y recuperación en sistemas RAG aplicados a la normativa universitaria peruana

Datos y código de la tesis de Fernando Raúl Espinar Fabián (Ingeniería de Sistemas e Informática, Universidad Tecnológica del Perú).

El estudio evalúa cómo influyen el tamaño del fragmento, el solapamiento y el número de fragmentos recuperados (k) en un asistente RAG construido con `file_search` de OpenAI sobre reglamentos de tres universidades públicas: UNMSM, UNI y UNAC.

> **Estado: en curso.** El corpus está congelado. El banco de preguntas aún no ha sido validado por las universidades y puede cambiar. El experimento no se ha ejecutado, así que este repositorio no contiene resultados.

## Contenido

| Ruta | Qué es |
|---|---|
| `inventario_documentos.csv` | Los 18 documentos del corpus y los 2 excluidos, con su enlace oficial y la huella SHA-256 del PDF |
| `corpus_congelado_v2_2026-12-14/` | Los 18 textos limpios (180 018 tokens), con manifiesto y huellas |
| `predominio_estructural.csv` | Proporción de tokens articulados, tabulares y procedimentales de cada documento |
| `banco_preguntas/banco_aprobado.csv` | 210 preguntas: 180 con soporte normativo y 30 sin él |
| `preprocesamiento/` | Descarga de los PDF, extracción del texto y limpieza |
| `experimento/` | Ejecución, evaluación, matriz de trazabilidad y análisis |
| `docs/diccionario_de_datos.xlsx` | Significado de cada columna de los archivos de salida |
| `figuras/` | Flujogramas de la investigación |

Los CSV del inventario y del banco usan punto y coma (`;`) como separador; los demás, coma.

## Diseño

| Factor | Niveles |
|---|---|
| Tamaño del fragmento (tokens) | 200, 400, 800, 1600 |
| Solapamiento | 0 %, 25 %, 50 % |
| k | 3, 5, 10 |

Son 36 configuraciones, 12 almacenes vectoriales y 22 680 generaciones previstas (210 preguntas × 36 configuraciones × 3 repeticiones).

## Banco de preguntas

Cada pregunta con soporte lleva la respuesta de referencia, el pasaje literal y sus posiciones de inicio y fin, en caracteres, dentro del texto congelado. Las preguntas sin soporte son de dos subtipos: en el A, la información no está en ningún documento; en el B, está en el de otra universidad.

Las preguntas se redactaron con asistencia de un modelo de lenguaje y el autor las revisó. La columna `origen` indica cuáles reescribió.

## Uso

Requiere Python 3.12 o posterior. Los comandos se ejecutan desde la carpeta principal del repositorio.

```
pip install -r requirements.txt
```

**Probar todo sin gastar ni usar una clave.** Usa respuestas simuladas, que no son datos del estudio:

```
python experimento/probar_todo.py --raiz .
```

**Rehacer el corpus desde los PDF.** Algunos enlaces pueden dejar de funcionar; el inventario guarda la huella de cada PDF para comprobar que sea el mismo:

```
python preprocesamiento/descargar_corpus.py
python preprocesamiento/extraer_pdf.py --entrada pdfs --salida corpus_raw --layout --tablas --quitar-firmas
python preprocesamiento/corregir_tablas_por_columnas.py --entrada pdfs --salida corpus_raw
python preprocesamiento/limpieza_corpus.py --entrada corpus_raw --salida corpus_clean --recortar-preliminares
```

**Ejecutar el experimento.** Tiene costo y requiere una clave propia en la variable de entorno `OPENAI_API_KEY` (las demás variables están en `.env.example`):

```
python experimento/ejecutar_experimento.py verificar --raiz .
python experimento/ejecutar_experimento.py crear-almacenes --raiz . --salida experimento/experiment_raw_data.csv
python experimento/ejecutar_experimento.py piloto --raiz . --salida experimento/experiment_raw_data.csv
python experimento/ejecutar_experimento.py ejecutar --raiz . --salida experimento/experiment_raw_data.csv
```

La última fase solo corre cuando el banco está congelado con `congelar_banco.py`.

## Qué no se incluye

- Claves de la API e identificadores de la cuenta de OpenAI.
- Los PDF originales: se enlaza la publicación oficial de cada universidad.
- La correspondencia y el material interno de la validación.

## Uso de inteligencia artificial

Los scripts y los borradores de las preguntas se elaboraron con asistencia de Claude, de Anthropic. La declaración completa está en la tesis.

## Licencia y fuentes

- **Código** (`preprocesamiento/` y `experimento/`): licencia MIT, en [LICENSE](LICENSE).
- **Datos, tablas y figuras propios:** CC BY 4.0, en [LICENSE-DATOS.md](LICENSE-DATOS.md).
- **Textos de los reglamentos, manuales y calendarios:** proceden de las universidades que los publican y no están cubiertos por estas licencias. Se reproducen con fines de investigación. Para cualquier trámite, consulte siempre la versión oficial.
