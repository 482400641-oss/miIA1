# Asistente Técnico NIDS-IA — UTZAC (RAG + Llama)

Asistente inteligente basado en **RAG (Generación Aumentada por Recuperación)** y modelos **Llama**, desarrollado para la asignatura de **Fundamentos de Inteligencia Artificial** en la Universidad Tecnológica del Estado de Zacatecas (UTZAC).

El sistema responde preguntas técnicas, funcionales y de arquitectura sobre el proyecto **Sistema Inteligente de Detección de Intrusiones en Red (NIDS-IA)**.

## Estructura del Proyecto

* **`app.py`**: API REST construida con FastAPI que expone los endpoints `/ask` y `/health`, conectando el buscador RAG con Hugging Face Inference.
* **`rag_utils.py`**: Motor de búsqueda ligero basado en TF-IDF que indexa la documentación en `data/`.
* **`data/documento_del_proyecto_nids_con_ia.txt`**: Base de conocimiento con las fases, requerimientos, entidades y glosario del NIDS-IA.
* **`colab_finetune_lora.ipynb`**: Notebook de Google Colab con el ajuste fino (QLoRA) de `Llama-3.1-8B-Instruct` sobre pares pregunta-respuesta del proyecto.
* **`test_e2e.py`**: Suite de 15 pruebas automatizadas *end-to-end*.

## Modelo Ajustado (LoRA)
El adaptador entrenado se encuentra publicado en Hugging Face Hub:
* `https://huggingface.co/tupapa300/miIA`