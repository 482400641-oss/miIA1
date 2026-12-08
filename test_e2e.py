"""
test_e2e.py — 15 pruebas end-to-end del pipeline completo (RAG + Llama vía FastAPI)
adaptadas al proyecto NIDS-IA.
"""

import os
import sys
import requests

API_URL = os.environ.get("API_URL", "http://localhost:7860")


def contains_any(answer: str, keywords: list[str]) -> bool:
    answer_lower = answer.lower()
    return any(k.lower() in answer_lower for k in keywords)


CASES = [
    # --- Preguntas con respuesta real en tu documento NIDS-IA ---
    ("Pregunta directa sobre el propósito del proyecto",
     "¿Cuál es el propósito general del proyecto NIDS-IA?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre tipos de ataques detectados",
     "¿Qué tipos de ciberataques o intrusiones puede clasificar el sistema?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre librerías de captura de paquetes",
     "¿Qué librerías o herramientas se utilizan para capturar paquetes de red en tiempo real?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre datasets de entrenamiento",
     "¿Qué datasets de entrenamiento se recomiendan en la Fase I del proyecto?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta sobre niveles de severidad",
     "¿Cómo calcula el sistema si una alerta de intrusión es CRÍTICA, MEDIA o BAJA?",
     lambda r: (r["found_context"] is True, "Debía encontrar contexto")),

    # --- Casos borde: tema que NO existe en tu documento ---
    ("Tema totalmente fuera de tus documentos",
     "¿Cuál es la capital de Australia?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Pregunta sobre gastronomía",
     "¿Cómo se preparan las enchiladas zacatecanas?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Pregunta sobre otra materia",
     "¿Cuáles son las leyes de Newton?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Documento/tema inexistente mencionado explícitamente",
     "¿Qué dice el capítulo 9 sobre computación cuántica aplicada a blockchain?",
     lambda r: (r["found_context"] is False, "No debía encontrar contexto")),

    # --- Robustez / entradas raras ---
    ("Pregunta vacía de contenido (solo saludo)",
     "hola",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "Debe responder algo, no crashear")),

    ("Pregunta muy larga",
     "Explícame con todo detalle, paso a paso, cómo funciona el pipeline de operación "
     "de la Fase IV desde que se capturan los paquetes en la interfaz de red hasta que "
     "se extraen las características, se hace la inferencia y se guarda en la base de datos",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "No debe fallar con preguntas largas")),

    ("Pregunta con errores ortográficos",
     "q es un falzo positibo en el snifer de red",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "Debe tolerar errores de ortografía")),

    ("Pregunta ambigua / poco específica",
     "¿me explicas la fase 3?",
     lambda r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "No debe fallar en silencio")),

    ("Verificar que no alucina cuando falta contexto",
     "¿Cuántos exámenes parciales de estadística hay en el curso de física?",
     lambda r: (r["found_context"] is False and contains_any(r["answer"], ["no encontré", "no encontre", "documentación", "nids-ia"]),
                "Debe usar el mensaje de fallback, no inventar")),

    ("Endpoint de salud responde correctamente",
     None,
     lambda r: (r.get("status") == "ok" and r.get("chunks_loaded", 0) > 0, "Health check debe reportar chunks cargados")),
]


def run():
    passed, failed = 0, 0
    print(f"Probando endpoint: {API_URL}\n" + "=" * 60)

    for i, (description, question, validator) in enumerate(CASES, start=1):
        try:
            if question is None:
                resp = requests.get(f"{API_URL}/health", timeout=30)
                resp.raise_for_status()
                data = resp.json()
            else:
                resp = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=30)
                resp.raise_for_status()
                data = resp.json()

            ok, reason = validator(data)
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1

            print(f"[{i:02d}] {status} — {description}")
            if question:
                print(f"      Pregunta: {question[:70]}")
                print(f"      Respuesta: {str(data.get('answer', ''))[:100]}")
            if not ok:
                print(f"      Motivo del fallo: {reason}")

        except Exception as exc:
            failed += 1
            print(f"[{i:02d}] ERROR — {description}: {exc}")

    print("=" * 60)
    print(f"Resultado: {passed}/{len(CASES)} pruebas exitosas, {failed} fallidas")
    return failed == 0


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)