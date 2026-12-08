"""
LECCIÓN 00 — ¿Está todo listo?
==============================

Corre esto primero. Verifica que:
  1. Las librerías están instaladas (y qué versión tienes).
  2. Ollama está corriendo y tiene el modelo que usará el curso.
  3. El modelo sabe llamar herramientas (tool calling): sin esto no hay agentes.

    uv run lessons/00_verificar_entorno.py
"""

import importlib.metadata as md
import sys
import time

import ollama
from langchain.tools import tool

from langlearn import MODEL, NUM_CTX, get_llm, titulo

titulo("1) Librerías")
for pkg in ["langgraph", "langchain", "langchain-core", "langchain-ollama"]:
    print(f"  {pkg:<18} {md.version(pkg)}")

titulo("2) Ollama")
try:
    modelos = [m.model for m in ollama.list().models]
except Exception as e:  # noqa: BLE001
    sys.exit(f"No puedo hablar con Ollama ({e}). Abre la app de Ollama o corre `ollama serve`.")

print("  Modelos locales:", ", ".join(modelos))
print(f"  Modelo del curso: {MODEL}  (num_ctx={NUM_CTX})")
if MODEL not in modelos:
    sys.exit(f"  Falta {MODEL}. Corre: ollama pull {MODEL}")

info = ollama.show(MODEL)
capacidades = info.capabilities or []
print("  Capacidades:", ", ".join(capacidades))
if "tools" not in capacidades:
    sys.exit("  Este modelo NO soporta tools. Elige otro (Gemma 4, Qwen 3, Llama 3.1+...).")


@tool
def sumar(a: int, b: int) -> int:
    """Suma dos números enteros."""
    return a + b


titulo("3) Tool calling")
print("  (la primera llamada carga el modelo en la GPU; puede tardar)")
llm = get_llm()
t0 = time.perf_counter()
respuesta = llm.bind_tools([sumar]).invoke("¿Cuánto es 1234 + 4321? Usa la herramienta.")
print(f"  {time.perf_counter() - t0:.1f}s -> tool_calls = {respuesta.tool_calls}")

if not respuesta.tool_calls:
    sys.exit("  El modelo respondió sin llamar la tool. Prueba otro modelo.")

print("\n  Todo listo. Sigue con: uv run lessons/01_grafo_basico.py")
