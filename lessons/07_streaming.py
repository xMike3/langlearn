"""
LECCIÓN 07 — Streaming: que tu agente se sienta vivo
====================================================

Con modelos locales, el streaming no es lujo: un agente que tarda 20 s sin
mostrar nada parece colgado. LangGraph tiene varios "canales" de streaming:

  values    El state COMPLETO después de cada paso.
  updates   Solo lo que CAMBIÓ en cada paso, y qué nodo lo cambió.
  messages  Tokens del LLM, en vivo, de cualquier nodo. Viene con metadata
            (metadata["langgraph_node"] = qué nodo lo generó).
  custom    Lo que tú quieras emitir con get_stream_writer() desde un nodo o tool:
            progreso, logs, "buscando en 3 archivos..."

Puedes pedir varios a la vez: stream_mode=["updates", "messages", "custom"].
Con version="v2" cada chunk es un dict uniforme: {"type", "ns", "data"}.
  - type: qué modo lo produjo
  - ns:   namespace; () si viene del grafo raíz, o la ruta si viene de un subgrafo
  - data: el contenido

Todo tiene versión async (astream, ainvoke). Si vas a meter tu agente en un
servidor web (FastAPI, etc.), usa async.

    uv run lessons/07_streaming.py
"""

import asyncio
import time

from langchain.messages import HumanMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from langlearn import get_llm, titulo

llm = get_llm()


class State(TypedDict):
    pregunta: str
    subpreguntas: list[str]
    respuesta: str


def planear(state: State) -> dict:
    escribir = get_stream_writer()
    escribir({"progreso": "Descomponiendo la pregunta..."})
    r = llm.invoke(
        "Divide esta pregunta en exactamente 3 subpreguntas cortas, una por línea, "
        f"sin numeración ni texto extra:\n{state['pregunta']}"
    )
    subpreguntas = [linea.strip("-•* ").strip() for linea in r.content.splitlines() if linea.strip()][:3]
    escribir({"progreso": f"Plan listo: {len(subpreguntas)} subpreguntas"})
    return {"subpreguntas": subpreguntas}


def responder(state: State) -> dict:
    escribir = get_stream_writer()
    escribir({"progreso": "Redactando la respuesta final..."})
    plan = "\n".join(f"- {s}" for s in state["subpreguntas"])
    r = llm.invoke(
        [
            HumanMessage(
                f"Pregunta: {state['pregunta']}\nCubre estos puntos:\n{plan}\n"
                "Responde en español en un párrafo de máximo 90 palabras."
            )
        ]
    )
    return {"respuesta": r.content}


graph = (
    StateGraph(State)
    .add_node("planear", planear)
    .add_node("responder", responder)
    .add_edge(START, "planear")
    .add_edge("planear", "responder")
    .add_edge("responder", END)
    .compile()
)

entrada = {"pregunta": "¿Por qué los modelos cuantizados (Q4) caben en una GPU de 12 GB?"}

# ---------------------------------------------------------------------------
titulo("1) values vs updates (en la misma ejecución)")
for chunk in graph.stream(entrada, stream_mode=["values", "updates"], version="v2"):
    if chunk["type"] == "values":
        print(f"  [values]  claves con datos: {[k for k, v in chunk['data'].items() if v]}")
    else:
        for nodo, cambio in chunk["data"].items():
            print(f"  [updates] '{nodo}' cambió: {list(cambio)}")

# ---------------------------------------------------------------------------
titulo("2) messages: tokens en vivo, FILTRADOS por nodo")
print("  (el nodo 'planear' también genera tokens, pero aquí solo mostramos 'responder')\n")
for chunk in graph.stream(entrada, stream_mode="messages", version="v2"):
    token, metadata = chunk["data"]
    if metadata["langgraph_node"] == "responder":
        print(token.content, end="", flush=True)
print()


# ---------------------------------------------------------------------------
titulo("3) Lo que haría una UI real: custom + messages + updates, en async")


async def ui() -> None:
    t0 = time.perf_counter()
    async for chunk in graph.astream(
        entrada, stream_mode=["custom", "messages", "updates"], version="v2"
    ):
        tipo = chunk["type"]
        if tipo == "custom":
            print(f"\n  [{time.perf_counter() - t0:5.1f}s] ⏳ {chunk['data']['progreso']}")
        elif tipo == "messages":
            token, metadata = chunk["data"]
            if metadata["langgraph_node"] == "responder":
                print(token.content, end="", flush=True)
        elif tipo == "updates" and "planear" in chunk["data"]:
            for s in chunk["data"]["planear"]["subpreguntas"]:
                print(f"           • {s}")
    print(f"\n\n  Total: {time.perf_counter() - t0:.1f}s")


asyncio.run(ui())


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega stream_mode="debug" (o "tasks") e inspecciona qué trae. Es lo que
#    usan las herramientas de visualización para dibujar la ejecución.
#
# 2. Usa get_stream_writer() DENTRO de una tool (por ejemplo `calcular` de la
#    lección 04) para emitir "calculando X...". Corre el agente con
#    stream_mode=["updates", "custom"].
#
# 3. Con get_llm(reasoning=True), los chunks traen el razonamiento en
#    token.additional_kwargs. Muestra el "pensamiento" en gris y la respuesta
#    en blanco (pista: códigos ANSI "\\033[90m" y "\\033[0m").
#
# 4. Mide el "time to first token" (tiempo hasta el primer token de 'responder')
#    con gemma4:12b vs gemma4:e4b. Esa métrica es la que más siente el usuario.
