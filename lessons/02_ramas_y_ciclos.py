"""
LECCIÓN 02 — Decisiones y ciclos: conditional edges, Command, recursion_limit
=============================================================================

Un "workflow" sigue un camino fijo. Un "agente" decide su camino en tiempo de
ejecución y puede repetir pasos. Esa es toda la diferencia, y en LangGraph se
expresa con dos herramientas:

  add_conditional_edges(nodo, funcion_router)
      Después de `nodo`, se llama a `funcion_router(state)`, que devuelve el
      nombre del siguiente nodo (o END). Si el router apunta a un nodo anterior,
      tienes un CICLO. Así es el loop de todo agente: pensar -> actuar -> pensar...

  Command(update=..., goto=...)
      Un nodo devuelve a la vez el update y a dónde ir. Úsalo cuando la decisión
      sale del mismo trabajo que hizo el nodo (muy común en multi-agente).
      Para rutear "a secas", prefiere conditional edges: el diagrama queda más claro.

  recursion_limit
      Freno de seguridad: máximo de super-steps por ejecución. Al pasarlo, el grafo
      revienta con GraphRecursionError en vez de quemar tu GPU para siempre.
      OJO: en LangGraph 1.2 el default es 10 007 (antes era 25). Un modelo local
      atorado en un loop puede dar miles de vueltas, así que en agentes pásalo
      tú mismo:  graph.invoke(..., config={"recursion_limit": 30})

El ejemplo: un "adivinador" que busca un número con búsqueda binaria y un "juez"
que le da pistas. Sin LLM todavía: así la lógica del grafo es 100% predecible.

    uv run lessons/02_ramas_y_ciclos.py
"""

import operator
from typing import Annotated, Literal

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import TypedDict

from langlearn import titulo


class State(TypedDict):
    objetivo: int
    bajo: int
    alto: int
    intento: int
    pista: str  # "mayor" | "menor" | "correcto"
    historial: Annotated[list[int], operator.add]


def adivinar(state: State) -> dict:
    intento = (state["bajo"] + state["alto"]) // 2
    return {"intento": intento, "historial": [intento]}


# ---------------------------------------------------------------------------
# Versión A: conditional edges (el router es una función aparte)
# ---------------------------------------------------------------------------
def juez(state: State) -> dict:
    i, obj = state["intento"], state["objetivo"]
    if i == obj:
        return {"pista": "correcto"}
    if i < obj:
        return {"pista": "mayor", "bajo": i + 1}
    return {"pista": "menor", "alto": i - 1}


def router(state: State) -> Literal["adivinar", "__end__"]:
    # El type hint Literal le dice a LangGraph los destinos posibles -> mejor diagrama.
    return END if state["pista"] == "correcto" else "adivinar"


builder = StateGraph(State)
builder.add_node("adivinar", adivinar)
builder.add_node("juez", juez)
builder.add_edge(START, "adivinar")
builder.add_edge("adivinar", "juez")
builder.add_conditional_edges("juez", router)  # <- aquí nace el ciclo
grafo_a = builder.compile()

titulo("A) Conditional edges — diagrama")
print(grafo_a.get_graph().draw_mermaid())

inicio = {"objetivo": 73, "bajo": 1, "alto": 100, "historial": []}

titulo("A) Ejecución paso a paso")
for update in grafo_a.stream(inicio, stream_mode="updates"):
    print(" ", update)

titulo("A) Freno de seguridad: recursion_limit=4")
try:
    grafo_a.invoke(inicio, config={"recursion_limit": 4})
except GraphRecursionError:
    print("  GraphRecursionError: se acabaron los pasos antes de llegar a END.")
    print("  En un agente real, esto te salva de loops infinitos (y de facturas, si fuera API).")


# ---------------------------------------------------------------------------
# Versión B: el juez decide con Command (update + goto en un solo return)
# ---------------------------------------------------------------------------
def juez_command(state: State) -> Command[Literal["adivinar", "__end__"]]:
    i, obj = state["intento"], state["objetivo"]
    if i == obj:
        return Command(update={"pista": "correcto"}, goto=END)
    if i < obj:
        return Command(update={"pista": "mayor", "bajo": i + 1}, goto="adivinar")
    return Command(update={"pista": "menor", "alto": i - 1}, goto="adivinar")


builder_b = StateGraph(State)
builder_b.add_node("adivinar", adivinar)
builder_b.add_node("juez", juez_command)
builder_b.add_edge(START, "adivinar")
builder_b.add_edge("adivinar", "juez")
# ¡Sin add_conditional_edges! El Command de "juez" decide el camino.
grafo_b = builder_b.compile()

titulo("B) Command — mismo resultado, otra forma de rutear")
final = grafo_b.invoke(inicio)
print(f"  Encontró {final['intento']} en {len(final['historial'])} intentos: {final['historial']}")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega un campo "max_intentos" al state y haz que el router termine en un
#    nodo "rendirse" si se pasa. Esto es "terminar con gracia" vs. recursion_limit.
#
# 2. Cambia el router para que pueda devolver una LISTA de nodos. ¿Qué pasa?
#    (Pista: se ejecutan en paralelo en el siguiente super-step.)
#
# 3. Calcula a mano cuántos super-steps necesita encontrar el 73. ¿Por qué
#    recursion_limit=4 no alcanza? (Cada nodo ejecutado = 1 paso.)
#
# 4. ¿Cuándo preferirías Command sobre conditional edges? Escribe 2 casos.
#    (Lo vas a necesitar en la lección 10, multi-agente.)
