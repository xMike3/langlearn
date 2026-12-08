"""
LECCIÓN 01 — El grafo sin LLM: State, Nodes, Edges, Reducers
=============================================================

Antes de meter un modelo, entiende la máquina. LangGraph NO es "una librería de
LLMs": es un motor para ejecutar grafos con estado. El LLM es solo un nodo más.

LAS 4 PIEZAS
------------
  State    Un TypedDict: la "memoria compartida" que viaja por el grafo.
  Node     Una función normal:  (state) -> dict con SOLO las claves que cambian.
  Edge     Quién corre después de quién. START y END son nodos especiales.
  Reducer  CÓMO se mezcla lo que devuelve un nodo con lo que ya hay en el state.
           Por defecto: sobrescribir. Con Annotated[list, operator.add]: concatenar.

CÓMO EJECUTA (el modelo mental que te hace experto)
---------------------------------------------------
LangGraph corre en "super-steps" (modelo Pregel de Google):
  1. Se ejecutan TODOS los nodos activos de este paso (en paralelo si son varios).
  2. Al terminar el paso, sus updates se aplican al state usando los reducers.
  3. Los edges deciden qué nodos se activan en el siguiente paso.
  4. Se repite hasta que no quede nada activo (se llegó a END).
Un nodo nunca ve los cambios de otro nodo del MISMO paso; solo los del paso anterior.

    uv run lessons/01_grafo_basico.py
"""

import operator
from typing import Annotated

from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from langlearn import titulo


# ---------------------------------------------------------------------------
# 1) Un pipeline lineal:  START -> limpiar -> contar -> reporte -> END
# ---------------------------------------------------------------------------
class State(TypedDict):
    texto: str
    num_palabras: int
    reporte: str
    # Este campo tiene reducer: cada nodo AGREGA a la lista en vez de reemplazarla.
    pasos: Annotated[list[str], operator.add]


def limpiar(state: State) -> dict:
    # Devuelves solo lo que cambia. No hace falta copiar el resto del state.
    return {"texto": " ".join(state["texto"].split()).lower(), "pasos": ["limpiar"]}


def contar(state: State) -> dict:
    return {"num_palabras": len(state["texto"].split()), "pasos": ["contar"]}


def reporte(state: State) -> dict:
    return {
        "reporte": f"'{state['texto']}' tiene {state['num_palabras']} palabras",
        "pasos": ["reporte"],
    }


builder = StateGraph(State)
builder.add_node("limpiar", limpiar)
builder.add_node("contar", contar)
builder.add_node("reporte", reporte)
builder.add_edge(START, "limpiar")
builder.add_edge("limpiar", "contar")
builder.add_edge("contar", "reporte")
builder.add_edge("reporte", END)

# compile() valida la estructura y te da un Runnable: invoke / stream / batch / ainvoke...
graph = builder.compile()

titulo("1) Diagrama (pégalo en https://mermaid.live para verlo)")
print(graph.get_graph().draw_mermaid())

titulo("1) invoke(): te da el state FINAL")
resultado = graph.invoke({"texto": "   Hola   MUNDO  desde LangGraph  ", "pasos": []})
for clave, valor in resultado.items():
    print(f"  {clave:<13} = {valor!r}")

titulo("1) stream(stream_mode='updates'): ves cada paso mientras ocurre")
for chunk in graph.stream({"texto": "Uno dos tres", "pasos": []}, stream_mode="updates"):
    print(" ", chunk)


# ---------------------------------------------------------------------------
# 2) Por qué existen los reducers: dos nodos escribiendo la MISMA clave en paralelo
#
#              +--> rama_a --+
#     START ---+             +---> unir -> END
#              +--> rama_b --+
# ---------------------------------------------------------------------------
def construir_fan_out(state_cls):
    def rama_a(state):
        return {"resultados": ["A"]}

    def rama_b(state):
        return {"resultados": ["B"]}

    def unir(state):
        return {"resultados": ["unido"]}

    b = StateGraph(state_cls)
    b.add_node("rama_a", rama_a)
    b.add_node("rama_b", rama_b)
    b.add_node("unir", unir)
    b.add_edge(START, "rama_a")  # dos edges desde START = las dos ramas corren
    b.add_edge(START, "rama_b")  # en el MISMO super-step (en paralelo)
    b.add_edge(["rama_a", "rama_b"], "unir")  # "unir" espera a que terminen AMBAS
    b.add_edge("unir", END)
    return b.compile()


class SinReducer(TypedDict):
    resultados: list[str]


class ConReducer(TypedDict):
    resultados: Annotated[list[str], operator.add]


titulo("2) Fan-out SIN reducer -> LangGraph no sabe cuál update gana")
try:
    construir_fan_out(SinReducer).invoke({"resultados": []})
except InvalidUpdateError as e:
    print(f"  InvalidUpdateError: {str(e).splitlines()[0]}")

titulo("2) Fan-out CON reducer operator.add -> se concatenan")
print(" ", construir_fan_out(ConReducer).invoke({"resultados": []}))


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega un nodo "invertir" entre "contar" y "reporte" que invierta el texto.
#    ¿Qué pasa con "pasos"? ¿Por qué no tuviste que tocar los otros nodos?
#
# 2. Escribe tu propio reducer: una función (actual, nuevo) -> valor que guarde
#    solo los últimos 3 elementos de la lista. Úsalo con Annotated[list, tu_func].
#
# 3. En el fan-out, haz que "rama_a" pase por un nodo extra ("rama_a2") antes de
#    "unir". ¿"unir" sigue esperando a las dos ramas? Mira el stream de updates.
#
# 4. StateGraph acepta input_schema y output_schema. Haz que el grafo de la parte 1
#    reciba solo {"texto"} y devuelva solo {"reporte"}. Pista:
#       StateGraph(State, input_schema=Entrada, output_schema=Salida)
