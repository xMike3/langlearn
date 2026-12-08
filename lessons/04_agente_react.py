"""
LECCIÓN 04 — El agente ReAct construido a mano (la lección más importante)
==========================================================================

Un agente es un LLM en un loop que puede usar herramientas:

        +--------------------------------------+
        v                                      |
    START -> [agente] --tool_calls?--> si -> [tools]
                 |
                 no
                 v
                END

  1. El LLM recibe el historial y DECIDE: responder o pedir herramientas.
  2. Si pide herramientas, el AIMessage trae .tool_calls (nombre + args + id).
  3. El nodo "tools" las ejecuta y agrega un ToolMessage por cada una
     (con el mismo tool_call_id, así el LLM sabe qué respuesta es de qué llamada).
  4. Volvemos al LLM con los resultados. Repite hasta que no pida más tools.

Eso es TODO. create_agent (lección 13), los frameworks multi-agente, Claude Code...
son variaciones de este loop. Si lo entiendes a fondo, entiendes agentes.

PIEZAS
------
  @tool                 Convierte una función en herramienta. El LLM ve el nombre,
                        el docstring y los tipos de los argumentos (mira la parte 1).
  llm.bind_tools(tools) Le dice al modelo qué herramientas existen.
  ToolNode(tools)       Nodo prefabricado: ejecuta los tool_calls (en paralelo).
  tools_condition       Router prefabricado: "tools" si hay tool_calls, si no END.

    uv run lessons/04_agente_react.py
    uv run lessons/04_agente_react.py --manual   # usa las versiones escritas a mano
"""

import json
import sys
from typing import Literal

from langchain.messages import SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langlearn import get_llm, titulo
from langlearn.herramientas import buscar_producto, calcular


# Una tool nueva, definida aquí para que veas lo simple que es.
@tool
def convertir_moneda(monto: float, de: Literal["MXN", "USD", "EUR"], a: Literal["MXN", "USD", "EUR"]) -> str:
    """Convierte un monto entre pesos mexicanos (MXN), dólares (USD) y euros (EUR)
    usando el tipo de cambio del día.

    Args:
        monto: cantidad a convertir.
        de: moneda de origen.
        a: moneda destino.
    """
    en_mxn = {"MXN": 1.0, "USD": 18.5, "EUR": 20.1}  # tipos de cambio fijos de juguete
    return f"{monto} {de} = {monto * en_mxn[de] / en_mxn[a]:.2f} {a}"


TOOLS = [buscar_producto, calcular, convertir_moneda]
TOOLS_POR_NOMBRE = {t.name: t for t in TOOLS}

titulo("1) Lo que el LLM realmente ve de una tool (JSON schema)")
print(json.dumps(convert_to_openai_tool(convertir_moneda), indent=2, ensure_ascii=False))

# ---------------------------------------------------------------------------
# El nodo del agente
# ---------------------------------------------------------------------------
llm_con_tools = get_llm().bind_tools(TOOLS)
SYSTEM = SystemMessage(
    "Eres el asistente de ventas de una tienda de tecnología. "
    "Usa buscar_producto para precios (nunca los inventes), calcular para TODA cuenta "
    "y convertir_moneda para cambiar de moneda. Responde en español, breve."
)


def agente(state: MessagesState) -> dict:
    return {"messages": [llm_con_tools.invoke([SYSTEM, *state["messages"]])]}


# ---------------------------------------------------------------------------
# Lo que ToolNode y tools_condition hacen por dentro (versión simplificada).
# El real además ejecuta en paralelo, maneja errores e inyecta state/store.
# ---------------------------------------------------------------------------
def tools_manual(state: MessagesState) -> dict:
    ultimo = state["messages"][-1]
    resultados = []
    for llamada in ultimo.tool_calls:
        salida = TOOLS_POR_NOMBRE[llamada["name"]].invoke(llamada["args"])
        resultados.append(ToolMessage(content=str(salida), tool_call_id=llamada["id"]))
    return {"messages": resultados}


def router_manual(state: MessagesState) -> Literal["tools", "__end__"]:
    return "tools" if state["messages"][-1].tool_calls else END


manual = "--manual" in sys.argv
builder = StateGraph(MessagesState)
builder.add_node("agente", agente)
builder.add_node("tools", tools_manual if manual else ToolNode(TOOLS))
builder.add_edge(START, "agente")
builder.add_conditional_edges("agente", router_manual if manual else tools_condition)
builder.add_edge("tools", "agente")  # <- el ciclo: después de las tools, de vuelta al LLM
graph = builder.compile()

titulo(f"2) El agente en acción ({'versión manual' if manual else 'ToolNode + tools_condition'})")
pregunta = (
    "¿Cuánto me cuestan 3 teclados mecánicos y 2 monitores de 27 pulgadas, "
    "más 16% de IVA? Dame el total en MXN y en USD."
)
print(f"  Pregunta: {pregunta}\n")

pasos = 0
for update in graph.stream(
    {"messages": [("user", pregunta)]},
    stream_mode="updates",
    config={"recursion_limit": 20},  # freno: máximo ~10 vueltas del loop
):
    for nodo, cambio in update.items():
        pasos += 1
        print(f"\n--- paso {pasos}: nodo '{nodo}' ---")
        for m in cambio["messages"]:
            m.pretty_print()

titulo("Fíjate en:")
print("""  - ¿El modelo pidió varias tools EN EL MISMO mensaje? (tool calls paralelos)
  - Cada ToolMessage trae el tool_call_id de su llamada.
  - El loop agente -> tools -> agente se repitió hasta que el modelo respondió sin tools.""")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega una tool `aplicar_descuento(total: float, cupon: str)` con cupones
#    "PROMO10" (10%) y "VIP25" (25%). Pregunta por un total con cupón.
#
# 2. Pregunta por la "webcam 4k" (stock 0). ¿El agente avisa que no hay? Si no,
#    mejora el SYSTEM prompt o el docstring de la tool. (Así se depura un agente.)
#
# 3. Rompe a propósito: borra el docstring de `convertir_moneda`. ¿Qué pasa?
#
# 4. Corre con --manual. Luego modifica tools_manual para que, si una tool lanza
#    una excepción, devuelva el error como ToolMessage en vez de reventar.
#    (Eso hace ToolNode con handle_tool_errors.)
#
# 5. Cuenta cuántas llamadas al LLM hizo el agente. ¿Cómo lo harías sin tocar
#    el nodo? (Pista: stream_mode="updates" y contar los pasos del nodo "agente".)
