"""
LECCIÓN 10 — Subgrafos y multi-agente: un supervisor y su equipo
================================================================

SUBGRAFOS
---------
Un grafo compilado ES un Runnable, así que puede ser un nodo de otro grafo. Dos
formas de conectarlo:

  a) Directo:  parent.add_node("equipo", subgrafo_compilado)
     Comparten las claves del state que tengan el mismo nombre (p. ej. "messages").

  b) Dentro de una función (lo que hacemos aquí):
        def nodo(state):
            r = subgrafo.invoke({...lo que el subgrafo necesita...})
            return {...solo lo que el padre necesita...}
     Más control: el subagente recibe un contexto LIMPIO y corto, y el padre solo
     ve la respuesta final, no los 15 mensajes internos. Con modelos locales
     (contexto chico, atención limitada) esto es oro.

MULTI-AGENTE: PATRÓN SUPERVISOR
-------------------------------
                 +--> investigador --+
     START -> supervisor             |---> (de vuelta al supervisor)
                 +--> matematico ----+
                 +--> sintetizar --> END

El supervisor usa salida estructurada para decidir quién trabaja y con qué
instrucción, y rutea con Command(goto=...). Cada trabajador es un agente ReAct
(lección 04) con SUS propias tools. Especializar = prompts más cortos y menos
tools por agente = mejores decisiones del modelo.

¿Cuándo NO usar multi-agente? Casi siempre que un solo agente con buenas tools
alcance. Multi-agente agrega latencia y puntos de falla. Úsalo cuando las tareas
son realmente distintas o un solo agente tiene demasiadas tools (>10-15).

    uv run lessons/10_multiagente_subgrafos.py
"""

from typing import Literal

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from pydantic import BaseModel, Field

from langlearn import get_llm, titulo
from langlearn.herramientas import calcular

llm = get_llm()

ENCICLOPEDIA = {
    "mercurio": "Mercurio: diámetro 4,879 km; distancia media al Sol 57.9 millones de km.",
    "venus": "Venus: diámetro 12,104 km; distancia media al Sol 108.2 millones de km.",
    "tierra": "Tierra: diámetro 12,742 km; distancia media al Sol 149.6 millones de km.",
    "marte": "Marte: diámetro 6,779 km; distancia media al Sol 227.9 millones de km.",
    "júpiter": "Júpiter: diámetro 139,820 km; distancia media al Sol 778.5 millones de km.",
    "saturno": "Saturno: diámetro 116,460 km; distancia media al Sol 1,433.5 millones de km.",
}


@tool
def consultar_enciclopedia(planeta: str) -> str:
    """Consulta datos (diámetro, distancia al Sol) de UN planeta del sistema solar.

    Args:
        planeta: nombre del planeta en español, p. ej. "marte".
    """
    clave = planeta.lower().strip().replace("jupiter", "júpiter")
    return ENCICLOPEDIA.get(clave, f"Sin datos de '{planeta}'. Hay: {', '.join(ENCICLOPEDIA)}")


# ---------------------------------------------------------------------------
# Fábrica de agentes ReAct: el mismo loop de la lección 04, empaquetado.
# ---------------------------------------------------------------------------
def crear_agente(system_prompt: str, tools: list):
    modelo = llm.bind_tools(tools)

    def agente(state: MessagesState) -> dict:
        return {"messages": [modelo.invoke([SystemMessage(system_prompt), *state["messages"]])]}

    b = StateGraph(MessagesState)
    b.add_node("agente", agente)
    b.add_node("tools", ToolNode(tools))
    b.add_edge(START, "agente")
    b.add_conditional_edges("agente", tools_condition)
    b.add_edge("tools", "agente")
    return b.compile()


investigador = crear_agente(
    "Eres un investigador. Usa consultar_enciclopedia para obtener datos (una llamada "
    "por planeta). Reporta SOLO los datos encontrados, sin hacer cálculos.",
    [consultar_enciclopedia],
)
matematico = crear_agente(
    "Eres un matemático. Usa la herramienta calcular para TODA operación. "
    "Reporta cada resultado con 2 decimales y explica qué calculaste.",
    [calcular],
)


# ---------------------------------------------------------------------------
# El grafo padre
# ---------------------------------------------------------------------------
class EquipoState(MessagesState):
    instruccion: str
    vueltas: int


class Decision(BaseModel):
    siguiente: Literal["investigador", "matematico", "FINALIZAR"]
    instruccion: str = Field(
        description="tarea concreta y autocontenida para el agente elegido, con todos "
        "los datos que necesita; vacío si FINALIZAR"
    )


decidir = llm.with_structured_output(Decision)
PROMPT_SUPERVISOR = """Eres el supervisor de un equipo:
- investigador: busca datos de planetas en una enciclopedia. NO calcula.
- matematico: hace cálculos. NO tiene acceso a datos; pásale los números en la instrucción.
Lee la conversación y decide el SIGUIENTE paso. Elige FINALIZAR cuando ya se tengan
todos los datos y cálculos necesarios para responder la pregunta original."""
MAX_VUELTAS = 5


def supervisor(state: EquipoState) -> Command[Literal["investigador", "matematico", "sintetizar"]]:
    vueltas = state.get("vueltas", 0)
    if vueltas >= MAX_VUELTAS:  # freno propio, más amable que recursion_limit
        return Command(goto="sintetizar")
    d = decidir.invoke([SystemMessage(PROMPT_SUPERVISOR), *state["messages"]])
    print(f"\n  SUPERVISOR -> {d.siguiente}: {d.instruccion}")
    if d.siguiente == "FINALIZAR":
        return Command(goto="sintetizar")
    return Command(goto=d.siguiente, update={"instruccion": d.instruccion, "vueltas": vueltas + 1})


def como_nodo(nombre: str, agente):
    """Envuelve un subagente: le da contexto limpio y devuelve solo su conclusión."""

    def nodo(state: EquipoState) -> dict:
        r = agente.invoke({"messages": [HumanMessage(state["instruccion"])]}, {"recursion_limit": 15})
        conclusion = r["messages"][-1].content
        print(f"  {nombre.upper()} respondió: {conclusion[:160]}{'...' if len(conclusion) > 160 else ''}")
        return {"messages": [AIMessage(f"[{nombre}] {conclusion}", name=nombre)]}

    return nodo


def sintetizar(state: EquipoState) -> dict:
    r = llm.invoke(
        [
            SystemMessage("Redacta la respuesta final para el usuario con lo que reportó el equipo. En español, breve."),
            *state["messages"],
        ]
    )
    return {"messages": [r]}


equipo = StateGraph(EquipoState)
equipo.add_node("supervisor", supervisor)
equipo.add_node("investigador", como_nodo("investigador", investigador))
equipo.add_node("matematico", como_nodo("matematico", matematico))
equipo.add_node("sintetizar", sintetizar)
equipo.add_edge(START, "supervisor")
equipo.add_edge("investigador", "supervisor")
equipo.add_edge("matematico", "supervisor")
equipo.add_edge("sintetizar", END)
grafo = equipo.compile()

titulo("Diagrama del equipo")
print(grafo.get_graph().draw_mermaid())

titulo("El equipo trabajando")
pregunta = (
    "¿Cuántas Tierras caben a lo ancho de Júpiter? "
    "¿Y cuántas veces más lejos del Sol está Saturno que Marte?"
)
print(f"  Pregunta: {pregunta}")
resultado = grafo.invoke({"messages": [HumanMessage(pregunta)], "vueltas": 0}, {"recursion_limit": 40})

titulo("Respuesta final")
print(resultado["messages"][-1].content)
print("\n  (Valores esperados: 139820/12742 ≈ 10.97 y 1433.5/227.9 ≈ 6.29)")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Corre grafo.stream(..., stream_mode="updates", subgraphs=True, version="v2")
#    e imprime chunk["ns"]. Verás los pasos INTERNOS de cada subagente.
#
# 2. Agrega un tercer agente "redactor" que convierta la respuesta en un tuit.
#    Solo tienes que tocar: el Literal de Decision, el prompt y 2 líneas del grafo.
#
# 3. Cambia el investigador por la forma (a): equipo.add_node("investigador",
#    investigador) directo. ¿Qué pasa con state["messages"]? ¿Qué ve ahora
#    el supervisor? Compara la calidad de sus decisiones.
#
# 4. Patrón alternativo "handoffs" (swarm): sin supervisor, cada agente tiene una
#    tool `transferir_a_X` que devuelve Command(goto="X", graph=Command.PARENT).
#    Investígalo en la doc oficial: docs.langchain.com -> "multi-agent".
