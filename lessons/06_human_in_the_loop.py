"""
LECCIÓN 06 — Human-in-the-loop: interrupt() y Command(resume=...)
=================================================================

Un agente que puede ENVIAR, BORRAR o PAGAR necesita permiso humano. LangGraph
lo resuelve con una pausa de verdad: el grafo se detiene, guarda su state en el
checkpointer, y puede esperar segundos o semanas hasta que alguien responda.

EL PATRÓN
---------
  1. Dentro de un nodo (o tool):  decision = interrupt({...lo que el humano debe ver...})
  2. invoke() regresa de inmediato; el resultado trae "__interrupt__" con ese payload.
  3. El humano decide. Reanudas con:  graph.invoke(Command(resume=decision), config)
  4. interrupt() DEVUELVE `decision` y el nodo sigue.

LAS 3 REGLAS (si no las sabes, te van a morder)
-----------------------------------------------
  a) Necesitas checkpointer + thread_id. Sin ellos no hay dónde guardar la pausa.
  b) Al reanudar, el nodo se re-ejecuta DESDE EL PRINCIPIO. El código antes del
     interrupt() corre dos veces -> pon los efectos secundarios DESPUÉS del
     interrupt, o hazlos idempotentes. (Lo vas a ver en la salida: "preparando"
     aparece dos veces.)
  c) No envuelvas interrupt() en try/except genérico: funciona lanzando una
     excepción especial que LangGraph necesita atrapar.

    uv run lessons/06_human_in_the_loop.py
    uv run lessons/06_human_in_the_loop.py --interactivo   # decides tú
"""

import sys

from langchain.messages import SystemMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from langlearn import get_llm, titulo

CONTACTOS = {"ana": "ana@ejemplo.com", "beto": "beto@ejemplo.com"}
BANDEJA_DE_SALIDA: list[dict] = []  # nuestro "servidor de correo" falso


@tool
def buscar_contacto(nombre: str) -> str:
    """Devuelve el email de un contacto a partir de su nombre."""
    email = CONTACTOS.get(nombre.lower().strip())
    return email or f"No tengo a '{nombre}' en contactos."


@tool
def enviar_correo(para: str, asunto: str, cuerpo: str) -> str:
    """Envía un correo electrónico. Requiere aprobación humana antes de enviarse.

    Args:
        para: email del destinatario.
        asunto: asunto del correo.
        cuerpo: texto del correo.
    """
    print("  (enviar_correo: preparando...)")  # <- regla b: esto se imprime 2 veces

    decision = interrupt(
        {
            "accion": "enviar_correo",
            "args": {"para": para, "asunto": asunto, "cuerpo": cuerpo},
            "pregunta": "¿aprobar / editar / rechazar?",
        }
    )

    # ---- desde aquí, solo corre DESPUÉS de que el humano respondió ----
    if decision["tipo"] == "rechazar":
        return f"El usuario RECHAZÓ el envío. Motivo: {decision.get('motivo', '-')}. No reintentes."
    if decision["tipo"] == "editar":
        cambios = decision.get("args", {})
        para = cambios.get("para", para)
        asunto = cambios.get("asunto", asunto)
        cuerpo = cambios.get("cuerpo", cuerpo)

    BANDEJA_DE_SALIDA.append({"para": para, "asunto": asunto, "cuerpo": cuerpo})
    return f"Correo enviado a {para} con asunto '{asunto}'."


TOOLS = [buscar_contacto, enviar_correo]
llm = get_llm().bind_tools(TOOLS)
SYSTEM = SystemMessage(
    "Eres un asistente que gestiona el correo del usuario. Busca el email con "
    "buscar_contacto antes de enviar. Redacta correos breves y cordiales. Responde en español."
)


def agente(state: MessagesState) -> dict:
    return {"messages": [llm.invoke([SYSTEM, *state["messages"]])]}


builder = StateGraph(MessagesState)
builder.add_node("agente", agente)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agente")
builder.add_conditional_edges("agente", tools_condition)
builder.add_edge("tools", "agente")
graph = builder.compile(checkpointer=InMemorySaver())  # regla a


def mostrar_interrupcion(resultado: dict) -> dict:
    pausa = resultado["__interrupt__"][0]
    print("\n  >>> EL GRAFO ESTÁ EN PAUSA. Pide aprobación:")
    for clave, valor in pausa.value["args"].items():
        print(f"      {clave}: {valor}")
    return pausa.value


def pedir_decision_humana() -> dict:
    tipo = input("\n  ¿aprobar / editar / rechazar? ").strip().lower()
    if tipo.startswith("e"):
        return {"tipo": "editar", "args": {"cuerpo": input("  Nuevo cuerpo: ")}}
    if tipo.startswith("r"):
        return {"tipo": "rechazar", "motivo": input("  Motivo: ")}
    return {"tipo": "aprobar"}


def correr(thread_id: str, pedido: str, decision_simulada: dict) -> None:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    print(f"  Pedido: {pedido}")
    resultado = graph.invoke({"messages": [("user", pedido)]}, config)

    while "__interrupt__" in resultado:
        mostrar_interrupcion(resultado)
        print(f"  Siguiente nodo pendiente: {graph.get_state(config).next}")
        if "--interactivo" in sys.argv:
            decision = pedir_decision_humana()
        else:
            decision = decision_simulada
            print(f"  Decisión del humano (simulada): {decision}")
        resultado = graph.invoke(Command(resume=decision), config)

    print(f"\n  Respuesta final: {resultado['messages'][-1].content}")


titulo("Caso 1: el humano EDITA el correo antes de enviarlo")
correr(
    "caso-1",
    "Mándale un correo a Ana diciéndole que la reunión de mañana se mueve a las 5pm.",
    {
        "tipo": "editar",
        "args": {"cuerpo": "Hola Ana, la reunión de mañana se mueve a las 17:00. Saludos."},
    },
)

titulo("Caso 2: el humano RECHAZA")
correr(
    "caso-2",
    "Escríbele a Beto que le debo 500 pesos y se los pago el viernes.",
    {"tipo": "rechazar", "motivo": "Prefiero decírselo en persona."},
)

titulo("Bandeja de salida (lo que REALMENTE se envió)")
for correo in BANDEJA_DE_SALIDA:
    print(f"  -> {correo}")


# ---------------------------------------------------------------------------
# Bonus: breakpoints estáticos para DEPURAR (no para producto)
# compile(interrupt_before=["tools"]) pausa antes de CADA ejecución de tools.
# ---------------------------------------------------------------------------
titulo("Bonus: interrupt_before=['tools'] (breakpoint de depuración)")
depurable = builder.compile(checkpointer=InMemorySaver(), interrupt_before=["tools"])
cfg = {"configurable": {"thread_id": "debug"}}
depurable.invoke({"messages": [("user", "¿Cuál es el email de Beto?")]}, cfg)
pendiente = depurable.get_state(cfg)
print(f"  Pausado antes de: {pendiente.next}")
print(f"  Tool calls que se van a ejecutar: {pendiente.values['messages'][-1].tool_calls}")
final = depurable.invoke(None, cfg)  # None = "continúa desde donde te quedaste"
print(f"  Continuado -> {final['messages'][-1].content}")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Corre con --interactivo y prueba las 3 decisiones.
#
# 2. Mueve el print("preparando...") DESPUÉS del interrupt. ¿Cuántas veces sale?
#    Ahora imagina que en vez de print era un cobro con tarjeta. Por eso importa.
#
# 3. Pide "manda un correo a Ana y otro a Beto" en un solo pedido. Si el modelo
#    hace dos tool calls en paralelo, ¿cuántas interrupciones recibes a la vez?
#    (Mira resultado["__interrupt__"]. Para reanudar varias a la vez se pasa
#    Command(resume={interrupt_id: valor, ...}) usando los .id de cada Interrupt.)
#
# 4. En el bonus, antes de continuar, usa depurable.update_state(cfg, ...) para
#    CAMBIAR el tool call (por ejemplo, buscar a "ana" en vez de "beto").
#    Pista: crea un AIMessage con el MISMO id que el último mensaje para que
#    add_messages lo reemplace.
