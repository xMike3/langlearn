"""
LECCIÓN 13 — create_agent y middleware: la capa de alto nivel
=============================================================

Ya construiste a mano el loop agente <-> tools (lección 04). LangChain 1.x lo
empaqueta en create_agent(), y el resultado es... un grafo de LangGraph compilado.
Todo lo que sabes aplica: checkpointer, thread_id, stream, interrupts, Command.

¿Qué agrega? MIDDLEWARE: ganchos alrededor del loop.

    before_agent -> [ before_model -> wrap_model_call(modelo) -> after_model
                      -> wrap_tool_call(tool) ]* -> after_agent

Middleware prefabricado útil (hay más; mira langchain.agents.middleware):
  HumanInTheLoopMiddleware   aprobar/editar/rechazar tool calls (lección 06, hecho)
  SummarizationMiddleware    resume el historial cuando crece (contexto chico = local)
  ModelCallLimitMiddleware   tope de llamadas al modelo
  ToolRetryMiddleware        reintenta tools que fallan
  PIIMiddleware              detecta/oculta datos personales

¿CUÁNDO USAR QUÉ?
-----------------
  create_agent          El 80% de los casos: "un LLM con tools" + políticas.
  StateGraph a mano     Flujos con forma propia: workflows, routers, multi-agente
                        con lógica especial, pasos que no son "LLM + tools".
  Y se combinan: un create_agent puede ser un nodo de tu StateGraph (lección 10).

    uv run lessons/13_create_agent_middleware.py
"""

import time

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    before_model,
    wrap_tool_call,
)
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

from langlearn import get_llm, titulo
from langlearn.herramientas import buscar_producto, calcular

VENTAS: list[dict] = []


@tool
def registrar_venta(cliente: str, producto: str, cantidad: int, total_mxn: float) -> str:
    """Registra una venta en el sistema. Acción irreversible.

    Args:
        cliente: nombre del cliente.
        producto: nombre del producto.
        cantidad: unidades vendidas.
        total_mxn: total cobrado en MXN, con IVA incluido.
    """
    VENTAS.append({"cliente": cliente, "producto": producto, "cantidad": cantidad, "total": total_mxn})
    return f"Venta #{len(VENTAS)} registrada."


# ---------------------------------------------------------------------------
# Middleware propio con decoradores
# ---------------------------------------------------------------------------
@before_model
def bitacora_modelo(state: AgentState, runtime: Runtime) -> dict | None:
    print(f"    [middleware] -> modelo ({len(state['messages'])} mensajes en contexto)")
    return None  # podrías devolver un update del state (p. ej. recortar mensajes)


@wrap_tool_call
def bitacora_tools(request, handler):
    t0 = time.perf_counter()
    resultado = handler(request)  # <- aquí se ejecuta la tool de verdad
    llamada = request.tool_call
    print(f"    [middleware] tool {llamada['name']}({llamada['args']}) en {time.perf_counter() - t0:.2f}s")
    return resultado


agente = create_agent(
    model=get_llm(),  # acepta cualquier chat model: tu ChatOllama local
    tools=[buscar_producto, calcular, registrar_venta],
    system_prompt=(
        "Eres el asistente de ventas de una tienda. Busca precios con buscar_producto, "
        "haz TODAS las cuentas con calcular (IVA 16%) y registra ventas con registrar_venta. "
        "Responde en español, breve."
    ),
    middleware=[
        bitacora_modelo,
        bitacora_tools,
        HumanInTheLoopMiddleware(
            interrupt_on={
                "registrar_venta": {"allowed_decisions": ["approve", "edit", "reject"]},
                "buscar_producto": False,  # lectura: sin aprobación
                "calcular": False,
            }
        ),
        ModelCallLimitMiddleware(run_limit=8),  # freno por ejecución
    ],
    checkpointer=InMemorySaver(),
)

titulo("Es un grafo de LangGraph normal")
print(f"  tipo: {type(agente).__name__}")
print(agente.get_graph().draw_mermaid())

titulo("Una venta con aprobación humana")
config = {"configurable": {"thread_id": "venta-1"}}
pedido = "Véndele 2 audífonos bluetooth a la clienta Ana Ruiz. Calcula el total con IVA y registra la venta."
print(f"  Pedido: {pedido}\n")
resultado = agente.invoke({"messages": [("user", pedido)]}, config)

while "__interrupt__" in resultado:
    solicitud = resultado["__interrupt__"][0].value
    decisiones = []
    for accion in solicitud["action_requests"]:
        print(f"\n  >>> APROBACIÓN REQUERIDA: {accion['name']} {accion['args']}")
        decisiones.append({"type": "approve"})
        print("  >>> Decisión (simulada): approve")
    resultado = agente.invoke(Command(resume={"decisions": decisiones}), config)

print(f"\n  Respuesta final: {resultado['messages'][-1].content}")
print(f"  Ventas registradas: {VENTAS}")
print("  (Esperado: 2 x 1890 = 3780; con IVA = 4384.80 MXN)")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Cambia la decisión simulada por un "edit" que corrija el nombre del cliente:
#       {"type": "edit", "edited_action": {"name": "registrar_venta",
#                                         "args": {...args corregidos...}}}
#    Y luego prueba un "reject" con "message".
#
# 2. Agrega SummarizationMiddleware(model=get_llm(), trigger=("tokens", 2000),
#    keep=("messages", 6)) y ten una conversación larga en el mismo thread.
#    Inspecciona el state: ¿qué pasó con los mensajes viejos?
#
# 3. Escribe un middleware @wrap_model_call que, si el último mensaje del usuario
#    contiene "razona", llame al modelo con reasoning=True.
#    (Pista: request.override(model=get_llm(reasoning=True)).)
#
# 4. Reescribe la lección 10 usando create_agent para el investigador y el
#    matemático. ¿Cuántas líneas te ahorras?
