"""
LECCIÓN 03 — Tu primer nodo con LLM: un chatbot local con MessagesState
=======================================================================

Ahora sí entra el modelo. Fíjate en que el grafo es IGUAL que en la lección 01:
un nodo es una función; que adentro llame a un LLM es un detalle.

CONCEPTOS CLAVE
---------------
  MessagesState   Un State prefabricado con UNA clave: "messages", que usa el
                  reducer add_messages. Es la base de casi todo agente.

  add_messages    El reducer de mensajes. Hace dos cosas:
                    - Mensaje con id nuevo     -> lo AGREGA al final.
                    - Mensaje con id existente -> lo REEMPLAZA (sirve para editar).
                  También convierte dicts {"role": "user", "content": ...} a mensajes.

  Streaming de tokens
                  stream_mode="messages" emite cada token que genera CUALQUIER LLM
                  dentro de CUALQUIER nodo, aunque el nodo use .invoke() y no
                  .stream(). LangGraph lo intercepta con callbacks. Magia útil.

  reasoning       Gemma 4 sabe "pensar" antes de responder. Con reasoning=True el
                  razonamiento llega aparte en additional_kwargs["reasoning_content"].

    uv run lessons/03_chatbot_local.py            # demos
    uv run lessons/03_chatbot_local.py --chat     # chatea tú
"""

import sys

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages

from langlearn import get_llm, titulo

llm = get_llm()
SYSTEM = SystemMessage(
    "Eres un tutor experto en LangGraph. Respondes en español, claro y en máximo 4 frases."
)


def chatbot(state: MessagesState) -> dict:
    # El system prompt NO se guarda en el state: lo anteponemos en cada llamada.
    # Así puedes cambiarlo sin "contaminar" el historial.
    respuesta = llm.invoke([SYSTEM, *state["messages"]])
    return {"messages": [respuesta]}  # add_messages lo agrega al historial


graph = (
    StateGraph(MessagesState)
    .add_node("chatbot", chatbot)
    .add_edge(START, "chatbot")
    .add_edge("chatbot", END)
    .compile()
)


def modo_chat() -> None:
    """Chat en la terminal. OJO: el grafo NO recuerda nada entre invocaciones;
    aquí guardamos el historial en una lista de Python. En la lección 05 eso lo
    hace un checkpointer y deja de ser problema tuyo."""
    historial: list = []
    print("Escribe 'salir' para terminar.")
    while (texto := input("\ntú> ").strip()).lower() not in {"salir", "exit", ""}:
        historial.append(HumanMessage(texto))
        print("bot> ", end="", flush=True)
        respuesta = ""
        for parte in graph.stream({"messages": historial}, stream_mode="messages", version="v2"):
            token, _meta = parte["data"]
            print(token.content, end="", flush=True)
            respuesta += token.content
        print()
        historial.append(AIMessage(respuesta))


if "--chat" in sys.argv:
    modo_chat()
    sys.exit()


def resumen(mensajes) -> list[str]:
    return [f"{m.type}(id={m.id}): {m.content}" for m in mensajes]


titulo("1) El reducer add_messages, sin LLM")
historial = [HumanMessage("Hola", id="1"), AIMessage("¡Hola! ¿En qué te ayudo?", id="2")]
print("  Agregar (id nuevo):     ", resumen(add_messages(historial, [HumanMessage("¿Qué es un nodo?", id="3")])))
print("  Reemplazar (id repetido):", resumen(add_messages(historial, [AIMessage("Hola, humano.", id="2")])))

titulo("2) invoke(): pregunta -> state final")
resultado = graph.invoke(
    {"messages": [{"role": "user", "content": "¿Qué es un reducer en LangGraph?"}]}
)
for m in resultado["messages"]:
    m.pretty_print()

titulo("3) stream_mode='messages': token por token")
for parte in graph.stream(
    {"messages": [HumanMessage("Dame 3 ventajas de correr agentes con modelos locales.")]},
    stream_mode="messages",
    version="v2",  # cada chunk es {"type", "ns", "data"}: formato unificado
):
    token, metadata = parte["data"]
    # metadata["langgraph_node"] te dice QUÉ nodo generó el token: clave cuando
    # tienes varios LLMs en el grafo y solo quieres mostrar uno al usuario.
    print(token.content, end="", flush=True)
print()

titulo("4) reasoning=True: el modelo piensa antes de responder")
pensador = get_llm(reasoning=True)
r = pensador.invoke("Un tren sale a las 15:40 y el viaje dura 2 h 35 min. ¿A qué hora llega?")
print("  RAZONAMIENTO:", r.additional_kwargs.get("reasoning_content", "(vacío)")[:400], "...")
print("  RESPUESTA:   ", r.content)


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Corre con --chat, pregúntale tu nombre, dile tu nombre y vuelve a preguntar.
#    Luego quita la línea `historial.append(AIMessage(respuesta))`. ¿Qué cambia?
#
# 2. En la parte 3, imprime metadata completo de un token. ¿Qué claves trae?
#
# 3. Haz que el chatbot tenga "personalidad" configurable: agrega una clave
#    "estilo" al State (crea tu propia clase que herede de MessagesState) y úsala
#    para armar el system prompt.
#
# 4. Compara velocidad y calidad: corre esta lección con
#       $env:LANGLEARN_MODEL = "gemma4:e4b-it-qat"
#    ¿Para qué tareas te alcanza el modelo chico?
