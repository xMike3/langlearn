"""
LECCIÓN 05 — Memoria de corto plazo: checkpointers, threads y time travel
=========================================================================

En la lección 03 tú cargabas el historial a mano. Con un CHECKPOINTER, LangGraph
guarda una foto (checkpoint) del state después de CADA super-step.

CONCEPTOS CLAVE
---------------
  checkpointer   Dónde se guardan las fotos:
                   InMemorySaver  -> RAM (pruebas; se pierde al cerrar)
                   SqliteSaver    -> archivo .sqlite (ideal para agentes locales)
                   PostgresSaver  -> producción con varios procesos
  thread_id      El "id de conversación". Mismo thread = misma memoria.
                 Va en config={"configurable": {"thread_id": "..."}}.
  get_state      La última foto: valores, siguiente nodo, id del checkpoint.
  get_state_history
                 TODAS las fotos del thread (la más reciente primero).
  Time travel    Invocar con el config de un checkpoint viejo = continuar
                 DESDE ESE PUNTO, creando una rama nueva (un "fork").

Esto mismo es lo que hace posibles las lecciones 06 (human-in-the-loop) y la
"durable execution": si tu proceso muere, retomas desde el último checkpoint.

TRIMMING: el checkpointer guarda TODO el historial, pero tu modelo local tiene
una ventana chica (num_ctx). trim_messages recorta lo que MANDAS al modelo,
no lo que guardas.

    uv run lessons/05_memoria_threads.py
    uv run lessons/05_memoria_threads.py --chat --thread mi-tema   # chat que persiste
"""

import operator
import sqlite3
import sys
from pathlib import Path
from typing import Annotated

from langchain.messages import HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from typing_extensions import TypedDict

from langlearn import get_llm, titulo

llm = get_llm()
SYSTEM = SystemMessage("Eres un asistente amable. Respondes en español en 1 o 2 frases.")


def chatbot(state: MessagesState) -> dict:
    recortados = trim_messages(
        state["messages"],
        strategy="last",  # conserva los mensajes más recientes
        token_counter=count_tokens_approximately,
        max_tokens=3000,
        start_on="human",  # nunca empieces el contexto con un ToolMessage/AIMessage huérfano
    )
    return {"messages": [llm.invoke([SYSTEM, *recortados])]}


def construir(checkpointer):
    b = StateGraph(MessagesState)
    b.add_node("chatbot", chatbot)
    b.add_edge(START, "chatbot")
    b.add_edge("chatbot", END)
    return b.compile(checkpointer=checkpointer)


def decir(graph, thread_id: str, texto: str, config: dict | None = None) -> None:
    config = config or {"configurable": {"thread_id": thread_id}}
    # Solo mandamos el mensaje NUEVO. El checkpointer recupera el resto y
    # add_messages lo concatena. Esa es la gracia.
    r = graph.invoke({"messages": [HumanMessage(texto)]}, config)
    print(f"  [{thread_id}] tú:  {texto}")
    print(f"  [{thread_id}] bot: {r['messages'][-1].content}\n")


DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Modo chat persistente: cierra la terminal, vuelve mañana, sigue la plática.
# ---------------------------------------------------------------------------
if "--chat" in sys.argv:
    thread = sys.argv[sys.argv.index("--thread") + 1] if "--thread" in sys.argv else "default"
    conn = sqlite3.connect(DATA / "chats.sqlite", check_same_thread=False)
    graph = construir(SqliteSaver(conn))
    config = {"configurable": {"thread_id": thread}}
    previos = graph.get_state(config).values.get("messages", [])
    print(f"Thread '{thread}' con {len(previos)} mensajes guardados. 'salir' para terminar.")
    while (texto := input("\ntú> ").strip()).lower() not in {"salir", "exit", ""}:
        r = graph.invoke({"messages": [HumanMessage(texto)]}, config)
        print("bot>", r["messages"][-1].content)
    sys.exit()


# ---------------------------------------------------------------------------
# 1) Threads: memorias separadas
# ---------------------------------------------------------------------------
graph = construir(InMemorySaver())

titulo("1) Mismo grafo, dos threads = dos memorias independientes")
decir(graph, "ana", "Hola, me llamo Ana y me encanta el café de Chiapas.")
decir(graph, "ana", "¿Cómo me llamo y qué me gusta?")
decir(graph, "beto", "¿Cómo me llamo?")

# ---------------------------------------------------------------------------
# 2) Inspeccionar el state guardado
# ---------------------------------------------------------------------------
cfg_ana = {"configurable": {"thread_id": "ana"}}
snap = graph.get_state(cfg_ana)

titulo("2) get_state(): la última foto del thread 'ana'")
print(f"  mensajes guardados: {len(snap.values['messages'])}")
print(f"  siguiente nodo:     {snap.next or '(ninguno, terminó)'}")
print(f"  checkpoint_id:      {snap.config['configurable']['checkpoint_id']}")

titulo("2) get_state_history(): todas las fotos (más reciente primero)")
historia = list(graph.get_state_history(cfg_ana))
for s in historia:
    print(
        f"  step={s.metadata['step']:>2}  source={s.metadata['source']:<6} "
        f"mensajes={len(s.values.get('messages', []))}  next={s.next}"
    )

# ---------------------------------------------------------------------------
# 3) Time travel: volver al final del PRIMER turno y tomar otro camino
# ---------------------------------------------------------------------------
titulo("3) Time travel: fork desde el final del primer turno")
fin_turno_1 = next(
    s for s in reversed(historia) if len(s.values.get("messages", [])) == 2 and not s.next
)
print(f"  Volvemos al checkpoint {fin_turno_1.config['configurable']['checkpoint_id']}")
print("  (en esta rama, la pregunta '¿Cómo me llamo y qué me gusta?' nunca ocurrió)\n")
decir(graph, "ana", "¿Qué bebida te dije que me gusta?", config=fin_turno_1.config)
print(f"  El thread ahora apunta a la rama nueva: {len(graph.get_state(cfg_ana).values['messages'])} mensajes")
print(f"  ...pero la historia vieja sigue ahí: {len(list(graph.get_state_history(cfg_ana)))} checkpoints")

# ---------------------------------------------------------------------------
# 4) Persistencia real en disco con SQLite
# ---------------------------------------------------------------------------
titulo("4) SqliteSaver: la memoria sobrevive a que cierres el programa")


class Visitas(TypedDict):
    ejecuciones: Annotated[int, operator.add]


conn = sqlite3.connect(DATA / "lecciones.sqlite", check_same_thread=False)
contador = (
    StateGraph(Visitas)
    .add_node("contar", lambda state: {"ejecuciones": 1})
    .add_edge(START, "contar")
    .add_edge("contar", END)
    .compile(checkpointer=SqliteSaver(conn))
)
total = contador.invoke({"ejecuciones": 0}, {"configurable": {"thread_id": "contador"}})
print(f"  Has corrido esta lección {total['ejecuciones']} vez/veces. Córrela otra vez y mira.")
print(f"  Archivo: {DATA / 'lecciones.sqlite'}")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Corre `--chat --thread prueba`, cuéntale algo, sal, y vuelve a entrar.
#
# 2. Agrega un comando "/historial" al modo chat que imprima get_state_history
#    del thread actual, y "/deshacer" que regrese al checkpoint anterior
#    (pista: invoca con el config de ese checkpoint).
#
# 3. graph.update_state(config, {"messages": [...]}) escribe en el state como si
#    fuera un nodo. Úsalo para "inyectar" un dato falso en la memoria de Ana
#    y pregúntale. (¡Así se editan memorias desde una UI!)
#
# 4. Baja max_tokens de trim_messages a 60 y conversa 5 turnos. ¿Cuándo empieza
#    a olvidar? ¿Qué se pierde primero?
#
# 5. Para borrar mensajes del state de verdad: devuelve
#    {"messages": [RemoveMessage(id=m.id) for m in viejos]} desde un nodo.
#    Haz un nodo "olvidar" que borre todo excepto los últimos 4.
