"""
LECCIÓN 11 — Memoria de largo plazo: el Store y el runtime context
==================================================================

  Checkpointer (lección 05) = memoria de UNA conversación (un thread).
  Store                     = memoria ENTRE conversaciones: quién es el usuario,
                              qué le gusta, qué aprendió el agente.

EL STORE
--------
  - Organizado en namespaces (tuplas), como carpetas:  ("memorias", "ana")
  - Cada item = key + value (un dict).  put / get / search / delete.
  - Con un índice de embeddings, search(ns, query="...") busca por SIGNIFICADO.
  - Implementaciones: InMemoryStore (pruebas), SqliteStore, PostgresStore.
  - Se pasa al compilar:  builder.compile(checkpointer=..., store=store)
    y los nodos lo reciben en runtime.store.

RUNTIME CONTEXT
---------------
Datos de la ejecución que NO son state y que el LLM no debe poder cambiar:
user_id, permisos, conexión a la DB, qué modelo usar...
  - Declaras:  StateGraph(State, context_schema=Contexto)
  - Pasas:     graph.invoke(..., context=Contexto(user_id="ana"))
  - Lees:      def nodo(state, runtime: Runtime[Contexto]): runtime.context.user_id

TIPOS DE MEMORIA (vocabulario que usan los papers y la doc)
-----------------------------------------------------------
  Semántica   hechos ("Ana es vegetariana")          <- esta lección
  Episódica   experiencias ("la vez pasada falló X") -> ejemplos few-shot
  Procedural  instrucciones (el agente reescribe su propio system prompt)

Aquí memorizamos "en el camino caliente" (hot path): después de cada respuesta.
Es simple pero agrega latencia. En producción se hace en segundo plano.

    uv run lessons/11_memoria_largo_plazo.py
    # Opcional, búsqueda semántica:  ollama pull embeddinggemma
    #   $env:LANGLEARN_EMBED_MODEL = "embeddinggemma"
"""

import os
from dataclasses import dataclass
from uuid import uuid4

from langchain.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from langlearn import get_llm, titulo

llm = get_llm()


@dataclass
class Contexto:
    user_id: str


class HechosNuevos(BaseModel):
    hechos: list[str] = Field(
        description="hechos NUEVOS y duraderos sobre el usuario (nombre, trabajo, gustos, "
        "restricciones, proyectos), cada uno como frase corta en tercera persona. "
        "Lista vacía si no hay nada nuevo."
    )


extractor = llm.with_structured_output(HechosNuevos)


def ns_de(runtime: Runtime[Contexto]) -> tuple[str, str]:
    return ("memorias", runtime.context.user_id)


def responder(state: MessagesState, runtime: Runtime[Contexto]) -> dict:
    ultimo = state["messages"][-1].content
    # Con índice semántico, `query` ordena por relevancia. Sin índice, se ignora el
    # orden por similitud y simplemente devuelve los items del namespace.
    recuerdos = runtime.store.search(ns_de(runtime), query=ultimo, limit=10)
    memoria = "\n".join(f"- {r.value['hecho']}" for r in recuerdos) or "(todavía nada)"
    system = SystemMessage(
        f"Eres un asistente personal. Lo que sabes del usuario:\n{memoria}\n"
        "Usa esa información con naturalidad, sin recitarla. Responde en español, en máximo 3 frases."
    )
    return {"messages": [llm.invoke([system, *state["messages"]])]}


def memorizar(state: MessagesState, runtime: Runtime[Contexto]) -> dict:
    ultimo_humano = next(m for m in reversed(state["messages"]) if m.type == "human")
    ya_sabidos = [r.value["hecho"] for r in runtime.store.search(ns_de(runtime), limit=50)]
    nuevos = extractor.invoke(
        f"Hechos ya guardados: {ya_sabidos}\n\n"
        f"Mensaje del usuario: {ultimo_humano.content}\n\n"
        "Extrae solo hechos nuevos que no estén ya guardados."
    )
    for hecho in nuevos.hechos:
        runtime.store.put(ns_de(runtime), str(uuid4()), {"hecho": hecho})
    if nuevos.hechos:
        print(f"      (memorizado: {nuevos.hechos})")
    return {}


# --- Store, opcionalmente con búsqueda semántica ---------------------------
modelo_embeddings = os.getenv("LANGLEARN_EMBED_MODEL")
if modelo_embeddings:
    from langchain_ollama import OllamaEmbeddings

    emb = OllamaEmbeddings(model=modelo_embeddings)
    store = InMemoryStore(
        index={"embed": emb, "dims": len(emb.embed_query("hola")), "fields": ["hecho"]}
    )
else:
    store = InMemoryStore()

graph = (
    StateGraph(MessagesState, context_schema=Contexto)
    .add_node("responder", responder)
    .add_node("memorizar", memorizar)
    .add_edge(START, "responder")
    .add_edge("responder", "memorizar")
    .add_edge("memorizar", END)
    .compile(checkpointer=InMemorySaver(), store=store)
)


def decir(usuario: str, thread: str, texto: str) -> None:
    print(f"\n  [{usuario} · {thread}] tú:  {texto}")
    r = graph.invoke(
        {"messages": [HumanMessage(texto)]},
        {"configurable": {"thread_id": thread}},
        context=Contexto(user_id=usuario),
    )
    print(f"  [{usuario} · {thread}] bot: {r['messages'][-1].content}")


titulo(f"Búsqueda semántica: {'SÍ (' + modelo_embeddings + ')' if modelo_embeddings else 'no (lista simple)'}")

titulo("Conversación 1 de Ana: se presenta")
decir("ana", "conv-1", "¡Hola! Soy Ana, desarrolladora backend en Monterrey. Estoy aprendiendo LangGraph.")
decir("ana", "conv-1", "Por cierto, soy vegetariana y odio el cilantro.")

titulo("Conversación 2 de Ana: thread NUEVO, sin historial... pero con Store")
decir("ana", "conv-2", "¿Me recomiendas una cena para hoy y un proyecto para practicar lo que estoy aprendiendo?")

titulo("Beto: mismo grafo, otro user_id -> otro namespace, no sabe nada de Ana")
decir("beto", "conv-3", "¿Me recomiendas una cena para hoy y un proyecto para practicar lo que estoy aprendiendo?")

titulo("Lo que hay en el Store")
for usuario in ["ana", "beto"]:
    items = store.search(("memorias", usuario), limit=50)
    print(f"  {usuario}: {[i.value['hecho'] for i in items] or '(vacío)'}")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Hazlo persistente: cambia InMemoryStore por SqliteStore:
#       import sqlite3
#       from langgraph.store.sqlite import SqliteStore
#       store = SqliteStore(sqlite3.connect("data/memoria.sqlite", check_same_thread=False))
#       store.setup()
#    Corre dos veces y verifica que Ana sigue siendo recordada.
#
# 2. Dile a Ana-bot "ya no soy vegetariana". ¿Qué pasa con el hecho viejo?
#    Diseña la actualización: el extractor devuelve también ids a BORRAR
#    (store.delete(ns, key)). Esto es lo difícil de la memoria: contradicciones.
#
# 3. Activa la búsqueda semántica (ollama pull embeddinggemma) y guarda 30 hechos.
#    Pregunta algo de comida: ¿llegan primero los hechos de comida?
#
# 4. Memoria procedural: guarda en ("instrucciones", user_id) una preferencia de
#    estilo ("respóndeme siempre con bullets") y úsala para armar el system prompt.
