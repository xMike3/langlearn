"""
LECCIÓN 12 — La Functional API: LangGraph sin dibujar grafos
============================================================

Todo lo que viste (checkpoints, interrupts, streaming, memoria) también funciona
con Python normal: ifs, whiles y funciones. Dos decoradores:

  @task         Una unidad de trabajo (llamar al LLM, ejecutar una tool...).
                Llamarla devuelve un FUTURO: varias tasks lanzadas seguidas corren
                en paralelo; .result() espera el valor.
                Su resultado se guarda en el checkpoint.

  @entrypoint   La función principal. Recibe checkpointer/store. Se usa igual que
                un grafo compilado: invoke, stream, Command(resume=...).
                previous   -> lo que devolvió la ejecución anterior del mismo thread
                entrypoint.final(value=..., save=...) -> devuelves una cosa y
                guardas otra para la próxima vez.

¿GRAPH API O FUNCTIONAL API?
----------------------------
  Graph API        Visualizable, estado explícito con reducers, ideal para flujos
                   con muchas ramas, multi-agente y equipos que necesitan "ver" el flujo.
  Functional API   Menos ceremonia. Ideal para meter persistencia/HITL a código que
                   ya existe, y para lógica con mucho control de flujo (loops, try).
Usan el MISMO runtime por debajo. Puedes mezclarlas.

DIFERENCIA CLAVE CON HITL (compárala con la lección 06)
-------------------------------------------------------
Al reanudar tras un interrupt, el entrypoint corre desde el principio, PERO las
tasks que ya terminaron no se re-ejecutan: su resultado sale del checkpoint.
Por eso el trabajo caro o con efectos secundarios va dentro de una @task.

    uv run lessons/12_functional_api.py
"""

from langchain.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from langlearn import get_llm, titulo
from langlearn.herramientas import buscar_producto, calcular

llm = get_llm()


# ---------------------------------------------------------------------------
# 1) Workflow: tareas en paralelo con futuros
# ---------------------------------------------------------------------------
@task
def traducir(texto: str, idioma: str) -> str:
    return llm.invoke(f"Traduce al {idioma}. Responde SOLO con la traducción:\n{texto}").content


@entrypoint()
def traductor(texto: str) -> dict:
    futuros = {idioma: traducir(texto, idioma) for idioma in ["inglés", "francés", "portugués"]}
    return {idioma: f.result() for idioma, f in futuros.items()}


titulo("1) Workflow con tasks paralelas")
for idioma, traduccion in traductor.invoke("Los agentes locales protegen tu privacidad.").items():
    print(f"  {idioma:<10} {traduccion}")


# ---------------------------------------------------------------------------
# 2) El agente ReAct de la lección 04, ahora en ~15 líneas de Python normal
# ---------------------------------------------------------------------------
TOOLS = [buscar_producto, calcular]
TOOLS_POR_NOMBRE = {t.name: t for t in TOOLS}
llm_tools = llm.bind_tools(TOOLS)
SYSTEM = SystemMessage("Eres un vendedor. Usa las tools para precios y cuentas. Responde breve, en español.")


@task
def llamar_modelo(mensajes: list):
    return llm_tools.invoke([SYSTEM, *mensajes])


@task
def ejecutar_tool(tool_call: dict):
    # Invocar una tool con el tool_call completo devuelve directamente un ToolMessage.
    return TOOLS_POR_NOMBRE[tool_call["name"]].invoke(tool_call)


@entrypoint(checkpointer=InMemorySaver())
def agente(nuevos: list, previous: list | None = None):
    mensajes = add_messages(previous or [], nuevos)  # memoria del thread
    respuesta = llamar_modelo(mensajes).result()
    while respuesta.tool_calls:
        futuros = [ejecutar_tool(tc) for tc in respuesta.tool_calls]  # en paralelo
        mensajes = add_messages(mensajes, [respuesta, *[f.result() for f in futuros]])
        respuesta = llamar_modelo(mensajes).result()
    mensajes = add_messages(mensajes, respuesta)
    # Devolvemos solo el texto, pero GUARDAMOS todo el historial para el próximo turno.
    return entrypoint.final(value=respuesta.content, save=mensajes)


titulo("2) Agente ReAct con Functional API (con memoria por thread)")
cfg = {"configurable": {"thread_id": "cliente-1"}}
for pregunta in ["¿Cuánto cuestan 4 mouse inalámbricos?", "¿Y si agrego un teclado mecánico?"]:
    print(f"\n  tú:     {pregunta}")
    print(f"  agente: {agente.invoke([('user', pregunta)], cfg)}")


# ---------------------------------------------------------------------------
# 3) Human-in-the-loop: las tasks terminadas NO se repiten al reanudar
# ---------------------------------------------------------------------------
@task
def redactar_anuncio(producto: str) -> str:
    print("    (redactando... esta task cuesta una llamada al LLM)")
    return llm.invoke(f"Escribe un anuncio de 1 frase para: {producto}. Sin emojis.").content


@entrypoint(checkpointer=InMemorySaver())
def publicar(producto: str) -> dict:
    borrador = redactar_anuncio(producto).result()
    decision = interrupt({"borrador": borrador, "pregunta": "¿Publicar? (si/no)"})
    return {"publicado": decision == "si", "texto": borrador}


titulo("3) HITL en la Functional API")
cfg = {"configurable": {"thread_id": "anuncio-1"}}
pausa = None
for chunk in publicar.stream("audífonos bluetooth", cfg, stream_mode="updates"):
    if "__interrupt__" in chunk:
        pausa = chunk["__interrupt__"][0].value
print(f"  En pausa. Borrador: {pausa['borrador']}")
print("  Reanudando con 'si'...  (fíjate: 'redactando...' NO vuelve a salir)")
print(f"  Resultado: {publicar.invoke(Command(resume='si'), cfg)}")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega un tope de 6 vueltas al while del agente. ¿Qué devuelves si se acaba?
#
# 2. Cambia `publicar` para que, si la respuesta es "no", pida con OTRO interrupt
#    instrucciones de cómo mejorar el anuncio y lo vuelva a redactar.
#    (Pista: una task con distintos argumentos SÍ se vuelve a ejecutar.)
#
# 3. Usa agente.stream(..., stream_mode="messages", version="v2") para ver los
#    tokens en vivo. ¿Funciona igual que con la Graph API?
#
# 4. Reescribe el evaluador-optimizador de la lección 08 con la Functional API.
#    ¿Cuál versión te parece más clara? (No hay respuesta correcta.)
