"""
PROYECTO FINAL — Asistente local de archivos
============================================

Un agente de verdad, 100% local, que junta todo el curso:

  Lección 04  loop ReAct con tools (listar, leer, buscar, escribir)
  Lección 05  memoria persistente en SQLite + trimming del contexto
  Lección 06  escribir_archivo pide aprobación mostrando un DIFF
  Lección 07  streaming de tokens + eventos de tools en vivo
  Seguridad   las tools solo pueden tocar la carpeta capstone/workspace/

    uv run capstone/asistente_archivos.py                      # chat interactivo
    uv run capstone/asistente_archivos.py --thread notas       # otra conversación
    uv run capstone/asistente_archivos.py --prompt "¿Qué archivos tengo?"
    uv run capstone/asistente_archivos.py --prompt "..." --auto-aprobar

Lee el código de arriba a abajo: ya sabes qué hace cada línea.
"""

from __future__ import annotations

import argparse
import difflib
import sqlite3
from datetime import date
from pathlib import Path

from langchain.messages import SystemMessage
from langchain.tools import tool
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from langlearn import MODEL, NUM_CTX, get_llm

RAIZ = Path(__file__).resolve().parent
WORKSPACE = (RAIZ / "workspace").resolve()
DB = RAIZ.parent / "data" / "asistente.sqlite"

ARCHIVOS_DE_EJEMPLO = {
    "compras.txt": "- tortillas\n- frijoles\n- café de Chiapas\n",
    "ideas.md": "# Ideas\n\n- Agente que resuma mis notas cada viernes\n- Bot que clasifique mis gastos\n",
    "proyectos/agente-local.md": (
        "# Agente local\n\nEstado: en progreso\n\n## Pendientes\n"
        "- [x] Terminar lecciones 01-06\n- [ ] Agregar memoria de largo plazo\n- [ ] Probar con Qwen\n"
    ),
}


def sembrar_workspace() -> None:
    if WORKSPACE.exists():
        return
    for ruta, contenido in ARCHIVOS_DE_EJEMPLO.items():
        destino = WORKSPACE / ruta
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(contenido, encoding="utf-8")


def _resolver(ruta: str) -> Path:
    """Convierte una ruta del LLM en una ruta real DENTRO del workspace.

    Nunca confíes en una ruta que viene de un modelo: "../../.ssh/id_rsa" o
    "C:/Windows" son rutas válidas. Resolvemos y verificamos que siga adentro.
    """
    destino = (WORKSPACE / ruta).resolve()
    if not destino.is_relative_to(WORKSPACE):
        raise ValueError(f"'{ruta}' está fuera de la carpeta de trabajo; no tengo permiso.")
    return destino


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def listar_archivos() -> str:
    """Lista todos los archivos de la carpeta de trabajo con su tamaño en bytes."""
    archivos = sorted(p for p in WORKSPACE.rglob("*") if p.is_file())
    if not archivos:
        return "La carpeta de trabajo está vacía."
    return "\n".join(f"{p.relative_to(WORKSPACE).as_posix()} ({p.stat().st_size} B)" for p in archivos)


@tool
def leer_archivo(ruta: str) -> str:
    """Lee un archivo de texto de la carpeta de trabajo.

    Args:
        ruta: ruta relativa a la carpeta de trabajo, p. ej. "proyectos/agente-local.md".
    """
    try:
        destino = _resolver(ruta)
    except ValueError as e:
        return f"Error: {e}"
    if not destino.is_file():
        return f"Error: no existe '{ruta}'. Usa listar_archivos para ver qué hay."
    return destino.read_text(encoding="utf-8")[:20_000]


@tool
def buscar_texto(texto: str) -> str:
    """Busca un texto (sin distinguir mayúsculas) en todos los archivos de la carpeta
    de trabajo y devuelve las líneas que coinciden como ruta:línea: contenido.

    Args:
        texto: lo que quieres encontrar.
    """
    hallazgos = []
    for p in sorted(WORKSPACE.rglob("*")):
        if not p.is_file():
            continue
        for n, linea in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if texto.lower() in linea.lower():
                hallazgos.append(f"{p.relative_to(WORKSPACE).as_posix()}:{n}: {linea.strip()}")
    return "\n".join(hallazgos[:30]) or f"No encontré '{texto}'."


@tool
def escribir_archivo(ruta: str, contenido: str) -> str:
    """Crea o sobrescribe un archivo de texto en la carpeta de trabajo.
    El usuario verá los cambios y debe aprobarlos.

    Para MODIFICAR un archivo existente: primero léelo con leer_archivo y luego
    escribe aquí el contenido COMPLETO nuevo (no solo la parte que cambia).

    Args:
        ruta: ruta relativa a la carpeta de trabajo.
        contenido: el contenido completo del archivo.
    """
    try:
        destino = _resolver(ruta)
    except ValueError as e:
        return f"Error: {e}"

    # Todo lo que va ANTES del interrupt se re-ejecuta al reanudar: solo lecturas aquí.
    anterior = destino.read_text(encoding="utf-8") if destino.is_file() else ""
    diff = "".join(
        difflib.unified_diff(
            anterior.splitlines(keepends=True),
            contenido.splitlines(keepends=True),
            fromfile=f"a/{ruta}",
            tofile=f"b/{ruta}",
        )
    )
    decision = interrupt({"ruta": ruta, "nuevo": not destino.is_file(), "diff": diff})

    if decision.get("tipo") != "aprobar":
        return f"El usuario RECHAZÓ escribir '{ruta}'. Motivo: {decision.get('motivo') or 'ninguno'}."
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(contenido, encoding="utf-8")
    return f"Guardado '{ruta}' ({len(contenido)} caracteres)."


TOOLS = [listar_archivos, leer_archivo, buscar_texto, escribir_archivo]

# ---------------------------------------------------------------------------
# Grafo
# ---------------------------------------------------------------------------
SYSTEM = f"""Eres un asistente que gestiona las notas y archivos del usuario en una carpeta local.
Hoy es {date.today().isoformat()}.
- Usa listar_archivos / buscar_texto para orientarte; no adivines nombres de archivo.
- Antes de modificar un archivo, léelo.
- No inventes contenido de archivos que no has leído.
- Responde en español, breve y directo."""

llm = get_llm().bind_tools(TOOLS)


def agente(state: MessagesState) -> dict:
    contexto = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=int(NUM_CTX * 0.6),  # deja espacio para el system prompt, las tools y la respuesta
        start_on="human",
    )
    return {"messages": [llm.invoke([SystemMessage(SYSTEM), *contexto])]}


def construir_grafo(checkpointer):
    b = StateGraph(MessagesState)
    b.add_node("agente", agente)
    b.add_node("tools", ToolNode(TOOLS))
    b.add_edge(START, "agente")
    b.add_conditional_edges("agente", tools_condition)
    b.add_edge("tools", "agente")
    return b.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Interfaz de terminal
# ---------------------------------------------------------------------------
def pedir_aprobacion(solicitud: dict, auto_aprobar: bool) -> dict:
    accion = "CREAR" if solicitud["nuevo"] else "MODIFICAR"
    print(f"\n  ┌─ El agente quiere {accion} '{solicitud['ruta']}':")
    for linea in (solicitud["diff"] or "(sin cambios)\n").splitlines():
        print(f"  │ {linea}")
    print("  └─")
    if auto_aprobar:
        print("  (auto-aprobado)")
        return {"tipo": "aprobar"}
    respuesta = input("  ¿Aprobar? [s/N] o escribe un motivo para rechazar: ").strip()
    if respuesta.lower() in {"s", "si", "sí", "y", "yes"}:
        return {"tipo": "aprobar"}
    return {"tipo": "rechazar", "motivo": respuesta}


def turno(graph, entrada, config: dict, auto_aprobar: bool) -> None:
    """Corre un turno completo: streaming + tools + (posibles) aprobaciones."""
    while True:
        solicitud = None
        escribiendo = False
        for chunk in graph.stream(entrada, config, stream_mode=["messages", "updates"], version="v2"):
            if chunk["type"] == "messages":
                token, meta = chunk["data"]
                if meta["langgraph_node"] == "agente" and token.content:
                    if not escribiendo:
                        print("\nasistente> ", end="")
                        escribiendo = True
                    print(token.content, end="", flush=True)
            else:  # updates
                for nodo, cambio in chunk["data"].items():
                    if nodo == "__interrupt__":
                        solicitud = cambio[0].value
                    elif nodo == "agente":
                        for tc in cambio["messages"][-1].tool_calls:
                            args = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in tc["args"].items())
                            print(f"\n  · {tc['name']}({args})", end="")
                            escribiendo = False
                    elif nodo == "tools":
                        for m in cambio["messages"]:
                            primera = (m.content.splitlines() or [""])[0][:70]
                            print(f"\n    ↳ {primera}", end="")
        print()
        if solicitud is None:
            return
        entrada = Command(resume=pedir_aprobacion(solicitud, auto_aprobar))


def main() -> None:
    parser = argparse.ArgumentParser(description="Asistente local de archivos")
    parser.add_argument("--thread", default="principal", help="id de la conversación")
    parser.add_argument("--prompt", help="un solo mensaje, sin modo interactivo")
    parser.add_argument("--auto-aprobar", action="store_true", help="aprueba escrituras sin preguntar")
    args = parser.parse_args()

    sembrar_workspace()
    DB.parent.mkdir(exist_ok=True)
    graph = construir_grafo(SqliteSaver(sqlite3.connect(DB, check_same_thread=False)))
    config = {"configurable": {"thread_id": args.thread}, "recursion_limit": 40}

    if args.prompt:
        turno(graph, {"messages": [("user", args.prompt)]}, config, args.auto_aprobar)
        return

    previos = len(graph.get_state(config).values.get("messages", []))
    print(f"Asistente de archivos · modelo {MODEL} · thread '{args.thread}' ({previos} mensajes previos)")
    print(f"Carpeta: {WORKSPACE}")
    print("Comandos: /salir  /nuevo  /estado")
    while True:
        texto = input("\ntú> ").strip()
        if not texto:
            continue
        if texto == "/salir":
            break
        if texto == "/nuevo":
            config["configurable"]["thread_id"] = f"{args.thread}-{date.today():%Y%m%d}-{previos}"
            previos += 1
            print(f"Nueva conversación: {config['configurable']['thread_id']}")
            continue
        if texto == "/estado":
            estado = graph.get_state(config)
            print(f"thread={config['configurable']['thread_id']} mensajes={len(estado.values.get('messages', []))}")
            continue
        turno(graph, {"messages": [("user", texto)]}, config, args.auto_aprobar)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# RETOS (aquí es donde te vuelves experto)
# ---------------------------------------------------------------------------
# 1. Memoria de largo plazo (lección 11): que recuerde tus preferencias entre threads.
# 2. Tool `editar_archivo(ruta, buscar, reemplazar)` para cambios chicos sin
#    reescribir todo (los modelos chicos se equivocan menos así).
# 3. Búsqueda semántica sobre tus notas con OllamaEmbeddings + un vector store.
# 4. Comando /deshacer usando get_state_history (lección 05).
# 5. Evals: escribe 10 pedidos con su resultado esperado y mide qué % resuelve
#    gemma4:12b vs gemma4:e4b. Sin evals no sabes si un cambio mejora o empeora.
# 6. Sírvelo por HTTP con FastAPI + astream (lección 07) y hazle una UI.
# 7. Conéctale tools vía MCP con langchain-mcp-adapters.
