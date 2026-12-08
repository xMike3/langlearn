"""Un solo lugar para configurar el modelo local que usan todas las lecciones.

Todo el curso corre contra Ollama en tu máquina. Para cambiar de modelo sin
tocar código, define una variable de entorno antes de correr una lección:

    PowerShell:  $env:LANGLEARN_MODEL = "gemma4:e4b-it-qat"
    Bash:        export LANGLEARN_MODEL=gemma4:e4b-it-qat

Variables disponibles:
    LANGLEARN_MODEL    modelo de chat (default: gemma4:12b-it-qat)
    LANGLEARN_NUM_CTX  ventana de contexto en tokens (default: 8192)
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable

from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama

# En Windows la consola a veces no es UTF-8 y un emoji del modelo revienta el print.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

MODEL = os.getenv("LANGLEARN_MODEL", "gemma4:12b-it-qat")
NUM_CTX = int(os.getenv("LANGLEARN_NUM_CTX", "8192"))


def get_llm(
    model: str | None = None,
    *,
    temperature: float = 0.0,
    reasoning: bool = False,
    **kwargs,
) -> ChatOllama:
    """Devuelve un ChatOllama listo para usar en un nodo de LangGraph.

    - temperature=0: los agentes necesitan ser predecibles (sobre todo al llamar tools).
    - reasoning=False: Gemma 4 "piensa" por defecto; apagarlo hace las lecciones más
      rápidas. Actívalo (reasoning=True) para tareas difíciles; el razonamiento llega en
      message.additional_kwargs["reasoning_content"].
    - num_ctx: Ollama trunca EN SILENCIO lo que no cabe en la ventana. Si tu agente
      "olvida" el system prompt en conversaciones largas, esta es la causa #1.
    """
    kwargs.setdefault("num_ctx", NUM_CTX)
    return ChatOllama(
        model=model or MODEL,
        temperature=temperature,
        reasoning=reasoning,
        **kwargs,
    )


def titulo(texto: str) -> None:
    """Imprime un encabezado de sección para que la salida de cada lección se lea fácil."""
    print(f"\n{'=' * 72}\n  {texto}\n{'=' * 72}")


def mostrar(messages: Iterable[BaseMessage]) -> None:
    """Imprime una lista de mensajes con el formato bonito de LangChain."""
    for m in messages:
        m.pretty_print()
