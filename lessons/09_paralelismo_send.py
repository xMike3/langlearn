"""
LECCIÓN 09 — Paralelismo: fan-out estático y map-reduce dinámico con Send
=========================================================================

  Fan-out estático
      Varios edges desde el mismo nodo -> esas ramas corren en el MISMO super-step.
      Sabes de antemano cuántas ramas hay.

  Send (map-reduce dinámico)
      Un router devuelve una LISTA de Send("nodo", payload). LangGraph lanza una
      instancia de "nodo" POR CADA Send, cada una con su propio payload.
      Sirve cuando el número de tareas lo decide el LLM en tiempo de ejecución
      (patrón orquestador-trabajadores: "escribe un reporte de N secciones").
      Los resultados se juntan con un reducer (operator.add).

NOTA SOBRE MODELOS LOCALES
--------------------------
LangGraph sí lanza las llamadas en paralelo, pero Ollama decide cuántas atiende
al mismo tiempo (variable de entorno OLLAMA_NUM_PARALLEL). Si atiende 1, las demás
se encolan. Mira los tiempos que imprime esta lección y experimenta:
    $env:OLLAMA_NUM_PARALLEL = "3"   # y reinicia Ollama
Más paralelismo = más VRAM para el contexto (KV cache). Con 12 GB, mide.

    uv run lessons/09_paralelismo_send.py
"""

import operator
import time
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langlearn import get_llm, titulo

llm = get_llm()


# ---------------------------------------------------------------------------
# 1) Fan-out estático: 3 perspectivas en paralelo -> síntesis
# ---------------------------------------------------------------------------
class AnalisisState(TypedDict):
    tema: str
    perspectivas: Annotated[list[str], operator.add]
    conclusion: str


def perspectiva(nombre: str, instruccion: str):
    def nodo(state: AnalisisState) -> dict:
        t0 = time.perf_counter()
        r = llm.invoke(f"{instruccion} sobre: {state['tema']}. Máximo 40 palabras, en español.")
        print(f"  [{nombre:<11}] terminó en {time.perf_counter() - t0:.1f}s")
        return {"perspectivas": [f"{nombre.upper()}: {r.content}"]}

    return nodo


def sintetizar(state: AnalisisState) -> dict:
    todo = "\n".join(state["perspectivas"])
    r = llm.invoke(
        f"Con estas perspectivas, da UNA recomendación de 2 frases. "
        f"Responde solo con la recomendación, sin opciones ni preámbulo:\n{todo}"
    )
    return {"conclusion": r.content}


b = StateGraph(AnalisisState)
b.add_node("ventajas", perspectiva("ventajas", "Lista las ventajas"))
b.add_node("riesgos", perspectiva("riesgos", "Lista los riesgos"))
b.add_node("costos", perspectiva("costos", "Estima los costos"))
b.add_node("sintetizar", sintetizar)
for rama in ["ventajas", "riesgos", "costos"]:
    b.add_edge(START, rama)
b.add_edge(["ventajas", "riesgos", "costos"], "sintetizar")
b.add_edge("sintetizar", END)
analisis = b.compile()

titulo("1) Fan-out estático")
t0 = time.perf_counter()
r = analisis.invoke({"tema": "migrar los agentes de una empresa de la nube a modelos locales"})
print(f"\n  Conclusión: {r['conclusion']}")
print(f"  Tiempo total: {time.perf_counter() - t0:.1f}s")
print("  ¿Los tiempos de las ramas salieron escalonados (1s, 2s, 3s)? Entonces Ollama las")
print("  encoló. ¿Salieron parecidos? Entonces de verdad corrieron en paralelo en tu GPU.")


# ---------------------------------------------------------------------------
# 2) Orquestador-trabajadores con Send
# ---------------------------------------------------------------------------
class Seccion(BaseModel):
    titulo: str
    enfoque: str = Field(description="qué debe cubrir la sección, en una frase")


MAX_SECCIONES = 3


class Plan(BaseModel):
    secciones: list[Seccion] = Field(description=f"exactamente {MAX_SECCIONES} secciones")


class ReporteState(TypedDict):
    tema: str
    plan: list[Seccion]
    borradores: Annotated[list[str], operator.add]  # aquí caen los resultados de cada worker
    reporte: str


class TrabajadorState(TypedDict):
    # El worker recibe SOLO su payload, no el state completo. Contexto mínimo = mejor
    # para modelos chicos.
    seccion: Seccion


planificador = llm.with_structured_output(Plan)


def planificar(state: ReporteState) -> dict:
    plan = planificador.invoke(
        f"Planea un reporte breve de exactamente {MAX_SECCIONES} secciones sobre: {state['tema']}"
    )
    # Una `description` en el schema es una SUGERENCIA para el modelo, no una garantía.
    # (En una prueba, con "entre 2 y 4 secciones" Gemma generó 8.) Lo que te importa
    # —costo, tiempo, VRAM— lo validas en CÓDIGO.
    secciones = plan.secciones[:MAX_SECCIONES]
    print(f"  El orquestador propuso {len(plan.secciones)} secciones; usamos {len(secciones)}:")
    for s in secciones:
        print(f"    - {s.titulo}")
    return {"plan": secciones}


def asignar_trabajadores(state: ReporteState) -> list[Send]:
    # Esto es un router que devuelve N Sends: N instancias de "escribir" en paralelo.
    return [Send("escribir", {"seccion": s}) for s in state["plan"]]


def escribir(state: TrabajadorState) -> dict:
    s = state["seccion"]
    r = llm.invoke(
        f"Escribe el contenido de la sección '{s.titulo}' ({s.enfoque}). Máximo 60 palabras, "
        "en español. Solo el párrafo: sin título, sin preámbulo, sin listas."
    )
    return {"borradores": [f"## {s.titulo}\n{r.content}"]}


def ensamblar(state: ReporteState) -> dict:
    return {"reporte": f"# {state['tema']}\n\n" + "\n\n".join(state["borradores"])}


reporte = (
    StateGraph(ReporteState)
    .add_node("planificar", planificar)
    .add_node("escribir", escribir)
    .add_node("ensamblar", ensamblar)
    .add_edge(START, "planificar")
    .add_conditional_edges("planificar", asignar_trabajadores, ["escribir"])
    .add_edge("escribir", "ensamblar")
    .add_edge("ensamblar", END)
    .compile()
)

titulo("2) Map-reduce dinámico con Send")
t0 = time.perf_counter()
final = reporte.invoke({"tema": "Cómo elegir un modelo local para agentes", "borradores": []})
print(f"\n{final['reporte']}")
print(f"\n  Tiempo total: {time.perf_counter() - t0:.1f}s")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Los borradores pueden llegar en cualquier orden. Haz que ensamblar los
#    ordene según el plan (pista: devuelve también el índice en el payload).
#
# 2. Agrega un paso de revisión por sección: cada worker escribe Y se auto-evalúa
#    (combina con el evaluador-optimizador de la lección 08).
#
# 3. Mide el tiempo con OLLAMA_NUM_PARALLEL=1 y luego =3. ¿Escala? ¿Y la VRAM?
#    (nvidia-smi en otra terminal mientras corre.)
#
# 4. Con max_concurrency en el config limitas cuántas tareas corre LangGraph a la
#    vez: reporte.invoke(..., config={"max_concurrency": 2}). Útil para no
#    saturar tu GPU.
