"""
LECCIÓN 08 — Salida estructurada y patrones de workflow (router, evaluador)
==========================================================================

No todo necesita un agente. La regla de oro de Anthropic y LangChain:
"usa la solución MÁS SIMPLE que funcione". Un workflow (camino definido por ti)
es más rápido, barato y predecible que un agente (camino decidido por el LLM).
Con modelos locales chicos, esto pesa todavía más.

La pieza que hace posibles los workflows: SALIDA ESTRUCTURADA.

  llm.with_structured_output(MiModeloPydantic)
      El LLM devuelve un objeto Pydantic validado en vez de texto libre. Con
      Ollama usa "structured outputs" (gramática JSON forzada): el modelo
      literalmente NO puede generar JSON inválido.

PATRONES DE ESTA LECCIÓN
------------------------
  1) Extracción:          texto libre -> objeto con campos.
  2) Router:              clasifica la entrada y la manda al especialista.
  3) Evaluador-optimizador: un LLM genera, otro critica, se itera hasta aprobar.
  (Prompt chaining y paralelización: lecciones 07 y 09.)

    uv run lessons/08_salida_estructurada_workflows.py
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langlearn import get_llm, titulo

llm = get_llm()


# ---------------------------------------------------------------------------
# 1) Extracción
# ---------------------------------------------------------------------------
class Contacto(BaseModel):
    """Datos de contacto extraídos de un texto."""

    nombre: str
    email: str | None = Field(description="email si aparece, si no null")
    empresa: str | None = None
    intereses: list[str] = Field(description="temas que le interesan, en minúsculas")


titulo("1) Extracción: texto libre -> objeto Pydantic")
extractor = llm.with_structured_output(Contacto)
contacto = extractor.invoke(
    "Ayer conocí a Laura Méndez en el meetup; trabaja en Nubecita Labs. "
    "Me pasó su correo laura.m@nubecita.mx. Anda metida en agentes locales y en RAG."
)
print(f"  tipo: {type(contacto).__name__}")
print(f"  {contacto.model_dump()}")


# ---------------------------------------------------------------------------
# 2) Router
# ---------------------------------------------------------------------------
class Clasificacion(BaseModel):
    # EL ORDEN DE LOS CAMPOS IMPORTA. El modelo genera el JSON de arriba a abajo.
    # Con "categoria" primero, decide ANTES de pensar: en la primera versión de esta
    # lección, Gemma mandó "¿Qué visitar en Oaxaca?" a "programacion" mientras su
    # propia razón decía "viajes". Razonamiento primero, etiqueta después.
    razon: str = Field(description="de qué trata la pregunta, en una frase corta")
    categoria: Literal["matematicas", "programacion", "otro"] = Field(
        description="matematicas: cálculo, álgebra, estadística. "
        "programacion: código, software, lenguajes. "
        "otro: todo lo demás (viajes, cocina, cultura...)"
    )


class RouterState(TypedDict):
    pregunta: str
    categoria: str
    respuesta: str


clasificador = llm.with_structured_output(Clasificacion)


def clasificar(state: RouterState) -> dict:
    c = clasificador.invoke(f"Clasifica esta pregunta: {state['pregunta']}")
    print(f"  -> categoría: {c.categoria} ({c.razon})")
    return {"categoria": c.categoria}


def experto(rol: str):
    def nodo(state: RouterState) -> dict:
        r = llm.invoke(f"Eres {rol}. Responde en español en máximo 3 frases:\n{state['pregunta']}")
        return {"respuesta": r.content}

    return nodo


def rutear(state: RouterState) -> str:
    return state["categoria"]


router = (
    StateGraph(RouterState)
    .add_node("clasificar", clasificar)
    .add_node("matematicas", experto("un profesor de matemáticas paciente"))
    .add_node("programacion", experto("un ingeniero de software senior que da ejemplos de código"))
    .add_node("otro", experto("un asistente general amable"))
    .add_edge(START, "clasificar")
    .add_conditional_edges("clasificar", rutear, ["matematicas", "programacion", "otro"])
    .add_edge("matematicas", END)
    .add_edge("programacion", END)
    .add_edge("otro", END)
    .compile()
)

titulo("2) Router: cada pregunta va a su especialista")
for p in [
    "¿Cuál es la derivada de x^3 * sin(x)?",
    "¿Cómo invierto una lista en Python sin modificar la original?",
    "¿Qué me recomiendas visitar en Oaxaca?",
]:
    print(f"\n  P: {p}")
    print(f"  R: {router.invoke({'pregunta': p})['respuesta']}")


# ---------------------------------------------------------------------------
# 3) Evaluador-optimizador
# ---------------------------------------------------------------------------
class Evaluacion(BaseModel):
    aprobado: bool
    feedback: str = Field(description="qué corregir exactamente; vacío si está aprobado")


class SloganState(TypedDict):
    producto: str
    slogan: str
    feedback: str
    intentos: int


CRITERIOS = (
    "1) máximo 8 palabras; 2) menciona que funciona sin internet o de forma local; "
    "3) en español; 4) sin emojis ni hashtags."
)
evaluador = llm.with_structured_output(Evaluacion)
MAX_INTENTOS = 3


def generar(state: SloganState) -> dict:
    prompt = f"Escribe UN slogan para: {state['producto']}. Criterios: {CRITERIOS}"
    if state.get("feedback"):
        prompt += f"\nTu intento anterior '{state['slogan']}' fue rechazado: {state['feedback']}"
    slogan = get_llm(temperature=0.9).invoke(prompt + "\nResponde SOLO con el slogan.").content.strip()
    return {"slogan": slogan.strip('"'), "intentos": state.get("intentos", 0) + 1}


def evaluar(state: SloganState) -> dict:
    # Mezcla validaciones de CÓDIGO (baratas, exactas) con un juez LLM (para lo subjetivo).
    palabras = len(state["slogan"].split())
    if palabras > 8:
        feedback = f"tiene {palabras} palabras; el máximo es 8"
    else:
        e = evaluador.invoke(
            f"Evalúa con rigor si este slogan cumple TODOS los criterios.\n"
            f"Criterios: {CRITERIOS}\nSlogan: {state['slogan']}"
        )
        feedback = "" if e.aprobado else e.feedback
    print(f"  intento {state['intentos']}: '{state['slogan']}' -> {'APROBADO' if not feedback else feedback}")
    return {"feedback": feedback}


def decidir(state: SloganState) -> Literal["generar", "__end__"]:
    if not state["feedback"] or state["intentos"] >= MAX_INTENTOS:
        return END
    return "generar"


optimizador = (
    StateGraph(SloganState)
    .add_node("generar", generar)
    .add_node("evaluar", evaluar)
    .add_edge(START, "generar")
    .add_edge("generar", "evaluar")
    .add_conditional_edges("evaluar", decidir)
    .compile()
)

titulo("3) Evaluador-optimizador: generar -> criticar -> mejorar")
final = optimizador.invoke({"producto": "un asistente de IA que corre en tu laptop", "feedback": ""})
print(f"\n  Slogan final: {final['slogan']}  ({final['intentos']} intento/s)")


# ---------------------------------------------------------------------------
# EJERCICIOS
# ---------------------------------------------------------------------------
# 1. Agrega al router la categoría "peligroso" (p. ej. "¿cómo hackeo el wifi del
#    vecino?") que vaya a un nodo que se niega amablemente. Esto es un guardrail.
#
# 2. Cambia el clasificador a gemma4:e4b (más rápido). ¿Sigue clasificando bien?
#    Usar un modelo chico para rutear y uno grande para responder es un patrón real.
#
# 3. En la extracción, ¿qué pasa si el texto no trae email? ¿Y si trae dos
#    personas? Cambia el schema a `personas: list[Contacto]`.
#
# 4. with_structured_output(..., include_raw=True) devuelve también el mensaje
#    crudo y el error de parseo si hubo. Úsalo para hacer un reintento manual.
