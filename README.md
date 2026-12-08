# LangGraph de cero a experto: agentes 100% locales

Curso práctico de [LangGraph](https://www.langchain.com/langgraph) donde **todo corre en tu máquina** con Ollama.
Cada lección es un script que se ejecuta, se lee de arriba a abajo y termina con ejercicios.
Todas se probaron contra `gemma4:12b-it-qat` en una RTX 5070 Ti (12 GB).

> **LangGraph en una frase:** un motor para ejecutar grafos con estado, con persistencia, pausas
> humanas y streaming de serie. El LLM es solo un nodo más. Por eso sirve para agentes *confiables*.

## Arranque

```powershell
uv sync                                  # instala dependencias (una vez)
uv run lessons/00_verificar_entorno.py   # verifica Ollama + tool calling
uv run lessons/01_grafo_basico.py        # y sigue en orden
```

Para cambiar de modelo sin tocar código:

```powershell
$env:LANGLEARN_MODEL = "gemma4:e4b-it-qat"   # más rápido, menos capaz
$env:LANGLEARN_NUM_CTX = "16384"             # más contexto, más VRAM
```

Sirve cualquier modelo de Ollama que tenga la capacidad `tools` (revísalo con `ollama show <modelo>`).

## La ruta

| # | Lección | Lo que dominas | ¿LLM? |
|---|---------|----------------|:----:|
| 00 | `verificar_entorno` | Que tu stack sirve para agentes | ✔ |
| 01 | `grafo_basico` | State, nodos, edges, **reducers**, super-steps | — |
| 02 | `ramas_y_ciclos` | Conditional edges, ciclos, `Command`, `recursion_limit` | — |
| 03 | `chatbot_local` | `MessagesState`, `add_messages`, streaming de tokens, reasoning | ✔ |
| 04 | `agente_react` | **El loop agente↔tools a mano**, `ToolNode`, schema de tools | ✔ |
| 05 | `memoria_threads` | Checkpointers, `thread_id`, historial, **time travel**, SQLite, trimming | ✔ |
| 06 | `human_in_the_loop` | `interrupt()`, `Command(resume=)`, aprobar/editar/rechazar, breakpoints | ✔ |
| 07 | `streaming` | Modos `values/updates/messages/custom`, `version="v2"`, async | ✔ |
| 08 | `salida_estructurada_workflows` | Pydantic outputs, router, evaluador-optimizador | ✔ |
| 09 | `paralelismo_send` | Fan-out/fan-in, **`Send`** (map-reduce), orquestador-trabajadores | ✔ |
| 10 | `multiagente_subgrafos` | Subgrafos, supervisor multi-agente | ✔ |
| 11 | `memoria_largo_plazo` | **Store**, namespaces, `Runtime` context, memoria entre threads | ✔ |
| 12 | `functional_api` | `@entrypoint` / `@task`, futuros, HITL sin grafo | ✔ |
| 13 | `create_agent_middleware` | `create_agent`, middleware propio y prefabricado | ✔ |
| 🏁 | `capstone/asistente_archivos.py` | Todo junto: un agente de archivos real con sandbox, diff y aprobación | ✔ |

**Ritmo sugerido** (1–2 h/día): semana 1 → 00–04 · semana 2 → 05–08 · semana 3 → 09–13 · semana 4 → proyecto final y sus retos.

**Cómo estudiar cada lección:** lee el docstring → córrela → rompe algo a propósito → haz los ejercicios.
La 04 es la más importante: si entiendes ese loop, entiendes cualquier framework de agentes.

## Modelo mental (cheat sheet)

| Concepto | Qué es | Dónde |
|----------|--------|-------|
| **State** | TypedDict compartido por todo el grafo | 01 |
| **Nodo** | Función `(state) -> dict` con *solo lo que cambia* | 01 |
| **Reducer** | Cómo se mezcla un update con el valor actual (`operator.add`, `add_messages`) | 01, 03 |
| **Super-step** | Ronda donde corren los nodos activos en paralelo; los updates se aplican al final | 01 |
| **Conditional edge** | Función que decide el siguiente nodo → ciclos → agentes | 02 |
| **Command** | Update + `goto` en un solo return; también `resume` | 02, 06, 10 |
| **Checkpointer** | Guarda una foto del state en cada super-step | 05 |
| **Thread** | Id de conversación; misma `thread_id` = misma memoria | 05 |
| **interrupt** | Pausa real; se reanuda con `Command(resume=...)` | 06 |
| **Send** | Lanza N copias de un nodo con payloads distintos | 09 |
| **Store** | Memoria entre threads (por usuario, por tema...) | 11 |
| **Runtime context** | Datos de la ejecución que no son state (user_id, permisos) | 11 |

## Gotchas de modelos locales (encontrados al probar este curso)

1. **Ollama trunca el contexto en silencio.** Si el agente "olvida" el system prompt, sube `num_ctx` o recorta el historial (`trim_messages`, lección 05).
2. **`recursion_limit` por defecto es 10 007** en LangGraph 1.2 (antes era 25). Pon el tuyo: `config={"recursion_limit": 30}`.
3. **El orden de los campos en la salida estructurada importa.** Con `categoria` antes que `razon`, Gemma mandó una pregunta de viajes a "programación". Razonamiento primero (lección 08).
4. **Una `description` del schema es una sugerencia.** Pedimos "2 a 4 secciones" y salieron 8. Lo que importa se valida en código (lección 09).
5. **El paralelismo depende de Ollama.** LangGraph lanza en paralelo, pero Ollama encola según `OLLAMA_NUM_PARALLEL` (lección 09).
6. **Gemma 4 "piensa" por defecto.** El curso lo apaga (`reasoning=False`) para ir rápido; préndelo para tareas difíciles.
7. **El docstring de una tool ES el prompt.** Un docstring vago produce un agente torpe (lección 04).
8. **Al reanudar un `interrupt`, el nodo se re-ejecuta desde el inicio**; las `@task` terminadas no (lecciones 06 y 12).
9. **Nunca uses `eval()` ni rutas que vengan del LLM sin validar.** Mira `calcular` en `src/langlearn/herramientas.py` y `_resolver` en el proyecto final.
10. **La primera llamada es lenta** porque Ollama carga el modelo en la GPU. Las siguientes tardan ~1 s.

## ¿Cuándo eres "experto"?

- [ ] Explicas qué pasa en cada super-step de un grafo con fan-out y reducers, sin correrlo.
- [ ] Escribes el loop ReAct de memoria, sin `ToolNode` ni `create_agent`.
- [ ] Sabes cuándo usar workflow, agente, multi-agente o `create_agent`, y lo justificas.
- [ ] Diseñas HITL sin efectos secundarios duplicados.
- [ ] Depuras con `get_state_history`, breakpoints y streaming de `updates`.
- [ ] Tienes **evals**: un set de casos con los que mides si un cambio mejora o empeora tu agente.
- [ ] Terminaste al menos 3 retos del proyecto final.

## Siguiente nivel

- **LangGraph Studio**: visualiza y depura tus grafos en vivo (`uv add --dev "langgraph-cli[inmem]"` y luego `langgraph dev`; requiere un `langgraph.json`).
- **Observabilidad**: LangSmith traza cada paso, pero manda los datos a la nube. Si necesitas que todo sea local, usa una alternativa self-hosted.
- **Producción**: `PostgresSaver`/`PostgresStore`, servir con FastAPI + `astream`, y durable execution.
- **Tools externas**: MCP con `langchain-mcp-adapters`.
- **Docs oficiales**: [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [LangChain agents](https://docs.langchain.com/oss/python/langchain/overview) · curso gratis en [LangChain Academy](https://academy.langchain.com/).

## Estructura

```
src/langlearn/      helper del modelo local (get_llm) + tools compartidas
lessons/            00 → 13, en orden
capstone/           proyecto final (crea capstone/workspace/ al correrlo)
data/               bases SQLite que generan las lecciones (ignorado por git)
```
