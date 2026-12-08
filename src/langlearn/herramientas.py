"""Herramientas (tools) reutilizadas en varias lecciones.

Ábrelas y léelas: lo que el LLM "ve" de una tool es su NOMBRE, su DOCSTRING y
los TIPOS de sus argumentos. Un docstring vago = un agente que usa mal la tool.
Ese es el 50% del trabajo real de construir agentes.
"""

from __future__ import annotations

import ast
import operator as op
from datetime import date

from langchain.tools import tool

# ---------------------------------------------------------------------------
# Calculadora SEGURA. Nunca uses eval() con texto que viene de un LLM:
# el modelo (o alguien que lo manipule con prompt injection) podría ejecutar
# código arbitrario en tu máquina. Aquí solo se permiten números y operadores.
# ---------------------------------------------------------------------------
_OPERADORES = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _evaluar(nodo: ast.AST) -> float:
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
        return nodo.value
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPERADORES:
        return _OPERADORES[type(nodo.op)](_evaluar(nodo.left), _evaluar(nodo.right))
    if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _OPERADORES:
        return _OPERADORES[type(nodo.op)](_evaluar(nodo.operand))
    raise ValueError(f"elemento no permitido: {ast.dump(nodo)[:40]}")


@tool
def calcular(expresion: str) -> str:
    """Evalúa una expresión aritmética y devuelve el resultado exacto.

    Úsala SIEMPRE para hacer cuentas en vez de calcular de memoria.
    Soporta + - * / ** % y paréntesis. Ejemplo: "(3*1450 + 2*5200) * 1.16"

    Args:
        expresion: la expresión aritmética, solo con números y operadores.
    """
    try:
        resultado = _evaluar(ast.parse(expresion, mode="eval").body)
    except Exception as e:  # noqa: BLE001
        # Devolver el error como TEXTO (en vez de lanzar la excepción) deja que el
        # modelo lea qué hizo mal y lo corrija en el siguiente intento.
        return f"Error: {e}. Usa solo números y los operadores + - * / ** % ( )."
    return str(round(resultado, 4))


# ---------------------------------------------------------------------------
# Inventario de una tienda ficticia
# ---------------------------------------------------------------------------
INVENTARIO = {
    "teclado mecánico": {"precio": 1450.0, "stock": 12},
    "monitor 27 pulgadas": {"precio": 5200.0, "stock": 3},
    "mouse inalámbrico": {"precio": 380.0, "stock": 40},
    "webcam 4k": {"precio": 2100.0, "stock": 0},
    "audífonos bluetooth": {"precio": 1890.0, "stock": 7},
}


@tool
def buscar_producto(nombre: str) -> str:
    """Busca UN producto en el inventario de la tienda y devuelve su precio unitario
    en pesos mexicanos (MXN) y cuántas unidades hay en stock.

    Si necesitas varios productos, llama esta herramienta una vez por producto.

    Args:
        nombre: nombre del producto, por ejemplo "teclado mecánico" o "monitor".
    """
    palabras = {p for p in nombre.lower().split() if len(p) > 2}
    puntaje = {clave: len(palabras & set(clave.split())) for clave in INVENTARIO}
    mejor = max(puntaje, key=puntaje.get)
    if puntaje[mejor] == 0:
        return f"No encontré '{nombre}'. Disponibles: {', '.join(INVENTARIO)}."
    datos = INVENTARIO[mejor]
    return f"{mejor}: precio unitario ${datos['precio']:.2f} MXN, stock {datos['stock']} unidades"


@tool
def fecha_hoy() -> str:
    """Devuelve la fecha de hoy en formato AAAA-MM-DD y el día de la semana."""
    dias = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    hoy = date.today()
    return f"{hoy.isoformat()} ({dias[hoy.weekday()]})"
