"""Codigo de cores IEC 60062, series E (IEC 60063) e formatacao de valores.

Tudo aqui e determinístico e independente de visao computacional, de modo que
pode ser testado isoladamente (``tests/test_codes.py``).
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

# Ordem fixa das classes de cor usadas pelo segmentador (0 = fundo).
COLORS = ["black", "blue", "brown", "gold", "green", "grey",
          "orange", "violet", "red", "silver", "white", "yellow"]
CLASS_NAMES = ["background"] + COLORS          # id 0..12 (mesma convencao do HiRes)
COLOR_ID = {c: i + 1 for i, c in enumerate(COLORS)}

DIGIT = {"black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4,
         "green": 5, "blue": 6, "violet": 7, "grey": 8, "white": 9}
MULT_EXP = {**DIGIT, "gold": -1, "silver": -2}
TOL = {"brown": 1.0, "red": 2.0, "green": 0.5, "blue": 0.25, "violet": 0.1,
       "grey": 0.05, "gold": 5.0, "silver": 10.0}

DIGIT_COLORS = tuple(DIGIT)                      # 10 cores
MULT_COLORS = tuple(MULT_EXP)                    # 12 cores
TOL_COLORS = tuple(TOL)                          # 8 cores
# Para 4 faixas a tolerancia pratica e ouro/prata (e raramente marrom/vermelho).
TOL_COLORS_4B = ("gold", "silver", "brown", "red")

_E96 = (1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43, 1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74, 1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09, 3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49, 5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76)

_E_BASE = {
    6: (1.0, 1.5, 2.2, 3.3, 4.7, 6.8),
    12: (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2),
    24: (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
         3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1),
}


@lru_cache(maxsize=None)
def e_series(n: int) -> tuple[float, ...]:
    """Mantissas (1.00-9.99) da serie E``n`` (E6/E12/E24/E48/E96 tabeladas; E192 calculada)."""
    if n in _E_BASE:
        return _E_BASE[n]
    if n == 96:
        return _E96
    if n == 48:
        return _E96[::2]
    # E192 (aproximacao por arredondamento a 3 digitos; usada apenas como prior fraco)
    return tuple(round(10 ** (i / n), 2) for i in range(n))


def _mantissa_set(series: int, digits: int) -> set[int]:
    """Conjunto de inteiros (2 ou 3 digitos significativos) permitidos por uma serie."""
    out = set()
    for m in e_series(series):
        if digits == 2:
            out.add(int(round(m * 10)))
        else:
            out.add(int(round(m * 100)))
    return out


@lru_cache(maxsize=None)
def series_prior(significant: int, ndigits: int, nbands: int, tol: float) -> float:
    """Prior (0-1] de que o numero significativo pertenca a uma serie E plausivel.

    * 4 faixas (2 digitos): E24 -> 1.0 (E12 -> 1.0), E96 -> 0.15, fora de serie -> 0.02
    * 5 faixas (3 digitos): E24 -> 1.0, E96 -> 0.7, E192 -> 0.25, fora -> 0.03
    Os valores sao pesos de verossimilhanca, nao probabilidades normalizadas.
    """
    if ndigits == 2:
        if significant in _mantissa_set(24, 2):
            return 1.0
        if significant in _mantissa_set(96, 2):
            return 0.15
        return 0.02
    # 3 digitos: 100..999 ; E24 aparece como 100,110,...
    if significant in _mantissa_set(24, 3):
        return 1.0
    if significant in _mantissa_set(96, 3):
        return 0.7
    if significant in _mantissa_set(192, 3):
        return 0.25
    return 0.03


def magnitude_prior(ohms: float) -> float:
    """Peso de verossimilhanca pela faixa de valor: resistores comuns ficam em 1 Ω .. 10 MΩ.

    Valores > 10 MΩ ou < 1 Ω (multiplicadores branco/prata/ouro extremos) sao raros e
    desempatam leituras invertidas de resistores simetricos (marrom ... marrom).
    """
    if 1.0 <= ohms <= 1.0e7:
        return 1.0
    if 0.1 <= ohms < 1.0 or 1.0e7 < ohms <= 1.0e8:
        return 0.25
    return 0.03


def format_ohms(v: float) -> str:
    """Formata ohms com prefixo SI e Ω, p.ex. 4700 -> '4,7 kΩ' (ponto decimal PT-BR)."""
    if v >= 1e9:
        s, u = v / 1e9, "GΩ"
    elif v >= 1e6:
        s, u = v / 1e6, "MΩ"
    elif v >= 1e3:
        s, u = v / 1e3, "kΩ"
    else:
        s, u = v, "Ω"
    txt = f"{s:.3g}" if s < 1000 else f"{s:.0f}"
    return f"{txt.replace('.', ',')} {u}"


COLOR_ALIASES = {
    "preto": "black", "azul": "blue", "marrom": "brown", "dourado": "gold", "ouro": "gold", "verde": "green",
    "cinza": "grey", "gray": "grey", "laranja": "orange", "violeta": "violet", "roxo": "violet", "purple": "violet",
    "vermelho": "red", "prata": "silver", "prateado": "silver", "branco": "white", "amarelo": "yellow",
}


def decode_bands(colors: list[str]) -> tuple[float, float] | None:
    """Decodifica 4 ou 5 faixas -> (ohms, tolerancia %). ``None`` se invalido."""
    n = len(colors)
    if n not in (4, 5):
        return None
    d = colors[: n - 2]
    mult, tol = colors[n - 2], colors[n - 1]
    if any(c not in DIGIT for c in d) or d[0] == "black":
        return None
    if mult not in MULT_EXP or tol not in TOL:
        return None
    sig = int("".join(str(DIGIT[c]) for c in d))
    return sig * 10.0 ** MULT_EXP[mult], TOL[tol]


def encode_value(ohms: float, nbands: int, tol: float) -> list[str] | None:
    """Inverso aproximado de :func:`decode_bands` (usado em testes e para sintese)."""
    nd = nbands - 2
    if ohms <= 0:
        return None
    exp = math.floor(math.log10(ohms)) - (nd - 1)
    sig = round(ohms / 10 ** exp)
    if sig >= 10 ** nd:
        sig //= 10
        exp += 1
    if sig < 10 ** (nd - 1):
        return None
    inv_d = {v: k for k, v in DIGIT.items()}
    inv_m = {v: k for k, v in MULT_EXP.items()}
    inv_t = {v: k for k, v in TOL.items()}
    if exp not in inv_m or tol not in inv_t:
        return None
    return [inv_d[int(ch)] for ch in str(sig)] + [inv_m[exp], inv_t[tol]]


def parse_label(name: str) -> tuple[int, float, float] | None:
    """Extrai (n_faixas, ohms, tol) de nomes do HiRes: ``4B-4K7-T5-3_...`` / ``5B-1R5-T1-3``."""
    import re
    m = re.match(r"(\d)B-(\d*)([RKM]?)(\d*)-T(\d+)", name)
    if not m:
        return None
    nb, a, u, b, t = m.groups()
    if not a and not b:
        return None
    s = a + (("." + b) if (b and u) else b)
    mult = {"R": 1.0, "K": 1e3, "M": 1e6, "": 1.0}[u]
    try:
        return int(nb), float(s) * mult, float(t)
    except ValueError:
        return None


@lru_cache(maxsize=None)
def all_codes(nbands: int) -> tuple[tuple[tuple[str, ...], float, float, float], ...]:
    """Enumera todas as combinacoes validas de cores: (cores, ohms, tol, prior_serie)."""
    out = []
    nd = nbands - 2
    tol_set = TOL_COLORS_4B if nbands == 4 else TOL_COLORS
    first = [c for c in DIGIT_COLORS if c != "black"]
    for d0 in first:
        rest = itertools.product(DIGIT_COLORS, repeat=nd - 1)
        for r in rest:
            digs = (d0,) + r
            sig = int("".join(str(DIGIT[c]) for c in digs))
            for m in MULT_COLORS:
                for t in tol_set:
                    ohms = sig * 10.0 ** MULT_EXP[m]
                    out.append(((*digs, m, t), ohms, TOL[t], series_prior(sig, nd, nbands, TOL[t])))
    return tuple(out)
