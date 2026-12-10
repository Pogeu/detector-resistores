"""Order detected resistor bands and decode IEC 60062 resistance codes."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Iterable, Sequence


DIGIT = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "violet": 7,
    "purple": 7,
    "grey": 8,
    "gray": 8,
    "white": 9,
}
MULTIPLIER = {**{color: 10**digit for color, digit in DIGIT.items()}, "gold": 0.1, "silver": 0.01}
TOLERANCE = {
    "brown": 1.0,
    "red": 2.0,
    "green": 0.5,
    "blue": 0.25,
    "violet": 0.1,
    "purple": 0.1,
    "grey": 0.05,
    "gray": 0.05,
    "gold": 5.0,
    "silver": 10.0,
}


@dataclass(frozen=True)
class Band:
    color: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass(frozen=True)
class DecodedResistor:
    bands: tuple[str, ...]
    resistance_ohms: float | None
    tolerance_percent: float | None
    confidence: float
    status: str
    reason: str | None = None
    orientation: str | None = None

    @property
    def formatted_value(self) -> str | None:
        if self.resistance_ohms is None or self.tolerance_percent is None:
            return None
        value = self.resistance_ohms
        if value >= 1_000_000:
            number, unit = value / 1_000_000, "MΩ"
        elif value >= 1_000:
            number, unit = value / 1_000, "kΩ"
        else:
            number, unit = value, "Ω"
        shown = f"{number:.3f}".rstrip("0").rstrip(".")
        return f"{shown} {unit} ±{self.tolerance_percent:g}%"


def _decode_sequence(colors: Sequence[str]) -> tuple[float, float] | None:
    count = len(colors)
    if count not in (4, 5, 6):
        return None
    significant_digits = 2 if count == 4 else 3
    digits = colors[:significant_digits]
    multiplier_color = colors[significant_digits]
    tolerance_color = colors[significant_digits + 1]
    if any(color not in DIGIT for color in digits):
        return None
    if digits[0] == "black" or multiplier_color not in MULTIPLIER or tolerance_color not in TOLERANCE:
        return None
    value = int("".join(str(DIGIT[color]) for color in digits)) * MULTIPLIER[multiplier_color]
    return float(value), TOLERANCE[tolerance_color]


def _principal_axis(bands: Sequence[Band]) -> tuple[list[Band], list[float]]:
    centers = [band.center for band in bands]
    mean_x = sum(point[0] for point in centers) / len(centers)
    mean_y = sum(point[1] for point in centers) / len(centers)
    if len(centers) == 1:
        return list(bands), [0.0]
    xx = sum((x - mean_x) ** 2 for x, _ in centers)
    yy = sum((y - mean_y) ** 2 for _, y in centers)
    xy = sum((x - mean_x) * (y - mean_y) for x, y in centers)
    angle = 0.5 * __import__("math").atan2(2 * xy, xx - yy)
    axis_x, axis_y = __import__("math").cos(angle), __import__("math").sin(angle)
    projections = [(x - mean_x) * axis_x + (y - mean_y) * axis_y for x, y in centers]
    pairs = sorted(zip(projections, bands), key=lambda pair: pair[0])
    return [band for _, band in pairs], [value for value, _ in pairs]


def decode_bands(
    detections: Iterable[Band],
    *,
    min_band_confidence: float = 0.20,
    min_read_confidence: float = 0.35,
) -> DecodedResistor:
    """Decode one resistor crop; ambiguous direction or weak detections abstain."""
    bands = list(detections)
    if len(bands) not in (4, 5, 6):
        return DecodedResistor(tuple(b.color for b in bands), None, None, 0.0, "abstain", "expected 4, 5, or 6 bands")
    if min(b.confidence for b in bands) < min_band_confidence:
        return DecodedResistor(tuple(b.color for b in bands), None, None, 0.0, "abstain", "band detection confidence too low")
    if any(b.color.casefold() == "bronze" for b in bands):
        return DecodedResistor(tuple(b.color for b in bands), None, None, 0.0, "abstain", "bronze is outside the IEC color code")

    ordered, projections = _principal_axis(bands)
    colors = [band.color.casefold() for band in ordered]
    gaps = [max(0.0, projections[i + 1] - projections[i]) for i in range(len(projections) - 1)]
    gold_silver = [i for i, color in enumerate(colors) if color in {"gold", "silver"}]
    direction: str | None = None
    orientation_confidence = 0.0

    if len(gold_silver) == 1 and gold_silver[0] in {0, len(colors) - 1}:
        reverse = gold_silver[0] == 0
        direction = "right-to-left" if reverse else "left-to-right"
        if reverse:
            ordered.reverse()
            colors.reverse()
        orientation_confidence = 0.98
    else:
        left_gap, right_gap = gaps[0], gaps[-1]
        largest, smallest = max(left_gap, right_gap), min(left_gap, right_gap)
        ratio = largest / max(smallest, 1e-6)
        if ratio >= 1.20:
            reverse = left_gap > right_gap
            direction = "right-to-left" if reverse else "left-to-right"
            if reverse:
                ordered.reverse()
                colors.reverse()
            orientation_confidence = min(0.95, 0.55 + 0.4 * (1.0 - 1.0 / ratio))

    candidates: list[tuple[list[Band], list[str], str]] = []
    if direction:
        decoded = _decode_sequence(colors)
        if decoded:
            candidates.append((ordered, colors, direction))
    else:
        for candidate_direction in ("left-to-right", "right-to-left"):
            candidate_bands = list(ordered)
            candidate_colors = list(colors)
            if candidate_direction == "right-to-left":
                candidate_bands.reverse()
                candidate_colors.reverse()
            if _decode_sequence(candidate_colors):
                candidates.append((candidate_bands, candidate_colors, candidate_direction))
        if len(candidates) == 1:
            ordered, colors, direction = candidates[0]
            orientation_confidence = 0.70
        elif len(candidates) == 2:
            low, high = sorted((left_gap, right_gap))
            if high >= 1.5 * max(low, 1e-6):
                reverse = left_gap > right_gap
                direction = "right-to-left" if reverse else "left-to-right"
                if reverse:
                    ordered.reverse()
                    colors.reverse()
                orientation_confidence = 0.62
            else:
                return DecodedResistor(tuple(colors), None, None, 0.0, "abstain", "reading direction is ambiguous")
        else:
            return DecodedResistor(tuple(colors), None, None, 0.0, "abstain", "no valid IEC decoding")

    decoded = _decode_sequence(colors)
    if decoded is None:
        return DecodedResistor(tuple(colors), None, None, 0.0, "abstain", "no valid IEC decoding", direction)
    value, tolerance = decoded
    mean_confidence = exp(sum(log(max(1e-6, band.confidence)) for band in ordered) / len(ordered))
    read_confidence = mean_confidence * orientation_confidence
    if read_confidence < min_read_confidence:
        return DecodedResistor(tuple(colors), None, None, read_confidence, "abstain", "combined confidence too low", direction)
    return DecodedResistor(tuple(colors), value, tolerance, read_confidence, "read", None, direction)
