"""API HTTP em memória do Resistor Lens, baseada no pacote ``resistor-reader``.

Mantém o contrato do serviço anterior (``GET /health`` e ``POST /api/analyze`` com o campo
multipart ``image``), de modo que o site ``resistor-lens.pogeu.com`` funciona sem alterações.
A imagem é decodificada em memória e descartada ao fim da requisição; nada é gravado em disco.

Variáveis de ambiente:
  RESISTOR_API_HOST / RESISTOR_API_PORT   endereço de escuta (padrão 0.0.0.0:8091)
  RESISTOR_DEVICE                          auto | cpu | índice da GPU (ex.: 0)
  RESISTOR_READER_WEIGHTS                  pasta com resistor_detector.pt e band_segmenter.pt
  RESISTOR_READER_CONF                     confiança mínima do detector (padrão 0.20)
  RESISTOR_READER_OK_THR                   limiar do status ``ok`` (padrão 0.80)
  RESISTOR_READER_RESCUE                   1 (padrão) tenta a leitura de 1 passada quando a 2ª sai ilegível
  RESISTOR_READER_AUTO_SCALE               lado (px) das caixas acima do qual a imagem é reduzida (padrão 450; 0 desliga)
  RESISTOR_READER_AUTO_TARGET              lado alvo (px) após a redução (padrão 200)
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resistor-reader" / "src"))
os.environ.setdefault("RESISTOR_READER_WEIGHTS", str(ROOT / "resistor-reader" / "weights"))

from resistor_reader.codes import format_ohms  # noqa: E402
from resistor_reader.pipeline import ResistorPipeline  # noqa: E402
from resistor_reader.reader import ReaderCfg  # noqa: E402
import feedback_store  # noqa: E402

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_FEEDBACK_REQUEST_BYTES = 3 * 1024 * 1024
MAX_FEEDBACK_IMAGE_BYTES = 2 * 1024 * 1024
MAX_SIDE = 6000
PORT = int(os.environ.get("RESISTOR_API_PORT", "8091"))
SERVICE = "resistor-api"
MODEL = "resistor-reader 1.0"


def _devices() -> tuple[str | None, str | int | None]:
    """Converte RESISTOR_DEVICE em (dispositivo do segmentador, dispositivo do detector)."""
    raw = os.environ.get("RESISTOR_DEVICE", "auto").strip().lower()
    if raw in ("", "auto"):
        return None, None
    if raw == "cpu":
        return "cpu", "cpu"
    idx = int(raw.replace("cuda:", ""))
    return f"cuda:{idx}", idx


class Analyzer:
    """Pipeline único compartilhado entre as requisições (a inferência é serializada por um lock)."""

    def __init__(self) -> None:
        seg_dev, det_dev = _devices()
        self.device = seg_dev or "auto"
        self.pipeline = ResistorPipeline(
            det_conf=float(os.environ.get("RESISTOR_READER_CONF", "0.20")),
            reader_cfg=ReaderCfg(ok_thr=float(os.environ.get("RESISTOR_READER_OK_THR", "0.80")),
                                 rescue=os.environ.get("RESISTOR_READER_RESCUE", "1") not in ("0", "false", "no")),
            device=seg_dev,
            auto_scale=float(os.environ.get("RESISTOR_READER_AUTO_SCALE", "450")) or None,
            auto_target=float(os.environ.get("RESISTOR_READER_AUTO_TARGET", "200")),
        )
        if det_dev is not None and self.pipeline.det is not None:
            self.pipeline.det.device = det_dev
        self.lock = threading.Lock()
        print(f"[{SERVICE}] {MODEL} device={self.device}", flush=True)

    def analyze(self, image_bgr: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        rgb = image_bgr[..., ::-1].copy()
        with self.lock:
            res = self.pipeline.run(rgb)
        records = []
        for index, r in enumerate(res.readings, start=1):
            readable = r.status != "ilegivel" and r.ohms is not None
            x1, y1, x2, y2 = (int(round(v)) for v in r.box)
            records.append({
                "id": index,
                "bbox": [x1, y1, x2, y2],
                "value_ohms": float(r.ohms) if readable else None,
                "value": format_ohms(r.ohms) if readable else None,
                "tolerance_pct": r.tol if readable else None,
                "bands": list(r.colors),
                "labelsText": " · ".join(r.colors),
                "confidence": float(r.confidence),
                "status": r.status,
                "decoder": "resistor-reader",
                "n_bands": r.nbands,
                "alternatives": [
                    {"value_ohms": a["ohms"], "value": format_ohms(a["ohms"]), "tolerance_pct": a["tol"],
                     "n_bands": a["bands"], "probability": a["prob"]}
                    for a in r.alternatives[:3]
                ],
                "polygon": r.polygon,
                "angle_deg": r.angle,
            })
        return {
            "ok": True,
            "count": len(records),
            "n_ok": sum(r["status"] == "ok" for r in records),
            "n_review": sum(r["status"] == "revisar" for r in records),
            "results": records,
            "model": MODEL,
            "device": self.device,
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
        }


def _multipart_image(handler: BaseHTTPRequestHandler) -> bytes:
    content_length = int(handler.headers.get("Content-Length", "0"))
    if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
        raise ValueError("A imagem precisa ter entre 1 byte e 20 MB.")
    content_type = handler.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data") or "boundary=" not in content_type:
        raise ValueError("Envie a imagem como multipart/form-data.")
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"').encode()
    body = handler.rfile.read(content_length)
    marker = b"--" + boundary
    for part in body.split(marker):
        if b'name="image"' not in part and b"name='image'" not in part:
            continue
        header_end = part.find(b"\r\n\r\n")
        if header_end < 0:
            continue
        payload = part[header_end + 4:]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        if payload:
            return payload
    raise ValueError("O campo de imagem não foi encontrado.")


ANALYZER: Analyzer | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "ResistorLens/1.0"

    def _headers(self, status: int, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._headers(status)
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._headers(204)

    def _read_json_body(self, limit: int) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > limit:
            raise ValueError("O corpo enviado está vazio ou excede o limite.")
        content_type = self.headers.get("Content-Type", "")
        if "application/json" not in content_type:
            raise ValueError("Envie os dados como application/json.")
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("O corpo JSON precisa ser um objeto.")
        return payload

    def _reviewer_required(self) -> bool:
        expected = os.environ.get("RESISTOR_REVIEW_TOKEN", "")
        if not expected:
            self._json({"ok": False, "error": "A revisão ainda não foi configurada."}, 503)
            return False
        authorization = self.headers.get("Authorization", "")
        scheme, separator, supplied = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not hmac.compare_digest(supplied, expected):
            self._json({"ok": False, "error": "Acesso de revisor inválido."}, 401)
            return False
        return True

    def _binary(self, payload: bytes, content_type: str, status: int = 200,
                filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", str(len(payload)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def _submit_feedback(self) -> None:
        payload = self._read_json_body(MAX_FEEDBACK_REQUEST_BYTES)
        data_url = payload.get("crop_data_url")
        if not isinstance(data_url, str):
            raise ValueError("O recorte do resistor não foi enviado.")
        match = re.fullmatch(r"data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/=_-]+)", data_url)
        if not match:
            raise ValueError("Formato do recorte inválido.")
        try:
            image_bytes = base64.b64decode(match.group(1), validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("Não consegui ler o recorte enviado.") from None
        if not image_bytes or len(image_bytes) > MAX_FEEDBACK_IMAGE_BYTES:
            raise ValueError("O recorte precisa ter até 2 MB.")
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("O recorte não é uma imagem válida.")
        height, width = image.shape[:2]
        if min(width, height) < 12 or max(width, height) > 2500:
            raise ValueError("O recorte precisa mostrar um resistor em até 2500 pixels.")

        try:
            corrected_ohms = float(payload.get("corrected_ohms"))
        except (TypeError, ValueError):
            raise ValueError("Informe o valor correto em ohms.") from None
        if not math.isfinite(corrected_ohms) or not 0 < corrected_ohms <= 1e12:
            raise ValueError("O valor correto precisa ser maior que zero.")

        detected_raw = payload.get("detected_ohms")
        detected_ohms: float | None = None
        if detected_raw is not None:
            try:
                detected_ohms = float(detected_raw)
            except (TypeError, ValueError):
                raise ValueError("O valor detectado é inválido.") from None
            if not math.isfinite(detected_ohms) or detected_ohms < 0:
                raise ValueError("O valor detectado é inválido.")

        tolerance_raw = payload.get("tolerance_pct")
        tolerance_pct: float | None = None
        if tolerance_raw is not None:
            try:
                tolerance_pct = float(tolerance_raw)
            except (TypeError, ValueError):
                raise ValueError("A tolerância informada é inválida.") from None
            if not math.isfinite(tolerance_pct) or not 0 <= tolerance_pct <= 25:
                raise ValueError("A tolerância precisa ficar entre 0 e 25%.")

        encoded_ok, encoded = cv2.imencode(".png", image)
        if not encoded_ok:
            raise ValueError("Não consegui preparar o recorte.")
        bands_raw = payload.get("bands", [])
        bands = [str(item)[:24] for item in bands_raw[:5] if isinstance(item, str)] if isinstance(bands_raw, list) else []
        confidence = payload.get("confidence", "")
        if not isinstance(confidence, str):
            confidence = ""
        try:
            record = feedback_store.submit(
                encoded.tobytes(),
                detected_ohms=detected_ohms,
                corrected_ohms=corrected_ohms,
                tolerance_pct=tolerance_pct,
                bands=bands,
                confidence=confidence,
            )
        except OverflowError as exc:
            self._json({"error": str(exc)}, 429)
            return
        self._json({"ok": True, "submission": record}, 201)

    def _review_decision(self, submission_id: str) -> None:
        payload = self._read_json_body(16 * 1024)
        decision = payload.get("decision")
        if decision not in {"approved", "rejected"}:
            raise ValueError("Escolha aprovar ou rejeitar a correção.")
        corrected_ohms: float | None = None
        tolerance_pct: float | None = None
        if decision == "approved" and payload.get("corrected_ohms") is not None:
            try:
                corrected_ohms = float(payload["corrected_ohms"])
            except (TypeError, ValueError):
                raise ValueError("O valor revisado é inválido.") from None
            if not math.isfinite(corrected_ohms) or not 0 < corrected_ohms <= 1e12:
                raise ValueError("O valor revisado precisa ser maior que zero.")
            tolerance_raw = payload.get("tolerance_pct")
            if tolerance_raw is not None:
                try:
                    tolerance_pct = float(tolerance_raw)
                except (TypeError, ValueError):
                    raise ValueError("A tolerância revisada é inválida.") from None
                if not math.isfinite(tolerance_pct) or not 0 <= tolerance_pct <= 25:
                    raise ValueError("A tolerância precisa ficar entre 0 e 25%.")
        updated = feedback_store.decide(
            submission_id,
            status=decision,
            corrected_ohms=corrected_ohms,
            tolerance_pct=tolerance_pct,
        )
        if not updated:
            self._json({"ok": False, "error": "A correção não existe ou já foi revisada."}, 404)
            return
        self._json({"ok": True, "status": decision})

    def do_GET(self) -> None:  # noqa: N802
        request = urlsplit(self.path)
        if request.path == "/health":
            self._json({"ok": True, "service": SERVICE, "model": MODEL,
                        "device": ANALYZER.device if ANALYZER else None})
            return
        if request.path == "/api/review/submissions":
            if not self._reviewer_required():
                return
            query = parse_qs(request.query)
            status = query.get("status", ["pending"])[0]
            if status not in {"pending", "approved", "rejected"}:
                self._json({"ok": False, "error": "Filtro de revisão inválido."}, 400)
                return
            try:
                limit = int(query.get("limit", ["100"])[0])
            except ValueError:
                limit = 100
            self._json({"ok": True, "submissions": feedback_store.list_submissions(status, limit)})
            return
        crop_match = re.fullmatch(r"/api/review/submissions/([0-9a-fA-F-]{36})/crop", request.path)
        if crop_match:
            if not self._reviewer_required():
                return
            crop = feedback_store.get_crop(crop_match.group(1))
            if crop is None:
                self._json({"ok": False, "error": "Recorte não encontrado."}, 404)
            else:
                self._binary(crop, "image/png")
            return
        if request.path == "/api/review/export":
            if not self._reviewer_required():
                return
            self._binary(
                feedback_store.export_approved_zip(),
                "application/zip",
                filename="resistor-corrections-approved.zip",
            )
            return
        self._json({"ok": False, "error": "rota não encontrada"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        try:
            if path == "/api/feedback":
                self._submit_feedback()
                return
            decision_match = re.fullmatch(
                r"/api/review/submissions/([0-9a-fA-F-]{36})/decision", path
            )
            if decision_match:
                if not self._reviewer_required():
                    return
                self._review_decision(decision_match.group(1))
                return
            if path != "/api/analyze":
                self._json({"ok": False, "error": "rota não encontrada"}, 404)
                return
            raw = _multipart_image(self)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Não consegui decodificar a imagem.")
            if max(image.shape[:2]) > MAX_SIDE:
                scale = MAX_SIDE / max(image.shape[:2])
                image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA)
            result = ANALYZER.analyze(image) if ANALYZER else {"ok": False, "error": "pipeline indisponível"}
            result["analysis_size"] = [image.shape[1], image.shape[0]]
            del image, raw
            self._json(result)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except Exception:
            traceback.print_exc()
            self._json({"ok": False, "error": "Erro interno durante a análise."}, 500)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{SERVICE}] {format % args}", flush=True)


def main() -> None:
    global ANALYZER
    feedback_store.initialize()
    ANALYZER = Analyzer()
    host = os.environ.get("RESISTOR_API_HOST", "0.0.0.0")
    server = ThreadingHTTPServer((host, PORT), Handler)
    print(f"[{SERVICE}] listening on {host}:{PORT}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
