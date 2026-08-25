"""
Guarda de robustez para os endpoints de TTS (XTTS / Chatterbox).

Resolve dois sintomas do HTTP 500 "miopenStatusInternalError":

1. MIOpen nao e seguro para compilacao concorrente de kernels: duas narracoes
   simultaneas na mesma GPU derrubam ambas. -> serializa a inferencia.
2. Quando a GPU falha mesmo assim, a narracao inteira e perdida.
   -> refaz automaticamente na CPU, mais lento porem sempre conclui.

Uso no servidor de TTS:

    from tts_guard import gpu_guard, warmup

    warmup(model)                       # no startup, ANTES de aceitar requisicoes

    @app.post("/xtts")
    def xtts(req):
        wav = gpu_guard(lambda dev: model.to(dev).synthesize(req.text, req.voice))
        return wav
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, TypeVar

import torch

log = logging.getLogger(__name__)

T = TypeVar("T")

# MIOpen quebra sob compilacao concorrente de kernels; uma narracao por vez.
_GPU_LOCK = threading.Lock()

# Erros de baixo nivel do ROCm/MIOpen que justificam refazer na CPU.
_ROCM_MARKERS = (
    "miopenstatus",
    "hiperror",
    "hip error",
    "invalid device function",
    "no kernel image is available",
)


def _is_rocm_failure(exc: BaseException) -> bool:
    return any(m in str(exc).lower() for m in _ROCM_MARKERS)


def gpu_guard(run: Callable[[str], T]) -> T:
    """Executa `run(device)` na GPU sob lock; cai para CPU se o ROCm falhar."""
    if torch.cuda.is_available():
        with _GPU_LOCK:
            try:
                return run("cuda")
            except RuntimeError as exc:
                if not _is_rocm_failure(exc):
                    raise
                log.warning("ROCm/MIOpen falhou (%s); refazendo na CPU", exc)
                torch.cuda.empty_cache()
    return run("cpu")


def warmup(model, sample_text: str = "Teste de aquecimento do sintetizador.") -> None:
    """Compila os kernels do MIOpen no startup.

    Sem isso a primeira requisicao paga a compilacao e e a que costuma
    estourar o timeout do bot ou colidir com uma segunda requisicao.
    """
    try:
        gpu_guard(lambda dev: model.to(dev).synthesize(sample_text))
        log.info("warmup de TTS concluido")
    except Exception:  # noqa: BLE001 - warmup nunca deve impedir o boot
        log.exception("warmup de TTS falhou; servico sobe mesmo assim")
