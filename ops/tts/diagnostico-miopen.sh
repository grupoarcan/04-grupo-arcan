#!/usr/bin/env bash
# Diagnostico do erro "miopenStatusInternalError" nos servicos XTTS / Chatterbox.
# Rode NA MAQUINA que hospeda o servidor de TTS (a que tem a GPU AMD/ROCm).
set -uo pipefail

hr() { printf '\n== %s ==\n' "$1"; }

hr "GPU / ROCm"
command -v rocminfo >/dev/null && rocminfo | grep -E 'Name:|gfx' | head -20 || echo "rocminfo ausente (ROCm nao instalado?)"
command -v rocm-smi >/dev/null && rocm-smi --showmeminfo vram --showuse || echo "rocm-smi ausente"

hr "Variaveis relevantes"
env | grep -E 'MIOPEN|HSA_|HIP_|ROCM|PYTORCH_HIP' | sort || echo "(nenhuma definida)"

hr "Cache do MIOpen"
for d in "${MIOPEN_USER_DB_PATH:-$HOME/.config/miopen}" "${MIOPEN_CUSTOM_CACHE_DIR:-$HOME/.cache/miopen}"; do
  echo "-> $d"
  [ -d "$d" ] && { ls -la "$d" | head; [ -w "$d" ] && echo "   gravavel: SIM" || echo "   gravavel: NAO  <-- causa provavel"; } || echo "   inexistente"
done

hr "Espaco em disco (cache cheio => internal error)"
df -h "$HOME" /tmp

hr "PyTorch ve a GPU?"
python3 - <<'PY' 2>&1 | tail -20
try:
    import torch
    print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None))
    print("cuda.is_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("props:", torch.cuda.get_device_properties(0))
        import torch.nn as nn
        x = torch.randn(1, 8, 4096, device="cuda")
        c = nn.Conv1d(8, 8, 3, padding=1).cuda()
        print("conv1d na GPU:", c(x).shape, "OK")
except Exception as e:
    print("FALHOU:", type(e).__name__, e)
PY

hr "Fim"
echo "Se o conv1d acima falhou com miopenStatusInternalError, rode: ./fix-miopen.sh"
