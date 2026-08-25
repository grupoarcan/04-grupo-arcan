#!/usr/bin/env bash
# Correcao do "miopenStatusInternalError" (XTTS / Chatterbox HTTP 500).
# Rode NA MAQUINA que hospeda o servidor de TTS, ANTES de subir o servico.
set -euo pipefail

CACHE_DIR="${MIOPEN_CACHE_ROOT:-/var/tmp/miopen-arcan}"

echo "[1/4] Limpando caches corrompidos do MIOpen"
rm -rf "$HOME/.cache/miopen" "$HOME/.config/miopen" "$CACHE_DIR" 2>/dev/null || true
mkdir -p "$CACHE_DIR/db" "$CACHE_DIR/cache"
chmod -R 777 "$CACHE_DIR"

echo "[2/4] Gerando arquivo de ambiente em ops/tts/miopen.env"
cat > "$(dirname "$0")/miopen.env" <<ENV
# Caches em diretorio gravavel (evita sqlite read-only => internal error)
MIOPEN_USER_DB_PATH=$CACHE_DIR/db
MIOPEN_CUSTOM_CACHE_DIR=$CACHE_DIR/cache
MIOPEN_DISABLE_CACHE=0
# Busca de kernel determinista; evita heuristica que quebra em gfx nao homologado
MIOPEN_FIND_MODE=NORMAL
MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0
# Fragmentacao de VRAM ao carregar XTTS + Chatterbox juntos
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
ENV

echo "[3/4] Descobrindo a arquitetura da GPU"
GFX="$(rocminfo 2>/dev/null | grep -o 'gfx[0-9a-f]*' | head -1 || true)"
echo "    gfx detectado: ${GFX:-desconhecido}"
case "$GFX" in
  gfx1010|gfx1011|gfx1012|gfx1030|gfx1031|gfx1032|gfx1034|gfx1035|gfx1036)
    echo "HSA_OVERRIDE_GFX_VERSION=10.3.0" >> "$(dirname "$0")/miopen.env"
    echo "    -> aplicado HSA_OVERRIDE_GFX_VERSION=10.3.0" ;;
  gfx1100|gfx1101|gfx1102|gfx1103|gfx1150|gfx1151)
    echo "HSA_OVERRIDE_GFX_VERSION=11.0.0" >> "$(dirname "$0")/miopen.env"
    echo "    -> aplicado HSA_OVERRIDE_GFX_VERSION=11.0.0" ;;
  *)
    echo "    -> arquitetura oficialmente suportada ou desconhecida; nenhum override aplicado" ;;
esac

echo "[4/4] Pronto. Carregue o ambiente antes de subir o servico:"
echo "    set -a; . $(dirname "$0")/miopen.env; set +a"
echo "  systemd:  EnvironmentFile=$(cd "$(dirname "$0")" && pwd)/miopen.env"
echo "  docker:   --env-file $(cd "$(dirname "$0")" && pwd)/miopen.env -v $CACHE_DIR:$CACHE_DIR"
