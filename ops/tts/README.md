# TTS — falha `miopenStatusInternalError`

## Sintoma

No `@oneprismabot`, qualquer narracao falha imediatamente:

```
❌ Falhou: XTTS HTTP 500: miopenStatusInternalError
❌ Falhou: Chatterbox HTTP 500: miopenStatusInternalError
```

## Diagnostico

`MIOpen` e a biblioteca de kernels de deep learning do **ROCm (GPUs AMD)** — o
equivalente ao cuDNN da NVIDIA. `miopenStatusInternalError` e levantado quando
o MIOpen nao consegue compilar ou carregar o kernel de convolucao.

O ponto decisivo: **XTTS e Chatterbox falham com o erro identico**. Sao modelos
diferentes, de autores diferentes, com pesos diferentes. O que eles tem em comum
e o vocoder convolucional rodando sobre a mesma GPU. Logo a falha nao esta em
nenhum dos dois modelos — esta na camada ROCm/MIOpen da maquina que hospeda o
servidor de TTS.

Causas, em ordem de probabilidade:

1. **Cache de kernels do MIOpen corrompido ou somente-leitura.** O MIOpen grava
   um SQLite em `~/.config/miopen` e `~/.cache/miopen`. Em container, apos um
   `docker build`, ou com o disco cheio, essa escrita falha e vira internal
   error. Campeao de ocorrencias.
2. **Disco cheio** no volume do cache — mesmo efeito do item 1.
3. **Arquitetura de GPU nao homologada** (`gfx1010`, `gfx1103` etc.): precisa de
   `HSA_OVERRIDE_GFX_VERSION` para o MIOpen achar kernels compativeis.
4. **Concorrencia**: o MIOpen nao e seguro para compilacao simultanea de
   kernels. Duas narracoes ao mesmo tempo derrubam as duas.
5. **VRAM esgotada** ao manter XTTS e Chatterbox carregados na mesma GPU.

## Correcao

Na maquina que hospeda o servidor de TTS (a que tem a GPU):

```bash
./diagnostico-miopen.sh        # confirma a causa
./fix-miopen.sh                # limpa cache, gera miopen.env
set -a; . ./miopen.env; set +a # carrega o ambiente
# reinicie o servico de TTS
```

`miopen.env` aponta os caches para um diretorio gravavel, fixa
`MIOPEN_FIND_MODE=NORMAL`, desliga o caminho ImplicitGEMM (o que mais quebra em
gfx nao homologado) e aplica o `HSA_OVERRIDE_GFX_VERSION` correto para a placa
detectada. Em systemd use `EnvironmentFile=`; em Docker, `--env-file` mais um
volume para o diretorio de cache — sem o volume o cache se perde a cada
restart e a primeira narracao volta a pagar a compilacao inteira.

## Blindagem no codigo

`tts_guard.py` fecha as causas 4 e 5 e garante que a narracao conclua mesmo
quando a GPU falha:

- serializa a inferencia com um lock, uma narracao por vez;
- detecta erro ROCm/MIOpen e refaz automaticamente na CPU (mais lento, porem
  entrega o audio em vez de devolver 500);
- faz warmup no startup, para que a compilacao de kernels nao caia na primeira
  requisicao do usuario.

Integracao no servidor de TTS:

```python
from tts_guard import gpu_guard, warmup

warmup(model)  # no startup, antes de aceitar requisicoes

@app.post("/xtts")
def xtts(req):
    return gpu_guard(lambda dev: model.to(dev).synthesize(req.text, req.voice))
```

## Pendencia

O codigo do `@oneprismabot` e do servidor de TTS **nao esta em nenhum
repositorio do GitHub do Grupo Arcan** — todos estao vazios ou com placeholder.
Para aplicar `tts_guard.py` de fato e preciso o repositorio ou o caminho do
servico no servidor.
