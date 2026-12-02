# Comparação com baselines

Compara o SEDifferNet + head de pixel com métodos não supervisionados do anomalib
(PatchCore, PaDiM, CFLOW-AD, EfficientAD) e com uma referência supervisionada (YOLOv8-seg
treinado com N defeitos anotados), sob o mesmo protocolo.

## Protocolo

| Conjunto | Origem | Uso |
|---|---|---|
| Treino | `train/good` | todos os métodos treinam aqui |
| Validação | 40% do `test`, estratificado por defeito | escolha de épocas e do limiar de F1/IoU; defeitos de treino do YOLO |
| Holdout | 60% restantes do `test` | avaliação final, uma única vez |

- O split fica em `splits/<classe>.json` (seed 42) e deve ser versionado.
- Todos os métodos exportam, para validação e holdout, `scores.csv` e `maps.npy` (448×448)
  em `results/<método>/<classe>/<subset>/`.
- `evaluate_maps.py` calcula todas as métricas com `core/metrics.py`: Image AUROC/AP,
  Pixel AUROC/AP, AUPRO, F1/IoU por pixel (limiar escolhido na validação) e latência.

## Ambientes

```bash
python3.10 -m venv .venv
.venv/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt

python3.10 -m venv .venv-baselines
.venv-baselines/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.venv-baselines/bin/pip install -r baselines/requirements.txt
```

Em servidores sem interface gráfica (erro `libGL.so.1: cannot open shared object file`),
troque o OpenCV pela versão headless:

```bash
.venv-baselines/bin/pip uninstall -y opencv-python opencv-python-headless
.venv-baselines/bin/pip install opencv-python-headless
```

GPUs Blackwell (RTX 50xx, RTX PRO 6000) exigem PyTorch com CUDA 12.8 ou mais novo
(`--index-url https://download.pytorch.org/whl/cu128`); o `torch==2.5.1` de
`requirements.txt` não roda nelas.

O anomalib e o YOLO baixam pesos pré-treinados (WideResNet-50, EfficientAD, YOLOv8) na
primeira execução; o servidor precisa de acesso à internet ou dos pesos em cache.

## Execução

```bash
DATASET=/caminho/absoluto/insplad-seg bash scripts/run_baselines.sh
DATASET=/caminho/absoluto/insplad-seg bash scripts/run_baselines.sh anomalib evaluate
```

Fases, nesta ordem: `split`, `materialize`, `sedifferent`, `anomalib`, `yolo`, `evaluate`.
Cada fase grava um log em `logs/<fase>.log`. Variáveis opcionais: `CLASSES`, `REPO_PY`,
`BASELINES_PY`. O resultado final fica em `results/summary.csv`.

Para acelerar em GPUs grandes:

```bash
PARALLEL=1 NUM_WORKERS=8 CUDA_VISIBLE_DEVICES=0 DATASET=/caminho/absoluto/insplad-seg \
    bash scripts/run_baselines.sh
```

- `PARALLEL=1`: um processo por classe nas fases `sedifferent`, `anomalib` e `yolo`;
  os logs ficam em `logs/<fase>-<classe>.log`.
- `NUM_WORKERS`: workers do DataLoader em todas as fases (padrão 0). Cada worker usa `/dev/shm`; em contêineres Docker (64 MB por padrão) use 0 ou aumente com `--shm-size`. Muda a sequência
  aleatória das rotações de treino, então os pesos não são idênticos bit a bit aos de uma
  execução com 0 workers.
- Em GPU, `cudnn.benchmark` fica ativado.

Cada script também roda isoladamente (`python -m baselines.<script> --help`).

## Observações

- `materialize.py` cria `data_splits/{val,holdout}/<dataset>/` com links para os arquivos
  originais. O SEDifferNet treina sobre a cópia `val`, então as épocas dos dois heads são
  escolhidas só na validação, sem alterar o código de `core/`.
- Os recipes `best_per_class` e `general` de `config.py` foram escolhidos na ablação
  original, cujo split não é este. Para uma comparação sem nenhuma escolha feita fora da
  validação, use `--recipe baseline` em `run_sedifferent.py`.
- O YOLO usa `last.pt` (épocas fixas), porque com `--shots all` a validação fica sem defeitos.
  O limiar de F1/IoU do YOLO é escolhido em imagens que incluem os defeitos do seu treino.
