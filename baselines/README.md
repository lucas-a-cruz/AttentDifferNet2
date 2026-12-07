# Comparação com baselines

Compara o SEDifferNet + head de pixel com métodos não supervisionados do anomalib
(PatchCore, PaDiM, CFLOW-AD, EfficientAD; opcionalmente Reverse Distillation e Dinomaly) e com uma referência supervisionada (YOLOv8-seg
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

Fases padrão, nesta ordem: `split`, `materialize`, `sedifferent`, `anomalib`, `yolo`, `evaluate`.
Fases extras: `postprocess`, `select` e `compare` (ver abaixo). Cada fase grava um log em
`logs/<fase>.log`. O resultado final fica em `results/summary.csv`.

| Variável | Padrão | Efeito |
|---|---|---|
| `CLASSES` | 3 classes públicas | classes processadas |
| `REPO_PY`, `BASELINES_PY` | `.venv*/bin/python` | Python de cada ambiente |
| `SEED` | 42 | seed do split; outro valor usa `splits_seed<N>/`, `data_splits_seed<N>/` e `results_seed<N>/` |
| `RECIPE` | `best_per_class` | recipe do SEDifferNet; fora do padrão, o método se chama `sedifferent-<recipe>` |
| `METHODS` | `patchcore padim cflow efficient_ad` | métodos do anomalib; também `reverse_distillation` e `dinomaly` |
| `TTA` | 0 | 1 exporta também `<método>+flips` (média dos 4 espelhamentos) |
| `VARIANTS` | vazio | variantes de inferência exportadas: `plain flips reflect replicate reflect+flips replicate+flips` |
| `FROM_CHECKPOINT` | 0 | 1 pula o treino e exporta do último checkpoint em `anomalib_work` |
| `RESULTS` | `results` ou `results_seed<N>` | pasta dos resultados |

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
- A latência (`seconds_per_image`) só é comparável entre métodos quando cada um roda
  sozinho na GPU (`PARALLEL=0`, sem outros processos).

Cada script também roda isoladamente (`python -m baselines.<script> --help`).

## Fatores de inferência e testes de significância

```bash
METHODS="patchcore padim cflow efficient_ad" TTA=1 ... bash scripts/run_baselines.sh anomalib
METHODS="patchcore cflow" FROM_CHECKPOINT=1 VARIANTS="reflect replicate reflect+flips replicate+flips" \
    ... bash scripts/run_baselines.sh anomalib
... bash scripts/run_baselines.sh postprocess select evaluate compare
```

Os fatores de inferência do recipe do SEDifferNet também valem para os baselines:

- TTA (*test-time augmentation*): o mesmo modelo processa a imagem original e as versões
  espelhadas na horizontal, na vertical e nas duas direções; os mapas são desespelhados e
  promediados. `TTA=1` exporta `<método>+flips`.
- Padding: a entrada do modelo ganha `--pad` pixels (112 por padrão) em cada borda, por
  reflexão (`reflect`) ou repetição (`replicate`), e a borda correspondente é cortada do
  mapa. Variantes `<método>+reflect`, `<método>+replicate` e as mesmas com `+flips`.
  O PaDiM ajusta uma gaussiana por posição e não aceita outro tamanho de entrada, então
  fica sem padding.
- `postprocess`: para cada variante, escolhe na validação o sigma da gaussiana (por Pixel
  AUROC) e o score de imagem (score do modelo, máximo ou média do top 1%, por Image AUROC)
  e grava `<variante>+post`. A grade da validação fica em `selection.json`.
- `select`: por classe, escolhe a variante `+post` de maior Pixel AUROC na validação
  (empate: Image AUROC) e a liga em `<método>+best`, como o recipe `best_per_class`.
- `compare`: bootstrap pareado (1000 reamostragens do holdout, estratificadas por rótulo)
  das diferenças de cada método para o `sedifferent`, por classe e na média das classes.
  Grava `results/comparison.csv` com delta, IC de 95% e p-valor bilateral.

## Observações

- `materialize.py` cria `data_splits/{val,holdout}/<dataset>/` com links para os arquivos
  originais. O SEDifferNet treina sobre a cópia `val`, então as épocas dos dois heads são
  escolhidas só na validação, sem alterar o código de `core/`.
- Os recipes `best_per_class` e `general` de `config.py` foram escolhidos na ablação
  original, cujo split não é este. Para uma comparação sem nenhuma escolha feita fora da
  validação, use `RECIPE=baseline`.
- O Dinomaly usa a imagem inteira em 448×448 (o padrão do anomalib recorta o centro em
  392), para o mapa cobrir as mesmas máscaras dos outros métodos.
- O YOLO usa `last.pt` (épocas fixas), porque com `--shots all` a validação fica sem defeitos.
  O limiar de F1/IoU do YOLO é escolhido em imagens que incluem os defeitos do seu treino.
