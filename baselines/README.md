# Comparação com baselines

Compara o SEDifferNet + head de pixel com métodos não supervisionados do anomalib
(PatchCore, PaDiM, CFLOW-AD, EfficientAD; opcionalmente Reverse Distillation e Dinomaly), com o
RD++ (código oficial em `baselines/rdpp/`) e com uma referência supervisionada (YOLOv8-seg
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
Fases extras: `rdpp`, `postprocess`, `select` e `compare` (ver abaixo). Cada fase grava um log em
`logs/<fase>.log`. O resultado final fica em `results/summary.csv`.

| Variável | Padrão | Efeito |
|---|---|---|
| `CLASSES` | 3 classes públicas | classes processadas |
| `REPO_PY`, `BASELINES_PY` | `.venv*/bin/python` | Python de cada ambiente |
| `SEED` | 42 | seed do split; outro valor usa `splits_seed<N>/`, `data_splits_seed<N>/` e `results_seed<N>/` |
| `RECIPE` | `best_per_class` | recipe do SEDifferNet; fora do padrão, o método se chama `sedifferent-<recipe>` |
| `METHODS` | `patchcore padim cflow efficient_ad` | métodos do anomalib; também `reverse_distillation` e `dinomaly` |
| `TTA` | 0 | 1 exporta também `<método>+flips` (média dos 4 espelhamentos) |
| `VARIANTS` | vazio | variantes de inferência exportadas: `plain hflip flips reflect replicate` e `reflect`/`replicate` com `+hflip` ou `+flips` |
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
ALL_VARIANTS="plain hflip flips reflect replicate reflect+hflip reflect+flips replicate+hflip replicate+flips"
METHODS="patchcore padim cflow efficient_ad reverse_distillation dinomaly" FROM_CHECKPOINT=1 \
    VARIANTS="$ALL_VARIANTS" ... bash scripts/run_baselines.sh anomalib
... bash scripts/run_baselines.sh postprocess select evaluate compare
```

Os baselines recebem os fatores de inferência do recipe do SEDifferNet que não dependem
da arquitetura dele, escolhidos na validação da mesma forma:

| Fator | SEDifferNet | Baselines |
|---|---|---|
| Padding | 112 px, `reflect`/`replicate` | igual (múltiplo do maior stride: 128 no CFLOW); o PaDiM não aceita outro tamanho de entrada |
| TTA | nenhum, `hflip` ou `flips` | igual |
| Níveis somados | subconjuntos de L1/L2/L3 | subconjuntos dos níveis do método: 3 camadas (CFLOW, RD), 2 grupos (Dinomaly), mapas student-teacher e autoencoder (EfficientAD); PatchCore e PaDiM têm um |
| `score_mode` | `raw`, `per_level_std`, `cflow_original` | `raw` e `per_level_std` em todos os multinível; `cflow_original` no CFLOW; `quantile` (normalização do anomalib) no EfficientAD |
| `align_corners` | sim/não | sim/não no upsampling dos níveis |
| Sigma | 0, 2, 4, 8, 12 | igual |
| Score da imagem | máximo ou top 1% | score do modelo, máximo ou top 1% |
| Variantes de treino (featnorm, clamp) | 5 | não se aplicam (específicas do fluxo do SEDifferNet) |

- `anomalib`: cada variante (`<método>+<variante>`) grava o mapa final do método e o mapa
  nativo de cada nível (`levels.npz`, já sem a borda do padding e com o TTA), com as
  médias/desvios por nível nas imagens de treino para o `per_level_std` (`levels.json`).
- `postprocess`: para cada variante, escolhe na validação, por Pixel AUROC, a combinação de
  mapa (o do próprio método ou níveis x `score_mode` x `align_corners`) e sigma; depois o
  score da imagem por Image AUROC. Grava `<variante>+post`; a grade fica em `selection.json`.
  Roda em GPU quando disponível.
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
- O RD++ (`run_rdpp.py`, fase `rdpp`) segue o código oficial, com duas diferenças: entrada
  de 448 px (o tamanho do ruído simplex e o sigma escalam com ela) e escolha da época pela
  média de Image AUROC, Pixel AUROC e AUPRO na validação, a cada 5 épocas de 200; o código
  oficial faz essa escolha no `test`. Precisa de `geomloss` e `numba`.
- O YOLO usa `last.pt` (épocas fixas), porque com `--shots all` a validação fica sem defeitos.
  O limiar de F1/IoU do YOLO é escolhido em imagens que incluem os defeitos do seu treino.
