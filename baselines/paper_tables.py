"""LaTeX tables of the paper from ``summary.csv`` and the paired bootstrap.

    python -m baselines.paper_tables --results results --output paper/tabelas_geradas.tex
    python -m baselines.paper_tables --classes glass-insulator vari-grip   # partial tables

Writes the default comparison (``--reference`` is the AttentDifferNet2 export used as its
default), the single configuration chosen on validation
(``+global``) and its leave-one-class-out version (``+loco``), the bootstrap against
AttentDifferNet2 and the inference time. Missing cells print ``\\tbd``; the mean of a
method is ``\\tbd`` unless it has every class. Bold marks the best unsupervised value of
each class and metric; the supervised reference is in italics and never bold.
"""

import argparse
import csv
import math
import os

CLASSES = ('glass-insulator', 'lightning-rod-suspension', 'polymer-insulator-upper-shackle',
           'vari-grip', 'yoke-suspension')
CLASS_LABELS = {
    'lightning-rod-suspension': r'\makecell[l]{lightning-rod- \\ suspension}',
    'polymer-insulator-upper-shackle': r'\makecell[l]{polymer-insulator- \\ upper-shackle}',
}
BASELINES = (('patchcore', 'PatchCore'), ('dinomaly', 'Dinomaly'), ('cflow', 'CFLOW-AD'),
             ('rdpp', 'RD++'), ('efficient_ad', 'EfficientAD'))
SUPERVISED = (('yolo-all', 'YOLOv8-seg (supervised)'),)
OURS = 'AttentDifferNet2 (ours)'
TABLES = {
    'vanilla': dict(
        label='tab:model_comparison',
        methods=BASELINES,
        caption='Hold-out results of every method with its default configuration: the official '
                'one for the baselines and, for AttentDifferNet2, the one chosen on the '
                'InsPLAD-seg validation split. Best unsupervised values in bold; '
                'YOLOv8-seg, trained with the annotated validation defects, is a supervised reference.'),
    'global': dict(
        label='tab:global_config',
        methods=(('adn2-train+global', OURS),) + tuple((f'{m}+global', name) for m, name in BASELINES),
        caption='Hold-out results with one configuration per method for every class, chosen on '
                'the validation split by (Image AUROC + Pixel AUROC + AUPRO) / 3; for AttentDifferNet2 the '
                'choice includes the training option of the pixel head.'),
    'loco': dict(
        label='tab:loco_config',
        methods=(('adn2-train+loco', OURS),) + tuple((f'{m}+loco', name) for m, name in BASELINES),
        caption='As Table~\\ref{tab:global_config}, but the configuration of each class is chosen '
                'on the validation split of the other classes (leave one class out).'),
}
COLUMNS = (('image_auroc', r'\makecell{\textbf{Image} \\ \textbf{AUROC}}'),
           ('pixel_auroc', r'\makecell{\textbf{Pixel} \\ \textbf{AUROC}}'),
           ('aupro', r'\textbf{AUPRO}'),
           ('image_f1_max', r'\makecell{\textbf{Image} \\ \textbf{F1-max}}'),
           ('image_accuracy', r'\makecell{\textbf{Acc.} \\ \textbf{(val. thr.)}}'),
           ('image_f1', r'\makecell{\textbf{F1} \\ \textbf{(val. thr.)}}'))
BOOTSTRAP_METRICS = (('image_auroc', 'Image AUROC'), ('pixel_auroc', 'Pixel AUROC'))
TBD = r'\tbd'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--results', default='results')
    parser.add_argument('--reference', default='adn2-train+global',
                        help='export of AttentDifferNet2 in the main table, the bootstrap and the timing')
    parser.add_argument('--classes', nargs='+', default=list(CLASSES))
    parser.add_argument('--output', default=os.path.join('paper', 'tabelas_geradas.tex'))
    return parser.parse_args()


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def load_summary(results):
    """``{(method, class): {metric: value or None}}``."""
    return {(row['method'], row['class_name']): {k: number(v) for k, v in row.items()}
            for row in read_csv(os.path.join(results, 'summary.csv'))}


def method_values(summary, method, classes):
    """Per-class values in percent plus the mean over ``classes`` (``None`` when missing)."""
    rows = {}
    for class_name in classes:
        found = summary.get((method, class_name), {})
        rows[class_name] = {k: _percent(found.get(k)) for k, _ in COLUMNS}
    rows['mean'] = {k: (sum(rows[c][k] for c in classes) / len(classes)
                        if all(rows[c][k] is not None for c in classes) else None)
                    for k, _ in COLUMNS}
    return rows


def _percent(value):
    return None if value is None else 100 * value


def best_values(table, methods, row):
    best = {}
    for key, _ in COLUMNS:
        values = [table[m][row][key] for m, _ in methods if table[m][row][key] is not None]
        best[key] = round(max(values), 2) if values else None
    return best


def cell(value, best=None, italic=False):
    if value is None:
        return TBD
    text = f'{value:.2f}'
    if italic:
        return rf'\textit{{{text}}}'
    return rf'\textbf{{{text}}}' if best is not None and round(value, 2) == best else text


def comparison_table(summary, spec, classes, with_supervised):
    methods = spec['methods']
    extra = SUPERVISED if with_supervised else ()
    table = {m: method_values(summary, m, classes) for m, _ in methods + extra}
    n_rows = len(methods) + len(extra)
    lines = [r'\begin{table*}[t]', r'    \centering',
             rf'    \caption{{{spec["caption"]}}}', rf'    \label{{{spec["label"]}}}',
             r'    \setlength{\tabcolsep}{4pt}',
             r'    \begin{tabular}{ll' + 'c' * len(COLUMNS) + '}', r'        \toprule',
             r'        \textbf{Class} & \textbf{Model} & '
             + ' & '.join(h for _, h in COLUMNS) + r' \\', r'        \midrule']
    for i, row in enumerate(list(classes) + ['mean']):
        if row == 'mean':
            lines.append(r'        \midrule')
            label = r'\textbf{Average}'
        else:
            label = CLASS_LABELS.get(row, row)
        best = best_values(table, methods, row)
        lines.append(rf'        \multirow{{{n_rows}}}{{*}}{{{label}}}')
        for method, name in methods:
            values = ' & '.join(cell(table[method][row][k], best[k]) for k, _ in COLUMNS)
            lines.append(rf'        & {name} & {values} \\')
        for method, name in extra:
            values = ' & '.join(cell(table[method][row][k], italic=True) for k, _ in COLUMNS)
            lines.append(rf'        & \textit{{{name}}} & {values} \\')
        if row != 'mean' and i < len(classes) - 1:
            lines.append(r'        \midrule')
    lines += [r'        \bottomrule', r'    \end{tabular}', r'\end{table*}']
    return lines


def p_text(p):
    if p is None:
        return TBD
    if p < 0.001:
        return r'$<$0.001'
    return f'{p:.3f}' if p < 0.01 else f'{p:.2f}'


def delta_text(row):
    values = [number(row.get(k)) for k in ('delta', 'ci_low', 'ci_high')]
    if any(v is None for v in values):
        return TBD
    delta, low, high = (100 * v for v in values)
    return rf'${delta:.1f}$ [${low:.1f}$, ${high:.1f}$]'


def bootstrap_table(results, reference, classes):
    rows = read_csv(os.path.join(results, f'comparison_{reference}.csv'))
    compared = {r['class_name'] for r in rows if r['class_name'] != 'mean'}
    complete = compared >= set(classes)
    means = {(r['method'], r['metric']): r for r in rows if r['class_name'] == 'mean'}
    methods = BASELINES + ((f'{reference}:map', 'Ours, map only'),)
    lines = [r'\begin{table}[htbp]', r'    \centering',
             r'    \caption{Paired bootstrap on the hold-out split (mean over the '
             f'{len(classes)} classes, 1{{,}}000 label-stratified resamples): difference to '
             r'AttentDifferNet2 in percentage points, with 95\% CI. Negative values favor '
             r'AttentDifferNet2. Ours, map only: Image AUROC of the mean of the top 1\% of '
             r'the pixel map instead of the image head.}',
             r'    \label{tab:bootstrap}', r'    \scriptsize', r'    \setlength{\tabcolsep}{1.5pt}',
             r'    \begin{tabular}{l' + 'cc' * len(BOOTSTRAP_METRICS) + '}', r'        \toprule',
             '        & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{\textbf{{{n}}}}}'
                                     for _, n in BOOTSTRAP_METRICS) + r' \\',
             '        ' + ' '.join(rf'\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}'
                                  for i in range(len(BOOTSTRAP_METRICS))),
             r'        \textbf{Method} & '
             + ' & '.join([r'\textbf{$\Delta$ [95\% CI]} & \textbf{$p$}'] * len(BOOTSTRAP_METRICS))
             + r' \\', r'        \midrule']
    for method, name in methods:
        cells = []
        for metric, _ in BOOTSTRAP_METRICS:
            row = means.get((method, metric)) if complete else None
            if row is None and method.endswith(':map') and metric != 'image_auroc':
                cells += ['--', '--']
            elif row is None:
                cells += [TBD, TBD]
            else:
                cells += [delta_text(row), p_text(number(row['p_value']))]
        lines.append(rf'        {name} & ' + ' & '.join(cells) + r' \\')
    lines += [r'        \bottomrule', r'    \end{tabular}', r'\end{table}']
    return lines


def timing_table(summary, reference, classes):
    methods = ((reference, OURS),) + BASELINES
    lines = [r'\begin{table}[htbp]', r'    \centering',
             r'    \caption{Inference time per image (forward pass, mean over the classes; '
             r'images are loaded before the clock starts).}',
             r'    \label{tab:inference_time}', r'    \begin{tabular}{lc}', r'        \toprule',
             r'        \textbf{Method} & \textbf{Time (ms) ($\downarrow$)} \\', r'        \midrule']
    for method, name in methods:
        values = [summary.get((method, k), {}).get('seconds_per_image') for k in classes]
        text = (f'{1000 * sum(values) / len(values):.1f}'
                if all(v is not None for v in values) else TBD)
        lines.append(rf'        {name} & {text} \\')
    lines += [r'        \bottomrule', r'    \end{tabular}', r'\end{table}']
    return lines


def main():
    args = parse_args()
    summary = load_summary(args.results)
    parts = [r'% Generated by baselines/paper_tables.py; edit the script, not this file.',
             r'\providecommand{\tbd}{\textcolor{red}{TBD}}', '']
    vanilla = dict(TABLES['vanilla'], methods=((args.reference, OURS),) + TABLES['vanilla']['methods'])
    parts += comparison_table(summary, vanilla, args.classes, with_supervised=True) + ['']
    parts += bootstrap_table(args.results, args.reference, args.classes) + ['']
    parts += timing_table(summary, args.reference, args.classes) + ['']
    parts += comparison_table(summary, TABLES['global'], args.classes, with_supervised=False) + ['']
    parts += comparison_table(summary, TABLES['loco'], args.classes, with_supervised=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(parts) + '\n')
    filled = sum(1 for key in summary if key[1] in args.classes)
    print(f"-> {args.output} ({filled} method/class results)")


if __name__ == '__main__':
    main()
