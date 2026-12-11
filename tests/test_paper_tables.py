import csv
import sys

from baselines import paper_tables

CLASSES = ['glass-insulator', 'vari-grip']


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_row(method, class_name, value):
    row = dict(method=method, class_name=class_name)
    row.update({key: value for key, _ in paper_tables.COLUMNS})
    row['seconds_per_image'] = 0.01
    return row


def run(tmp_path, monkeypatch):
    output = tmp_path / 'tables.tex'
    monkeypatch.setattr(sys, 'argv', ['paper_tables', '--results', str(tmp_path),
                                      '--classes', *CLASSES, '--output', str(output),
                                      '--reference', 'sedifferent-baseline'])
    paper_tables.main()
    return output.read_text(encoding='utf-8')


def test_bold_mean_and_missing_cells(tmp_path, monkeypatch):
    write_csv(tmp_path / 'summary.csv', [
        summary_row('sedifferent-baseline', 'glass-insulator', 0.9),
        summary_row('sedifferent-baseline', 'vari-grip', 0.8),
        summary_row('patchcore', 'glass-insulator', 0.7),
        summary_row('yolo-all', 'glass-insulator', 0.99),
    ])
    text = run(tmp_path, monkeypatch)
    vanilla = text.split(r'\label{tab:model_comparison}')[1].split(r'\end{table*}')[0]
    ours = [line for line in vanilla.splitlines() if 'AttentDifferNet2 (ours)' in line]
    patchcore = [line for line in vanilla.splitlines() if 'PatchCore' in line]

    assert r'\textbf{90.00}' in ours[0] and r'\textbf{80.00}' in ours[1]
    assert r'\textbf{85.00}' in ours[2]
    assert '70.00' in patchcore[0] and r'\textbf' not in patchcore[0]
    assert patchcore[1].count(r'\tbd') == len(paper_tables.COLUMNS)
    assert patchcore[2].count(r'\tbd') == len(paper_tables.COLUMNS)
    assert r'\textit{99.00}' in vanilla
    assert r'\providecommand{\tbd}' in text


def test_bootstrap_rows_and_time(tmp_path, monkeypatch):
    write_csv(tmp_path / 'summary.csv', [summary_row('sedifferent-baseline', k, 0.9) for k in CLASSES])
    rows = [dict(class_name=k, method='patchcore', metric='image_auroc', delta=-0.04,
                 ci_low=-0.08, ci_high=-0.002, p_value=0.04) for k in CLASSES + ['mean']]
    write_csv(tmp_path / 'comparison_sedifferent-baseline.csv', rows)
    text = run(tmp_path, monkeypatch)
    bootstrap = text.split(r'\label{tab:bootstrap}')[1].split(r'\end{table}')[0]
    patchcore = next(line for line in bootstrap.splitlines() if 'PatchCore' in line)
    timing = text.split(r'\label{tab:inference_time}')[1].split(r'\end{table}')[0]

    assert r'$-4.0$ [$-8.0$, $-0.2$] & 0.04 & \tbd & \tbd' in patchcore
    assert 'AttentDifferNet2 (ours) & 10.0' in timing
