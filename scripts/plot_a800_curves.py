"""Render recorded SkillEM train loss and validation scores to a PNG."""
import argparse
import json
from pathlib import Path


def load_points(train):
    loss, validation = [], []
    marker = train / 'latest.json'
    committed = json.loads(marker.read_text())['round'] if marker.exists() else 0
    for directory in sorted(train.glob('round-*')):
        curve = directory / 'train-curve.jsonl'
        if curve.exists():
            for line in curve.read_text().splitlines(keepends=True):
                if line.endswith('\n'):
                    loss.append(json.loads(line))
        metrics = directory / 'metrics.json'
        if metrics.exists() and int(directory.name.split('-')[-1]) <= committed:
            validation.append(json.loads(metrics.read_text()))
    return loss, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    loss, validation = load_points(args.train)
    if not loss and not validation:
        parser.error('No M-step or completed validation metrics yet')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                     layout='constrained')
    if loss:
        left.plot([r['step'] for r in loss], [r['train_loss'] for r in loss], marker='.')
    if validation:
        steps = [r['step'] for r in validation]
        right.plot(steps, [r['validation']['macro_em'] for r in validation], marker='o', label='Macro EM')
        right.plot(steps, [r['validation']['all']['em'] for r in validation], marker='s', label='Overall EM')
        right.legend()
    left.set_ylabel('Train loss (sampled negative Q)')
    right.set(ylabel='Validation score', xlabel='Optimizer updates', ylim=(-.02, 1.02))
    for axis in (left, right):
        axis.grid(alpha=.25)
    output = args.output or args.train / 'curves.png'
    fig.savefig(output, dpi=150)
    print(output)


if __name__ == '__main__':
    main()
