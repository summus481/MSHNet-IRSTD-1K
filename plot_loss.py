"""Redraw a run with python plot_loss.py runs/<run-folder>."""

import argparse
import csv
from pathlib import Path
import warnings


def plot_loss(path):
    """Plot unsmoothed epoch means. Accept a run directory or its loss.csv."""
    path = Path(path)
    if path.is_dir():
        path = path / 'loss.csv'
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No epochs recorded in {path}')

    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    epochs = [int(row['epoch']) for row in rows]
    with rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig = Figure(figsize=(6, 3.6), layout='constrained')
        ax = fig.subplots()
        for key, label, color, style in (
            ('train_loss', 'Train loss', '#165A94', '-'),
            ('test_loss', 'Test loss', '#C24717', '--'),
        ):
            values = [float(row[key]) for row in rows]
            ax.plot(epochs, values, label=label, color=color, linestyle=style,
                    linewidth=1.5, marker='o' if len(epochs) == 1 else None)
        ax.set(xlabel='Epoch', ylabel='Loss')
        ax.set_xlim(1, max(2, epochs[-1]))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#DCE2E9', linewidth=0.65)
        ax.legend(frameon=False, loc='best')
        fig.savefig(path.with_suffix('.png'), dpi=400)
        fig.savefig(path.with_suffix('.pdf'))


def record_epoch(folder, epoch, train_loss, test_loss):
    """Append one epoch without loading matplotlib or rendering a figure."""
    path = Path(folder) / 'loss.csv'
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(['epoch', 'train_loss', 'test_loss'])
        writer.writerow([epoch, train_loss, test_loss])
    print(f'Epoch {epoch}: train loss {train_loss:.6f}, test loss {test_loss:.6f} | {path}')


def save_final_plot(folder):
    """Render both curves once after all epochs have finished."""
    path = Path(folder) / 'loss.csv'
    try:
        plot_loss(path)
        print(f'Loss curves saved: {path.with_suffix(".png")} and {path.with_suffix(".pdf")}')
    except Exception as exc:
        warnings.warn(f'Loss data saved. Redraw with python plot_loss.py "{path}". {exc}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot training and test loss from loss.csv')
    parser.add_argument('path', type=Path, help='Run folder or loss.csv')
    plot_loss(parser.parse_args().path)
