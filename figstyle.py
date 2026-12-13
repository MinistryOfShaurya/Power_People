"""
How the figures are drawn and saved

Journal widths (90, 140, 190 mm), Helvetica or Arial at 5.5 to 7 pt, thin lines, no gridlines.
No notes, sources or descriptive titles on a figure. A panel keeps its letter. Saved as PNG.
"""
import os, logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paths import FIG
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # a machine without Helvetica falls back to the next family, silently

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM          # figure widths in inches
ACCENT, CONTRAST, TEAL, OCHRE, PURPLE = '#C8442C', '#2B6CA3', '#2E9C8F', '#D49A2A', '#7A5FA8'
ACCENT_LIGHT, INK, GREY, LIGHT = '#EDA998', '#1A1A1A', '#8C8C8C', '#D0D0D0'
NEAR_FAR = ['#7F2010', '#C8442C', '#E88B6E', '#9EC3DC', '#2B6CA3']          # five distance bands, nearest first
KIND_COLOR = {'iou': CONTRAST, 'coop': TEAL, 'public': OCHRE, 'rep': PURPLE}
STYLE = {'font.family': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 7,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.titlesize': 8, 'axes.titlepad': 5,
         'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'legend.frameon': False,
         'legend.handlelength': 1.6, 'figure.dpi': 100, 'savefig.dpi': 400, 'axes.grid': False, 'axes.linewidth': 0.5,
         'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
         'lines.linewidth': 1.1, 'lines.markersize': 2.6, 'patch.linewidth': 0.4, 'axes.axisbelow': True, 'pdf.fonttype': 42}
plt.rcParams.update(STYLE)


def letter(ax, s, x=-0.14, y=1.04):
    """Panel letter, bold, top left."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


def zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=GREY, lw=0.5, zorder=0)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight')
    plt.close(fig)


def classes(ax, colors, labels, title=None, ncol=None, y=0.0):
    """Legend of a classed map: one patch per class, in a row under the map."""
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=c, edgecolor=GREY if c in ('white', '#FFFFFF') else 'none', lw=0.3, label=l) for c, l in zip(colors, labels)]
    ax.legend(handles=hs, title=title, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol or len(hs), fontsize=5.8, title_fontsize=6,
              handlelength=1.2, handleheight=0.9, columnspacing=0.8, handletextpad=0.35)


def scalebar(ax, km=500, x=0.03, y=0.04):
    """Scale bar in kilometres for a map in metres (EPSG:5070), lower left."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    px, py = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    ax.plot([px, px + km * 1e3], [py, py], color=INK, lw=0.8, solid_capstyle='butt')
    ax.text(px + km * 5e2, py + 0.012 * (y1 - y0), f'{km:,} km', ha='center', va='bottom', fontsize=5.5)
