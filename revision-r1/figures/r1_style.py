"""Shared typography, palette, paths and point-based canvas for the revision-1 figures.

Every statistical figure is drawn natively in Arial (no LaTeX, no mathtext, no
font substitution) on a canvas exactly as wide as the article's text block
(496.8 pt), so LaTeX places it at 100 %. Axes, panel letters, titles, legends
and annotations are positioned with explicit point offsets from the canvas'
upper-left corner; no automatic layout engine or tight-bbox crop is used.
`save()` rejects overlapping or off-canvas text, non-Arial text, bold text other
than panel letters, text below 7 pt, mathtext, and any unrenamed method label.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import itertools
import json
import os
import re

import matplotlib
matplotlib.use('Agg')  # measurement backend; PDFs are written by the pdf backend at save time
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import numpy as np

# ------------------------------------------------------------------ paths
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROJECT = HERE.parents[2]
# Same overrides as revision-r1/common_r1.py, so a clone outside the project folder works.
DATA = Path(os.environ.get('TESSERA_DATA') or PROJECT / 'data')
RESULTS = Path(os.environ.get('TESSERA_RESULTS') or REPO / 'current-release/results')
VALIDATION = Path(os.environ.get('TESSERA_VALIDATION') or REPO / 'current-release')
FOLLOW = RESULTS / 'followup-20261010'
EXTR = VALIDATION / 'validation-extension/results'
LED = REPO / 'current-release/ledgers'          # read-only score tables
PDF_OUT = Path(os.environ.get('R1_PDF_OUT', REPO / 'output/figures-r1'))
JPG_OUT = Path(os.environ.get('R1_JPG_OUT', REPO / 'output/figures-r1-jpg'))
QA_OUT = Path(os.environ.get('R1_QA_OUT', REPO / 'output/figures-r1-qa'))
for protected in (DATA, RESULTS, LED):
    assert protected not in PDF_OUT.parents and protected not in QA_OUT.parents, protected

# ------------------------------------------------------------- typography
FONT_DIR = Path(os.environ.get('R1_FONT_DIR', HERE / 'fonts'))
for _name in ['Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf', 'Arial Bold Italic.ttf']:
    if (FONT_DIR / _name).exists():  # otherwise matplotlib uses a system-wide Arial
        font_manager.fontManager.addfont(str(FONT_DIR / _name))
FAMILY = 'Arial'
W = 496.8            # text width in points
# Type one point larger than before (12 pt body text), with the spacing that depends on it scaled to match.
LETTER = 13.0        # bold lowercase panel letter
TITLE = 9.5          # panel title
CELL = 9.0           # column titles inside map grids
LABEL = 9.0          # axis labels
TICK = 8.5
LEGEND = 8.5
NOTE = 8.0           # badges, counts and in-axes annotations (minimum size)
HEADER = 22.0        # block top -> axes top (letter/title band)
BASELINE = 13.0      # block top -> letter/title baseline
TITLE_OFFSET = 14.0  # letter left edge -> title left edge
X_AXIS = 28.5        # tick labels plus a one-line axis title below an axes
Y_AXIS = 39.5        # numeric tick labels plus a rotated axis title
LANE = 22.0          # left lane for row letters in map grids
plt.rcParams.update({
    'font.family': FAMILY, 'font.size': LABEL, 'font.weight': 'normal',
    'axes.titlesize': TITLE, 'axes.titleweight': 'normal', 'axes.labelsize': LABEL, 'axes.labelweight': 'normal',
    'xtick.labelsize': TICK, 'ytick.labelsize': TICK, 'legend.fontsize': LEGEND,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'mathtext.fontset': 'custom', 'mathtext.rm': FAMILY, 'mathtext.it': FAMILY + ':italic',
    'mathtext.bf': FAMILY + ':bold', 'mathtext.sf': FAMILY, 'mathtext.default': 'regular',
    'axes.unicode_minus': True, 'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .5,
    'ytick.minor.width': .5, 'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.pad': 2.2,
    'ytick.major.pad': 2.2, 'axes.labelpad': 2.5, 'legend.handlelength': 1.3, 'legend.frameon': False,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'image.interpolation': 'nearest'})

# ------------------------------------------------------------------ names
TST = 'Tessera-ST'
SGM = 'Same-graph mean'
MINUS = '−'
INK = '#000000'
# Arm colours are fixed across every figure (one palette).
COLOR = {'PCA50': '#176b93', 'NeighborMean': '#657780', 'Tuned': '#5d3f8f', 'Tessera': '#bd5b30',
         'SelfOnly': '#527762', 'NoContrast': '#82618e', 'NoGate': '#4f8fae', 'NoScale': '#a37b3c',
         'PermutedXY': '#8a8f93', 'Mean200': '#97a3aa'}
ARM_NAME = {'PCA50': 'PCA50', 'NeighborMean': SGM, 'Tuned': 'Tuned control', 'Tessera': TST,
            'SelfOnly': 'Self-only', 'NoGate': 'No gate', 'NoScale': 'No fusion', 'NoContrast': 'No contrast',
            'PermutedXY': 'Permuted XY'}
LIGHT = '#c9cfd4'
GRAY = '#8c8c8c'
GREEN, SAND, PURPLE, BLUE, ORANGE = '#527762', '#a37b3c', '#82618e', '#176b93', '#bd5b30'
PATIENT_SHADES = ['#26759c', '#b55738', '#688b45', '#9c6295', '#448c81']
CATEGORY = ['#26759c', '#b55738', '#688b45', '#9c6295', '#448c81', '#c79e39',
            '#727fb2', '#a07147', '#c16c86', '#78a8ba', '#929353', '#7f6c83',
            '#aa4c53', '#5d878c', '#b398bc', '#9e9e9e', '#be8969', '#597057',
            '#cfac79', '#839ec2', '#a66764', '#589774', '#9b8640', '#7e76a2',
            '#b3839c', '#65847a', '#b7af69', '#988064', '#a2b7c3', '#4e6878',
            '#b18f9e', '#72a075', '#ba764e', '#8d8baf', '#a6a8a8']
OBJECTS = ['NSCLC_Lung5_Rep2', 'NSCLC_Lung6', 'NSCLC_Lung9_Rep1', 'NSCLC_Lung12', 'NSCLC_Lung13',
           'BCC_PatientA', 'BCC_PatientB', 'BCC_PatientC', 'BCC_PatientD', 'Breast_Visium', 'Colorectal_TVA232',
           'MIBI', 'OpenST_HNSCC26']
SHORT = {n: n.replace('NSCLC_', '').replace('BCC_Patient', 'BCC ').replace('Breast_Visium', 'Breast Visium')
         .replace('Colorectal_TVA232', 'Colorectal TVA').replace('OpenST_HNSCC26', 'Open-ST HNSCC') for n in OBJECTS}
LUNG, BCC = OBJECTS[:5], OBJECTS[5:9]
SEEDS = [1, 2, 3]
BANNED = [r'Tessera(?!-ST)', r'Neighbou?r mean', r'[Ss]ix-neighbou?r', r'\bMean 6\b', r'\$']
# The transfer figure's six-neighbor control averages directed nearest-neighbor lists, so it is not the same-graph
# mean and keeps its own name there.
ALLOWED = {'figure-07': {r'[Ss]ix-neighbou?r'}}

INPUTS: dict[str, str] = {}
PLOT_DATA: dict[str, object] = {}
AUDIT: dict[str, object] = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_key(path):
    """Name an input by its data root, so records match whether or not the folders sit in the project."""
    for label, root in (('data', DATA), ('results', RESULTS), ('validation', VALIDATION), ('repository', REPO)):
        if root in path.parents:
            return str(Path(label) / path.relative_to(root))
    return str(path.relative_to(PROJECT))


def track(path):
    path = Path(path)
    INPUTS[input_key(path.resolve() if not path.is_absolute() else path)] = sha(path)
    return path


def read_json(path):
    return json.loads(track(path).read_text())


def read_csv(path):
    import pandas as pd
    return pd.read_csv(track(path))


def load_npz(path):
    return np.load(track(path), allow_pickle=False)


# ----------------------------------------------------------------- canvas
class Canvas:
    """A fixed-size figure whose children are placed in points from the upper-left corner."""

    def __init__(self, height, width=W):
        self.W, self.H = float(width), float(height)
        self.fig = plt.figure(figsize=(self.W / 72, self.H / 72))
        self.fig._r1_layout = {'canvas_points': [self.W, self.H], 'placement': 'explicit points from upper-left'}
        self.letters = []

    def rect(self, x, y, w, h):
        return [x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H]

    def fx(self, x):
        return x / self.W

    def fy(self, y):
        return 1 - y / self.H

    def text_width(self, strings, size, weight='normal'):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        prop = FontProperties(family=FAMILY, size=size, weight=weight)
        widths = [renderer.get_text_width_height_descent(str(s), prop, ismath=False)[0] * 72 / self.fig.dpi
                  for s in strings if str(s)]
        return max(widths) if widths else 0.0

    def axes(self, x, y, w, h, **kwargs):
        assert w > 0 and h > 0, (x, y, w, h)
        return self.fig.add_axes(self.rect(x, y, w, h), **kwargs)

    def map_axes(self, x, y, w, h, xlim, ylim, halign='left', valign='top', invert_y=True):
        """Equal-aspect axes sized to the data and fitted inside the box; returns (ax, box)."""
        dx, dy = abs(xlim[1] - xlim[0]), abs(ylim[1] - ylim[0])
        ratio = dy / dx
        mw, mh = (w, w * ratio) if w * ratio <= h else (h / ratio, h)
        mx = x + {'left': 0, 'center': (w - mw) / 2, 'right': w - mw}[halign]
        my = y + {'top': 0, 'center': (h - mh) / 2, 'bottom': h - mh}[valign]
        ax = self.axes(mx, my, mw, mh)
        ax.set_xlim(*xlim)
        ax.set_ylim(*(ylim[::-1] if invert_y else ylim))
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax, (mx, my, mw, mh)

    def text(self, x, y, s, size=NOTE, ha='left', va='baseline', gid=None, **kwargs):
        artist = self.fig.text(self.fx(x), self.fy(y), s, fontsize=size, ha=ha, va=va, color=INK,
                               fontweight='normal', **kwargs)
        if gid:
            artist.set_gid(gid)
        return artist

    def letter(self, x, y, letter):
        """Bold lowercase panel letter; (x, y) is its left edge and baseline."""
        x = max(float(x), 1.2)
        artist = self.fig.text(self.fx(x), self.fy(y), letter, fontsize=LETTER, fontweight='bold', color=INK,
                               ha='left', va='baseline')
        artist.set_gid('panel-label')
        self.letters.append(letter)
        return artist

    def header(self, x, y, letter, title, title_size=TITLE):
        """Letter at the block's left edge, short title on the same baseline just to its right."""
        x0 = max(float(x), 1.2) if letter else float(x)
        if letter:
            self.letter(x0, y + BASELINE, letter)
        artist = self.text(x0 + (TITLE_OFFSET if letter else 0), y + BASELINE, title, size=title_size)
        artist.set_gid('panel-title')
        return artist

    def panel(self, x, y, w, h, letter, title, left, bottom, right=4.0, top=HEADER):
        """Header plus a plotting area inset by explicit tick/label allowances (points)."""
        self.header(x, y, letter, title)
        return self.axes(x + left, y + top, w - left - right, h - top - bottom)

    def row_letter(self, x, y, letter, title, y_center):
        """Map-grid convention: bold letter at the lane top, rotated row title centred below it."""
        self.letter(max(float(x), 1.2), y, letter)
        artist = self.text(max(float(x), 0.0) + 6.8, y_center, title, size=CELL, ha='center', va='center', rotation=90)
        artist.set_gid('panel-title')
        return artist

    def legend(self, handles, x, y, ncol, size=LEGEND, **kwargs):
        """Legend whose upper centre is at (x, y) canvas points."""
        y = max(float(y), 1.8)
        options = dict(frameon=False, columnspacing=1.0, handletextpad=.35, borderaxespad=0, borderpad=0,
                       fontsize=size)
        options.update(kwargs)
        return self.fig.legend(handles=handles, loc='upper center', ncol=ncol,
                               bbox_to_anchor=(self.fx(x), self.fy(y)), bbox_transform=self.fig.transFigure,
                               **options)

    def fitted_legend(self, handles, x, y, max_width, size=LEGEND, **kwargs):
        """Fewest rows whose rendered width fits max_width points."""
        n = len(handles)
        for rows in range(1, n + 1):
            ncol = int(np.ceil(n / rows))
            legend = self.legend(handles, x, y, ncol, size=size, **kwargs)
            self.fig.canvas.draw()
            width = legend.get_window_extent(self.fig.canvas.get_renderer()).width * 72 / self.fig.dpi
            if width <= max_width or ncol == 1:
                return legend
            legend.remove()
        return legend

    def extent(self, artist):
        """(x0, y0, x1, y1) in canvas points from the upper-left corner."""
        self.fig.canvas.draw()
        box = artist.get_window_extent(self.fig.canvas.get_renderer())
        s = 72 / self.fig.dpi
        return box.x0 * s, self.H - box.y1 * s, box.x1 * s, self.H - box.y0 * s

    def resize(self, height):
        """Shrink a provisional canvas to its content while keeping every point position."""
        old, fig = self.H, self.fig
        boxes = [(ax, ax.get_position(original=True)) for ax in fig.axes]
        fig.set_size_inches(self.W / 72, height / 72, forward=False)
        for ax, b in boxes:
            top = (1 - b.y1) * old
            h = b.height * old
            ax.set_position([b.x0, 1 - (top + h) / height, b.width, h / height])
        for t in fig.texts:
            x, y = t.get_position()
            t.set_position((x, 1 - (1 - y) * old / height))
        for lg in fig.legends:
            bb = lg.get_bbox_to_anchor()
            x0, y0 = fig.transFigure.inverted().transform((bb.x0, bb.y0))
            lg.set_bbox_to_anchor((x0, 1 - (1 - y0) * old / height), transform=fig.transFigure)
        self.H = height
        fig._r1_layout['canvas_points'] = [self.W, height]


# ------------------------------------------------------------- helpers
def object_rows(ax, names, gap_rows=True, labels=True):
    """Object rows with a half-row gap between cohorts; returns y positions."""
    def cohort(n):
        return 'NSCLC' if n in LUNG else 'BCC' if n in BCC else 'Other'
    y, pos, previous = [], 0., None
    for n in names:
        if gap_rows and previous is not None and cohort(n) != cohort(previous):
            pos += .6
        y.append(pos)
        pos += 1
        previous = n
    ax.set_yticks(y, [SHORT[n] for n in names] if labels else [])
    ax.set_ylim(pos - .4, -.6)
    ax.tick_params(axis='y', length=0)
    return np.array(y)


def contrast_label(ax, comparator='control', direction=True, size=LABEL):
    """Two-line x label for Tessera-ST minus a comparator, with the favoured side spelled out."""
    text = f'{TST} {MINUS} {comparator}'
    if direction:
        text += f'\n< Control   {TST} >'
    ax.set_xlabel(text, fontsize=size, linespacing=1.25)


def plain_log_ticks(axis, ticks):
    """Log-axis ticks written as plain Arial numbers (no mathtext superscripts)."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())
    axis.set_ticklabels([f'{t:,.0f}' if t >= 1 else f'{t:g}' for t in ticks])


def method_handles(keys, marker=None, size=5):
    from matplotlib.lines import Line2D
    markers = {'PCA50': 'o', 'NeighborMean': 's', 'Tuned': 'D', 'Tessera': 'o', 'SelfOnly': 'o'}
    return [Line2D([0], [0], marker=marker or markers.get(k, 'o'), ls='', color=COLOR[k], markeredgewidth=0,
                   markersize=size - (.5 if markers.get(k) == 'D' else 0), label=ARM_NAME[k]) for k in keys]


# --------------------------------------------------------------- checks
def visible_texts(fig):
    texts = list(fig.texts)
    for legend in fig.legends:
        texts += legend.get_texts()
    for ax in fig.axes:
        texts += list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis._update_ticks():
                texts += [label for label in (tick.label1, tick.label2) if label.get_visible()]
        if ax.get_legend() is not None:
            texts += ax.get_legend().get_texts()
    return [t for t in texts if t.get_visible() and t.get_text().strip()]


def _text_polygon(artist, box, renderer, s):
    """Corners (points) of a text run's own rotated rectangle; the axis-aligned box when exact."""
    x0, y0, x1, y1 = box.x0 * s, box.y0 * s, box.x1 * s, box.y1 * s
    angle = artist.get_rotation() % 180
    if angle in (0, 90) or '\n' in artist.get_text():
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    w, h, _ = renderer.get_text_width_height_descent(artist.get_text(), artist.get_fontproperties(), ismath=False)
    w, h = w * s, h * s
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2  # a rotated rectangle shares its centre with its bounding box
    t = np.radians(artist.get_rotation())
    u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    return [tuple(np.array([cx, cy]) + a * w / 2 * u + b * h / 2 * v) for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def _polygons_overlap(p, q, tolerance):
    """Separating-axis test for two convex quadrilaterals; overlap must exceed the tolerance."""
    for poly in (p, q):
        for i in range(4):
            edge = np.subtract(poly[(i + 1) % 4], poly[i])
            axis = np.array([-edge[1], edge[0]]) / (np.hypot(*edge) or 1)
            a = [float(np.dot(axis, c)) for c in p]
            b = [float(np.dot(axis, c)) for c in q]
            if min(max(a), max(b)) - max(min(a), min(b)) <= tolerance:
                return False
    return True


def check_text_layout(fig, name, tolerance=0.3):
    """Reject overlapping text runs (their own rotated rectangles) and text outside the canvas (points)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    s = 72 / fig.dpi
    width, height = fig.bbox.width * s, fig.bbox.height * s
    boxes = []
    for artist in visible_texts(fig):
        box = artist.get_window_extent(renderer)
        if box.width == 0 or box.height == 0:
            continue
        x0, y0, x1, y1 = box.x0 * s, box.y0 * s, box.x1 * s, box.y1 * s
        if x0 < -tolerance or y0 < -tolerance or x1 > width + tolerance or y1 > height + tolerance:
            raise AssertionError(f'{name}: text leaves the canvas: {artist.get_text()!r} '
                                 f'({x0:.1f},{y0:.1f})-({x1:.1f},{y1:.1f}) on {width:.1f}x{height:.1f}')
        boxes.append((artist, _text_polygon(artist, box, renderer, s)))
    overlaps = []
    for (a, p), (b, q) in itertools.combinations(boxes, 2):
        if _polygons_overlap(p, q, tolerance):
            overlaps.append((a.get_text(), b.get_text()))
    if overlaps:
        raise AssertionError(f'{name}: overlapping text runs: {overlaps[:8]}')
    return {'text_runs_checked': len(boxes), 'overlapping_text_runs': 0, 'text_outside_canvas': 0,
            'canvas_points': [round(width, 2), round(height, 2)]}


def check_letter_clearance(fig, name, clearance=1.0):
    """Panel letters keep a clear margin from every axes frame and every other text run."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    s = 72 / fig.dpi
    letters = [t for t in fig.texts if t.get_gid() == 'panel-label']
    frames = [ax.get_window_extent(renderer) for ax in fig.axes if ax.axison]
    pad = clearance / s
    for t in letters:
        b = t.get_window_extent(renderer)
        for f in frames:
            w = min(b.x1 + pad, f.x1) - max(b.x0 - pad, f.x0)
            h = min(b.y1 + pad, f.y1) - max(b.y0 - pad, f.y0)
            if w > 0 and h > 0:
                raise AssertionError(f'{name}: panel letter {t.get_text()!r} is within {clearance} pt of an axes frame')
    return {'panel_letters': [t.get_text() for t in letters], 'letter_axes_clearance_points': clearance}


def save(cv, name, plot_data=None):
    """Audit typography and layout, then write the vector PDF (and a 150-dpi QA PNG)."""
    fig = cv.fig
    letters, sizes = [], []
    for artist in visible_texts(fig):
        text = artist.get_text()
        for pattern in BANNED:
            if pattern in ALLOWED.get(name, ()):
                continue
            assert not re.search(pattern, text), (name, text, pattern)
        assert artist.get_fontfamily() == [FAMILY], (name, text, artist.get_fontfamily())
        weight = artist.get_fontweight()
        if artist.get_gid() == 'panel-label':
            assert weight == 'bold' and re.fullmatch('[a-z]', text), (name, text)
            letters.append(text)
        else:
            assert weight in ('normal', 400), (name, text, weight)
            sizes.append(artist.get_fontsize())
    assert sorted(letters) == [chr(97 + i) for i in range(len(letters))], (name, letters)
    assert min(sizes) >= NOTE - 1e-9, (name, min(sizes))
    layout = check_text_layout(fig, name)
    clearance = check_letter_clearance(fig, name)
    PDF_OUT.mkdir(parents=True, exist_ok=True)
    (QA_OUT / 'native').mkdir(parents=True, exist_ok=True)
    target = PDF_OUT / (name + '.pdf')
    fig.savefig(target, dpi=330, metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'matplotlib',
                                              'Producer': 'matplotlib pdf backend'})
    fig.savefig(QA_OUT / 'native' / (name + '.png'), dpi=150)
    plt.close(fig)
    AUDIT[name] = {'letters': sorted(letters), 'min_text_points': min(sizes), 'max_text_points': max(sizes),
                   'letter_points': LETTER, **layout, **clearance, 'canvas_points': fig._r1_layout['canvas_points']}
    if plot_data is not None:
        PLOT_DATA[name] = plot_data
    return target


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value
