"""One reproducible SVG figure, including the feasible domain of the local option."""

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

from .economics import API_FIXED, NAMES, PILOT, crossover, local_bill

INK = "#162e44"
MUTED = "#496179"
GRID = "#d9e3eb"
COLORS = ("#007e70", "#b45309", INK)
MARKERS = ("o", "D", "^")


def fmt(x, digits):
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def draw(stats, local, target):
    cap = local["capacity"]
    models = list(stats)
    costs = [s["unit"] for s in stats.values()]
    if any(v is None or v <= 0 for v in costs) or cap < PILOT:
        raise ValueError("The log-scale comparison requires measured positive costs and feasible demand")
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "gtm-pilot-v1",
                         "font.family": "DejaVu Sans", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(16, 8.6), facecolor="white")
    ax = fig.add_axes([.09, .18, .56, .60])
    x0 = 10
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x0, cap * 1.15)
    ymin = 10 ** math.floor(math.log10(min(costs)*x0))
    ymax = max(max(costs)*cap + API_FIXED, local_bill(cap, local)) * 2.45
    ax.set_ylim(ymin, ymax)
    xs = [10 ** k for k in range(1, 8) if 10 ** k < cap * .73]
    ys = [10 ** k for k in range(-9, 8) if ymin <= 10 ** k < ymax]
    ax.set_xticks(xs, [fmt(x, 0) for x in xs])
    ax.set_yticks(ys, [fmt(y, max(0, -round(math.log10(y)))) for y in ys])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0, pad=10, colors=MUTED, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color=GRID, lw=.9, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Решённые задачи за месяц", color=INK, fontsize=14, labelpad=15)
    ax.set_title("Полные расходы, USD в месяц", color=INK, loc="left", fontsize=14, pad=23)
    fig.text(.045, .93, "Сколько стоит обработка карточек ГТМ", color=INK,
             weight="bold", fontsize=25)
    fig.text(.045, .877,
             "Тарифы Mistral AI и свой сервер с Ministral 3B     /     Постоянные и переменные затраты",
             color=MUTED, fontsize=14)
    for x, label, align in [(PILOT, "Пилот · 50", "center"),
                            (cap, "Предел · " + fmt(cap, 0), "right")]:
        ax.axvline(x, color=MUTED, lw=1.2, ls=(0, (3, 3)), zorder=1)
        ax.text(x, 1.009, label, transform=ax.get_xaxis_transform(), ha=align, va="bottom",
                color=INK, fontsize=11, weight="bold")
    x_series = [x0 * (cap/x0)**(j/160) for j in range(161)]
    x_series[-1] = cap
    breakdown = []
    crosses = []
    for i, m in enumerate(models + [None]):
        if m is None:
            label = "Свой сервер · 3B"
            y = [local_bill(x, local) for x in x_series]
            forecast = local_bill(PILOT, local)
        else:
            label = NAMES[m]
            y = [API_FIXED + costs[i]*x for x in x_series]
            forecast = API_FIXED + costs[i]*PILOT
            cross, _ = crossover(costs[i], local)
            if cross is not None and x0 <= cross <= cap:
                crosses.append((i, cross))
        ax.plot(x_series, y, lw=2.7, color=COLORS[i], zorder=3,
                ls=[(0, (6, 2)), "-", "-"][i])
        ax.scatter([PILOT, cap], [forecast, y[-1]], marker=MARKERS[i], color=COLORS[i],
                   zorder=4, s=56, edgecolor="white", lw=1)
        breakdown.append((label, forecast, y[-1]))
    for i, x in crosses:
        ax.scatter(x, local_bill(x, local), s=62, zorder=6, facecolor="white",
                   edgecolor=COLORS[i], lw=2)
        ax.annotate(fmt(x, 0), (x, local_bill(x, local)), xytext=(0, 10),
                    textcoords="offset points", color=COLORS[i], fontsize=11, ha="center")
    panel = FancyBboxPatch((.685, .148), .294, .663, boxstyle="round,pad=0.006,rounding_size=0.014",
                           transform=fig.transFigure, lw=0, facecolor="#f2f6f9")
    fig.add_artist(panel)
    fig.text(.703, .765, "Бюджет в двух точках, USD", color=INK, fontsize=15, weight="bold")
    for x, value in ((.836, "Пилот"), (.910, "Предел")):
        fig.text(x, .712, value, fontsize=11, color=MUTED)
    for i, (name, small, large) in enumerate(breakdown):
        y = .625 - i * .104
        fig.add_artist(Line2D([.707], [y + .005], transform=fig.transFigure, markersize=7,
                              color=COLORS[i], marker=MARKERS[i], lw=0))
        fig.text(.719, y, name, color=COLORS[i], fontsize=10.6, weight="bold")
        fig.text(.881, y, fmt(small, 5 if small < 1 else 2), ha="right", fontsize=11.8, color=INK)
        fig.text(.962, y, fmt(large, 2), ha="right", fontsize=11.8, color=INK)
    fig.add_artist(Line2D([.703, .960], [.343, .343], transform=fig.transFigure, color=GRID))
    message = ("Пересечения в пределах мощности" if crosses
               else "До предела пересечений нет")
    fig.text(.703, .296, message, fontsize=13.0, weight="bold", color=INK)
    best = min(range(len(costs)), key=costs.__getitem__)
    fig.text(.703, .246, "Минимум для пилота", fontsize=11.4, color=MUTED)
    fig.text(.703, .196, NAMES[models[best]] + " по API", fontsize=15.0,
             color=COLORS[best], weight="bold")
    fig.text(.045, .042, "Обе шкалы логарифмические. Линии заканчиваются на пределе одной станции. "
             "Тарифы без НДС, расчёт на наблюдаемом составе задач.", fontsize=11, color=MUTED)
    fig.savefig(target, format="svg", metadata={"Date": None})
    plt.close(fig)
    # Keep generated SVG diffs clean without changing path geometry.
    lines = target.read_text("utf-8").splitlines()
    target.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
