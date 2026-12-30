"""Appearance of the plots (SolidWorks: plot properties and plot defaults). Kept in scene.settings["plot"]."""
from matplotlib.ticker import FuncFormatter, ScalarFormatter

PLOT = dict(title="", xlabel="", ylabel="", xlim=None, ylim=None, size=9.0, grid=True, legend="best", width=1.6, numbers="automatic", decimals=2, theme="dark", marker=True)
OWN = ("title", "xlabel", "ylabel", "xlim", "ylim")                   # belong to one study, never saved as defaults
LEGENDS = ("best", "upper left", "upper right", "lower left", "lower right", "none"); NUMBERS = ("automatic", "decimals", "scientific")
THEMES = {"dark": dict(face="#2b2d31", axes="#1f2023", line="#666", text="#dddddd", grid="#3a3d44", cursor="#ffd400"), "light": dict(face="#ffffff", axes="#ffffff", line="#444", text="#111111", grid="#cccccc", cursor="#c04000")}


def plot_settings(s): return {**PLOT, **(s.get("plot") or {})}
def without_own(s): return {**s, "plot": {k: v for k, v in (s.get("plot") or {}).items() if k not in OWN}} if s.get("plot") else s


def style(fig, ax, p, xlabel="Time (s)"):
    """Before the curves are drawn."""
    c = THEMES[p["theme"]]; fig.set_facecolor(c["face"]); ax.set_facecolor(c["axes"]); z = p["size"]
    for s in ax.spines.values(): s.set_color(c["line"])
    ax.tick_params(colors=c["text"], labelsize=z); ax.grid(p["grid"], **(dict(color=c["grid"]) if p["grid"] else {})); ax.set_axisbelow(True)
    ax.set_xlabel(p["xlabel"] or xlabel, color=c["text"], fontsize=z); ax.set_ylabel(p["ylabel"], color=c["text"], fontsize=z); ax.set_title(p["title"], color=c["text"], fontsize=z + 2)


def finish(ax, p):
    """After the curves are drawn: legend, ranges, numbers."""
    c = THEMES[p["theme"]]
    if p["legend"] != "none" and ax.get_legend_handles_labels()[0]:
        for t in ax.legend(loc=p["legend"], fontsize=p["size"] - 1, facecolor=c["face"], edgecolor=c["line"]).get_texts(): t.set_color(c["text"])
    if p["xlim"]: ax.set_xlim(*p["xlim"])
    if p["ylim"]: ax.set_ylim(*p["ylim"])
    n = int(p["decimals"])
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(ScalarFormatter() if p["numbers"] == "automatic" else FuncFormatter(lambda x, _, f=f".{n}f" if p["numbers"] == "decimals" else f".{n}e": format(x + 0.0, f))); a.get_offset_text().set_color(c["text"])
