"""Figura 2 do artigo: cota observada e prevista em Muçum (86510000) na cheia de maio de 2024.

Três painéis (previsões de 6, 8 e 12 h), em tons de cinza: cada modelo é identificado pelo tipo de linha e pelo
marcador, não pela cor. As previsões são alinhadas ao instante previsto (t + h), como no notebook 05.

Entrada: outputs/preds/com_imerg/<modelo>__86510000.parquet (notebooks 03 e 04).
Saída: outputs/figs/artigo/figura2_eventos.jpg e .tif (300 dpi).

Uso:
    python -m src.figura_eventos
    python -m src.figura_eventos --preds outra/pasta --saida outputs/figs/artigo/figura2_eventos
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.dates import DateFormatter, DayLocator  # noqa: E402

from . import config, metrics  # noqa: E402
from .figura_util import DIR_ARTIGO, salvar_cinza  # noqa: E402

ALVO, EVENTO = "86510000", "mai/2024"
PREDS = config.OUTPUTS / "preds" / "com_imerg"
SAIDA = DIR_ARTIGO / "figura2_eventos"

PASSO_MARCADOR_H = 18             # um marcador a cada 18 h; HGB e GRU defasados em 9 h
OBSERVADO = dict(color="black", lw=2.6, ls="-", zorder=3)
# modelo: (nome no artigo, estilo da linha, defasagem do marcador em h)
MODELOS = {
    "persistencia": ("Persistência", dict(color="0.62", lw=1.5, ls=(0, (5, 2)), zorder=2), None),
    "ridge": ("Ridge", dict(color="0.1", lw=1.5, ls=(0, (1, 1.3)), zorder=4), None),
    "hgb": ("HGB", dict(color="0.3", lw=1.0, ls="-", marker="o", ms=4.8, mfc="white", mew=1.0, zorder=6), 0),
    "mlp": ("MLP", dict(color="0.2", lw=1.2, ls=(0, (7, 2, 1.2, 2)), zorder=5), None),
    "gru": ("GRU", dict(color="0.45", lw=1.0, ls="-", marker="^", ms=5.2, mfc="0.45", mec="0.2", mew=0.6,
                        zorder=6), 9),
}


def carregar(pasta=PREDS) -> dict[str, pd.DataFrame]:
    arqs = {m: Path(pasta) / f"{m}__{ALVO}.parquet" for m in MODELOS}
    falta = [a.name for a in arqs.values() if not a.exists()]
    if falta:
        raise FileNotFoundError(f"Faltam previsões em {pasta}: {falta}. Rode os notebooks 03 e 04 com USE_IMERG = True.")
    return {m: pd.read_parquet(a) for m, a in arqs.items()}


def figura(saida=SAIDA, preds=PREDS, dpi=300) -> list[Path]:
    dados = carregar(preds)
    ini, fim = config.EVENTS[EVENTO]
    horas = pd.date_range(ini, pd.Timestamp(fim) + pd.Timedelta(hours=23), freq="h")

    def serie(df, coluna, h):
        # relógio horário completo: lacunas ficam como lacunas e os marcadores caem a cada 18 h exatas
        return metrics.as_series(df.index, df[f"{coluna}_{h}h"], h).reindex(horas)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.7})
    fig, axes = plt.subplots(len(config.HORIZONS), 1, figsize=(7.2, 8.4), sharex=True, layout="constrained")
    for ax, h in zip(axes, config.HORIZONS):
        ax.plot(horas, serie(dados["persistencia"], "obs", h), label="Observado", **OBSERVADO)
        for m, (nome, estilo, defasagem) in MODELOS.items():
            marcas = None if defasagem is None else (defasagem, PASSO_MARCADOR_H)
            ax.plot(horas, serie(dados[m], "pred", h), label=nome, markevery=marcas, **estilo)
        ax.text(0.985, 0.94, f"Previsão de {h} h", transform=ax.transAxes, ha="right", va="top", fontsize=10)
        ax.set_ylabel("Cota (cm)")
        ax.set_ylim(bottom=0)
        ax.grid(color="0.88", lw=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlim(horas[0], horas[-1])
    axes[-1].xaxis.set_major_locator(DayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(DateFormatter("%d/%m"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=6, fontsize=8.5,
               frameon=False, handlelength=3.4, columnspacing=1.3)
    arqs = salvar_cinza(fig, saida, dpi)
    plt.close(fig)
    return arqs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", default=str(PREDS), help="pasta com <modelo>__86510000.parquet")
    ap.add_argument("--saida", default=str(SAIDA), help="caminho sem extensão; grava .jpg e .tif")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    for p in figura(a.saida, a.preds, a.dpi):
        print(f"Salvo: {p}")
