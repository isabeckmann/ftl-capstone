"""Gravação das figuras do artigo: tons de cinza, 300 dpi, em .jpg e .tif (normas da Revista da UNIFA)."""
from __future__ import annotations

import io
from pathlib import Path

from . import config

DIR_ARTIGO = config.OUTPUTS / "figs" / "artigo"


def salvar_cinza(fig, saida, dpi: int = 300) -> list[Path]:
    """Salva `fig` em tons de cinza (PIL, modo "L") como <saida>.jpg e <saida>.tif, com o dpi gravado no arquivo.

    A extensão de `saida`, se houver, é ignorada: os dois formatos são sempre gerados."""
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB").convert("L")
    base = Path(saida).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    jpg, tif = base.with_suffix(".jpg"), base.with_suffix(".tif")
    img.save(jpg, quality=95, dpi=(dpi, dpi))
    img.save(tif, compression="tiff_lzw", dpi=(dpi, dpi))
    return [jpg, tif]
