from __future__ import annotations

import typer

from .config import PrepConfig
from .pipeline import run_data_preparation

app = typer.Typer(add_completion=False, help="CLI para la Fase 3 de preparación de datos")


@app.command()
def prepare(config: str = typer.Option("configs/portalegre.yaml", help="Ruta al archivo YAML de configuración")):
    """Ejecuta el pipeline completo de preparación de datos."""
    cfg = PrepConfig.from_yaml(config)
    summary = run_data_preparation(cfg)
    typer.echo(summary)


if __name__ == "__main__":
    app()
