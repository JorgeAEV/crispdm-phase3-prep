# phase3_prep_v2

Pipeline modular para **CRISP-DM Fase 3: Preparación de los Datos** usando el dataset **UCI Predict Students Dropout and Academic Success**.

## Qué expande

Este segundo código amplía la fase 3 en cinco frentes:

1. **Seleccionar datos**: selección configurable de columnas por perfiles o lista explícita.
2. **Limpiar datos**: validación, reporte de faltantes, duplicados, clipping opcional de outliers y trazabilidad.
3. **Construir datos**: creación de variables derivadas académicas y de progreso.
4. **Integrar datos**: consolidación de datos limpios + atributos derivados + metadata.
5. **Formatear datos**: split train/test, codificación, imputación, escalado y exportación de matrices listas para modelado.

## Estructura

```text
phase3_prep_v2/
  README.md
  requirements.txt
  configs/
    portalegre.yaml
  phase3_prep/
    __init__.py
    __main__.py
    cli.py
    config.py
    io.py
    schema.py
    features.py
    pipeline.py
    reports.py
    utils.py
  scripts/
    run_prepare.py
  tests/
    test_smoke.py
```

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución rápida

```bash
python -m phase3_prep --config configs/portalegre.yaml
```

## Salidas

Por cada ejecución se crea una carpeta `artifacts/<run_id>/` con:

- `raw/`: dataset bruto normalizado.
- `selected/`: columnas seleccionadas y justificación.
- `cleaned/`: datos limpios y reporte de limpieza.
- `features/`: datos con atributos derivados + catálogo.
- `formatted/`: X_train, X_test, y_train, y_test, preprocessor y metadata.
- `profiling/`: perfil HTML opcional.
- `metadata/`: resumen JSON de la corrida.

## Integración sin romper tu flujo actual

Este paquete es **aditivo**. No reemplaza tu script actual `dataset_uci.py`; lo complementa.

- Puedes seguir usando tu script exploratorio.
- Este pipeline genera los artefactos estructurados para la fase 3.
- Los archivos de `formatted/` son la entrada recomendada para la fase 4.

## Ejecución con CSV local

El config ya apunta a `../data.csv`, por lo que si colocas `phase3_prep_v2/` dentro del mismo directorio donde está `data.csv`, funcionará sin cambios.

## Notas

- Si `pandera`, `ucimlrepo` o `ydata-profiling` no están instalados, el pipeline sigue funcionando con fallback.
- Si no hay motor parquet disponible, exporta también en CSV.
