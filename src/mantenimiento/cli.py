"""Interfaz de comandos para adquisición y entrenamiento."""
import argparse
import logging
from pathlib import Path
from .datos import descargar
from .pipeline import configuracion, ejecutar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='accion', required=True)
    d = sub.add_parser('descargar')
    d.add_argument('--raw', type=Path, default=Path('data/raw'))
    d.add_argument('--zip-local', type=Path)
    e = sub.add_parser('entrenar')
    e.add_argument('--raw', type=Path, default=Path('data/raw'))
    e.add_argument('--config', type=Path, default=Path('configs/default.yaml'))
    e.add_argument('--out', type=Path)
    e.add_argument('--demo', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.accion == 'descargar':
        descargar(args.raw, args.zip_local)
    else:
        out = args.out or Path('reports/demo' if args.demo else 'reports/fd001')
        meta = ejecutar(configuracion(args.config), args.raw, out, args.demo)
        print(f"{meta['origen']} | {meta['modelo']} | RMSE={meta['metricas_test']['rmse']:.3f}")


if __name__ == '__main__':
    main()
