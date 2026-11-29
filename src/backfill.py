"""Genera el histórico de los últimos N días para tener datos en el dashboard desde el primer despliegue.

Uso:  python -m src.backfill --dias 30
"""
from datetime import datetime, time, timedelta
import argparse

from .config import TZ
from .predict_batch import ejecutar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", type=int, default=30)
    args = ap.parse_args()
    hoy = datetime.now(TZ).date()
    for k in range(args.dias - 1, -1, -1):
        f = hoy - timedelta(days=k)
        r = ejecutar(f, hora_inicio=datetime.combine(f, time(6, 0), tzinfo=TZ))
        print(f, r["estado"], r.get("mae_ayer", "-"), r["mensaje"])


if __name__ == "__main__":
    main()
