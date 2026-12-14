"""Jalankan penyiapan data, analisis, dan pembuatan grafik."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = ("persiapan_data", "analisis", "buat_grafik")


def main():
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    for stage in STAGES:
        print(f"Menjalankan {stage}.py", flush=True)
        with (output / f"log_{stage}.txt").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, str(ROOT / f"{stage}.py")],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    print("Analisis selesai.")


if __name__ == "__main__":
    main()
