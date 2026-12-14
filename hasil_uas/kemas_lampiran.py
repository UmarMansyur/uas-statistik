"""Kemas kode dan hasil analisis."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "Lampiran_UAS_DeretWaktu_Umar_Batari.zip"
FOLDERS = ("data", "output", "gambar")
SUFFIXES = {".csv", ".json", ".zip", ".png", ".pdf", ".txt"}


def main():
    files = [*ROOT.glob("*.py"), ROOT / "requirements.txt"]
    for name in FOLDERS:
        files.extend(
            path
            for path in (ROOT / name).rglob("*")
            if path.is_file()
            and path.suffix in SUFFIXES
            and not path.name.startswith(("log_", "kompilasi_"))
        )
    with zipfile.ZipFile(DEST, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, Path("hasil_uas") / path.relative_to(ROOT))
    with zipfile.ZipFile(DEST) as archive:
        if archive.testzip() is not None:
            raise ValueError("Arsip lampiran gagal pemeriksaan CRC.")
    print(
        f"{DEST.name}: {len(set(files))} berkas, {DEST.stat().st_size/1024**2:.1f} MiB"
    )


if __name__ == "__main__":
    main()
