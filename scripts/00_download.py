"""Step 0: download raw data (skips anything already present).

  LUCAS (ST_LUCAS v2.0.1)  Zenodo 15349226          ~101 MB archive -> ~500 MB gpkg
  PlantVillage             GitHub spMohanty, sparse  25 folders of the 5 crops (~1 GB)
  PlantDoc                 GitHub pratikkayal        ~1.8 GB
  WorldClim 2.1 (10 min)   geodata.ucdavis.edu       tavg/tmin/tmax/prec (~120 MB)
SoilGrids layers are read remotely by 02_soil_features.py (windows cached).
"""
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import py7zr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW, PV_PREFIX

RAW.mkdir(parents=True, exist_ok=True)


def fetch(url, dest):
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)


def lucas():
    d = RAW / "lucas"
    d.mkdir(exist_ok=True)
    if (d / "lucas_points.gpkg").exists():
        return
    arc = d / "lucas_points_v2.0.1.gpkg.7z"
    fetch("https://zenodo.org/api/records/15349226/files/lucas_points_v2.0.1.gpkg.7z/content", arc)
    py7zr.SevenZipFile(arc).extractall(d)
    arc.unlink()


def plantvillage():
    d = RAW / "plantvillage"
    if not d.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/spMohanty/PlantVillage-Dataset.git", str(d)], check=True)
    patterns = [f"/raw/color/{p}___*" for p in PV_PREFIX]
    (d / ".git" / "info").mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "--no-cone", "--stdin"],
                   input="\n".join(patterns), text=True, check=True)


def plantdoc():
    d = RAW / "plantdoc"
    if not d.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/pratikkayal/PlantDoc-Dataset.git", str(d)], check=True)


def worldclim():
    d = RAW / "worldclim"
    d.mkdir(exist_ok=True)
    for v in ("tavg", "tmin", "tmax", "prec"):
        if (d / v).exists():
            continue
        z = d / f"wc2.1_10m_{v}.zip"
        fetch(f"https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_{v}.zip", z)
        zipfile.ZipFile(z).extractall(d / v)


if __name__ == "__main__":
    lucas(); plantvillage(); plantdoc(); worldclim()
    print("raw data ready in", RAW)
