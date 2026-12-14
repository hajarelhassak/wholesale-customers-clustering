"""Télécharge et vérifie le fichier CSV officiel UCI Wholesale Customers.

Ce programme est appelé au premier démarrage si le fichier est absent.
Il ne crée aucune donnée artificielle et ne remplace jamais un CSV existant.
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TARGET = DATA_DIR / "Wholesale customers data.csv"
EXPECTED_COLUMNS = [
    "Channel",
    "Region",
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
EXPECTED_ROWS = 440
DOWNLOAD_URLS = [
    "https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv",
]


def _extract_csv(payload: bytes) -> bytes:
    """Extrait le contenu CSV d'une réponse CSV ou d'une archive ZIP UCI."""
    stream = io.BytesIO(payload)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            candidates = [
                name
                for name in archive.namelist()
                if Path(name).name.lower() == TARGET.name.lower()
            ]
            if not candidates:
                raise ValueError("L'archive UCI ne contient pas le fichier CSV attendu.")
            return archive.read(candidates[0])
    return payload


def validate_csv_bytes(payload: bytes) -> tuple[bool, str]:
    """Vérifie l’en-tête attendu, les 440 lignes et les dépenses numériques non négatives."""
    try:
        decoded = payload.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(decoded))
        if reader.fieldnames != EXPECTED_COLUMNS:
            return False, "Les colonnes du fichier ne correspondent pas au jeu de données UCI attendu."
        rows = list(reader)
        if len(rows) != EXPECTED_ROWS:
            return False, f"Le fichier contient {len(rows)} lignes au lieu des {EXPECTED_ROWS} attendues."
        for row_number, row in enumerate(rows, start=2):
            for column in EXPECTED_COLUMNS[2:]:
                try:
                    value = float(row[column])
                except (TypeError, ValueError):
                    return False, f"Valeur non numérique dans {column}, ligne {row_number}."
                if value < 0:
                    return False, f"Valeur négative dans {column}, ligne {row_number}."
        return True, "Jeu de données UCI valide (440 clients, 8 colonnes)."
    except (UnicodeDecodeError, csv.Error) as exc:
        return False, f"CSV illisible : {exc}"


def download_dataset(target: Path = TARGET) -> Path:
    """Télécharge le fichier uniquement s’il manque ; ne remplace jamais un fichier existant."""
    target = Path(target)
    if target.exists():
        valid, message = validate_csv_bytes(target.read_bytes())
        if not valid:
            raise RuntimeError(
                f"Un fichier existe déjà mais il n'est pas valide : {target}\n{message}\n"
                "Corrigez-le ou renommez-le avant de relancer. Il n'a pas été remplacé."
            )
        print(f"Jeu de données déjà présent : {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in DOWNLOAD_URLS:
        try:
            print(f"Téléchargement du dataset officiel depuis UCI : {url}")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CustomerClusteringUIC/1.0"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()
            csv_payload = _extract_csv(payload)
            valid, message = validate_csv_bytes(csv_payload)
            if not valid:
                raise ValueError(message)
            temporary = target.with_suffix(target.suffix + ".download")
            temporary.write_bytes(csv_payload)
            temporary.replace(target)
            print(message)
            print(f"Jeu de données enregistré dans : {target}")
            return target
        except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
            errors.append(f"{url} : {exc}")

    details = "\n".join(f"- {error}" for error in errors)
    raise RuntimeError(
        "Téléchargement automatique impossible. Vérifiez votre connexion Internet, puis "
        "placez manuellement le fichier 'Wholesale customers data.csv' dans le dossier data/.\n"
        "Page officielle : https://archive.ics.uci.edu/dataset/292/wholesale+customers\n"
        f"Détails :\n{details}"
    )


if __name__ == "__main__":
    try:
        download_dataset()
    except Exception as exc:  # Show a readable message to the Windows launcher.
        print(f"\nERREUR DU JEU DE DONNÉES : {exc}", file=sys.stderr)
        raise SystemExit(1)
