"""Erstellt schachfiguren_cnn.zip fuer Kaggle: train/<klasse>/*.png und val/<klasse>/*.png.

Bilder: freigestellte Figuren aus 3_labeling/b_clip (Zwischenspeicher von b_alle_figuren_labeln.ipynb).
Labels: labels_final.csv, von Hand geprueft.
Aufteilung nach Stellung: Alle Fotos einer Stellung liegen im selben Teil. Die 4 Parkettfotos sind im Training.
Die Testfotos werden spaeter neu aufgenommen und sind hier nicht enthalten.
"""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
REPO = HIER.parents[1]
sys.path.insert(0, str(REPO / "3_labeling" / "b_clip"))
import clip_verfahren as cv
from clip_verfahren import bk

PX = 128
# Fotonummern der drei Stellungen fuer die Validierung (Springer g8-f6, Bauer b7-b5, Bauer e7-f6)
VALIDIERUNG = [*range(5192, 5196), *range(5206, 5211), *range(5223, 5228)]

fotos = [p.stem for p in sorted((REPO / "1_bilderhebung" / "schachbretter").iterdir()) if p.suffix.lower() == ".heic"]
ort = [(n, r, c) for n in fotos for r in range(8) for c in range(8)]
labels = pd.read_csv(REPO / "3_labeling" / "b_clip" / "labels_final.csv", dtype=str)
X = np.load(REPO / "3_labeling" / "b_clip" / "speicher_alle" / "bilder.npy", mmap_mode="r")
assert len(X) == len(labels) == len(ort)
assert labels["bild_id"].tolist() == [bk.bild_id(*o) for o in ort], "Bilder und Labels passen nicht zusammen"
assert set(labels["label"]) == set(cv.KLASSEN)

tabelle = pd.DataFrame(ort, columns=["foto", "zeile", "spalte"])
tabelle["datei"] = [f"{n.replace(' ', '_')}_r{r}c{c}.png" for n, r, c in ort]
tabelle["label"] = labels["label"]
tabelle["teil"] = ["val" if int(n[4:8]) in VALIDIERUNG else "train" for n in tabelle["foto"]]


def png(i):
    # Figur eng ausgeschnitten, Rest grau, dunkle Stellen aufgehellt (wie beim Labeling)
    ok, daten = cv2.imencode(".png", cv.farbe(np.array(X[i]), PX)[..., ::-1])
    assert ok
    return daten.tobytes()


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool, zipfile.ZipFile(HIER / "schachfiguren_cnn.zip", "w", zipfile.ZIP_STORED) as z:
        for t, daten in zip(tabelle.itertuples(), pool.map(png, range(len(X)))):
            z.writestr(f"{t.teil}/{t.label}/{t.datei}", daten)
        z.writestr("labels.csv", tabelle.to_csv(index=False))
    print(pd.crosstab(tabelle["label"], tabelle["teil"]).loc[cv.KLASSEN])
    print(tabelle.groupby("teil")["foto"].nunique().to_dict(), "Fotos")
