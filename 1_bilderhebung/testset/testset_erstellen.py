"""Testset: Fotos -> ausgeschnittene Felder und Labels. Das CNN wird hier nicht verwendet.

Die Felder entstehen mit demselben Verfahren wie die Trainingsbilder (b_alle_figuren_labeln.ipynb, daten_vorbereiten.py).
Labels: aus der aufgebauten Stellung (FEN), am Foto kontrolliert.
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

STELLUNGEN = {
    "V7": "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1",
    "V8": "8/5pk1/3q2p1/1p5b/3Q4/6P1/5PKP/8",
    "V15": "2r2rk1/pb2bppp/1pn1pn2/q5B1/3P4/P1NB1N2/1P2QPPP/2RR2K1",
    "V16": "3rkb1r/p2nqppp/5n2/1B2p1B1/4P3/1Q6/PPP2PPP/2KR3R",
    "V36": "2kr4/ppp2ppp/1q6/4p3/1b2P1b1/4QN2/P2R1PPP/4KB1R",
    "V37": "b2r3r/R4p1p/p4np1/1p1q4/kP6/P1Q2PPB/2P4P/1K6",
    "V38": "8/pp3q2/2b4k/P3p3/2P1R3/3K1N2/5Q2/1r6",
    "V41": "4r2k/1b4pp/4B3/1p1n1pQ1/1P1Pp3/2q1P3/r2N2PP/1R3R1K",
    "V42": "8/2k2p2/1p2b3/p3q2p/4N3/P4K2/1P1Q2P1/8",
    "V43": "8/p4b2/1pk2p2/4p3/2P1P1q1/1P1B4/P1K5/4Q3",
}
# Foto: (Stellung, Schachfeld oben links im Foto, Untergrund)
FOTOS = {
    "IMG_5737": ("V7", "a1", "dunkel"),
    "IMG_5738": ("V8", "a8", "Parkett"),
    "IMG_5745": ("V15", "a1", "Marmor"),
    "IMG_5759": ("V16", "a8", "Parkett"),
    "IMG_5760": ("V36", "a8", "dunkel"),
    "IMG_5761": ("V37", "h1", "dunkel"),
    "IMG_5762": ("V41", "h1", "Marmor"),
    "IMG_5763": ("V42", "h1", "Marmor"),
    "IMG_5767": ("V43", "a1", "dunkel"),
    "IMG_5769": ("V38", "a8", "Parkett"),
}
# Brettsuche gescheitert: Ecken des Spielfelds von Hand (oben links, oben rechts, unten rechts, unten links), Foto auf 806 Pixel verkleinert
ECKEN = {
    "IMG_5737": [(145, 208), (513, 238), (502, 604), (122, 598)],
    "IMG_5759": [(127, 280), (437, 237), (465, 597), (107, 597)],
    "IMG_5760": [(157, 215), (500, 255), (494, 598), (136, 603)],
    "IMG_5761": [(155, 142), (472, 144), (496, 465), (120, 457)],
    "IMG_5767": [(147, 110), (502, 103), (501, 481), (128, 470)],
}
ART = {"p": "bauer", "n": "springer", "b": "laeufer", "r": "turm", "q": "dame", "k": "koenig"}


def feldname(oben_links, r, c):
    return {"a8": "abcdefgh"[c] + str(8 - r), "h1": "hgfedcba"[c] + str(r + 1), "h8": "hgfedcba"[r] + str(8 - c), "a1": "abcdefgh"[r] + str(c + 1)}[oben_links]


def labels():
    zeilen = []
    for foto, (stellung, ol, grund) in FOTOS.items():
        brett = {}
        for i, reihe in enumerate(STELLUNGEN[stellung].split("/")):
            s = "".join("." * int(z) if z.isdigit() else z for z in reihe)
            assert len(s) == 8, stellung
            brett.update({"abcdefgh"[j] + str(8 - i): z for j, z in enumerate(s)})
        for r in range(8):
            for c in range(8):
                z = brett[feldname(ol, r, c)]
                zeilen.append({"foto": foto, "stellung": stellung, "untergrund": grund,
                               "ecken_von_hand": foto in ECKEN, "zeile": r, "spalte": c, "feld": feldname(ol, r, c),
                               "label": "leer" if z == "." else ("weiss_" if z.isupper() else "schwarz_") + ART[z.lower()]})
    return pd.DataFrame(zeilen)


def ecken_von_hand(img, grob):
    """Grobe Ecken an den 49 inneren Feldkreuzungen ausrichten, wie im letzten Schritt von verfeinere_ecken_korrigiert."""
    e, f, r = np.array(grob, float) * max(img.shape[:2]) / 806, 128, 25
    grau = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    ziel = np.array([[r, r], [r + 8 * f, r], [r + 8 * f, r + 8 * f], [r, r + 8 * f]], np.float32)
    for _ in range(5):
        m = cv2.getPerspectiveTransform(e.astype(np.float32), ziel)
        neu = bk._kreuzungen_ausrichten(cv2.warpPerspective(grau, m, (8 * f + 2 * r,) * 2, borderMode=cv2.BORDER_REPLICATE), r, f)
        if neu is None:
            break
        e = cv2.perspectiveTransform(neu, np.linalg.inv(m)).reshape(4, 2).astype(float)
    return e


def lies(foto):
    pfad = HIER / "fotos" / f"{foto}.HEIC"
    if foto not in ECKEN:
        return bk.analysiere(pfad)
    return bk.analysiere(pfad, ecken_von_hand(bk.be.lade_bild(pfad), ECKEN[foto]))


def schneide_aus():
    X, bretter = [], {}
    with ThreadPoolExecutor(4) as pool:
        for foto, d in zip(FOTOS, pool.map(lies, FOTOS)):
            v, _ = cv.trenne_nachbarn(bk.stelle_frei(d))
            X += list(pool.map(lambda i: bk.figurbild(d, v, i // 8, i % 8), range(64)))
            bretter[foto] = d
    return np.stack(X), bretter


if __name__ == "__main__":
    t = labels()
    X, _ = schneide_aus()
    t["datei"] = [f"{z.foto}_r{z.zeile}c{z.spalte}.png" for z in t.itertuples()]
    with zipfile.ZipFile(REPO / "4_training" / "a_cnn" / "schachfiguren_test.zip", "w", zipfile.ZIP_STORED) as z:
        for zeile, x in zip(t.itertuples(), X):
            z.writestr(f"test/{zeile.label}/{zeile.datei}", cv2.imencode(".png", cv.farbe(x, 128)[..., ::-1])[1].tobytes())
    t.to_csv(HIER / "labels_test.csv", index=False)
    print(t["foto"].nunique(), "Fotos,", (t["label"] != "leer").sum(), "Figuren")
