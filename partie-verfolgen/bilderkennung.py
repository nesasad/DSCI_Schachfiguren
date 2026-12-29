"""Bilderkennung fuer die Partieverfolgung: Foto -> 64 x 13 Wahrscheinlichkeiten.

Das Verfahren und die meisten Funktionen stammen aus `2_figurenextraktion/b_quader/figurenextraktion_quader.ipynb`:
Brett finden, Figuren mit SAM 2 freistellen, Merkmale mit DINOv2, logistische Regression.
Neu ist nur, dass Wahrscheinlichkeiten statt Klassen ausgegeben werden und das Modell gespeichert wird.
Position, Startstellung und Regeln kommen hier nicht vor. Sie werden erst in `partie.py` verwendet.
"""
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ExifTags, Image
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "2_figurenextraktion" / "a_hough"))
import brett_erkennung as be

QUADER_HOEHE, FIGUR_HOEHE = 2.0, 1.9    # in Feldbreiten
BILD_PX, PADDING, FELD_PX = 224, 127, 128
KONTRAST = 8.0          # Farbabstand (Lab), ab dem sich eine Figur vom Feld abhebt
KREIS = np.linspace(0, 2 * np.pi, 32, endpoint=False)
BRETT = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
FUSS = np.array([[0, 0]] + [[q * np.cos(a), q * np.sin(a)] for q in (.12, .24) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
# Reihenfolge wie in partie.py: leer, weisse Figuren, schwarze Figuren
KLASSEN = ["leer"] + [f"{f}_{a}" for f in ("weiss", "schwarz") for a in ("bauer", "springer", "laeufer", "turm", "dame", "koenig")]

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
TYP = torch.float32 if DEVICE == "cpu" else torch.float16
MITTEL = torch.tensor([.485, .456, .406], device=DEVICE)[:, None, None]
STREU = torch.tensor([.229, .224, .225], device=DEVICE)[:, None, None]


@lru_cache(1)
def netze():
    from transformers import AutoModel, Sam2Model

    def hole(klasse, name):
        try:
            return klasse.from_pretrained(name, local_files_only=True)      # schon geladen: ohne Internet
        except OSError:
            return klasse.from_pretrained(name)

    return (hole(Sam2Model, "facebook/sam2.1-hiera-small").to(DEVICE).eval(),
            hole(AutoModel, "facebook/dinov2-base").to(DEVICE, TYP).eval())


# ---------------------------------------------------------------- aus figurenextraktion_quader.ipynb
def _raster_kandidaten(profil, f, skala=(0.4, 1.15), schritte=76, anzahl=12):
    """Beste Lagen (x0, c) eines Gitters aus 9 gleich weit entfernten Linien.

    profil: Summe der Kantenstaerke entlang einer Achse (1D), Maxima an den Gitterlinien.
    f:      Feldbreite des groben Vierecks in Pixeln. Die wahre Feldbreite c ist
            kleiner, wenn das grobe Viereck den Brettrahmen einschliesst.
    Rueckgabe: bis zu `anzahl` deutlich verschiedene Lagen, beste zuerst.
    """
    k = max(3, (f // 16) | 1)
    p = np.convolve(profil, np.ones(k) / k, mode="same")
    # Einzelne sehr starke Kanten (Rahmen, Tischkante) sollen nicht dominieren
    p = np.minimum(p / (np.percentile(p, 95) + 1e-9), 1.0)
    alle = []
    for c in np.linspace(skala[0] * f, skala[1] * f, schritte):
        x0 = np.arange(0, int(np.floor(len(p) - 1 - 8 * c)) + 1, 2)
        if len(x0) == 0:
            continue
        idx = np.rint(x0[:, None] + c * np.arange(9)[None, :]).astype(int)
        s = p[idx].sum(axis=1)
        alle += [(s[j], float(x0[j]), float(c)) for j in np.argsort(-s)[:40]]
    alle.sort(key=lambda t: -t[0])
    gewaehlt = []
    for _, x0, c in alle:
        neu = all(max(abs(x0 - a), abs(x0 + 8 * c - a - 8 * b)) > 0.2 * f for a, b in gewaehlt)
        if neu:
            gewaehlt.append((x0, c))
        if len(gewaehlt) == anzahl:
            break
    return gewaehlt


def _muster_wert(grau, x0, cx, y0, cy):
    """Wie gut wechseln sich helle und dunkle Felder ab? (hoechstens 1)

    Gemessen wird nahe der vier Feldecken, weil Figuren meist in der Feldmitte
    stehen. Verglichen werden nur Nachbarfelder, darum stoert ungleichmaessiges
    Licht kaum. Es zaehlt der Mittelwert plus die schlechteste Reihe oder
    Spalte: Eine Reihe Brettrahmen im Raster wird so deutlich bestraft.
    """
    u = (np.arange(8)[:, None] + np.array([0.14, 0.86])).ravel()
    ys = np.clip(np.rint(y0 + cy * u).astype(int), 0, grau.shape[0] - 1)
    xs = np.clip(np.rint(x0 + cx * u).astype(int), 0, grau.shape[1] - 1)
    q = grau[np.ix_(ys, xs)].reshape(8, 2, 8, 2).transpose(0, 2, 1, 3).reshape(8, 8, 4)
    hell = np.median(q, axis=2)
    v = np.where(np.indices((8, 8)).sum(axis=0) % 2 == 0, 1.0, -1.0)
    waag = np.clip((hell[:, :-1] - hell[:, 1:]) * v[:, :-1] / 40.0, -1, 1)
    senk = np.clip((hell[:-1] - hell[1:]) * v[:-1] / 40.0, -1, 1)
    werte = []
    for z in (1, -1):                       # Feld oben links hell oder dunkel
        reihen = np.concatenate([z * waag.mean(axis=1), z * senk.mean(axis=0)])
        werte.append(0.5 * reihen.mean() + 0.5 * reihen.min())
    return max(werte)


def _kreuzungen_ausrichten(grau, r, f, min_punkte=16):
    """Korrigiert eine leicht falsche Perspektive ueber die inneren Feldkreuzungen.

    An jeder der 7 x 7 Kreuzungen treffen sich vier Felder. cornerSubPix rueckt
    die erwartete Stelle auf die echte Kreuzung. Von Figuren verdeckte Kreuzungen
    liefern Ausreisser, RANSAC sortiert sie aus.
    Rueckgabe: neue Brettecken im entzerrten Bild, oder None, wenn zu wenige
    Kreuzungen zusammenpassen oder das Muster schlechter wuerde.
    """
    k = np.arange(1, 8)
    soll = np.array([[x, y] for y in k for x in k], dtype=np.float32)
    start = (r + f * soll).reshape(-1, 1, 2).astype(np.float32)
    ende = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    ist = cv2.cornerSubPix(grau, start.copy(), (f // 5, f // 5), (-1, -1), ende)
    h, treffer = cv2.findHomography(soll.reshape(-1, 1, 2), ist, cv2.RANSAC, 0.03 * f)
    if h is None or int(treffer.sum()) < min_punkte:
        return None
    ecken = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32).reshape(-1, 1, 2)
    neu = cv2.perspectiveTransform(ecken, h)
    if np.abs(neu - (r + f * ecken)).max() > 0.6 * f:
        return None                      # zu grosse Aenderung: nicht vertrauenswuerdig
    ziel = (r + f * ecken).astype(np.float32)
    gerade = cv2.warpPerspective(grau, cv2.getPerspectiveTransform(neu, ziel), grau.shape[::-1],
                                 borderMode=cv2.BORDER_REPLICATE)
    besser = _muster_wert(gerade.astype(float), r, f, r, f) >= _muster_wert(
        grau.astype(float), r, f, r, f) - 0.02
    return neu if besser else None


def verfeinere_ecken_korrigiert(img_rgb, ecken, feld=128, rand=2.5):
    """Zweiter Durchgang: bestimmt Lage und Feldgroesse im entzerrten Bild.

    Der Brettrahmen liegt parallel zum Spielfeld. Auch ein Viereck, das den
    Rahmen trifft, liefert darum die richtige Perspektive. Falsch sind dann nur
    Lage und Feldgroesse. Beides wird hier neu gesucht:
    1. Grobes Viereck mit `rand` Feldbreiten Umgebung entzerren.
    2. Pro Achse moegliche Raster ueber die Kantenprofile (Sobel) sammeln.
    3. Das Rasterpaar mit dem besten Hell-Dunkel-Muster waehlen.
    4. Kleine Restfehler mit _beste_lage korrigieren (hoechstens 0.2 Felder).
    5. Raster an den 49 inneren Feldkreuzungen ausrichten (_kreuzungen_ausrichten).
    """
    f = int(feld)

    def entzerre(e, rand_px):
        gross = 8 * f
        r = rand_px
        ziel = np.array([[r, r], [r + gross, r], [r + gross, r + gross], [r, r + gross]],
                        dtype=np.float32)
        m = cv2.getPerspectiveTransform(np.asarray(e, dtype=np.float32), ziel)
        bild = cv2.warpPerspective(img_rgb, m, (gross + 2 * r, gross + 2 * r),
                                   borderMode=cv2.BORDER_REPLICATE)
        grau = cv2.GaussianBlur(cv2.cvtColor(bild, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        gx = np.abs(cv2.Sobel(grau, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(grau, cv2.CV_32F, 0, 1, ksize=3))
        return m, grau, gx[r:r + gross].sum(axis=0), gy[:, r:r + gross].sum(axis=1)

    def zurueck(m, x0, cx, y0, cy):
        neu = np.array([[x0, y0], [x0 + 8 * cx, y0], [x0 + 8 * cx, y0 + 8 * cy],
                        [x0, y0 + 8 * cy]], dtype=np.float32)
        return cv2.perspectiveTransform(neu.reshape(-1, 1, 2),
                                        np.linalg.inv(m)).reshape(4, 2).astype(float)

    m, grau, px, py = entzerre(ecken, int(round(rand * f)))
    grau = cv2.blur(grau, (7, 7)).astype(float)
    _, x0, cx, y0, cy = max((_muster_wert(grau, x, a, y, b), x, a, y, b)
                            for x, a in _raster_kandidaten(px, f)
                            for y, b in _raster_kandidaten(py, f))
    ecken = zurueck(m, x0, cx, y0, cy)

    m, _, px, py = entzerre(ecken, int(0.2 * f))
    x0, cx = be._beste_lage(px, f, skala=(0.97, 1.03))
    y0, cy = be._beste_lage(py, f, skala=(0.97, 1.03))
    ecken = zurueck(m, x0, cx, y0, cy)

    r = int(0.2 * f)
    for _ in range(3):
        m, grau, _, _ = entzerre(ecken, r)
        neu = _kreuzungen_ausrichten(grau, r, f)
        if neu is None:
            break
        ecken = cv2.perspectiveTransform(neu, np.linalg.inv(m)).reshape(4, 2).astype(float)
    return ecken


def finde_brett_korrigiert(img_rgb, feld=FELD_PX):
    """Schritt 1-5 wie bisher, aber mit der berichtigten Feinkorrektur."""
    _, info = be.finde_brett(img_rgb, feld=feld, verfeinern=False)
    ecken = verfeinere_ecken_korrigiert(img_rgb, info["ecken"], feld)
    ziel = np.array([[0, 0], [8 * feld, 0], [8 * feld, 8 * feld], [0, 8 * feld]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(ecken.astype(np.float32), ziel)
    warp = cv2.warpPerspective(img_rgb, m, (8 * feld, 8 * feld))
    return warp, {**info, "ecken": ecken, "ecken_klein": ecken * info["skalierung"]}


def brennweite(pfad):
    be._registriere_heif()
    wert = Image.open(pfad).getexif().get_ifd(ExifTags.IFD.Exif).get(41989)   # Brennweite Kleinbild
    return float(wert) if wert else None


def kameraposition(form, ecken, mm):
    """Rueckgabe: Projektion (x, y, Hoehe) -> Pixel, Kamera (x, y, Hoehe), groesster Fehler an den Ecken in Pixeln."""
    h, w = form[:2]
    f = mm / 43.27 * np.hypot(h, w)                             # 43.27 mm = Diagonale des Kleinbilds
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    brett3d = np.c_[BRETT, np.zeros(4)].astype(float)
    ok, rot, t = cv2.solvePnP(brett3d, np.asarray(ecken, float), K, None, flags=cv2.SOLVEPNP_IPPE)
    assert ok, "solvePnP ohne Loesung"
    R, t = cv2.Rodrigues(rot)[0], t.ravel()

    def projiziere(punkte):
        p = (np.asarray(punkte, float) * [1, 1, -1]) @ R.T + t      # -1: Hoehe zeigt zur Kamera
        p = p @ K.T
        return p[..., :2] / p[..., 2:]

    return projiziere, (-R.T @ t) * [1, 1, -1], np.abs(projiziere(brett3d) - ecken).max()


def quader(d, r, c):
    """Acht Eckpunkte im Originalfoto: zuerst die Grundflaeche, dann die Oberkante. r, c: Reihe und Spalte im Bild."""
    feld = np.array([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], float)
    unten = cv2.perspectiveTransform(feld[None], d["H"])[0]
    oben = d["P"](np.c_[feld, np.full(4, QUADER_HOEHE)])
    return np.concatenate([unten, oben])


def saeule(d, r, c, unten, oben, hoehe):
    # Raum ueber dem Feld, in dem eine Figur steht, als Punkte im Originalfoto
    ringe = [np.c_[c + .5 + q * np.cos(KREIS), r + .5 + q * np.sin(KREIS), np.full(32, z)] for z, q in ((0, unten), (hoehe, oben))]
    return d["P"](np.concatenate(ringe))


def analysiere(pfad, ecken=None, mm=None):
    """Brett und Kamera bestimmen. Bei fester Kamera `ecken` und `mm` vom ersten Bild weiterverwenden.
    Videobilder haben keine Brennweite in den Bilddaten: dann `mm` angeben (Kleinbild), sonst wird sie geschaetzt."""
    ist_bild = isinstance(pfad, np.ndarray)             # Videobild (RGB) statt Datei
    img = pfad if ist_bild else be.lade_bild(pfad)
    if ecken is None:
        ecken = finde_brett_korrigiert(img)[1]["ecken"]
    mm = mm or (None if ist_bild else brennweite(pfad))
    if mm is None:
        mm = min(np.arange(18, 81, 1.0), key=lambda m: kameraposition(img.shape, ecken, m)[2])
    H = cv2.getPerspectiveTransform(BRETT, np.asarray(ecken, np.float32))
    return dict(img=img, ecken=ecken, mm=mm, H=H, P=kameraposition(img.shape, ecken, mm)[0])


def ohne_feld(b, k, am_fuss, ecken, lab):
    """Von steil oben schlaegt SAM 2 oft das ganze Feld samt Figur vor. Gibt es darin einen kleineren Vorschlag, der sich
    farblich vom Rest des Feldes abhebt, ist er die Figur. Auf leeren Feldern hebt sich nichts ab, das Feld bleibt."""
    if b[k][ecken[:, 1], ecken[:, 0]].sum() < 2:
        return k                                                # die Feldecken gehoeren nicht zur Maske: schon freigestellt
    bestes, wahl = KONTRAST, k
    for j in range(len(b)):
        innen, rest = b[j] & b[k], b[k] & ~b[j]
        if j == k or not am_fuss[j] or b[j][ecken[:, 1], ecken[:, 0]].sum() > 0 or innen.sum() < .08 * b[k].sum() or rest.sum() < 20:
            continue
        kontrast = float(np.linalg.norm(np.median(lab[innen], 0) - np.median(lab[rest], 0)))
        if kontrast > bestes:
            bestes, wahl = kontrast, j
    return wahl


@torch.no_grad()
def stelle_frei(d):
    # Fuer alle 64 Felder eines Fotos: Maske (256 x 256, ueber 0 = Figur), gefunden ja/nein, Umrechnung Foto -> Maske
    ecken = np.concatenate([quader(d, r, c) for r in (0, 7) for c in (0, 7)])
    h, w = d["img"].shape[:2]
    lo = np.maximum(np.floor(ecken.min(0)) - 20, 0).astype(int)
    hi = np.minimum(np.ceil(ecken.max(0)) + 20, [w, h]).astype(int)
    brett_bild = cv2.resize(d["img"][lo[1]:hi[1], lo[0]:hi[0]], (1024, 1024), interpolation=cv2.INTER_AREA)
    f = 1024 / (hi - lo)

    def punkte(z, xy=np.zeros((1, 2))):
        return np.stack([(d["P"](np.c_[c + .5 + xy[:, 0], r + .5 + xy[:, 1], np.full(len(xy), z)]) - lo) * f for r in range(8) for c in range(8)])

    t = torch.tensor(brett_bild).to(DEVICE).permute(2, 0, 1)[None].float() / 255
    start = torch.tensor(np.concatenate([punkte(.1), punkte(.4)], 1), dtype=torch.float32, device=DEVICE)[None]
    aus = netze()[0](pixel_values=(t - MITTEL) / STREU, input_points=start,
              input_labels=torch.ones(1, 64, 2, dtype=torch.int32, device=DEVICE), multimask_output=True)
    m = aus.pred_masks[0].float().cpu().numpy()                             # 64 Felder, 3 Vorschlaege
    fuss = np.rint(punkte(.05, FUSS) / 4).astype(int).clip(0, 255)
    # Punkte in den vier Feldecken: Dort steht keine Figur
    ecken_ = np.rint(punkte(0, np.array([[x, y] for x in (-.4, .4) for y in (-.4, .4)])) / 4).astype(int).clip(0, 255)
    lab = cv2.cvtColor(cv2.resize(brett_bild, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    masken, gefunden = [], []
    for i in range(64):
        raum = np.zeros((256, 256), np.uint8)
        umriss = (saeule(d, i // 8, i % 8, .55, .50, 2.0) - lo) * f / 4
        cv2.fillConvexPoly(raum, cv2.convexHull(np.rint(umriss).astype(np.int32)), 1)
        b = m[i] > 0
        flaeche_ = b.sum((1, 2))
        drin = (b & (raum > 0)).sum((1, 2)) / np.maximum(flaeche_, 1)
        am_fuss = b[:, fuss[i, :, 1], fuss[i, :, 0]].mean(1) > .7
        passt = am_fuss & (drin > .88)
        k = np.where(passt, flaeche_, -1).argmax() if passt.any() else np.where(am_fuss, drin, -1).argmax()
        k = ohne_feld(b, k, am_fuss, ecken_[i], lab)
        masken.append(m[i, k]); gefunden.append(am_fuss.any())
    return dict(m=np.stack(masken).astype(np.float16), gefunden=np.array(gefunden), lo=lo, f=f / 4)


def figurbild(d, v, r, c):
    # Aufrechtes Bild. Kanaele: RGB, Raum der Figur, freigestellte Figur
    u = saeule(d, r, c, .50, .42, FIGUR_HOEHE)
    a = d["P"]([c + .5, r + .5, FIGUR_HOEHE]) - d["P"]([c + .5, r + .5, 0])
    a /= np.linalg.norm(a)
    dreh = np.array([[-a[1], a[0]], [-a[0], -a[1]]])                      # Kopf nach oben
    g = u @ dreh.T
    lo, hi = g.min(0), g.max(0)
    s = .94 * BILD_PX / (hi - lo).max()                                   # der ganze Raum passt ins Bild
    A = np.c_[s * dreh, BILD_PX / 2 - s * (lo + hi) / 2]
    k = max(1, int(np.ceil(1 / s)))                                       # zuerst gross, dann sauber verkleinern
    bild = cv2.warpAffine(d["img"], k * A, (k * BILD_PX, k * BILD_PX), borderValue=(PADDING,) * 3)
    raum = np.zeros((BILD_PX, BILD_PX), np.uint8)
    cv2.fillConvexPoly(raum, cv2.convexHull(np.rint(u @ A[:, :2].T + A[:, 2]).astype(np.int32)), 255)
    raum = cv2.dilate(raum, np.ones((13, 13), np.uint8))                  # etwas Platz fuer schief stehende Figuren
    B = np.c_[A[:, :2] @ np.diag(1 / v["f"]), A[:, :2] @ (v["lo"] + .5 / v["f"] - .5) + A[:, 2]]
    m = cv2.warpAffine(v["m"][8 * r + c].astype(np.float32), B, (BILD_PX, BILD_PX), borderValue=-10)
    figur = np.where((m > 0) & (raum > 0), 255, 0).astype(np.uint8) if v["gefunden"][8 * r + c] else raum
    return np.dstack([cv2.resize(bild, (BILD_PX, BILD_PX), interpolation=cv2.INTER_AREA), raum, figur])


@torch.no_grad()
def merkmale(X, kanal=4):
    e = []
    for i in range(0, len(X), 64):
        t = torch.tensor(X[i:i + 64]).to(DEVICE).permute(0, 3, 1, 2).float() / 255
        m = t[:, kanal:kanal + 1]
        b = torch.where(m > .5, t[:, :3], PADDING / 255)
        h = netze()[1](((b - MITTEL) / STREU).to(TYP)).last_hidden_state.float()
        w = F.avg_pool2d(m, 14).flatten(1)[..., None]                     # Mittel nur ueber die Maske
        e.append(torch.cat([F.normalize(h[:, 0], dim=1), F.normalize((h[:, 1:] * w).sum(1) / w.sum(1), dim=1)], 1).cpu().numpy())
    return np.concatenate(e)


def lerne(E, y):
    return LogisticRegression(C=100, max_iter=300, class_weight="balanced").fit(E, y)


# ---------------------------------------------------------------- neu
def oben_links_hell(d):
    """Ist das Feld oben links im Bild hell? Gemessen an den Feldecken, die Figuren selten verdecken."""
    M = cv2.getPerspectiveTransform(np.asarray(d["ecken"], np.float32), BRETT * 40)
    g = cv2.cvtColor(cv2.warpPerspective(d["img"], M, (320, 320), flags=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(float)
    u = (np.arange(8)[:, None] * 40 + np.array([6, 34])).ravel()
    hell = np.median(g[np.ix_(u, u)].reshape(8, 2, 8, 2).transpose(0, 2, 1, 3).reshape(8, 8, 4), 2)
    gerade = np.indices((8, 8)).sum(0) % 2 == 0
    return bool(np.median(hell[gerade]) > np.median(hell[~gerade]))


def lies_foto(pfad, ecken=None, mm=None):
    """Rueckgabe: Merkmale der 64 Felder (Reihe fuer Reihe von oben links) und die Brettdaten."""
    d = analysiere(pfad, ecken, mm)
    v = stelle_frei(d)
    return merkmale(np.stack([figurbild(d, v, r, c) for r in range(8) for c in range(8)])), d


def wahrscheinlichkeiten(modell, E):
    """(..., Merkmale) -> (..., 13) in der Reihenfolge von KLASSEN."""
    p = modell.predict_proba(E.reshape(-1, E.shape[-1]))
    aus = np.zeros((len(p), 13))
    aus[:, [KLASSEN.index(k) for k in modell.classes_]] = p
    return aus.reshape(*E.shape[:-1], 13)


def bild_id(foto, r, c):
    """Kennung wie in annotationen.csv."""
    return hashlib.sha1(f"{foto}|{r}|{c}".encode()).hexdigest()[:10]


BILDTYPEN = {".heic", ".heif", ".jpg", ".jpeg", ".png"}


def stellungen(ordner):
    """Name -> Fotos dieser Stellung, in Reihenfolge der Namen. Ein Unterordner enthaelt mehrere Fotos derselben Stellung."""
    s = {}
    for p in sorted(Path(ordner).iterdir()):
        if p.is_dir():
            s[p.name] = sorted(q for q in p.iterdir() if q.suffix.lower() in BILDTYPEN)
        elif p.suffix.lower() in BILDTYPEN:
            s[p.stem] = [p]
    return {k: v for k, v in s.items() if v}


def lies_stellung(modell, fotos):
    """Rueckgabe: Wahrscheinlichkeiten (Bilder, 64, 13) und ob das Feld oben links hell ist."""
    gelesen = [lies_foto(f) for f in fotos]
    return wahrscheinlichkeiten(modell, np.stack([e for e, _ in gelesen])), oben_links_hell(gelesen[0][1])


def videobild(img, rng):
    """Macht aus einem Foto ein Bild in Videoqualitaet: hoechstens 1080 Pixel hoch, Rauschen, andere Helligkeit, JPEG."""
    f = rng.uniform(850, 1080) / img.shape[0]
    k = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    k = k * rng.uniform(.85, 1.15) + rng.normal(0, rng.uniform(1, 5), k.shape)
    return cv2.imdecode(cv2.imencode(".jpg", k.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_COLOR), f


def lies_als_video(pfad, rng):
    """Merkmale eines Fotos in Videoqualitaet, mit den Brettecken aus dem scharfen Foto und fester Brennweite wie live."""
    d = analysiere(pfad)
    klein, f = videobild(d["img"], rng)
    return lies_foto(klein, d["ecken"] * f, 26.0)[0]
