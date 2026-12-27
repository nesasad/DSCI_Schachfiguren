"""
Schachbrett-Erkennung ohne HSV-Schwellwerte: Canny-Kanten + Hough-Transformation.

Idee in sechs Schritten
1. Kanten finden (Canny) auf dem Graustufenbild. Das Schachbrett besteht aus
   vielen geraden Kanten, unabhaengig davon, ob es schwarz-weiss oder
   braun-beige ist. Farbe und absolute Helligkeit spielen keine Rolle.
2. Gerade Linien finden (Hough-Transformation): Jede Linie wird durch Abstand
   rho und Winkel theta beschrieben. Viele Kantenpixel auf derselben Linie
   ergeben viele "Stimmen" fuer genau dieses (rho, theta).
3. Linien in zwei Richtungsgruppen teilen (k-means auf dem doppelten Winkel).
   Das sind die beiden Linienscharen des Gitters. Sie muessen nicht
   senkrecht stehen: bei schraeg fotografierten Brettern laufen sie in
   perspektivischer Verzerrung.
4. Doppelte Linien zusammenfassen, dann pro Gruppe die zwei Aussenlinien des
   Spielfelds waehlen: das Paar, zwischen dem sich 7 weitere Linien etwa
   gleichmaessig verteilen (8 Felder). Ein Rahmen um das Brett passt dazu
   nicht, weil dazwischen keine 7 regelmaessigen Linien liegen.
5. Die vier Schnittpunkte der Aussenlinien sind die Brettecken. Eine
   Perspektiv-Transformation (Homographie) entzerrt das Brett zu einem Quadrat.
6. Das Quadrat wird in 8 x 8 gleich grosse Felder geschnitten.

Verwendung (Kaggle/Colab)
    import brett_erkennung as be
    img = be.lade_bild(".../Schachbrett_1.HEIC")
    warp, info = be.finde_brett(img)
    be.zeige_erkennung(img, info, warp)
    felder = be.felder_zerlegen(warp)      # felder[zeile][spalte], Zeile 0 = oben im Bild

    # Nur wenn die Fotos die klassische Ausgangsstellung zeigen (optional):
    warp = be.orientiere_startaufstellung(warp)           # Weiss unten, a1 links unten
    felder = be.felder_zerlegen(warp)
    beschriftet = be.beschrifte_startaufstellung(felder)  # [(feld, label), ...]
"""
import numpy as np
import cv2


# --------------------------------------------------------------------------
# Einlesen
# --------------------------------------------------------------------------
def _registriere_heif():
    """Macht PIL HEIC-faehig; installiert pillow-heif, falls es fehlt."""
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        import subprocess
        import sys
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow-heif"])
            from pillow_heif import register_heif_opener
        except Exception as e:
            raise RuntimeError(
                "HEIC-Fotos brauchen pillow-heif. Automatische Installation "
                "fehlgeschlagen (Kaggle: Settings -> Internet on). "
                "Alternative: Fotos vorher in JPG umwandeln.") from e
    register_heif_opener()


def lade_bild(pfad):
    """Liest JPG/PNG/HEIC als RGB-Array und korrigiert die EXIF-Drehung.

    HEIC braucht das Paket pillow-heif. Es wird bei Bedarf automatisch
    installiert (auf Kaggle muss dafuer 'Internet' im Notebook aktiv sein).
    """
    from PIL import Image, ImageOps
    if str(pfad).lower().endswith((".heic", ".heif")):
        _registriere_heif()
    bild = ImageOps.exif_transpose(Image.open(pfad)).convert("RGB")
    return np.array(bild)


# --------------------------------------------------------------------------
# Schritte 1-2: Kanten und Hough-Linien
# --------------------------------------------------------------------------
def _verkleinern(img, max_seite=1400):
    h, w = img.shape[:2]
    s = min(1.0, max_seite / max(h, w))
    klein = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                       interpolation=cv2.INTER_AREA)
    return klein, s


def kanten_bild(img_rgb, canny_unten=50, canny_oben=150):
    """Graustufen -> Kontrast angleichen (CLAHE) -> glaetten -> Canny."""
    grau = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    grau = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grau)
    grau = cv2.GaussianBlur(grau, (5, 5), 0)
    return cv2.Canny(grau, canny_unten, canny_oben)


def hough_linien(kanten, min_stimmen):
    """Gibt ein Array (n, 2) mit (rho, theta) zurueck."""
    linien = cv2.HoughLines(kanten, 1, np.pi / 180, int(min_stimmen))
    if linien is None:
        return np.empty((0, 2))
    return linien[:, 0, :].astype(float)


# --------------------------------------------------------------------------
# Schritt 3: Richtungsgruppen
# --------------------------------------------------------------------------
def _gruppiere_nach_richtung(linien):
    """Teilt Linien per k-means in zwei Richtungsgruppen.

    Winkel sind zyklisch (theta und theta+pi sind dieselbe Richtung), darum
    wird mit (cos 2theta, sin 2theta) geclustert.
    """
    theta = linien[:, 1]
    merkmal = np.column_stack([np.cos(2 * theta), np.sin(2 * theta)]).astype(np.float32)
    kriterium = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    _, labels, zentren = cv2.kmeans(merkmal, 2, None, kriterium, 10,
                                    cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    phi = 0.5 * np.arctan2(zentren[:, 1], zentren[:, 0])   # Richtung je Gruppe
    diff = abs(phi[0] - phi[1])
    diff = min(diff, np.pi - diff)
    if diff < np.deg2rad(30):
        raise ValueError("Nur eine Linienrichtung gefunden: Brett nicht erkennbar "
                         "(Canny-Schwellen oder min_stimmen anpassen).")
    return [linien[labels == k] for k in (0, 1)]


def _normiere(gruppe):
    """Bringt alle Linien einer Gruppe auf dieselbe Normalenrichtung.

    (rho, theta) und (-rho, theta - pi) sind dieselbe Linie. Nach der
    Normierung kann man rho direkt sortieren und vergleichen.
    """
    th = gruppe[:, 1]
    phi = 0.5 * np.arctan2(np.sin(2 * th).mean(), np.cos(2 * th).mean())
    rho = gruppe[:, 0].copy()
    th = th.copy()
    umdrehen = np.cos(th - phi) < 0
    rho[umdrehen] *= -1
    th[umdrehen] -= np.pi
    return np.column_stack([rho, th])


# --------------------------------------------------------------------------
# Schritt 4: Linien zusammenfassen, Aussenlinien waehlen
# --------------------------------------------------------------------------
def _verschmelze(gruppe, toleranz):
    """Fasst Linien mit fast gleichem rho zusammen (Mittelwert)."""
    g = gruppe[np.argsort(gruppe[:, 0])]
    ergebnis, aktuell = [], [g[0]]
    for z in g[1:]:
        if z[0] - aktuell[-1][0] < toleranz:
            aktuell.append(z)
        else:
            ergebnis.append(np.mean(aktuell, axis=0))
            aktuell = [z]
    ergebnis.append(np.mean(aktuell, axis=0))
    return np.array(ergebnis)


def _positionen_entlang(g, quer):
    """Position der Linien einer Gruppe entlang einer Querlinie der anderen Gruppe.

    Die Linien einer Gruppe laufen im Foto auf einen Fluchtpunkt zu. Ihre
    Schnittpunkte mit einer Querlinie sind eine projektive Koordinate: gleich
    breite Felder erscheinen dort perspektivisch verzerrt, aber nach einem
    festen Gesetz (siehe _aussenlinien). Der rho-Wert allein hat diese
    Eigenschaft nicht.
    """
    punkte = np.array([_schnitt(l, quer) for l in g])
    richtung = np.array([-np.sin(quer[1]), np.cos(quer[1])])
    return punkte @ richtung


def _aussenlinien(g, s, min_zelle, tol=0.25, min_treffer=5,
                  gammas=np.linspace(-0.07, 0.07, 15)):
    """Waehlt das Linienpaar, zwischen dem sich 7 Linien perspektivisch regelmaessig verteilen.

    g: Linien (rho, theta) einer Gruppe.
    s: Position jeder Linie entlang einer Querlinie (siehe _positionen_entlang).
    Gleich breite Felder erscheinen im Foto bei der Position
        s(k) = s0 + (s8 - s0) * k (1 + 8 gamma) / (8 (1 + gamma k)),  k = 0..8.
    gamma = 0 heisst: keine Perspektive. gamma > 0: die Felder werden zum Ende
    hin schmaler (typisch bei schraegen Fotos). Fuer jedes Paar (s0, s8) wird
    gamma ausprobiert, und das Paar mit den kleinsten Abweichungen gewinnt.
    tol: erlaubte Abweichung einer Linie von ihrer Sollposition (in lokalen Feldbreiten).
    min_treffer: wie viele der 7 inneren Linien mindestens gefunden sein muessen
                 (Figuren verdecken Linien teilweise).
    """
    order = np.argsort(s)
    g, s = g[order], np.asarray(s, dtype=float)[order]
    k = np.arange(9)
    gesamt = s[-1] - s[0] + 1e-9
    bester, beste_punkte = None, -np.inf
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            spanne = s[j] - s[i]
            if spanne / 8.0 < min_zelle:
                continue
            for gam in gammas:
                u = k * (1 + 8 * gam) / (8 * (1 + gam * k))
                pos = s[i] + spanne * u
                breite = np.diff(pos)
                lokal = np.minimum(breite[:-1], breite[1:])        # k = 1..7
                abstand = np.abs(pos[1:8, None] - s[None, :]).min(axis=1)
                rel = abstand / lokal
                if int((rel < tol).sum()) < min_treffer:
                    continue
                # Kosten = Abweichungen in Feldbreiten (je Linie auf tol gedeckelt,
                # fehlende Linien kosten also tol). Ein Rahmen um das Brett
                # erreicht auch Treffer, aber mit systematischer Abweichung.
                kosten = np.minimum(rel, tol).sum() + 2 * abs(gam)
                punkte = -kosten + 0.05 * spanne / gesamt
                if punkte > beste_punkte:
                    bester, beste_punkte = (g[i], g[j]), punkte
    if bester is None:
        raise ValueError("Keine regelmaessigen 8 Felder gefunden (%d Linien in der Gruppe)." % len(g))
    return bester


# --------------------------------------------------------------------------
# Schritt 5: Ecken und Entzerrung
# --------------------------------------------------------------------------
def _schnitt(l1, l2):
    """Schnittpunkt zweier Linien in (rho, theta)-Form."""
    a = np.array([[np.cos(l1[1]), np.sin(l1[1])],
                  [np.cos(l2[1]), np.sin(l2[1])]])
    b = np.array([l1[0], l2[0]])
    return np.linalg.solve(a, b)


def _ordne_ecken(p):
    """Sortiert 4 Punkte als oben-links, oben-rechts, unten-rechts, unten-links."""
    p = np.asarray(p, dtype=float)
    summe = p.sum(axis=1)
    diff = p[:, 1] - p[:, 0]
    return np.array([p[np.argmin(summe)], p[np.argmin(diff)],
                     p[np.argmax(summe)], p[np.argmax(diff)]])


def _beste_lage(profil, f, skala=(0.92, 1.08), schritte=17):
    """Sucht Start und Feldbreite eines Gitters aus 9 gleich weit entfernten Linien.

    profil: Summe der Kantenstaerke entlang einer Achse (1D). An den Gitterlinien
            liegen Maxima. Gesucht wird (x0, c) so, dass die Summe des Profils an
            den 9 Stellen x0 + k*c (k = 0..8) maximal ist.
    f:      erwartete Feldbreite in Pixeln, c wird um +-8 % davon variiert.
    Weil ein Fenster mit 9 Linien alle 7 inneren Brettlinien enthalten muss,
    wird ein um ein Feld verrutschtes Gitter schlechter bewertet.
    """
    k = max(3, (f // 16) | 1)
    p = np.convolve(profil, np.ones(k) / k, mode="same")
    n = len(p)
    bestes = (-np.inf, 0.0, float(f))
    for c in np.linspace(skala[0] * f, skala[1] * f, schritte):
        offs = c * np.arange(9)
        x0 = np.arange(0, int(np.floor(n - 1 - offs[-1])) + 1)
        if len(x0) == 0:
            continue
        idx = np.rint(x0[:, None] + offs[None, :]).astype(int)
        s = p[idx].sum(axis=1)
        j = int(np.argmax(s))
        if s[j] > bestes[0]:
            bestes = (s[j], float(x0[j]), float(c))
    return bestes[1], bestes[2]


def verfeinere_ecken(img_rgb, ecken, feld=128, rand=1.0, durchgaenge=2):
    """Zweiter Durchgang: korrigiert die Brettecken im entzerrten Bild.

    Das grobe Viereck wird mit einem Rand von `rand` Feldbreiten entzerrt. Dort
    sind die Felder gleich gross, und die Gitterlage laesst sich ueber die
    Kantenprofile (Sobel, Summe entlang jeder Achse) bestimmen. Die neuen Ecken
    werden mit der inversen Homographie ins Originalbild zurueckgerechnet.
    """
    f = int(feld)
    r = int(round(rand * f))
    gross = 8 * f
    leinwand = gross + 2 * r
    ziel = np.array([[r, r], [r + gross, r], [r + gross, r + gross], [r, r + gross]],
                    dtype=np.float32)
    ecken = np.asarray(ecken, dtype=float)
    for _ in range(durchgaenge):
        m = cv2.getPerspectiveTransform(ecken.astype(np.float32), ziel)
        bild = cv2.warpPerspective(img_rgb, m, (leinwand, leinwand),
                                   borderMode=cv2.BORDER_REPLICATE)
        grau = cv2.GaussianBlur(cv2.cvtColor(bild, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        gx = np.abs(cv2.Sobel(grau, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(grau, cv2.CV_32F, 0, 1, ksize=3))
        # senkrechte Linien liegen im Profil von gx (Summe ueber die Zeilen des Bretts)
        x0, cx = _beste_lage(gx[r:r + gross, :].sum(axis=0), f)
        y0, cy = _beste_lage(gy[:, r:r + gross].sum(axis=1), f)
        neu = np.array([[x0, y0], [x0 + 8 * cx, y0],
                        [x0 + 8 * cx, y0 + 8 * cy], [x0, y0 + 8 * cy]], dtype=np.float32)
        zurueck = cv2.perspectiveTransform(neu.reshape(-1, 1, 2), np.linalg.inv(m))
        ecken = zurueck.reshape(4, 2).astype(float)
    return ecken


def _suche_aussenlinien(kanten, min_stimmen, h, w):
    """Hough -> Richtungsgruppen -> verschmelzen -> Aussenlinien je Gruppe."""
    linien = hough_linien(kanten, min_stimmen)
    if len(linien) < 10:
        raise ValueError("Zu wenige Linien (%d)." % len(linien))
    gruppen = _gruppiere_nach_richtung(linien)
    toleranz = 0.01 * max(h, w)
    min_zelle = 0.012 * max(h, w)
    verschmolzen = [_verschmelze(_normiere(g), toleranz) for g in gruppen]
    aussen = []
    for a, b in ((0, 1), (1, 0)):
        quer = verschmolzen[b][len(verschmolzen[b]) // 2]
        s = _positionen_entlang(verschmolzen[a], quer)
        aussen.append(_aussenlinien(verschmolzen[a], s, min_zelle))
    return verschmolzen, aussen


def finde_brett(img_rgb, feld=128, min_stimmen_anteil=0.25,
                canny_unten=50, canny_oben=150, verfeinern=True):
    """Findet das Schachbrett und gibt das entzerrte Brett zurueck.

    verfeinern: True = zweiter Durchgang im entzerrten Bild (verfeinere_ecken).
                Korrigiert verrutschte Linien und eine fehlende Reihe.

    Rueckgabe
        warp : (8*feld, 8*feld, 3) entzerrtes Brett (RGB)
        info : Zwischenergebnisse fuer die Visualisierung
    """
    klein, s = _verkleinern(img_rgb)
    h, w = klein.shape[:2]
    kanten = kanten_bild(klein, canny_unten, canny_oben)

    # Bei Misserfolg den Hough-Schwellwert schrittweise senken (kurze Linien
    # zulassen), weil Figuren Brettlinien teilweise verdecken.
    letzter_fehler = None
    for faktor in (1.0, 0.7, 0.5):
        try:
            verschmolzen, aussen = _suche_aussenlinien(
                kanten, faktor * min_stimmen_anteil * min(h, w), h, w)
            break
        except (ValueError, np.linalg.LinAlgError) as e:
            letzter_fehler = e
    else:
        raise ValueError("Brett nicht gefunden: %s" % letzter_fehler)

    (a1, a2), (b1, b2) = aussen
    ecken_klein = _ordne_ecken([_schnitt(a1, b1), _schnitt(a1, b2),
                                _schnitt(a2, b1), _schnitt(a2, b2)])
    ecken = ecken_klein / s                       # zurueck in Originalkoordinaten
    if verfeinern:
        ecken = verfeinere_ecken(img_rgb, ecken, feld)
        ecken_klein = ecken * s

    gross = 8 * feld
    ziel = np.array([[0, 0], [gross, 0], [gross, gross], [0, gross]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(ecken.astype(np.float32), ziel)
    warp = cv2.warpPerspective(img_rgb, m, (gross, gross))

    info = {"ecken": ecken, "klein": klein, "kanten": kanten,
            "linien_gruppen": verschmolzen, "aussenlinien": aussen,
            "ecken_klein": ecken_klein, "skalierung": s}
    return warp, info


# --------------------------------------------------------------------------
# Schritt 6: Orientierung und Felder
# --------------------------------------------------------------------------
def orientiere_startaufstellung(warp):
    """Dreht das entzerrte Brett so, dass weiss unten und a1 links unten ist.

    Gilt nur fuer die Startaufstellung (alle vier Randreihen besetzt):
    1. Eckfelder sind selten von Figuren verdeckt. Wenn die Felder mit
       (zeile + spalte) gerade nicht heller sind als die mit ungerade, wird um
       90 Grad gedreht (a1 muss dunkel sein).
    2. Weisse Figuren sind heller als schwarze: sind die Figuren in den
       oberen zwei Reihen heller als in den unteren, wird um 180 Grad gedreht.
    Beide Schritte sind Heuristiken. Immer einmal visuell kontrollieren.
    """
    grau = cv2.cvtColor(warp, cv2.COLOR_RGB2GRAY).astype(float)
    f = grau.shape[0] // 8
    m = max(2, int(0.15 * f))

    def feldwerte(g):
        ecken = np.zeros((8, 8))
        for r in range(8):
            for c in range(8):
                feld = g[r * f:(r + 1) * f, c * f:(c + 1) * f]
                ecken[r, c] = np.mean([feld[:m, :m].mean(), feld[:m, -m:].mean(),
                                       feld[-m:, :m].mean(), feld[-m:, -m:].mean()])
        return ecken

    b = feldwerte(grau)
    r_idx, c_idx = np.indices((8, 8))
    gerade = (r_idx + c_idx) % 2 == 0
    if b[gerade].mean() < b[~gerade].mean():
        warp = np.rot90(warp)
        grau = np.rot90(grau)

    mitte = np.zeros(8)
    for r in range(8):
        feld = grau[r * f:(r + 1) * f, :]
        mitte[r] = np.mean([feld[f // 4: 3 * f // 4, c * f + f // 4: c * f + 3 * f // 4].mean()
                            for c in range(8)])
    if mitte[[0, 1]].mean() > mitte[[6, 7]].mean():
        warp = np.rot90(warp, 2)
    return np.ascontiguousarray(warp)


def felder_zerlegen(warp):
    """Schneidet das entzerrte Brett in 8 x 8 Felder: felder[zeile][spalte]."""
    f = warp.shape[0] // 8
    return [[warp[r * f:(r + 1) * f, c * f:(c + 1) * f] for c in range(8)]
            for r in range(8)]


_HINTERE_REIHE = ["turm", "springer", "laeufer", "dame", "koenig",
                  "laeufer", "springer", "turm"]


def beschrifte_startaufstellung(felder):
    """Liefert [(feldbild, label), ...] fuer die Startaufstellung.

    Voraussetzung: Brett ist orientiert (weiss unten, a1 links unten).
    Labels: 'weiss_turm', 'schwarz_bauer', 'leer', ...
    """
    ergebnis = []
    for r in range(8):
        for c in range(8):
            if r == 0:
                label = "schwarz_" + _HINTERE_REIHE[c]
            elif r == 1:
                label = "schwarz_bauer"
            elif r == 6:
                label = "weiss_bauer"
            elif r == 7:
                label = "weiss_" + _HINTERE_REIHE[c]
            else:
                label = "leer"
            ergebnis.append((felder[r][c], label))
    return ergebnis


# --------------------------------------------------------------------------
# Kontrolle
# --------------------------------------------------------------------------
def zeige_erkennung(img_rgb, info, warp):
    """Zeigt Hough-Linien, gefundene Brettecken und das entzerrte Brett."""
    import matplotlib.pyplot as plt
    klein = info["klein"].copy()
    for g in info["linien_gruppen"]:
        for rho, th in g:
            x0, y0 = rho * np.cos(th), rho * np.sin(th)
            p1 = (int(x0 - 3000 * np.sin(th)), int(y0 + 3000 * np.cos(th)))
            p2 = (int(x0 + 3000 * np.sin(th)), int(y0 - 3000 * np.cos(th)))
            cv2.line(klein, p1, p2, (255, 0, 0), 1)
    poly = info["ecken_klein"].astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(klein, [poly], True, (0, 255, 0), 4)

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(info["kanten"], cmap="gray"); ax[0].set_title("Canny-Kanten")
    ax[1].imshow(klein); ax[1].set_title("Hough-Linien (rot), Brett (gruen)")
    ax[2].imshow(warp)
    f = warp.shape[0] // 8
    for k in range(9):
        ax[2].axhline(k * f, color="red", lw=0.5)
        ax[2].axvline(k * f, color="red", lw=0.5)
    ax[2].set_title("Entzerrt, 8 x 8 Felder")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.show()
