"""Live-Erkennung: Kamerabild -> Stellung -> Zug.

Die Kamera (kamera/index.html) schickt moeglichst ruhige Bilder. Bewegt sie sich, folgt der Verfolger dem Brett. Ein Zug wird erst uebernommen, wenn ihn zwei Bilder
nacheinander zeigen. Jedes uebernommene Bild wird gespeichert, damit man es spaeter wie ein Foto korrigieren kann.
"""
import copy

import cv2
import numpy as np

import bilderkennung as bk
from partie import SICHER, drei, farben, figuren, mittle, pruefe_start

SYMBOLE = " PNBRQKpnbrqk"
MM = 26.0               # Brennweite (Kleinbild) ueblicher Handys und Webcams, Videobilder enthalten keine Angabe
AENDERUNG = 6.0         # mittlerer Unterschied der freigestellten Figur, ab dem ein Feld neu gelesen wird


GUT, MINDESTENS = 0.75, 0.4      # Guete des Schachmusters: sicher richtig, gerade noch brauchbar


class BrettNichtGefunden(Exception):
    pass


def _entzerrt(bild, ecken, f=64, rand=1):
    """Graues Brett von oben mit etwas Rand und die Umrechnung dorthin."""
    ziel = (bk.BRETT + rand) * f
    M = cv2.getPerspectiveTransform(np.asarray(ecken, np.float32), ziel.astype(np.float32))
    n = int(f * (8 + 2 * rand))
    return cv2.cvtColor(cv2.warpPerspective(bild, M, (n, n), flags=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY), M


def guete(bild, ecken):
    """Wie gut liegt das Schachmuster auf den 64 Feldern? Hoechstens 1, falsche Lagen liegen deutlich tiefer."""
    e = np.asarray(ecken, np.float32)
    if not cv2.isContourConvex(e.reshape(-1, 1, 2)) or cv2.contourArea(e) < .02 * bild.shape[0] * bild.shape[1]:
        return -1.0
    return float(bk._muster_wert(_entzerrt(bild, e)[0].astype(float), 64, 64, 64, 64))


def richte_aus(bild, ecken):
    """Rueckt ungefaehr richtige Ecken genau auf die Feldkreuzungen."""
    g, M = _entzerrt(bild, ecken)
    neu = bk._kreuzungen_ausrichten(g, 64, 64)
    return np.asarray(ecken, np.float32) if neu is None else cv2.perspectiveTransform(neu.astype(np.float32), np.linalg.inv(M))[:, 0]


def suche_brett(bild):
    """Brettsuche mit mehreren Einstellungen. Gewaehlt wird die Lage, auf der das Schachmuster am besten passt."""
    beste, wert = None, -1.0
    for masstab, anteil in ((1, .25), (.6, .25), (1, .18), (1.6, .25)):
        try:
            b = cv2.resize(bild, None, fx=masstab, fy=masstab, interpolation=cv2.INTER_AREA if masstab < 1 else cv2.INTER_CUBIC) if masstab != 1 else bild
            e = bk.be.finde_brett(b, feld=bk.FELD_PX, min_stimmen_anteil=anteil, verfeinern=False)[1]["ecken"]
            e = np.asarray(bk.verfeinere_ecken_korrigiert(b, e, bk.FELD_PX), np.float32) / masstab
        except (ValueError, AssertionError, cv2.error, np.linalg.LinAlgError):
            continue
        # Auch um eine Reihe oder Spalte verschobene Lagen pruefen, der haeufigste Fehler der Suche
        H = cv2.getPerspectiveTransform(bk.BRETT, e)
        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            k = cv2.perspectiveTransform((bk.BRETT + [dx, dy]).astype(np.float32)[None], H)[0]
            g = guete(bild, k)
            if g > wert + (.02 if (dx or dy) else 0):
                beste, wert = k, g
        if wert > GUT:
            break
    if beste is None or wert < MINDESTENS:
        raise BrettNichtGefunden
    return richte_aus(bild, beste)


class Verfolger:
    """Folgt dem Brett bei bewegter Kamera ueber Merkmalspunkte. Figuren und Haende sind Ausreisser fuer RANSAC."""

    def __init__(self):
        self.orb = cv2.ORB_create(1500)
        self.anker = None               # (Punkte, Merkmale, Ecken)

    def _punkte(self, bild):
        f = 960 / max(bild.shape[:2])
        g = cv2.cvtColor(cv2.resize(bild, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        p, m = self.orb.detectAndCompute(g, None)
        return np.float32([k.pt for k in p]).reshape(-1, 2) / f, m

    def merke(self, bild, ecken):
        self.anker = (*self._punkte(bild), np.asarray(ecken, np.float32))

    def folge(self, bild):
        """Neue Ecken oder None."""
        if self.anker is None or self.anker[1] is None:
            return None
        if guete(bild, self.anker[2]) > GUT:                # kaum bewegt
            return richte_aus(bild, self.anker[2])
        p, m = self._punkte(bild)
        if m is None:
            return None
        paare = [a for a, *b in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.anker[1], m, 2) if b and a.distance < .8 * b[0].distance]
        if len(paare) < 15:
            return None
        H, drin = cv2.findHomography(self.anker[0][[a.queryIdx for a in paare]], p[[a.trainIdx for a in paare]], cv2.RANSAC, 6)
        if H is None or drin.sum() < 12:
            return None
        e = cv2.perspectiveTransform(self.anker[2][None], H)[0]
        if guete(bild, e) < MINDESTENS:
            return None
        return richte_aus(bild, e)


class Leser:
    """Liest Bilder und folgt dem Brett. Nur Felder, die sich geaendert haben, gehen nochmals durch DINOv2."""

    def __init__(self, modell):
        self.modell, self.ecken, self.X, self.E = modell, None, None, None
        self.verfolger, self.gesetzt = Verfolger(), False

    def setze_ecken(self, ecken):
        """Vier Punkte in Pixeln, beliebige Reihenfolge. None: automatisch suchen."""
        self.X = None
        if ecken is not None:
            e = np.asarray(ecken, np.float32)
            m = e.mean(0)
            e = e[np.argsort(np.arctan2(*(e - m).T[::-1]))]              # im Uhrzeigersinn
            ecken = np.roll(e, -int(e.sum(1).argmin()), axis=0)         # beginnt oben links
        self.ecken, self.gesetzt, self.verfolger.anker = ecken, ecken is not None, None

    def lies(self, bild):
        """bild: RGB. Rueckgabe: (64, 13) Wahrscheinlichkeiten und Brettdaten."""
        if self.gesetzt:                                    # eben von Hand gesetzt
            ecken, self.gesetzt = richte_aus(bild, self.ecken), False
        else:
            ecken = self.verfolger.folge(bild)
            if ecken is None:
                ecken = suche_brett(bild)
        self.ecken = ecken
        self.verfolger.merke(bild, ecken)
        d = bk.analysiere(bild, ecken, MM)
        v = bk.stelle_frei(d)
        X = np.stack([bk.figurbild(d, v, r, c) for r in range(8) for c in range(8)])
        sicht = np.where(X[..., 4:5] > 0, X[..., :3], bk.PADDING).astype(np.int16)
        if self.X is None:
            neu = np.ones(64, bool)
            self.X, self.E = sicht, bk.merkmale(X)
        else:
            neu = np.abs(sicht - self.X).mean((1, 2, 3)) > AENDERUNG
            if neu.any():
                self.X[neu], self.E[neu] = sicht[neu], bk.merkmale(X[neu])
        self.gelesen = int(neu.sum())
        return bk.wahrscheinlichkeiten(self.modell, self.E), d


class Live:
    def __init__(self, leser, sitzung):
        self.leser, self.sitzung = leser, sitzung
        self.P = self.bild = self.d = self.probe = self.start = None
        self.kandidat, self.gemerkt = None, None
        self.status, self.text, self.nochmal = "suche", "Kamera starten und das Brett ganz ins Bild nehmen.", False

    @property
    def laeuft(self):
        return bool(self.sitzung.lesungen)

    def verarbeite(self, bild):
        """Wertet ein ruhiges Bild aus. True, wenn ein neuer Zug uebernommen werden soll (dann uebernimm())."""
        self.nochmal = False
        try:
            self.P, self.d = self.leser.lies(bild)
        except BrettNichtGefunden:
            self.P = self.d = self.probe = self.kandidat = None
            self.status, self.text = "suche", "Brett in diesem Bild nicht gefunden. Alle 64 Felder müssen sichtbar sein. Die App sucht weiter."
            return False
        self.bild = bild
        if not self.laeuft:
            self.start = pruefe_start(self.P, self.sitzung.start, bk.oben_links_hell(self.d), self.sitzung.drehung)
            self.status, self.text = ("bereit" if self.start.ok else "startfehler"), str(self.start)
            return False
        if self.sitzung.halt:
            z = self.sitzung.zeile(self.sitzung.halt)
            self.status, self.text = "frage", z.ergebnis.text
            return False
        self.probe = copy.deepcopy(self.sitzung.partie).beobachte(self.P)
        self.status, self.text = self.probe.status, self.probe.text
        if self.probe.status not in ("zug", "umwandlung"):
            self.kandidat = None
            return False
        zug = self.probe.zug or self.probe.vorschlaege[0]
        if self.kandidat == zug:
            return True
        self.kandidat, self.gemerkt, self.nochmal = zug, self.P, True
        self.status = "pruefe"
        return False

    def uebernimm(self):
        """Haengt das aktuelle Bild an die Partie an. Rueckgabe: sein Name."""
        name = f"{max((int(n) for n in self.sitzung.lesungen), default=-1) + 1:03}"
        if not self.laeuft:
            self.sitzung.hell = bk.oben_links_hell(self.d)
        P = [self.P] if self.kandidat is None else [self.gemerkt, self.P]
        self.sitzung.lesungen[name] = mittle(P)[None]
        self.kandidat = None
        self.sitzung.auswerten()
        self.status, self.text = ("frage" if self.sitzung.halt else "zug"), self.sitzung.zeile(name).ergebnis.text
        return name

    def drehung(self):
        if self.laeuft:
            return self.sitzung.partie.drehung
        return self.start.drehung if self.start else 0

    def ueberlagerung(self):
        """Erkannte Figuren und Ecken fuer die Anzeige, Koordinaten 0 bis 1."""
        if self.d is None:
            return [], []
        h, w = self.bild.shape[:2]
        m = np.array([[[c + .5, r + .5] for r in range(8) for c in range(8)]], np.float32)
        punkte = cv2.perspectiveTransform(m, self.d["H"])[0] / [w, h]
        k = self.P.argmax(1)
        if self.laeuft and self.sitzung.partie:
            # Stimmt die Farbe, ist die Figurenart aus der Partie bekannt und sicherer als die gelesene
            brett = np.rot90(figuren(self.sitzung.partie.brett).reshape(8, 8)[::-1], -self.drehung()).ravel()
            k = np.where(farben(k) == farben(brett), brett, k)
        f = [[float(x), float(y), SYMBOLE[a], bool(p > SICHER)] for (x, y), a, p in zip(punkte, k, drei(self.P).max(1)) if a]
        return f, (np.asarray(self.d["ecken"]) / [w, h]).tolist()
