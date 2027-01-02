"""Schachregeln und Partieverfolgung.

Die Regeln stammen aus dem Paket `chess` (python-chess). Dieses Modul verbindet sie mit der Bilderkennung:

  pruefe_start   Stimmt das Bild mit der Startstellung ueberein? Wie ist das Brett gedreht?
  Partie         Welcher legale Zug erklaert das neue Bild? Ist die Partie zu Ende?
  warum_illegal  Begruendung, wenn ein Zug nicht erlaubt ist

Eingabe aus der Bilderkennung: Wahrscheinlichkeiten der Form (Bilder, 64, 13), Felder zeilenweise von
oben links im Bild. Spalte 0 = leer, 1-6 = weisse, 7-12 = schwarze Figuren (Bauer, Springer, Laeufer,
Turm, Dame, Koenig).
"""
from dataclasses import dataclass, field

import chess
import chess.pgn
import numpy as np

ARTEN = ["Bauer", "Springer", "Läufer", "Turm", "Dame", "König"]
NAMEN = ["leer"] + [f"{a} ({f})" for f in ("weiss", "schwarz") for a in ARTEN]
ZUSTAND = ["leer", "weiss", "schwarz"]
FARBE = {chess.WHITE: "Weiss", chess.BLACK: "Schwarz"}

P_MIN = 0.02          # kleinste Wahrscheinlichkeit: ein einzelnes falsches Feld darf nicht alles entscheiden
MIN_ABSTAND = 2.0     # so viel besser (log) muss der beste Zug als der zweitbeste sein
SICHER = 0.7          # ab hier gilt ein Feld als klar erkannt


# ------------------------------------------------------------------ Bild und Brett
def figuren(brett):
    """64 Klassen (0-12), Index = Feldnummer von chess (a1 = 0, h8 = 63)."""
    z = np.zeros(64, int)
    for feld, f in brett.piece_map().items():
        z[feld] = f.piece_type + (0 if f.color else 6)
    return z


def farben(klassen):
    """13 Klassen -> 0 leer, 1 weiss, 2 schwarz."""
    return (np.asarray(klassen) + 5) // 6


def mittle(P):
    """Mehrere Bilder derselben Stellung zusammenfassen (geometrisches Mittel)."""
    P = np.asarray(P, float).reshape(-1, 64, 13)
    M = np.exp(np.log(np.clip(P, P_MIN, 1)).mean(0))
    return M / M.sum(1, keepdims=True)


def drehe(P, drehung):
    """Bildfelder -> Schachfelder. drehung: Vierteldrehungen gegen den Uhrzeigersinn, danach liegt a8 oben links."""
    return np.rot90(P.reshape(8, 8, -1), drehung)[::-1].reshape(64, -1)


def drei(P):
    return np.stack([P[:, 0], P[:, 1:7].sum(1), P[:, 7:].sum(1)], 1)


def _punkte(P, z):
    return np.log(np.clip(P, P_MIN, 1))[np.arange(64), z].sum()


# ------------------------------------------------------------------ Startstellung
@dataclass
class Startpruefung:
    drehung: int
    abstand: float                      # Vorsprung vor der zweitbesten Drehung (log)
    belegung: list = field(default_factory=list)     # Figur fehlt, zu viel oder falsche Farbe
    arten: list = field(default_factory=list)        # Farbe stimmt, Figurenart nicht
    brett_falsch: bool = False          # a1 ist hell statt dunkel

    @property
    def ok(self):
        return not (self.belegung or self.arten or self.brett_falsch) and self.abstand > MIN_ABSTAND

    def __str__(self):
        if self.ok:
            return "Startstellung in Ordnung."
        t = []
        if self.abstand <= MIN_ABSTAND:
            t.append("Die Drehung des Bretts ist unklar.")
        if self.brett_falsch:
            t.append("Das Brett liegt um 90 Grad falsch: a1 muss ein dunkles Feld sein.")
        for f, soll, ist, p in self.belegung + self.arten:
            t.append(f"{f}: erkannt {ist} ({p:.0%}), erwartet {soll}. Stimmt das?")
        return "\n".join(t)


def pruefe_start(P_bild, brett=None, oben_links_hell=None, drehung=None):
    """Vergleicht das Bild mit der Startstellung (Standard: Grundstellung). drehung: von Hand vorgegeben."""
    soll = figuren(brett or chess.Board())
    M = mittle(P_bild)
    punkte = [_punkte(drehe(M, k), soll) for k in range(4)]
    k = int(np.argmax(punkte)) if drehung is None else drehung
    P = drehe(M, k)
    e = Startpruefung(k, float(np.sort(punkte)[-1] - np.sort(punkte)[-2]) if drehung is None else np.inf)
    ist = P.argmax(1)
    for f in np.flatnonzero(ist != soll):
        liste = e.arten if farben(ist[f]) == farben(soll[f]) else e.belegung
        liste.append((chess.square_name(f), NAMEN[soll[f]], NAMEN[ist[f]], float(P[f, ist[f]])))
    if oben_links_hell is not None:
        e.brett_falsch = bool(oben_links_hell) != (k % 2 == 0)      # a8 ist hell, eine Vierteldrehung vertauscht
    return e


# ------------------------------------------------------------------ Regeln
def warum_illegal(brett, von, nach):
    """Begruendung in Worten, None wenn der Zug erlaubt ist."""
    f = brett.piece_at(von)
    if f is None:
        return f"Auf {chess.square_name(von)} steht keine Figur."
    name = ARTEN[f.piece_type - 1]
    if f.color != brett.turn:
        return f"{FARBE[brett.turn]} ist am Zug, bewegt wurde aber eine Figur von {FARBE[not brett.turn]}."
    um = chess.QUEEN if f.piece_type == chess.PAWN and chess.square_rank(nach) in (0, 7) else None
    zug = chess.Move(von, nach, um)
    ziel = brett.piece_at(nach)
    # zuerst pruefen: `chess` akzeptiert "Koenig auf eigenen Turm" als Schreibweise der Rochade
    if ziel and ziel.color == f.color:
        return f"Auf {chess.square_name(nach)} steht schon eine eigene Figur."
    if brett.is_legal(zug):
        return None
    if (f.piece_type == chess.KING and von == chess.square(4, 0 if f.color else 7)
            and nach - von in (2, -2)):
        turm = chess.square(7 if nach > von else 0, chess.square_rank(von))
        if not brett.castling_rights & chess.BB_SQUARES[turm]:
            return "Rochade nicht erlaubt: König oder Turm hat schon gezogen, oder der Turm fehlt."
        if chess.SquareSet(chess.between(von, turm)) & brett.occupied:
            return "Rochade nicht erlaubt: Zwischen König und Turm steht eine Figur."
        return "Rochade nicht erlaubt: Der König steht im Schach oder zieht über oder auf ein bedrohtes Feld."
    if brett.is_pseudo_legal(zug):
        if brett.is_check():
            return "Der König steht im Schach, und der Zug wehrt es nicht ab."
        return "Der eigene König stünde nach dem Zug im Schach."
    if f.piece_type == chess.PAWN:
        if chess.square_file(von) != chess.square_file(nach):
            return "Ein Bauer zieht nur schräg, wenn er dort schlägt."
        if ziel:
            return "Ein Bauer kann nicht geradeaus schlagen."
    frei = chess.Board(None)
    frei.turn = f.color
    frei.set_piece_at(von, f)
    if frei.is_pseudo_legal(zug):
        return f"Der Weg von {chess.square_name(von)} nach {chess.square_name(nach)} ist verstellt."
    return f"So zieht die Figur nicht: {name} von {chess.square_name(von)} nach {chess.square_name(nach)}."


def lage(brett):
    """Stand der Partie: (beendet, Text)."""
    if brett.is_checkmate():
        return True, f"Schachmatt, {FARBE[not brett.turn]} gewinnt."
    if brett.is_stalemate():
        return True, "Patt, unentschieden."
    if brett.is_insufficient_material():
        return True, "Remis: zu wenig Material zum Mattsetzen."
    if brett.is_fivefold_repetition():
        return True, "Remis: Stellung fünfmal wiederholt."
    if brett.is_seventyfive_moves():
        return True, "Remis: 75 Züge ohne Bauernzug und Schlagen."
    t = [f"{FARBE[brett.turn]} ist am Zug."]
    if brett.is_check():
        t.append("Schach!")
    if brett.is_repetition(3):
        t.append("Remis kann verlangt werden (dreimal dieselbe Stellung).")
    if brett.is_fifty_moves():
        t.append("Remis kann verlangt werden (50-Züge-Regel).")
    return False, " ".join(t)


def lies_eingabe(brett, text):
    """Zug als Text: Nf3, deutsch Sf3, e8=Q oder e8D, O-O, 0-0, g1f3."""
    t = text.strip().replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    for versuch in (t, t.translate(str.maketrans("SLTD", "NBRQ"))):
        for lesen in (brett.parse_san, brett.parse_uci):
            try:
                return lesen(versuch)
            except ValueError:
                pass
    try:
        zug = chess.Move.from_uci(t.lower())
    except ValueError:
        raise ValueError(f"«{text}» ist in dieser Stellung kein erlaubter oder eindeutiger Zug.") from None
    raise ValueError(warum_illegal(brett, zug.from_square, zug.to_square) or f"«{text}»: Bei der Umwandlung fehlt die neue Figur.")


# ------------------------------------------------------------------ Partie
@dataclass
class Ergebnis:
    status: str         # zug, kein_zug, unsicher, umwandlung, korrektur, passt_nicht, beendet
    text: str
    zug: chess.Move | None = None
    vorschlaege: list = field(default_factory=list)


class Partie:
    """Verfolgt eine Partie. Nur ein klarer, legaler Zug wird uebernommen, sonst wird nachgefragt."""

    def __init__(self, brett=None, drehung=0):
        self.brett = brett.copy() if brett else chess.Board()
        self.drehung = drehung
        self.bekannt = {}               # Feld -> Lesefehler, den ein Mensch bestaetigt hat
        self._P = None

    def _widerspruch(self, P, z):
        """Felder, die klar anders aussehen als in der Stellung z."""
        return np.flatnonzero((P.argmax(1) != z) & (P.max(1) > SICHER))

    def _rangliste(self, brett, P):
        liste = []
        for zug in brett.legal_moves:
            if zug.promotion in (None, chess.QUEEN):        # die Figur der Umwandlung wird erfragt
                brett.push(zug)
                z = farben(figuren(brett))
                brett.pop()
                liste.append((_punkte(P, z), zug, z))
        return sorted(liste, key=lambda k: -k[0])

    def _klar(self, liste, P):
        return bool(liste) and not len(self._widerspruch(P, liste[0][2])) and (
            len(liste) == 1 or liste[0][0] - liste[1][0] > MIN_ABSTAND)

    def lies(self, P_bild):
        """Bild lesen, ohne einen Zug zu suchen."""
        self._P = drei(drehe(mittle(P_bild), self.drehung))
        return self._P.copy()

    def beobachte(self, P_bild):
        """Wertet ein oder mehrere Bilder derselben Stellung aus."""
        ende, text = lage(self.brett)
        if ende:
            return Ergebnis("beendet", text)
        P = self.lies(P_bild)
        for f, falsch in list(self.bekannt.items()):
            if P[f].argmax() == falsch:
                P[f] = 1 / 3                                # bekannter Lesefehler zaehlt nicht
            else:
                del self.bekannt[f]
        jetzt = farben(figuren(self.brett))
        liste = self._rangliste(self.brett, P)
        punkte, zug, z = liste[0]
        bleibt = _punkte(P, jetzt)
        if bleibt >= punkte and not len(self._widerspruch(P, jetzt)):
            return Ergebnis("kein_zug", "Kein neuer Zug.")
        vorschlaege = [k[1] for k in liste[:3]]
        if bleibt >= punkte or len(self._widerspruch(P, z)):
            # Nur Zuege vorschlagen, die das Bild besser erklaeren als gar kein Zug
            return self._passt_nicht(P, jetzt, [k[1] for k in liste[:3] if k[0] > bleibt + MIN_ABSTAND])
        if punkte - bleibt < MIN_ABSTAND or not self._klar(liste, P):
            return Ergebnis("unsicher", "Nicht eindeutig. Möglich: " + ", ".join(map(self.brett.san, vorschlaege))
                            + ". Bitte neues Bild oder Zug bestätigen.", vorschlaege=vorschlaege)
        if zug.promotion:
            return Ergebnis("umwandlung", f"Bauer auf {chess.square_name(zug.to_square)}: In welche Figur wird er umgewandelt?",
                            vorschlaege=[chess.Move(zug.from_square, zug.to_square, a) for a in (5, 4, 3, 2)])
        return self._uebernehme(zug)

    def _passt_nicht(self, P, jetzt, vorschlaege):
        # Wurde statt des letzten Zugs ein anderer gespielt? Zum Beispiel Rochade, bei der zuerst der Turm bewegt wurde
        if self.brett.move_stack:
            vorher = self.brett.copy()
            letzter = vorher.pop()
            liste = self._rangliste(vorher, P)
            if self._klar(liste, P) and liste[0][1] != letzter:
                neu = liste[0][1]
                return Ergebnis("korrektur", f"War der letzte Zug {vorher.san(neu)} statt {vorher.san(letzter)}?", vorschlaege=[neu])
        ist = P.argmax(1)
        anders = self._widerspruch(P, jetzt)
        weg = [f for f in anders if ist[f] == 0]
        hin = [f for f in anders if ist[f] != 0]
        koenig = [f for f in weg if self.brett.piece_type_at(int(f)) == chess.KING]
        grund = None
        if len(weg) == 1 or koenig:
            von = int((koenig or weg)[0])
            ziele = [int(f) for f in hin if ist[f] == jetzt[von]]
            if koenig:
                ziele = [f for f in ziele if chess.square_file(f) in (2, 6)] or ziele
            if len(ziele) == 1:
                grund = warum_illegal(self.brett, von, ziele[0])
                if grund:
                    grund = f"Illegaler Zug {chess.square_name(von)}-{chess.square_name(ziele[0])}: {grund}"
        grund = grund or "Das Bild passt zu keinem legalen Zug. Auffällige Felder: " + ", ".join(
            f"{chess.square_name(f)} {ZUSTAND[ist[f]]} statt {ZUSTAND[jetzt[f]]}" for f in anders)
        return Ergebnis("passt_nicht", grund, vorschlaege=vorschlaege)

    def _uebernehme(self, zug):
        san = self.brett.san(zug)
        self.brett.push(zug)
        return Ergebnis("zug", f"{san}. {lage(self.brett)[1]}", zug)

    def bestaetige(self, zug):
        """Ein Mensch gibt den Zug ein: chess.Move oder Text (siehe lies_eingabe). Illegale Zuege werden abgelehnt."""
        if isinstance(zug, str):
            zug = lies_eingabe(self.brett, zug)
        if not self.brett.is_legal(zug):
            raise ValueError(warum_illegal(self.brett, zug.from_square, zug.to_square) or "Bei der Umwandlung fehlt die neue Figur.")
        e = self._uebernehme(zug)
        self.merke_lesefehler()
        return e

    def merke_lesefehler(self):
        """Ein Mensch hat die aktuelle Stellung bestaetigt: Was im letzten Bild davon abweicht, ist ein Lesefehler."""
        if self._P is not None:
            self.bekannt = {int(f): int(self._P[f].argmax()) for f in self._widerspruch(self._P, farben(figuren(self.brett)))}
