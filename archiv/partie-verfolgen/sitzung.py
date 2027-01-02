"""Eine Partie mit Korrekturen von Hand.

Die Lesungen der Fotos und die Korrekturen werden getrennt gehalten. Nach jeder Aenderung wird die ganze Partie
neu durchgerechnet. Eine Korrektur am Anfang wirkt so auf alle spaeteren Zuege, und jede laesst sich zuruecknehmen.
"""
from dataclasses import dataclass, field

import chess
import chess.pgn

from partie import Ergebnis, Partie, pruefe_start

ERGEBNISSE = ["*", "1-0", "0-1", "1/2-1/2"]


@dataclass
class Zeile:
    name: str
    vorher: chess.Board                 # Stellung vor diesem Foto
    ergebnis: Ergebnis
    zuege: list = field(default_factory=list)
    von_hand: bool = False

    @property
    def san(self):
        return " ".join(san_liste(self.vorher, self.zuege))


def san_liste(brett, zuege):
    b, aus = brett.copy(), []
    for z in zuege:
        aus.append(b.san(z))
        b.push(z)
    return aus


class Sitzung:
    def __init__(self, start=None):
        self.start = start.copy() if start else chess.Board()
        self.start_ok = False           # Mensch hat die Startstellung bestaetigt
        self.drehung = None             # None: automatisch
        self.ergebnis = "*"             # z. B. nach Aufgabe oder vereinbartem Remis
        self.korrekturen = {}           # Foto -> Liste von Zuegen (UCI), leer = kein Zug
        self.lesungen = {}              # Foto -> Wahrscheinlichkeiten
        self.hell = None                # Feld oben links im ersten Foto
        self.zeilen, self.halt, self.partie, self.startpruefung = [], None, None, None

    # -------------------------------------------------------------- Auswertung
    def auswerten(self):
        """Rechnet die Partie durch. halt: erstes Foto, das eine Antwort braucht, sonst None."""
        self.zeilen, self.halt, self.partie = [], None, None
        for i, (name, P) in enumerate(self.lesungen.items()):
            if i == 0:
                s = self.startpruefung = pruefe_start(P, self.start, self.hell, self.drehung)
                self.partie = Partie(self.start, s.drehung)
                self.partie.lies(P)
                self.partie.merke_lesefehler()
                ok = s.ok or self.start_ok
                z = Zeile(name, self.start.copy(), Ergebnis("start" if ok else "startfehler", str(s) if s.ok or not ok else "Von Hand bestätigt."),
                          von_hand=self.start_ok and not s.ok)
                if not ok:
                    self.halt = name
            elif self.halt:
                z = Zeile(name, self.partie.brett.copy(), Ergebnis("wartet", "Wartet auf die Antwort weiter oben."))
            else:
                z = self._foto(name, P)
            self.zeilen.append(z)

    def _foto(self, name, P):
        z = Zeile(name, self.partie.brett.copy(), None)
        if name in self.korrekturen:
            z.von_hand = True
            self.partie.lies(P)
            try:
                for uci in self.korrekturen[name]:
                    self.partie.bestaetige(chess.Move.from_uci(uci))
                self.partie.merke_lesefehler()
                z.ergebnis = Ergebnis("zug" if self.korrekturen[name] else "kein_zug", "Von Hand eingegeben.")
            except ValueError as fehler:
                self.partie.brett = z.vorher.copy()
                z.ergebnis = Ergebnis("passt_nicht", f"Die Korrektur von Hand ist nicht mehr möglich. {fehler}")
        else:
            z.ergebnis = self.partie.beobachte(P)
        z.zuege = self.partie.brett.move_stack[len(z.vorher.move_stack):]
        if z.ergebnis.status not in ("zug", "kein_zug", "beendet"):
            self.halt = name
        return z

    def zeile(self, name):
        return next(z for z in self.zeilen if z.name == name)

    # -------------------------------------------------------------- Korrekturen
    def korrigiere(self, name, zuege):
        """Setzt die Zuege zu einem Foto: keiner, einer oder mehrere, falls ein Foto fehlt. ValueError, wenn illegal."""
        if name == next(iter(self.lesungen)):
            raise ValueError("Das erste Foto zeigt die Startstellung.")
        probe = Partie(self.zeile(name).vorher)
        for z in zuege:
            probe.bestaetige(z)
        n = len(zuege)
        self.korrekturen[name] = [z.uci() for z in probe.brett.move_stack[len(probe.brett.move_stack) - n:]]
        self.auswerten()

    def entferne(self, name):
        self.korrekturen.pop(name, None)
        self.auswerten()

    def nimm_vorschlag(self, name, zug):
        """Uebernimmt einen Vorschlag. Bei «korrektur» betrifft er den letzten Zug davor, nicht dieses Foto."""
        if self.zeile(name).ergebnis.status != "korrektur":
            return self.korrigiere(name, [zug])
        i = [z.name for z in self.zeilen].index(name)
        davor = next(z for z in reversed(self.zeilen[:i]) if z.zuege)
        self.korrigiere(davor.name, davor.zuege[:-1] + [zug])

    def setze_start(self, brett):
        if not brett.is_valid():
            raise ValueError("Diese Startstellung ist nicht möglich. Jede Seite braucht genau einen König, auf der ersten und "
                             "achten Reihe steht kein Bauer, und wer nicht am Zug ist, darf nicht im Schach stehen.")
        self.start, self.start_ok = brett.copy(), False
        self.auswerten()

    # -------------------------------------------------------------- Ausgabe
    def pgn(self, **kopf):
        """Zuege von Hand sind im PGN mit einem Kommentar markiert."""
        spiel = chess.pgn.Game.from_board(self.partie.brett if self.partie else self.start)
        if self.ergebnis != "*":
            spiel.headers["Result"] = self.ergebnis
        spiel.headers.update(kopf)
        knoten = spiel
        for z in self.zeilen:
            for _ in z.zuege:
                knoten = knoten.next()
                if z.von_hand:
                    knoten.comments = ["von Hand"]
        return str(spiel)

    def als_dict(self):
        return dict(start=self.start.fen(), start_ok=self.start_ok, drehung=self.drehung, ergebnis=self.ergebnis, korrekturen=self.korrekturen)

    @classmethod
    def aus_dict(cls, d):
        s = cls(chess.Board(d["start"]))
        s.start_ok, s.drehung, s.ergebnis, s.korrekturen = d["start_ok"], d["drehung"], d["ergebnis"], d["korrekturen"]
        return s
