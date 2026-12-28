"""Pruefung der Regeln und der Partieverfolgung.  Aufruf:  python -m unittest test_partie -v

Die Bilder sind hier simuliert. Die Pruefung mit echten Fotos steht im Notebook.
"""
import io
import json
import random
import unittest

import chess
import chess.pgn
import numpy as np

from partie import Partie, drehe, figuren, lage, lies_eingabe, pruefe_start, warum_illegal
from sitzung import Sitzung


def bild(brett, drehung=0, fehler=None, p=0.95):
    """Simuliertes Bild. fehler: {Feldname: falsche Klasse 0-12}"""
    z = figuren(brett)
    for f, k in (fehler or {}).items():
        z[chess.parse_square(f)] = k
    P = np.full((64, 13), (1 - p) / 12)
    P[np.arange(64), z] = p
    return np.rot90(P.reshape(8, 8, 13)[::-1], -drehung).reshape(64, 13)


def nach(brett, *zuege):
    b = brett.copy()
    for z in zuege:
        b.push_san(z)
    return b


def feld(name):
    return chess.parse_square(name)


def zaehle(brett, tiefe):
    if tiefe == 1:
        return brett.legal_moves.count()
    n = 0
    for zug in brett.legal_moves:
        brett.push(zug)
        n += zaehle(brett, tiefe - 1)
        brett.pop()
    return n


class Regeln(unittest.TestCase):
    def test_zugzahlen(self):
        """Perft: Anzahl aller Zugfolgen, verglichen mit den veroeffentlichten Referenzwerten."""
        for fen, tiefe, soll in [
            (chess.STARTING_FEN, 4, 197281),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
        ]:
            with self.subTest(fen=fen):
                self.assertEqual(zaehle(chess.Board(fen), tiefe), soll)

    def test_begruendungen(self):
        rochade = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        for fen, von, ziel, text in [
            (chess.STARTING_FEN, "e7", "e5", "Weiss ist am Zug"),
            (chess.STARTING_FEN, "a1", "a4", "verstellt"),
            (chess.STARTING_FEN, "g1", "g3", "So zieht die Figur nicht"),
            (chess.STARTING_FEN, "d1", "d2", "eigene Figur"),
            (chess.STARTING_FEN, "e2", "d3", "schräg"),
            (chess.STARTING_FEN, "e4", "e5", "keine Figur"),
            ("4k3/8/8/4p3/4P3/8/8/4K3 w - - 0 1", "e4", "e5", "geradeaus"),
            ("4k3/8/8/8/8/8/4r3/K3R2B w - - 0 1", "h1", "g2", None),
            ("k3r3/8/8/8/8/8/4B3/4K3 w - - 0 1", "e2", "d3", "stünde nach dem Zug im Schach"),
            ("k3r3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1", "b1", "steht im Schach"),
            (rochade, "e1", "g1", None),
            (rochade.replace("KQkq", "Qkq"), "e1", "g1", "schon gezogen"),
            (chess.STARTING_FEN, "e1", "g1", "eigene Figur"),
            ("4k3/8/8/8/8/8/8/RN2K2R w KQ - 0 1", "e1", "c1", "Zwischen König und Turm"),
            ("4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1", "g1", "bedrohtes Feld"),
        ]:
            with self.subTest(fen=fen, zug=von + ziel):
                grund = warum_illegal(chess.Board(fen), feld(von), feld(ziel))
                self.assertIsNone(grund) if text is None else self.assertIn(text, grund)

    def test_begruendung_genau_fuer_illegale_zuege(self):
        """Fuer jedes Feldpaar in 60 Zufallsstellungen: Begruendung genau dann, wenn der Zug nicht legal ist."""
        zufall, b = random.Random(3), chess.Board()
        for _ in range(60):
            legal = {(m.from_square, m.to_square) for m in b.legal_moves}
            for von in range(64):
                for ziel in range(64):
                    if von != ziel:
                        self.assertEqual(warum_illegal(b, von, ziel) is None, (von, ziel) in legal, (b.fen(), von, ziel))
            b.push(zufall.choice(list(b.legal_moves)))
            if b.is_game_over():
                b = chess.Board()

    def test_partieende(self):
        for fen, ende, text in [
            ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", True, "Schwarz gewinnt"),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", True, "Patt"),
            ("8/8/4k3/8/8/3NK3/8/8 w - - 0 1", True, "Material"),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 100 80", False, "50-Züge"),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 150 99", True, "75 Züge"),
            ("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", False, "Schach!"),
        ]:
            with self.subTest(text=text):
                e, t = lage(chess.Board(fen))
                self.assertEqual(e, ende)
                self.assertIn(text, t)
        b = nach(chess.Board(), *["Nf3", "Nf6", "Ng1", "Ng8"] * 2)
        self.assertIn("dreimal", lage(b)[1])


class Start(unittest.TestCase):
    def test_drehungen(self):
        for k in range(4):
            e = pruefe_start(bild(chess.Board(), k), oben_links_hell=k % 2 == 0)
            self.assertTrue(e.ok, str(e))
            self.assertEqual(e.drehung, k)
            self.assertTrue(np.allclose(drehe(bild(chess.Board(), k), k), drehe(bild(chess.Board()), 0)))

    def test_fehler(self):
        fehlt = pruefe_start(bild(chess.Board(), fehler={"a2": 0}))
        self.assertEqual([f[0] for f in fehlt.belegung], ["a2"])
        tausch = pruefe_start(bild(chess.Board(), fehler={"d1": 6, "e1": 5}))
        self.assertEqual([f[0] for f in tausch.arten], ["d1", "e1"])
        self.assertFalse(tausch.ok)
        self.assertTrue(pruefe_start(bild(chess.Board()), oben_links_hell=False).brett_falsch)

    def test_eigene_stellung(self):
        b = chess.Board("4k3/8/8/8/8/8/PPP5/4K2R w K - 0 1")
        self.assertTrue(pruefe_start(bild(b, 2), b).ok)
        self.assertFalse(pruefe_start(bild(b, 2)).ok)


class Verfolgung(unittest.TestCase):
    def spiele(self, fen, *zuege):
        """Die Zuege vor dem letzten gelten als gespielt. Rueckgabe: Partie und Ergebnis des letzten Bildes."""
        p = Partie(nach(chess.Board(fen), *zuege[:-1]))
        return p, p.beobachte(bild(nach(p.brett, zuege[-1])))

    def test_sonderzuege(self):
        r = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        for fen, zuege in [(r, ["O-O"]), (r, ["O-O-O"]), (chess.STARTING_FEN, ["e4", "a6", "e5", "d5", "exd6"])]:
            p, e = self.spiele(fen, *zuege)
            self.assertEqual(e.status, "zug", e.text)
            self.assertTrue(e.text.startswith(zuege[-1]), e.text)

    def test_umwandlung(self):
        p, e = self.spiele("7k/P7/8/8/8/8/8/K7 w - - 0 1", "a8=N")
        self.assertEqual(e.status, "umwandlung")
        self.assertEqual(p.bestaetige("a8=N").text[:4], "a8=N")

    def test_kein_zug_und_illegal(self):
        p = Partie()
        self.assertEqual(p.beobachte(bild(p.brett)).status, "kein_zug")
        b = chess.Board()
        b.turn = chess.BLACK
        e = p.beobachte(bild(nach(b, "e5")))
        self.assertEqual(e.status, "passt_nicht")
        self.assertIn("Weiss ist am Zug", e.text)
        b = chess.Board()
        b.set_piece_at(feld("a4"), b.remove_piece_at(feld("a1")))
        self.assertIn("verstellt", p.beobachte(bild(b)).text)
        self.assertEqual(len(p.brett.move_stack), 0)
        with self.assertRaises(ValueError):
            p.bestaetige("Ke2")
        with self.assertRaises(ValueError):
            p.bestaetige(chess.Move.from_uci("a1a4"))

    def test_dauerhafter_lesefehler(self):
        """h5 wird immer als schwarz gelesen. Nach einer Bestaetigung stoert das nicht mehr."""
        p, f = Partie(), {"h5": 7}
        e = p.beobachte(bild(nach(p.brett, "e4"), fehler=f))
        self.assertEqual(e.status, "passt_nicht")
        self.assertEqual(p.brett.san(e.vorschlaege[0]), "e4")
        p.bestaetige("e4")
        for z in ("e5", "Nf3", "Nc6"):
            e = p.beobachte(bild(nach(p.brett, z), fehler=f))
            self.assertEqual(e.status, "zug", e.text)

    def test_ganze_partie(self):
        """Opernpartie (Morphy, 1858): Rochade, viele Schlagzuege, Matt."""
        pgn = ("1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 "
               "10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0")
        soll = chess.pgn.read_game(io.StringIO(pgn))
        s, b = Sitzung(), chess.Board()
        s.lesungen["00"] = bild(b, 2)
        for i, zug in enumerate(soll.mainline_moves(), 1):
            b.push(zug)
            s.lesungen[f"{i:02}"] = bild(b, 2)
        s.lesungen["99"] = bild(b, 2)
        s.auswerten()
        self.assertIsNone(s.halt)
        self.assertEqual(s.zeilen[-1].ergebnis.status, "beendet")
        zurueck = chess.pgn.read_game(io.StringIO(s.pgn(White="Morphy")))
        self.assertEqual(list(zurueck.mainline_moves()), list(soll.mainline_moves()))
        self.assertEqual(zurueck.headers["Result"], "1-0")

    def test_verrauschte_partien(self):
        """20 Zufallspartien, 5 % falsche Felder pro Bild, 5 Bilder pro Zug: kein falscher Zug wird uebernommen."""
        rng, zufall, uebernommen, n = np.random.default_rng(0), random.Random(0), 0, 0
        for _ in range(20):
            p = Partie()
            for _ in range(60):
                zuege = list(p.brett.legal_moves)
                if lage(p.brett)[0]:
                    break
                m = zufall.choice(zuege)
                b = p.brett.copy()
                b.push(m)
                B = [bild(b, fehler={chess.square_name(f): int(rng.integers(13)) for f in np.flatnonzero(rng.random(64) < .05)}, p=.8)
                     for _ in range(5)]
                e = p.beobachte(B)
                n += 1
                if e.status == "zug":
                    self.assertEqual(e.zug, m)
                    uebernommen += 1
                else:
                    p.bestaetige(m)
        self.assertGreater(uebernommen / n, 0.9)


class Korrektur(unittest.TestCase):
    """Alles, was ein Mensch in der App aendern darf."""

    def sitzung(self, *zuege, lesefehler=None, start=None):
        """lesefehler: {Nummer des Fotos: {Feld: falsche Klasse}}"""
        b, s = start.copy() if start else chess.Board(), Sitzung(start)
        s.lesungen["00"] = bild(b, 2, (lesefehler or {}).get(0))
        for i, z in enumerate(zuege, 1):
            for teil in z.split():
                b.push_san(teil)
            s.lesungen[f"{i:02}"] = bild(b, 2, (lesefehler or {}).get(i))
        s.auswerten()
        return s

    def zuege(self, s):
        return [z.san for z in s.zeilen[1:]]

    def test_ohne_korrektur(self):
        s = self.sitzung("e4", "e5", "Nf3")
        self.assertIsNone(s.halt)
        self.assertEqual(self.zuege(s), ["e4", "e5", "Nf3"])

    def test_frueher_zug_wirkt_auf_spaetere(self):
        """e4 wurde als e3 gelesen. Nach der Korrektur werden alle spaeteren Fotos neu ausgewertet."""
        s = self.sitzung("e4", "e5", "Nf3", lesefehler={1: {"e4": 0, "e3": 1}})
        self.assertEqual(self.zuege(s)[0], "e3")
        self.assertEqual(s.halt, "02")
        s.korrigiere("01", ["e4"])
        self.assertIsNone(s.halt)
        self.assertEqual(self.zuege(s), ["e4", "e5", "Nf3"])
        self.assertEqual([z.von_hand for z in s.zeilen], [False, True, False, False])
        self.assertIn("von Hand", s.pgn())
        s.entferne("01")
        self.assertEqual(s.halt, "02")

    def test_illegale_korrektur_aendert_nichts(self):
        s = self.sitzung("e4", "e5")
        for falsch in ("Ke2", "e2e5", "xyz", "e7e5"):
            with self.assertRaises(ValueError):
                s.korrigiere("01", [falsch])
        self.assertEqual(self.zuege(s), ["e4", "e5"])
        self.assertEqual(s.korrekturen, {})

    def test_spaetere_korrektur_wird_unmoeglich(self):
        s = self.sitzung("e4", "e5", "Bc4")
        s.korrigiere("03", ["Bc4"])
        s.korrigiere("01", ["d4"])
        self.assertIsNotNone(s.halt)
        self.assertEqual(s.korrekturen["03"], ["f1c4"])

    def test_verpasstes_foto(self):
        s = self.sitzung("e4", "e5 Nf3", "Nc6")
        self.assertEqual(s.halt, "02")
        s.korrigiere("02", ["e5", "Sf3"])
        self.assertIsNone(s.halt)
        self.assertEqual(self.zuege(s), ["e4", "e5 Nf3", "Nc6"])

    def test_kein_zug(self):
        s = self.sitzung("e4", lesefehler={1: {"a7": 0, "a6": 7}})
        self.assertIsNotNone(s.halt)
        s.korrigiere("01", [])
        self.assertIsNone(s.halt)
        self.assertEqual(len(s.partie.brett.move_stack), 0)

    def test_rochade_turm_zuerst(self):
        start = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        s = self.sitzung("Rf1", start=start)
        s.lesungen["02"] = bild(nach(start, "O-O"), 2)
        s.auswerten()
        self.assertEqual(s.zeilen[2].ergebnis.status, "korrektur")
        s.nimm_vorschlag("02", s.zeilen[2].ergebnis.vorschlaege[0])
        self.assertIsNone(s.halt)
        self.assertEqual(s.partie.brett.fen(), nach(start, "O-O").fen())

    def test_startstellung(self):
        s = self.sitzung("e4", lesefehler={0: {"d1": 6, "e1": 5}})
        self.assertEqual(s.halt, "00")
        s.start_ok = True
        s.auswerten()
        self.assertEqual(self.zuege(s), ["e4"])
        s.setze_start(chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w kq - 0 1"))
        self.assertIsNone(s.halt)
        with self.assertRaises(ValueError):
            s.setze_start(chess.Board("8/8/8/8/8/8/8/4K3 w - - 0 1"))

    def test_drehung(self):
        s = self.sitzung("e4")
        s.drehung = 0
        s.auswerten()
        self.assertEqual(s.halt, "00")
        s.drehung = 2
        s.auswerten()
        self.assertIsNone(s.halt)

    def test_ergebnis_von_hand(self):
        s = self.sitzung("e4")
        s.ergebnis = "0-1"
        self.assertIn('[Result "0-1"]', s.pgn())
        self.assertTrue(s.pgn().strip().endswith("0-1"))

    def test_speichern_und_laden(self):
        s = self.sitzung("e4", "e5", lesefehler={1: {"e4": 0, "e3": 1}})
        s.korrigiere("01", ["e4"])
        s.ergebnis = "1/2-1/2"
        neu = Sitzung.aus_dict(json.loads(json.dumps(s.als_dict())))
        neu.lesungen = s.lesungen
        neu.auswerten()
        self.assertEqual(neu.pgn(), s.pgn())

    def test_eingabe(self):
        b = chess.Board("r3k3/1P6/8/8/8/8/8/R3K1NR w KQ - 0 1")
        for text, uci in [("Nf3", "g1f3"), ("Sf3", "g1f3"), ("g1f3", "g1f3"), ("0-0-0", "e1c1"), ("bxa8=D", "b7a8q"), ("b8=S", "b7b8n")]:
            self.assertEqual(lies_eingabe(b, text).uci(), uci)
        with self.assertRaises(ValueError):
            lies_eingabe(b, "b7b8")


class LiveBilder(unittest.TestCase):
    """Ablauf der Live-Erkennung mit simulierten Lesungen, ohne Netze."""

    def setUp(self):
        from live import BrettNichtGefunden, Live

        class Leser:
            def lies(self, P):
                if P is None:
                    raise BrettNichtGefunden
                return P, dict(H=np.eye(3), ecken=np.zeros((4, 2)))

        import live
        self.alt, live.bk.oben_links_hell = live.bk.oben_links_hell, lambda d: True
        self.addCleanup(setattr, live.bk, "oben_links_hell", self.alt)
        self.live = Live(Leser(), Sitzung())

    def zeige(self, brett, **k):
        ja = self.live.verarbeite(bild(brett, 2, **k))
        if ja:
            self.live.uebernimm()
        return ja

    def test_partie(self):
        b = chess.Board()
        self.assertFalse(self.live.verarbeite(None))
        self.assertEqual(self.live.status, "suche")
        self.zeige(b)
        self.assertEqual(self.live.status, "bereit")
        self.live.uebernimm()
        for zug in ("e4", "d5", "exd5"):
            self.assertFalse(self.zeige(b))                         # nichts passiert
            b.push_san(zug)
            self.assertFalse(self.zeige(b))                         # erstes Bild: nur gemerkt
            self.assertTrue(self.live.nochmal)
            self.assertTrue(self.zeige(b))                          # zweites Bild: uebernommen
        self.assertEqual(self.live.sitzung.partie.brett.fen(), b.fen())

    def test_kurze_stoerung(self):
        """Ein Zug, der nur auf einem Bild zu sehen ist, wird nicht uebernommen."""
        b = chess.Board()
        self.zeige(b)
        self.live.uebernimm()
        self.zeige(nach(b, "e4"))
        self.zeige(b)
        self.assertFalse(self.zeige(nach(b, "e4")))
        self.assertFalse(self.zeige(nach(b, "d4")))
        self.assertEqual(len(self.live.sitzung.lesungen), 1)

    def test_illegal_wird_nicht_gespeichert(self):
        b = chess.Board()
        self.zeige(b)
        self.live.uebernimm()
        falsch = chess.Board("rnbqkbnr/pppppppp/8/8/R7/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1")
        for _ in range(3):
            self.assertFalse(self.zeige(falsch))
        self.assertIn("verstellt", self.live.text)
        self.assertEqual(len(self.live.sitzung.lesungen), 1)

    def test_ecken_reihenfolge(self):
        from live import Leser
        soll = [[10, 10], [90, 12], [95, 88], [8, 92]]
        leser = Leser(None)
        for r in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 2, 3, 0]):
            leser.setze_ecken([soll[i] for i in r])
            self.assertEqual(leser.ecken.tolist(), soll)


if __name__ == "__main__":
    unittest.main()
