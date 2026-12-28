"""App zur Partieverfolgung: live mit Kamera oder mit Fotos, Korrektur von Hand.   Start:  python3 -m streamlit run app.py"""
import base64
import json
import os
from datetime import datetime
from pathlib import Path

import chess
import chess.svg
import cv2
import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import bilderkennung as bk
from live import Leser, Live
from partie import ARTEN, FARBE, lage
from sitzung import ERGEBNISSE, Sitzung, san_liste

HIER = Path(__file__).parent
FOTOS = Path(os.environ.get("PARTIE_ORDNER", HIER / "meine_partie"))      # eigene Fotos
PARTIEN = Path(os.environ.get("PARTIEN_ORDNER", HIER / "partien"))         # Live-Partien, ein Ordner pro Partie
ORDNER = st.session_state.get("ordner", FOTOS)
MODELL = HIER / "modell.joblib"
kamera = components.declare_component("kamera", path=str(HIER / "kamera"))
SYMBOL = {"zug": "✅", "start": "✅", "kein_zug": "➖", "beendet": "🏁", "wartet": "⏳"}

st.set_page_config("Partie verfolgen", "♞", layout="wide")
st.markdown("""<style>
.st-key-brett, .st-key-brett div[data-testid="stVerticalBlock"], .st-key-brett div[data-testid="stHorizontalBlock"] {gap: 0;}
.st-key-brett div[data-testid="stHorizontalBlock"] {flex-wrap: nowrap;}
.st-key-brett div[data-testid="stColumn"] {min-width: 0; flex: 1 1 0;}
.st-key-brett div {width: 100%;}
.st-key-brett button {border-radius: 0; border: 0; width: 100%; height: 3.3rem; padding: 0; min-height: 0;}
.st-key-brett button p {font-size: 2.1rem; line-height: 1;}
.st-key-brett [data-testid="stCaptionContainer"] p {text-align: center; margin: 0; line-height: 1.6;}
[class*="st-key-hell_"] button {background: #eeeed2; color: #111;}
[class*="st-key-dunkel_"] button {background: #9fb886; color: #111;}
[class*="st-key-gewaehlt_"] button {background: #f6d94c; color: #111;}
[class*="st-key-neu_"] button {background: #f3e9a0; color: #111;}
.st-key-live div[data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
.st-key-live > div > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"], .st-key-live > div[data-testid="stLayoutWrapper"] > div > div[data-testid="stColumn"] {min-width: min(100%, 420px);}
.stMainBlockContainer {padding: 3.5rem 1.5rem 2rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ Laden und Speichern
@st.cache_resource
def modell(stand):
    return joblib.load(MODELL)


@st.cache_data(show_spinner=False)
def vorschau(pfad, stand):
    bild = Image.fromarray(bk.be.lade_bild(pfad))
    bild.thumbnail((900, 900))
    return bild


def stand_von(dateien):
    """Aendert sich das Modell oder ein Foto, wird neu gelesen."""
    return "|".join([str(MODELL.stat().st_mtime_ns)] + [f"{f.name}:{f.stat().st_mtime_ns}" for f in dateien])


def speichere_korrekturen():
    (ORDNER / "korrekturen.json").write_text(json.dumps(st.session_state.s.als_dict(), indent=1))


def lade():
    """Liest neue oder geaenderte Fotos. Bereits gelesene kommen aus lesungen.npz."""
    alt = np.load(ORDNER / "lesungen.npz") if (ORDNER / "lesungen.npz").exists() else {}
    s = Sitzung.aus_dict(json.loads((ORDNER / "korrekturen.json").read_text())) if (ORDNER / "korrekturen.json").exists() else Sitzung()
    neu, fotos = {}, bk.stellungen(ORDNER)
    balken = st.progress(0.0, "Fotos werden gelesen …")
    for i, (name, dateien) in enumerate(fotos.items()):
        stand = stand_von(dateien)
        if f"{name}/stand" in alt and str(alt[f"{name}/stand"]) == stand:
            P, hell = alt[f"{name}/P"], bool(alt[f"{name}/hell"])
        else:
            try:
                P, hell = bk.lies_stellung(modell(MODELL.stat().st_mtime_ns), dateien)
            except Exception as fehler:
                st.session_state.fehler = f"Foto {name}: Das Brett wurde nicht gefunden ({fehler}). Bitte ersetzen, dann «Fotos neu einlesen»."
                break
        neu |= {f"{name}/P": P, f"{name}/hell": hell, f"{name}/stand": stand}
        s.lesungen[name] = P
        if i == 0:
            s.hell = hell
        balken.progress((i + 1) / len(fotos), f"Foto {name}")
    balken.empty()
    np.savez(ORDNER / "lesungen.npz", **neu)
    s.auswerten()
    st.session_state.update(s=s, fotos=fotos, von=None, auswahl=s.halt or (s.zeilen[-1].name if s.zeilen else None))


def aendere(funktion, *args):
    """Fuehrt eine Korrektur aus, speichert sie und springt zur naechsten offenen Frage."""
    ss = st.session_state
    ss.von = None
    try:
        funktion(*args)
    except ValueError as fehler:
        ss.fehler = str(fehler)
        return
    speichere_korrekturen()
    ss.weiter = False
    ss.auswahl = ss.s.halt or ss.auswahl        # auch unveraendert neu setzen, sonst verliert die Liste die Markierung


def setze(**werte):
    for k, v in werte.items():
        setattr(st.session_state.s, k, v)
    st.session_state.s.auswerten()


# ------------------------------------------------------------------ Brett
def zeichne(brett, klick, neu=()):
    """Anklickbares Brett. Der Schluessel jedes Felds steuert seine Farbe."""
    reihen = range(8) if st.session_state.get("gedreht") else range(7, -1, -1)
    linien = range(7, -1, -1) if st.session_state.get("gedreht") else range(8)
    with st.container(key="brett"):
        for r in reihen:
            spalten = st.columns(9)
            for spalte, l in zip(spalten, linien):
                f = chess.square(l, r)
                figur = brett.piece_at(f)
                art = "gewaehlt" if st.session_state.von == f else "neu" if f in neu else "hell" if (r + l) % 2 else "dunkel"
                spalte.button(figur.unicode_symbol() + "\ufe0e" if figur else "\u2003", key=f"{art}_{chess.square_name(f)}",
                              on_click=klick, args=(f,))
            spalten[8].markdown(f"<div style='line-height:3.3rem;text-align:center;opacity:.6'>{r + 1}</div>", unsafe_allow_html=True)
        for spalte, l in zip(st.columns(9), linien):
            spalte.caption(chess.FILE_NAMES[l])


def klick_zug(f):
    ss = st.session_state
    z = ss.s.zeile(ss.auswahl)
    davor = z.zuege if ss.get("weiter") else []
    b = z.vorher.copy()
    for m in davor:
        b.push(m)
    figur = b.piece_at(f)
    if ss.von is None or (figur and figur.color == b.turn and f != ss.von):
        ss.von = f if figur else None
        return
    von, ss.von = ss.von, None
    if von == f:
        return
    zug = chess.Move(von, f)
    if b.piece_type_at(von) == chess.PAWN and chess.square_rank(f) in (0, 7):
        zug.promotion = 1 + ARTEN.index(ss.umwandlung)
    aendere(ss.s.korrigiere, z.name, davor + [zug])


def klick_start(f):
    ss = st.session_state
    if ss.figur == "leer":
        ss.entwurf.remove_piece_at(f)
    else:
        ss.entwurf.set_piece_at(f, chess.Piece.from_symbol(ss.figur))


def uebernimm_start():
    ss = st.session_state
    b = ss.entwurf.copy()
    b.turn = ss.amzug == "Weiss"
    # Rochade gilt als erlaubt, wo Koenig und Turm auf ihren Ausgangsfeldern stehen
    b.castling_rights = chess.BB_A1 | chess.BB_H1 | chess.BB_A8 | chess.BB_H8
    b.castling_rights = b.clean_castling_rights()
    b.ep_square = None
    b.clear_stack()
    aendere(ss.s.setze_start, b)


def eingabe():
    ss = st.session_state
    text = ss.text.replace(",", " ").split()
    ss.text = ""
    if text:
        aendere(ss.s.korrigiere, ss.auswahl, text)


# ------------------------------------------------------------------ Live
def oeffne(ordner):
    ss = st.session_state
    for k in ("s", "live", "fotos", "auswahl", "entwurf"):
        ss.pop(k, None)
    ss.ordner = ordner


def neue_partie():
    ordner = PARTIEN / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ordner.mkdir(parents=True)
    oeffne(ordner)


def sichere_bild():
    """Haengt das aktuelle Kamerabild an die Partie an und speichert Bild und Lesung."""
    ss = st.session_state
    live = ss.live
    name = live.uebernimm()
    datei = ORDNER / f"{name}.jpg"
    cv2.imwrite(str(datei), cv2.cvtColor(live.bild, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    ss.fotos[name] = [datei]
    alt = dict(np.load(ORDNER / "lesungen.npz")) if (ORDNER / "lesungen.npz").exists() else {}
    np.savez(ORDNER / "lesungen.npz", **alt | {f"{name}/P": live.sitzung.lesungen[name], f"{name}/hell": bk.oben_links_hell(live.d),
                                               f"{name}/stand": stand_von([datei])})
    speichere_korrekturen()
    ss.auswahl = live.sitzung.halt or name
    return name


def beginne():
    """Ein Mensch hat die Startstellung geprueft."""
    st.session_state.s.start_ok = True
    sichere_bild()


def beantworte(zug):
    ss = st.session_state
    if ss.live.probe is not None and ss.live.probe.status == "korrektur" and not ss.s.halt:
        sichere_bild()
    aendere(ss.s.nimm_vorschlag, ss.s.halt, zug)
    ss.live.status, ss.live.text = "zug", "Übernommen."


def zurueck():
    """Entfernt das letzte Bild samt Zug. Die Figur muss auch auf dem Brett zurueck."""
    ss = st.session_state
    name = list(ss.s.lesungen)[-1]
    ss.s.lesungen.pop(name)
    ss.s.korrekturen.pop(name, None)
    for f in ss.fotos.pop(name):
        f.unlink()
    ss.s.auswerten()
    ss.live.kandidat = None
    ss.live.status, ss.live.text = "kein_zug", "Letzter Zug entfernt. Bitte die Figur auch auf dem Brett zurückstellen."
    speichere_korrekturen()


def von_hand():
    """Haelt das aktuelle Bild fest und wechselt zur Korrektur."""
    ss = st.session_state
    if not ss.s.halt:
        ss.live.kandidat = None
        ss.auswahl = sichere_bild()
    else:
        ss.auswahl = ss.s.halt
    ss.ansicht = "Fotos und Korrektur"


@st.fragment
def live_seite():
    ss = st.session_state
    if "live" not in ss:
        ss.live = Live(Leser(modell(MODELL.stat().st_mtime_ns)), ss.s)
        ss.quittung = 0
    live = ss.live
    live.sitzung = ss.s             # nach «Fotos neu einlesen» ein neues Objekt
    with st.container(key="live"):
        links, rechts = st.columns([1.7, 1])
    with links:
        f, e = live.ueberlagerung()
        wert = kamera(quittung=ss.quittung, figuren=f, ecken=e, nochmal=live.nochmal, key="kamera", default=None)
        if wert and wert["id"] > ss.quittung:
            bild = cv2.imdecode(np.frombuffer(base64.b64decode(wert["bild"].split(",")[1]), np.uint8), cv2.IMREAD_COLOR)
            bild = cv2.cvtColor(bild, cv2.COLOR_BGR2RGB)
            if wert["ecken"]:
                h, w = bild.shape[:2]
                live.leser.setze_ecken(None if wert["ecken"] == "auto" else np.array(wert["ecken"]) * [w, h])
            if live.verarbeite(bild):
                sichere_bild()
            ss.quittung = wert["id"]
            st.rerun(scope="fragment")
        st.caption("Grüner Rahmen: gefundenes Spielfeld. Er muss genau auf dem Rand der 64 Felder liegen, sonst «Ecken setzen». "
                   "Kreise: erkannte Figuren, orange = unsicher.")
    s = ss.s
    with rechts:
        if not live.laeuft:
            st.subheader("Startstellung")
            (st.success if live.status == "bereit" else st.info if live.status == "suche" else st.warning)(live.text.replace("\n", "  \n"))
            if live.status in ("bereit", "startfehler"):
                st.button("Partie starten" if live.status == "bereit" else "Die Stellung stimmt trotzdem, Partie starten", type="primary",
                          on_click=beginne, width="stretch")
            return
        ende, stand = lage(s.partie.brett)
        zug = s.partie.brett.peek() if s.partie.brett.move_stack else None
        st.subheader(("🏁 " if ende else "") + stand)
        text = {"pruefe": "Zug gesehen, wird bestätigt …", "kein_zug": live.text if live.text.startswith("Letzter") else "Wartet auf den nächsten Zug.",
                "beendet": "Partie beendet."}.get(live.status, live.text)
        (st.success if live.status == "zug" else st.warning if live.status in ("frage", "passt_nicht", "unsicher", "korrektur") else st.info)(text)
        e = s.zeile(s.halt).ergebnis if s.halt else live.probe if live.status == "korrektur" else None
        if e and e.vorschlaege:
            basis = s.partie.brett.copy()
            if e.status == "korrektur":
                basis.pop()
            for spalte, m in zip(st.columns(len(e.vorschlaege)), e.vorschlaege):
                spalte.button(san_liste(basis, [m])[0], key=f"live_{m}", type="primary", width="stretch", on_click=beantworte, args=(m,))
        st.image(chess.svg.board(s.partie.brett, lastmove=zug, orientation=not ss.get("gedreht"), size=420), width="stretch")
        a, b = st.columns(2)
        a.button("Letzten Zug entfernen", on_click=zurueck, disabled=len(s.lesungen) < 2, width="stretch")
        if b.button("Von Hand eingeben", width="stretch", disabled=live.d is None):
            ss.wechsel = True
            st.rerun()
        zuege = [san for z in s.zeilen for san in (san_liste(z.vorher, z.zuege))]
        weiss = s.start.turn
        st.write(" ".join((f"**{(i + (0 if weiss else 1)) // 2 + 1}.** " if (i % 2 == 0) == weiss else "") + z for i, z in enumerate(zuege)))


# ------------------------------------------------------------------ Seite
ss = st.session_state
ORDNER.mkdir(parents=True, exist_ok=True)
if not MODELL.exists():
    st.error("Es fehlt das Modell. Zuerst Abschnitt 2 in partie_verfolgen.ipynb ausführen.")
    st.stop()

if ss.pop("wechsel", False):
    von_hand()
with st.sidebar:
    st.radio("Ansicht", ["Live mit Kamera", "Fotos und Korrektur"], key="ansicht")
    st.button("Neue Live-Partie", on_click=lambda: (neue_partie(), ss.update(ansicht="Live mit Kamera")), width="stretch", type="primary")
    alle = [FOTOS] + sorted(PARTIEN.glob("*/"), reverse=True)
    wahl = st.selectbox("Partie", alle, index=alle.index(ORDNER) if ORDNER in alle else 0,
                        format_func=lambda p: "Eigene Fotos" if p == FOTOS else p.name)
    if wahl != ORDNER:
        oeffne(wahl)
        st.rerun()
    st.header("Fotos")
    st.caption("Ein Foto pro Halbzug, das erste zeigt die Startstellung. Reihenfolge nach Dateiname.")
    dateien = st.file_uploader("Fotos hinzufügen", ["jpg", "jpeg", "png", "heic", "heif"], accept_multiple_files=True)
    if st.button("Hinzugefügte Fotos speichern", disabled=not dateien, width="stretch"):
        vorhanden = [d.name for d in dateien if (ORDNER / Path(d.name).name).exists()]
        if vorhanden:
            ss.fehler = "Diese Namen gibt es schon, nichts wurde gespeichert: " + ", ".join(vorhanden)
        else:
            for d in dateien:
                (ORDNER / Path(d.name).name).write_bytes(d.getvalue())
            lade()
    if st.button("Fotos neu einlesen", width="stretch"):
        lade()
    st.checkbox("Brett aus Sicht von Schwarz", key="gedreht")

if "s" not in ss:
    lade()
s = ss.s
if ss.ansicht == "Live mit Kamera":
    if ORDNER.parent != PARTIEN:
        st.title("Partie live verfolgen")
        st.write("Die Kamera schaut von oben auf das Brett und bleibt fest stehen. Jeder Zug wird erkannt, sobald keine Hand mehr im Bild ist.")
        st.button("Live-Partie beginnen", type="primary", on_click=neue_partie)
    else:
        live_seite()
    st.stop()
st.title("Partie verfolgen")
if ss.get("fehler"):
    st.error(ss.pop("fehler"))
if not s.zeilen:
    st.info(f"Noch keine Fotos. Links hinzufügen oder in den Ordner «{ORDNER.name}» legen.")
    st.stop()
if s.halt:
    st.warning(f"Foto {s.halt} braucht eine Antwort.")
else:
    st.success(lage(s.partie.brett)[1])

links, mitte, rechts = st.columns([1.1, 1.5, 1.4])
with links:
    st.subheader("Züge")
    namen = [z.name for z in s.zeilen]
    if ss.auswahl not in namen:
        ss.auswahl = namen[-1]

    def beschrifte(n):
        z = s.zeile(n)
        text = "Startstellung" if n == namen[0] else z.san or {"kein_zug": "kein Zug", "beendet": "Partie beendet"}.get(z.ergebnis.status, "offen")
        return f"{SYMBOL.get(z.ergebnis.status, '❓')} {n}: {text}" + (" ✏️" if z.von_hand else "")

    with st.container(height=560):
        st.radio("Foto", namen, format_func=beschrifte, key="auswahl", label_visibility="collapsed",
                 on_change=lambda: ss.update(von=None, weiter=False))

z = s.zeile(ss.auswahl)
erstes = z.name == namen[0]
with rechts:
    st.subheader(f"Foto {z.name}")
    for f in ss.fotos[z.name]:
        st.image(vorschau(f, f.stat().st_mtime_ns))

with mitte:
    if erstes:
        st.subheader("Startstellung")
        st.write(z.ergebnis.text.replace("\n", "  \n"))
        if z.ergebnis.status == "startfehler":
            st.button("Die Stellung stimmt trotzdem", type="primary", on_click=aendere, args=(lambda: setze(start_ok=True),))
        if st.toggle("Startstellung ändern", key="bearbeiten"):
            if "entwurf" not in ss:
                ss.entwurf = s.start.copy()
            zeichen = {"leer": "leer"} | {p: chess.Piece.from_symbol(p).unicode_symbol() for p in "PNBRQKpnbrqk"}
            st.radio("Figur wählen, dann Felder anklicken", list(zeichen), format_func=zeichen.get, key="figur", horizontal=True)
            zeichne(ss.entwurf, klick_start)
            st.radio("Am Zug", ["Weiss", "Schwarz"], index=0 if s.start.turn else 1, key="amzug", horizontal=True)
            a, b = st.columns(2)
            a.button("Übernehmen", type="primary", on_click=uebernimm_start, width="stretch")
            b.button("Grundstellung", on_click=lambda: ss.update(entwurf=chess.Board()), width="stretch")
        else:
            ss.pop("entwurf", None)
            zeichne(s.start, lambda f: None)
        wahl = ["auto", 0, 1, 2, 3]
        st.selectbox("Drehung des Fotos", wahl, index=0 if s.drehung is None else 1 + s.drehung, key="drehung",
                     format_func=lambda k: f"automatisch ({s.startpruefung.drehung * 90}°)" if k == "auto" else f"{k * 90}°",
                     on_change=lambda: aendere(lambda: setze(drehung=None if ss.drehung == "auto" else ss.drehung)))
    elif z.ergebnis.status in ("wartet", "beendet"):
        st.subheader("Stellung")
        st.write(z.ergebnis.text)
        zeichne(z.vorher, lambda f: None)
    else:
        weiter = ss.get("weiter") and z.zuege
        brett = z.vorher.copy()
        for m in z.zuege if weiter else []:
            brett.push(m)
        st.subheader(f"{FARBE[brett.turn]} am Zug")
        st.write(z.ergebnis.text)
        if z.ergebnis.vorschlaege:
            basis = z.vorher
            if z.ergebnis.status == "korrektur":
                basis = z.vorher.copy()
                basis.pop()
            for spalte, m in zip(st.columns(len(z.ergebnis.vorschlaege)), z.ergebnis.vorschlaege):
                spalte.button(san_liste(basis, [m])[0], key=f"vorschlag_{m}", type="primary", width="stretch",
                              on_click=aendere, args=(s.nimm_vorschlag, z.name, m))
        st.caption("Zug ändern: Figur anklicken, dann Zielfeld. Gezeigt wird die Stellung **vor** dem Zug.")
        zeichne(brett, klick_zug, [] if weiter else [f for m in z.zuege for f in (m.from_square, m.to_square)])
        st.text_input("Oder eintippen, mehrere Züge mit Leerzeichen (Sf3, Nf3, O-O, e8=D)", key="text", on_change=eingabe)
        a, b = st.columns(2)
        a.button("Kein Zug auf diesem Foto", on_click=aendere, args=(s.korrigiere, z.name, []), width="stretch")
        b.button("Korrektur zurücknehmen", disabled=z.name not in s.korrekturen, on_click=aendere, args=(s.entferne, z.name), width="stretch")
        a.selectbox("Umwandlung in", ARTEN[4:0:-1], key="umwandlung")
        b.checkbox("Weiteren Zug anhängen", key="weiter", disabled=not z.zuege, help="Wenn ein Foto fehlt und zwei Züge gespielt wurden.")

with links:
    st.selectbox("Ergebnis", ERGEBNISSE, index=ERGEBNISSE.index(s.ergebnis), key="ergebnis", format_func=lambda e: "automatisch" if e == "*" else e,
                 on_change=lambda: aendere(lambda: setze(ergebnis=ss.ergebnis)), help="Zum Beispiel nach Aufgabe oder vereinbartem Remis.")
    st.download_button("PGN herunterladen", s.pgn(Event="Meine Partie"), "partie.pgn", width="stretch", disabled=s.halt is not None)
    st.caption(f"{sum(z.von_hand for z in s.zeilen)} von {len(s.zeilen)} Fotos von Hand bestätigt oder korrigiert (✏️)")
