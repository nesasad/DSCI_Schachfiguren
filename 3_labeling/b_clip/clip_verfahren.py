"""Verfahren aus a_clip_labeling.ipynb als Modul, damit andere Notebooks es verwenden koennen.

Unveraendert uebernommen: Ansichten, Texte, Merkmale, Ausgleich, EM und das Abtrennen der Nachbarfigur.
Position, Startstellung und Schachregeln kommen nicht vor.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoProcessor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "archiv" / "partie-verfolgen"))
import bilderkennung as bk

CLIP_FARBE = "google/siglip2-base-patch16-256"
CLIP_ART = "google/siglip2-so400m-patch14-384"
DINO = "facebook/dinov2-base"
PAD = 127


def quadrat(b, px):
    n = int(max(b.shape[:2]) * 1.12)
    q = np.full((n, n, 3), PAD, np.uint8)
    o, l = (n - b.shape[0]) // 2, (n - b.shape[1]) // 2
    q[o:o + b.shape[0], l:l + b.shape[1]] = b
    return cv2.resize(q, (px, px), interpolation=cv2.INTER_AREA if n > px else cv2.INTER_CUBIC)


def maske(x):
    m = x[..., 4] > 0
    return m if m.sum() >= 20 else x[..., 3] > 0


def farbe(x, px):
    m = maske(x)
    z, s = np.where(m)
    w = np.s_[z.min():z.max() + 1, s.min():s.max() + 1]
    return quadrat(np.where(m[w][..., None], 255 * (x[w][..., :3] / 255) ** .7, PAD).astype(np.uint8), px)


def kontrast(x, px, nur_kopf=False):
    _, l, st, _ = cv2.connectedComponentsWithStats(maske(x).astype(np.uint8))
    m = l == 1 + st[1:, 4].argmax()                         # groesster zusammenhaengender Fleck
    z, s = np.where(m)
    unten = z.max() + 1
    if nur_kopf:                                            # oberes Quadrat, so hoch wie die Figur breit ist
        unten = min(unten, z.min() + int(.95 * (s.max() + 1 - s.min())))
    w = np.s_[z.min():unten, s.min():s.max() + 1]
    g = cv2.cvtColor(x[..., :3], cv2.COLOR_RGB2GRAY)[w].astype(float)
    a, b = np.percentile(g[m[w]], [2, 98])
    g = np.where(m[w], 60 + 180 * np.clip((g - a) / max(b - a, 8), 0, 1), PAD)
    return quadrat(np.repeat(g.astype(np.uint8)[..., None], 3, 2), px)


ANSICHT = {"farbe": farbe, "kontrast": kontrast, "kopf": lambda x, px: kontrast(x, px, True)}


TEXT_FARBE = {
    "leer": ["an empty chess square", "a plain empty square of a chessboard with no piece on it", "a blank flat surface"],
    "schwarz": ["a black chess piece", "a photo of a black plastic chess piece", "a dark chess figure"],
    "weiss": ["a white chess piece", "a photo of a white plastic chess piece", "a light chess figure"],
}
TEXT_ART = {
    "bauer": ["a pawn chess piece with a smooth round ball head", "a chess pawn, plain smooth sphere on a round base",
              "a pawn seen from above, a smooth shiny ball", "a small short chess pawn with a round ball head",
              "a pawn chess piece, small and simple, with a smooth sphere on top", "a small pawn with a plain round head and a wide base"],
    "springer": ["a knight chess piece shaped like a horse head", "a chess knight, a horse with muzzle and mane",
                 "a horse head chess piece seen from above", "a chess knight with a curved horse neck and muzzle",
                 "a knight chess piece, a horse head on a round base", "a horse-shaped knight with ears and a snout"],
    "laeufer": ["a bishop chess piece with a diagonal slit cut into its rounded head", "a chess bishop with a notch in its pointed head",
                "a bishop seen from above, an oval dome with a cut", "a slender chess bishop with a collar ring and a slit in its oval head",
                "a bishop chess piece with a rounded head cut by a diagonal notch", "a bishop with rings around its neck and a teardrop-shaped head with a cut"],
    "turm": ["a rook chess piece, a round tower with a smooth circular rim and a small knob in the middle",
             "a chess rook with a flat round disc top and a plain smooth edge", "a rook seen from above, a plain round disc with a small ball in the center",
             "a short squat chess rook with a thick body and a flat round top", "a rook chess piece, a short wide castle tower with a flat top",
             "a stocky rook, low and wide, with a drum-shaped head"],
    "dame": ["a queen chess piece with a scalloped wavy crown rim and a small knob in the middle", "a chess queen with a crown with a jagged, notched edge",
             "a queen seen from above, a gear-shaped or flower-shaped disc with a small ball in the center",
             "a tall slender chess queen with a collar ring below a wide scalloped crown",
             "a queen chess piece, tall and slim, with a flower-shaped crown and rings around its neck", "a tall queen with a thin waist, a collar and a gear-shaped crown"],
    "koenig": ["a king chess piece with a cross on top", "a chess king with a flat round top and a raised bar across it",
               "a king seen from above, a round disc with a small rectangular block on top", "a tall slender chess king with a collar ring and a cross on top",
               "a king chess piece, tall and slim, with a cross on its flat round head", "a tall king with a thin waist, a collar and a raised bar on top"],
}
FARBEN, ARTEN = np.array(list(TEXT_FARBE)), np.array(list(TEXT_ART))
KLASSEN = ["leer"] + [f"{f}_{a}" for f in FARBEN[1:] for a in ARTEN]


def einheit(o):
    return F.normalize((o if torch.is_tensor(o) else o.pooler_output).float(), dim=-1)


@torch.no_grad()
def text_merkmale(modell, texte):
    netz, worte = AutoModel.from_pretrained(modell).eval(), AutoProcessor.from_pretrained(modell)
    def je(saetze):
        t = worte(text=saetze, return_tensors="pt", padding="max_length", max_length=64)
        return einheit(einheit(netz.get_text_features(input_ids=t["input_ids"])).mean(0))
    return torch.stack([je(s) for s in texte.values()]).numpy()


@torch.no_grad()
def bild_merkmale(modell, bilder, ansicht):
    netz = AutoModel.from_pretrained(modell).to(bk.DEVICE, bk.TYP).eval()
    dino = "dinov2" in modell
    px = 224 if dino else netz.config.vision_config.image_size
    mittel, streu = (bk.MITTEL, bk.STREU) if dino else (.5, .5)
    aus = []
    for i in range(0, len(bilder), 32):
        b = np.stack([ANSICHT[ansicht](x, px) for x in bilder[i:i + 32]])
        t = ((torch.tensor(b).to(bk.DEVICE).permute(0, 3, 1, 2).float() / 255 - mittel) / streu).to(bk.TYP)
        if dino:
            h = netz(pixel_values=t).last_hidden_state.float()
            e = F.normalize(torch.cat([F.normalize(h[:, 0], dim=1), F.normalize(h[:, 1:].mean(1), dim=1)], 1), dim=1)
        else:
            e = einheit(netz.get_image_features(pixel_values=t))
        aus.append(e.cpu().numpy())
    return np.concatenate(aus)


def weich(z, schaerfe=1.0):
    e = np.exp(schaerfe * (z - z.max(1, keepdims=True)))
    return e / e.sum(1, keepdims=True)


def text_wert(s, m):
    """Aehnlichkeiten s (Bilder x Klassen) ohne die Vorliebe des Modells. Geschaetzt nur auf den Bildern m."""
    t, mitte, streuung = s[m], s[m].mean(0), s[m].std(0)
    for _ in range(20):
        q = weich((t - mitte) / streuung, 2)
        mitte = ((q.T @ t) / (q.sum(0)[:, None] + 1e-6)).mean(0)
    return (s - mitte) / streuung


def em(Z, E, m, dim=40, anker=2.0, glatt=0.3, runden=30):
    """Verfeinert die Textwerte Z mit den Bildmerkmalen E. Gelernt wird nur auf den Bildern m."""
    dim = min(dim, m.sum() - 1)
    P = PCA(dim, random_state=0).fit(E[m]).transform(E)
    U = np.log(weich(Z, 3) + 1e-9)
    Q, x = weich(Z, 3)[m], P[m]
    for _ in range(runden):
        n = Q.sum(0) + 1e-6
        M = Q.T @ x / n[:, None]
        V = sum(((x - M[k]) * Q[:, [k]]).T @ (x - M[k]) for k in range(len(M))) / len(x)
        V = (1 - glatt) * V + glatt * np.eye(dim) * np.trace(V) / dim
        inv = np.linalg.inv(V)
        wert = lambda p: -.5 * np.stack([np.einsum("ij,jk,ik->i", p - k, inv, p - k) for k in M], 1)
        Q = weich(wert(x) + anker * U[m])
    return weich(wert(P) + anker * U)


def lerne(E, y):
    return LogisticRegression(C=100, max_iter=500, class_weight="balanced").fit(E, y)


def trenne_nachbarn(v):
    """Zieht Nachbarmasken ab, die in der eigenen Maske stecken. Rueckgabe: neue Masken und die geaenderten Felder."""
    werte = v["m"].astype(np.float32)
    M = werte > 0
    gross = M.sum((1, 2))
    neu, geaendert = werte.copy(), np.zeros(64, bool)
    for i in range(64):
        r, c = divmod(i, 8)
        weg = np.zeros(M.shape[1:], bool)
        for j in [8 * a + b for a in range(max(r - 1, 0), min(r + 2, 8)) for b in range(max(c - 1, 0), min(c + 2, 8)) if (a, b) != (r, c)]:
            beide = (M[i] & M[j]).sum()
            if v["gefunden"][j] and gross[j] >= 30 and beide > .7 * gross[j] and beide < .8 * (M[i] | M[j]).sum():
                weg |= M[j]
        n, l, st, _ = cv2.connectedComponentsWithStats((M[i] & ~weg).astype(np.uint8))
        if weg.any() and n > 1:
            rest = l == 1 + st[1:, 4].argmax()              # groesster Fleck, der uebrig bleibt
            neu[i] = np.where(rest, np.abs(werte[i]) + .1, -np.abs(werte[i]) - .1)
            geaendert[i] = True
    return dict(v, m=neu), geaendert
