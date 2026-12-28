# DSCI_Schachfiguren

Schachfiguren auf Fotos eines echten Bretts erkennen: Jedes der 64 Felder wird einer von 13 Klassen zugeordnet.

## Projekt

| Ordner | Inhalt |
|---|---|
| `schachbretter/` | Die 106 Originalfotos |
| `1_bilderhebung/` | Auswertung der fotografierten Stellungen |
| `2_figurenextraktion/` | Brett finden, entzerren, Figuren ausschneiden, geprüfte Labels |
| `3_labeling/1_clustering/` | Felder mit DINOv2 gruppieren, vor und nach der Korrektur des Zuschnitts |
| `3_labeling/2_clip/` | Alle 6784 Felder mit CLIP labeln, von Hand prüfen, Modell trainieren |
| `4_training/` | Training des neuronalen Netzes (Kaggle) |
| `5_evaluation/` | Evaluation des neuronalen Netzes (Kaggle) |
| `bericht/` | Aktueller Projektbericht |
| `archiv/` | Frühere Versionen und verworfene Versuche |

## Optional: App

`partie-verfolgen/` gehört nicht zur Aufgabenstellung. Die App verfolgt eine Partie mit der Kamera und zeigt eine Alternative zum neuronalen Netz. Sie braucht `2_figurenextraktion/`. Das CLIP-Labeling verwendet daraus `bilderkennung.py`.
