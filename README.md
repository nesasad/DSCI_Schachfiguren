# DSCI_Schachfiguren

Schachfiguren auf Fotos eines echten Bretts erkennen: Jedes der 64 Felder wird einer von 13 Klassen zugeordnet.

## Projekt

Die Zahl steht für den Arbeitsschritt, der Buchstabe für ein Verfahren oder einen Teilschritt darin. Jeder Unterordner enthält alles, was zusammengehört.

| Ordner | Inhalt |
|---|---|
| `1_bilderhebung/` | Zählung der fotografierten Stellungen, in `schachbretter/` die 106 Originalfotos |
| `2_figurenextraktion/a_hough/` | Brett mit Hough-Linien finden, entzerren, 64 Felder ausschneiden |
| `2_figurenextraktion/b_aufrecht/` | Figuren aufrecht und mit Maske ausschneiden |
| `2_figurenextraktion/c_quader/` | Figuren mit 3D-Quader ausschneiden und freistellen, geprüfte Labels der Auswahl |
| `2_figurenextraktion/d_vergleich/` | Alle Zuschnitte mit denselben Trainingsfotos vergleichen |
| `3_labeling/a_clustering/` | Felder mit DINOv2 gruppieren, vor und nach der Korrektur des Zuschnitts |
| `3_labeling/b_clip/` | Alle 6784 Felder mit CLIP labeln, von Hand prüfen, Modell trainieren. Ergebnis: `labels_final.csv` |
| `4_training/a_cnn/` | Daten vorbereiten und neuronales Netz trainieren (Kaggle) |
| `4_training/b_yolo/` | Versuch mit YOLO |
| `5_evaluation/` | Evaluation des neuronalen Netzes (Kaggle) |
| `bericht/` | Aktueller Projektbericht |
| `archiv/` | Frühere Versionen und verworfene Versuche |

## Optional: App

`archiv/partie-verfolgen/` gehört nicht zur Aufgabenstellung. Die App verfolgt eine Partie mit der Kamera und zeigt eine Alternative zum neuronalen Netz. Sie braucht `2_figurenextraktion/a_hough/` und `c_quader/`. Das CLIP-Labeling verwendet daraus `bilderkennung.py`.
