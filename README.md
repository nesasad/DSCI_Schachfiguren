# DSCI_Schachfiguren

Schachfiguren auf Fotos eines echten Bretts erkennen: Jedes der 64 Felder wird einer von 13 Klassen zugeordnet.

| Ordner | Inhalt |
|---|---|
| `schachbretter/` | Die 106 Originalfotos |
| `1-bilderhebung/` | Auswertung der fotografierten Stellungen |
| `2-objektextraktion/` | Erster Versuch mit dem Helligkeitsschwellwert |
| `3-figurenextraktion/` | Brett finden, entzerren, Figuren ausschneiden, geprüfte Labels |
| `4-clustering/` | Felder mit DINOv2 gruppieren, vor und nach der Korrektur des Zuschnitts |
| `5-clip-labeling/` | Alle 6784 Felder mit CLIP labeln, von Hand prüfen, Modell trainieren |
| `6-training/` | Training des neuronalen Netzes (Kaggle) |
| `7-evaluation/` | Evaluation des neuronalen Netzes (Kaggle) |
| `partie-verfolgen/` | Anwendung: Partie mit der Kamera verfolgen. Braucht `3-figurenextraktion/` |
| `bericht/` | Aktueller Projektbericht |
| `archiv/` | Frühere Versionen und verworfene Versuche |
