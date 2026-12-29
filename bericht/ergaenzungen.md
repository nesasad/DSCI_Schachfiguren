# Ergänzungen zum Projektbericht

Diese Datei sammelt laufend, was im Bericht V6 noch fehlt oder angepasst werden muss. Der Word-Bericht wird dadurch nicht verändert. Die Texte in den Abschnitten 1 bis 4 sind für die Übernahme in den Bericht geschrieben, die Abschnitte 5 und 6 sind nur für die eigene Arbeit.

## 1. Korrekturen an bestehenden Kapiteln

### Kapitel 2, Bilderhebung

Bisher: «Beim Aufstellen wurde darauf geachtet, dass keine Figur eine andere verdeckt und alle gut erkennbar bleiben.»

Das trifft nicht auf alle Fotos zu. Auf IMG_5174 ragt der König vor den Läufer, auf IMG_5242 die Dame vor einen Bauern. Vorschlag:

> Beim Aufstellen wurde darauf geachtet, dass die Figuren gut erkennbar bleiben. Auf schräg aufgenommenen Fotos ragen hohe Figuren trotzdem teilweise vor die Figur auf dem Nachbarfeld.

### Kapitel 4.2, letzter Absatz

Bisher: «Für das Training werden deshalb die aus der Stellung abgeleiteten Labels verwendet. Das ist hier möglich, weil jede Stellung selbst aufgebaut wurde. Bei Fotos fremder Partien ohne Notation müssten die Figuren einzeln beschriftet werden.»

Die Trainingslabels stammen inzwischen aus der Prüfung von Hand. Vorschlag:

> Die Figuren wurden deshalb mit einem zweiten Verfahren vorbeschriftet und danach von Hand geprüft (Kapitel 4.3). Die bekannte Stellung jedes Fotos dient als unabhängige Kontrolle.

### Figurenextraktion, Vergleich der Zuschnitte

Vorschlag für einen zusätzlichen Absatz mit Tabelle (Nummer beim Einfügen vergeben). Notebook: figurenextraktion_quader.ipynb, Abschnitt 11.

> Die Zuschnitte wurden unter gleichen Bedingungen verglichen. Training: alle 102 Fotos auf dem Marmortisch. Kontrolle: die vier Parkettfotos mit anderer Stellung. Klassifikator: logistische Regression auf DINOv2-Merkmalen. Freigestellt wurden am meisten Figuren erkannt. Der Vorsprung auf den aufrechten Zuschnitt mit Maske beträgt sieben Figuren und blieb bei allen geprüften Einstellungen des Klassifikators bestehen. Weil die Kontrolle nur eine Stellung umfasst, ist das ein Hinweis und kein Beweis.

| Zuschnitt | Training mit 821 Feldern | Training mit 6528 Feldern |
|---|---|---|
| Feld (Hough) | 64.1 % | 69.5 % |
| Aufrecht mit Maske | 83.6 % | 85.2 % |
| Quader, Raum der Figur | 63.3 % | 62.5 % |
| Quader, freigestellt | 88.3 % | 90.6 % |

## 2. Beschriftung mit CLIP und Prüfung von Hand (neues Kapitel 4.3)

Notebooks: clip_labeling.ipynb, alle_figuren_labeln.ipynb

Im dritten Versuch wurden die Klassen als Text beschrieben, zum Beispiel «a pawn chess piece with a smooth round ball head». Das Modell SigLIP 2, das nach dem CLIP-Prinzip arbeitet, vergleicht jedes Bild mit diesen Texten. Vorher stellt SAM 2 die Figur frei, damit die Feldfarbe das Ergebnis nicht beeinflusst. Weil das Modell einzelne Beschreibungen bei jedem Bild bevorzugt, wird diese Vorliebe geschätzt und abgezogen. Ein EM-Verfahren sorgt danach dafür, dass ähnlich aussehende Bilder dasselbe Label erhalten.

Gemessen wurde an einer Auswahl von 1040 Feldern aus den 102 Fotos auf dem Marmortisch und an allen 256 Feldern der vier Parkettfotos. Die Parkettfotos wurden in diesem Versuch nicht zum Lernen verwendet. Sie sind trotzdem kein Testset, weil sie während der Entwicklung mehrmals ausgewertet wurden. Das Schülermodell ist eine logistische Regression auf DINOv2-Merkmalen, die nur mit den CLIP-Labels trainiert wurde (Tabelle 3).

Tabelle 3: Richtig beschriftete Figuren (Farbe und Art)

| Verfahren | Marmor, 562 Figuren | Parkett, 128 Figuren |
|---|---|---|
| Nur Text | 71.0 % | 78.1 % |
| Text mit Ausgleich | 81.0 % | 79.7 % |
| Text mit Ausgleich und EM | 94.5 % | nicht gemessen |
| Schülermodell mit CLIP-Labels | nicht gemessen | 93.0 % |
| Schülermodell mit Labels von Hand | nicht gemessen | 91.4 % |

Zwischen den beiden Schülermodellen liegen zwei Figuren. Daraus lässt sich kein Vorsprung ableiten. Die häufigste Verwechslung auf den Marmorfotos betrifft neun weisse Türme, die als Dame beschriftet wurden. Der Turm hat bei diesem Set keine Zinnen, sondern eine leicht gewellte Scheibe mit Knopf, und gleicht von oben der Dame. Die Texte und Einstellungen wurden auf den Marmorfotos verglichen, die Werte in dieser Spalte sind deshalb eher zu günstig.

Anschliessend wurden alle 6784 Felder vorbeschriftet und von Hand geprüft. Von den 3392 Figuren hatte CLIP 3160 richtig vorgeschlagen (93.2 %), von den ebenso vielen leeren Feldern 3389. Die Prüfung lief in zwei Durchgängen mit 1296 und 5488 Feldern.

Auch die Prüfung von Hand war nicht fehlerfrei. Ein Abgleich mit den bekannten Stellungen zeigte 17 falsche Labels, neun weitere Felder waren als unklar markiert. Alle 26 Felder wurden am Originalfoto nochmals bestimmt. Die falschen Labels betrafen meist verdeckte Figuren oder schwarze Läufer, die von oben einem Bauern gleichen. Die Kerbe im Kopf des Läufers ist dort das einzige klare Merkmal. Nach der Korrektur stimmen alle 6784 Labels mit den Stellungen überein.

Bei verdeckten Figuren bleibt eine Schwierigkeit bestehen. Das Label nennt die Figur, deren Fuss auf dem Feld steht. Der freigestellte Ausschnitt kann aber vor allem den Kopf der Nachbarfigur zeigen. Bei IMG_5174 ist auf dem Feld eines Läufers fast nur der König zu sehen.

Auch ohne Verdeckung ist die freigestellte Figur nicht immer vollständig. SAM 2 erfasst teilweise nur den Fuss, obwohl der Kopf im Foto gut sichtbar ist, zum Beispiel beim weissen König auf IMG_5199. Von den 3392 Figuren haben 6 eine leere Maske. Bei ihnen wird ersatzweise der ganze Raum über dem Feld gezeigt, samt Nachbarfiguren. Weitere 38 Masken sind auffällig klein, das heisst unter 70 % der mittleren Fläche (Median) derselben Figurenart im selben Foto. Zusammen sind das 1.3 % der Figuren. Der Wert ist eine Näherung, denn einige dieser Figuren sind trotzdem vollständig, und Masken mit der falschen Figur werden so nicht zuverlässig gefunden. Die Bilder bleiben in Training und Validierung, weil solche Fehler auch bei neuen Fotos zu erwarten sind.

Geeignete Abbildung: `3_labeling/2_clip/nachfrage.png`

## 3. Modellierung (neues Kapitel 5)

Notebook: training_cnn.ipynb

### Daten und Aufteilung

Das Netz erhält die freigestellten Figuren auf grauem Grund, verkleinert auf 96×96 Pixel. Aufgeteilt wurde nach Stellung und nicht zufällig nach Bildern, weil sonst fast gleiche Aufnahmen derselben Figur in beiden Teilen lägen (Tabelle 4). Ein Testset gibt es noch nicht. Die Testfotos werden separat aufgenommen und erst nach der Modellwahl einmal ausgewertet.

Tabelle 4: Aufteilung der Felder

| Teil | Fotos | Felder | Davon Figuren |
|---|---|---|---|
| Training | 92 | 5888 | 2944 |
| Validierung | 14 | 896 | 448 |

Die Validierung umfasst drei Stellungen, die im Training nicht vorkommen. Die vier Parkettfotos gehören zum Training, weil sie als einzige einen anderen Untergrund und weisse Figuren abseits der Ausgangsfelder zeigen.

Die Klassen sind ungleich verteilt. Im Training stehen 736 Bilder pro Farbe für die Bauern zur Verfügung, je 92 für Dame und König. Klassengewichte gleichen das beim Lernen aus. Die Trainingsbilder werden zufällig gespiegelt und um höchstens 18° gedreht.

### Netze

Verglichen werden drei Netze, die sich nur in der Topologie unterscheiden (Tabelle 5). Alle werden ohne vortrainierte Gewichte trainiert und verkleinern das Bild vor der Dense-Schicht auf 12×12.

Tabelle 5: Verglichene Netze

| Netz | Faltungsschichten | Gewichte | Erwartung |
|---|---|---|---|
| A | 1 | 297 165 | zu einfach, Underfitting |
| B | 3 | 1 205 037 | mittlere Komplexität |
| C | 5 | 2 638 861 | am ehesten Overfitting |

Jedes Netz wird mit drei Startwerten trainiert, höchstens 40 Epochen lang. Das Training stoppt, wenn sich die Verlustfunktion auf der Validierung acht Epochen lang nicht verbessert. Unterschiede zwischen den Netzen gelten nur dann als aussagekräftig, wenn sie grösser sind als die Streuung zwischen den Startwerten. Gewählt wird das Netz mit dem höchsten mittleren Recall der zwölf Figurenklassen auf der Validierung.

## 4. Evaluationskonzept (neues Kapitel 6)

Notebook: evaluation_cnn.ipynb

Für die Partieaufzeichnung zählt das ganze Brett, denn ein einziges falsches Feld ergibt eine falsche Stellung. Treten Fehler unabhängig voneinander auf, sind bei 98 % richtigen Feldern nur 27 % der Bretter fehlerfrei, bei 99 % sind es 53 %. Für 90 % fehlerfreie Bretter müssten 99.84 % der Felder stimmen. Die Rechnung ist vereinfacht, denn Fehler häufen sich auf schwierigen Fotos, und die Korrektur über die Schachregeln ist nicht berücksichtigt.

Die Genauigkeit über alle Felder reicht als Kennzahl nicht aus, weil die Hälfte der Felder leer ist. Ausgewiesen werden deshalb der Anteil richtiger Figuren, Precision und Recall pro Klasse und die Fehler pro Foto. Konfusionsmatrizen für Training und Test zeigen, welche Figuren verwechselt werden. Die Unsicherheit wird mit einem 95-%-Intervall angegeben, für das ganze Fotos zufällig gezogen werden, da sich Felder desselben Fotos ähneln.

Zusätzlich wird die Kalibrierung geprüft, also ob die vom Netz ausgegebene Sicherheit mit dem Anteil richtiger Felder übereinstimmt. Das ist nötig, weil die Anwendung unsichere Felder zurückweisen und von Hand prüfen lassen kann. Der Kalibrierungsfehler ist der mittlere Abstand zwischen Sicherheit und Anteil richtiger Felder, gewichtet nach der Anzahl Felder. Er wird für alle Felder und für die Figuren allein ausgewiesen.

Die Validierung eignet sich für den Vergleich der Netze, aber nicht als Schätzung für neue Aufnahmen. In einem Vorversuch erkannten die Netze auf der Validierung 87 bis 97 % der Figuren. Auf den Parkettfotos, die dafür aus dem Training genommen wurden, waren es 47 bis 70 %. Über die Eignung für die Anwendung entscheiden deshalb neue Testfotos.

Diese Fotos werden erst ausgewertet, wenn Netz und Einstellungen feststehen, und nur einmal. Das Netz lernt bei der Auswertung nichts dazu. Würde es aber nach dem Test angepasst und nochmals getestet, wäre die Auswahl auf diese Fotos abgestimmt und das Ergebnis zu günstig.

## 5. Offene Punkte

- [ ] Drei Netze auf Kaggle trainieren, danach Ergebnisse und Lernkurven in Kapitel 5 ergänzen
- [ ] Testfotos aufnehmen und beschriften, nach der Modellwahl einmal auswerten, danach Kapitel 6 ergänzen
- [ ] Mindestleistung für die Anwendung festlegen und begründen
- [ ] Diskussion schreiben
- [ ] Korrekturen aus Abschnitt 1 in Word übernehmen, Tabellennummern und Inhaltsverzeichnis aktualisieren

## 6. Protokoll

### 28.12.2026

- Trainings- und Evaluations-Notebook sowie das ZIP für Kaggle erstellt. Beide Notebooks liefen lokal im Probelauf, das vollständige Training steht aus.
- Vorversuch zu Validierung und Parkett: kurze Läufe mit 10 Epochen und Vorstufen der Netze, noch mit den alten Labels. Drei der 128 Parkettfiguren waren damals falsch beschriftet, das verschiebt die Werte um höchstens 2.3 Prozentpunkte. Der Code liegt nicht im Repository. Wer die Zahlen im Bericht verwendet, sollte den Versuch vorher als Notebook ablegen.

### 29.12.2026

- 11 falsche Labels von Hand neu bestimmt (`3_labeling/2_clip/nachpruefung.html`) und in `alle_figuren_labeln.ipynb` eingetragen. `labels_final.csv` und das ZIP sind neu erstellt.
- Modell aus dem Labeling mit allen geprüften Labels, Kontrolle auf den vier Parkettfotos: Figuren unverändert 93.8 %, mittlerer Recall neu 93.0 % (vorher 91.4 %), leere Felder neu 95.3 % (vorher 97.7 %).
- 9 dieser Labels auch in `clip_labeling.ipynb` eingetragen und das Notebook neu ausgeführt. Die Vorhersagen sind gleich geblieben, geändert haben sich nur die Messwerte:

| Messwert | Vorher | Jetzt |
|---|---|---|
| Nur Text, Marmor | 71.9 % | 71.0 % |
| Nur Text, Parkett | 76.6 % | 78.1 % |
| Text mit Ausgleich, Marmor | 81.3 % | 81.0 % |
| Text mit Ausgleich, Parkett | 82.0 % | 79.7 % |
| Text mit Ausgleich und EM, Marmor | 94.5 % | 94.5 % |
| Schülermodell mit CLIP-Labels, Parkett | 93.0 % | 93.0 % |
| Schülermodell mit Labels von Hand, Parkett | 91.4 % | 91.4 % |
| Kreuzvalidierung über 11 Stellungsgruppen | 93.9 % | 94.2 % |

Die Parkettfotos heissen in den Notebooks nicht mehr «Test», sondern «Parkett» oder «Kontrolle». Das betrifft `figurenextraktion_aufrecht.ipynb`, `figurenextraktion_quader.ipynb`, `clip_labeling.ipynb` und `alle_figuren_labeln.ipynb`. Der frühere «Kreuztest» heisst neu «Kreuzvalidierung».

Kalibrierung in `evaluation_cnn.ipynb` ergänzt und mit einem kurz trainierten Probemodell geprüft. Messwerte für den Bericht gibt es erst nach dem Training auf Kaggle. Die zwei Kursvorlagen mit dem Giraffen-Datensatz liegen neu unter `archiv/training/` und `archiv/evaluation/`.

Freigestellte Figuren auf unvollständige Masken geprüft (6 leer, 38 auffällig klein) und als Grenze der Methode in Abschnitt 2 eingetragen. Die Auszählung lief in einem temporären Skript und liegt nicht im Repository.

Zuschnitte mit gleichen Trainingsfotos verglichen (`figurenextraktion_quader.ipynb`, Abschnitt 11). «Aufrecht + Maske» erreicht hier 85.2 % statt 90 % wie in `figurenextraktion_aufrecht.ipynb`, weil der Klassifikator anders eingestellt ist (C = 100 statt 30). Mit C = 30 sind es 89.1 %, freigestellt 93.8 %. Die neuen Zellen wurden einzeln ausgeführt, nicht das ganze Notebook.
