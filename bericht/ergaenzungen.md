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

Vorschlag für einen zusätzlichen Absatz mit Tabelle (Nummer beim Einfügen vergeben). Notebook: vergleich_verfahren.ipynb.

> Die Zuschnitte wurden unter gleichen Bedingungen verglichen. Training: alle 102 Fotos auf dem Marmortisch. Kontrolle: die vier Parkettfotos mit anderer Stellung. Klassifikator: logistische Regression auf DINOv2-Merkmalen. Freigestellt wurden am meisten Figuren erkannt. Der Vorsprung auf den aufrechten Zuschnitt mit Maske beträgt sieben Figuren und blieb bei allen geprüften Einstellungen des Klassifikators bestehen. Weil die Kontrolle nur eine Stellung umfasst, ist das ein Hinweis und kein Beweis.

| Zuschnitt | Training mit 821 Feldern | Training mit 6528 Feldern |
|---|---|---|
| Feld (Hough) | 64.1 % | 69.5 % |
| Aufrecht mit Maske | 83.6 % | 85.2 % |
| Quader, Raum der Figur | 63.3 % | 62.5 % |
| Quader, freigestellt | 88.3 % | 90.6 % |

## 2. Beschriftung mit CLIP und Prüfung von Hand (neues Kapitel 4.3)

Notebooks: a_clip_labeling.ipynb, b_alle_figuren_labeln.ipynb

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

Geeignete Abbildung: `3_labeling/b_clip/b_nachfrage.png`

## 3. Modellierung (neues Kapitel 5)

Notebook: training_cnn.ipynb

### Daten und Aufteilung

Das Netz erhält die freigestellten Figuren auf grauem Grund, verkleinert auf 96×96 Pixel. Aufgeteilt wurde nach Stellung und nicht zufällig nach Bildern, weil sonst fast gleiche Aufnahmen derselben Figur in beiden Teilen lägen (Tabelle 4). Das Testset besteht aus zehn separat aufgenommenen Fotos mit anderen Stellungen. Es wurde erst nach der Modellwahl einmal ausgewertet (Kapitel 6).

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

### Ergebnisse

Tabelle 6: Ergebnisse der drei Netze, Mittelwert ± Standardabweichung über drei Startwerte

| Netz | Teil | Genauigkeit | Figuren richtig | Mittlerer Recall |
|---|---|---|---|---|
| A | Training | 98.7 ± 0.3 % | 97.7 ± 0.5 % | 97.4 ± 0.5 % |
| A | Validierung | 98.3 ± 0.1 % | 96.9 ± 0.2 % | 95.3 ± 0.3 % |
| B | Training | 99.4 ± 0.1 % | 99.0 ± 0.1 % | 98.6 ± 0.3 % |
| B | Validierung | 99.1 ± 0.3 % | 98.4 ± 0.6 % | 97.8 ± 1.0 % |
| C | Training | 99.2 ± 0.5 % | 98.9 ± 1.0 % | 98.6 ± 1.1 % |
| C | Validierung | 99.1 ± 0.1 % | 98.4 ± 0.1 % | 97.2 ± 0.5 % |

Netz A ist auf der Validierung am schwächsten. Netz B erreicht den höchsten mittleren Recall und wird nach der festgelegten Regel gewählt. Sein Vorsprung auf Netz C beträgt 0.6 Prozentpunkte und ist kleiner als die Streuung von Netz B (1.0).

Das Training wurde dreimal vollständig mit denselben Netzen und Einstellungen ausgeführt. Im ersten Lauf lag Netz C vorne (98.0 ± 1.1 % gegenüber 97.2 ± 0.3 % bei Netz B), im zweiten und dritten Netz B. Trotz fester Startwerte sind die Ergebnisse auf der GPU also nicht exakt wiederholbar. Zwischen B und C lässt sich kein Unterschied belegen, Netz A ist in allen drei Läufen das schwächste. Berichtet wird der dritte Lauf, weil das gespeicherte Modell und alle Abbildungen daraus stammen. Für Netz B spricht zusätzlich, dass es weniger als halb so viele Gewichte hat wie Netz C.

Das erwartete Overfitting bei Netz C zeigt sich auf der Validierung nicht deutlich: Der mittlere Recall liegt dort 1.3 Prozentpunkte unter dem Training, bei Netz B sind es 0.7 und bei Netz A 2.1. Weil die Validierung den Trainingsfotos stark ähnelt, schliesst das Overfitting auf neue Aufnahmen nicht aus. Bei Netz A lag die beste Epoche in zwei der drei Trainings bei 39 von höchstens 40, es hätte mit mehr Epochen eventuell noch etwas zugelegt.

Gespeichert wurde wie festgelegt der erste Startwert von Netz B. Er erreicht 98.1 % mittleren Recall und liegt zwischen den beiden anderen (98.7 % und 96.7 %).

Auf der Validierung bestimmt das gespeicherte Modell 889 von 896 Feldern richtig. Sechs der sieben Fehler betreffen schwarze Figuren: Vier wurden als schwarzer König erkannt (zwei Springer, ein Läufer, ein Bauer), zwei als schwarzer Bauer (ein Turm, eine Dame). Beim siebten Fehler wurde auf einem leeren Feld ein weisser Turm gemeldet. Alle weissen Figuren sind richtig. Das ist keine Testgenauigkeit, weil die Validierung für Early Stopping und Modellwahl verwendet wurde.

Abbildungen in `4_training/ausgabe/`:

- `modellvergleich.png` (Lernkurven und Vergleich)
- `loss_kurven.png` (nur zur Erklärung von Overfitting)
- `konfusion_validierung.png` (freiwillig, klar als Validierung beschriften)

## 4. Evaluationskonzept (neues Kapitel 6)

Notebook: evaluation_cnn.ipynb

Für die Partieaufzeichnung zählt das ganze Brett, denn ein einziges falsches Feld ergibt eine falsche Stellung. Treten Fehler unabhängig voneinander auf, sind bei 98 % richtigen Feldern nur 27 % der Bretter fehlerfrei, bei 99 % sind es 53 %. Für 90 % fehlerfreie Bretter müssten 99.84 % der Felder stimmen. Die Rechnung ist vereinfacht, denn Fehler häufen sich auf schwierigen Fotos, und die Korrektur über die Schachregeln ist nicht berücksichtigt.

Die Genauigkeit über alle Felder reicht als Kennzahl nicht aus, weil die Hälfte der Felder leer ist. Ausgewiesen werden deshalb der Anteil richtiger Figuren, Precision und Recall pro Klasse und die Fehler pro Foto. Konfusionsmatrizen für Training und Test zeigen, welche Figuren verwechselt werden. Die Unsicherheit wird mit einem 95-%-Intervall angegeben, für das ganze Fotos zufällig gezogen werden, da sich Felder desselben Fotos ähneln.

Zusätzlich wird die Kalibrierung geprüft, also ob die vom Netz ausgegebene Sicherheit mit dem Anteil richtiger Felder übereinstimmt. Das ist nötig, weil die Anwendung unsichere Felder zurückweisen und von Hand prüfen lassen kann. Der Kalibrierungsfehler ist der mittlere Abstand zwischen Sicherheit und Anteil richtiger Felder, gewichtet nach der Anzahl Felder. Er wird für alle Felder und für die Figuren allein ausgewiesen.

Die Validierung eignet sich für den Vergleich der Netze, aber nicht als Schätzung für neue Aufnahmen. Das zeigt ein Gegenversuch ohne die vier Parkettfotos im Training (`gegenversuch_parkett.ipynb`): Auf der Validierung erkennen die Netze A, B und C im Mittel 97 bis 99 % der Figuren, auf den Parkettfotos nur 65 bis 67 %. Untergrund und Stellung sind dort gleichzeitig anders, die Ursache lässt sich deshalb nicht trennen. Dropout (50 % nach der Dense-Schicht) verbesserte den mittleren Recall von Netz B auf Parkett nicht (56.9 ± 3.1 % statt 57.6 ± 4.4 %) und wird nach der vorher festgelegten Regel nicht übernommen. Über die Eignung für die Anwendung entscheiden deshalb neue Testfotos.

Diese Fotos werden erst ausgewertet, wenn Netz und Einstellungen feststehen, und nur einmal. Das Netz lernt bei der Auswertung nichts dazu. Würde es aber nach dem Test angepasst und nochmals getestet, wäre die Auswahl auf diese Fotos abgestimmt und das Ergebnis zu günstig.

### Mindestleistung (vor der Auswertung der Testfotos festgelegt)

Zum Mitschreiben einer Partie muss das System pro Feld nur leer, weiss oder schwarz unterscheiden, denn die Figurenart folgt aus der Startstellung und den Zügen. Die Figurenart zählt bei der Startprüfung und beim Erfassen einer einzelnen Stellung. Deshalb gelten zwei Metriken mit je einem Mindestwert (Nummer der Tabelle beim Einfügen vergeben).

| Metrik | Mindestwert | Herleitung | Im Testset höchstens |
|---|---|---|---|
| Felder richtig als leer, weiss oder schwarz erkannt | 99.5 % | Korrigieren dauert nicht länger als Abtippen | 3 Fehler auf 640 Feldern |
| Figuren mit richtiger Farbe und Art | 95 % | im Mittel 1.6 Korrekturen pro Startstellung, rund 19 Sekunden | 10 Fehler auf 202 Figuren |

**Zu 99.5 %:** Eine Partie mit 80 Halbzügen abzutippen dauert bei 4 Sekunden pro Halbzug 320 Sekunden. Eine Rückfrage des Systems kostet rund 12 Sekunden. Der Nutzen ist ab 27 Rückfragen pro Partie weg. Beide Zeiten sind geschätzt und nicht gemessen. Wie viele Rückfragen entstehen, zeigt eine Simulation mit der Partieverfolgung (`partie.py`) auf fünf Meisterpartien mit je 40 Durchläufen:

| Felder richtig | Rückfragen pro 80 Halbzüge, ungünstiger Fall | Rückfragen, günstiger Fall |
|---|---|---|
| 99.9 % | 4.9 | 0.1 |
| 99.5 % | 21.3 | 0.5 |
| 99.0 % | 37.2 | 1.2 |
| 98.0 % | 57.7 | 2.5 |

Im ungünstigen Fall ist das Modell bei Fehlern sehr sicher, und die Fehler treten auf jedem Foto an anderen Stellen auf. Im günstigen Fall ist es bei Fehlern unsicher (60 %). Massgebend ist der ungünstige Fall.

**Zu 95 %:** Bei 99.5 % richtigen Feldern dauern die Rückfragen im ungünstigen Fall rund 256 Sekunden. Mit 19 Sekunden für die Startstellung sind es 275 Sekunden, also weniger als die 320 Sekunden für das Abtippen. Ab rund 14 Sekunden pro Korrektur ist der Vorteil weg.

Textvorschlag für den Bericht:

> Betroffen von Fehlern ist zuerst der Vereinsspieler, der seine Partie auswerten will. Meldet das System während der Partie eine Unstimmigkeit, wird auch der Gegner unterbrochen. Der Aufwand ohne KI ist das Abtippen der Züge. Bei 80 Halbzügen und geschätzten 4 Sekunden pro Halbzug sind das 320 Sekunden. Das System lohnt sich nur, wenn die Korrekturen weniger Zeit kosten.
>
> Die Fehler haben unterschiedliche Folgen. Wird ein Feld falsch als leer, weiss oder schwarz gelesen, passt das Bild oft zu keinem legalen Zug, und das System fragt nach. Das kann bei jedem Zug passieren. Wird nur die Figurenart verwechselt, etwa Läufer und Bauer, stört das die Zugverfolgung nicht, weil die Art aus der Startstellung bekannt ist. Der Fehler muss aber einmal bei der Startprüfung korrigiert werden. Für beide Fälle gilt deshalb ein eigener Mindestwert.
>
> Für die Belegung der Felder verlange ich 99.5 % richtige Felder. In einer Simulation mit fünf Meisterpartien und je 40 Durchläufen löste diese Genauigkeit im ungünstigen Fall 21 Rückfragen pro 80 Halbzüge aus. Bei geschätzten 12 Sekunden pro Rückfrage sind das rund 256 Sekunden. Bei 99 % wären es 37 Rückfragen und rund 446 Sekunden, also mehr als beim Abtippen.
>
> Für die Figuren verlange ich 95 % mit richtiger Farbe und Art. In der Startstellung mit 32 Figuren sind dann im Mittel 1.6 Figuren zu korrigieren, was rund 19 Sekunden dauert. Zusammen mit den Rückfragen ergeben sich 275 Sekunden. Die Reserve gegenüber dem Abtippen beträgt 45 Sekunden und ist klein. Ab rund 14 Sekunden pro Korrektur ist der Vorteil weg. Beide Zeiten sind geschätzt und nicht gemessen.
>
> Precision und Recall werden pro Klasse ausgewiesen, aber nicht unterschiedlich gewichtet. Wird ein Läufer als Bauer erkannt, sinkt der Recall des Läufers und die Precision des Bauern, zu korrigieren ist trotzdem nur eine Figur. Die Genauigkeit über alle 13 Klassen eignet sich nicht als Mindestwert, weil leere Felder den Wert anheben.
>
> Beide Mindestwerte wurden vor der Auswertung der Testfotos festgelegt. Im Testset sind damit höchstens 3 Fehler auf 640 Feldern und 10 Fehler auf 202 Figuren zulässig. Zehn Fotos reichen nicht aus, um 99.5 % statistisch zu belegen. Die Werte gelten zudem nur für richtig gefundene Bretter. Die automatische Brettsuche gelang bei 5 der 10 Testfotos, bei den übrigen wurden die Ecken von Hand gesetzt.

### Testergebnis

Lauf auf Kaggle vom 01.01.2027, Netz B (Startwert 0, dritter Trainingslauf), 10 Testfotos mit 640 Feldern und 202 Figuren. In Klammern steht das 95-%-Intervall, sofern berechnet.

| Metrik | Training | Test | Mindestwert | Erreicht |
|---|---|---|---|---|
| Leer, weiss oder schwarz richtig | nicht ausgewiesen | 95.6 % (28 Fehler, erlaubt 3) | 99.5 % | nein |
| Figuren richtig (Farbe und Art) | 98.9 % | 67.3 % (63.6 bis 71.9 %), 66 Fehler, erlaubt 10 | 95 % | nein |
| Genauigkeit, alle Felder | 99.3 % | 88.6 % (85.8 bis 91.4 %) | keiner | |
| Mittlerer Recall, Figurenklassen | 98.4 % | 54.3 % (47.4 bis 61.1 %) | keiner | |

| Untergrund | Fotos | Leer/weiss/schwarz richtig | Figuren richtig |
|---|---|---|---|
| Marmor | 3 | 99.0 % | 68.3 % |
| Parkett | 3 | 95.8 % | 71.4 % |
| dunkel, nicht im Training | 4 | 93.0 % | 64.4 % |

| Figur | Precision weiss | Recall weiss | Precision schwarz | Recall schwarz |
|---|---|---|---|---|
| Bauer | 83 % | 88 % | 93 % | 86 % |
| Springer | 38 % | 38 % | 80 % | 50 % |
| Läufer | 62 % | 50 % | 78 % | 54 % |
| Turm | 35 % | 58 % | 78 % | 58 % |
| Dame | 40 % | 20 % | 20 % | 20 % |
| König | 50 % | 80 % | 42 % | 50 % |

Ausser bei den Bauern beruhen die Werte auf nur 8 bis 13 Figuren pro Klasse.

Textvorschlag für den Bericht:

> Beide Mindestwerte werden auf den zehn Testfotos klar verfehlt. Bei der Belegung sind 95.6 % der Felder richtig statt der verlangten 99.5 %, bei den Figuren 67.3 % statt 95 %. Kein Brett ist fehlerfrei, im Mittel sind 7.3 von 64 Feldern falsch. Im Training erkennt dasselbe Netz 98.9 % der Figuren.
>
> Von den 66 falschen Figuren haben 45 die richtige Farbe, aber die falsche Art. Neun Figuren wurden übersehen, zwölf der anderen Farbe zugeordnet. Bauern werden in 86 von 99 Fällen erkannt, Damen nur in 4 von 20. Neun der 20 Damen hält das Netz für einen König. Im Training gab es von Dame und König pro Farbe je 92 Bilder, von den Bauern 736.
>
> Der unbekannte Untergrund erklärt den Abfall nicht allein. Auch auf Marmor, dem häufigsten Untergrund im Training, sind nur 68.3 % der Figuren richtig. Auf dunklem Untergrund sind es 64.4 %, auf Parkett 71.4 %. Bei drei oder vier Fotos pro Gruppe sind diese Unterschiede nicht gesichert.
>
> Die Fehlerbilder zeigen zwei Ursachen. Manche Figuren sind sauber freigestellt und werden trotzdem verwechselt. Bei anderen fehlt der Kopf, oder Teile des Bretts und der Nachbarfigur sind im Ausschnitt.
>
> Das Netz überschätzt seine Sicherheit. Von den 73 falschen Feldern hatten 44 eine Sicherheit von mindestens 70 %. Liesse man alle Felder unter 99 % Sicherheit von Hand prüfen, blieben 0.7 unbemerkte Fehler pro Brett, dafür wären 12.3 Nachfragen nötig.

Abbildungen: Konfusionsmatrizen (Training und Test), Precision-Recall-Kurven, Kalibrierung und Fehlerbilder, alle im ausgeführten `evaluation_cnn.ipynb`.

### Gerüst für die Diskussion

1. **Urteil:** Das System ist in diesem Zustand nicht einsetzbar. In der Startstellung wären rund 10 von 32 Figuren zu korrigieren. Bei 95 % richtigen Feldern ergab die Simulation im ungünstigen Fall 77 Rückfragen pro 80 Halbzüge, also rund 920 Sekunden gegenüber 320 Sekunden Abtippen.
2. **Warum Validierung und Test so weit auseinanderliegen:** Die Validierung zeigt dasselbe Brett, denselben Tisch und fast die Grundstellung. Der Gegenversuch ohne Parkettfotos hatte mit 65 bis 67 % bereits auf dieses Problem hingewiesen.
3. **Was funktioniert:** leere Felder (431 von 438) und Bauern (86 von 99), ausserdem die Farbe der meisten Figuren.
4. **Einschränkungen des Tests:** nur zehn Fotos, ein einziges Figurenset, bei fünf Fotos Ecken von Hand gesetzt. Mit automatischer Brettsuche wäre das Gesamtergebnis schlechter.
5. **Weiterentwicklung:** Trainingsfotos mit vielen verschiedenen Stellungen, Untergründen und Blickrichtungen, mehr Bilder von Dame und König, bessere Freistellung, robustere Brettsuche. Danach braucht es neue Testfotos, weil die jetzigen verbraucht sind.
6. **Vergleich:** CVCHESS fällt auf neuen eigenen Fotos ebenfalls ab, von 97.1 % auf 54.1 % richtige Figuren (arXiv 2511.11522).

## 5. Offene Punkte

- [x] Drei Netze auf Kaggle trainieren, danach Ergebnisse in Kapitel 5 ergänzen
- [x] Ausgaben des zweiten Kaggle-Laufs in `training_cnn.ipynb` übernehmen
- [x] `gegenversuch_parkett.ipynb` auf Kaggle ausführen und über Dropout entscheiden, **bevor** die Testfotos ausgewertet werden
- [x] `training_cnn.ipynb` nach dem Entscheid über Dropout nochmals auf Kaggle ausführen. Modell, Tabelle 6 und Abbildungen stammen neu aus dem dritten Lauf
- [x] Ausgaben des dritten Kaggle-Laufs in `training_cnn.ipynb` übernehmen
- [x] Testfotos aufnehmen und beschriften, nach der Modellwahl einmal auswerten, danach Kapitel 6 ergänzen
- [x] Mindestleistung für die Anwendung festlegen und begründen (99.5 % leer/weiss/schwarz, 95 % Figuren)
- [ ] Diskussion schreiben (Gerüst in Abschnitt 4)
- [ ] Korrekturen aus Abschnitt 1 in Word übernehmen, Tabellennummern und Inhaltsverzeichnis aktualisieren

### Lücken gegenüber dem Bewertungsraster (`P_Modulbewertung_DSCI.pdf`), Stand Bericht V7

- [ ] Vollendungsgrad (6/21) und Konfusionsmatrix (1/21): Matrizen für Training **und** Test zeigen und diskutieren. Beide liegen im ausgeführten `evaluation_cnn.ipynb`
- [ ] Evaluation des Anwendungsfalls (5/21): Metrik wählen und begründen, Mindestleistung herleiten, Folgen von Fehlklassifikationen, Precision und Recall pro Klasse, Precision-Recall-Kurven
- [ ] Zwischenschritte der Bildverarbeitung (3/21): V7 beschreibt nur den Zuschnitt mit Hough. Das CNN lernt aber mit freigestellten Figuren (3D-Quader und SAM 2). Dieses Verfahren mit Beispielbildern und Parametern beschreiben
- [ ] Anwendungsorientierung (2/21): Stakeholder und Betroffene von Fehlern nennen, Aufwand mit und ohne KI vergleichen
- [ ] Modellierung (2/21): Abschnitt 3 dieser Datei in den Bericht übernehmen
- [ ] Diskussion (2/21): Reife der Anwendung, realistischer Einsatz, Weiterentwicklung
- [ ] Verlustfunktion im Bericht nicht als Metrik angeben, Loss-Kurven höchstens zur Erklärung von Overfitting
- [ ] Umfang rund 15 Seiten einhalten, dafür Clustering und Labeling kürzen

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

Einzelansicht der beiden Könige in IMG_5242 ergänzt (`figurenextraktion_quader.ipynb`, Abschnitt 4, «Die beiden Könige einzeln»). Beide liegen samt Kreuz ganz im Quader und im Ausschnitt. Beim schwarzen König verdeckt der Bauer davor einen Teil des Fusses. Auch diese Zelle wurde einzeln ausgeführt.

Die 8 Felder ohne brauchbare SAM-2-Maske als Zelle ergänzt (`figurenextraktion_quader.ipynb`, Abschnitt 6): 4 Türme, 1 Läufer und 3 leere Felder, verteilt auf IMG_5184, IMG_5188, IMG_5216 und IMG_5242. Bei den Türmen zeigt das Ersatzbild die ganze Figur. Bei den leeren Feldern und beim Läufer ist im Ersatzbild eine Nachbarfigur mit zu sehen. Die Zelle wurde einzeln ausgeführt.

Rolle der Parkettfotos in `figurenextraktion_quader.ipynb` klargestellt (Abschnitte 7, 8, 10 und 11): Dort werden sie zurückgehalten, um die Zuschnitte zu vergleichen. Im CNN-Training gehören sie zu den Trainingsdaten. Die 89 % auf den Parkettfotos gelten nur für das einfache Modell (DINOv2 mit logistischer Regression) und dürfen im Bericht nicht als Genauigkeit des CNN stehen. Geändert wurde nur Text.

YOLO mit allen Trainingsfotos ausprobiert (`4_training/training_yolo.ipynb`). YOLO11n, vortrainiert, Eingabe ist das auf das Brett zugeschnittene Originalfoto, die Boxen sind aus Kameraposition und Figurenmassen berechnet. Aufteilung wie beim CNN (92 Fotos Training, 14 Validierung), 3 Startwerte zu 40 Epochen.

| Training | Figuren richtig, Validierung | Figuren richtig, Parkettfotos |
|---|---|---|
| 92 Fotos, mit Parkett (3 Läufe) | 99.9 % ± 0.3 | im Training enthalten |
| 88 Fotos, ohne Parkett (1 Lauf) | 99.8 % | 45 % (58 von 128) |

Die Validierung zeigt fast die Grundstellung und sagt deshalb wenig über neue Stellungen aus. Der Lauf ohne Parkettfotos ist der Gegenversuch in Abschnitt 6 des Notebooks. Er wurde zweimal gerechnet, beide Male mit 58 von 128.

Gruppierung in `figurenextraktion_quader.ipynb` umgestellt: eine Elbow-Methode für alle 685 Figuren der Auswahl statt vier getrennter. Der Knick liegt bei 14 Gruppen (vorher zusammen 42), 89 % der Bilder gehören zur häufigsten Klasse ihrer Gruppe. Die automatischen Namensvorschläge treffen damit 80.7 % der Figuren, vorher 84.2 %. Geprüfte Labels und CNN-Daten sind unverändert. Offen: Das Notebook verwendet noch 9 Labels, die in `labels_final.csv` bereits korrigiert sind.

Lücke in den Trainingsdaten: Auf allen 102 Marmorfotos steht Weiss oben im Bild. Von den vier Parkettfotos trifft das nur auf IMG_5239 2 zu. YOLO macht dort 11 Fehler, auf den drei anderen 19 bis 21. Neue Fotos sollten darum verschiedene Stellungen zeigen und von allen Seiten des Bretts aufgenommen sein.

Vergleich aller Zuschnitte aus `figurenextraktion_quader.ipynb`, Abschnitt 11, in ein eigenes Notebook verschoben: `2_figurenextraktion/vergleich_verfahren.ipynb`. Es läuft ohne das Quader-Notebook und wurde vollständig ausgeführt. Alle Werte sind gleich geblieben. Frühere Einträge in diesem Protokoll nennen noch den alten Ort.

Alle 17 Fehler des einfachen Modells auf den Parkettfotos von Hand durchgesehen (`figurenextraktion_quader.ipynb`, Abschnitt 10). Zwei Labels waren falsch und sind neu in `KORREKTUR` (Abschnitt 7) eingetragen: `03b3d060d8` ist ein schwarzer Bauer statt König, `0eb7f6606e` ein weisser Turm statt Dame. Beim Turm lag das Modell richtig. In `labels_final.csv` waren beide schon korrekt, die CNN-Daten ändern sich nicht. Die Zahlen im Text von Abschnitt 11 sind angepasst: Auf den Parkettfotos stimmen neu 115 von 128 Figuren (90 %) statt 114 (89 %), die Figurenart ohne Farbe bei 93 % statt 91 %. Das Notebook wurde ab der Zelle mit `KORREKTUR` neu ausgeführt, Ausgaben und Text stimmen überein.

`figurenextraktion_aufrecht.ipynb` von der Brettposition gelöst: Die von Hand eingetragenen Stellungen (`SERIEN`, `START`, Parkett-Stellung) und die Vergleichsregel «Nur Position» sind entfernt. Die Labels kommen neu aus `labels_final.csv`, also nur aus dem Aussehen der Bilder. Vor der Umstellung wurden beide Quellen verglichen: Sie stimmen auf allen 6784 Feldern überein. Das Notebook wurde vollständig neu ausgeführt, die Ergebnisse sind gleich geblieben («Aufrecht + Maske»: 90 % der Figuren richtig). Neuer Vergleichswert ohne Bild: immer die häufigste Figur raten, 25 %. Offen: Test auf neuen Fotos mit beliebigen Stellungen, die Parkettfotos zeigen nur eine einzige.

Ordner innerhalb der Arbeitsschritte mit Buchstaben gegliedert: `2_figurenextraktion/` in `a_hough`, `b_aufrecht`, `c_quader` und `d_vergleich`, `3_labeling/` in `a_clustering` und `b_clip`, `4_training/` in `a_cnn` und `b_yolo`. Dateinamen sind gleich geblieben, die Pfade in Notebooks und Skripten sind angepasst. Frühere Einträge in diesem Protokoll nennen noch die alten Ordner.

Verfahrensvergleich mit Abbildungen ergänzt (`2_figurenextraktion/d_vergleich/vergleich_verfahren.ipynb`): Balkendiagramm, dieselben Figuren in allen vier Zuschnitten, Trefferquote pro Figurenart und pro Foto, Konfusionsmatrizen und direkter Vergleich der zwei besten Verfahren. Die Werte sind unverändert. Neu sichtbar: Der Vorsprung des freigestellten Quaders entsteht auf den drei flacheren Fotos (93 gegenüber 87 von 96 Figuren), auf dem schrägsten Foto verschwindet er fast (23 gegenüber 22 von 32). Offen: Beim Abtrennen der Nachbarfiguren verlieren zwei Damen in IMG_5242 die Krone. Diese Bilder gehören zu den Trainingsdaten des CNN, die übrigen Fotos sind darauf noch nicht geprüft.

### 01.01.2027

CNN-Training auf Kaggle zweimal vollständig gelaufen (je 3 Netze, 3 Startwerte, gleicher Code). Mittlerer Recall auf der Validierung:

| Netz | Erster Lauf | Zweiter Lauf |
|---|---|---|
| A | 94.6 ± 0.7 % | 95.3 ± 0.3 % |
| B | 97.2 ± 0.3 % | 98.3 ± 1.2 % |
| C | 98.0 ± 1.1 % | 97.2 ± 0.7 % |

Massgebend ist der zweite Lauf, aus ihm stammen Modell (Netz B, Startwert 0), `modellvergleich.csv` und `modellvergleich.png` in `4_training/ausgabe/`. Die Ausgaben in `training_cnn.ipynb` stammen ebenfalls aus dem zweiten Lauf. Sie wurden in die Zellen mit gleichem Code übertragen, Loss-Kurven und Konfusionsmatrix haben noch keine Ausgabe.

Gegenversuch ohne Parkettfotos als Notebook erstellt (`4_training/a_cnn/gegenversuch_parkett.ipynb`): Netze A, B und C sowie B und C mit 50 % Dropout nach der Dense-Schicht, je drei Startwerte, Training auf 88 Marmorfotos, Prüfung auf den 4 Parkettfotos. Regel, vor dem Lauf festgelegt: Dropout wird nur übernommen, wenn der mittlere Recall von Netz B (gespeichertes Modell) auf Parkett steigt und der Vorsprung grösser ist als die grössere der beiden Standardabweichungen. Das Notebook lief lokal im Probelauf, Messwerte gibt es erst nach dem Lauf auf Kaggle. Sie ersetzen dann die Zahlen aus dem Vorversuch vom 28.12.2026 (47 bis 70 %) in Abschnitt 4.

Loss-Kurven (Abschnitt 5) und Konfusionsmatrix auf der Validierung (Abschnitt 7) in `training_cnn.ipynb` ergänzt, wie in der Vorlage des Dozenten (`giraffenpuzzle-training.ipynb`). Netze und Training sind unverändert. Das Notebook lief lokal im Probelauf, die neuen Zellen haben noch keine Ausgaben. Die Abbildungen `loss_kurven.png` und `konfusion_validierung.png` entstehen beim nächsten Lauf auf Kaggle.

Projekt mit dem Bewertungsraster des Dozenten abgeglichen, Grundlage war Bericht V7. Die Lücken stehen in Abschnitt 5.

Grad-CAM für die Fehlerbilder in `evaluation_cnn.ipynb` ergänzt (Ende von Abschnitt 6, Abbildung `grad_cam.png`). Eine Kopie des Notebooks lief lokal vollständig durch, im Projekt hat es noch keine Ausgaben. Beobachtung auf der Validierung (kein Test, 8 von 10 Fehlern): Bei zwei schwarzen Läufern (IMG_5210, IMG_5226) zeigt das Bild auch Nachbarfiguren, und das Netz reagiert für «König» teilweise auf die Figur dahinter. In mehreren anderen Bildern liegen die Schwerpunkte am Rand der Figur oder der Maske. Das sind Hinweise, keine Beweise.

Auswertung unabhängig von der Keras-Version gemacht: Im gespeicherten Modell ist für Spiegeln und Drehen `training: True` festgehalten. Keras 3.13.2 (Kaggle) wendet beides beim Auswerten trotzdem nicht an, Keras 3.16 (lokal) schon, die Ergebnisse schwanken dort von Lauf zu Lauf. `evaluation_cnn.ipynb` entfernt die zwei Schichten jetzt nach dem Laden. Danach liefern beide Versionen dieselben Werte (mittlerer Recall auf der Validierung 96.9 %, wie auf Kaggle). Tabelle 6 ist nicht betroffen.

Fehlerbild zum YOLO-Gegenversuch erklärt (`4_training/b_yolo/training_yolo.ipynb`, Abschnitt 6, kurzer Text über der Abbildung). Messwerte und Code sind unverändert. Text für den Bericht:

> Ein Feld gilt als falsch, wenn die Vorhersage nicht mit dem Label übereinstimmt. Das Modell hat dann eine Figur übersehen, verwechselt oder auf einem leeren Feld eine Figur gemeldet. Ohne Parkettfotos im Training sind auf den vier Parkettfotos 71 von 256 Feldern falsch, im Schnitt 17.8 pro Brett. 70 dieser Fehler betreffen Felder mit einer Figur, nur einer ein leeres Feld. Richtig erkannt werden 58 von 128 Figuren (45 %), auf der Validierung sind es 99.8 %. Die Validierung zeigt allerdings fast dieselbe Stellung wie das Training. Der hohe Wert belegt deshalb nicht, dass YOLO beliebige Stellungen erkennt.

| Parkettfoto | Falsche Felder von 64 |
|---|---|
| IMG_5239 2 (Weiss oben, wie im Training) | 11 |
| IMG_5240 | 19 |
| IMG_5241 | 20 |
| IMG_5242 | 21 |

Stellung und Untergrund sind auf allen vier Fotos neu, auf drei davon auch die Blickrichtung. Wie viel jeder Unterschied ausmacht, lässt sich mit vier Fotos nicht trennen.

Gegenversuch auf Kaggle gelaufen, Ausgaben in `gegenversuch_parkett.ipynb` übernommen. Mittelwert ± Standardabweichung über drei Startwerte:

| Variante | Mittlerer Recall, Validierung | Mittlerer Recall, Parkett | Figuren richtig, Parkett |
|---|---|---|---|
| A | 94.8 ± 1.7 % | 57.9 ± 2.9 % | 65.4 ± 2.0 % |
| B | 97.3 ± 1.3 % | 57.6 ± 4.4 % | 67.2 ± 2.8 % |
| C | 97.5 ± 0.6 % | 58.3 ± 3.2 % | 66.4 ± 1.6 % |
| B + Dropout | 98.2 ± 1.1 % | 56.9 ± 3.1 % | 68.8 ± 3.4 % |
| C + Dropout | 98.3 ± 0.2 % | 59.6 ± 0.3 % | 68.8 ± 1.4 % |

Entscheid nach der festgelegten Regel: Dropout wird nicht übernommen (Vorsprung bei Netz B −0.7 Prozentpunkte, verlangt waren mehr als 4.4). Auf Parkett unterscheiden sich die Netze nicht erkennbar. Die Werte ersetzen die Zahlen aus dem Vorversuch vom 28.12.2026 in Abschnitt 4. Sie beruhen auf nur vier Fotos einer einzigen Stellung und sind keine Testgenauigkeit.

Dritter vollständiger Lauf von `training_cnn.ipynb` auf Kaggle, erstmals mit Loss-Kurven und Konfusionsmatrix. Netze und Training sind unverändert. Mittlerer Recall auf der Validierung:

| Netz | Dritter Lauf |
|---|---|
| A | 95.3 ± 0.3 % |
| B | 97.8 ± 1.0 % |
| C | 97.2 ± 0.5 % |

Massgebend ist neu der dritte Lauf, aus ihm stammen auch alle Ausgaben in `training_cnn.ipynb`. Modell (Netz B, Startwert 0), Tabelle und Abbildungen in `4_training/ausgabe/` sind ersetzt, die Dateien des zweiten Laufs liegen in `4_training/ausgabe/lauf_2/` (Modell dort umbenannt in `model_Schach_lauf2.keras`, damit `evaluation_cnn.ipynb` es nicht lädt). Die früheren Einträge von heute zum gespeicherten Modell (mittlerer Recall 96.9 %, Beobachtungen mit Grad-CAM) beziehen sich auf das Modell des zweiten Laufs und müssen mit dem neuen Modell wiederholt werden.

Testset erstellt (`1_bilderhebung/testset/`, Skript `testset_erstellen.py`): 10 Fotos mit 10 verschiedenen realistischen Stellungen, keine davon im Training. 640 Felder, davon 202 mit Figur. Untergrund: 4 dunkel (im Training nicht vorhanden), 3 Marmor, 3 Parkett. Dame und König kommen je 10-mal pro Farbe vor, Springer je 8-mal. Das CNN wurde auf diesen Fotos noch nicht ausgewertet.

Labels aus den aufgebauten Stellungen, jedes Brett am Foto kontrolliert.

Die automatische Brettsuche fand das Spielfeld nur auf 5 der 10 Testfotos. Bei IMG_5737, 5759, 5760, 5761 und 5767 brach sie ab, dort sind die Ecken von Hand gesetzt. Die Testwerte des CNN gelten deshalb nur bei richtig gefundenem Brett. Für die Anwendung zählt diese Einschränkung zusätzlich und gehört in die Diskussion. Vor der Auswertung noch festzulegen: die Mindestleistung.

Mindestleistung als Vorschlag hergeleitet (Abschnitt 4), vor der Auswertung der Testfotos. Die Validierungsergebnisse waren dabei schon bekannt. Die Simulation lief in einem temporären Skript und liegt nicht im Repository. Offen: die angenommenen Zeiten (5 und 15 Sekunden) selbst stoppen und die Werte bestätigen. `evaluation_cnn.ipynb` berechnet leer/weiss/schwarz noch nicht.

Mindestwert für die Figuren von 97 % auf 95 % geändert, weiterhin vor der Auswertung der Testfotos. Der Wert für leer/weiss/schwarz bleibt bei 99.5 %. In `evaluation_cnn.ipynb`, Abschnitt 2, stehen neu der Anteil richtiger Felder für leer/weiss/schwarz und die Auswertung nach Untergrund. Die Mindestwerte stehen nur hier und nicht im Notebook.

Zeiten für die Herleitung der Mindestleistung neu geschätzt: 4 statt 5 Sekunden pro Halbzug und 12 statt 15 Sekunden pro Korrektur, weiterhin vor der Auswertung der Testfotos. Die Mindestwerte bleiben bei 99.5 % und 95 %.

Testset auf Kaggle ausgewertet (`evaluation_cnn.ipynb`), Modell und Mindestwerte waren vorher festgelegt. Beide Mindestwerte sind klar verfehlt: 95.6 % statt 99.5 % bei leer/weiss/schwarz und 67.3 % statt 95 % bei den Figuren. Die Ausgaben sind in das Notebook übernommen, der Code ist unverändert. Modell und Mindestwerte werden nicht mehr angepasst. Die Zeiten von 4 und 12 Sekunden bleiben Schätzungen.

### 02.01.2027

Testlabels von Hand geprüft (`testset_pruefen.html`, Export `labels_test_geprueft.csv`): keine Abweichung auf 640 Feldern. Die Testwerte bleiben unverändert.

Bericht V8 als vollständiger Entwurf erstellt (`bericht/DSCI_Projekt_Schach_AS_V8.docx`, 12 Seiten), V5 bis V7 sind unverändert. Neu gegenüber V7: Anwendungsfall als MVP für einen Schachtrainer, Kosten pro Fehler in Franken, Freistellung mit Quader und SAM 2, Modellierung, Evaluation, Diskussion und Fazit. Clustering und Labeling sind stark gekürzt.

Hypothese im Bericht: Dropout hilft auf fremdem Untergrund (`gegenversuch_parkett.ipynb`). Ergebnis nach der vorher festgelegten Regel: nicht gestützt.

Annahmen für die Kosten: CHF 80 pro Schachstunde (Lichess-Trainer in der Schweiz: CHF 50, 80 und 120), 10 Minuten verlorene Lektion pro unbemerktem Fehler, 200 Partien pro Jahr. Alle drei sind gesetzt und nicht gemessen.

Dateien in `3_labeling/b_clip/` nach Notebook benannt: `a_` gehört zu `a_clip_labeling.ipynb`, `b_` zu `b_alle_figuren_labeln.ipynb`. Dateien ohne Buchstaben werden auch an anderer Stelle verwendet. `partie-verfolgen/` liegt neu in `archiv/`. Die Pfade in Notebooks und Skripten sind angepasst, Ergebnisse unverändert. Frühere Einträge in diesem Protokoll nennen noch die alten Namen.
