# AI PRO — GitHub-only Lernexperiment

AI PRO ist ein kleines, experimentelles Lernsystem. Es nutzt GitHub Pages, GitHub Actions und einen lokalen Browser-Worker. Es benötigt keine Cloudflare-Dienste und keine kostenpflichtige KI-API.

## Funktionen

- **Chat:** erkennt einige trainierte Themen und sucht passende Antworten im lokalen Wissensspeicher.
- **Research Planner:** zerlegt unbekannte Fragen in relevante Kernbegriffe, erkennt die Frageabsicht (z. B. Ursache, Funktionsweise, Vergleich oder Programmierhilfe) und formuliert bis zu fünf unterschiedliche Suchanfragen. Der Suchplan wird im Chat sichtbar gemacht, damit nachvollziehbar bleibt, wie AI PRO die interne Anfrage verbessert.
- **Mehrquellen-Antwort-Engine:** vergleicht deutsch- und englischsprachige Wikipedia-Treffer. Ergänzend nutzt sie strukturierte Länderinformationen (REST Countries), Forschungsarbeiten (OpenAlex) und beantwortete Programmierfragen (Stack Exchange), sofern die Frage zum jeweiligen Fachgebiet passt. Ein Relevanzranking bewertet Titel, Begriffe und passende Textstellen; schwache Treffer werden nicht als sichere Antwort ausgegeben. Quellen und weitere mögliche Treffer werden angezeigt.
- **Wissensspeicher:** Fakten und Antworten bleiben getrennt vom Intent-Klassifikator. Neue Fakten erzeugen keine künstlichen Ausgabeklassen im neuronalen Netz.
- **Wissen beibringen:** eigene Frage-Antwort-Paare werden lokal in IndexedDB gespeichert.
- **Lokales Lernen:** der Browser-Worker verwaltet das lokale Wissensgedächtnis und kann den Klassifikator mit echten, passenden Beispielen trainieren. Automatisch umformulierte Scheinbeispiele sind standardmäßig deaktiviert.
- **GitHub-Training:** GitHub Actions trainiert das gemeinsame Basismodell alle sechs Stunden sowie bei Änderungen am Trainingsdatensatz.
- **Modell-Synchronisierung:** beim Öffnen prüft der Browser, ob GitHub ein neueres Basismodell veröffentlicht hat.

## Oberfläche und Recherche

Die Oberfläche verwendet ein kontrastreiches Schwarz-Weiß-Design. Bei unbekannten Fragen zeigt AI PRO den erkannten Recherchetyp und die tatsächlich erzeugten Suchanfragen an. Die Anfrageplanung ist regelbasiert und verbessert die Suchformulierung; sie ist kein verborgenes großes Sprachmodell und garantiert keine korrekte Antwort.

## Einrichtung

1. Repository-Einstellungen → Pages öffnen.
2. Unter Build and deployment **GitHub Actions** auswählen.
3. Danach die GitHub-Pages-Adresse des Repositories öffnen.

## Trainingsablauf

Der GitHub-Workflow läuft alle sechs Stunden (UTC), außerdem bei Änderungen an `training-data.json`, `train.mjs` oder `training-config.json`. GitHub-Zeitpläne sind nicht sekundengenau und können verzögert werden. Die Läufe sind absichtlich begrenzt; ein endloser Workflow-Neustart würde GitHub-Aktionsminuten verbrauchen und ist nicht aktiviert.

Der Browser-Worker trainiert zusätzlich lokal, solange die Seite geöffnet ist. Browsertraining läuft nicht weiter, wenn die Seite geschlossen ist.

## Grenzen — bitte beachten

Das Modell hat 384 Eingabewerte, 256 Hidden-Neuronen und 10 Ausgabeklassen (101.130 trainierbare Gewichte und Biaswerte). Es ist ein **Intent-Klassifikator**, kein ChatGPT-ähnliches Sprachmodell. Es kann keine beliebigen Texte eigenständig verfassen oder komplexe Aufgaben allgemein lösen.

Die Antwort-Engine nutzt Wikipedia als externe Wissensquelle, nicht Google und kein generatives Sprachmodell. Die Relevanzbewertung wählt passende Suchtreffer und Sätze aus; sie versteht Inhalte nicht wie ein großes Sprachmodell und kann Zusammenhänge falsch einordnen. Wikipedia-Inhalte können Fehler enthalten; wichtige Aussagen sollten anhand der verlinkten Quelle geprüft werden. Bei niedriger Trefferqualität zeigt AI PRO nur mögliche Artikel und speichert keine Antwort.

Der gemeinsame Trainingsdatensatz enthält 90 deutsche Formulierungen aus zehn Intent-Klassen. Er verbessert die Erkennung dieser Themen und Frageformen, macht den Klassifikator aber nicht zu einem generativen Sprachmodell. Neu beigebrachte Fakten werden als Wissenseinträge gespeichert und nicht fälschlich als neue neuronale Antwortklassen behandelt.

Automatisch erzeugte Fragevarianten helfen beim Erkennen ähnlicher Formulierungen, liefern aber keine neuen Fakten. Lokales Wissen bleibt im jeweiligen Browser und wird nicht automatisch an GitHub oder andere Geräte übertragen.

## Dateien

- `index.html`: monochrome Oberfläche, Research Planner, Chat und Mehrquellen-Recherche.
- `worker.js`: lokaler neuronaler Klassifikator, IndexedDB-Gedächtnis und Browsertraining.
- `training-data.json`: gemeinsame Trainingsbeispiele.
- `train.mjs`: GitHub-Trainingsprogramm.
- `model.json`: veröffentlichtes Basismodell.
- `training-report.json`: Bericht des letzten Trainingslaufs.


## ESP32 Offline-Version

Eine erste lokale Firmware für den normalen ESP32-WROOM-32 / NodeMCU liegt unter [`ESP32/`](ESP32/). Sie startet einen eigenen WLAN-Hotspot und bietet einen kleinen persistenten Frage-Antwort-Speicher. Das ist ausdrücklich ein Offline-Prototyp mit Ähnlichkeitssuche, kein generatives ChatGPT-Sprachmodell. Siehe [`ESP32/README.md`](ESP32/README.md) für Einrichtung und Grenzen.
