# AI PRO auf dem ESP32 (erste Offline-Version)

Dieser Ordner ist ein separater Startpunkt für den normalen ESP32-WROOM-32 / NodeMCU. Er verändert die bestehende GitHub-Pages-KI nicht.

## Was diese Version kann

- Startet einen eigenen WLAN-Hotspot namens \`AI-PRO-ESP32\`.
- Stellt eine Chatseite unter \`http://192.168.4.1\` bereit.
- Speichert bis zu 18 Frage-Antwort-Paare dauerhaft im ESP32-NVS-Speicher.
- Sucht bei einer Frage nach ähnlichen gespeicherten Fragen.
- Funktioniert ohne Router, Internet, PC-Server oder externe KI-API.

## Was sie ausdrücklich noch nicht kann

Das ist ein lokaler Wissensspeicher mit Ähnlichkeitssuche, **kein generatives Sprachmodell**. Er kann keine beliebigen neuen Antworten wie ChatGPT formulieren und nicht selbstständig im Internet recherchieren. Dafür fehlen dem normalen ESP32-WROOM-32 RAM und Rechenleistung. Die GitHub-Pages-Version bleibt deshalb die Forschungs- und Trainingsumgebung; diese Firmware ist ein kleiner Offline-Ableger.

## Hochladen

1. Arduino IDE öffnen.
2. \`AIPro_ESP32.ino\` öffnen.
3. Board-Paket **esp32 by Espressif Systems** installieren.
4. Board **ESP32 Dev Module** auswählen (für viele NodeMCU-ESP32-Boards passend).
5. Upload starten.
6. Seriellen Monitor auf 115200 Baud stellen.
7. Mit dem WLAN \`AI-PRO-ESP32\` verbinden. Passwort: \`AIPro12345\`.
8. Im Browser \`http://192.168.4.1\` öffnen.

Ändere das WLAN-Passwort in der Quelldatei, bevor du den Hotspot mit anderen teilst.

## Nächste Ausbaustufen

1. Wissensspeicher von NVS auf LittleFS migrieren und exportierbar machen.
2. Bessere deutsche Tokenisierung und Trefferbewertung ergänzen.
3. Einen kleinen quantisierten Klassifikator als TFLite-Micro-/ESP-DL-Modell ergänzen, sofern Speicherbudget und Board-Variante passen.
4. Die Firmware mit reproduzierbaren Testfragen prüfen.

Ein echtes ChatGPT-großes Sprachmodell und dessen vollständiges Training passen nicht auf einen normalen ESP32.
