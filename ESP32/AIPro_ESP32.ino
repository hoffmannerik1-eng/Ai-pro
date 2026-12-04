#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>

// AI PRO ESP32: fully local question/answer memory starter.
// This is retrieval, not a generative language model.
const char* AP_NAME = "AI-PRO-ESP32";
const char* AP_PASSWORD = "AIPro12345"; // Change this before sharing the device.

WebServer server(80);
Preferences memoryStore;
const uint8_t MAX_ITEMS = 18;
uint8_t nextSlot = 0;

String jsonEscape(const String& input) {
  String out;
  for (size_t i = 0; i < input.length(); i++) {
    char c = input[i];
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if ((uint8_t)c >= 32) out += c;
  }
  return out;
}

String clean(String value) {
  value.toLowerCase();
  value.replace("?", " "); value.replace("!", " ");
  value.replace(".", " "); value.replace(",", " ");
  value.replace(":", " "); value.replace(";", " ");
  value.replace("-", " "); value.replace("_", " ");
  value.trim();
  while (value.indexOf("  ") >= 0) value.replace("  ", " ");
  return value;
}

float similarity(const String& question, const String& stored) {
  String q = clean(question), s = clean(stored);
  if (!q.length() || !s.length()) return 0;
  if (q == s) return 1.0f;
  if (s.indexOf(q) >= 0 || q.indexOf(s) >= 0) return 0.88f;

  int matches = 0, qCount = 0, sCount = 0;
  int pos = 0;
  while (pos < q.length()) {
    int end = q.indexOf(' ', pos);
    if (end < 0) end = q.length();
    String word = q.substring(pos, end);
    if (word.length() > 2 && word != "was" && word != "wie" && word != "ist" && word != "und" && word != "ich" && word != "der" && word != "die" && word != "das") {
      qCount++;
      if (s.indexOf(word) >= 0) matches++;
    }
    pos = end + 1;
  }
  pos = 0;
  while (pos < s.length()) {
    int end = s.indexOf(' ', pos);
    if (end < 0) end = s.length();
    String word = s.substring(pos, end);
    if (word.length() > 2 && word != "was" && word != "wie" && word != "ist" && word != "und" && word != "ich" && word != "der" && word != "die" && word != "das") sCount++;
    pos = end + 1;
  }
  if (!qCount || !sCount) return 0;
  return (float)matches / (float)qCount * 0.7f + (float)matches / (float)sCount * 0.3f;
}

void sendJson(const String& body) {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json; charset=utf-8", body);
}

void handleChat() {
  String question = server.arg("q");
  if (!question.length()) { sendJson("{\"answer\":\"Schreib mir eine Frage.\",\"known\":false}"); return; }

  float bestScore = 0;
  String bestAnswer = "";
  for (uint8_t i = 0; i < MAX_ITEMS; i++) {
    String q = memoryStore.getString(("q" + String(i)).c_str(), "");
    if (!q.length()) continue;
    float score = similarity(question, q);
    if (score > bestScore) {
      bestScore = score;
      bestAnswer = memoryStore.getString(("a" + String(i)).c_str(), "");
    }
  }

  if (bestScore >= 0.48f) {
    sendJson("{\"answer\":\"" + jsonEscape(bestAnswer) + "\",\"known\":true,\"match\":" + String(bestScore, 2) + "}");
  } else {
    sendJson("{\"answer\":\"Das weiß ich noch nicht. Du kannst mir diese Frage über 'Wissen beibringen' beibringen.\",\"known\":false}");
  }
}

void handleTeach() {
  String question = server.arg("q");
  String answer = server.arg("a");
  question.trim(); answer.trim();
  if (question.length() < 2 || answer.length() < 1) {
    server.send(400, "application/json", "{\"error\":\"Frage und Antwort fehlen.\"}");
    return;
  }
  String qKey = "q" + String(nextSlot);
  String aKey = "a" + String(nextSlot);
  memoryStore.putString(qKey.c_str(), question.substring(0, 180));
  memoryStore.putString(aKey.c_str(), answer.substring(0, 700));
  nextSlot = (nextSlot + 1) % MAX_ITEMS;
  memoryStore.putUChar("next", nextSlot);
  sendJson("{\"saved\":true,\"message\":\"Wissen lokal gespeichert.\"}");
}

const char PAGE[] PROGMEM = R"HTML(
<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI PRO ESP32</title><style>
body{margin:0;background:#07100b;color:#effff4;font:16px system-ui;max-width:760px;padding:22px;margin:auto}
h1{color:#52ffa1}#chat{height:55vh;overflow:auto;border:1px solid #28543a;border-radius:14px;padding:12px}
p{padding:10px;background:#102419;border-radius:10px;white-space:pre-wrap}
input,textarea,button{box-sizing:border-box;width:100%;margin-top:9px;padding:12px;border-radius:9px;border:1px solid #37694a;background:#0b1a10;color:white}
button{background:#176438;cursor:pointer;font-weight:bold}small{color:#9bb8a4}
</style><h1>AI PRO · ESP32</h1><small>Lokaler Betrieb · keine Cloud · Wissen bleibt auf dem ESP32</small>
<div id="chat"><p>Hallo! Ich bin AI PRO auf deinem ESP32. Bring mir Fragen und Antworten bei.</p></div>
<input id="q" placeholder="Deine Frage"><button onclick="ask()">Senden</button>
<h3>Wissen beibringen</h3><input id="tq" placeholder="Frage"><textarea id="ta" placeholder="Richtige Antwort"></textarea><button onclick="teach()">Speichern</button>
<script>
const chat=document.querySelector('#chat'),q=document.querySelector('#q');
function line(t){let p=document.createElement('p');p.textContent=t;chat.append(p);chat.scrollTop=chat.scrollHeight}
async function ask(){let v=q.value.trim();if(!v)return;line('Du: '+v);q.value='';try{let r=await fetch('/api/chat?q='+encodeURIComponent(v)).then(x=>x.json());line('AI PRO: '+r.answer)}catch(e){line('Verbindung zum ESP32 fehlgeschlagen.')}}
async function teach(){let question=document.querySelector('#tq').value,answer=document.querySelector('#ta').value;let r=await fetch('/api/teach?q='+encodeURIComponent(question)+'&a='+encodeURIComponent(answer)).then(x=>x.json());line(r.message||r.error||'Fertig');}
q.addEventListener('keydown',e=>{if(e.key==='Enter')ask()});
</script></html>
)HTML";

void setup() {
  Serial.begin(115200);
  memoryStore.begin("aipro", false);
  nextSlot = memoryStore.getUChar("next", 0);

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_NAME, AP_PASSWORD);
  Serial.print("AI PRO URL: http://");
  Serial.println(WiFi.softAPIP());

  server.on("/", HTTP_GET, [](){ server.send_P(200, "text/html; charset=utf-8", PAGE); });
  server.on("/api/chat", HTTP_GET, handleChat);
  server.on("/api/teach", HTTP_GET, handleTeach);
  server.onNotFound([](){ server.send(404, "text/plain", "Not found"); });
  server.begin();
}
void loop() { server.handleClient(); }
