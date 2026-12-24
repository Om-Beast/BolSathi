// BolSathi browser client: mic -> 16 kHz PCM over WebSocket, plays reply audio, renders feedback.
const $ = (id) => document.getElementById(id);
const feed = $("feed");
const state = { ws: null, ctx: null, stream: null, node: null, sampleRate: 16000, nextTime: 0, sources: [],
                turns: new Map(), live: false };

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

function setStatus(t) { $("status").textContent = t; }
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

async function learnerId() {
  let id = store.get("bolsathi.learner");
  if (id) return id;
  const r = await fetch("/api/learners", { method: "POST", headers: { "content-type": "application/json" },
                                          body: JSON.stringify({ name: "Web learner", level: $("level").value }) });
  id = (await r.json()).id;
  store.set("bolsathi.learner", id);
  return id;
}

function turn(id) {
  if (!state.turns.has(id)) state.turns.set(id, { user: null, sathi: null, card: null });
  return state.turns.get(id);
}

function bubble(cls, html) {
  feed.querySelector(".empty")?.remove();
  const row = document.createElement("div");
  row.className = `msg ${cls}`;
  row.innerHTML = `<div class="bubble">${html}</div>`;
  feed.appendChild(row);
  row.scrollIntoView({ behavior: "smooth", block: "end" });
  return row.firstChild;
}

function highlightHindi(text, tokens) {
  if (!tokens.length) return esc(text);
  const set = new Set(tokens.map((t) => t.toLowerCase()));
  return text.split(/(\s+)/).map((w) => {
    const bare = w.replace(/[^\p{L}']/gu, "").toLowerCase();
    return set.has(bare) ? `<span class="hi">${esc(w)}</span>` : esc(w);
  }).join("");
}

function renderFeedback(ev) {
  const t = turn(ev.turn_id);
  const fb = ev.feedback;
  const card = document.createElement("div");
  card.className = "card" + (fb.is_correct ? "" : " has-errors");
  let html = fb.is_correct ? "<div class='row'>✅ Perfect sentence!</div>" : "";
  for (const c of fb.corrections) {
    const same = c.original === c.corrected;
    html += `<div class="row">${same ? "🗣 " + esc(c.original) : `<del>${esc(c.original)}</del> → <ins>${esc(c.corrected)}</ins>`}
             <div class="why">${esc(c.explanation_hi)}</div></div>`;
  }
  for (const h of fb.hindi_to_english) html += `<div class="row">🇮🇳 <b>${esc(h.hindi)}</b> → <ins>${esc(h.english)}</ins></div>`;
  if (fb.better_phrasing) html += `<div class="row">✨ Natural: <i>${esc(fb.better_phrasing)}</i></div>`;
  const r = ev.routing;
  html += `<div class="meta"><span>${esc(r.model)}${r.escalated ? " (escalated: " + esc(r.route_reason) + ")" : ""}</span>
           <span>${r.latency_ms} ms</span><span>$${r.cost_usd.toFixed(6)}</span></div>`;
  card.innerHTML = html;
  const anchor = t.user?.parentElement;
  anchor ? anchor.after(card) : feed.appendChild(card);
  t.card = card;
}

function renderPronunciation(ev) {
  const rep = ev.report;
  const t = turn(ev.turn_id);
  const div = document.createElement("div");
  div.className = "card pron";
  div.innerHTML = `<div class="row">🔊 Pronunciation <b>${rep.overall}</b>/100</div>` +
    rep.words.map((w) => `<span class="w ${w.status}" title="expected /${w.expected.join(" ")}/ heard /${w.heard.join(" ")}/">${esc(w.word)}</span>`).join("");
  (t.card || t.user?.parentElement || feed.lastChild).after(div);
}

// ------------------------------------------------------------------ audio out
function playPcm(buf) {
  const ctx = state.ctx;
  const pcm = new Int16Array(buf);
  const audio = ctx.createBuffer(1, pcm.length, state.sampleRate);
  const ch = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = audio;
  src.connect(ctx.destination);
  const start = Math.max(ctx.currentTime + 0.02, state.nextTime);
  src.start(start);
  state.nextTime = start + audio.duration;
  state.sources.push(src);
  src.onended = () => { state.sources = state.sources.filter((s) => s !== src); };
}

// Client-side speech (used when the server has no TTS, or a server TTS call failed).
function speak(text) {
  if (!("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  const voices = speechSynthesis.getVoices();
  u.voice = voices.find((v) => v.lang === "en-IN") || voices.find((v) => v.lang.startsWith("en")) || null;
  u.lang = u.voice?.lang || "en-IN";
  u.rate = 1.0;
  speechSynthesis.speak(u);
}

function stopPlayback() {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  for (const s of state.sources) { try { s.stop(); } catch { /* already stopped */ } }
  state.sources = [];
  state.nextTime = 0;
}

// ------------------------------------------------------------------ events
function onEvent(ev) {
  switch (ev.type) {
    case "ready":
      state.sampleRate = ev.sample_rate;
      $("mode").textContent = ev.mode === "real" ? "live models" : "offline demo";
      setStatus("Listening…");
      break;
    case "plan": {
      const p = ev.plan, el = $("plan");
      el.style.display = "block";
      el.innerHTML = `<h3>🎯 ${esc(p.goal)}</h3><div class="why">Focus: ${p.focus_categories.map(esc).join(", ")}</div>
                      <ul>${p.drills.map((d) => `<li>${esc(d)}</li>`).join("")}</ul>`;
      break;
    }
    case "vad":
      $("mic").classList.toggle("user-talking", ev.state === "speech_start");
      if (ev.state === "speech_end") setStatus("Thinking…");
      break;
    case "transcript":
      turn(ev.turn_id).user = bubble("user", highlightHindi(ev.text, ev.code_mix.hindi_tokens));
      break;
    case "reply_text": {
      const t = turn(ev.turn_id);
      if (!t.sathi) t.sathi = bubble("sathi", "");
      t.sathi.textContent = (t.sathi.textContent + " " + ev.text).trim();
      setStatus("Sathi is speaking…");
      break;
    }
    case "speak": speak(ev.text); break;
    case "reply_end": setStatus("Listening…"); break;
    case "interrupted":
      stopPlayback();
      turn(ev.turn_id).sathi?.classList.add("cut");
      break;
    case "feedback": renderFeedback(ev); break;
    case "pronunciation": renderPronunciation(ev); break;
    case "turn_metrics": {
      const t = turn(ev.turn_id);
      if (t.sathi && ev.voice_to_voice_ms) {
        const m = document.createElement("div");
        m.className = "meta";
        m.textContent = `⚡ ${Math.round(ev.voice_to_voice_ms)} ms to first audio · STT ${ev.stt_ms ?? "–"} · LLM ${ev.llm_ttft_ms ?? "–"} · TTS ${ev.tts_first_ms ?? "–"}`;
        t.sathi.appendChild(m);
      }
      break;
    }
    case "error": setStatus(ev.message || "Error"); break;
  }
}

// ------------------------------------------------------------------ session
async function connect() {
  const id = await learnerId();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const q = new URLSearchParams({ learner_id: id, level: $("level").value, plan: $("usePlan").checked });
  const ws = new WebSocket(`${proto}://${location.host}/ws/voice?${q}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : playPcm(m.data));
  ws.onclose = (e) => { setStatus(e.code === 1013 ? "Server busy, try again" : "Disconnected"); stopMic(); };
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  state.ws = ws;
}

async function startMic() {
  state.ctx = state.ctx || new AudioContext();
  await state.ctx.resume();
  await connect();
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  await state.ctx.audioWorklet.addModule("pcm-worklet.js");
  const src = state.ctx.createMediaStreamSource(state.stream);
  state.node = new AudioWorkletNode(state.ctx, "pcm-capture");
  state.node.port.onmessage = (e) => { if (state.ws?.readyState === 1) state.ws.send(e.data); };
  src.connect(state.node);
  state.live = true;
  $("mic").classList.add("live");
}

function stopMic() {
  state.live = false;
  $("mic").classList.remove("live", "user-talking");
  state.node?.disconnect();
  state.stream?.getTracks().forEach((t) => t.stop());
  if (state.ws && state.ws.readyState <= 1) state.ws.close();
  state.ws = null;
  stopPlayback();
}

$("mic").onclick = async () => {
  if (state.live) { stopMic(); setStatus("Stopped"); return; }
  try { await startMic(); } catch (e) { setStatus("Mic/connection failed"); console.error(e); stopMic(); }
};

$("typed").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  if (!state.ws) { state.ctx = state.ctx || new AudioContext(); await state.ctx.resume(); await connect(); }
  stopPlayback();
  state.ws.send(JSON.stringify({ type: "text_input", text }));
  $("text").value = "";
};
