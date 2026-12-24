// BolSathi client: mic -> 16 kHz PCM over WebSocket, reply audio or browser speech, teacher-style corrections.
const $ = (id) => document.getElementById(id);
const feed = $("feed");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const S = {
  ws: null, sessionId: null, ctx: null, stream: null, node: null, analyser: null, sampleRate: 16000,
  nextTime: 0, sources: [], turns: new Map(), live: false, speakingTTS: 0, mode: "idle", level: 0,
};

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function status(text, live = false) { const el = $("status"); el.textContent = text; el.classList.toggle("live", live); }
let toastTimer;
function toast(text) {
  const t = $("toast"); t.textContent = text; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 5000);
}

// ------------------------------------------------------------------ the ink drop
const orb = { canvas: $("orb"), ripples: [], lastRipple: 0, raf: 0 };
orb.ctx = orb.canvas.getContext("2d");

function setMode(mode) {
  S.mode = mode;
  $("orbBtn").setAttribute("aria-pressed", String(S.live));
  $("orbBtn").setAttribute("aria-label", S.live ? "Stop speaking" : "Start speaking");
  if (!orb.raf) orb.raf = requestAnimationFrame(drawOrb);
}

function micLevel() {
  if (!S.analyser) return 0;
  const buf = new Float32Array(S.analyser.fftSize);
  S.analyser.getFloatTimeDomainData(buf);
  let sum = 0; for (const v of buf) sum += v * v;
  return Math.min(1, Math.sqrt(sum / buf.length) * 6);
}

function roundRect(c, x, y, w, h, r) {
  c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}

function drawOrb(now) {
  const c = orb.ctx, W = orb.canvas.width, H = orb.canvas.height, cx = W / 2, cy = H / 2;
  const t = now / 1000;
  const speaking = S.sources.length > 0 || S.speakingTTS > 0;
  const mode = speaking ? "speaking" : S.mode;
  S.level += ((mode === "listening" ? micLevel() : 0) - S.level) * 0.25;

  c.clearRect(0, 0, W, H);
  const base = W * 0.36;

  if (mode === "speaking" && !reduceMotion) {           // Sathi's voice: rings spreading through the ink
    if (now - orb.lastRipple > 520) { orb.ripples.push(now); orb.lastRipple = now; }
    orb.ripples = orb.ripples.filter((r0) => now - r0 < 1600);
    for (const r0 of orb.ripples) {
      const p = (now - r0) / 1600;
      c.beginPath(); c.arc(cx, cy, base * (1 + p * 0.62), 0, Math.PI * 2);
      c.strokeStyle = `rgba(38, 67, 196, ${0.35 * (1 - p)})`; c.lineWidth = 3; c.stroke();
    }
  } else {
    orb.ripples = [];
  }
  if (mode === "listening") {                           // your voice: the drop swells with loudness
    c.beginPath(); c.arc(cx, cy, base * (1.12 + S.level * 0.45), 0, Math.PI * 2);
    c.fillStyle = `rgba(38, 67, 196, ${0.10 + S.level * 0.12})`; c.fill();
  }

  const amp = reduceMotion ? 0 : { idle: 0, listening: 0.035 + S.level * 0.22, thinking: 0.05, speaking: 0.045 }[mode];
  const spin = mode === "thinking" ? t * 2.2 : t;
  c.beginPath();
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * Math.PI * 2;
    const w = Math.sin(3 * a + spin * 1.3) * 0.5 + Math.sin(5 * a - spin * 0.9) * 0.3 + Math.sin(2 * a + spin * 2.1) * 0.2;
    const r = base * (1 + amp * w);
    const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
    if (i) c.lineTo(x, y); else c.moveTo(x, y);
  }
  const g = c.createRadialGradient(cx - base * 0.35, cy - base * 0.4, base * 0.1, cx, cy, base * 1.15);
  g.addColorStop(0, "#5B74F0"); g.addColorStop(0.55, "#2643C4"); g.addColorStop(1, "#16257A");
  c.fillStyle = g; c.fill();

  // glyph: microphone when idle, stop square when live
  c.fillStyle = "rgba(255,255,255,.95)";
  if (S.live) {
    const s = base * 0.32; roundRect(c, cx - s / 2, cy - s / 2, s, s, s * 0.22); c.fill();
  } else {
    const w = base * 0.24, h = base * 0.42;
    roundRect(c, cx - w / 2, cy - h * 0.62, w, h, w / 2); c.fill();
    c.strokeStyle = "rgba(255,255,255,.95)"; c.lineWidth = base * 0.06; c.lineCap = "round";
    c.beginPath(); c.arc(cx, cy - h * 0.12, w * 0.95, 0.15 * Math.PI, 0.85 * Math.PI); c.stroke();
    c.beginPath(); c.moveTo(cx, cy + h * 0.4); c.lineTo(cx, cy + h * 0.55); c.stroke();
  }

  const animate = !reduceMotion && (mode !== "idle" || orb.ripples.length);
  orb.raf = animate ? requestAnimationFrame(drawOrb) : 0;
}
drawOrb(performance.now());

// ------------------------------------------------------------------ learner + stats
async function learnerId() {
  let id = store.get("bolsathi.learner");
  if (id) return id;
  const r = await fetch("/api/learners", { method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: "Web learner", level: $("level").value }) });
  id = (await r.json()).id; store.set("bolsathi.learner", id);
  return id;
}

async function loadProof() {
  try {
    const s = await (await fetch("/api/stats")).json();
    if (s.sentences_corrected >= 10) {
      const p = $("proof");
      p.textContent = `${s.sentences_corrected.toLocaleString("en-IN")} sentences checked so far for ${s.learners.toLocaleString("en-IN")} learners.`;
      p.hidden = false;
    }
  } catch { /* stats are optional */ }
}
loadProof();

// ------------------------------------------------------------------ rendering
function turn(id) {
  if (!S.turns.has(id)) S.turns.set(id, {});
  return S.turns.get(id);
}
function addLine(kind, html) {
  $("hero").hidden = true;
  const li = document.createElement("li");
  li.className = `turn ${kind}`;
  li.innerHTML = `<span class="who">${kind === "learner" ? "You" : "Sathi"}</span><p class="said">${html}</p>`;
  feed.appendChild(li);
  li.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "end" });
  return li;
}
function underlineHindi(text, tokens) {
  if (!tokens.length) return esc(text);
  const set = new Set(tokens.map((t) => t.toLowerCase()));
  return text.split(/(\s+)/).map((w) => (set.has(w.replace(/[^\p{L}']/gu, "").toLowerCase()) ? `<span class="hi">${esc(w)}</span>` : esc(w))).join("");
}

function markedSentence(text, corrections) {
  // Mark the learner's sentence the way a teacher checks a copy: wrong span struck, the right one written after it.
  let html = esc(text);
  const placed = [], loose = [];
  for (const c of corrections) {
    if (c.category === "hinglish_mix" && c.original === c.corrected) continue;
    const needle = esc(c.original);
    const i = html.toLowerCase().indexOf(needle.toLowerCase());
    if (i < 0) { loose.push(c); continue; }
    const orig = html.slice(i, i + needle.length);
    html = html.slice(0, i) + `<del>${orig}</del>${c.corrected ? `<ins>${esc(c.corrected)}</ins>` : ""}` + html.slice(i + orig.length);
    placed.push(c);
  }
  return { html, placed, loose };
}

function renderCheck(ev) {
  const t = turn(ev.turn_id), fb = ev.feedback;
  const box = document.createElement("div");
  box.className = "check";
  let html = "";
  if (fb.is_correct && !fb.hindi_to_english.length) {
    html += `<p class="good"><span class="tick">✓</span>Correct. Well said.</p>`;
  } else {
    const m = markedSentence(ev.text, fb.corrections);
    if (m.placed.length) html += `<p class="fixed">${m.html}</p>`;
    for (const c of [...m.placed, ...m.loose]) {
      const head = m.loose.includes(c) ? `<b>${esc(c.original)} → ${esc(c.corrected)}.</b> ` : "";
      html += `<p class="why">${head}${esc(c.explanation_hi)}</p>`;
    }
    for (const h of fb.hindi_to_english) html += `<p class="swap"><span>${esc(h.hindi)}</span> in English: <b>${esc(h.english)}</b></p>`;
    if (fb.better_phrasing) html += `<p class="natural">More natural: <i>${esc(fb.better_phrasing)}</i></p>`;
  }
  html += `<p class="meta"><span class="vote">Was this check right? <button data-v="1">Yes</button> <button data-v="0">No</button></span>
           <span>checked in ${(ev.routing.latency_ms / 1000).toFixed(1)} s</span></p>`;
  box.innerHTML = html;
  box.querySelector(".vote").addEventListener("click", async (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const vote = e.currentTarget;
    vote.textContent = "Sending…";
    try {
      const r = await fetch("/api/feedback", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ session_id: S.sessionId, turn_id: ev.turn_id, helpful: b.dataset.v === "1" }) });
      vote.innerHTML = r.ok ? `<span class="thanks">Thanks, noted.</span>` : "Could not save your answer.";
    } catch { vote.textContent = "Could not save your answer."; }
  });
  (t.learner || feed.lastElementChild)?.appendChild(box);
  t.check = box;
}

function renderPronunciation(ev) {
  const t = turn(ev.turn_id), r = ev.report;
  const p = document.createElement("p");
  p.className = "pron";
  p.innerHTML = `Pronunciation ${Math.round(r.overall)}/100: ` + r.words.map((w) =>
    `<span class="w ${w.status}" title="expected /${esc(w.expected.join(" "))}/, heard /${esc(w.heard.join(" "))}/">${esc(w.word)}</span>`).join("");
  (t.check || t.learner)?.appendChild(p);
}

// ------------------------------------------------------------------ audio out
function playPcm(buf) {
  const ctx = S.ctx, pcm = new Int16Array(buf);
  const audio = ctx.createBuffer(1, pcm.length, S.sampleRate), ch = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = ctx.createBufferSource(); src.buffer = audio; src.connect(ctx.destination);
  const start = Math.max(ctx.currentTime + 0.02, S.nextTime);
  src.start(start); S.nextTime = start + audio.duration; S.sources.push(src);
  src.onended = () => { S.sources = S.sources.filter((s) => s !== src); };
  setMode(S.mode);
}
function speak(text) {
  if (!("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  const voices = speechSynthesis.getVoices();
  u.voice = voices.find((v) => v.lang === "en-IN") || voices.find((v) => v.lang.startsWith("en")) || null;
  u.lang = u.voice?.lang || "en-IN";
  u.onstart = () => { S.speakingTTS++; setMode(S.mode); };
  u.onend = u.onerror = () => { S.speakingTTS = Math.max(0, S.speakingTTS - 1); };
  speechSynthesis.speak(u);
}
function stopPlayback() {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  S.speakingTTS = 0;
  for (const s of S.sources) { try { s.stop(); } catch { /* already stopped */ } }
  S.sources = []; S.nextTime = 0;
}

// ------------------------------------------------------------------ events
function onEvent(ev) {
  switch (ev.type) {
    case "ready":
      S.sessionId = ev.session_id; S.sampleRate = ev.sample_rate;
      status(S.live ? "Listening. Say anything in English." : "Connected. Type a sentence or tap the ink drop.", S.live);
      break;
    case "plan": {
      const p = ev.plan, el = $("plan");
      el.hidden = false;
      el.innerHTML = `<h2>Today: ${esc(p.goal)}</h2>` + (p.drills.length ? `<p>Try one of these:</p><ul>${p.drills.map((d) => `<li>${esc(d)}</li>`).join("")}</ul>` : "");
      $("hero").hidden = true;
      break;
    }
    case "vad":
      if (ev.state === "speech_start") status("Listening…", true);
      else { status("Sathi is thinking…", true); setMode("thinking"); }
      break;
    case "transcript": {
      const t = turn(ev.turn_id);
      t.learner = addLine("learner", underlineHindi(ev.text, ev.code_mix.hindi_tokens));
      setMode("thinking");
      break;
    }
    case "reply_text": {
      const t = turn(ev.turn_id);
      if (!t.sathi) t.sathi = addLine("sathi", "");
      const said = t.sathi.querySelector(".said");
      said.textContent = (said.textContent + " " + ev.text).trim();
      status("Sathi is speaking. You can interrupt any time.", true);
      break;
    }
    case "speak": speak(ev.text); break;
    case "reply_end": setMode(S.live ? "listening" : "idle"); status(S.live ? "Your turn. Speak when ready." : "Your turn.", S.live); break;
    case "interrupted": stopPlayback(); turn(ev.turn_id).sathi?.classList.add("cut"); break;
    case "feedback": renderCheck(ev); break;
    case "pronunciation": renderPronunciation(ev); break;
    case "no_speech": status("I didn't catch that. Try speaking a little closer to the mic.", S.live); setMode(S.live ? "listening" : "idle"); break;
    case "error": toast(ev.message || "Something went wrong. Say it again."); setMode(S.live ? "listening" : "idle"); break;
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
  ws.onclose = (e) => {
    if (e.code === 1013) toast("Too many people are practising from your network right now. Try again in a minute.");
    S.ws = null; if (S.live) stopMic(); else status("Tap the ink drop to start");
  };
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error("connection failed")); });
  S.ws = ws;
}

async function ensureAudio() {
  S.ctx = S.ctx || new AudioContext();
  await S.ctx.resume();
}

async function startMic() {
  await ensureAudio();
  S.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  if (!S.ws) await connect();
  await S.ctx.audioWorklet.addModule("pcm-worklet.js");
  const src = S.ctx.createMediaStreamSource(S.stream);
  S.node = new AudioWorkletNode(S.ctx, "pcm-capture");
  S.node.port.onmessage = (e) => { if (S.ws?.readyState === 1) S.ws.send(e.data); };
  S.analyser = S.ctx.createAnalyser(); S.analyser.fftSize = 512;
  src.connect(S.node); src.connect(S.analyser);
  S.live = true; setMode("listening"); status("Listening. Say anything in English.", true);
}

function stopMic() {
  S.live = false;
  S.node?.disconnect(); S.analyser = null;
  S.stream?.getTracks().forEach((t) => t.stop()); S.stream = null;
  if (S.ws && S.ws.readyState <= 1) S.ws.close();
  S.ws = null; stopPlayback(); setMode("idle"); status("Stopped. Tap the ink drop to talk again.");
}

$("orbBtn").onclick = async () => {
  if (S.live) { stopMic(); return; }
  try { await startMic(); } catch (e) {
    console.error(e); stopMic();
    toast(e.name === "NotAllowedError" ? "Microphone is blocked. Allow it in the browser's site settings, or type below." : "Could not start the microphone. You can type below instead.");
  }
};

$("typed").onsubmit = async (e) => {
  e.preventDefault();
  const input = $("text"), text = input.value.trim();
  if (!text) return;
  const btn = document.querySelector(".send");
  btn.disabled = true;
  try {
    await ensureAudio();
    if (!S.ws) await connect();
    stopPlayback();
    S.ws.send(JSON.stringify({ type: "text_input", text }));
    input.value = ""; setMode("thinking"); status("Sathi is thinking…", true);
  } catch { toast("Could not reach Sathi. Check your internet and try again."); } finally { btn.disabled = false; }
};
