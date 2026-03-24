/**
 * WebSocket client + mic capture (resampled to 16 kHz mono int16 PCM).
 */

const WS_PATH = "/ws/translate";

const el = {
  srcLang: document.getElementById("src-lang"),
  tgtLang: document.getElementById("tgt-lang"),
  recordBtn: document.getElementById("record-btn"),
  recordHint: document.getElementById("record-hint"),
  translationText: document.getElementById("translation-text"),
  player: document.getElementById("player"),
  errorMsg: document.getElementById("error-msg"),
  connStatus: document.getElementById("conn-status"),
};

const TARGET_SAMPLE_RATE = 16000;

let ws = null;
let reconnectTimer = null;
let mediaStream = null;
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;

function setConnStatus(state) {
  el.connStatus.classList.remove(
    "conn-status--disconnected",
    "conn-status--connecting",
    "conn-status--ready",
  );
  if (state === "ready") {
    el.connStatus.textContent = "Connected";
    el.connStatus.classList.add("conn-status--ready");
  } else if (state === "connecting") {
    el.connStatus.textContent = "Connecting…";
    el.connStatus.classList.add("conn-status--connecting");
  } else {
    el.connStatus.textContent = "Disconnected";
    el.connStatus.classList.add("conn-status--disconnected");
  }
}

function showError(message) {
  if (!message) {
    el.errorMsg.hidden = true;
    el.errorMsg.textContent = "";
    return;
  }
  el.errorMsg.hidden = false;
  el.errorMsg.textContent = message;
}

function wsUrl() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${WS_PATH}`;
}

function connectWs() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  setConnStatus("connecting");
  showError(null);

  const socket = new WebSocket(wsUrl());
  ws = socket;

  socket.addEventListener("open", () => {
    clearTimeout(reconnectTimer);
    setConnStatus("ready");
    el.recordBtn.disabled = false;
    el.srcLang.disabled = false;
    el.tgtLang.disabled = false;
    el.recordHint.textContent = "Hold the button while speaking, then release to translate.";
  });

  socket.addEventListener("close", () => {
    setConnStatus("disconnected");
    el.recordBtn.disabled = true;
    reconnectTimer = window.setTimeout(connectWs, 2000);
  });

  socket.addEventListener("error", () => {
    showError("WebSocket error. Retrying…");
  });

  socket.addEventListener("message", async (ev) => {
    let data;
    try {
      data = JSON.parse(ev.data);
    } catch {
      showError("Invalid response from server.");
      return;
    }
    if (!data.ok) {
      showError(data.error || "Translation failed.");
      return;
    }
    showError(null);
    el.translationText.textContent = data.text || "(no text)";

    if (data.audio) {
      const binary = Uint8Array.from(atob(data.audio), (c) => c.charCodeAt(0));
      const blob = new Blob([binary], { type: "audio/wav" });
      const url = URL.createObjectURL(blob);
      el.player.src = url;
      try {
        await el.player.play();
      } catch {
        /* autoplay may be blocked; user can press play */
      }
    }
  });
}

/**
 * Decode recorded blob to mono 16 kHz Int16Array.
 */
async function blobToPcm16(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new AudioContext();
  const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));
  await ctx.close();

  const duration = audioBuffer.duration;
  const length = Math.max(1, Math.ceil(duration * TARGET_SAMPLE_RATE));
  const offline = new OfflineAudioContext(1, length, TARGET_SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  const ch0 = rendered.getChannelData(0);
  const out = new Int16Array(ch0.length);
  for (let i = 0; i < ch0.length; i++) {
    const s = Math.max(-1, Math.min(1, ch0[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

async function sendTranslation(pcm) {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    showError("Not connected to server.");
    return;
  }
  const srcLang = el.srcLang.value;
  const tgtLang = el.tgtLang.value;
  ws.send(JSON.stringify({ src_lang: srcLang, tgt_lang: tgtLang }));
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  ws.send(bytes);
}

async function startRecording() {
  showError(null);
  if (!mediaStream) {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      showError("Microphone access denied or unavailable.");
      return;
    }
  }

  recordedChunks = [];
  const options = { mimeType: MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4" };
  mediaRecorder = new MediaRecorder(mediaStream, options);

  mediaRecorder.ondataavailable = (e) => {
    if (e.data.size > 0) recordedChunks.push(e.data);
  };

  mediaRecorder.onstop = async () => {
    const blob = new Blob(recordedChunks, { type: recordedChunks[0]?.type || "audio/webm" });
    recordedChunks = [];
    try {
      const pcm = await blobToPcm16(blob);
      await sendTranslation(pcm);
    } catch (err) {
      console.error(err);
      showError("Could not process recording.");
    }
  };

  mediaRecorder.start();
  isRecording = true;
  el.recordBtn.classList.add("record-btn--active");
  el.recordBtn.setAttribute("aria-pressed", "true");
  el.recordBtn.querySelector(".record-btn__label").textContent = "Release to translate";
}

function stopRecording() {
  if (!isRecording || !mediaRecorder || mediaRecorder.state === "inactive") {
    return;
  }
  mediaRecorder.stop();
  isRecording = false;
  el.recordBtn.classList.remove("record-btn--active");
  el.recordBtn.setAttribute("aria-pressed", "false");
  el.recordBtn.querySelector(".record-btn__label").textContent = "Hold to speak";
}

async function loadLanguages() {
  const res = await fetch("/languages");
  if (!res.ok) {
    showError("Could not load /languages (is the server up?).");
    return;
  }
  const data = await res.json();
  if (data.error) {
    showError(data.error);
    return;
  }

  el.srcLang.innerHTML = "";
  el.tgtLang.innerHTML = "";

  for (const item of data.source_languages || []) {
    const opt = document.createElement("option");
    opt.value = item.code;
    opt.textContent = `${item.label} (${item.code})`;
    el.srcLang.appendChild(opt);
  }
  for (const item of data.target_languages || []) {
    const opt = document.createElement("option");
    opt.value = item.code;
    opt.textContent = `${item.label} (${item.code})`;
    el.tgtLang.appendChild(opt);
  }

  const eng = (arr) => arr.querySelector('option[value="eng"]');
  if (eng(el.srcLang)) el.srcLang.value = "eng";
  const fra = el.tgtLang.querySelector('option[value="fra"]');
  if (fra) el.tgtLang.value = "fra";
}

function bindUi() {
  const down = (e) => {
    e.preventDefault();
    if (el.recordBtn.disabled) return;
    startRecording();
  };
  const up = (e) => {
    e.preventDefault();
    stopRecording();
  };

  el.recordBtn.addEventListener("pointerdown", down);
  el.recordBtn.addEventListener("pointerup", up);
  el.recordBtn.addEventListener("pointerleave", () => {
    if (isRecording) stopRecording();
  });
  el.recordBtn.addEventListener("pointercancel", () => {
    if (isRecording) stopRecording();
  });
}

async function init() {
  bindUi();
  await loadLanguages();
  connectWs();
}

init().catch((e) => {
  console.error(e);
  showError("Failed to start client.");
});
