const state = {
  voices: [],
  history: [],
  selectedVoiceId: null,
  pendingFile: null,
  recordedBlob: null,
  mediaRecorder: null,
  recordChunks: [],
  recordTimerId: null,
  recordSeconds: 0,
  previewAudio: null,
  previewVoiceId: null,
  previewPaused: false,
};

const els = {
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  tabUploadBtn: document.getElementById("tabUploadBtn"),
  tabRecordBtn: document.getElementById("tabRecordBtn"),
  uploadTab: document.getElementById("uploadTab"),
  recordTab: document.getElementById("recordTab"),
  dropzone: document.getElementById("dropzone"),
  dropzoneTitle: document.getElementById("dropzoneTitle"),
  voiceFileInput: document.getElementById("voiceFileInput"),
  voiceNameInput: document.getElementById("voiceNameInput"),
  uploadVoiceBtn: document.getElementById("uploadVoiceBtn"),
  recordTimer: document.getElementById("recordTimer"),
  recordHint: document.getElementById("recordHint"),
  recordToggleBtn: document.getElementById("recordToggleBtn"),
  recordedVoiceName: document.getElementById("recordedVoiceName"),
  saveRecordedBtn: document.getElementById("saveRecordedBtn"),
  voicesList: document.getElementById("voicesList"),
  clearVoiceSelectionBtn: document.getElementById("clearVoiceSelectionBtn"),
  selectedVoiceLabel: document.getElementById("selectedVoiceLabel"),
  synthesizeForm: document.getElementById("synthesizeForm"),
  textInput: document.getElementById("textInput"),
  charCount: document.getElementById("charCount"),
  exaggerationSlider: document.getElementById("exaggerationSlider"),
  exaggerationVal: document.getElementById("exaggerationVal"),
  cfgSlider: document.getElementById("cfgSlider"),
  cfgVal: document.getElementById("cfgVal"),
  generateBtn: document.getElementById("generateBtn"),
  generateBtnText: document.getElementById("generateBtnText"),
  toastBox: document.getElementById("toastBox"),
  playerBox: document.getElementById("playerBox"),
  playerTitle: document.getElementById("playerTitle"),
  playerSub: document.getElementById("playerSub"),
  audioPlayer: document.getElementById("audioPlayer"),
  downloadAudioLink: document.getElementById("downloadAudioLink"),
  downloadMp3Link: document.getElementById("downloadMp3Link"),
  historyList: document.getElementById("historyList"),
  historyCount: document.getElementById("historyCount"),
};


function errMsg(data, fallback) {
  const d = data && data.detail;
  if (!d) return fallback;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((x) => x.msg || JSON.stringify(x)).join("; ");
  return JSON.stringify(d);
}

// fetch wrapper: always returns parsed JSON, throws Error with server `detail` message.
async function api(url, opts, fallback = "Xatolik yuz berdi") {
  let res;
  try {
    res = await fetch(url, opts);
  } catch {
    throw new Error("Server bilan aloqa yo'q. Internetni tekshiring.");
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (!res.ok) throw new Error(errMsg(data, `${fallback} (HTTP ${res.status})`));
  return data || {};
}

function extForMime(mime) {
  if (!mime) return "webm";
  if (mime.includes("ogg")) return "ogg";
  if (mime.includes("mp4") || mime.includes("aac")) return "m4a";
  if (mime.includes("wav")) return "wav";
  return "webm";
}

function showToast(msg, type = "info") {
  els.toastBox.textContent = msg;
  els.toastBox.className = `toast ${type}`;
  els.toastBox.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => els.toastBox.classList.add("hidden"), 4500);
}

async function fetchHealth() {
  try {
    const data = await api("api/health");
    const st = data.status;
    if (st.mode === "chatterbox") {
      els.statusDot.className = "status-indicator gpu";
      const hw = st.gpu_name ? st.gpu_name : st.device.toUpperCase();
      els.statusText.textContent = `Chatterbox Uzbek (${hw})`;
    } else {
      els.statusDot.className = "status-indicator demo";
      els.statusText.textContent = "Demo rejim (CPU preview)";
    }
  } catch {
    els.statusText.textContent = "Server bilan aloqa yo'q";
  }
}

function stopPreviewAudio() {
  if (state.previewAudio) {
    state.previewAudio.pause();
    state.previewAudio.currentTime = 0;
  }
  state.previewAudio = null;
  state.previewVoiceId = null;
  state.previewPaused = false;
}

function setSelectedVoice(voiceId) {
  state.selectedVoiceId = voiceId;
  try {
    localStorage.setItem("uzvc_selected_voice", voiceId || "__default__");
  } catch {
    /* ignore storage errors */
  }
}

async function fetchVoices() {
  let data = {};
  try {
    data = await api("api/voices");
  } catch (err) {
    showToast(err.message, "error");
  }
  state.voices = data.voices || [];

  let savedChoice = null;
  try {
    savedChoice = localStorage.getItem("uzvc_selected_voice");
  } catch {
    /* ignore */
  }

  if (state.selectedVoiceId && state.voices.some((v) => v.id === state.selectedVoiceId)) {
    // keep current selection
  } else if (savedChoice === "__default__") {
    state.selectedVoiceId = null;
  } else if (savedChoice && state.voices.some((v) => v.id === savedChoice)) {
    state.selectedVoiceId = savedChoice;
  } else if (state.voices.length > 0) {
    state.selectedVoiceId = state.voices[0].id;
  } else {
    state.selectedVoiceId = null;
  }

  renderVoices();
}

async function fetchHistory() {
  let data = {};
  try {
    data = await api("api/history");
  } catch (err) {
    showToast(err.message, "error");
  }
  state.history = data.history || [];
  renderHistory();
}

function renderVoices() {
  if (!state.voices.length) {
    els.voicesList.innerHTML =
      '<p class="empty-state">Hozircha saqlangan ovozlar yo\'q. Yuqoridan yuklang yoki standart ovozdan foydalaning.</p>';
    updateSelectedVoiceLabel();
    return;
  }

  els.voicesList.innerHTML = "";
  for (const voice of state.voices) {
    const isSelected = state.selectedVoiceId === voice.id;
    const isPreviewing = state.previewVoiceId === voice.id && state.previewAudio;

    const item = document.createElement("div");
    item.className = `voice-item ${isSelected ? "selected" : ""}`;
    item.tabIndex = 0;
    item.setAttribute("role", "button");
    item.setAttribute("aria-pressed", String(isSelected));
    const choose = () => {
      setSelectedVoice(voice.id);
      renderVoices();
    };
    item.onclick = choose;
    item.onkeydown = (e) => {
      if (e.target === item && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        choose();
      }
    };

    const info = document.createElement("div");
    info.className = "voice-info";
    const dur = voice.duration ? `${voice.duration}s` : `${voice.size_kb} KB`;
    const badge = isSelected ? " • ✓ Tanlangan" : "";
    info.innerHTML = `
      <div class="voice-name">${escapeHtml(voice.name)}</div>
      <div class="voice-meta">${dur}${badge}</div>
    `;

    const actions = document.createElement("div");
    actions.className = "voice-actions";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "icon-btn";
    if (isPreviewing) {
      playBtn.textContent = state.previewPaused ? "Davom ettirish" : "Pauza";
    } else {
      playBtn.textContent = "Tinglash";
    }
    playBtn.onclick = (e) => {
      e.stopPropagation();
      if (state.previewVoiceId === voice.id && state.previewAudio) {
        if (state.previewPaused) {
          state.previewAudio.play().catch(() => showToast("Audioni ijro etib bo'lmadi.", "error"));
          state.previewPaused = false;
        } else {
          state.previewAudio.pause();
          state.previewPaused = true;
        }
        renderVoices();
        return;
      }

      stopPreviewAudio();
      const audio = new Audio(`api/voices/file/${encodeURIComponent(voice.filename)}`);
      state.previewAudio = audio;
      state.previewVoiceId = voice.id;
      state.previewPaused = false;
      audio.onended = () => {
        stopPreviewAudio();
        renderVoices();
      };
      audio.onerror = () => {
        stopPreviewAudio();
        renderVoices();
        showToast("Audioni ijro etib bo'lmadi.", "error");
      };
      audio.play().catch(() => {
        stopPreviewAudio();
        renderVoices();
        showToast("Audioni ijro etib bo'lmadi.", "error");
      });
      renderVoices();
    };

    actions.append(playBtn);

    if (isPreviewing) {
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "icon-btn";
      stopBtn.textContent = "To'xtatish";
      stopBtn.onclick = (e) => {
        e.stopPropagation();
        stopPreviewAudio();
        renderVoices();
      };
      actions.append(stopBtn);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "icon-btn danger";
    delBtn.textContent = "O'chirish";
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      try {
        if (state.previewVoiceId === voice.id) stopPreviewAudio();
        await api(`api/voices/${encodeURIComponent(voice.id)}`, { method: "DELETE" }, "O'chirishda xatolik");
        if (state.selectedVoiceId === voice.id) setSelectedVoice(null);
        await fetchVoices();
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    actions.append(delBtn);
    item.append(info, actions);
    els.voicesList.appendChild(item);
  }
  updateSelectedVoiceLabel();
}

function updateSelectedVoiceLabel() {
  const v = state.voices.find((item) => item.id === state.selectedVoiceId);
  els.selectedVoiceLabel.textContent = v ? v.name : "Standart ovoz";
  if (typeof updateDubVoiceHint === "function") updateDubVoiceHint();
}

function renderHistory() {
  els.historyCount.textContent = `${state.history.length} ta`;
  if (!state.history.length) {
    els.historyList.innerHTML = '<p class="empty-state">Hali audio yaratilmagan.</p>';
    return;
  }

  els.historyList.innerHTML = "";
  for (const item of state.history) {
    const row = document.createElement("div");
    row.className = "history-item";

    const info = document.createElement("div");
    info.className = "voice-info";
    info.innerHTML = `
      <div class="history-text">${escapeHtml(item.text)}</div>
      <div class="history-meta">${escapeHtml(item.voice_name)} • ${item.duration}s • ${item.engine}</div>
    `;

    const actions = document.createElement("div");
    actions.className = "voice-actions";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "icon-btn";
    playBtn.textContent = "Tinglash";
    playBtn.onclick = () => playOutputItem(item);

    const dlLink = document.createElement("a");
    dlLink.className = "icon-btn";
    dlLink.href = `api/audio/${encodeURIComponent(item.filename)}`;
    dlLink.download = item.filename;
    dlLink.textContent = "WAV";
    dlLink.style.textDecoration = "none";

    const dlMp3Link = document.createElement("a");
    dlMp3Link.className = "icon-btn";
    dlMp3Link.href = `api/audio/${encodeURIComponent(item.filename)}?format=mp3`;
    dlMp3Link.download = item.filename.replace(/\.wav$/i, ".mp3");
    dlMp3Link.textContent = "MP3";
    dlMp3Link.style.textDecoration = "none";

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "icon-btn danger";
    delBtn.textContent = "×";
    delBtn.title = "O'chirish";
    delBtn.onclick = async () => {
      try {
        await api(`api/history/${encodeURIComponent(item.id)}`, { method: "DELETE" }, "O'chirishda xatolik");
        await fetchHistory();
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    actions.append(playBtn, dlLink, dlMp3Link, delBtn);
    row.append(info, actions);
    els.historyList.appendChild(row);
  }
}

function playOutputItem(item) {
  const url = `api/audio/${encodeURIComponent(item.filename)}`;
  els.playerBox.classList.remove("hidden");
  els.playerTitle.textContent = `Ovoz: ${item.voice_name}`;
  els.playerSub.textContent = `${item.duration} soniya • ${item.sample_rate} Hz • ${item.engine}`;
  els.audioPlayer.src = url;
  els.downloadAudioLink.href = url;
  els.downloadAudioLink.download = item.filename;
  if (els.downloadMp3Link) {
    els.downloadMp3Link.href = `${url}?format=mp3`;
    els.downloadMp3Link.download = item.filename.replace(/\.wav$/i, ".mp3");
  }
  els.audioPlayer.play().catch(() => {});
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Tabs
function setVoiceTab(record) {
  els.tabRecordBtn.classList.toggle("active", record);
  els.tabUploadBtn.classList.toggle("active", !record);
  els.tabRecordBtn.setAttribute("aria-selected", String(record));
  els.tabUploadBtn.setAttribute("aria-selected", String(!record));
  els.recordTab.classList.toggle("hidden", !record);
  els.uploadTab.classList.toggle("hidden", record);
}
els.tabUploadBtn.onclick = () => setVoiceTab(false);
els.tabRecordBtn.onclick = () => setVoiceTab(true);

// File upload (drag-and-drop + click)
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

function extractDroppedFile(dt) {
  if (!dt) return null;
  if (dt.files && dt.files.length > 0) return dt.files[0];
  if (dt.items && dt.items.length > 0) {
    for (const item of dt.items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) return f;
      }
    }
  }
  return null;
}

function handleSelectedFile(file) {
  if (!file) return;
  state.pendingFile = file;
  els.dropzoneTitle.textContent = `Tanlandi: ${file.name}`;
  if (!els.voiceNameInput.value.trim()) {
    els.voiceNameInput.value = file.name.replace(/\.[^/.]+$/, "");
  }
  els.uploadVoiceBtn.disabled = false;
  showToast(`Fayl tanlandi: "${file.name}". Endi "Saqlash" tugmasini bosing.`, "info");
}

els.voiceFileInput.onchange = (e) => handleSelectedFile(e.target.files[0]);

["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    els.dropzone.classList.add("dragover");
  });
});

["dragleave", "dragend"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    els.dropzone.classList.remove("dragover");
  });
});

els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  els.dropzone.classList.remove("dragover");
  const file = extractDroppedFile(e.dataTransfer);
  if (!file) {
    showToast("Faylni o'qib bo'lmadi. Qayta tashlab ko'ring yoki ustiga bosib tanlang.", "error");
    return;
  }
  handleSelectedFile(file);
});

els.uploadVoiceBtn.onclick = async () => {
  if (!state.pendingFile) return;
  const name = els.voiceNameInput.value.trim() || "Yangi ovoz";
  const form = new FormData();
  form.append("name", name);
  form.append("file", state.pendingFile);

  els.uploadVoiceBtn.disabled = true;
  try {
    const data = await api("api/voices", { method: "POST", body: form }, "Yuklashda xatolik");

    setSelectedVoice(data.voice.id);
    state.pendingFile = null;
    els.voiceNameInput.value = "";
    els.voiceFileInput.value = "";
    els.dropzoneTitle.textContent = "Audio faylni tanlang yoki shu yerga tashlang";
    await fetchVoices();
    showToast(`"${data.voice.name}" ovozi saqlandi!`, "success");
  } catch (err) {
    showToast(err.message, "error");
    els.uploadVoiceBtn.disabled = false;
  }
};

// Mic recorder
els.recordToggleBtn.onclick = async () => {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
    clearInterval(state.recordTimerId);
    els.recordToggleBtn.textContent = "Qayta yozish";
    els.recordToggleBtn.classList.remove("recording");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.recordChunks = [];
    state.recordedBlob = null;
    state.recordSeconds = 0;
    els.recordTimer.textContent = "00:00";
    els.saveRecordedBtn.disabled = true;

    if (typeof MediaRecorder === "undefined") {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error("Brauzer yozishni qo'llamaydi");
    }
    const recorder = new MediaRecorder(stream);
    state.mediaRecorder = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) state.recordChunks.push(e.data);
    };

    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      state.recordedBlob = new Blob(state.recordChunks, { type: recorder.mimeType || "audio/webm" });
      els.saveRecordedBtn.disabled = false;
      els.recordHint.textContent = "Yozuv tayyor! Nom berib saqlang.";
    };

    recorder.start();
    els.recordToggleBtn.textContent = "To'xtatish";
    els.recordToggleBtn.classList.add("recording");
    els.recordHint.textContent = "Yozilmoqda... 6–15 soniya gapiring";

    state.recordTimerId = setInterval(() => {
      state.recordSeconds += 1;
      const mins = String(Math.floor(state.recordSeconds / 60)).padStart(2, "0");
      const secs = String(state.recordSeconds % 60).padStart(2, "0");
      els.recordTimer.textContent = `${mins}:${secs}`;
    }, 1000);
  } catch (err) {
    showToast("Mikrofonga ruxsat berilmadi yoki mikrofon topilmadi.", "error");
  }
};

els.saveRecordedBtn.onclick = async () => {
  if (!state.recordedBlob) return;
  const name = els.recordedVoiceName.value.trim() || `Mikrofon ${new Date().toLocaleTimeString()}`;
  const form = new FormData();
  form.append("name", name);
  form.append("file", state.recordedBlob, `recording.${extForMime(state.recordedBlob.type)}`);

  els.saveRecordedBtn.disabled = true;
  try {
    const data = await api("api/voices", { method: "POST", body: form }, "Saqlashda xatolik");
    setSelectedVoice(data.voice.id);
    state.recordedBlob = null;
    els.recordedVoiceName.value = "";
    els.recordTimer.textContent = "00:00";
    await fetchVoices();
    showToast(`"${data.voice.name}" ovozi saqlandi!`, "success");
  } catch (err) {
    showToast(err.message, "error");
    els.saveRecordedBtn.disabled = false;
  }
};

els.clearVoiceSelectionBtn.onclick = () => {
  setSelectedVoice(null);
  renderVoices();
};

// Sliders & Textarea
els.textInput.oninput = () => {
  els.charCount.textContent = `${els.textInput.value.length} / 2000`;
};

document.querySelectorAll(".chip").forEach((chip) => {
  chip.onclick = () => {
    els.textInput.value = chip.dataset.text || "";
    els.charCount.textContent = `${els.textInput.value.length} / 2000`;
  };
});

els.exaggerationSlider.oninput = () => {
  els.exaggerationVal.textContent = Number(els.exaggerationSlider.value).toFixed(2);
};

els.cfgSlider.oninput = () => {
  els.cfgVal.textContent = Number(els.cfgSlider.value).toFixed(2);
};

// Synthesize
els.synthesizeForm.onsubmit = async (e) => {
  e.preventDefault();
  const text = els.textInput.value.trim();
  if (!text) return;

  els.generateBtn.disabled = true;
  els.generateBtnText.textContent = "Audio yaratilmoqda...";

  const form = new FormData();
  form.append("text", text);
  if (state.selectedVoiceId) form.append("voice_id", state.selectedVoiceId);
  form.append("exaggeration", els.exaggerationSlider.value);
  form.append("cfg_weight", els.cfgSlider.value);

  try {
    const data = await api("api/synthesize", { method: "POST", body: form }, "Audio yaratishda xatolik");

    playOutputItem(data.item);
    await fetchHistory();
    showToast("Audio muvaffaqiyatli yaratildi!", "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    els.generateBtn.disabled = false;
    els.generateBtnText.textContent = "Audio yaratish";
  }
};

// Init
fetchHealth();
fetchVoices();
fetchHistory();

// ---------------- Video dublyaj ----------------
const dub = {
  tabs: { synth: document.getElementById("modeSynthBtn"), dub: document.getElementById("modeDubBtn") },
  synthPane: document.getElementById("synthPane"),
  dubPane: document.getElementById("dubPane"),
  form: document.getElementById("dubForm"),
  video: document.getElementById("dubVideoInput"),
  preview: document.getElementById("dubVideoPreview"),
  rows: document.getElementById("segRows"),
  addBtn: document.getElementById("addSegBtn"),
  srtToggle: document.getElementById("toggleSrtBtn"),
  srtBox: document.getElementById("srtBox"),
  srtInput: document.getElementById("srtInput"),
  srtApply: document.getElementById("applySrtBtn"),
  keepVol: document.getElementById("keepVolSlider"),
  keepVolVal: document.getElementById("keepVolVal"),
  fit: document.getElementById("fitModeSelect"),
  btn: document.getElementById("dubBtn"),
  btnText: document.getElementById("dubBtnText"),
  progress: document.getElementById("dubProgress"),
  progressText: document.getElementById("dubProgressText"),
  result: document.getElementById("dubResult"),
  resultVideo: document.getElementById("dubResultVideo"),
  resultSub: document.getElementById("dubResultSub"),
  dl: document.getElementById("dubDownloadLink"),
  previewUrl: null,
};

function setMode(isDub) {
  dub.tabs.dub.classList.toggle("active", isDub);
  dub.tabs.synth.classList.toggle("active", !isDub);
  dub.tabs.dub.setAttribute("aria-selected", String(isDub));
  dub.tabs.synth.setAttribute("aria-selected", String(!isDub));
  dub.dubPane.classList.toggle("hidden", !isDub);
  dub.synthPane.classList.toggle("hidden", isDub);
}
dub.tabs.synth.onclick = () => setMode(false);
dub.tabs.dub.onclick = () => setMode(true);

function addSegRow(start = "", end = "", text = "") {
  const row = document.createElement("div");
  row.className = "seg-row";
  const n = dub.rows.children.length + 1;
  row.innerHTML = `
    <input type="number" class="seg-start" min="0" step="0.1" placeholder="Boshi (s)" aria-label="Segment ${n} boshlanishi, soniya" />
    <input type="number" class="seg-end" min="0" step="0.1" placeholder="Oxiri (s)" aria-label="Segment ${n} tugashi, soniya" />
    <textarea class="seg-text" rows="1" placeholder="O'zbekcha matn" aria-label="Segment ${n} matni"></textarea>
    <button type="button" class="icon-btn danger" title="Qatorni o'chirish" aria-label="Segment ${n} ni o'chirish">×</button>
  `;
  row.querySelector(".seg-start").value = start;
  row.querySelector(".seg-end").value = end;
  row.querySelector(".seg-text").value = text;
  row.querySelector("button").onclick = () => {
    row.remove();
  };
  dub.rows.appendChild(row);
}

function collectSegments() {
  const segs = [];
  let i = 0;
  for (const row of dub.rows.children) {
    i += 1;
    const start = parseFloat(row.querySelector(".seg-start").value);
    const end = parseFloat(row.querySelector(".seg-end").value);
    const text = row.querySelector(".seg-text").value.trim();
    if (!text && Number.isNaN(start) && Number.isNaN(end)) continue; // empty row
    if (!text) throw new Error(`${i}-qatorda matn yo'q.`);
    if (Number.isNaN(start) || Number.isNaN(end)) throw new Error(`${i}-qatorda vaqt to'ldirilmagan.`);
    if (start < 0 || end <= start) throw new Error(`${i}-qatorda tugash vaqti boshlanishdan keyin bo'lishi kerak.`);
    segs.push({ start, end, text });
  }
  return segs;
}

function parseSrtTime(t) {
  const m = t.trim().match(/^(?:(\d+):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})$/);
  if (!m) return NaN;
  return (+(m[1] || 0)) * 3600 + +m[2] * 60 + +m[3] + +m[4].padEnd(3, "0") / 1000;
}

function parseSrt(text) {
  const blocks = text.replace(/\r/g, "").replace(/^\uFEFF/, "").trim().split(/\n{2,}/);
  const out = [];
  for (const b of blocks) {
    const lines = b.split("\n").filter((l) => l.trim() !== "");
    const ti = lines.findIndex((l) => l.includes("-->"));
    if (ti < 0) continue;
    const [a, z] = lines[ti].split("-->");
    const start = parseSrtTime(a);
    const end = parseSrtTime(z.trim().split(/\s+/)[0]);
    const body = lines.slice(ti + 1).join(" ").replace(/<[^>]+>/g, "").trim();
    if (!Number.isNaN(start) && !Number.isNaN(end) && body) out.push({ start, end, text: body });
  }
  return out;
}

dub.addBtn.onclick = () => {
  const last = dub.rows.lastElementChild;
  const prevEnd = last ? last.querySelector(".seg-end").value : "0";
  const s = prevEnd === "" ? "" : Number(prevEnd);
  addSegRow(s, s === "" ? "" : s + 3, "");
};

dub.srtToggle.onclick = () => {
  const hide = !dub.srtBox.classList.contains("hidden");
  dub.srtBox.classList.toggle("hidden", hide);
  dub.srtToggle.textContent = hide ? "SRT joylash" : "SRT'ni yopish";
};

dub.srtApply.onclick = () => {
  const segs = parseSrt(dub.srtInput.value);
  if (!segs.length) {
    showToast("SRT formati tushunarsiz yoki bo'sh.", "error");
    return;
  }
  dub.rows.innerHTML = "";
  segs.forEach((g) => addSegRow(g.start, g.end, g.text));
  showToast(`${segs.length} ta segment qo'shildi.`, "success");
};

dub.keepVol.oninput = () => {
  dub.keepVolVal.textContent = Number(dub.keepVol.value).toFixed(2);
};

dub.video.onchange = () => {
  if (dub.previewUrl) URL.revokeObjectURL(dub.previewUrl);
  const f = dub.video.files[0];
  if (!f) {
    dub.preview.classList.add("hidden");
    return;
  }
  dub.previewUrl = URL.createObjectURL(f);
  dub.preview.src = dub.previewUrl;
  dub.preview.classList.remove("hidden");
};

function updateDubVoiceHint() {
  /* voice choice is shared with the left panel; label already shown in header */
}

dub.form.onsubmit = async (e) => {
  e.preventDefault();
  const file = dub.video.files[0];
  if (!file) return showToast("Avval video faylni tanlang.", "error");
  let segs;
  try {
    segs = collectSegments();
  } catch (err) {
    return showToast(err.message, "error");
  }
  if (!segs.length) return showToast("Kamida bitta segment kiriting.", "error");

  const form = new FormData();
  form.append("video", file);
  if (state.selectedVoiceId) form.append("voice_id", state.selectedVoiceId);
  form.append("segments_json", JSON.stringify(segs));
  form.append("keep_original_volume", dub.keepVol.value);
  form.append("fit_mode", dub.fit.value);

  dub.btn.disabled = true;
  dub.btnText.textContent = "Dublyaj qilinmoqda...";
  dub.progress.classList.remove("hidden");
  dub.result.classList.add("hidden");
  const t0 = Date.now();
  const tick = setInterval(() => {
    const s = Math.round((Date.now() - t0) / 1000);
    dub.progressText.textContent = `Dublyaj qilinmoqda... ${s} s. Sahifani yopmang.`;
  }, 1000);

  try {
    const data = await api("api/dub", { method: "POST", body: form }, "Dublyajda xatolik");
    const item = data.item || data;
    if (!item.filename) throw new Error("Server kutilmagan javob qaytardi.");
    const url = `api/dub/${encodeURIComponent(item.filename)}`;
    dub.resultVideo.src = url;
    dub.dl.href = url;
    dub.dl.download = item.filename;
    const bits = [];
    if (item.duration) bits.push(`${item.duration} soniya`);
    if (item.segments) bits.push(`${item.segments} segment`);
    if (item.engine) bits.push(item.engine);
    dub.resultSub.textContent = bits.join(" • ");
    dub.result.classList.remove("hidden");
    showToast("Video dublyaj tayyor!", "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    clearInterval(tick);
    dub.progress.classList.add("hidden");
    dub.btn.disabled = false;
    dub.btnText.textContent = "Dublyaj qilish";
  }
};

addSegRow(0, 3, "");
