const apiBase = window.sentiverse?.apiBase || 'http://127.0.0.1:8000';
const content = document.getElementById('content');
const title = document.getElementById('page-title');
const subtitle = document.getElementById('page-subtitle');

let mediaRecorder = null;
let recordedChunks = [];
let recordingTimer = null;
let recordingSeconds = 0;
let speechRecognition = null;
let liveTranscript = '';
let dashboardTimer = null;

const RECENT_KEY = 'sentiverse_recent_analyses';
const plotTheme = { paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: { color: '#dfe8f3' }, margin: { t: 42, r: 20, b: 46, l: 46 } };

const pages = {
  home: {
    title: 'Home',
    subtitle: 'Fast multilingual sentiment, emotion, voice, uncertainty, and source-aware analytics.',
    render: () => `<div class="grid">
      <div class="card stat"><span>Dataset Rows</span><strong id="homeRows">...</strong></div>
      <div class="card stat"><span>Active Model</span><strong>Auto Best</strong></div>
      <div class="card stat"><span>Languages</span><strong>Urdu + Roman + English</strong></div>
      <div class="card stat"><span>Backend</span><strong id="homeHealth">Checking</strong></div>
      <div class="card wide"><h2>Quick Analysis</h2><textarea id="quickText" placeholder="Type Urdu, Roman Urdu, English, or mixed feedback"></textarea><div class="actions compact"><button class="primary" onclick="quickAnalyze()">Analyze</button><button onclick="setPage('dashboard')">Open Dashboard</button><button onclick="setPage('voice')">Voice</button></div></div>
      <div class="card" id="quickResult">${skeleton('Ready for analysis')}</div>
    </div>`,
    after: loadHome
  },
  text: {
    title: 'Text Analysis',
    subtitle: 'Analyze Urdu, Roman Urdu, English, Hinglish, and mixed-language feedback.',
    render: () => `<div class="grid"><div class="card wide">
      <label class="field-label">Select Model</label>
      <select id="modelSelect">
        <option value="auto">Auto Best Model</option>
        <option value="sota">SOTA Voting Word+Char</option>
        <option value="sota_logistic">SOTA Logistic Word+Char</option>
        <option value="sota_svm">SOTA SVM Word+Char</option>
        <option value="logistic_regression">Logistic Regression</option>
        <option value="svm">SVM</option>
        <option value="random_forest">Random Forest</option>
        <option value="neural_network">Neural Network</option>
        <option value="xlm_roberta">XLM-RoBERTa</option>
      </select>
      <textarea id="inputText" placeholder="Type Urdu, Roman Urdu, English, or mixed feedback here"></textarea>
      <button class="primary" onclick="analyzeText()">Analyze Text</button>
    </div><div class="card full" id="analysisResult">${skeleton('Enter text and run analysis')}</div></div>`
  },
  voice: {
    title: 'Voice Analysis',
    subtitle: 'Upload audio or record live microphone input, then transcribe and analyze with the agent.',
    render: () => `<div class="grid">
      <div class="card wide"><h2>Live Microphone</h2><div class="status-row"><span id="voiceStatus" class="badge">Idle</span><span id="timer">00:00</span></div><div class="actions"><button class="primary" onclick="startRecording()">Start Recording</button><button onclick="stopRecording()">Stop Recording</button><button onclick="analyzeRecording()">Analyze Recording</button></div><audio id="audioPreview" controls></audio></div>
      <div class="card"><h2>Live Recognition</h2><p>Uses Chromium speech recognition when available.</p><div class="actions compact"><button class="primary" onclick="startLiveRecognition()">Start</button><button onclick="stopLiveRecognition()">Stop</button><button onclick="analyzeLiveTranscript()">Analyze</button></div><textarea id="liveTranscript" placeholder="Recognized speech appears here"></textarea></div>
      <div class="card"><h2>Upload Audio</h2><input id="voiceFile" type="file" accept=".wav,.mp3,.m4a,.ogg,.webm,audio/*" /><button class="primary" onclick="analyzeVoiceFile()">Analyze File</button></div>
      <div class="card full" id="analysisResult">${skeleton('Record or upload audio to begin')}</div>
    </div>`
  },
  csv: {
    title: 'CSV Bulk Analysis',
    subtitle: 'Preview bulk analysis quickly without freezing the interface.',
    render: () => `<div class="grid"><div class="card wide"><input id="csvFile" type="file" accept=".csv" /><div class="actions compact"><button class="primary" onclick="analyzeCsv()">Analyze Preview</button><button onclick="downloadCsvPreview()">Download Preview JSON</button></div><p class="empty">Processes up to 1000 rows and renders the first 20 results immediately.</p></div><div class="card full" id="analysisResult"></div></div>`
  },
  dashboard: {
    title: 'Dashboard',
    subtitle: 'Live cached analytics plus recent local predictions.',
    render: () => `<div class="grid">
      <div class="card full toolbar"><button class="primary" onclick="loadDashboard()">Refresh Dashboard</button><span id="lastUpdated" class="badge">Not loaded</span></div>
      <div class="card stat"><span>Analyses Today</span><strong id="todayCount">0</strong></div>
      <div class="card stat"><span>Average Confidence</span><strong id="avgConfidence">0%</strong></div>
      <div class="card stat"><span>Latest Sentiment</span><strong id="latestSentiment">None</strong></div>
      <div class="card full"><div id="charts" class="charts">${skeleton('Loading dashboard data')}</div></div>
    </div>`,
    after: loadDashboard
  },
  models: {
    title: 'Our Training Models',
    subtitle: 'Classical ML, neural network, transformers, and Whisper runtime status.',
    render: () => `<div class="grid"><div class="card full"><div id="metrics">${skeleton('Loading model metrics')}</div></div></div>`,
    after: loadMetrics
  },
  explainability: {
    title: 'Explainability',
    subtitle: 'Matched words, negations, uncertainty, confidence, references, and similar examples.',
    render: () => pages.text.render()
  },
  privacy: {
    title: 'Dataset & Privacy',
    subtitle: 'Dataset transparency, feature groups, local processing, and limitations.',
    render: () => `<div class="grid"><div class="card wide" id="datasetBox">${skeleton('Loading dataset summary')}</div><div class="card" id="privacyBox">${skeleton('Loading privacy notes')}</div><div class="card full" id="featureBox">${skeleton('Loading feature groups')}</div></div>`,
    after: loadPrivacy
  },
  about: {
    title: 'About',
    subtitle: 'SentiVerse AI semester research/product platform.',
    render: () => `<div class="grid"><div class="card full"><h2>SentiVerse AI</h2><p>FastAPI, Electron, multilingual NLP, Urdu/Nastaliq processing, Roman Urdu normalization, hybrid ML, lazy transformers, Whisper voice flow, explainability, and source traceability.</p></div></div>`
  }
};

function skeleton(text) { return `<div class="skeleton"></div><p class="empty">${text}</p>`; }
function emptyState(text) { return `<p class="empty">${text}</p>`; }
function setStatus(text) { const el = document.getElementById('voiceStatus'); if (el) el.textContent = text; }
function setPage(name) {
  clearInterval(dashboardTimer);
  const page = pages[name];
  title.textContent = page.title;
  subtitle.textContent = page.subtitle;
  content.innerHTML = page.render();
  document.querySelectorAll('.sidebar button').forEach(btn => btn.classList.toggle('active', btn.dataset.page === name));
  if (page.after) page.after();
}
document.querySelectorAll('.sidebar button').forEach(btn => btn.addEventListener('click', () => setPage(btn.dataset.page)));
document.getElementById('theme-toggle').addEventListener('click', () => document.body.classList.toggle('light'));

async function fetchJson(path, options) {
  const res = await fetch(`${apiBase}${path}`, options);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}
async function loadHome() {
  try {
    const [health, data] = await Promise.all([fetchJson('/health'), fetchJson('/dashboard-data')]);
    document.getElementById('homeHealth').textContent = health.status === 'ok' ? 'Online' : 'Offline';
    document.getElementById('homeRows').textContent = Number(data.rows || 0).toLocaleString();
  } catch (err) {
    document.getElementById('homeHealth').textContent = 'Offline';
  }
}
async function quickAnalyze() {
  const text = document.getElementById('quickText').value;
  const box = document.getElementById('quickResult');
  box.innerHTML = skeleton('Processing');
  const data = await fetchJson('/analyze-text', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text, model: 'auto'}) });
  storeRecent(data, 'text');
  box.innerHTML = `<h2>${data.sentiment}</h2><p>${data.emotion} · ${Math.round((data.confidence || 0) * 100)}% · ${data.model_used || 'auto'}</p>`;
}
async function health() {
  document.getElementById('health').textContent = JSON.stringify(await fetchJson('/health'), null, 2);
}
async function analyzeText() {
  const box = document.getElementById('analysisResult');
  box.innerHTML = skeleton('Processing');
  const model = document.getElementById('modelSelect')?.value || 'auto';
  const data = await fetchJson('/analyze-text', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text: document.getElementById('inputText').value, model}) });
  storeRecent(data, 'text');
  renderResult(data);
}
function renderResult(data) {
  const confidence = Math.round((data.confidence || 0) * 100);
  document.getElementById('analysisResult').innerHTML = `<h2>Prediction</h2>
    <div class="result">
      <div class="metric">Sentiment<strong>${data.sentiment}</strong></div>
      <div class="metric">Emotion<strong>${data.emotion}</strong></div>
      <div class="metric">Confidence<strong>${confidence}%</strong></div>
      <div class="metric">Model<strong>${data.model_used || 'auto'}</strong></div>
    </div>
    <p>Language: ${data.language} · Script: ${data.script} · Decision: ${data.decision_type} · ${data.processing_time_ms || 0} ms</p><div class="bar"><span style="width:${confidence}%"></span></div>
    ${data.transcription ? `<details open><summary>Transcription</summary><pre>${JSON.stringify(data.transcription, null, 2)}</pre></details>` : ''}
    <details open><summary>Reasoning Chain</summary><ul>${(data.reasoning_chain || []).map(x => `<li>${x}</li>`).join('')}</ul></details>
    <details><summary>Matched Words</summary><pre>${JSON.stringify(data.matched_words || {}, null, 2)}</pre></details>
    <details><summary>Dataset References</summary>${(data.reference_sources || []).map(x => `<span class="badge">${x}</span>`).join('')}</details>
    <details><summary>Similar Examples</summary><ul>${(data.similar_examples || []).map(x => `<li>${x}</li>`).join('')}</ul></details>`;
}
function getRecent() { try { return JSON.parse(localStorage.getItem(RECENT_KEY) || '[]'); } catch { return []; } }
function storeRecent(data, inputType) {
  const record = { timestamp: new Date().toISOString(), input_type: inputType, sentiment: data.sentiment, emotion: data.emotion, confidence: data.confidence || 0, model_used: data.model_used || 'unknown', language: data.language, script: data.script };
  localStorage.setItem(RECENT_KEY, JSON.stringify([record, ...getRecent()].slice(0, 100)));
}
function recentStats() {
  const recent = getRecent();
  const today = new Date().toISOString().slice(0, 10);
  const todayItems = recent.filter(x => (x.timestamp || '').startsWith(today));
  const avg = recent.length ? recent.reduce((s, x) => s + Number(x.confidence || 0), 0) / recent.length : 0;
  return { recent, todayItems, avg };
}
async function loadDashboard() {
  const box = document.getElementById('charts');
  if (box) box.innerHTML = skeleton('Loading cached dashboard data');
  try {
    const [data, metrics] = await Promise.all([fetchJson('/dashboard-data'), fetchJson('/model-metrics')]);
    if (data.status) {
      box.innerHTML = `<p class="error">Dashboard data not generated yet. Run dataset processing.</p>`;
      return;
    }
    renderDashboard(data, metrics);
    dashboardTimer = setInterval(() => renderLiveChartsOnly(), 15000);
  } catch (err) {
    box.innerHTML = `<p class="error">Dashboard failed to load: ${err.message}</p>`;
  }
}
function renderDashboard(data, metrics) {
  const box = document.getElementById('charts');
  const stats = recentStats();
  document.getElementById('todayCount').textContent = stats.todayItems.length;
  document.getElementById('avgConfidence').textContent = `${Math.round(stats.avg * 100)}%`;
  document.getElementById('latestSentiment').textContent = stats.recent[0]?.sentiment || 'None';
  document.getElementById('lastUpdated').textContent = `Updated ${new Date().toLocaleTimeString()}`;
  box.innerHTML = '<div id="sentiments"></div><div id="emotions"></div><div id="languages"></div><div id="sources"></div><div id="modelsChart"></div><div id="confidence"></div><div id="recentTrend"></div><div id="urduRoman"></div><div id="latestCards" class="latest-list"></div>';
  Plotly.newPlot('sentiments', [{labels:Object.keys(data.sentiments || {}), values:Object.values(data.sentiments || {}), type:'pie', hole:.55}], {...plotTheme, title:'Sentiment Distribution'});
  Plotly.newPlot('emotions', [{x:Object.keys(data.emotions || {}), y:Object.values(data.emotions || {}), type:'bar', marker:{color:'#35c2b4'}}], {...plotTheme, title:'Emotion Distribution'});
  Plotly.newPlot('languages', [{x:Object.keys(data.languages || {}), y:Object.values(data.languages || {}), name:'Language', type:'bar'}, {x:Object.keys(data.scripts || {}), y:Object.values(data.scripts || {}), name:'Script', type:'bar'}], {...plotTheme, title:'Language / Script Distribution', barmode:'group'});
  Plotly.newPlot('sources', [{labels:Object.keys(data.sources || {}), values:Object.values(data.sources || {}), type:'pie'}], {...plotTheme, title:'Dataset Source Distribution'});
  const entries = Object.entries(metrics).filter(([,m]) => m && m.macro_f1);
  Plotly.newPlot('modelsChart', [{x:entries.map(([k]) => k), y:entries.map(([,m]) => m.macro_f1), type:'bar', marker:{color:'#f2b84b'}}], {...plotTheme, title:'Model Comparison'});
  Plotly.newPlot('confidence', [{x:Object.keys(data.confidence || {}), y:Object.values(data.confidence || {}), type:'bar'}], {...plotTheme, title:'Confidence Distribution'});
  const urduRoman = entries.map(([name, m]) => ({name, urdu:m.urdu_only_accuracy || 0, roman:m.roman_only_accuracy || 0}));
  Plotly.newPlot('urduRoman', [{x:urduRoman.map(x=>x.name), y:urduRoman.map(x=>x.urdu), name:'Urdu', type:'bar'}, {x:urduRoman.map(x=>x.name), y:urduRoman.map(x=>x.roman), name:'Roman Urdu', type:'bar'}], {...plotTheme, title:'Urdu vs Roman Performance', barmode:'group'});
  renderLiveChartsOnly();
}
function renderLiveChartsOnly() {
  const stats = recentStats();
  const trend = [...stats.recent].reverse();
  if (document.getElementById('todayCount')) {
    document.getElementById('todayCount').textContent = stats.todayItems.length;
    document.getElementById('avgConfidence').textContent = `${Math.round(stats.avg * 100)}%`;
    document.getElementById('latestSentiment').textContent = stats.recent[0]?.sentiment || 'None';
  }
  if (window.Plotly && document.getElementById('recentTrend')) {
    Plotly.newPlot('recentTrend', [{x:trend.map(x => new Date(x.timestamp).toLocaleTimeString()), y:trend.map(x => Math.round((x.confidence || 0) * 100)), mode:'lines+markers', text:trend.map(x => x.sentiment), type:'scatter'}], {...plotTheme, title:'Recent Analysis Live Trend', yaxis:{title:'Confidence %'}});
  }
  const latest = document.getElementById('latestCards');
  if (latest) latest.innerHTML = `<h2>Latest Predictions</h2>${stats.recent.slice(0, 8).map(x => `<div class="mini-card"><strong>${x.sentiment}</strong><span>${x.emotion} · ${Math.round(x.confidence * 100)}% · ${x.language}</span></div>`).join('') || '<p class="empty">No local analyses yet.</p>'}`;
}
async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '';
    mediaRecorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    mediaRecorder.ondataavailable = event => { if (event.data.size > 0) recordedChunks.push(event.data); };
    mediaRecorder.onstop = () => { stream.getTracks().forEach(track => track.stop()); const blob = new Blob(recordedChunks, { type: 'audio/webm' }); document.getElementById('audioPreview').src = URL.createObjectURL(blob); setStatus('Completed'); };
    recordingSeconds = 0; updateTimer(); recordingTimer = setInterval(() => { recordingSeconds += 1; updateTimer(); }, 1000); mediaRecorder.start(); setStatus('Recording');
  } catch (err) { setStatus('Permission denied'); document.getElementById('analysisResult').innerHTML = `<p class="error">Microphone error: ${err.message}</p>`; }
}
function stopRecording() { if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop(); clearInterval(recordingTimer); }
function updateTimer() { const el = document.getElementById('timer'); if (el) el.textContent = `${String(Math.floor(recordingSeconds / 60)).padStart(2, '0')}:${String(recordingSeconds % 60).padStart(2, '0')}`; }
async function analyzeRecording() { if (!recordedChunks.length) return document.getElementById('analysisResult').innerHTML = '<p class="error">No recording available.</p>'; setStatus('Processing'); await uploadBlob(new Blob(recordedChunks, { type: 'audio/webm' }), 'recording.webm'); }
async function analyzeVoiceFile() { const file = document.getElementById('voiceFile').files[0]; if (file) await uploadBlob(file, file.name); }
async function uploadBlob(blob, name) {
  const form = new FormData(); form.append('file', blob, name); setStatus('Transcribing');
  try { const res = await fetch(`${apiBase}/analyze-voice`, { method: 'POST', body: form }); const data = await res.json(); setStatus(res.ok ? 'Completed' : 'Error'); if (!data.error) storeRecent(data, 'voice'); data.error ? document.getElementById('analysisResult').innerHTML = `<p class="error">Voice transcription failed: ${data.error}</p><pre>${JSON.stringify(data, null, 2)}</pre>` : renderResult(data); }
  catch (err) { setStatus('Error'); document.getElementById('analysisResult').innerHTML = `<p class="error">Voice analysis failed: ${err.message}</p>`; }
}
function startLiveRecognition() {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const box = document.getElementById('liveTranscript');
  if (!Recognition) return document.getElementById('analysisResult').innerHTML = '<p class="error">Live speech recognition is not available in this Electron/Chromium build.</p>';
  liveTranscript = ''; speechRecognition = new Recognition(); speechRecognition.continuous = true; speechRecognition.interimResults = true; speechRecognition.lang = 'ur-PK';
  speechRecognition.onstart = () => setStatus('Recording'); speechRecognition.onerror = event => { setStatus('Error'); document.getElementById('analysisResult').innerHTML = `<p class="error">Speech recognition error: ${event.error}</p>`; };
  speechRecognition.onresult = event => { let text = ''; for (let i = 0; i < event.results.length; i += 1) text += event.results[i][0].transcript + ' '; liveTranscript = text.trim(); if (box) box.value = liveTranscript; };
  speechRecognition.onend = () => setStatus('Completed'); speechRecognition.start();
}
function stopLiveRecognition() { if (speechRecognition) speechRecognition.stop(); }
async function analyzeLiveTranscript() {
  const text = document.getElementById('liveTranscript')?.value || liveTranscript;
  if (!text.trim()) return document.getElementById('analysisResult').innerHTML = '<p class="error">No live transcript available.</p>';
  const data = await fetchJson('/analyze-text', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text}) });
  storeRecent(data, 'voice'); renderResult(data);
}
let lastCsvPreview = null;
async function analyzeCsv() {
  const file = document.getElementById('csvFile').files[0];
  if (!file) return;
  const form = new FormData(); form.append('file', file);
  document.getElementById('analysisResult').innerHTML = skeleton('Processing CSV preview in batches');
  const res = await fetch(`${apiBase}/analyze-csv?limit=1000&preview=20`, { method: 'POST', body: form });
  const data = await res.json(); lastCsvPreview = data;
  (data.preview_results || []).forEach(x => storeRecent(x, 'csv'));
  document.getElementById('analysisResult').innerHTML = `<h2>CSV Preview</h2><p>${data.rows_analyzed} rows analyzed · showing ${data.preview_count} · ${data.processing_time_ms} ms</p><pre>${JSON.stringify(data.preview_results, null, 2)}</pre>`;
}
function downloadCsvPreview() {
  if (!lastCsvPreview) return;
  const blob = new Blob([JSON.stringify(lastCsvPreview, null, 2)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'sentiverse_csv_preview.json'; a.click();
}
async function loadMetrics() {
  const data = await fetchJson('/model-metrics');
  const cards = [['Logistic Regression','classical ML','logistic_regression_hybrid',false],['SVM','classical ML','linear_svm_hybrid',false],['Naive Bayes','classical ML','naive_bayes_hybrid',false],['Random Forest','classical ML','random_forest_hybrid',false],['MLP Neural Network','deep learning','mlp_neural_network',false],['XLM-RoBERTa','transformer','xlm_roberta',true],['Multilingual BERT','transformer backup','bert_base_multilingual',true],['Whisper','voice transcription','whisper_base',true]];
  document.getElementById('metrics').innerHTML = `<div class="model-grid">${cards.map(([label, type, key, pretrained]) => { const m = data[key] || {}; return `<div class="model-card"><h2>${label}</h2><p>${type}</p><span class="badge">${pretrained ? 'pretrained' : 'trained locally'}</span><div class="metric-row"><span>Accuracy</span><strong>${m.accuracy ? m.accuracy.toFixed(4) : 'runtime'}</strong></div><div class="metric-row"><span>F1</span><strong>${m.macro_f1 ? m.macro_f1.toFixed(4) : 'available'}</strong></div><span class="badge">${m.accuracy ? 'active' : 'lazy/fallback'}</span></div>`; }).join('')}</div>`;
}
async function loadPrivacy() {
  const [dataset, features, privacy] = await Promise.all([fetchJson('/dataset-summary'), fetchJson('/feature-summary'), fetchJson('/privacy-info')]);
  document.getElementById('datasetBox').innerHTML = `<h2>Dataset Summary</h2><div class="result"><div class="metric">Rows<strong>${Number(dataset.total_rows || 0).toLocaleString()}</strong></div><div class="metric">Train<strong>${dataset.split_rows?.train || 0}</strong></div><div class="metric">Test<strong>${dataset.split_rows?.test || 0}</strong></div></div><h3>Sources</h3>${Object.entries(dataset.source_distribution || {}).map(([k,v]) => `<span class="badge">${k}: ${v}</span>`).join('')}`;
  document.getElementById('privacyBox').innerHTML = `<h2>Privacy</h2><p>${privacy.local_processing}</p><p>${privacy.temporary_audio}</p><p>${privacy.model_transparency}</p><ul>${privacy.limitations.map(x => `<li>${x}</li>`).join('')}</ul>`;
  document.getElementById('featureBox').innerHTML = `<h2>Feature Groups (${features.total_columns} columns)</h2>${Object.entries(features.groups || {}).map(([k,v]) => `<details><summary>${k} (${v.length})</summary><pre>${v.join('\n')}</pre></details>`).join('')}<details><summary>All feature columns</summary><pre>${(features.columns || []).join('\n')}</pre></details>`;
}
Object.assign(window, { setPage, health, quickAnalyze, analyzeText, startRecording, stopRecording, analyzeRecording, analyzeVoiceFile, startLiveRecognition, stopLiveRecognition, analyzeLiveTranscript, analyzeCsv, downloadCsvPreview, loadDashboard, loadMetrics, loadPrivacy });
setPage('home');
