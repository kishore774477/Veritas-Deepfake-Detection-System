// Signal descriptions are rendered via innerHTML -- escaped first. See
// Aria (Day 21) onward for why this matters even for content this
// project generated itself. Preview images arrive as data: URLs the
// server itself encoded, so they're safe to drop straight into <img src>.
function escapeHtml(str) {
  return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

const DEMO_CASES = [
  { id: 'natural', label: 'Natural (no artifacts)' },
  { id: 'manipulated', label: 'Manipulated (checkerboard artifact)' },
  { id: 'compressed', label: 'Compressed (JPEG round-trip)' },
  { id: 'smooth_video', label: 'Smooth video (real-like motion)' },
  { id: 'jittery_video', label: 'Jittery video (per-frame flicker)' },
];

async function init() {
  const buttons = document.getElementById('demoButtons');
  buttons.innerHTML = DEMO_CASES.map((c) =>
    `<button class="example-btn" type="button" data-case="${c.id}">${escapeHtml(c.label)}</button>`
  ).join('');
  buttons.querySelectorAll('.example-btn').forEach((b) => {
    b.addEventListener('click', () => runDemo(b.dataset.case));
  });

  document.getElementById('imageUpload').addEventListener('change', (e) => {
    if (e.target.files.length) runUploadImage(e.target.files[0]);
  });
  document.getElementById('videoUpload').addEventListener('change', (e) => {
    if (e.target.files.length >= 3) runUploadVideo(Array.from(e.target.files));
    else if (e.target.files.length) alert('Pick at least 3 frames to assess temporal consistency.');
  });
}

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
  });
});

function renderReport(data) {
  const out = document.getElementById('resultOut');
  const previews = (data.preview || []).filter(Boolean).map((src) => `<img src="${src}" />`).join('');

  const rows = data.signals.map((s) => `
    <tr>
      <td><span class="tag ${s.fired ? 'fired' : 'clear'}">${s.fired ? 'fired' : 'clear'}</span></td>
      <td>${escapeHtml(s.name)}</td>
      <td>${s.score} (threshold ${s.threshold})</td>
      <td>${escapeHtml(s.description)}</td>
    </tr>
  `).join('');

  out.innerHTML = `
    <div class="card">
      <div class="preview-row">${previews}</div>
      <div class="metric-row">
        <div class="metric ${data.fired_signals.length ? 'bad' : 'good'}"><div class="v">${escapeHtml(data.verdict)}</div><div class="k">verdict</div></div>
        <div class="metric"><div class="v">${Math.round(data.confidence * 100)}%</div><div class="k">confidence (fired fraction)</div></div>
        <div class="metric"><div class="v">${data.fired_signals.length} / ${data.signals.length}</div><div class="k">signals fired</div></div>
      </div>
      <table><thead><tr><th></th><th>Signal</th><th>Score</th><th>Detail</th></tr></thead><tbody>${rows}</tbody></table>
    </div>
  `;
}

async function runDemo(caseId) {
  document.getElementById('resultOut').innerHTML = '<p class="hint">Analyzing…</p>';
  const data = await (await fetch(`/api/demo/${caseId}`)).json();
  renderReport(data);
}

async function runUploadImage(file) {
  document.getElementById('resultOut').innerHTML = '<p class="hint">Analyzing…</p>';
  const form = new FormData();
  form.append('file', file);
  const data = await (await fetch('/api/analyze/image', { method: 'POST', body: form })).json();
  renderReport(data);
}

async function runUploadVideo(files) {
  document.getElementById('resultOut').innerHTML = '<p class="hint">Analyzing…</p>';
  const form = new FormData();
  files.forEach((f) => form.append('files', f));
  const data = await (await fetch('/api/analyze/video', { method: 'POST', body: form })).json();
  renderReport(data);
}

document.getElementById('btnSweep').addEventListener('click', async () => {
  const out = document.getElementById('sweepOut');
  out.innerHTML = '<p class="hint">Running…</p>';
  const data = await (await fetch('/api/sweep')).json();
  const rows = Object.values(data).map((s) => `
    <tr>
      <td>${escapeHtml(s.signal)}</td>
      <td>${Math.round(s.accuracy * 100)}%</td>
      <td>${s.correct} / ${s.trials}</td>
    </tr>
  `).join('');
  out.innerHTML = `<table><thead><tr><th>Signal</th><th>Accuracy</th><th>Correct</th></tr></thead><tbody>${rows}</tbody></table>`;
});

init();
