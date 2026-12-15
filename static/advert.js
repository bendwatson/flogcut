// Advert view: settings, live status, touch-up brush editor
const aid = document.getElementById('advert').dataset.aid;
const preview = document.getElementById('preview');
let current = null, view = 'processed', busy = false;

const thumbs = () => [...document.querySelectorAll('.strip .thumb[data-id]')];
const cur = () => thumbs().find(t => t.dataset.id === current);
const curSettings = () => JSON.parse(cur().dataset.settings);

function select(id) {
  current = id;
  thumbs().forEach(t => t.classList.toggle('sel', t.dataset.id === id));
  fillSettings(); show();
}

function show() {
  const t = cur(); if (!t) { preview.innerHTML = '<p>No photos in this advert.</p>'; return; }
  const st = t.dataset.status;
  document.getElementById('dlOne').href = `/img/${current}/processed`;
  if (view === 'original') { preview.innerHTML = `<img src="/img/${current}/original">`; return; }
  if (st === 'done') preview.innerHTML = `<img src="/img/${current}/processed?t=${Date.now()}">`;
  else if (st === 'error') preview.innerHTML = `<p class="err">Processing failed for this photo. Try "Re-run AI".</p>`;
  else preview.innerHTML = `<div class="spin big"></div><p>Preparing your advert… removing background</p>`;
}

function fillSettings() {
  if (!cur()) return;
  const s = curSettings();
  document.querySelectorAll('#settingsPanel .seg[data-key]').forEach(seg => {
    const v = String(s[seg.dataset.key] ?? (seg.dataset.key === 'shadow_style' ? 'real' : seg.dataset.key === 'enhance' ? true : seg.dataset.key === 'hide_plate' ? false : ''));
    seg.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  });
  const DEF = {scale: 1, shadow_strength: 1, shadow_size: 1, half_line: 0.55};
  document.querySelectorAll('#settingsPanel input[type=range]').forEach(r => r.value = s[r.dataset.key] ?? DEF[r.dataset.key] ?? 0);
  if (s.shadow === false && s.shadow_strength === undefined) document.querySelector('[data-key=shadow_strength]').value = 0;
  showVals(); if (typeof loadAngle === 'function') loadAngle();
  document.querySelector('#settingsPanel select[data-key]').value = s.background_id || '';
  const half = s.cut === 'half';
  document.querySelectorAll('.half-only').forEach(e => e.style.display = half ? '' : 'none');
  document.querySelectorAll('.full-only').forEach(e => e.style.display = half ? 'none' : '');
}

async function update(patch) {
  if (!current) return;
  preview.classList.add('busy');
  const r = await fetch(`/img/${current}/settings`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(patch)});
  const j = await r.json();
  cur().dataset.settings = JSON.stringify(j.settings);
  fillSettings(); show(); refreshThumb(); preview.classList.remove('busy');
}
function refreshThumb() { const t = cur(); if (t && t.dataset.status === 'done') t.querySelector('img').src = `/img/${current}/processed?t=${Date.now()}`; }

document.querySelectorAll('#settingsPanel .seg[data-key]').forEach(seg => seg.addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  let v = b.dataset.v; if (v === 'true') v = true; if (v === 'false') v = false;
  if (seg.dataset.key === 'hide_plate' && v === true) {
    const s = curSettings();
    if (!s.plates || !s.plates.length) { await autoPlate(); return; }
  }
  update({[seg.dataset.key]: v});
}));

// ------------------------------------------------------------ number plates
async function autoPlate() {
  if (cur().dataset.status !== 'done') return;
  preview.classList.add('busy');
  const r = await (await fetch(`/img/${current}/plates/auto`, {method: 'POST'})).json();
  cur().dataset.settings = JSON.stringify(r.settings);
  fillSettings(); show(); refreshThumb(); preview.classList.remove('busy');
  toast(r.found ? 'Registration hidden' : 'No plate found automatically - use "Place plate" if one is showing');
}
async function hideAll() {
  const b = document.getElementById('hideAllBtn'); b.disabled = true; b.textContent = 'Hiding registrations…';
  const r = await (await fetch(`/adverts/${aid}/plates`, {method: 'POST'})).json();
  sessionStorage.setItem('flogToast', `Registrations hidden on ${r.found} of ${r.total} photos. Use "Place plate" on any that were missed.`);
  location.reload();
}
const plEd = document.getElementById('plateEd'), plCv = document.getElementById('plCanvas'), plCtx = plCv.getContext('2d');
let plImg, plPts = [], plScale = 1, plOX = 0, plOY = 0, plDrag = -1, plEnd = 'front', plZoom = 1;
async function openPlate() {
  if (cur().dataset.status !== 'done') { alert('Wait for this photo to finish processing first.'); return; }
  plEd.classList.add('show');
  plImg = await loadImg(`/img/${current}/original`);
  const st = document.getElementById('plStage');
  plCv.width = st.clientWidth; plCv.height = st.clientHeight;
  plScale = Math.min(plCv.width / plImg.width, plCv.height / plImg.height);
  plOX = (plCv.width - plImg.width * plScale) / 2; plOY = (plCv.height - plImg.height * plScale) / 2;
  const s = curSettings();
  plPts = (s.plates && s.plates[0]) ? s.plates[0].quad.map(p => [p[0], p[1]]) : [];
  plEnd = (s.plates && s.plates[0] && s.plates[0].end) || 'front';
  document.querySelectorAll('#plateEnd button').forEach(x => x.classList.toggle('on', x.dataset.v === plEnd));
  plDraw();
}
function closePlate() { plEd.classList.remove('show'); }
function plToImg(e) { const r = plCv.getBoundingClientRect(); return [(e.clientX - r.left - plOX) / plScale, (e.clientY - r.top - plOY) / plScale]; }
function plDraw() {
  plCtx.setTransform(1, 0, 0, 1, 0, 0); plCtx.fillStyle = '#222'; plCtx.fillRect(0, 0, plCv.width, plCv.height);
  plCtx.setTransform(plScale, 0, 0, plScale, plOX, plOY); plCtx.drawImage(plImg, 0, 0);
  plCtx.setTransform(1, 0, 0, 1, 0, 0);
  const sp = plPts.map(p => [p[0] * plScale + plOX, p[1] * plScale + plOY]);
  if (sp.length > 1) {
    plCtx.strokeStyle = '#00e676'; plCtx.lineWidth = 2; plCtx.beginPath();
    sp.forEach((p, i) => i ? plCtx.lineTo(p[0], p[1]) : plCtx.moveTo(p[0], p[1]));
    if (sp.length === 4) plCtx.closePath(); plCtx.stroke();
  }
  sp.forEach(p => { plCtx.fillStyle = '#c8102e'; plCtx.beginPath(); plCtx.arc(p[0], p[1], 7, 0, 7); plCtx.fill(); plCtx.strokeStyle = '#fff'; plCtx.lineWidth = 2; plCtx.stroke(); });
  document.getElementById('plateSave').disabled = plPts.length !== 4;
  document.getElementById('plateHint').textContent = plPts.length < 4 ? `Click corner ${plPts.length + 1} of 4 of the number plate. Near enough is fine - it snaps to the edges.` : 'Drag any red dot to adjust, then Save.';
}
plCv.addEventListener('pointerdown', e => {
  const p = plToImg(e);
  const hit = plPts.findIndex(q => Math.hypot((q[0] - p[0]) * plScale, (q[1] - p[1]) * plScale) < 14);
  if (hit >= 0) { plDrag = hit; plCv.setPointerCapture(e.pointerId); return; }
  if (plPts.length < 4) { plPts.push(p); plDraw(); }
});
plCv.addEventListener('pointermove', e => { if (plDrag >= 0) { plPts[plDrag] = plToImg(e); plDraw(); } });
plCv.addEventListener('pointerup', () => plDrag = -1);
document.getElementById('plateEnd').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; plEnd = b.dataset.v;
  document.querySelectorAll('#plateEnd button').forEach(x => x.classList.toggle('on', x === b));
});
function plateReset() { plPts = []; plDraw(); }
async function plateSave() {
  // the original shown is the full-size photo, so coordinates are already in photo pixels
  const r = await (await fetch(`/img/${current}/plates/manual`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({quad: plPts, end: plEnd})})).json();
  cur().dataset.settings = JSON.stringify(r.settings); closePlate(); fillSettings(); show(); refreshThumb(); toast('Plate placed');
}
async function plateRemove() {
  const r = await (await fetch(`/img/${current}/plates/clear`, {method: 'POST'})).json();
  cur().dataset.settings = JSON.stringify(r.settings); closePlate(); fillSettings(); show(); refreshThumb();
}
window.addEventListener('load', () => { const m = sessionStorage.getItem('flogToast'); if (m) { sessionStorage.removeItem('flogToast'); toast(m); } });
function showVals() {
  document.querySelectorAll('.val[data-for]').forEach(v => { const r = document.querySelector(`[data-key=${v.dataset.for}]`); v.textContent = Math.round(r.value * 100) + '%'; });
}
document.querySelectorAll('#settingsPanel input[type=range]').forEach(r => {
  r.addEventListener('input', showVals);
  r.addEventListener('change', () => update(r.dataset.key === 'shadow_strength' ? {shadow_strength: r.value, shadow: true} : {[r.dataset.key]: r.value}));
});
document.querySelector('#settingsPanel select[data-key]').addEventListener('change', e => update({background_id: e.target.value || null}));
document.getElementById('viewSeg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  view = b.dataset.v; document.querySelectorAll('#viewSeg button').forEach(x => x.classList.toggle('on', x === b)); show();
});
thumbs().forEach(t => t.addEventListener('click', () => select(t.dataset.id)));

// ---------------------------------------------------- camera angle pad
const pad = document.getElementById('pad'), knob = document.getElementById('knob'), rollEl = document.getElementById('roll');
let ang = {pitch: 0, yaw: 0, roll: 0}, padDrag = false, liveT = 0, liveBusy = false, livePending = false;
function showAngle() {
  const r = pad.clientWidth / 2 - 14;
  knob.style.left = (pad.clientWidth / 2 + ang.yaw * r) + 'px';
  knob.style.top = (pad.clientHeight / 2 - ang.pitch * r) + 'px';
  rollEl.value = ang.roll; document.getElementById('rollVal').textContent = (ang.roll > 0 ? '+' : '') + ang.roll + '°';
}
function loadAngle() { const s = curSettings(); ang = {pitch: +(s.pitch || 0), yaw: +(s.yaw || 0), roll: +(s.roll || 0)}; showAngle(); }
async function live() {
  if (liveBusy) { livePending = true; return; }
  liveBusy = true;
  const url = `/img/${current}/live?pitch=${ang.pitch}&yaw=${ang.yaw}&roll=${ang.roll}&t=${Date.now()}`;
  await new Promise(ok => { const im = new Image(); im.onload = () => { preview.innerHTML = ''; im.style.cssText = 'width:100%;height:100%;object-fit:contain'; preview.appendChild(im); ok(); }; im.onerror = ok; im.src = url; });
  liveBusy = false;
  if (livePending) { livePending = false; live(); }
}
function padMove(e) {
  const r = pad.getBoundingClientRect(), rad = r.width / 2 - 14;
  let x = (e.clientX - r.left - r.width / 2) / rad, y = -(e.clientY - r.top - r.height / 2) / rad;
  const m = Math.hypot(x, y); if (m > 1) { x /= m; y /= m; }
  ang.yaw = Math.round(x * 100) / 100; ang.pitch = Math.round(y * 100) / 100;
  showAngle(); live();
}
pad.addEventListener('pointerdown', e => { if (cur().dataset.status !== 'done') return; padDrag = true; pad.setPointerCapture(e.pointerId); padMove(e); });
pad.addEventListener('pointermove', e => { if (padDrag) padMove(e); });
pad.addEventListener('pointerup', () => { if (!padDrag) return; padDrag = false; update({pitch: ang.pitch, yaw: ang.yaw}); });
pad.addEventListener('dblclick', () => { ang.pitch = 0; ang.yaw = 0; showAngle(); update({pitch: 0, yaw: 0}); });
rollEl.addEventListener('input', () => { ang.roll = +rollEl.value; showAngle(); live(); });
rollEl.addEventListener('change', () => update({roll: ang.roll}));
function resetAngle() { ang = {pitch: 0, yaw: 0, roll: 0}; showAngle(); update({pitch: 0, yaw: 0, roll: 0}); }
async function angleAll() {
  await update({pitch: ang.pitch, yaw: ang.yaw, roll: ang.roll});
  await fetch(`/img/${current}/apply-all`, {method: 'POST'}); location.reload();
}
async function angleDefault() {
  await fetch('/angle-default', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(ang)});
  toast('Saved: new photos will start at this angle');
}
function toast(msg) {
  const d = document.createElement('div'); d.className = 'toast'; d.textContent = msg; document.body.appendChild(d);
  setTimeout(() => d.remove(), 2600);
}

function resetPos() { update({scale: 1, offset_x: 0, offset_y: 0}); }
async function applyAll() { await fetch(`/img/${current}/apply-all`, {method: 'POST'}); location.reload(); }
async function reprocessCurrent() { await fetch(`/img/${current}/reprocess`, {method: 'POST'}); cur().dataset.status = 'queued'; show(); poll(); }
async function deleteCurrent() {
  if (!confirm('Delete this photo?')) return;
  await fetch(`/img/${current}/delete`, {method: 'POST'}); location.reload();
}

// poll processing status
async function poll() {
  const r = await fetch(`/adverts/${aid}/status`); const rows = await r.json();
  let pending = false;
  rows.forEach(x => {
    const t = thumbs().find(t => t.dataset.id === String(x.id)); if (!t) return;
    const was = t.dataset.status; t.dataset.status = x.status;
    if (x.status === 'queued' || x.status === 'processing') pending = true;
    if (was !== x.status && String(x.id) === current) show();
    if (x.status === 'done' && (was !== 'done' || !t.dataset.loaded)) {
      t.querySelector('img').src = `/img/${x.id}/processed?t=${Date.now()}`; t.dataset.loaded = 1;
    }
  });
  if (pending) setTimeout(poll, 1500);
}
if (thumbs().length) select(thumbs()[0].dataset.id); else show();
poll();

// ------------------------------------------------------------ brush editor
const ed = document.getElementById('editor'), cv = document.getElementById('edCanvas'), ctx = cv.getContext('2d');
let orig, maskC, mctx, tint, mode = 'restore', zoom = 1, panX = 0, panY = 0, drawing = false, spaceDown = false, last = null, history = [];

async function openEditor() {
  if (cur().dataset.status !== 'done') { alert('Wait for this photo to finish processing first.'); return; }
  ed.classList.add('show');
  orig = await loadImg(`/img/${current}/original`);
  const m = await loadImg(`/img/${current}/mask?t=${Date.now()}`);
  maskC = document.createElement('canvas'); maskC.width = orig.width; maskC.height = orig.height;
  mctx = maskC.getContext('2d'); mctx.drawImage(m, 0, 0);
  tint = document.createElement('canvas'); tint.width = orig.width; tint.height = orig.height;
  history = [];
  const stage = document.getElementById('edStage');
  cv.width = stage.clientWidth; cv.height = stage.clientHeight;
  zoom = Math.min(cv.width / orig.width, cv.height / orig.height); panX = (cv.width - orig.width * zoom) / 2; panY = (cv.height - orig.height * zoom) / 2;
  draw();
}
function closeEditor() { ed.classList.remove('show'); }
function loadImg(src) { return new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; }); }

function draw() {
  const t = tint.getContext('2d');
  t.globalCompositeOperation = 'source-over'; t.clearRect(0, 0, tint.width, tint.height);
  t.fillStyle = 'rgba(124,58,237,0.6)'; t.fillRect(0, 0, tint.width, tint.height);
  t.globalCompositeOperation = 'destination-out'; t.drawImage(maskC, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#222'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(zoom, 0, 0, zoom, panX, panY);
  ctx.drawImage(orig, 0, 0); ctx.drawImage(tint, 0, 0);
}
const toImg = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left - panX) / zoom, (e.clientY - r.top - panY) / zoom]; };
function dab(a, b) {
  const size = +document.getElementById('brushSize').value / zoom;
  mctx.globalCompositeOperation = mode === 'restore' ? 'source-over' : 'destination-out';
  mctx.strokeStyle = mctx.fillStyle = '#fff'; mctx.lineWidth = size; mctx.lineCap = 'round';
  mctx.beginPath(); mctx.moveTo(a[0], a[1]); mctx.lineTo(b[0], b[1]); mctx.stroke();
}
cv.addEventListener('mousedown', e => {
  if (spaceDown || e.button === 1) { drawing = 'pan'; last = [e.clientX, e.clientY]; return; }
  history.push(mctx.getImageData(0, 0, maskC.width, maskC.height)); if (history.length > 20) history.shift();
  drawing = true; last = toImg(e); dab(last, last); draw();
});
window.addEventListener('mousemove', e => {
  if (!drawing) return;
  if (drawing === 'pan') { panX += e.clientX - last[0]; panY += e.clientY - last[1]; last = [e.clientX, e.clientY]; draw(); return; }
  const p = toImg(e); dab(last, p); last = p; draw();
});
window.addEventListener('mouseup', () => drawing = false);
cv.addEventListener('wheel', e => {
  e.preventDefault(); const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = e.deltaY < 0 ? 1.15 : 1 / 1.15; panX = mx - (mx - panX) * k; panY = my - (my - panY) * k; zoom *= k; draw();
}, {passive: false});
window.addEventListener('keydown', e => { if (e.code === 'Space' && ed.classList.contains('show')) { spaceDown = true; e.preventDefault(); } if (e.key === 'z' && (e.ctrlKey || e.metaKey)) undo(); });
window.addEventListener('keyup', e => { if (e.code === 'Space') spaceDown = false; });
document.getElementById('brushMode').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; mode = b.dataset.v;
  document.querySelectorAll('#brushMode button').forEach(x => x.classList.toggle('on', x === b));
});
function undo() { const h = history.pop(); if (h) { mctx.putImageData(h, 0, 0); draw(); } }
async function saveMask() {
  const png = maskC.toDataURL('image/png');
  await fetch(`/img/${current}/mask`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({png})});
  closeEditor(); show(); refreshThumb();
}
