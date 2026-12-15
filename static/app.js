// Segmented buttons that write into a hidden form input
document.querySelectorAll('.seg[data-name]').forEach(seg => seg.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  seg.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
  const inp = seg.parentElement.querySelector(`input[name="${seg.dataset.name}"]`);
  if (inp) { inp.value = b.dataset.v; inp.dispatchEvent(new Event('input', {bubbles: true})); }
}));

// Create Advert drawer
const overlay = document.getElementById('createOverlay');
const photos = document.getElementById('photos');
const thumbsBox = document.getElementById('thumbs');
const drop = document.getElementById('drop');
let picked = new DataTransfer();

function openCreate() { overlay.classList.add('show'); }
function closeCreate() { overlay.classList.remove('show'); }
document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeCreate(); typeof closeEditor === 'function' && closeEditor(); } });

function addFiles(list) {
  [...list].filter(f => f.type.startsWith('image/')).forEach(f => picked.items.add(f));
  photos.files = picked.files; renderPicked();
}
function renderPicked() {
  thumbsBox.innerHTML = '';
  [...picked.files].forEach((f, i) => {
    const d = document.createElement('div'); d.className = 'pick';
    d.innerHTML = `<img src="${URL.createObjectURL(f)}"><span>${(f.size / 1048576).toFixed(1)}MB</span><button type="button" title="Remove">×</button>`;
    d.querySelector('button').onclick = () => {
      const n = new DataTransfer(); [...picked.files].forEach((x, j) => j !== i && n.items.add(x)); picked = n; photos.files = picked.files; renderPicked();
    };
    thumbsBox.appendChild(d);
  });
  const n = picked.files.length;
  document.getElementById('submitBtn').disabled = !n;
  document.getElementById('submitBtn').textContent = n ? `Submit ${n} photo${n > 1 ? 's' : ''} →` : 'Submit →';
}
photos.addEventListener('change', () => { const l = [...photos.files]; picked = new DataTransfer(); addFiles(l); });
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => addFiles(e.dataTransfer.files));
document.getElementById('createForm').addEventListener('submit', () => {
  const b = document.getElementById('submitBtn'); b.disabled = true; b.textContent = 'Uploading…';
});
