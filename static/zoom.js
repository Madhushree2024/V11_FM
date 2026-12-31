/* Zoom & inspect: pan and zoom the full-resolution stack image without
   changing the main result view. Uses numbered_hires.jpg when the server made
   one, otherwise the normal numbered image. */
(() => {
  const $ = id => document.getElementById(id);
  const modal = $('zoom-modal'), canvas = $('zoom-canvas'), ctx = canvas.getContext('2d');
  let image = null, ctxInfo = null, view = {s: 1, x: 0, y: 0}, fitScale = 1, showLines = true;
  let flagged = [], flagIndex = -1, live = false, paused = false, poller = null;
  const MAX_ZOOM = 8;

  const imageUrl = () => {
    const {id, result} = ctxInfo, hires = result && result.hires_scale;
    const name = showLines ? (hires ? 'numbered_hires.jpg' : 'numbered.jpg')
                           : (hires ? 'panorama_hires.jpg' : 'panorama.jpg');
    return `/files/${id}/${name}?t=${ctxInfo.stamp}`;
  };
  const scaleOfImage = () => (ctxInfo.result && ctxInfo.result.hires_scale) || 1;

  function resize() {
    const box = canvas.parentElement.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr);
    canvas.style.width = box.width + 'px'; canvas.style.height = box.height + 'px';
    if (image) { const old = fitScale; fitScale = box.width / image.width; if (view.s < fitScale || old === 1) fit(); else draw(); }
  }
  function clamp() {
    const w = canvas.width / (window.devicePixelRatio || 1), h = canvas.height / (window.devicePixelRatio || 1);
    const iw = image.width * view.s, ih = image.height * view.s;
    view.x = iw <= w ? (w - iw) / 2 : Math.min(0, Math.max(w - iw, view.x));
    view.y = ih <= h ? (h - ih) / 2 : Math.min(0, Math.max(h - ih, view.y));
  }
  window.redrawMasks=()=>{if(!modal.hidden)draw()};
  function draw() {
    if (!image) return;
    const dpr = window.devicePixelRatio || 1;
    clamp();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#10140f'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = view.s < 3; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(image, view.x, view.y, image.width * view.s, image.height * view.s);
    const masks=$('mask-layer');
    const available=ctxInfo?.result?.ridge_details?.yolo?.mask_layer &&
      ctxInfo.id===window.zoomContext?.id && !$('mask-tools').hidden;
    $('zoom-masks').hidden=!available;
    if(available && window.masksVisible && masks.complete && masks.naturalWidth)
      ctx.drawImage(masks,view.x,view.y,image.width*view.s,image.height*view.s);
    $('zoom-level').textContent = Math.round(view.s / fitScale * 100) + '%';
  }
  function fit() { view.s = fitScale; view.x = 0; view.y = 0; draw(); }
  function zoomAt(px, py, factor) {
    const next = Math.min(fitScale * MAX_ZOOM, Math.max(fitScale, view.s * factor)), k = next / view.s;
    view.x = px - (px - view.x) * k; view.y = py - (py - view.y) * k; view.s = next; draw();
  }
  function center(rowWork) {
    const w = canvas.width / (window.devicePixelRatio || 1), h = canvas.height / (window.devicePixelRatio || 1);
    const y = rowWork * scaleOfImage();
    if (view.s < fitScale * 2.5) view.s = fitScale * 2.5;
    view.x = w / 2 - (image.width / 2) * view.s;
    view.y = h / 2 - y * view.s; draw();
  }
  function load() {
    return new Promise((resolve, reject) => {
      const next = new Image();
      next.onload = () => { const keep = image ? {mid: (canvas.height / (window.devicePixelRatio || 1) / 2 - view.y) / view.s, zoom: view.s / fitScale, left: view.x / view.s} : null;
        image = next; const box = canvas.parentElement.getBoundingClientRect(); fitScale = box.width / image.width;
        if (keep) { view.s = fitScale * keep.zoom; view.x = keep.left * view.s; view.y = canvas.height / (window.devicePixelRatio || 1) / 2 - keep.mid * view.s; draw(); } else fit();
        resolve(); };
      next.onerror = () => reject(new Error('The zoom image could not be loaded.'));
      next.src = imageUrl();
    });
  }
  async function open() {
    if (!window.zoomContext) return;
    ctxInfo = {...window.zoomContext, stamp: Date.now()};
    showLines = true; $('zoom-lines').setAttribute('aria-pressed', 'true');
    flagged = (ctxInfo.result.uncertain_rims || []).slice(); flagIndex = -1;
    $('zoom-flags').hidden = !flagged.length;
    $('zoom-rim').max = ctxInfo.result.count || 1;
    live = !!ctxInfo.result.provisional; paused = false;
    setNote();
    $('zoom-live').hidden = $('zoom-pause').hidden = !live;
    $('zoom-pause').setAttribute('aria-pressed', 'false'); $('zoom-pause').textContent = 'Pause';
    clearInterval(poller); poller = setInterval(refreshLive, 1000);
    modal.hidden = false; document.body.style.overflow = 'hidden';
    image = null; resize();
    try { await load(); } catch (e) { close(); alert(e.message); }
  }
  function close() { modal.hidden = true; document.body.style.overflow = ''; clearInterval(poller); }
  function setNote() {
    $('zoom-note').textContent = ctxInfo.result.hires_scale ? 'Full-resolution view'
      : live || ctxInfo.result.provisional ? 'Standard view (live scans use the standard-resolution view)'
      : 'Standard view (the video was not larger than the working size)';
  }
  // While a live scan runs, the page keeps publishing newer results. Follow them
  // unless paused, keeping the same zoom and place so the picture does not jump.
  async function refreshLive() {
    if (modal.hidden || paused) return;
    const latest = window.zoomContext;
    if (!latest || latest.result === ctxInfo.result) return;
    ctxInfo = {...latest, stamp: Date.now()};
    live = !!ctxInfo.result.provisional;
    $('zoom-live').hidden = $('zoom-pause').hidden = !live;
    flagged = (ctxInfo.result.uncertain_rims || []).slice(); flagIndex = -1;
    $('zoom-flags').hidden = !flagged.length; $('zoom-rim').max = ctxInfo.result.count || 1;
    setNote();
    try { await load(); } catch (e) { /* keep the last good image */ }
    if (!live) clearInterval(poller);
  }
  function gotoRim(number) {
    const rows = ctxInfo.result.edge_rows || [];
    if (number >= 1 && number <= rows.length && image) center(rows[number - 1]);
  }
  function step(direction) {
    if (!flagged.length) return;
    flagIndex = (flagIndex + direction + flagged.length) % flagged.length;
    $('zoom-rim').value = flagged[flagIndex]; gotoRim(flagged[flagIndex]);
  }

  $('open-zoom').onclick = open; $('zoom-close').onclick = close;
  $('zoom-in').onclick = () => zoomAt(canvas.clientWidth / 2, canvas.clientHeight / 2, 1.5);
  $('zoom-out').onclick = () => zoomAt(canvas.clientWidth / 2, canvas.clientHeight / 2, 1 / 1.5);
  $('zoom-fit').onclick = fit;
  $('zoom-lines').onclick = async e => {
    showLines = !showLines; e.currentTarget.setAttribute('aria-pressed', String(showLines));
    try { await load(); } catch (err) { alert(err.message); }
  };
  $('zoom-pause').onclick = e => { paused = !paused; e.currentTarget.setAttribute('aria-pressed', String(paused)); e.currentTarget.textContent = paused ? 'Resume' : 'Pause'; if (!paused) refreshLive(); };
  $('zoom-prev').onclick = () => step(-1); $('zoom-next').onclick = () => step(1);
  $('zoom-rim').addEventListener('change', e => gotoRim(Number(e.target.value)));
  canvas.addEventListener('wheel', e => { e.preventDefault(); const r = canvas.getBoundingClientRect();
    zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * .0015)); }, {passive: false});
  canvas.addEventListener('dblclick', e => { const r = canvas.getBoundingClientRect();
    if (view.s > fitScale * 1.5) fit(); else zoomAt(e.clientX - r.left, e.clientY - r.top, 3); });

  // One pointer pans, two pointers pinch.
  const pointers = new Map(); let lastDistance = 0;
  canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, e);
    if (pointers.size === 2) { const [a, b] = [...pointers.values()]; lastDistance = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY); } });
  canvas.addEventListener('pointermove', e => {
    if (!pointers.has(e.pointerId)) return;
    const previous = pointers.get(e.pointerId); pointers.set(e.pointerId, e);
    if (pointers.size === 1) { view.x += e.clientX - previous.clientX; view.y += e.clientY - previous.clientY; draw(); }
    else if (pointers.size === 2) { const [a, b] = [...pointers.values()], d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), r = canvas.getBoundingClientRect();
      if (lastDistance) zoomAt((a.clientX + b.clientX) / 2 - r.left, (a.clientY + b.clientY) / 2 - r.top, d / lastDistance); lastDistance = d; } });
  for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, e => { pointers.delete(e.pointerId); lastDistance = 0; });
  window.addEventListener('keydown', e => {
    if (modal.hidden) return;
    if (e.key === 'Escape') close();
    else if (e.key === '+' || e.key === '=') $('zoom-in').click();
    else if (e.key === '-') $('zoom-out').click();
    else if (e.key === '0') fit();
    else if (e.key === 'ArrowDown') { view.y -= 80; draw(); } else if (e.key === 'ArrowUp') { view.y += 80; draw(); }
    else if (e.key === 'ArrowLeft') { view.x += 80; draw(); } else if (e.key === 'ArrowRight') { view.x -= 80; draw(); }
  });
  window.addEventListener('resize', () => { if (!modal.hidden) resize(); });
})();
