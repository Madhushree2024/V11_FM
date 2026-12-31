(() => {
  const panel = document.getElementById('dino-live');
  const status = document.getElementById('dino-live-status');
  const report = document.getElementById('dino-live-report');
  let revision = 0;

  window.resetLiveDinoReview = () => {
    revision++;
    panel.hidden = true;
    report.hidden = true;
  };

  window.reviewCompletedLiveScan = async (id, result) => {
    if (!result.rim_paths?.length) return;
    const current = ++revision;
    panel.hidden = false;
    report.hidden = true;
    status.textContent = 'DINOv2 reviewing surface lines…';
    try {
      const review = await api('/api/dino/' + encodeURIComponent(id), {method: 'POST'});
      if (current !== revision) return;
      status.textContent = review.lines.length
        ? 'DINOv2 suggests inspecting line(s) ' + review.lines.join(', ') + '. Count unchanged.'
        : 'DINOv2 flagged no surface lines.';
      report.href = review.report;
      report.hidden = false;
    } catch {
      if (current === revision) status.textContent = 'DINOv2 review unavailable for this scan.';
    }
  };
})();
