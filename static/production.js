(() => {
  const panel = document.getElementById('production-history');
  const table = panel.querySelector('tbody');
  const number = new Intl.NumberFormat();
  async function update() {
    try {
      const response = await fetch('/api/production-history', {cache: 'no-store'});
      if (!response.ok) throw Error('History unavailable');
      const data = await response.json();
      for (const key of ['total', 'plates', 'daily_scans', 'daily_production']) {
        panel.querySelector('[data-metric="' + key + '"]').textContent = Number.isFinite(data[key]) ? number.format(data[key]) : "—";
      }
      if (Number.isInteger(data.daily_target)) {
        panel.querySelector('[data-daily-target]').textContent =
          'Plates in ' + number.format(data.daily_target) + '-count stacks';
      }
      const rows = data.recent.map(([time, id, count, , , size]) => {
        const row = document.createElement('tr');
        for (const value of [time, size || "—", count]) {
          row.insertCell().textContent = value;
        }
        return row;
      });
      table.replaceChildren(...rows);
      panel.querySelector('a').hidden = !data.excel;
      panel.querySelector('[data-status]').textContent = data.excel_current
        ? 'Excel is up to date'
        : 'Excel update pending';
      if (!rows.length) panel.querySelector('[data-status]').textContent += ' · No completed scans';
    } catch {
      panel.querySelector('[data-status]').textContent = 'Production history unavailable';
    }
  }
  async function poll() {
    await update();
    setTimeout(poll, 5000);
  }
  poll();
})();

(() => {
  const form = document.getElementById('stack-size-form');
  const field = form.elements.size;
  const status = document.getElementById('stack-size-status');
  const url = '/api/verified-stack-size';
  fetch(url).then(response => {
    if (!response.ok) throw Error();
    return response.json();
  }).then(data => { if (!field.value) field.value = data.size; setAdjustmentTarget(data.size); })
    .catch(() => { status.textContent = 'Could not load stack size.'; });
  form.onsubmit = async event => {
    event.preventDefault();
    try {
      const response = await fetch(url, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({size: Number(field.value)})
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.error || 'Save failed.');
      setAdjustmentTarget(data.size);
      status.textContent = 'Dashboard now counts stacks of ' + data.size + ' plates.';
    } catch (error) { status.textContent = error.message; }
  };
})();
