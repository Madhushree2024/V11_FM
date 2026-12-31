(() => {
  const label = document.getElementById('viewer-count');
  let socket, timer, attempt = 0, delay = 1500;
  function retry(id) {
    if (id !== attempt) return;
    label.textContent = 'Offline';
    clearTimeout(timer);
    timer = setTimeout(connect, delay);
    delay = Math.min(60000, delay * 2);
  }
  async function connect() {
    const id = ++attempt;
    try {
      const response = await fetch('/api/viewer-ticket', {cache:'no-store'});
      if (!response.ok) throw Error();
      const {url} = await response.json();
      if (id !== attempt) return;
      socket = new WebSocket(url);
      socket.onmessage = e => {
        if (id !== attempt) return;
        const {viewers} = JSON.parse(e.data);
        if (Number.isSafeInteger(viewers)) {
          label.textContent = String(viewers);
          delay = 1500;
        }
      };
      socket.onclose = () => retry(id);
    } catch { retry(id); }
  }
  window.addEventListener('pagehide', () => {
    attempt++;
    clearTimeout(timer);
    socket?.close();
  });
  window.addEventListener('pageshow', connect);
})();
