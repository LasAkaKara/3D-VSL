'use strict';
// Camera picker for Recognize / Add a word: this computer, any other camera (USB webcam, Android USB-webcam mode,
// scrcpy v4l2 sink), or an Android phone over Wi-Fi (WebRTC). Everything downstream reads the #camera element.
// phoneLink.pairing() is also used by three-camera.js for the left and right phones.
window.phoneLink = (() => {
  const byId = (id) => document.getElementById(id);
  const picker = byId('cameraDevice'), address = byId('phoneAddress');
  const MIN_FPS = 15, MIN_SHORT_SIDE = 480;
  const pairings = new Set(), invites = new Set();

  function phoneOrigin(value) {  // same rule as capture-room.js: phones need a non-local HTTPS origin
    try {
      const url = new URL(value), host = url.hostname;
      if (url.protocol === 'https:' && host !== 'localhost' && !host.endsWith('.localhost') && !host.startsWith('127.') && host !== '[::1]') return url.origin;
    } catch { /* not an address yet */ }
    return null;
  }

  function stored(key) { try { return localStorage.getItem(key) || sessionStorage.getItem(key) || ''; } catch { return ''; } }

  function iceGathered(connection) {
    return new Promise((resolve) => {
      if (connection.iceGatheringState === 'complete') { resolve(); return; }
      connection.addEventListener('icegatheringstatechange', () => { if (connection.iceGatheringState === 'complete') resolve(); });
      setTimeout(resolve, 3000);
    });
  }

  /** One phone paired by a 6-digit code. `show(field, text)` receives 'code', 'status' and 'health' updates. */
  function pairing(show, onChange = () => {}) {
    let pair = null, peer = null, version = 0, polling = 0, previous = null;
    const state = {track: null, received: null};

    async function api(path, options = {}) {
      const response = await fetch(`/api/phone-cameras${path}`, {...options,
        headers: {...(options.headers || {}), ...(pair ? {'X-Phone-Token': pair.owner_token} : {})}});
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw Object.assign(new Error(data.error || 'Phone pairing failed.'), {status: response.status});
      return data;
    }

    function setTrack(track, status) {
      state.track = track;
      show('status', status);
      onChange();
    }

    async function answer(offer) {
      peer?.close();
      const connection = peer = new RTCPeerConnection();
      connection.addEventListener('track', (event) => {
        setTrack(event.track, 'Phone connected.');
        event.track.addEventListener('ended', () => { if (state.track === event.track) setTrack(null, 'Phone stream ended. Reconnect on the phone.'); });
      });
      connection.addEventListener('connectionstatechange', () => {
        if (connection === peer && ['failed', 'disconnected'].includes(connection.connectionState)) {
          setTrack(null, 'Phone disconnected. Tap Reconnect on the phone.');
        }
      });
      await connection.setRemoteDescription({type: 'offer', sdp: offer.offer});
      await connection.setLocalDescription(await connection.createAnswer());
      await iceGathered(connection);
      await api(`/${pair.id}/signal`, {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({type: 'answer', sdp: connection.localDescription.sdp, version: offer.version})});
    }

    async function poll(mine) {
      while (mine === polling && pair) {
        try {
          const reply = await api(`/${pair.id}/signal?after=${version}`);
          if (mine !== polling) return;
          if (reply.offer) { version = reply.version; show('status', 'Connecting to the phone…'); await answer(reply); }
          else if (reply.joined && !state.track) show('status', 'Phone joined. Waiting for its camera…');
        } catch (error) {
          if (mine !== polling) return;
          if (error.status === 422) { pair = null; show('status', error.message); return; }
          show('status', 'Waiting for the server…');
          await new Promise((resolve) => setTimeout(resolve, 2000));
        }
      }
    }

    // Stream health from WebRTC receive statistics: independent of rendering or tab visibility.
    async function measure() {
      if (!peer || peer.connectionState !== 'connected') { state.received = null; show('health', ''); return; }
      (await peer.getStats()).forEach((row) => {
        if (row.type !== 'inbound-rtp' || row.kind !== 'video') return;
        const fps = previous ? 1000 * (row.framesDecoded - previous.framesDecoded) / (row.timestamp - previous.timestamp) : row.framesPerSecond || 0;
        const delay = row.jitterBufferEmittedCount ? 1000 * row.jitterBufferDelay / row.jitterBufferEmittedCount : null;
        previous = row;
        state.received = {fps, width: row.frameWidth || 0, height: row.frameHeight || 0, delay};
        show('health', `${state.received.width}×${state.received.height} · ${fps.toFixed(0)} fps` + (delay == null ? '' : ` · ${Math.round(delay)} ms buffered`));
      });
    }
    setInterval(() => { measure().catch(() => {}); }, 1000);

    const handle = Object.assign(state, {
      measure,
      async start() {
        if (pair) return;
        try {
          pair = await api('', {method: 'POST'});
          version = 0;
          show('code', pair.code);
          show('status', 'Waiting for the phone…');
          poll(++polling);
        } catch (error) { show('status', error.message); }
      },
      close() {
        polling += 1; peer?.close(); peer = null; state.track = state.received = previous = null;
        if (pair) fetch(`/api/phone-cameras/${pair.id}`, {method: 'DELETE', headers: {'X-Phone-Token': pair.owner_token}, keepalive: true}).catch(() => {});
        pair = null;
        show('code', ''); show('health', '');
        onChange();
      },
      /** A problem that should stop capture, or null; waits briefly so receive statistics settle. */
      async check() {
        await new Promise((resolve) => setTimeout(resolve, 1200));
        await measure();
        const {received} = state;
        if (!received || received.fps < MIN_FPS) return `The phone stream is too slow (${(received?.fps || 0).toFixed(0)} fps). Move closer to the Wi-Fi hotspot or reconnect.`;
        if (Math.min(received.width, received.height) < MIN_SHORT_SIDE) return `The phone stream is too small (${received.width}×${received.height}). Wait a moment for quality to rise.`;
        return null;
      },
    });
    pairings.add(handle);
    return handle;
  }

  /** Keep `element` telling phones where to go; the address field shows only for an open phone panel on localhost. */
  function invite(element) {
    const update = () => {
      address.hidden = Boolean(phoneOrigin(location.origin)) || (byId('phonePanel').hidden && byId('threePanel').hidden);
      const where = phoneOrigin(location.origin) || phoneOrigin(address.value.trim());
      element.textContent = where ? `On the phone (Chrome), open ${where}/phone-camera and enter the code.`
        : `Enter this server's HTTPS address (printed by start-https.sh), then open it + /phone-camera on the phone and enter the code.`;
    };
    invites.add(update);
    update();
  }

  function refreshInvites() { invites.forEach((update) => update()); }

  const fields = {code: 'phoneCode', status: 'phoneStatus', health: 'phoneHealth'};
  const main = pairing((field, text) => { byId(fields[field]).textContent = text; },
    () => { if (main.track) byId('phoneStatus').textContent = 'Phone connected. Start the camera to use it.'; });
  invite(byId('phoneInvite'));

  // Page-clock time each frame was presented in #camera (rendering-dependent, so only used while fresh).
  // WebRTC mediaTime did not advance with real time on Chrome, which stretched live timing ~40x.
  let last = null;  // last presented frame {now, frame}
  function watch(video, source) {
    last = null;
    if (!video.requestVideoFrameCallback) return;
    const tick = (now, meta) => {
      if (video.srcObject !== source) return;
      last = {now, frame: meta.presentedFrames};
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  }

  async function refreshDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === 'videoinput');
    const chosen = picker.value;  // read after the await: the user may have changed it meanwhile
    picker.querySelectorAll('option[data-device]').forEach((option) => option.remove());
    const phone = picker.querySelector('option[value="phone"]');
    cameras.forEach((device, index) => {
      if (!device.deviceId) return;
      const option = new Option(device.label || `Camera ${index + 1}`, device.deviceId);
      option.dataset.device = '1';
      picker.insertBefore(option, phone);
    });
    if ([...picker.options].some((option) => option.value === chosen)) picker.value = chosen;
  }

  picker.addEventListener('change', () => {
    if (typeof live !== 'undefined' && (live.running || live.starting)) stopLive();
    else if (stream) closeCamera();
    byId('phonePanel').hidden = picker.value !== 'phone';
    if (picker.value === 'phone') main.start(); else main.close();
    refreshInvites();
  });
  address.value = stored('vsl-phone-origin');
  address.addEventListener('input', () => {
    try { localStorage.setItem('vsl-phone-origin', address.value.trim()); } catch { /* optional */ }
    refreshInvites();
  });
  navigator.mediaDevices?.addEventListener?.('devicechange', refreshDevices);
  refreshDevices();
  window.addEventListener('pagehide', () => pairings.forEach((pair) => pair.close()));

  return {
    pairing, invite, refreshInvites,
    /** A stream for #camera from the selected source. Phone streams are clones, so closing them keeps the link. */
    async acquire(frameRate) {
      if (picker.value === 'phone') {
        if (main.track?.readyState !== 'live') throw new Error('The phone camera is not connected yet. Follow the steps under the camera picker.');
        const source = new MediaStream([main.track.clone()]);
        queueMicrotask(() => watch(byId('camera'), source));
        return source;
      }
      const video = {width: {ideal: 1280}, height: {ideal: 720}, frameRate};
      if (picker.value) video.deviceId = {exact: picker.value}; else video.facingMode = 'user';
      const opened = await navigator.mediaDevices.getUserMedia({video, audio: false});
      refreshDevices();  // labels appear once permission is granted
      return opened;
    },
    /** Phone only: the last presented frame and its page-clock time (seconds), so no frame is sent twice. */
    frameTime() {
      const fresh = last && performance.now() - last.now < 250;  // stalled callbacks: fall back to the page clock
      return picker.value === 'phone' && fresh ? {frame: last.frame, seconds: last.now / 1000} : null;
    },
    /** Phone only: wait briefly for frames, then report a problem that should stop capture, or null. */
    check() { return picker.value === 'phone' ? main.check() : Promise.resolve(null); },
  };
})();
