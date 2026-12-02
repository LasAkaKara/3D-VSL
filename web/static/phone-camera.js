'use strict';
// Phone side: camera -> one WebRTC sender -> the paired Studio page. The server only relays the offer/answer.

const $ = (id) => document.getElementById(id);
const MAX_BITRATE = 6_000_000;  // local network only; keeps finger detail at 720p
let pair = null, stream = null, peer = null, sender = null, facing = 'environment', generation = 0, wakeLock = null, lastStats = null;

const status = (text) => { $('status').textContent = text; };

async function api(path, options = {}) {
  const headers = {...(options.headers || {}), ...(pair ? {'X-Phone-Token': pair.phone_token} : {})};
  const response = await fetch(`/api/phone-cameras${path}`, {...options, headers});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || 'The Studio server did not respond.');
  return data;
}

async function openCamera() {
  const opened = await navigator.mediaDevices.getUserMedia({audio: false, video: {
    facingMode: {ideal: facing}, width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30, max: 30},
  }});
  const track = opened.getVideoTracks()[0];
  track.contentHint = 'detail';
  stream?.getTracks().forEach((old) => old.stop());
  stream = opened;
  $('preview').srcObject = opened; $('preview').hidden = false;
  await $('preview').play().catch(() => {});
  return track;
}

function iceGathered(connection) {
  return new Promise((resolve) => {
    if (connection.iceGatheringState === 'complete') { resolve(); return; }
    const done = () => { if (connection.iceGatheringState === 'complete') resolve(); };
    connection.addEventListener('icegatheringstatechange', done);
    setTimeout(resolve, 3000);  // a LAN needs only host candidates
  });
}

async function connect() {
  const mine = ++generation;
  peer?.close();
  const connection = peer = new RTCPeerConnection();
  sender = connection.addTransceiver(stream.getVideoTracks()[0], {
    direction: 'sendonly', sendEncodings: [{maxBitrate: MAX_BITRATE, maxFramerate: 30}],
  }).sender;
  connection.addEventListener('connectionstatechange', () => {
    if (connection !== peer) return;
    const state = connection.connectionState;
    if (state === 'connected') status('Streaming to the Studio page.');
    if (state === 'failed' || state === 'disconnected') { status('Connection lost. Tap Reconnect.'); $('reconnect').hidden = false; }
  });
  await connection.setLocalDescription(await connection.createOffer());
  await iceGathered(connection);
  const {version} = await api(`/${pair.id}/signal`, {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({type: 'offer', sdp: connection.localDescription.sdp})});
  status('Waiting for the Studio page…');
  while (mine === generation) {
    const reply = await api(`/${pair.id}/signal?after=${version}`);
    if (reply.answer) {
      await connection.setRemoteDescription({type: 'answer', sdp: reply.answer});
      setTimeout(() => {  // seen once in testing: ICE never started; a fresh offer fixed it
        if (mine === generation && connection.connectionState !== 'connected') { status('Not connected yet. Tap Reconnect.'); $('reconnect').hidden = false; }
      }, 10000);
      break;
    }
    if (reply.version !== version) { status('Another tab took over this pairing.'); return; }
  }
  try {  // drop frames, not resolution, when the network is short
    const parameters = sender.getParameters();
    parameters.degradationPreference = 'maintain-resolution';
    await sender.setParameters(parameters);
  } catch { /* older browsers keep their default */ }
}

async function showStats() {
  if (!peer || peer.connectionState !== 'connected') return;
  const report = await sender.getStats();
  report.forEach((row) => {
    if (row.type !== 'outbound-rtp' || row.kind !== 'video') return;
    const mbps = lastStats ? 8 * (row.bytesSent - lastStats.bytesSent) / (row.timestamp - lastStats.timestamp) / 1000 : 0;
    lastStats = row;
    const limit = row.qualityLimitationReason && row.qualityLimitationReason !== 'none' ? ` · limited by ${row.qualityLimitationReason}` : '';
    $('stats').textContent = `${row.frameWidth || '?'}×${row.frameHeight || '?'} · ${Math.round(row.framesPerSecond || 0)} fps · ${mbps.toFixed(1)} Mbit/s${limit}`;
  });
}

async function keepAwake() {
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch { /* the user can keep the screen on */ }
}

async function start() {
  try {
    await openCamera();
    $('flip').hidden = false; $('joinForm').hidden = true; $('reconnect').hidden = true;
    keepAwake();
    await connect();
  } catch (error) {
    status(error.name === 'NotAllowedError' ? 'Camera permission was denied. Allow it in the browser settings.' : error.message);
    $('reconnect').hidden = !pair;
  }
}

$('joinForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) {
    status('This browser cannot stream the camera. Use Chrome on Android over HTTPS.'); return;
  }
  try {
    pair = await api('/join', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({code: $('code').value.trim()})});
    await start();
  } catch (error) { status(error.message); }
});
$('flip').addEventListener('click', async () => {
  facing = facing === 'environment' ? 'user' : 'environment';
  try { const track = await openCamera(); await sender?.replaceTrack(track); } catch (error) { status(error.message); }
});
$('reconnect').addEventListener('click', start);
document.addEventListener('visibilitychange', () => { if (!document.hidden && stream) keepAwake(); });
setInterval(showStats, 1000);
