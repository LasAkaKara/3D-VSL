'use strict';

const byId = (id) => document.getElementById(id);
const roles = {front: 'Front · this computer', left: 'Left · phone', right: 'Right · phone'};
const params = new URLSearchParams(location.search);
const invite = params.has('room');
const inviteRoom = params.get('room');
const role = invite ? params.get('role') : 'front';
const remembered = invite ? `vsl-camera-${inviteRoom}-${role}` : 'vsl-capture-controller';
const clock = () => performance.now();
const camera = byId('roomVideo');
const phoneAddress = byId('phoneAddress');
let credentials = null;
let stream = null;
let status = null;
let timingSamples = [];
let capture = null;
let changing = false;
let polling = 0;
let lastQuery = '';
let availableLibraries = [];
let cameraFacing = invite ? 'environment' : 'user';
const previewInterval = 1000 / 15;
let previewTimer = 0;
let sendingPreview = false;
const previewCanvas = document.createElement('canvas');
const remotePreviews = {left: {}, right: {}};
const enrollmentVideos = {preview: 'enrollment3dPreview', front: 'enrollment3dFront', left: 'enrollment3dLeft', right: 'enrollment3dRight'};
let enrollmentReviewId = '';
let enrollmentReviewLoaded = false;
let enrollmentTakeId = '';
const enrollmentUrls = [];
let enrollmentStagesJob = '';
const enrollmentStages = new Map();

function renderEnrollmentStages(job) {
  const list = byId('enrollment3dStages');
  list.hidden = !job?.completed_stages;
  if ((job?.id || '') !== enrollmentStagesJob) {
    for (const entry of enrollmentStages.values()) {
      entry.video.pause();
      entry.video.removeAttribute('src');
      entry.video.load();
      if (entry.url) URL.revokeObjectURL(entry.url);
    }
    enrollmentStages.clear();
    list.replaceChildren();
    enrollmentStagesJob = job?.id || '';
    if (job) {
      for (const [key, title] of Object.entries({native: 'Native pose estimation · three views',
        synchronized: 'Time synchronization · three aligned views', agreement: 'Camera agreement · before filtering',
        final: 'Final skeleton · EKF + RTS'})) {
        const row = document.createElement('li');
        const heading = Object.assign(document.createElement('strong'), {textContent: title});
        const state = Object.assign(document.createElement('p'), {className: 'small', textContent: 'Waiting'});
        const video = Object.assign(document.createElement('video'), {controls: true, playsInline: true, preload: 'metadata', hidden: true});
        video.setAttribute('aria-label', title);
        const retry = Object.assign(document.createElement('button'), {type: 'button', className: 'button secondary', textContent: 'Retry preview', hidden: true});
        row.append(heading, state, video, retry);
        list.append(row);
        const entry = {state, video, retry};
        enrollmentStages.set(key, entry);
        retry.addEventListener('click', () => loadEnrollmentStage(job.id, entry));
      }
    }
  }
  for (const completed of job?.completed_stages || []) {
    const entry = enrollmentStages.get(completed.key);
    if (!entry || entry.asset) continue;
    entry.asset = completed.asset;
    loadEnrollmentStage(job.id, entry);
  }
  for (const entry of enrollmentStages.values()) {
    if (!entry.asset) entry.state.textContent = job.state === 'failed' ? 'Not reached' : 'Waiting';
  }
}

async function loadEnrollmentStage(jobId, entry) {
  if (entry.loading) return;
  entry.loading = true;
  entry.retry.hidden = true;
  entry.state.textContent = 'Done · loading preview…';
  try {
    const blob = await call(`/enrollment/assets/${entry.asset}`);
    if (enrollmentStagesJob !== jobId) return;
    entry.url = URL.createObjectURL(blob);
    entry.video.src = entry.url;
    entry.video.hidden = false;
    entry.state.textContent = 'Done';
  } catch {
    if (enrollmentStagesJob !== jobId) return;
    entry.state.textContent = 'Done · preview could not load';
    entry.retry.hidden = false;
  } finally {
    entry.loading = false;
  }
}

function say(message, error = false) {
  const output = byId('roomMessage');
  if (output.textContent !== message) output.textContent = message;
  output.classList.toggle('room-error', error);
}

async function call(path = '', data, body, previewAfter) {
  const headers = credentials ? {'X-Capture-Token': credentials.token} : {};
  if (data !== undefined) headers['Content-Type'] = 'application/json';
  if (body) headers['Content-Type'] = body.type;
  if (previewAfter !== undefined) headers['X-Preview-After'] = String(previewAfter);
  const room = credentials?.room_id || inviteRoom;
  const base = '/api/capture-rooms';
  const response = await fetch(room ? `${base}/${room}${path}` : base, {
    method: data !== undefined || body ? 'POST' : 'GET',
    headers, body: body || (data === undefined ? undefined : JSON.stringify(data)),
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    const error = new Error(problem.error || 'Capture room request failed.');
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return null;
  if (path.startsWith('/preview/')) {
    return {id: Number(response.headers.get('X-Preview-Id')), image: await response.blob()};
  }
  return path === '/archive' || path.startsWith('/enrollment/assets/') ? response.blob() : response.json();
}

async function sendPreview() {
  if (sendingPreview || changing || !credentials || !stream || document.hidden || !camera.videoWidth ||
      camera.readyState < 2) return;
  sendingPreview = true;
  const source = stream;
  try {
    const scale = Math.min(1, 320 / Math.max(camera.videoWidth, camera.videoHeight));
    previewCanvas.width = Math.max(1, Math.round(camera.videoWidth * scale));
    previewCanvas.height = Math.max(1, Math.round(camera.videoHeight * scale));
    previewCanvas.getContext('2d').drawImage(camera, 0, 0, previewCanvas.width, previewCanvas.height);
    const image = await new Promise((resolve) => previewCanvas.toBlob(resolve, 'image/jpeg', 0.65));
    if (image && stream === source && credentials && !changing) await call('/preview', undefined, image);
  } catch {
    // The next scheduled preview can proceed while the original recording continues.
  } finally {
    sendingPreview = false;
  }
}

function startPreview() {
  if (invite && stream && !previewTimer) previewTimer = setInterval(sendPreview, previewInterval);
}

function clearRemotePreview(key) {
  const preview = remotePreviews[key];
  if (preview.url) URL.revokeObjectURL(preview.url);
  remotePreviews[key] = {};
  const image = byId(`${key}Preview`);
  image.hidden = true;
  image.removeAttribute('src');
  byId(`${key}Placeholder`).hidden = false;
}

async function syncRemotePreview(key, cameraStatus) {
  let preview = remotePreviews[key];
  if ((!cameraStatus.ready && (preview.url || preview.loading)) || (cameraStatus.preview_id == null && preview.url)) {
    clearRemotePreview(key);
    preview = remotePreviews[key];
  }
  if (!cameraStatus.ready || preview.loading) return;
  preview.loading = true;
  try {
    while (preview === remotePreviews[key]) {
      const frame = await call(`/preview/${key}`, undefined, undefined, preview.id ?? 0);
      if (!frame || !frame.id || preview !== remotePreviews[key]) break;
      const url = URL.createObjectURL(frame.image);
      const image = byId(`${key}Preview`);
      image.src = url;
      image.hidden = false;
      byId(`${key}Placeholder`).hidden = true;
      if (preview.url) URL.revokeObjectURL(preview.url);
      preview.id = frame.id;
      preview.url = url;
    }
  } catch {
    // The controller will retry on the next status poll.
  } finally {
    preview.loading = false;
  }
}

function clockEstimate() {
  return timingSamples.reduce((best, sample) => sample.rtt < best.rtt ? sample : best);
}

function serverNow() {
  return clock() + clockEstimate().offset;
}

function phoneOrigin(value) {
  try {
    const url = new URL(value);
    const host = url.hostname.replace(/\.$/, '');
    if (url.protocol === 'https:' && !url.username && !url.password &&
        host !== 'localhost' && !host.endsWith('.localhost') && !host.startsWith('127.') &&
        !['[::1]', '[::]', '0.0.0.0'].includes(host)) {
      return url.origin;
    }
  } catch {
    // An empty or partially entered address has no usable origin.
  }
  return null;
}

function phoneInvite(key) {
  const origin = phoneOrigin(location.origin) || phoneOrigin(phoneAddress.value.trim());
  if (!origin) return '';
  const url = new URL('/capture-room', origin);
  url.search = new URLSearchParams({room: credentials.room_id, role: key});
  return url.href;
}

function updateInvites() {
  if (!credentials) return;
  for (const key of ['left', 'right']) {
    const url = phoneInvite(key);
    const link = byId(`invite-${key}`);
    const field = byId(`invite-url-${key}`);
    link.disabled = !url;
    field.value = url;
    field.hidden = true;
  }
}

function showRoomView(cameras) {
  byId('takePanel').hidden = cameras;
  byId('camerasPanel').hidden = !cameras;
  byId('takeResultsButton').setAttribute('aria-pressed', String(!cameras));
  byId('camerasButton').setAttribute('aria-pressed', String(cameras));
}

function initSlots() {
  const slots = byId('cameraSlots');
  slots.replaceChildren();
  for (const [key, name] of Object.entries(roles)) {
    const slot = document.createElement('li');
    const text = document.createElement('strong');
    text.textContent = name;
    const state = document.createElement('span');
    state.id = `slot-${key}`;
    slot.append(text, state);
    if (key !== 'front') {
      const link = document.createElement('button');
      link.type = 'button';
      link.textContent = `Copy ${key} invite`;
      link.id = `invite-${key}`;
      link.className = 'button secondary';
      link.addEventListener('click', async () => {
        const url = phoneInvite(key);
        if (!url) return;
        sessionStorage.setItem('vsl-phone-origin', new URL(url).origin);
        try {
          await navigator.clipboard.writeText(url);
          say(`${key === 'left' ? 'Left' : 'Right'} invite copied. Open it on that phone.`);
        } catch {
          field.hidden = false;
          field.select();
          say('Copy the selected invite link.');
        }
      });
      const field = document.createElement('input');
      field.id = `invite-url-${key}`;
      field.setAttribute('aria-label', `${key} invite link`);
      field.readOnly = true;
      field.hidden = true;
      const release = document.createElement('button');
      release.type = 'button';
      release.className = 'button secondary';
      release.textContent = `Release ${key} camera`;
      release.id = `release-${key}`;
      release.hidden = true;
      release.addEventListener('click', () => command('/release', {role: key}));
      slot.append(link, release, field);
    }
    slots.append(slot);
  }
  updateInvites();
}

function render() {
  if (!status) return;
  const {take, cameras, query} = status;
  const now = serverNow();
  const active = take && now < take.stop_ms;
  const stored = take && take.views[role];
  const cameraState = stored ? 'Clip uploaded' : capture?.uploading ? 'Uploading clip…' :
    capture?.recorder?.state === 'recording' ? 'Recording' : stream ? 'Camera ready' : 'Camera off';
  byId('cameraStatus').textContent = cameraState;
  byId('cameraStatus').classList.toggle('camera-ready', !!stream || !!stored);
  byId('enableCamera').disabled = changing;
  byId('enableCamera').hidden = !!stream;
  byId('disableCamera').hidden = !stream;
  byId('disableCamera').disabled = changing || !!active;
  byId('flipCamera').hidden = !invite || !stream;
  byId('flipCamera').disabled = changing || !!active;
  byId('retryUpload').hidden = !capture?.blob || !!stored || capture.uploading;
  const message = stored ? 'Uploaded. Your original clip is saved.' :
    capture?.error || (capture?.uploading ? 'Saving your original recording.' :
    active && now < take.start_ms ? `Recording starts in ${Math.ceil((take.start_ms - now) / 1000)}…` :
    capture?.recorder?.state === 'recording' ? 'Recording this take.' :
    take && !active ? 'Waiting for clips. Ask the controller to start a new take if recording was missed.' :
    'Waiting for the controller.');
  if (byId('recordStatus').textContent !== message) byId('recordStatus').textContent = message;
  if (role !== 'front') return;
  for (const key of Object.keys(roles)) {
    const entry = cameras[key];
    const state = take?.views[key] ? 'Uploaded' : entry.ready ? 'Ready' : entry.joined ? 'Paired · camera not ready' : 'Waiting to pair';
    byId(`slot-${key}`).textContent = state;
    if (key !== 'front') {
      byId(`${key}PreviewStatus`).textContent = state;
      byId(`${key}PreviewStatus`).classList.toggle('camera-ready', entry.ready || !!take?.views[key]);
      byId(`${key}PreviewNote`).textContent = take?.views[key] ? 'Original clip uploaded.' :
        entry.preview_id != null ? 'Live preview' :
        entry.joined ? 'Waiting for camera preview.' : `Open the ${key} camera invite on a phone.`;
      byId(`release-${key}`).hidden = !entry.joined;
      byId(`release-${key}`).disabled = changing || !!active;
    }
  }
  const count = take ? Object.keys(take.views).length : 0;
  const ready = Object.values(cameras).filter((entry) => entry.ready).length;
  byId('readyCount').textContent = `${ready} / 3 cameras ready`;
  byId('readyCount').classList.toggle('all-ready', ready === 3);
  const seconds = take ? Math.max(0, Math.min(now, take.stop_ms) - take.start_ms) / 1000 : 0;
  byId('takeTimer').textContent = `${seconds.toFixed(1)} / 10 s`;
  byId('startTake').disabled = changing || ready !== 3 || (take && now < take.stop_ms + 800);
  byId('startTake').textContent = take ? 'Start another take' : 'Start all cameras';
  byId('stopTake').disabled = changing || !active || now < take.start_ms;
  byId('closeRoom').disabled = changing || !!active;
  byId('roomLibrary').disabled = !availableLibraries.length || changing || query?.state === 'processing';
  byId('roomEmpty').hidden = !!take;
  byId('takeResults').hidden = !take;
  byId('takeId').textContent = take ? `${count}/3 clips saved · Take ${take.id.slice(0, 8)} · Sync unverified` : '';
  byId('exportTake').disabled = changing || count !== 3;
  byId('queryTake').disabled = changing || count !== 3 || query?.state === 'processing';
  renderEnrollment();
  renderQuery(query);
}

function clearEnrollmentReview() {
  enrollmentReviewId = '';
  enrollmentReviewLoaded = false;
  for (const id of Object.values(enrollmentVideos)) {
    const video = byId(id);
    video.pause(); video.removeAttribute('src'); video.load();
  }
  for (const url of enrollmentUrls.splice(0)) URL.revokeObjectURL(url);
  byId('approve3dWord').checked = byId('replace3dWord').checked = false;
}

async function loadEnrollmentReview(job) {
  clearEnrollmentReview();
  enrollmentReviewId = job.id;
  const loaded = await Promise.allSettled(Object.entries(enrollmentVideos).map(async ([name, id]) => {
    const blob = await call(`/enrollment/assets/${name}.mp4`);
    if (enrollmentReviewId !== job.id) return;
    const url = URL.createObjectURL(blob);
    enrollmentUrls.push(url);
    byId(id).src = url;
  }));
  if (enrollmentReviewId !== job.id) return;
  enrollmentReviewLoaded = loaded.every((entry) => entry.status === 'fulfilled');
  if (!enrollmentReviewLoaded) say('Review videos could not load. Refresh this room to retry before publishing.', true);
  render();
}

function renderEnrollment() {
  const take = status?.take;
  const job = status?.enrollment;
  const processing = ['queued', 'processing'].includes(job?.state);
  const gallery = status?.projected_gallery;
  const ready = take && Object.keys(take.views).length === 3;
  byId('add3dWord').disabled = changing || !ready || !gallery;
  if (take?.id !== enrollmentTakeId) {
    enrollmentTakeId = take?.id || '';
    clearEnrollmentReview();
    byId('enrollment3d').hidden = true;
    byId('add3dWord').setAttribute('aria-expanded', 'false');
    byId('enrollment3dLabel').value = take?.word || '';
  }
  if (processing) {
    byId('startTake').disabled = byId('closeRoom').disabled = true;
  }
  const label = byId('enrollment3dLabel').value.normalize('NFC').trim().replace(/\s+/g, ' ');
  byId('enrollment3dLabel').disabled = changing || processing;
  byId('process3dWord').disabled = changing || processing || !ready || !gallery || !label;
  byId('process3dWord').textContent = processing ? 'Processing 3D sign…' : 'Process labeled take';
  byId('enrollment3dStatus').textContent = job ? `${job.message}${processing && job.total ? ` · ${job.completed}/${job.total} frames` : ''}` : '';
  renderEnrollmentStages(job);
  const reviewed = job && ['review', 'published'].includes(job.state);
  byId('enrollment3dReview').hidden = !reviewed;
  if (!reviewed) return;
  byId('enrollment3dStats').textContent = `${job.label} · ${job.frames} retrieval frames · ${job.duration.toFixed(1)} s · 164 prepared views`;
  const warnings = byId('enrollment3dWarnings');
  if (warnings.dataset.job !== job.id) {
    warnings.dataset.job = job.id;
    warnings.replaceChildren(...job.warnings.map((text) => Object.assign(document.createElement('li'), {textContent: text})));
  }
  const existing = gallery.templates.find((row) => row.label.toLocaleLowerCase() === job.label.toLocaleLowerCase());
  byId('replace3dWordField').hidden = !existing || job.state === 'published';
  byId('publish3dWord').disabled = changing || job.state !== 'review' || !enrollmentReviewLoaded || label.toLocaleLowerCase() !== job.label.toLocaleLowerCase() ||
    !byId('approve3dWord').checked || (!!existing && !byId('replace3dWord').checked);
  byId('publish3dWord').textContent = job.state === 'published' ? 'Published to 3D library' : existing ? 'Replace saved 3D template' : 'Publish to 3D library';
  if (!byId('enrollment3d').hidden && enrollmentReviewId !== job.id) loadEnrollmentReview(job);
  if (job.state === 'published') {
    byId('roomLibrary').value = 'projected';
    sessionStorage.setItem('vsl-backend', 'projected');
  }
}

function renderQuery(query) {
  const key = JSON.stringify(query);
  if (key === lastQuery) return;
  lastQuery = key;
  const takeId = status.take?.id;
  let queued = {};
  try { queued = JSON.parse(sessionStorage.getItem('vsl-room-words') || '{}') || {}; } catch { /* Storage is optional. */ }
  const added = queued[takeId];
  byId('queryStatus').textContent = query?.error || (query?.state === 'processing' ? 'Matching all three clips…' :
    added ? `${added} added to the Recognize word sequence.` : '');
  byId('roomRanking').replaceChildren();
  byId('viewRanking').replaceChildren();
  byId('viewMatches').hidden = !query?.views;
  byId('combinedHeading').hidden = !query?.ranking?.length;
  for (const [index, match] of (query?.ranking || []).entries()) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'candidate';
    button.setAttribute('aria-label', `Use ${match.label} in Recognize`);
    button.setAttribute('aria-pressed', String(added === match.label));
    button.title = `Fusion score (higher is better) · ${Object.keys(match.ranks).map((key) => roles[key]).join(', ')}`;
    const rank = Object.assign(document.createElement('span'), {className: 'candidate-rank', textContent: String(index + 1)});
    const word = Object.assign(document.createElement('span'), {className: 'candidate-word', textContent: match.label});
    const score = Object.assign(document.createElement('span'), {className: 'candidate-distance', textContent: match.score.toFixed(4)});
    const use = Object.assign(document.createElement('span'), {className: 'candidate-use', textContent: added === match.label ? 'Added' : 'Use'});
    button.append(rank, word, score, use);
    button.addEventListener('click', () => {
      try {
        queued[takeId] = match.label;
        sessionStorage.setItem('vsl-room-words', JSON.stringify(queued));
        lastQuery = '';
        renderQuery(query);
        byId('roomRanking').children[index].firstElementChild.focus();
      } catch {
        say('Could not save this word in the browser.', true);
      }
    });
    item.append(button);
    byId('roomRanking').append(item);
  }
  for (const [key, view] of Object.entries(query?.views || {})) {
    const item = document.createElement('li');
    item.textContent = `${roles[key]} — ${view.error || view.ranking.map((match) => match.label).join(', ')}`;
    byId('viewRanking').append(item);
  }
}

function clearCapture() {
  if (!capture) return;
  clearTimeout(capture.startTimer);
  clearTimeout(capture.stopTimer);
  if (capture.recorder?.state === 'recording') {
    capture.recorder.onstop = null;
    capture.recorder.stop();
  }
  capture = null;
}

function trackTake(take) {
  if (!take || take.views[role]) return;
  if (capture?.id !== take.id) {
    clearCapture();
    capture = {id: take.id, scheduledStart: take.start_ms, chunks: []};
    if (stream && serverNow() < take.start_ms + 800) {
      const current = capture;
      current.startTimer = setTimeout(() => record(current), Math.max(0, take.start_ms - serverNow()));
    }
  }
  if (capture.scheduledStop !== take.stop_ms) {
    capture.scheduledStop = take.stop_ms;
    clearTimeout(capture.stopTimer);
    const current = capture;
    current.stopTimer = setTimeout(() => finish(current), Math.max(0, take.stop_ms - serverNow()));
  }
}

function record(current) {
  if (capture !== current || !stream) return;
  try {
    const mimeType = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4']
      .find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream, {mimeType, videoBitsPerSecond: 4_000_000});
    current.recorder = recorder;
    recorder.ondataavailable = ({data}) => { if (data.size) current.chunks.push(data); };
    recorder.onerror = () => {
      current.error = 'Recording failed. Check this camera and start another take.';
      render();
    };
    recorder.onstop = () => {
      if (capture !== current || current.error) return;
      if (current.stopped === undefined) {
        current.error = 'Camera stopped early. Check the connection and start another take.';
        render();
        return;
      }
      current.blob = new Blob(current.chunks, {type: recorder.mimeType || mimeType});
      current.chunks = [];
      upload(current);
    };
    current.started = serverNow();
    current.rtt = clockEstimate().rtt;
    recorder.start();
    render();
  } catch (error) {
    current.error = `Could not start recording. ${error.message}`;
    render();
  }
}

function finish(current) {
  if (capture !== current || current.recorder?.state !== 'recording') return;
  current.stopped = serverNow();
  current.recorder.stop();
}

async function upload(current) {
  if (current.uploading || !current.blob) return;
  current.uploading = true;
  current.error = '';
  render();
  const query = new URLSearchParams({take: current.id, start_ms: current.started,
    stop_ms: current.stopped, rtt_ms: current.rtt});
  try {
    await call(`/upload?${query}`, undefined, current.blob);
    current.blob = null;
  } catch (error) {
    current.error = `${error.message} Your clip is available for retry in this tab.`;
  } finally {
    current.uploading = false;
    render();
  }
}

function leave() {
  renderEnrollmentStages(null);
  clearEnrollmentReview();
  clearCapture();
  stopCamera();
  for (const key of Object.keys(remotePreviews)) clearRemotePreview(key);
  sessionStorage.removeItem(remembered);
  credentials = status = null;
  timingSamples = [];
  clearTimeout(polling);
  byId('roomWorkspace').hidden = true;
  byId('roomSetup').hidden = false;
}

async function poll() {
  if (!credentials) return;
  const sent = clock();
  try {
    const next = await call();
    if (!credentials) return;
    const received = clock();
    timingSamples.push({rtt: received - sent, offset: next.server_ms - (received + sent) / 2});
    if (timingSamples.length > 8) timingSamples.shift();
    status = next;
    trackTake(next.take);
    render();
    if (!invite) {
      for (const key of Object.keys(remotePreviews)) syncRemotePreview(key, next.cameras[key]);
    }
  } catch (error) {
    if (error.status === 422) leave();
    say(error.message, true);
  } finally {
    if (credentials) polling = setTimeout(poll, 260);
  }
}

async function enter(saved) {
  if (!saved && changing) return;
  changing = true;
  byId('enterRoom').disabled = true;
  try {
    credentials = saved || await call(invite ? '/join' : '', invite ? {role} : {});
    await call('/ready', {ready: false});
    sessionStorage.setItem(remembered, JSON.stringify(credentials));
    byId('roomSetup').hidden = true;
    byId('roomWorkspace').hidden = false;
    byId('controller').hidden = role !== 'front';
    for (const id of ['roomToolbar', 'roomFields', 'takeControls']) byId(id).hidden = role !== 'front';
    byId('cameraHeading').textContent = roles[role];
    if (role === 'front') {
      byId('roomId').textContent = `Room ${credentials.room_id.slice(0, 4).toUpperCase()}`;
      initSlots();
      showRoomView(false);
      byId('localInviteSetup').hidden = !!phoneOrigin(location.origin);
    }
    say('');
    poll();
  } catch (error) {
    leave();
    say(error.message, true);
  } finally {
    changing = false;
    byId('enterRoom').disabled = false;
  }
}

async function command(path, data = {}) {
  if (changing) return;
  changing = true;
  render();
  try {
    await call(path, data);
    if (path === '/close') leave();
    say('');
  } catch (error) {
    say(error.message, true);
  } finally {
    changing = false;
    render();
  }
}

function stopCamera() {
  clearInterval(previewTimer);
  previewTimer = 0;
  const previous = stream;
  stream = null;
  previous?.getTracks().forEach((track) => track.stop());
  camera.srcObject = null;
  camera.hidden = true;
  byId('previewHelp').hidden = false;
}

async function openCamera(facingMode) {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    throw new Error('Camera recording needs a supported browser and HTTPS on the network.');
  }
  const opened = await navigator.mediaDevices.getUserMedia({audio: false, video: {
    facingMode, width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30, max: 30},
  }});
  stream = opened;
  const track = opened.getVideoTracks()[0];
  cameraFacing = track.getSettings().facingMode || facingMode.exact || facingMode.ideal;
  track.addEventListener('ended', () => {
    if (stream === opened) setCamera(false);
  });
  camera.srcObject = opened;
  camera.hidden = false;
  byId('previewHelp').hidden = true;
  try {
    await camera.play();
    if (track.readyState !== 'live') throw new Error('The camera closed before it was ready.');
  } catch (error) {
    stopCamera();
    throw error;
  }
}

async function flipCamera() {
  if (changing || !stream || (status?.take && serverNow() < status.take.stop_ms)) return;
  changing = true;
  render();
  try {
    await call('/ready', {ready: false, switch_camera: true});
    const previous = cameraFacing;
    const next = previous === 'user' ? 'environment' : 'user';
    stopCamera();
    let switched = true;
    try {
      await openCamera({exact: next});
    } catch {
      switched = false;
      await openCamera({ideal: previous});
    }
    await call('/ready', {ready: true});
    startPreview();
    say(switched ? `${next === 'user' ? 'Front' : 'Rear'} camera selected.` :
      'The other camera is unavailable. Your previous camera is back on.', !switched);
  } catch (error) {
    say(error.message, true);
  } finally {
    changing = false;
    render();
  }
}

async function setCamera(enabled) {
  if (changing) return;
  changing = true;
  render();
  try {
    if (enabled) await openCamera({ideal: cameraFacing});
    await call('/ready', {ready: enabled});
    if (enabled) startPreview();
    say('');
  } catch (error) {
    say(error.message, true);
    enabled = false;
    call('/ready', {ready: false}).catch(() => {});
  } finally {
    if (!enabled) stopCamera();
    changing = false;
    render();
  }
}

byId('enterRoom').addEventListener('click', () => enter());
byId('enableCamera').addEventListener('click', () => setCamera(true));
byId('flipCamera').addEventListener('click', flipCamera);
byId('disableCamera').addEventListener('click', () => setCamera(false));
byId('retryUpload').addEventListener('click', () => upload(capture));
byId('startTake').addEventListener('click', () => command('/start', {
  word: byId('takeWord').value, signer: byId('takeSigner').value,
}));
byId('stopTake').addEventListener('click', () => command('/stop'));
byId('queryTake').addEventListener('click', () => command('/query', availableLibraries.length ? {backend: byId('roomLibrary').value} : {}));
byId('add3dWord').addEventListener('click', () => {
  const panel = byId('enrollment3d');
  panel.hidden = !panel.hidden;
  byId('add3dWord').setAttribute('aria-expanded', String(!panel.hidden));
  render();
  if (!panel.hidden) byId('enrollment3dLabel').focus();
});
byId('enrollment3dLabel').addEventListener('input', () => {
  byId('approve3dWord').checked = byId('replace3dWord').checked = false;
  render();
});
for (const id of ['approve3dWord', 'replace3dWord']) byId(id).addEventListener('change', render);
byId('process3dWord').addEventListener('click', () => command('/enroll', {label: byId('enrollment3dLabel').value}));
byId('publish3dWord').addEventListener('click', () => {
  const job = status?.enrollment;
  if (!job || byId('publish3dWord').disabled) return;
  const gallery = status.projected_gallery;
  const existing = gallery.templates.find((row) => row.label.toLocaleLowerCase() === job.label.toLocaleLowerCase());
  command('/publish', {approved: true, expected_version: gallery.version, replace_id: existing?.id || null});
});
byId('closeRoom').addEventListener('click', () => command('/close'));
byId('takeResultsButton').addEventListener('click', () => showRoomView(false));
byId('camerasButton').addEventListener('click', () => showRoomView(true));
byId('copyInvites').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(`Left: ${phoneInvite('left')}\nRight: ${phoneInvite('right')}`);
    say('Left and right camera invites copied.');
  } catch {
    showRoomView(true);
    byId('camerasButton').focus();
    say('Use the individual camera invites in the Cameras tab.');
  }
});
byId('exportTake').addEventListener('click', async () => {
  if (changing) return;
  changing = true;
  const takeId = status.take.id;
  render();
  try {
    const url = URL.createObjectURL(await call('/archive'));
    const link = document.createElement('a');
    link.href = url;
    link.download = `vsl-take-${takeId}.zip`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    say('Dataset ZIP downloaded.');
  } catch (error) {
    say(error.message, true);
  } finally {
    changing = false;
    render();
  }
});

if (invite) {
  document.body.classList.add('room-guest');
  byId('roomGlobal').hidden = true;
  if (!['left', 'right'].includes(role) || !/^[0-9a-f]{32}$/.test(inviteRoom)) {
    byId('enterRoom').disabled = true;
    say('This camera invite is invalid. Ask the controller for a new link.', true);
  } else {
    byId('setupHeading').textContent = roles[role];
    byId('setupHelp').textContent = 'Pair this phone, then enable its camera and keep this page open during the take.';
    byId('enterRoom').textContent = 'Pair camera';
  }
} else {
  fetch('/api/health').then((response) => {
    if (!response.ok) throw new Error('Server unavailable');
    return response.json();
  }).then((health) => {
    availableLibraries = health.available_backends || ['native'];
    const select = byId('roomLibrary');
    for (const option of select.options) option.disabled = !availableLibraries.includes(option.value);
    const preferred = sessionStorage.getItem('vsl-backend') || health.backend;
    select.value = availableLibraries.includes(preferred) ? preferred : availableLibraries[0];
    select.disabled = false;
    byId('roomConnection').textContent = health.device ? `Server ready · ${health.device.toUpperCase()}` : 'Server ready';
    byId('roomConnection').classList.add('ready');
  }).catch(() => { byId('roomConnection').textContent = 'Server unavailable'; });
  byId('roomLibrary').addEventListener('change', () => sessionStorage.setItem('vsl-backend', byId('roomLibrary').value));
}
phoneAddress.value = sessionStorage.getItem('vsl-phone-origin') || '';
phoneAddress.addEventListener('input', updateInvites);
const saved = sessionStorage.getItem(remembered);
if (saved && !byId('enterRoom').disabled) enter(JSON.parse(saved));
