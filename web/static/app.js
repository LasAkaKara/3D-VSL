'use strict';

const $ = (id) => document.getElementById(id);
const ui = Object.fromEntries(['connection', 'placeholder', 'camera', 'playback', 'skeleton',
  'recordingBadge', 'recordingTime', 'clipName', 'overlaySwitch', 'showSkeleton', 'uploadButton',
  'cameraButton', 'recordButton', 'fileInput', 'cameraMessage', 'queryButton', 'matchesPanel',
  'empty', 'processing', 'progressMessage', 'progress', 'progressDetail', 'elapsed', 'error',
  'errorMessage', 'retryButton', 'wordList',
  'wordForm', 'customWord', 'clearWords', 'enrollMode', 'labelField', 'wordLabel',
  'matchesTitle', 'enrollmentReview', 'threeReview', 'reviewLabel', 'reviewStats', 'reviewWarnings',
  'approveTemplate', 'replaceField', 'replaceTemplate', 'publishButton', 'publishMessage',
  'libraryPanel', 'libraryMessage', 'templateList', 'refreshLibrary', 'sequencePanel', 'title',
  'liveMode', 'liveControls', 'livePanel', 'liveStart', 'liveStop', 'livePauseToggle', 'liveFinish', 'liveDiscard',
  'liveSignStart', 'liveSignStop', 'liveManualControls', 'livePauseSettings', 'liveBoundaryHelp', 'liveDiagnostics',
  'liveCameraInfo', 'captureVideo', 'captureOverlay', 'postprocessedCapture', 'postprocessedCanvas', 'referenceCanvas',
  'referenceView', 'referenceChoice', 'referenceCaption', 'comparisonStatus', 'noMatch',
  'livePause', 'liveTolerance', 'liveState', 'liveMessage', 'livePauseProgress', 'liveSnapshot', 'liveMetrics', 'liveQueue',
  'liveResultIntro', 'liveRanking', 'liveAuto', 'matchingLibrary', 'liveSignerControls', 'liveSignerStatus', 'liveSigners',
  'translateButton', 'translationStatus', 'translationResult', 'translatedSentence', 'translationSource', 'translationStale',
  'followButton', 'followPanel', 'followClose', 'followWord', 'followVideo', 'followStatus',
  'cameraSource', 'recordSource', 'liveOptions', 'uploadDrop', 'browseVideo', 'livePauseMenu', 'pauseSettingLabel',
  'matchStates', 'matchesButton', 'captureDetailsButton', 'capturePanel', 'captureEmpty', 'reviewButton', 'templatesButton'].map((id) => [id, $(id)]));
let followGeneration = 0, followSigns = [];

let clip = null, clipURL = null, clipNeedsEndTrim = false, stream = null, recorder = null;
let recordCountdown = null, recordStartedAt = null;
let selectedClipName = 'No video selected';
let pose = null, animation = null, busy = false, ready = false, openingCamera = false;
let cameraGeneration = 0, activeJob = null, elapsedTimer = null;
let words = [];
let wordOrigins = [];
let wordReviews = [];
let translationConfig = {configured: false}, translating = false, translationDraft = null, translationError = '';
let translationQuietSince = null, translationFrameAt = null, translationLastAttempt = null;
const live = {running: false, starting: false, id: null, epoch: 0, action: null, frames: 0, recording: false,
  startReadyAt: null, autoReadyAt: null, paused: false, pausePingAt: 0,
  targetFps: 12.5,
  timestamps: [], controller: null, pending: new Map(), seen: new Set(), polling: false, segmentFrames: 0, segmentDuration: 0, holding: false};
let mode = 'live', review = null, publishing = false;
let source = 'camera', recognitionLibrary = 'native', liveSkeleton = true, resultView = 'matchStates';
let library = {version: 0, templates: []};
const MAX_BYTES = 50 * 1024 * 1024;
const MAX_SECONDS = 12;
const MANUAL_START_DELAY_MS = 1000;
const CAMERA_END_BUFFER_SECONDS = 1;
const MIN_BUFFERED_RECORDING_SECONDS = .5 + CAMERA_END_BUFFER_SECONDS;

function sessionGet(key) { try { return sessionStorage.getItem(key); } catch { return null; } }
function sessionSet(key, value) { try { value === null ? sessionStorage.removeItem(key) : sessionStorage.setItem(key, value); } catch { /* Storage is optional. */ } }

function panel(name) {
  for (const id of ['empty', 'processing', 'error', 'enrollmentReview', 'threeReview', 'livePanel']) ui[id].hidden = id !== name;
  ui.matchesPanel.setAttribute('aria-busy', String(name === 'processing'));
}

function setResultView(view) {
  resultView = view;
  ui.matchStates.hidden = view !== 'matchStates';
  ui.capturePanel.hidden = view !== 'capturePanel';
  ui.libraryPanel.hidden = view !== 'libraryPanel';
  ui.liveDiagnostics.open = view === 'capturePanel' && !ui.liveDiagnostics.hidden;
  for (const button of [ui.matchesButton, ui.followButton, ui.captureDetailsButton, ui.reviewButton, ui.templatesButton]) {
    button.setAttribute('aria-pressed', String(button.getAttribute('aria-controls') === view));
  }
}

function showResultView(view) {
  if (!ui.followPanel.hidden) closeFollowSign(false);
  setResultView(view);
}

function setSource(value) {
  if (source !== value && stream && !live.running && !live.starting && !recorder) {
    closeCamera();
    ui.playback.hidden = !clip;
    ui.placeholder.hidden = Boolean(clip);
  }
  source = value;
  controls();
}

function hasUnfinishedLiveSign() {
  return live.recording || live.segmentFrames > 0 || live.holding || Boolean(live.action) || live.autoReadyAt !== null;
}

function controls() {
  const recognizing = mode === 'live';
  const cameraActive = live.running || live.starting;
  const focused = document.activeElement;
  ui.matchingLibrary.disabled = busy || publishing || live.running || live.starting || mode === 'enrollment';
  const preparingRecording = recordCountdown !== null;
  const recording = Boolean(recorder) || preparingRecording;
  const isLiveSource = recognizing && source === 'camera';
  const isClipCamera = source === 'record' || (!recognizing && source === 'camera');
  ui.cameraSource.disabled = busy || publishing || recording || cameraActive;
  ui.recordSource.hidden = !recognizing;
  ui.recordSource.disabled = !ready || ui.cameraSource.disabled;
  ui.uploadButton.disabled = !ready || busy || publishing || recording || live.starting || hasUnfinishedLiveSign();
  for (const [value, button] of [['camera', ui.cameraSource], ['upload', ui.uploadButton], ['record', ui.recordSource]]) {
    button.setAttribute('aria-pressed', String(value === source));
  }
  ui.uploadDrop.hidden = source !== 'upload' || !ui.playback.hidden || cameraActive;
  ui.browseVideo.disabled = ui.uploadButton.disabled;
  ui.liveOptions.hidden = !isLiveSource;
  ui.liveCameraInfo.hidden = !isLiveSource;
  ui.overlaySwitch.hidden = !pose && !(isLiveSource && cameraActive);
  if (isLiveSource && cameraActive) ui.showSkeleton.checked = liveSkeleton;
  ui.cameraButton.hidden = !isClipCamera;
  ui.cameraButton.disabled = busy || publishing || recording || openingCamera;
  ui.recordButton.hidden = !stream || !isClipCamera;
  ui.recordButton.disabled = busy || publishing || openingCamera || preparingRecording ||
    (recorder && (recorder.state !== 'recording' ||
      (!recognizing && performance.now() - recordStartedAt < MIN_BUFFERED_RECORDING_SECONDS * 1000)));
  ui.recordButton.textContent = preparingRecording ? 'Starting in 1 second…' :
    recorder ? (recorder.state === 'recording' ? 'Stop recording' : 'Finishing recording…') : 'Start recording';
  ui.cameraButton.textContent = stream ? 'Close camera' : selectedClipName.startsWith('Camera recording') ? 'Re-record' : 'Enable camera';
  ui.queryButton.disabled = busy || publishing || recording || !ready || (!clip && !activeJob) || (mode === 'enrollment' && !ui.wordLabel.value.trim());
  ui.queryButton.textContent = busy ? 'Processing your sign…' : activeJob ? 'Resume processing' : 'Process labeled video ↗';
  ui.retryButton.disabled = busy || !ready || (!clip && !activeJob);
  ui.retryButton.textContent = activeJob ? 'Resume processing' : 'Retry this video';
  ui.enrollMode.disabled = ui.liveMode.disabled = busy || publishing || recording || cameraActive;
  ui.queryButton.hidden = recognizing;
  ui.matchesButton.hidden = ui.followButton.hidden = ui.captureDetailsButton.hidden = !recognizing;
  ui.reviewButton.hidden = ui.templatesButton.hidden = recognizing;
  ui.wordLabel.disabled = busy || publishing || recording;
  ui.publishButton.disabled = publishing || !review || review.published || !ui.approveTemplate.checked || (review.existingId && !ui.replaceTemplate.checked);
  ui.publishButton.textContent = publishing ? 'Publishing template…' : review?.published ? 'Template published' : review?.existingId ? 'Replace saved template' : 'Publish word template';
  ui.refreshLibrary.disabled = busy || publishing;
  ui.templateList.querySelectorAll('button').forEach((button) => { button.disabled = busy || publishing || recording; });
  ui.liveStart.hidden = !isLiveSource || cameraActive;
  ui.liveStart.disabled = !ready || busy || cameraActive;
  ui.liveStop.hidden = !recognizing || !cameraActive;
  ui.liveStop.disabled = !cameraActive;
  ui.livePauseToggle.hidden = !recognizing || !live.running;
  ui.livePauseToggle.disabled = !live.running || Boolean(live.action);
  ui.livePauseToggle.textContent = live.action === 'pause' ? 'Pausing…' : live.action === 'resume' ? 'Resuming…' : live.paused ? 'Resume live' : 'Pause live';
  ui.livePauseToggle.setAttribute('aria-pressed', String(live.paused));
  if (recognizing && cameraActive && focused === ui.liveStart) ui.liveStop.focus();
  if (recognizing && !cameraActive && !ui.liveStart.disabled && focused === ui.liveStop) ui.liveStart.focus();
  const manualCapture = !ui.liveAuto.checked;
  ui.livePauseMenu.hidden = ui.livePauseSettings.hidden = manualCapture;
  if (manualCapture) ui.livePauseMenu.open = false;
  ui.livePauseProgress.hidden = manualCapture;
  ui.liveControls.hidden = !isLiveSource || !cameraActive;
  ui.liveManualControls.hidden = !manualCapture;
  ui.liveFinish.hidden = manualCapture;
  ui.liveSignStart.disabled = !live.running || live.paused || Boolean(live.action) || live.recording || live.holding;
  ui.liveSignStop.disabled = !live.running || live.paused || Boolean(live.action) || (!live.recording && !live.holding) || (!live.holding && (live.segmentFrames < 4 || live.segmentDuration < 1.5));
  ui.liveBoundaryHelp.hidden = !isLiveSource;
  ui.liveBoundaryHelp.textContent = live.paused ? 'Recognition is paused. Resume live to capture a fresh sign. Camera preview stays on.' : manualCapture ? 'Start sign waits 1 second before recording. Stop sign & match trims the final second; leave a 1-second ending buffer. Camera tracking stays on.' :
    'Sign one word, then hold still. Automatic pauses submit a word. Use Finish word now if a pause is not detected.';
  ui.liveTolerance.disabled = live.running || live.starting;
  ui.livePause.disabled = live.running || live.starting;
  ui.liveAuto.disabled = live.running || live.starting;
  ui.liveFinish.disabled = !live.running || live.paused || Boolean(live.action) || (!live.holding && (live.segmentFrames < 4 || live.segmentDuration < .5));
  ui.liveDiscard.disabled = !live.running || live.paused || Boolean(live.action) || (!live.segmentFrames && !live.holding);
  translationControls();
  window.threeCamera?.sync();
}

function clearReview() {
  review = null;
  sessionSet('vsl-review', null);
  ui.approveTemplate.checked = ui.replaceTemplate.checked = false;
  ui.publishMessage.textContent = '';
}

function setMode(value) {
  if (busy || publishing || recorder || recordCountdown !== null || live.running || live.starting) return;
  if (stream || openingCamera) closeCamera();
  if (mode === 'live') recognitionLibrary = ui.matchingLibrary.value;
  mode = value;
  ui.matchingLibrary.value = mode === 'enrollment' ? 'native' : recognitionLibrary;
  source = 'camera';
  if (mode !== 'live') ui.captureVideo.pause();
  ui.liveSnapshot.hidden = true;
  showResultView('matchStates');
  clearReview();
  activeJob = null;
  sessionSet('vsl-query', null);
  sessionSet('vsl-mode', mode);
  ui.enrollMode.setAttribute('aria-pressed', String(mode === 'enrollment'));
  ui.liveMode.setAttribute('aria-pressed', String(mode === 'live'));
  ui.clipName.textContent = clip ? selectedClipName : 'No video selected';
  ui.playback.hidden = !clip;
  ui.placeholder.hidden = Boolean(clip);
  ui.labelField.hidden = mode !== 'enrollment';
  ui.sequencePanel.hidden = mode === 'enrollment';
  ui.matchesTitle.textContent = mode === 'enrollment' ? 'Review your template' : 'Closest matches';
  ui.title.textContent = mode === 'enrollment' ? 'Add a word' : 'Recognize signs';
  ui.empty.querySelector('h3').textContent = mode === 'enrollment' ? 'A new word starts here' : 'Your matches will appear here';
  ui.empty.querySelector('p').textContent = mode === 'enrollment' ? 'Label a video, process it, then review the sign before publishing.' : 'Start with a complete, single-word sign. You can review and select a word afterward.';
  clearPose();
  if (clipURL) ui.playback.src = clipURL;
  panel(mode === 'live' && (live.pending.size || !ui.liveDiagnostics.hidden) ? 'livePanel' : 'empty');
  if (ready) refreshHealth().catch(() => {});
  controls();
}
ui.liveMode.addEventListener('click', () => { if (mode !== 'live') setMode('live'); });
ui.enrollMode.addEventListener('click', () => {
  if (mode === 'enrollment') return;
  setMode('enrollment');
  fetchLibrary().catch((error) => { ui.libraryMessage.textContent = error.message; });
});
ui.matchesButton.addEventListener('click', () => showResultView('matchStates'));
ui.reviewButton.addEventListener('click', () => showResultView('matchStates'));
ui.captureDetailsButton.addEventListener('click', () => showResultView('capturePanel'));
ui.templatesButton.addEventListener('click', () => showResultView('libraryPanel'));

ui.cameraSource.addEventListener('click', () => setSource('camera'));
ui.recordSource.addEventListener('click', () => setSource('record'));
function updatePauseSettingLabel() {
  const tolerance = {normal: 'Normal', relaxed: 'Tolerant', precise: 'Sensitive'};
  ui.pauseSettingLabel.textContent = `${ui.livePause.value || '–'} s · ${tolerance[ui.liveTolerance.value]}`;
  resetTranslationPause();
  translationControls();
}
ui.livePause.addEventListener('input', updatePauseSettingLabel);
ui.liveTolerance.addEventListener('change', updatePauseSettingLabel);

function closeFollowSign(restoreFocus = true) {
  followGeneration += 1;
  ui.followVideo.pause(); ui.followVideo.removeAttribute('src'); ui.followVideo.load();
  ui.followPanel.hidden = true;
  setResultView('matchStates');
  ui.followButton.setAttribute('aria-expanded', 'false');
  if (restoreFocus) ui.followButton.focus();
}
function loadFollowVideo() {
  const sign = followSigns.find((row) => row.id === ui.followWord.value);
  if (!sign) return;
  ui.followStatus.textContent = `Preparing example for ${sign.label}…`;
  ui.followVideo.setAttribute('aria-label', `Reference sign: ${sign.label}`);
  ui.followVideo.src = sign.video_url; ui.followVideo.load();
}
ui.followButton.addEventListener('click', async () => {
  if (!ui.followPanel.hidden) { closeFollowSign(); return; }
  const generation = ++followGeneration, previous = ui.followWord.value;
  setResultView('followPanel');
  ui.followPanel.hidden = false;
  ui.followButton.setAttribute('aria-expanded', 'true'); ui.followWord.disabled = true;
  ui.followStatus.textContent = 'Loading available example words…';
  try {
    const result = await request('/api/follow-signs');
    if (generation !== followGeneration) return;
    followSigns = result.signs;
    ui.followWord.replaceChildren(...followSigns.map((sign) => new Option(sign.label, sign.id)));
    if (!followSigns.length) { ui.followStatus.textContent = 'No example videos are available. Add a reviewed word video to the library, then try again.'; return; }
    if (followSigns.some((sign) => sign.id === previous)) ui.followWord.value = previous;
    ui.followWord.disabled = false; loadFollowVideo(); ui.followWord.focus();
  } catch (error) {
    if (generation === followGeneration) ui.followStatus.textContent = `${error.message} Close and open Follow a Sign to retry.`;
  }
});
ui.followClose.addEventListener('click', () => closeFollowSign());
ui.followWord.addEventListener('change', loadFollowVideo);
ui.followVideo.addEventListener('loadeddata', () => {
  if (!ui.followPanel.hidden) ui.followStatus.textContent = 'Press play to watch the sign. Replay as often as you like.';
});
ui.followVideo.addEventListener('error', () => {
  if (!ui.followPanel.hidden && ui.followVideo.hasAttribute('src')) ui.followStatus.textContent = 'This example could not load. Choose another word, or close and reopen Follow a Sign to retry.';
});
ui.wordLabel.addEventListener('input', () => {
  sessionSet('vsl-label', ui.wordLabel.value);
  if (review) { clearReview(); panel('empty'); cameraMessage('Word label changed. Process the video again to review it.'); }
  controls();
});

function cameraMessage(message) {
  ui.cameraMessage.textContent = message;
  ui.cameraMessage.hidden = !message;
}

function showError(message) {
  showResultView('matchStates');
  panel('error');
  ui.errorMessage.textContent = message;
}

function closeCamera() {
  clearTimeout(recordCountdown);
  recordCountdown = null;
  cameraGeneration += 1;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  ui.camera.srcObject = null;
  ui.camera.hidden = true;
  ui.liveSnapshot.hidden = true;
  openingCamera = false;
  controls();
}

function clearPose() {
  pose = null;
  cancelAnimationFrame(animation);
  ui.skeleton.hidden = true;
  ui.overlaySwitch.hidden = true;
  ui.showSkeleton.checked = false;
}

function setClip(blob, name, needsEndTrim = false) {
  closeCamera();
  clearPose();
  clearReview();
  if (clipURL) URL.revokeObjectURL(clipURL);
  clip = blob;
  clipNeedsEndTrim = needsEndTrim;
  clipURL = URL.createObjectURL(blob);
  ui.playback.src = clipURL;
  ui.playback.hidden = false;
  ui.placeholder.hidden = true;
  ui.clipName.textContent = name;
  selectedClipName = name;
  activeJob = null;
  sessionSet('vsl-query', null);
  cameraMessage('');
  panel('empty');
  controls();
}

ui.uploadButton.addEventListener('click', () => {
  if (source === 'upload' || clip || live.running) ui.fileInput.click();
  else { setSource('upload'); ui.browseVideo.focus(); }
});
ui.browseVideo.addEventListener('click', () => ui.fileInput.click());
function chooseVideo(file) {
  if (!file) return;
  if (ui.uploadButton.disabled) return;
  if (!file.size || file.size > MAX_BYTES) { showError('Choose a nonempty video smaller than 50 MiB.'); return; }
  if (file.type && !file.type.startsWith('video/')) { showError('Choose a video file, such as MP4, MOV or WebM.'); return; }
  if (live.running) stopLive();
  source = 'upload';
  window.threeCamera?.discard();
  setClip(file, file.name);
  showResultView('matchStates');
  if (mode === 'live') runQuery();
}
ui.fileInput.addEventListener('change', () => {
  const file = ui.fileInput.files[0];
  ui.fileInput.value = '';
  chooseVideo(file);
});
ui.uploadDrop.addEventListener('dragover', (event) => { event.preventDefault(); });
ui.uploadDrop.addEventListener('drop', (event) => {
  event.preventDefault();
  chooseVideo(event.dataTransfer.files[0]);
});

ui.cameraButton.addEventListener('click', async () => {
  if (stream) {
    closeCamera();
    ui.playback.hidden = !clip;
    ui.placeholder.hidden = Boolean(clip);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    cameraMessage('Camera recording needs a supported browser on HTTPS or localhost. You can still upload a video.');
    return;
  }
  openingCamera = true;
  const generation = ++cameraGeneration;
  controls();
  try {
    const captured = await phoneLink.acquire({ideal: 25, max: 30});
    if (generation !== cameraGeneration) { captured.getTracks().forEach((track) => track.stop()); return; }
    stream = captured;
    ui.playback.pause();
    clearPose();
    ui.playback.hidden = true;
    ui.placeholder.hidden = true;
    ui.camera.hidden = false;
    ui.camera.srcObject = stream;
    await ui.camera.play();
    const problem = await phoneLink.check();
    if (problem) throw Object.assign(new Error(problem), {name: 'PhoneStream'});
    cameraMessage(mode === 'enrollment' ?
      'Camera ready. There is a 1-second countdown. After signing, hold still for 1 second before stopping.' :
      'Camera ready. Sign one word after starting, then stop when the sign is complete.');
  } catch (error) {
    closeCamera();
    ui.playback.hidden = !clip;
    ui.placeholder.hidden = Boolean(clip);
    cameraMessage(error.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow camera access or upload a video instead.'
      : ['PhoneStream', 'Error'].includes(error.name) && error.message ? error.message
      : 'Could not open your camera. Check that it is connected and not in use, or upload a video.');
  } finally {
    openingCamera = false;
    controls();
  }
});

ui.recordButton.addEventListener('click', () => {
  if (ui.recordButton.disabled || !stream) return;
  if (recorder) {
    recorder.stop();
    controls();
    return;
  }
  if (mode === 'enrollment') {
    cameraMessage('Get ready. Recording starts in 1 second.');
    recordCountdown = setTimeout(() => {
      recordCountdown = null;
      beginRecording(true);
    }, MANUAL_START_DELAY_MS);
    controls();
  } else {
    beginRecording(false);
  }
});

function beginRecording(needsEndTrim) {
  const mimeType = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((type) => MediaRecorder.isTypeSupported(type));
  const chunks = [];
  let clockTimer, limitTimer;
  try {
    const activeRecorder = new MediaRecorder(stream, mimeType ? {mimeType} : undefined);
    recorder = activeRecorder;
    const finishRecording = () => {
      clearInterval(clockTimer);
      clearTimeout(limitTimer);
      ui.recordingBadge.hidden = true;
      recorder = null;
      recordStartedAt = null;
    };
    activeRecorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
    activeRecorder.addEventListener('stop', () => {
      if (recorder !== activeRecorder) return;
      threeCamera.stop();
      const seconds = (performance.now() - recordStartedAt) / 1000;
      const blob = new Blob(chunks, {type: activeRecorder.mimeType || mimeType || 'video/webm'});
      finishRecording();
      if (blob.size) {
        setClip(blob, `Camera recording · ${seconds.toFixed(1)}s`, needsEndTrim);
        showResultView('matchStates');
        if (needsEndTrim) cameraMessage('Processing removes the final second before review.');
        else runQuery();
      }
      else { cameraMessage('Recording was empty. Try again or upload a video.'); controls(); }
    }, {once: true});
    activeRecorder.addEventListener('error', () => {
      if (recorder !== activeRecorder) return;
      threeCamera.stop();
      finishRecording();
      cameraMessage('Recording failed. Try again or upload a video.');
      controls();
    });
    activeRecorder.start(250);
    threeCamera.record();
    recordStartedAt = performance.now();
    ui.recordingBadge.hidden = false;
    ui.recordingTime.textContent = '0.0s';
    cameraMessage(needsEndTrim ? 'Recording. Leave one second after the sign before stopping.' :
      'Recording one sign. Stops automatically after 12 seconds.');
    clockTimer = setInterval(() => {
      const seconds = (performance.now() - recordStartedAt) / 1000;
      ui.recordingTime.textContent = `${seconds.toFixed(1)}s`;
      if (needsEndTrim && seconds >= MIN_BUFFERED_RECORDING_SECONDS && ui.recordButton.disabled) controls();
    }, 100);
    const maxSeconds = MAX_SECONDS + (needsEndTrim ? CAMERA_END_BUFFER_SECONDS : 0);
    limitTimer = setTimeout(() => {
      if (activeRecorder.state === 'recording') { activeRecorder.stop(); controls(); }
    }, maxSeconds * 1000);
    controls();
  } catch {
    recorder = null;
    recordStartedAt = null;
    cameraMessage('This browser could not start recording. Try another browser or upload a video.');
    controls();
  }
}

ui.playback.addEventListener('error', () => {
  if (clip && !pose) cameraMessage('This browser cannot preview that format yet. Submit it to let the server prepare playback.');
});

async function request(url, options = {}) {
  const response = await fetch(url, {...options, signal: AbortSignal.timeout(30000)});
  const data = await response.json();
  if (!response.ok) { const error = new Error(data.error || `Server request failed (${response.status}).`); error.status = response.status; throw error; }
  return data;
}

async function runQuery() {
  if (mode === 'enrollment' && threeCamera.active) return threeCamera.process();
  if (busy || !ready || (!clip && !activeJob)) return;
  busy = true;
  closeCamera();
  ui.playback.hidden = !clip;
  ui.placeholder.hidden = Boolean(clip);
  controls();
  showResultView('matchStates');
  panel('processing');
  ui.progress.removeAttribute('value');
  ui.progressMessage.textContent = activeJob ? 'Reconnecting to your query…' : 'Uploading video…';
  ui.progressDetail.textContent = 'Server processing continues if you leave this page.';
  const started = performance.now();
  ui.elapsed.textContent = '0s';
  elapsedTimer = setInterval(() => { ui.elapsed.textContent = `${Math.floor((performance.now() - started) / 1000)}s`; }, 1000);
  try {
    if (!activeJob) {
      const enrollment = mode === 'enrollment';
      const params = new URLSearchParams(enrollment ? {label: ui.wordLabel.value} : {backend: ui.matchingLibrary.value});
      if (enrollment && clipNeedsEndTrim) params.set('camera_recording', '1');
      const endpoint = `/api/${enrollment ? 'enrollments' : 'queries'}?${params}`;
      const submitted = await request(endpoint, {method: 'POST', headers: {'Content-Type': clip.type || 'video/mp4'}, body: clip});
      activeJob = submitted.id;
      sessionSet('vsl-query', activeJob);
      sessionSet('vsl-job-kind', mode);
    }
    for (;;) {
      let job;
      try { job = await request(`/api/queries/${activeJob}`); }
      catch (error) {
        if (error.message.includes('expired')) { activeJob = null; sessionSet('vsl-query', null); }
        throw error;
      }
      ui.progressMessage.textContent = job.message;
      if (job.stage === 'extracting' && job.total) {
        ui.progress.max = job.total;
        ui.progress.value = job.completed;
        ui.progressDetail.textContent = `${job.completed} of ${job.total} video frames`;
      } else {
        ui.progress.removeAttribute('value');
        ui.progressDetail.textContent = job.stage === 'queued' ? 'Another query is running. Yours is next in the queue.' : 'Your video is being processed on the server.';
      }
      if (job.status === 'failed') {
        activeJob = null;
        sessionSet('vsl-query', null);
        throw new Error(job.message);
      }
      if (job.status === 'complete') {
        if (job.kind === 'enrollment') renderReview(job);
        else {
          ui.clipName.textContent = clip ? selectedClipName : `Processed video · ${job.result.duration.toFixed(1)}s`;
          ui.playback.src = job.preview_url;
          ui.playback.hidden = false;
          ui.placeholder.hidden = true;
          acceptRecognition(job);
          ui.liveQueue.textContent = '';
          panel('livePanel');
        }
        activeJob = null;
        sessionSet('vsl-query', null);
        await loadPose(job);
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 700));
    }
  } catch (error) {
    showError(activeJob ? 'Connection interrupted. Resume processing to reconnect to the same job.' : error.message);
  } finally {
    busy = false;
    clearInterval(elapsedTimer);
    controls();
  }
}

async function loadPose(job) {
  try {
    pose = await request(job.pose_url);
    ui.overlaySwitch.hidden = false;
    ui.showSkeleton.checked = true;
    ui.skeleton.hidden = false;
    drawSkeleton();
  } catch { cameraMessage('Processing is complete. Skeleton preview could not load; check the connection and retry.'); }
}

function renderReview(job) {
  clearPose();
  clearReview();
  review = {job, version: library.version, existingId: null, published: false};
  sessionSet('vsl-review', job.id);
  ui.wordLabel.value = job.label;
  sessionSet('vsl-label', job.label);
  ui.reviewLabel.textContent = job.label;
  ui.clipName.textContent = `Processed sign · ${job.result.duration.toFixed(1)}s`;
  ui.playback.src = job.preview_url;
  ui.playback.hidden = false;
  ui.placeholder.hidden = true;
  cameraMessage('');
  const coverage = job.result.quality.block_coverage || [];
  const rows = [['Video length', `${job.result.duration.toFixed(1)}s`], ['Native frames', String(job.result.frames)],
    ['Observed hand details', `${Math.round((coverage[1] || 0) * 100)}%`], ['Saved template', '']];
  ui.reviewStats.replaceChildren(...rows.map(([title, value]) => {
    const div = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = title; dd.textContent = value; div.append(dt, dd); return div;
  }));
  ui.reviewStats.title = `Processed in ${job.result.timing.total.toFixed(1)}s`;
  ui.reviewWarnings.replaceChildren(...(job.result.warnings || []).map((message) => Object.assign(document.createElement('li'), {textContent: message})));
  updateReplacement();
  panel('enrollmentReview');
  controls();
}

function updateReplacement() {
  if (!review) return;
  const existing = library.templates.find((row) => row.label.normalize('NFC').toLocaleLowerCase() === review.job.label.normalize('NFC').toLocaleLowerCase());
  review.existingId = existing?.id || null;
  ui.replaceField.hidden = !existing;
  ui.reviewStats.lastElementChild.lastElementChild.textContent = existing ? 'Exists' : 'New';
}

async function fetchLibrary() {
  library = await request('/api/templates');
  renderLibrary();
  if (review && !review.published) {
    if (review.version !== library.version) {
      review.version = library.version;
      ui.approveTemplate.checked = ui.replaceTemplate.checked = false;
    }
    updateReplacement();
  }
  controls();
  return library;
}

function renderLibrary() {
  ui.templatesButton.textContent = `My templates (${library.templates.length})`;
  if (!library.templates.length) {
    ui.templateList.replaceChildren(Object.assign(document.createElement('p'), {className: 'small', textContent: 'No added templates yet. Process a labeled video to create your first one.'}));
    return;
  }
  ui.templateList.replaceChildren(...library.templates.map((row) => {
    const card = document.createElement('article'); card.className = 'template-card'; card.dataset.id = row.id;
    const title = document.createElement('h3'); title.textContent = row.label;
    const video = document.createElement('video'); video.src = row.preview_url; video.controls = true; video.playsInline = true; video.preload = 'none'; video.setAttribute('aria-label', `Saved template for ${row.label}`);
    const detail = document.createElement('p'); detail.className = 'small'; detail.textContent = `${row.frames} frames · ${row.duration.toFixed(1)}s`;
    const actions = document.createElement('div'); actions.className = 'template-actions';
    const replace = document.createElement('button'); replace.type = 'button'; replace.className = 'button secondary'; replace.textContent = 'Replace video'; replace.disabled = busy || publishing;
    replace.setAttribute('aria-label', `Replace template for ${row.label}`);
    replace.addEventListener('click', () => { setMode('enrollment'); ui.wordLabel.value = row.label; sessionSet('vsl-label', row.label); cameraMessage('Choose a replacement video, then process and review it.'); ui.wordLabel.focus(); controls(); });
    const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'button secondary'; remove.textContent = 'Remove template'; remove.disabled = busy || publishing;
    remove.setAttribute('aria-label', `Remove template for ${row.label}`);
    remove.addEventListener('click', async () => {
      publishing = true; controls(); renderLibrary();
      try {
        library = await request(`/api/templates/${row.id}`, {method: 'DELETE', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({expected_version: library.version})});
        ui.libraryMessage.textContent = `${row.label} template removed.`;
        if (review?.job.label === row.label) { review.published = false; review.version = library.version; updateReplacement(); }
        await refreshHealth();
      } catch (error) { ui.libraryMessage.textContent = error.message; await fetchLibrary().catch(() => {}); }
      finally { publishing = false; renderLibrary(); controls(); }
    });
    actions.append(replace, remove); card.append(title, video, detail, actions); return card;
  }));
}

async function refreshHealth() {
  const health = await request('/api/health');
  renderHealth(health);
}
function renderHealth(health) {
  const library = health.libraries?.[ui.matchingLibrary.value] || health;
  ui.connection.textContent = health.device ? `Server ready · ${health.device.toUpperCase()}` : 'Server ready';
  const scope = `${library.labels} words in the selected library`;
  ui.connection.append(Object.assign(document.createElement('span'), {className: 'sr-only', textContent: ` · ${scope}`}));
  ui.connection.title = scope;
  ui.connection.classList.add('ready');
}
ui.refreshLibrary.addEventListener('click', () => fetchLibrary().catch((error) => { ui.libraryMessage.textContent = error.message; }));
ui.approveTemplate.addEventListener('change', controls);
ui.replaceTemplate.addEventListener('change', controls);
ui.publishButton.addEventListener('click', async () => {
  if (!review || publishing || ui.publishButton.disabled) return;
  publishing = true; controls(); renderLibrary();
  try {
    library = await request(`/api/enrollments/${review.job.id}/publish`, {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({approved: true, expected_version: review.version, replace_id: review.existingId})});
    review.published = true;
    recognitionLibrary = ui.matchingLibrary.value = 'native';
    sessionSet('vsl-backend', 'native');
    sessionSet('vsl-review', null);
    ui.publishMessage.textContent = `${review.job.label} is published. The 2D library is selected so queries include your saved video.`;
    await refreshHealth();
  } catch (error) {
    ui.publishMessage.textContent = error.message;
    ui.approveTemplate.checked = ui.replaceTemplate.checked = false;
    await fetchLibrary().catch(() => {});
  } finally { publishing = false; renderLibrary(); controls(); }
});

const bodyEdges = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12]];
const handEdges = (root) => [0, 4, 8, 12, 16].flatMap((_, finger) => {
  const first = root + 1 + finger * 4;
  return [[root, first], [first, first + 1], [first + 1, first + 2], [first + 2, first + 3]];
});

function drawSkeleton() {
  cancelAnimationFrame(animation);
  if (!pose || !ui.showSkeleton.checked || ui.playback.hidden) return;
  const canvas = ui.skeleton;
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  canvas.width = Math.round(width * devicePixelRatio);
  canvas.height = Math.round(height * devicePixelRatio);
  const ctx = canvas.getContext('2d');
  ctx.scale(devicePixelRatio, devicePixelRatio);
  const scale = Math.min(width / pose.wh[0], height / pose.wh[1]);
  const offsetX = (width - pose.wh[0] * scale) / 2;
  const offsetY = (height - pose.wh[1] * scale) / 2;
  let lo = 0, hi = pose.timestamps.length - 1;
  const time = ui.playback.currentTime;
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (pose.timestamps[mid] <= time) lo = mid; else hi = mid - 1; }
  if (lo + 1 < pose.timestamps.length && Math.abs(pose.timestamps[lo + 1] - time) < Math.abs(pose.timestamps[lo] - time)) lo += 1;
  const points = pose.kp[lo];
  const valid = (index) => points[index]?.every((v) => v !== null && Number.isFinite(v));
  const xy = (index) => [offsetX + points[index][0] * scale, offsetY + points[index][1] * scale];
  for (const [edges, color] of [[bodyEdges, '#7cffbf'], [handEdges(91), '#ffd56a'], [handEdges(112), '#ffd56a']]) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
    for (const [a, b] of edges) {
      if (!valid(a) || !valid(b)) continue;
      ctx.beginPath(); ctx.moveTo(...xy(a)); ctx.lineTo(...xy(b)); ctx.stroke();
    }
    for (const index of new Set(edges.flat())) {
      if (!valid(index)) continue;
      ctx.beginPath(); ctx.arc(...xy(index), 2.5, 0, Math.PI * 2); ctx.fill();
    }
  }
  if (!ui.playback.paused && !ui.playback.ended) animation = requestAnimationFrame(drawSkeleton);
}

ui.showSkeleton.addEventListener('change', () => {
  if (live.running || live.starting) {
    liveSkeleton = ui.showSkeleton.checked;
    if (!liveSkeleton && stream) { ui.liveSnapshot.hidden = true; ui.camera.hidden = false; }
  } else {
    ui.skeleton.hidden = !ui.showSkeleton.checked;
    drawSkeleton();
  }
});
for (const event of ['play', 'pause', 'seeked', 'loadedmetadata', 'timeupdate']) ui.playback.addEventListener(event, drawSkeleton);
window.addEventListener('resize', drawSkeleton);
ui.queryButton.addEventListener('click', runQuery);
ui.retryButton.addEventListener('click', runQuery);

function wordCandidates(ranking) {
  return (Array.isArray(ranking) ? ranking : []).slice(0, 5)
    .filter((row) => typeof row.label === 'string' && Number.isFinite(row.distance))
    .map((row, index) => ({label: row.label, distance: row.distance, rank: index + 1}));
}

function makeWordReview(result, confirmed = true) {
  const post = result?.postprocessing;
  return {candidates: wordCandidates(result?.ranking), confirmed, expanded: false,
    ...(post && {postprocessing: {ranking: wordCandidates(post.ranking), message: post.message, method: post.method}})};
}

function renderSmoothingComparison(review) {
  const post = review.postprocessing;
  const section = document.createElement('div'); section.className = 'smoothing-comparison';
  const label = post.method === 'kalman_rts_2d' ? 'After 2D Kalman/RTS' : 'After smoothing';
  section.append(Object.assign(document.createElement('p'), {className: 'small', textContent: label}));
  if (!post.ranking.length) {
    section.append(Object.assign(document.createElement('p'), {className: 'small', textContent: post.message}));
    return section;
  }
  const list = document.createElement('ol'); list.className = 'smoothed-candidates';
  list.setAttribute('aria-label', `Top 5 · ${label}`);
  for (const candidate of post.ranking) {
    const item = document.createElement('li');
    item.append(candidate.label, Object.assign(document.createElement('span'), {
      className: 'match-score', textContent: candidate.distance.toFixed(3),
    }));
    list.append(item);
  }
  const field = document.createElement('label'); field.className = 'small intended-label';
  field.textContent = 'Word you signed';
  const input = document.createElement('input');
  input.className = 'intended-word'; input.maxLength = 100; input.autocomplete = 'off'; input.value = review.intendedWord || '';
  field.append(input);
  const outcome = document.createElement('p'); outcome.className = 'small'; outcome.setAttribute('role', 'status');
  const normalize = (word) => word.normalize('NFC').trim().replace(/\s+/g, ' ').toLocaleLowerCase('vi');
  const updateRank = () => {
    const label = normalize(input.value);
    if (!label) { outcome.textContent = 'Enter the word to compare its rank.'; return; }
    const rank = (rows) => rows.find((row) => normalize(row.label) === label)?.rank ?? 6;
    const before = rank(review.candidates), after = rank(post.ranking);
    if (before === 6 && after === 6) { outcome.textContent = 'Outside the Top 5 in both passes.'; return; }
    const describe = (value) => value === 6 ? 'outside Top 5' : `#${value}`;
    const change = after < before ? 'Improved' : after > before ? 'Dropped' : 'Same rank';
    outcome.textContent = `${change} · ${describe(before)} → ${describe(after)}`;
  };
  input.addEventListener('input', () => {
    review.intendedWord = input.value;
    sessionSet('vsl-word-reviews', JSON.stringify(wordReviews));
    updateRank();
  });
  updateRank();
  section.append(list, field, outcome);
  return section;
}

function moveWord(index, direction) {
  const target = index + direction;
  if (target < 0 || target >= words.length) return;
  wordReviews[index].expanded = false;
  for (const values of [words, wordOrigins, wordReviews]) [values[index], values[target]] = [values[target], values[index]];
  saveWords(); renderWords();
  ui.wordList.querySelectorAll('.word-chip input')[target]?.focus();
}

function renderWords(keepFocus = false) {
  const active = document.activeElement;
  const inputSelector = active?.matches('.intended-word') ? '.intended-word' : '.word-chip input';
  const focusedIndex = keepFocus ? [...ui.wordList.querySelectorAll(inputSelector)].indexOf(active) : -1;
  const selection = focusedIndex >= 0 ? [active.selectionStart, active.selectionEnd] : null;
  ui.clearWords.disabled = !words.length;
  if (!words.length) {
    ui.wordList.replaceChildren();
  } else ui.wordList.replaceChildren(...words.map((word, index) => {
    const review = wordReviews[index] || (wordReviews[index] = makeWordReview(null));
    const card = document.createElement('div'); card.className = 'queue-word';
    const chip = document.createElement('div'); chip.className = 'word-chip';
    const input = document.createElement('input'); input.value = word; input.maxLength = 100; input.size = Math.max(3, Math.min(22, word.length));
    input.setAttribute('aria-label', `Edit word ${index + 1}`);
    chip.classList.toggle('unconfirmed', !review.confirmed);
    input.addEventListener('input', () => {
      words[index] = input.value; review.confirmed = true;
      input.size = Math.max(3, Math.min(22, input.value.length));
      chip.classList.remove('unconfirmed');
      state.textContent = 'Chosen'; card.querySelector('.keep-word')?.remove();
      card.querySelectorAll('.queue-candidates button').forEach((button, candidateIndex) => {
        button.setAttribute('aria-pressed', String(review.candidates[candidateIndex].label === input.value));
      });
      saveWords();
    });
    input.addEventListener('change', () => {
      words[index] = input.value.trim();
      if (!words[index]) {
        words.splice(index, 1); wordOrigins.splice(index, 1); wordReviews.splice(index, 1);
        saveWords(); renderWords();
      } else { input.value = words[index]; saveWords(); }
    });
    const remove = document.createElement('button'); remove.type = 'button'; remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove word ${index + 1}: ${word}`);
    remove.addEventListener('click', () => { words.splice(index, 1); wordOrigins.splice(index, 1); wordReviews.splice(index, 1); saveWords(); renderWords(); });
    const details = document.createElement('details'); details.name = 'word-options'; details.open = review.expanded;
    const summary = document.createElement('summary'); summary.textContent = '⌄';
    summary.setAttribute('aria-label', `Options for word ${index + 1}: ${word}`);
    const options = document.createElement('div'); options.className = 'word-popover';
    details.append(summary, options);
    details.addEventListener('toggle', () => {
      if (!card.isConnected) return;
      review.expanded = details.open;
      if (details.open) {
        options.style.translate = '';
        options.classList.remove('opens-down');
        const {left, right, top} = options.getBoundingClientRect();
        const edge = document.documentElement.clientWidth - 8;
        options.style.translate = `${right > edge ? edge - right : Math.max(0, 8 - left)}px`;
        if (top < 8 && card.getBoundingClientRect().top < innerHeight / 2) options.classList.add('opens-down');
      }
      sessionSet('vsl-word-reviews', JSON.stringify(wordReviews));
    });
    details.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && details.open) { details.open = false; summary.focus(); }
    });
    chip.append(input, details, remove); card.append(chip);
    const actions = document.createElement('div'); actions.className = 'word-actions';
    const state = document.createElement('span'); state.className = 'small'; state.textContent = review.confirmed ? 'Chosen' : 'Option 1 by default'; actions.append(state);
    const confirmWord = (label) => {
      words[index] = label;
      review.confirmed = true;
      review.expanded = false;
      saveWords();
      renderWords();
      ui.wordList.querySelectorAll('.queue-word summary')[index]?.focus();
    };
    for (const [direction, label, icon] of [[-1, 'earlier', '←'], [1, 'later', '→']]) {
      const button = document.createElement('button'); button.type = 'button'; button.className = 'text-button'; button.textContent = icon;
      button.setAttribute('aria-label', `Move word ${index + 1} ${label}`);
      button.disabled = index + direction < 0 || index + direction >= words.length;
      button.addEventListener('click', () => moveWord(index, direction)); actions.append(button);
    }
    if (!review.confirmed) {
      const keep = document.createElement('button'); keep.type = 'button'; keep.className = 'text-button keep-word'; keep.textContent = 'Keep word';
      keep.addEventListener('click', () => confirmWord(words[index])); actions.append(keep);
    }
    options.append(actions);
    if (review.candidates.length) {
      options.append(Object.assign(document.createElement('p'), {className: 'small', textContent: 'Top 5 matches · lower is closer'}));
      const list = document.createElement('ol'); list.className = 'queue-candidates';
      for (const candidate of review.candidates) {
        const li = document.createElement('li'), button = document.createElement('button'); button.type = 'button';
        button.setAttribute('aria-label', `Use ${candidate.label} for word ${index + 1}`);
        button.setAttribute('aria-pressed', String(candidate.label === word && review.confirmed));
        const label = document.createElement('span'); label.textContent = `${candidate.rank}. ${candidate.label}`;
        const score = document.createElement('span'); score.className = 'match-score'; score.textContent = candidate.distance.toFixed(3);
        score.title = 'Match score: lower is better. Not a confidence probability.';
        button.append(label, score);
        button.addEventListener('click', () => confirmWord(candidate.label));
        li.append(button); list.append(li);
      }
      options.append(list);
      if (review.postprocessing) options.append(renderSmoothingComparison(review));
    }
    return card;
  }));
  if (focusedIndex >= 0) {
    const input = ui.wordList.querySelectorAll(inputSelector)[focusedIndex];
    if (input) { input.focus({preventScroll: true}); input.setSelectionRange(...selection); }
  }
  translationControls();
}

function updateRankingSelection() {
  const index = wordOrigins.indexOf(ui.liveRanking.dataset.job);
  for (const button of ui.liveRanking.querySelectorAll('.candidate')) {
    const added = index >= 0 && words[index] === button.dataset.word;
    button.querySelector('.candidate-use').textContent = added ? 'Added' : 'Use';
    button.setAttribute('aria-pressed', String(added));
  }
}

function saveWords(keepPause = false) {
  if (!keepPause) resetTranslationPause();
  sessionSet('vsl-words', JSON.stringify(words)); sessionSet('vsl-word-origins', JSON.stringify(wordOrigins));
  sessionSet('vsl-word-reviews', JSON.stringify(wordReviews));
  updateRankingSelection();
  translationError = ''; translationControls();
}
function addWord(word, origin = null, result = null, confirmed = true) {
  if (!word.trim()) return;
  words.push(word.trim()); wordOrigins.push(origin); wordReviews.push(makeWordReview(result, confirmed));
  saveWords(Boolean(result)); renderWords(true);
}
function translationWords() { return words.map((word) => word.trim()); }

function resetTranslationPause() {
  translationQuietSince = null;
}

function observeTranslationPause(response) {
  const now = performance.now();
  if (translationFrameAt !== null && now - translationFrameAt > 1500) resetTranslationPause();
  translationFrameAt = now;
  const quiet = ['waiting', 'manual_idle', 'pausing', 'resting'].includes(response.state) &&
    response.tracked !== false && !response.recording &&
    (response.motion == null || response.motion <= .4);
  if (!quiet || live.paused || live.action) resetTranslationPause();
  else if (translationQuietSince === null) {
    translationQuietSince = now - Math.min(1, Math.max(0, response.pause_progress || 0)) * Number(ui.livePause.value) * 1000;
  }
}

function translateAfterPause() {
  if (!live.running || live.paused || document.hidden || mode !== 'live' ||
      translationQuietSince === null || ui.translateButton.disabled ||
      JSON.stringify(translationWords()) === translationLastAttempt) return;
  if (performance.now() - translationQuietSince >= Number(ui.livePause.value) * 3000) translateQueue();
}

function translationControls() {
  const unfinished = hasUnfinishedLiveSign();
  const unreviewed = wordReviews.filter((review) => !review.confirmed).length;
  const valid = words.length > 0 && words.every((word) => word.trim());
  ui.translateButton.disabled = translating || !ready || !translationConfig.configured || !valid || live.pending.size > 0 || unfinished || busy;
  ui.translateButton.textContent = translating ? 'Translating…' : 'Translate';
  ui.translateButton.setAttribute('aria-busy', String(translating));
  ui.translationStatus.textContent = translationError || (translating ? 'Generating a draft from the submitted words. You can keep signing or editing.' :
    !translationConfig.configured ? 'Sentence generation is not configured on this server.' :
    live.pending.size ? `Waiting for ${live.pending.size} word result(s) before translation.` :
    unfinished ? 'Finish the current sign or discard it before translating.' :
    busy ? 'Wait for the current video to finish processing.' :
    !valid ? 'Add words to translate.' :
    live.running && !live.paused ? `A ${(Number(ui.livePause.value) * 3).toFixed(1)} s pause translates the captions. ${unreviewed ? 'Unchosen words use option 1.' : 'You can choose another match or edit any word.'}` :
    unreviewed ? 'Choose another match, or translate using option 1 for unchosen words.' : `Ready to draft a sentence in ${translationConfig.language || 'Vietnamese'}.`);
  ui.translationResult.hidden = !translationDraft;
  if (translationDraft) {
    ui.translatedSentence.textContent = translationDraft.sentence;
    ui.translationSource.textContent = `Source words: ${translationDraft.words.join(' · ')}`;
    ui.translationStale.textContent = JSON.stringify(translationDraft.words) === JSON.stringify(translationWords()) ? '' : 'Word queue changed. Translate again for an updated draft.';
  }
}
async function translateQueue() {
  if (ui.translateButton.disabled) return;
  for (const [index, review] of wordReviews.entries()) {
    if (!review.confirmed) {
      words[index] = review.candidates[0]?.label || words[index];
      review.confirmed = true;
      review.expanded = false;
    }
  }
  saveWords(); renderWords(true);
  translationLastAttempt = JSON.stringify(translationWords());
  const snapshot = translationWords(); translating = true; translationError = ''; translationControls();
  try {
    const result = await request('/api/translate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({words: snapshot})});
    translationDraft = {sentence: result.sentence, words: snapshot};
    sessionSet('vsl-translation', JSON.stringify(translationDraft));
  } catch (error) { translationError = `${error.message} Your word queue is unchanged by translation.`; }
  finally { translating = false; translationControls(); }
}
ui.translateButton.addEventListener('click', translateQueue);
ui.wordForm.addEventListener('submit', (event) => { event.preventDefault(); addWord(ui.customWord.value); ui.customWord.value = ''; });
ui.clearWords.addEventListener('click', () => { words = []; wordOrigins = []; wordReviews = []; translationLastAttempt = null; saveWords(); renderWords(); });
document.addEventListener('click', (event) => {
  for (const details of document.querySelectorAll('.settings-popover[open], .queue-word details[name][open]')) {
    if (!details.contains(event.target)) details.open = false;
  }
});
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  const details = event.target.closest('.settings-popover[open]');
  if (details) { details.open = false; details.querySelector('summary').focus(); }
});
ui.matchingLibrary.addEventListener('change', () => {
  recognitionLibrary = ui.matchingLibrary.value;
  sessionSet('vsl-backend', ui.matchingLibrary.value);
  refreshHealth().catch(() => {});
});
window.addEventListener('pagehide', () => { if (recorder?.state === 'recording') recorder.stop(); closeCamera(); });

async function initialize() {
  try { const saved = JSON.parse(sessionGet('vsl-words') || '[]'); if (Array.isArray(saved)) words = saved.filter((w) => typeof w === 'string'); } catch { /* Ignore invalid session data. */ }
  try { const saved = JSON.parse(sessionGet('vsl-word-origins') || '[]'); wordOrigins = words.map((_, index) => typeof saved[index] === 'string' ? saved[index] : null); } catch { wordOrigins = words.map(() => null); }
  try {
    const saved = JSON.parse(sessionGet('vsl-word-reviews') || '[]');
    wordReviews = words.map((_, index) => {
      const review = saved[index];
      return {...makeWordReview({ranking: review?.candidates, postprocessing: review?.postprocessing}, review?.confirmed !== false),
        expanded: review?.expanded === true, intendedWord: typeof review?.intendedWord === 'string' ? review.intendedWord : ''};
    });
  } catch { wordReviews = words.map(() => makeWordReview(null)); }
  try {
    const saved = JSON.parse(sessionGet('vsl-translation') || 'null');
    if (typeof saved?.sentence === 'string' && Array.isArray(saved.words) && saved.words.every((word) => typeof word === 'string')) {
      translationDraft = saved;
      translationLastAttempt = JSON.stringify(saved.words);
    }
  } catch { /* Ignore invalid saved drafts. */ }
  try {
    const roomWords = JSON.parse(sessionGet('vsl-room-words') || '{}');
    for (const word of Object.values(roomWords)) {
      if (typeof word !== 'string' || !word.trim()) continue;
      words.push(word); wordOrigins.push(null); wordReviews.push(makeWordReview(null));
    }
    if (Object.keys(roomWords).length) { saveWords(); sessionSet('vsl-room-words', null); }
  } catch { /* Ignore invalid saved capture-room words. */ }
  renderWords();
  try {
    const health = await request('/api/health');
    translationConfig = health.translation || {configured: false};
    const available = health.available_backends || ['native'];
    for (const option of ui.matchingLibrary.options) option.disabled = !available.includes(option.value);
    const preferred = sessionGet('vsl-backend') || health.backend || 'native';
    ui.matchingLibrary.value = available.includes(preferred) ? preferred : available[0];
    live.targetFps = Math.max(1, Math.min(30, Number(health.live?.target_fps) || 12.5));
    const pending = sessionGet('vsl-query');
    const savedReview = sessionGet('vsl-review');
    const linkedMode = new URLSearchParams(location.search).get('mode');
    const savedMode = pending ? sessionGet('vsl-job-kind') : linkedMode || sessionGet('vsl-mode');
    setMode(savedMode === 'enrollment' ? 'enrollment' : 'live');
    renderHealth(health);
    ui.wordLabel.value = sessionGet('vsl-label') || '';
    await fetchLibrary();
    ready = health.status === 'ready';
    if (pending && /^[0-9a-f]{32}$/.test(pending)) { activeJob = pending; sessionSet('vsl-query', pending); await runQuery(); }
    else if (savedReview && /^[0-9a-f]{32}$/.test(savedReview)) {
      try {
        const job = await request(`/api/enrollments/${savedReview}`);
        if (job.kind === 'enrollment' && job.status === 'complete') { renderReview(job); await loadPose(job); }
      } catch { sessionSet('vsl-review', null); }
    }
  } catch {
    ui.connection.textContent = 'Server unavailable';
    showError('Cannot reach the processing server. Check that it is running, then reload this page.');
  }
  controls();
}
initialize();
