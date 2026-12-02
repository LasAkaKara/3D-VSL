'use strict';
// Add a word with three cameras: this computer's camera is the front view, two phones stream the left and right
// views over WebRTC, and this page records all three at once. The take then goes through the capture-room 3D
// reconstruction (a "local" room: this page uploads every view) and publishes to the reconstructed 3D library.
window.threeCamera = (() => {
  const byId = (id) => document.getElementById(id);
  const SIDES = ['left', 'right'];
  const toggle = byId('threeCameras');
  const reviewVideos = {preview: 'threePreview', front: 'threeFront', left: 'threeLeft', right: 'threeRight'};
  let recording = null;  // {left: {recorder, chunks}, right: …} while the front recorder runs
  let sideClips = {};    // finished side recordings that belong to the current front clip
  let room = null, status = null, reviewUrls = [];
  const sides = {};

  const clipUrls = {};  // object URLs of the recorded side clips, shown while the front recording plays back
  for (const side of SIDES) {
    sides[side] = phoneLink.pairing((field, text) => { byId(side + field[0].toUpperCase() + field.slice(1)).textContent = text; }, controls);
  }

  /** Each side cell shows its recorded clip while the front recording is on screen, otherwise the live phone. */
  function showSides() {
    const playback = Boolean(clip) && !stream && !ui.playback.hidden;
    for (const side of SIDES) {
      const video = byId(`${side}Video`), recorded = playback && clipUrls[side];
      if (recorded) {
        if (video.srcObject) video.srcObject = null;
        if (video.getAttribute('src') !== recorded) { video.src = recorded; video.currentTime = ui.playback.currentTime; }
      } else {
        if (video.getAttribute('src')) { video.removeAttribute('src'); video.load(); }
        const track = sides[side].track;
        if (video.srcObject?.getVideoTracks()[0] !== track) video.srcObject = track ? new MediaStream([track]) : null;
      }
    }
  }

  function setSideClips(clips) {
    sideClips = clips;
    for (const side of SIDES) {
      if (clipUrls[side]) URL.revokeObjectURL(clipUrls[side]);
      clipUrls[side] = clips[side]?.size ? URL.createObjectURL(clips[side]) : null;
    }
  }

  // Keep the phone clips in step with the front recording's player.
  const follow = (action) => () => SIDES.forEach((side) => {
    const video = byId(`${side}Video`);
    if (!video.getAttribute('src')) return;
    if (Math.abs(video.currentTime - ui.playback.currentTime) > .1) video.currentTime = ui.playback.currentTime;
    video.playbackRate = ui.playback.playbackRate;
    if (action === 'play') video.play().catch(() => {});
    if (action === 'pause') video.pause();
  });
  ui.playback.addEventListener('play', follow('play'));
  ui.playback.addEventListener('pause', follow('pause'));
  ui.playback.addEventListener('seeked', follow());
  ui.playback.addEventListener('ratechange', follow());
  phoneLink.invite(byId('threeInvite'));

  const active = () => mode === 'enrollment' && toggle.checked;
  const connected = () => SIDES.every((side) => sides[side].track?.readyState === 'live');

  async function call(path = '', data, body) {
    const headers = room ? {'X-Capture-Token': room.token} : {};
    if (data !== undefined) headers['Content-Type'] = 'application/json';
    if (body) headers['Content-Type'] = body.type || 'video/webm';
    const response = await fetch(room ? `/api/capture-rooms/${room.room_id}${path}` : '/api/capture-rooms?local=1', {
      method: data !== undefined || body || !room ? 'POST' : 'GET', headers,
      body: body || (data === undefined ? undefined : JSON.stringify(data)),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      if (/expired|no longer paired/.test(problem.error || '')) room = null;  // the next attempt opens a fresh room
      throw new Error(problem.error || 'The 3-camera request failed.');
    }
    return path.startsWith('/enrollment/assets/') ? response.blob() : response.json();
  }

  function clearReview() {
    for (const id of Object.values(reviewVideos)) { const video = byId(id); video.pause(); video.removeAttribute('src'); video.load(); }
    reviewUrls.splice(0).forEach((url) => URL.revokeObjectURL(url));
    byId('threeApprove').checked = byId('threeReplace').checked = false;
    byId('threeMessage').textContent = '';
    status = null;
  }

  function existing() {
    const job = status?.enrollment;
    const key = (label) => label.normalize('NFC').toLocaleLowerCase();
    return job && status.projected_gallery?.templates.find((row) => key(row.label) === key(job.label));
  }

  function renderReview() {
    const job = status.enrollment;
    byId('threeLabel').textContent = job.label;
    byId('threeStats').textContent = `${job.frames} retrieval frames · ${job.duration.toFixed(1)} s · 164 prepared views`;
    byId('threeWarnings').replaceChildren(...job.warnings.map((text) => Object.assign(document.createElement('li'), {textContent: text})));
    byId('threeReplaceField').hidden = !existing() || job.state === 'published';
    sync();
  }

  async function loadReview() {
    const loaded = await Promise.all(Object.entries(reviewVideos).map(async ([name, id]) => {
      const url = URL.createObjectURL(await call(`/enrollment/assets/${name}.mp4`));
      reviewUrls.push(url);
      byId(id).src = url;
    }));
    return loaded.length;
  }

  function startRecorder(stream) {
    const mimeType = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((type) => MediaRecorder.isTypeSupported(type));
    const entry = {chunks: [], recorder: new MediaRecorder(stream, {mimeType, videoBitsPerSecond: 4_000_000})};
    entry.done = new Promise((resolve) => {
      entry.recorder.addEventListener('dataavailable', ({data}) => { if (data.size) entry.chunks.push(data); });
      entry.recorder.addEventListener('stop', () => resolve(new Blob(entry.chunks, {type: entry.recorder.mimeType || mimeType})), {once: true});
      entry.recorder.addEventListener('error', () => resolve(null), {once: true});
    });
    entry.recorder.start(250);
    return entry;
  }

  function sync() {
    byId('threeSwitch').hidden = mode !== 'enrollment';
    toggle.disabled = busy || publishing || Boolean(recorder) || recordCountdown !== null;
    const on = active(), panelHidden = byId('threePanel').hidden;
    byId('threePanel').hidden = !on;
    byId('captureStage').classList.toggle('three-up', on);
    document.querySelectorAll('.side-shell').forEach((shell) => { shell.hidden = !on; });
    if (mode === 'enrollment') ui.matchingLibrary.value = on ? 'projected' : 'native';  // where this word will be saved
    if (panelHidden !== !on) phoneLink.refreshInvites();
    if (!on) return;
    showSides();
    if (!recorder && !connected()) ui.recordButton.disabled = true;
    const complete = SIDES.every((side) => sideClips[side]?.size);
    if (!activeJob) ui.queryButton.disabled ||= !complete;
    ui.queryButton.textContent = busy ? 'Processing 3D sign…' : 'Process 3-camera take ↗';
    const job = status?.enrollment;
    const reviewing = job && ['review', 'published'].includes(job.state);
    byId('threePublish').disabled = publishing || !reviewing || job.state === 'published' || !reviewUrls.length ||
      !byId('threeApprove').checked || (Boolean(existing()) && !byId('threeReplace').checked);
    byId('threePublish').textContent = job?.state === 'published' ? 'Published to 3D library' : existing() ? 'Replace saved 3D template' : 'Publish to 3D library';
  }

  toggle.addEventListener('change', () => {
    setSideClips({});
    SIDES.forEach((side) => (toggle.checked ? sides[side].start() : sides[side].close()));
    cameraMessage(toggle.checked ? 'Enter each phone code on its phone. Hold still for 1 second at the start and end of the sign; both seconds are trimmed.' : '');
    controls();
  });
  byId('threeApprove').addEventListener('change', controls);
  byId('threeReplace').addEventListener('change', controls);
  byId('threePublish').addEventListener('click', async () => {
    const job = status?.enrollment;
    if (!job || byId('threePublish').disabled) return;
    publishing = true; controls();
    try {
      status = await call('/publish', {approved: true, expected_version: status.projected_gallery.version, replace_id: existing()?.id || null});
      recognitionLibrary = 'projected';
      sessionSet('vsl-backend', 'projected');
      byId('threeMessage').textContent = `${job.label} is published. Recognize uses the reconstructed 3D library to include it.`;
      renderReview();
      await refreshHealth().catch(() => {});
    } catch (error) {
      byId('threeMessage').textContent = error.message;
      byId('threeApprove').checked = byId('threeReplace').checked = false;
    } finally { publishing = false; controls(); }
  });

  return {
    get active() { return active(); },
    sync,
    /** The front recorder just started: record both phones from the same moment. */
    record() {
      if (!active()) return;
      setSideClips({});
      recording = {};
      try {
        for (const side of SIDES) recording[side] = startRecorder(new MediaStream([sides[side].track]));
      } catch {  // the front recording keeps going; processing stays disabled without both phone clips
        Object.values(recording).forEach((entry) => entry.recorder.stop());
        recording = null;
        cameraMessage('Could not record the phone streams. Check both phones and record again.');
      }
    },
    /** The front recorder stopped: finish both phone recordings. */
    async stop() {
      const current = recording;
      recording = null;
      if (!current) return;
      SIDES.forEach((side) => { if (current[side].recorder.state !== 'inactive') current[side].recorder.stop(); });
      const clips = await Promise.all(SIDES.map((side) => current[side].done));
      setSideClips(Object.fromEntries(SIDES.map((side, index) => [side, clips[index]])));
      cameraMessage(clips.every((clip) => clip?.size) ? 'Three videos recorded. Processing trims the first and last second of each.'
        : 'A phone recording failed. Check both phones and record again.');
      controls();
    },
    /** A different front clip (an upload) no longer matches the phone recordings. */
    discard() { setSideClips({}); },
    /** Upload the three views, reconstruct the 3D sign, then show it for review. */
    async process() {
      if (busy || !clip || !SIDES.every((side) => sideClips[side]?.size)) return;
      busy = true;
      clearReview();
      controls();
      showResultView('matchStates');
      panel('processing');
      ui.progress.removeAttribute('value');
      ui.progressMessage.textContent = 'Uploading three videos…';
      ui.progressDetail.textContent = 'All three recordings are saved on the server before 3D processing.';
      const started = performance.now();
      elapsedTimer = setInterval(() => { ui.elapsed.textContent = `${Math.floor((performance.now() - started) / 1000)}s`; }, 1000);
      try {
        const label = ui.wordLabel.value;
        room ??= await call();
        const {take} = await call('/start', {word: label, signer: ''});
        for (const [view, blob] of [['front', clip], ['left', sideClips.left], ['right', sideClips.right]]) {
          ui.progressMessage.textContent = `Uploading the ${view} video…`;
          await call(`/upload?${new URLSearchParams({take: take.id, view})}`, undefined, blob);
        }
        status = await call('/enroll', {label});
        for (;;) {
          const job = status.enrollment;
          ui.progressMessage.textContent = job.message;
          if (job.stage === 'extracting' && job.total) {
            ui.progress.max = job.total;
            ui.progress.value = job.completed;
            ui.progressDetail.textContent = `${job.completed} of ${job.total} video frames`;
          } else {
            ui.progress.removeAttribute('value');
            ui.progressDetail.textContent = 'Three-view 3D reconstruction usually takes a few minutes.';
          }
          if (job.state === 'failed') throw new Error(job.message);
          if (job.state === 'review') break;
          await new Promise((resolve) => setTimeout(resolve, 1000));
          status = await call();
        }
        await loadReview();
        renderReview();
        panel('threeReview');
      } catch (error) {
        showError(error.message);
      } finally {
        busy = false;
        clearInterval(elapsedTimer);
        controls();
      }
    },
  };
})();
