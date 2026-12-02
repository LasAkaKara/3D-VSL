'use strict';

const liveDelay = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
const liveCapture = document.createElement('canvas');

function rememberLiveJobs() {
  sessionSet('vsl-live-jobs', JSON.stringify([...live.pending.keys()]));
  sessionSet('vsl-live-seen', JSON.stringify([...live.seen].slice(-500)));
}

function liveQueued(id) {
  if (!id || live.seen.has(id) || live.pending.has(id)) return;
  live.pending.set(id, performance.now());
  rememberLiveJobs();
  translationControls();
  pollLiveJobs();
}

function selectRecognitionWord(id, label) {
  const index = wordOrigins.indexOf(id);
  if (index >= 0) {
    words[index] = label; wordReviews[index].confirmed = true; saveWords(); renderWords();
  }
  selectComparisonWord(id, label);
  // A deleted word stays deleted; late clicks must not reinsert it.
}

function acceptRecognition(job) {
  const {id, result} = job;
  const rejected = result.match_accepted === false;
  if (!live.seen.has(id)) {
    if (!rejected) addWord(result.ranking[0].label, id, result, false);
    live.seen.add(id);
    rememberLiveJobs();
  }
  setComparisonCapture(id, result, job.postprocessed_pose_url);
  ui.noMatch.hidden = !rejected;
  if (rejected) {
    ui.liveRanking.replaceChildren();
    ui.liveResultIntro.textContent = '';
    return;
  }
  const segment = result.live_segment;
  const boundary = !segment ? 'Uploaded video' : segment.boundary === 'manual_start_stop' ? 'Manual start/stop' :
    segment.pause_kind === 'lowered_hands' ? 'Lowered-hands rest' : segment.boundary === 'pause' ? 'Pause boundary' : 'Manual finish';
  ui.liveResultIntro.textContent = `${boundary} · ${result.duration.toFixed(2)}s · ${result.backend === 'projected' ? '3D reference library' : '2D library'} · ${result.frames} analyzed frames · ${result.timing.matching.toFixed(2)}s matching. Choose an alternative to correct its word. ${(result.quality?.warnings || []).join(' ')}`;
  if (result.quality?.hub_correction_applied === false) {
    ui.liveResultIntro.append(' Scores use unadjusted 3D distances for this capture.');
  }
  if (result.postprocessing) {
    const link = document.createElement('a'); link.href = '#sequenceHeading';
    link.textContent = result.postprocessing.method === 'kalman_rts_2d'
      ? 'Compare with 2D Kalman/RTS in Your word sequence' : 'Compare with smoothing in Your word sequence';
    ui.liveResultIntro.append(' ', link, '.');
  }
  ui.liveRanking.dataset.job = id;
  ui.liveRanking.replaceChildren(...result.ranking.map((row) => {
    const li = document.createElement('li'), button = document.createElement('button');
    button.type = 'button'; button.className = 'candidate';
    button.dataset.word = row.label;
    button.setAttribute('aria-label', `Use ${row.label} for the latest sign`);
    const rank = Object.assign(document.createElement('span'), {className: 'candidate-rank', textContent: String(row.rank)});
    const word = Object.assign(document.createElement('span'), {className: 'candidate-word', textContent: row.label});
    const distance = Object.assign(document.createElement('span'), {className: 'candidate-distance', textContent: row.distance.toFixed(3)});
    const use = Object.assign(document.createElement('span'), {className: 'candidate-use'});
    use.setAttribute('aria-hidden', 'true');
    button.append(rank, word, distance, use); button.addEventListener('click', () => selectRecognitionWord(id, row.label));
    li.append(button); return li;
  }));
  updateRankingSelection();
}

async function pollLiveJobs() {
  if (live.polling) return;
  live.polling = true;
  try {
    if (live.pending.size && mode === 'live' && !busy) panel('livePanel');
    while (live.pending.size) {
      ui.liveQueue.textContent = `${live.pending.size} completed sign(s) waiting for results.`;
      for (const [id, submitted] of [...live.pending]) {
        try {
          const job = await request(`/api/queries/${id}`);
          if (job.status === 'complete') {
            acceptRecognition(job);
            if (mode === 'live' && !busy) panel('livePanel');
            ui.liveQueue.textContent = job.result.match_accepted === false ? '' :
              submitted === null ? 'Candidate added after reconnect. Original browser latency is unavailable.' :
              `Candidate added. Segment's final captured frame to result: ${(performance.now() / 1000 - job.result.live_segment.capture_end).toFixed(2)}s.`;
            live.pending.delete(id); rememberLiveJobs();
          } else if (job.status === 'failed') {
            if (mode === 'live' && !busy) {
              setComparisonCapture(id, null);
              ui.noMatch.hidden = true;
              ui.liveResultIntro.textContent = '';
              ui.liveRanking.replaceChildren();
              ui.liveQueue.textContent = job.message;
              panel('livePanel');
            }
            live.pending.delete(id); rememberLiveJobs();
          }
        } catch (error) {
          ui.liveQueue.textContent = error.status === 404 ? 'A saved live query expired. Sign the word again.' : 'Query connection interrupted. Reconnecting; captured words remain available.';
          if (error.status === 404) { live.pending.delete(id); rememberLiveJobs(); }
        }
      }
      if (live.pending.size) await liveDelay(700);
    }
  } finally { live.polling = false; translationControls(); }
}

function drawAnalyzedFrame(response) {
  if (!liveSkeleton) return;
  const canvas = ui.liveSnapshot;
  canvas.width = liveCapture.width; canvas.height = liveCapture.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(liveCapture, 0, 0);
  const points = response.kp;
  for (const [index, person] of (response.signer?.people || []).entries()) {
    const [x, y, right, bottom] = person.box;
    ctx.strokeStyle = person.selected ? '#7cffbf' : '#fff';
    ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = Math.max(2, canvas.width / 400);
    ctx.setLineDash(person.selected ? [] : [8, 6]);
    ctx.strokeRect(x, y, right - x, bottom - y);
    ctx.font = `${Math.max(16, canvas.width / 40)}px sans-serif`;
    ctx.fillText(`Person ${index + 1}${person.selected ? ' · signer' : ''}`, x + 4, Math.max(20, y + 20));
  }
  ctx.setLineDash([]);
  const valid = (index) => points[index]?.every((value) => value !== null && Number.isFinite(value));
  for (const [edges, color] of [[bodyEdges, '#7cffbf'], [handEdges(91), '#ffd56a'], [handEdges(112), '#ffd56a']]) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = Math.max(2, canvas.width / 400);
    for (const [a, b] of edges) {
      if (!valid(a) || !valid(b)) continue;
      ctx.beginPath(); ctx.moveTo(...points[a]); ctx.lineTo(...points[b]); ctx.stroke();
    }
    for (const index of new Set(edges.flat())) {
      if (!valid(index)) continue;
      ctx.beginPath(); ctx.arc(...points[index], Math.max(2, canvas.width / 250), 0, Math.PI * 2); ctx.fill();
    }
  }
  canvas.hidden = false;
  ui.camera.hidden = true;
}

function applyLiveResponse(response) {
  const labels = {manual_idle: 'Ready for Start sign', recording: 'Recording sign', waiting: 'Ready for a sign', signing: 'Sign in progress', pausing: 'Pause detected', resting: 'Hands lowered · pause detected',
    tracking_lost: 'Tracking needs attention', waiting_for_query_slot: 'Waiting for query capacity', paused: 'Live recognition paused'};
  ui.liveState.textContent = labels[response.state] || 'Live camera';
  ui.liveMessage.textContent = response.recording ? `${response.message} ${(response.segment_duration || 0).toFixed(1)}s · ${response.segment_frames || 0} frames.` : response.message;
  ui.livePauseProgress.value = response.pause_progress || 0;
  live.segmentFrames = response.segment_frames ?? live.segmentFrames;
  live.segmentDuration = response.segment_duration ?? live.segmentDuration;
  live.recording = response.recording ?? live.recording;
  live.holding = response.holding ?? response.state === 'waiting_for_query_slot';
  live.paused = response.paused ?? live.paused;
  observeTranslationPause(response);
  if (response.job_id) { liveQueued(response.job_id); live.segmentFrames = 0; live.segmentDuration = 0; live.holding = false; }
  if (response.signer) renderSigners(response.signer, response.wh);
  if (live.paused) {
    ui.liveSnapshot.hidden = true; ui.camera.hidden = false;
    ui.liveSignerControls.hidden = true;
    ui.clipName.textContent = 'Camera preview · recognition paused';
    ui.liveMetrics.textContent = 'Recognition paused · no camera frames sent for processing.';
  } else if (live.running) ui.clipName.textContent = 'Live camera · analyzing current frames';
  controls();
  translateAfterPause();
  if (live.action === 'start_sign') {
    ui.liveState.textContent = 'Preparing capture';
    ui.liveMessage.textContent = 'Camera tracking continues. Capture starts after the start buffer.';
  }
}

function renderSigners(signer, wh) {
  ui.liveSignerControls.hidden = !live.running;
  ui.liveSignerStatus.textContent = signer.lost ? 'Signer lost. Return to your position or choose a person.' :
    signer.locked ? 'Signer locked. Background people are ignored.' : 'Looking for a person. Stand where your head, shoulders and hands are visible.';
  const people = signer.people || [];
  // Keep buttons stable while updating their boxes, preserving keyboard focus.
  while (ui.liveSigners.children.length > people.length) ui.liveSigners.lastElementChild.remove();
  for (const [index, person] of people.entries()) {
    let button = ui.liveSigners.children[index];
    if (!button) {
      button = document.createElement('button'); button.type = 'button'; button.className = 'button secondary';
      button.addEventListener('click', () => {
        if (!live.running || live.action) return;
        live.action = {action: 'select_signer', box: JSON.parse(button.dataset.box)};
        ui.liveMessage.textContent = 'Selecting signer after the current frame…'; controls();
      });
      ui.liveSigners.append(button);
    }
    button.textContent = `Person ${index + 1}${person.selected ? ' · signer' : ''}`;
    button.setAttribute('aria-pressed', String(person.selected));
    button.disabled = Boolean(live.action);
    if (wh) button.dataset.box = JSON.stringify(person.box.map((value, i) => Math.max(0, Math.min(1, value / wh[i % 2]))));
  }
}

async function liveFrameRequest(id, timestamp, blob) {
  const controller = new AbortController(); live.controller = controller;
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`/api/live/${id}/frames?${new URLSearchParams({t: timestamp.toFixed(6)})}`, {
      method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob, signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok) { const error = new Error(data.error || 'Live frame failed.'); error.status = response.status; throw error; }
    return data;
  } finally { clearTimeout(timeout); if (live.controller === controller) live.controller = null; }
}

function createLiveSession() {
  return request('/api/live', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({pause_seconds: Number(ui.livePause.value), auto_split: ui.liveAuto.checked, manual_capture: !ui.liveAuto.checked, backend: ui.matchingLibrary.value, pause_tolerance: ui.liveTolerance.value})});
}

const expiredLiveSession = (error) => error.status === 404 || (error.status === 422 && /expired|stopped/.test(error.message));

function startAutoBuffer() {
  live.autoReadyAt = ui.liveAuto.checked ? performance.now() + 3000 : null;
  resetTranslationPause();
  translationFrameAt = null;
  if (live.autoReadyAt !== null) {
    live.display = null;
    ui.liveSnapshot.hidden = true;
    ui.camera.hidden = false;
    ui.liveMetrics.textContent = '';
  }
}

async function liveLoop(epoch) {
  let nextCapture = performance.now();
  while (live.running && live.epoch === epoch) {
    const cycle = performance.now();
    try {
      if (live.action && (live.action !== 'start_sign' || performance.now() >= live.startReadyAt)) {
        const action = live.action;
        let response;
        try {
          if (!live.id) throw Object.assign(new Error('Session expired'), {status: 404});
          response = await request(`/api/live/${live.id}/control`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(typeof action === 'string' ? {action} : action)});
        } catch (error) {
          if (action !== 'resume' || !expiredLiveSession(error)) throw error;
          const session = await createLiveSession();
          if (live.epoch !== epoch || !live.running) { request(`/api/live/${session.id}`, {method: 'DELETE'}).catch(() => {}); break; }
          live.id = session.id;
          response = {state: ui.liveAuto.checked ? 'waiting' : 'manual_idle', paused: false, recording: false, segment_frames: 0, segment_duration: 0, message: 'Live resumed with a fresh session. Capture a new sign.'};
        }
        if (live.epoch !== epoch) break;
        live.action = null;
        live.startReadyAt = null;
        live.pausePingAt = performance.now();
        if (action === 'resume') startAutoBuffer();
        else if (response.paused) live.autoReadyAt = null;
        applyLiveResponse(response);
        continue;
      }
      if (live.paused) {
        if (live.id && performance.now() - live.pausePingAt >= 20000) {
          try {
            const response = await request(`/api/live/${live.id}/control`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: 'pause'})});
            if (live.epoch !== epoch || !live.running) break;
            applyLiveResponse(response);
          } catch (error) {
            if (live.epoch !== epoch || !live.running) break;
            if (expiredLiveSession(error)) live.id = null;
            ui.liveMessage.textContent = 'Recognition stays paused. Resume live to reconnect.';
          }
          live.pausePingAt = performance.now();
        }
        nextCapture = performance.now();
        await liveDelay(80); continue;
      }
      if (live.autoReadyAt !== null) {
        const remaining = live.autoReadyAt - performance.now();
        if (remaining > 0) {
          ui.liveState.textContent = `Starting in ${Math.ceil(remaining / 1000)} s`;
          ui.liveMessage.textContent = 'Get ready. Sign capture starts after the 3-second buffer.';
          controls();
          nextCapture = performance.now();
          await liveDelay(Math.min(80, remaining));
          continue;
        }
        live.autoReadyAt = null;
        ui.liveState.textContent = 'Finding landmarks';
        ui.liveMessage.textContent = 'Hold still briefly, then sign one word.';
        controls();
      }
      if (ui.camera.readyState < 2) { await liveDelay(80); continue; }
      const ratio = Math.min(1, 1280 / Math.max(ui.camera.videoWidth, ui.camera.videoHeight));
      const width = Math.round(ui.camera.videoWidth * ratio), height = Math.round(ui.camera.videoHeight * ratio);
      if (liveCapture.width !== width || liveCapture.height !== height) {
        liveCapture.width = width; liveCapture.height = height;
      }
      const phoneFrame = phoneLink.frameTime();
      if (phoneFrame && phoneFrame.frame === live.lastPhoneFrame) { await liveDelay(5); continue; }  // never resend a frame
      live.lastPhoneFrame = phoneFrame?.frame;
      // phone frames use their presentation time; keep the series strictly increasing
      const timestamp = Math.max(phoneFrame ? phoneFrame.seconds : performance.now() / 1000, (live.lastTimestamp ?? 0) + 1e-3);
      live.lastTimestamp = timestamp;
      liveCapture.getContext('2d').drawImage(ui.camera, 0, 0, liveCapture.width, liveCapture.height);
      let blob = await new Promise((resolve) => liveCapture.toBlob(resolve, 'image/jpeg', .85));
      if (blob?.size > 524288) blob = await new Promise((resolve) => liveCapture.toBlob(resolve, 'image/jpeg', .6));
      if (!blob || blob.size > 524288) throw new Error('Camera frame is too large. Try a lower camera resolution.');
      if (live.epoch !== epoch || !live.running) break;
      const response = await liveFrameRequest(live.id, timestamp, blob);
      if (live.epoch !== epoch || !live.running) break;
      applyLiveResponse(response);
      if (response.kp) {
        drawAnalyzedFrame(response);
        live.frames += 1;
        live.timestamps.push(timestamp); live.timestamps = live.timestamps.slice(-12);
        const fps = live.timestamps.length < 2 ? 0 : (live.timestamps.length - 1) / (timestamp - live.timestamps[0]);
        live.display = {timestamp, inference: response.inference_seconds, fps};
        updateLiveMetrics();
      }
      // One acknowledged frame at a time; never queue older camera frames.
      // Detection frames cost more than reuse frames. Carry at most one missed
      // interval so cheap frames can use that time, always capturing a new image.
      nextCapture = Math.max(nextCapture + 1000 / live.targetFps, cycle);
      await liveDelay(Math.max(0, nextCapture - performance.now()));
    } catch (error) {
      if (live.epoch !== epoch || !live.running) break;
      if (error.status === 429) {
        ui.liveMessage.textContent = 'Server busy. Waiting briefly, then sending the newest camera frame.';
        await liveDelay(180);
        nextCapture = performance.now();
      } else if (live.action && error.status === 422) {
        live.action = null;
        live.startReadyAt = null;
        ui.liveMessage.textContent = error.message; controls();
      } else if (live.paused) {
        live.action = null; live.startReadyAt = null;
        ui.liveMessage.textContent = `${error.message} Recognition stays paused; try Resume live again.`; controls();
        await liveDelay(180);
      } else {
        await stopLive();
        ui.liveState.textContent = 'Live capture stopped'; ui.liveMessage.textContent = `${error.message} Start live again, or use upload.`;
      }
    }
  }
}

async function stopLive() {
  resetTranslationPause();
  translationFrameAt = null;
  const id = live.id;
  live.epoch += 1; live.running = false; live.starting = false; live.id = null;
  live.action = null; live.segmentFrames = 0; live.segmentDuration = 0; live.holding = false; live.recording = false;
  live.startReadyAt = live.autoReadyAt = null;
  live.paused = false; live.pausePingAt = 0;
  live.display = null;
  ui.liveSignerControls.hidden = true; ui.liveSigners.replaceChildren();
  live.controller?.abort();
  closeCamera();
  ui.clipName.textContent = clip ? selectedClipName : 'Live camera stopped';
  ui.placeholder.hidden = Boolean(clip); ui.playback.hidden = !clip;
  ui.liveState.textContent = 'Camera is off'; ui.liveMessage.textContent = 'Completed sign queries can still finish. Start live to sign again.';
  ui.livePauseProgress.value = 0;
  ui.liveMetrics.textContent = '';
  controls();
  if (id) await request(`/api/live/${id}`, {method: 'DELETE'}).catch(() => {});
}

ui.liveStart.addEventListener('click', async () => {
  if (live.running || live.starting || busy || !ready) return;
  cameraMessage('');
  if (!navigator.mediaDevices?.getUserMedia) { cameraMessage('Camera needs a supported browser on HTTPS or localhost.'); return; }
  const pause = Number(ui.livePause.value);
  if (!Number.isFinite(pause) || pause < .6 || pause > 2.5) { ui.liveMessage.textContent = 'Choose a pause interval from 0.6 to 2.5 seconds.'; return; }
  live.starting = true; const epoch = ++live.epoch; controls();
  try {
    const captured = await phoneLink.acquire({ideal: Math.max(25, live.targetFps), max: 30});
    if (live.epoch !== epoch) { captured.getTracks().forEach((track) => track.stop()); return; }
    stream = captured;
    ui.playback.pause(); ui.playback.hidden = true; clearPose();
    ui.placeholder.hidden = true; ui.camera.hidden = false; ui.camera.srcObject = stream;
    ui.clipName.textContent = 'Live camera · analyzing current frames';
    await ui.camera.play();
    const problem = await phoneLink.check();
    if (problem) throw new Error(problem);
    if (live.epoch !== epoch) return;
    const session = await createLiveSession();
    if (live.epoch !== epoch) { request(`/api/live/${session.id}`, {method: 'DELETE'}).catch(() => {}); return; }
    live.id = session.id; live.running = true; live.starting = false; live.frames = 0; live.lastTimestamp = live.lastPhoneFrame = undefined; live.timestamps = []; live.display = null; live.recording = false; live.paused = false;
    startAutoBuffer();
    ui.liveSnapshot.hidden = true; ui.liveState.textContent = 'Finding landmarks';
    ui.liveMessage.textContent = 'Hold still briefly, then sign one word.';
    stream.getVideoTracks()[0].addEventListener('ended', () => { if (live.running) stopLive(); }, {once: true});
    controls(); liveLoop(epoch);
  } catch (error) {
    if (live.epoch !== epoch) return;
    await stopLive();
    ui.liveMessage.textContent = error.name === 'NotAllowedError' ? 'Camera permission was denied. Allow access or use video upload.' : error.message;
    if (clip) cameraMessage(ui.liveMessage.textContent);
  }
});
ui.liveStop.addEventListener('click', stopLive);
ui.livePauseToggle.addEventListener('click', () => {
  if (!live.running || live.action) return;
  live.action = live.paused ? 'resume' : 'pause';
  ui.liveMessage.textContent = live.paused ? 'Resuming live recognition…' : 'Pausing after the current frame. Unfinished sign will be discarded.';
  controls();
});
ui.liveFinish.addEventListener('click', () => { live.action = 'finish'; ui.liveMessage.textContent = 'Finishing after the current frame…'; controls(); });
ui.liveSignStart.addEventListener('click', () => { live.startReadyAt = performance.now() + MANUAL_START_DELAY_MS; live.action = 'start_sign'; ui.liveState.textContent = 'Preparing capture'; ui.liveMessage.textContent = 'Starting sign capture shortly…'; controls(); });
ui.liveSignStop.addEventListener('click', () => { live.action = 'stop_sign'; ui.liveMessage.textContent = 'Trimming the final second and matching…'; controls(); });
ui.liveAuto.addEventListener('change', controls);
ui.liveDiscard.addEventListener('click', () => { live.action = 'discard'; ui.liveMessage.textContent = 'Discarding after the current frame…'; controls(); });
window.addEventListener('pagehide', () => {
  const id = live.id; live.epoch += 1; live.running = false; live.controller?.abort();
  if (id) fetch(`/api/live/${id}`, {method: 'DELETE', keepalive: true}).catch(() => {});
});
document.addEventListener('visibilitychange', () => { if (document.hidden && (live.running || live.starting)) stopLive(); });

try {
  const seen = JSON.parse(sessionGet('vsl-live-seen') || '[]');
  live.seen = new Set(Array.isArray(seen) ? seen.filter((id) => typeof id === 'string').slice(-500) : []);
  const pending = JSON.parse(sessionGet('vsl-live-jobs') || '[]');
  if (Array.isArray(pending)) for (const id of pending.slice(0, 32)) if (/^[0-9a-f]{32}$/.test(id) && !live.seen.has(id)) live.pending.set(id, null);
  pollLiveJobs();
} catch { /* Live query recovery is optional if storage is unavailable. */ }

function updateLiveMetrics() {
  if (!live.display || live.paused) return;
  const {timestamp, inference, fps} = live.display;
  const age = performance.now() - timestamp * 1000;
  ui.liveMetrics.textContent = `Last analyzed frame · ${age.toFixed(0)}ms old · ${(inference * 1000).toFixed(0)}ms extraction · ${fps ? fps.toFixed(1) : '…'} processed fps${fps && fps < 5 ? '. Low rate: sign slowly or use video upload for more complete motion.' : ''}`;
}
setInterval(() => { if (live.display && mode === 'live') updateLiveMetrics(); }, 250);
