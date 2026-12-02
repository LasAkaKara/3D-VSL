'use strict';

const comparison = {id: null, result: null, query: null, postprocessed: null, postprocessedPoseUrl: null,
  reference: null, generation: 0, animation: null};

function clearComparison() {
  comparison.generation += 1;
  cancelAnimationFrame(comparison.animation);
  ui.captureVideo.pause(); ui.captureVideo.removeAttribute('src'); ui.captureVideo.load();
  comparison.query = comparison.postprocessed = comparison.reference = null;
  ui.postprocessedCapture.hidden = true;
  for (const canvas of [ui.captureOverlay, ui.postprocessedCanvas, ui.referenceCanvas]) canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

function setComparisonCapture(id, result, postprocessedPoseUrl = null) {
  if (comparison.id === id) return;
  const wasOpen = ui.liveDiagnostics.open;
  clearComparison(); comparison.id = id; comparison.result = result;
  comparison.postprocessedPoseUrl = postprocessedPoseUrl;
  const ranking = result?.match_accepted === false ? [] : result?.ranking || [];
  ui.referenceChoice.replaceChildren(...ranking.map((row, index) => new Option(`${index + 1}. ${row.label}`, String(index + 1))));
  ui.referenceView.hidden = ui.referenceChoice.disabled = !ranking.length;
  ui.referenceCaption.textContent = 'Retrieved skeleton';
  ui.comparisonStatus.textContent = 'Open Capture details to load captured video and matched skeleton.';
  ui.liveDiagnostics.hidden = false;
  ui.captureEmpty.hidden = true;
  ui.liveDiagnostics.open = resultView === 'capturePanel';
  if (wasOpen && ui.liveDiagnostics.open) loadComparison();
}

function selectComparisonWord(id, label) {
  if (comparison.id !== id || ui.referenceChoice.disabled) return;
  const index = comparison.result.ranking.findIndex((row) => row.label === label);
  if (index >= 0) { ui.referenceChoice.value = String(index + 1); if (ui.liveDiagnostics.open) loadComparison(); }
}

async function loadComparison() {
  if (!comparison.id) return;
  const generation = ++comparison.generation, id = comparison.id, rank = ui.referenceChoice.value || '1';
  ui.comparisonStatus.textContent = 'Loading captured video and reference skeleton…';
  const base = `/api/queries/${id}`;
  const [query, postprocessed, reference] = await Promise.allSettled([
    comparison.query ?? request(`${base}/pose.json`),
    comparison.postprocessed ?? (comparison.postprocessedPoseUrl ? request(comparison.postprocessedPoseUrl) : null),
    ui.referenceChoice.disabled ? null : request(`${base}/reference?rank=${rank}`),
  ]);
  if (generation !== comparison.generation || !ui.liveDiagnostics.open) return;
  comparison.query = query.status === 'fulfilled' ? query.value : null;
  comparison.postprocessed = postprocessed.status === 'fulfilled' ? postprocessed.value : null;
  comparison.reference = reference.status === 'fulfilled' ? reference.value : null;
  ui.postprocessedCapture.hidden = !comparison.postprocessed;
  const warnings = [];
  if (!comparison.query) warnings.push('No video/skeleton replay for this older or expired capture. Make a new capture.');
  if (comparison.result && !comparison.postprocessed) warnings.push('Post-processed replay is unavailable for this capture.');
  if (!comparison.reference) {
    if (reference.status === 'rejected') warnings.push(reference.reason.message);
    else if (comparison.result?.match_accepted === false) warnings.push('No sign found. You can still review the capture.');
    else warnings.push('No reference skeleton: matching did not complete.');
  }
  if (comparison.reference) {
    ui.referenceCaption.textContent = `Retrieved skeleton · ${comparison.reference.label} · take ${comparison.reference.template_take}`;
  }
  if (comparison.result?.preview_available === false) warnings.push(comparison.result.preview_warning || 'Video was not recorded for this capture. Make a new capture for replay.');
  if (comparison.query && comparison.result?.preview_available !== false && !ui.captureVideo.hasAttribute('src')) {
    ui.captureVideo.src = `${base}/preview.mp4`; ui.captureVideo.load();
  }
  ui.comparisonStatus.textContent = warnings.join(' ') || 'Captured video and actual matched reference are ready. Play or seek to compare.';
  drawComparison();
}

function poseFrame(pose, seconds) {
  let lo = 0, hi = pose.timestamps.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pose.timestamps[mid] <= seconds) lo = mid + 1; else hi = mid; }
  return pose.kp[Math.max(0, lo - 1)];
}

function drawComparisonPose(canvas, pose, seconds, {video, background} = {}) {
  canvas.width = pose?.wh[0] || 640; canvas.height = pose?.wh[1] || 400;
  const ctx = canvas.getContext('2d');
  if (background) { ctx.fillStyle = background; ctx.fillRect(0, 0, canvas.width, canvas.height); }
  if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  }
  if (!pose?.timestamps.length) return;
  const points = poseFrame(pose, seconds);
  const valid = (index) => points[index]?.every((value) => value !== null && Number.isFinite(value));
  for (const [edges, color] of [[bodyEdges, '#7cffbf'], [handEdges(91), '#ffd56a'], [handEdges(112), '#ffd56a']]) {
    ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = Math.max(2, canvas.width / 400);
    for (const [a, b] of edges) {
      if (!valid(a) || !valid(b)) continue;
      ctx.beginPath(); ctx.moveTo(...points[a]); ctx.lineTo(...points[b]); ctx.stroke();
    }
    for (const index of new Set(edges.flat())) {
      if (!valid(index)) continue;
      ctx.beginPath(); ctx.arc(...points[index], Math.max(2, canvas.width / 250), 0, Math.PI * 2); ctx.fill();
    }
  }
}

function drawComparison() {
  cancelAnimationFrame(comparison.animation);
  if (!ui.liveDiagnostics.open) return;
  const seconds = ui.captureVideo.currentTime || 0;
  const queryEnd = comparison.query?.timestamps.at(-1) || 1;
  drawComparisonPose(ui.captureOverlay, comparison.query, seconds);
  if (comparison.postprocessed) {
    drawComparisonPose(ui.postprocessedCanvas, comparison.postprocessed, seconds, {video: ui.captureVideo});
  }
  const referenceEnd = comparison.reference?.timestamps.at(-1) || 0;
  const stageColor = getComputedStyle(ui.referenceCanvas).backgroundColor;
  drawComparisonPose(ui.referenceCanvas, comparison.reference, Math.min(1, seconds / queryEnd) * referenceEnd, {background: stageColor});
  if (!ui.captureVideo.paused && !ui.captureVideo.ended) comparison.animation = requestAnimationFrame(drawComparison);
}

ui.liveDiagnostics.addEventListener('toggle', () => {
  if (ui.liveDiagnostics.open) loadComparison();
  else { comparison.generation += 1; ui.captureVideo.pause(); cancelAnimationFrame(comparison.animation); }
});
ui.referenceChoice.addEventListener('change', loadComparison);
for (const event of ['loadeddata', 'play', 'pause', 'seeked', 'timeupdate']) ui.captureVideo.addEventListener(event, drawComparison);
ui.captureVideo.addEventListener('error', () => {
  if (ui.captureVideo.hasAttribute('src')) ui.comparisonStatus.textContent = 'Captured video is unavailable for this capture. Record a new sign; available skeleton data is preserved.';
});
window.addEventListener('pagehide', () => { ui.captureVideo.pause(); cancelAnimationFrame(comparison.animation); });
