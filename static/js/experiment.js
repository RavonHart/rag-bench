/*
 * Experiment page: select pipelines, ask a question, submit and wait
 * for the (synchronous, potentially slow) result, then redirect to the
 * dashboard for that experiment.
 */

// project_id arrives as a query param from the "Run Experiment →" link
// on projects.html — this page is only meaningful in the context of a
// specific project's already-built index.
const urlParams = new URLSearchParams(window.location.search);
const projectId = urlParams.get('project_id');

const selectedPipelines = new Set();

function stageCount(spec) {
  // Maps a pipeline's boolean flags to a stage count for the complexity
  // dots — every pipeline has at least 1 (retrieval), plus one more per
  // optional stage it uses.
  let count = 1;
  if (spec.uses_multi_query) count++;
  if (spec.uses_compression) count++;
  if (spec.uses_cross_encoder) count++;
  return count;
}

function renderComplexityDots(spec) {
  const stages = stageCount(spec);
  let html = '';
  for (let i = 0; i < stages; i++) {
    if (i > 0) html += '<span class="connector"></span>';
    html += '<span class="dot"></span>';
  }
  return html;
}

async function loadPipelines() {
  const res = await fetch('/pipelines');
  const pipelines = await res.json();

  const grid = document.getElementById('pipeline-grid');
  grid.innerHTML = '';

  for (const spec of pipelines) {
    const card = document.createElement('div');
    card.className = 'pipeline-card';
    card.innerHTML = `
      <div class="pipeline-name">${escapeHtml(spec.name)}</div>
      <div class="pipeline-desc">${escapeHtml(spec.description)}</div>
      <div class="complexity-dots">${renderComplexityDots(spec)}</div>
    `;
    card.addEventListener('click', () => togglePipeline(spec.key, card));
    grid.appendChild(card);
  }
}

function togglePipeline(key, cardEl) {
  if (selectedPipelines.has(key)) {
    selectedPipelines.delete(key);
    cardEl.classList.remove('selected');
  } else {
    selectedPipelines.add(key);
    cardEl.classList.add('selected');
  }
  updateRunButton();
}

function updateRunButton() {
  const question = document.getElementById('question-input').value.trim();
  document.getElementById('run-btn').disabled = selectedPipelines.size === 0 || question.length === 0;
}

document.getElementById('question-input').addEventListener('input', updateRunButton);

document.getElementById('run-btn').addEventListener('click', async () => {
  const question = document.getElementById('question-input').value.trim();
  const runBtn = document.getElementById('run-btn');
  const statusEl = document.getElementById('run-status');
  const statusText = document.getElementById('run-status-text');

  runBtn.disabled = true;
  statusEl.classList.add('active');
  statusText.textContent = `Running ${selectedPipelines.size} pipeline${selectedPipelines.size > 1 ? 's' : ''} — this can take a minute…`;

  try {
    const res = await fetch('/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_id: projectId,
        question: question,
        pipeline_keys: Array.from(selectedPipelines),
      }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Experiment failed to run');
    }

    const experiment = await res.json();
    // Redirect to the dashboard for this experiment once it completes —
    // matches the synchronous-endpoint design: the browser just waits
    // on this one fetch() for the full duration, no polling.
    window.location.href = `/dashboard/${experiment.id}`;

  } catch (err) {
    statusText.textContent = `Error: ${err.message}`;
    statusEl.style.borderColor = 'var(--error)';
    runBtn.disabled = false;
  }
});

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// Init
if (!projectId) {
  document.getElementById('pipeline-grid').innerHTML = '<p class="empty-state">No project selected. Go back to Projects and select one.</p>';
} else {
  loadPipelines();
}