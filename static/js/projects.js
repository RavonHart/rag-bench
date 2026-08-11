/*
 * Projects page: create projects, list them, select one, upload/manage
 * its documents, trigger indexing.
 *
 * This is the one page with meaningful client-side dynamism per our
 * "dynamic where it earns its keep" decision — switching between
 * projects and refreshing document lists without a full page reload
 * genuinely improves the experience here, unlike navigating between
 * pages, which stays a normal link/reload.
 */

let selectedProjectId = null;

async function fetchProjects() {
  const res = await fetch('/projects');
  return res.json();
}

async function fetchProject(projectId) {
  const res = await fetch(`/projects/${projectId}`);
  return res.json();
}

function renderProjectList(projects) {
  const container = document.getElementById('project-list');

  if (projects.length === 0) {
    container.innerHTML = '<p class="empty-state">No projects yet — create one above.</p>';
    return;
  }

  container.innerHTML = '';
  for (const project of projects) {
    const item = document.createElement('div');
    item.className = 'project-list-item' + (project.id === selectedProjectId ? ' active' : '');
    item.innerHTML = `
      <span class="name">${escapeHtml(project.name)}</span>
      <span class="badge badge-${statusBadgeClass(project.status)}">${project.status}</span>
    `;
    item.addEventListener('click', () => selectProject(project.id));
    container.appendChild(item);
  }
}

function statusBadgeClass(status) {
  // Maps ProjectStatus enum values to the badge color classes in base.css
  if (status === 'ready') return 'success';
  if (status === 'error') return 'error';
  if (status === 'indexing') return 'warning';
  return 'neutral'; // empty
}

async function selectProject(projectId) {
  selectedProjectId = projectId;
  const project = await fetchProject(projectId);
  renderProjectDetail(project);

  // Re-render the list so the "active" highlight moves to the newly
  // selected project — simplest correct way to keep the two sections
  // in sync without a heavier state-management layer.
  renderProjectList(await fetchProjects());
}

function renderProjectDetail(project) {
  const container = document.getElementById('project-detail');

  const documentRows = project.documents.length > 0
    ? project.documents.map(doc => `
        <div class="document-row">
          <span class="filename">${escapeHtml(doc.filename)}</span>
          <span class="badge badge-${statusBadgeClass(doc.status)}">${doc.status}</span>
        </div>
      `).join('')
    : '<p class="empty-state">No documents uploaded yet.</p>';

  container.innerHTML = `
    <div class="card">
      <h2>${escapeHtml(project.name)}</h2>
      ${project.description ? `<p style="color: var(--text-dim);">${escapeHtml(project.description)}</p>` : ''}

      <h3 style="margin-top: var(--space-4);">Documents</h3>
      ${documentRows}

      <div class="upload-zone" id="upload-zone" style="margin-top: var(--space-3);">
        Click or drag a PDF here to upload
        <input type="file" id="file-input" accept="application/pdf" style="display: none;">
      </div>

      <button id="index-btn" class="btn btn-primary" style="width: 100%; margin-top: var(--space-2);"
        ${project.documents.length === 0 ? 'disabled' : ''}>
        Build Index
      </button>

      <a href="/experiment?project_id=${project.id}" class="btn" style="display: block; text-align: center; width: 100%; margin-top: var(--space-2); ${project.status !== 'ready' ? 'pointer-events: none; opacity: 0.5;' : ''}">
        Run Experiment →
      </a>
    </div>
  `;

  wireUploadZone(project.id);
  document.getElementById('index-btn').addEventListener('click', () => triggerIndexing(project.id));
}

function wireUploadZone(projectId) {
  const zone = document.getElementById('upload-zone');
  const input = document.getElementById('file-input');

  zone.addEventListener('click', () => input.click());
  input.addEventListener('change', () => {
    if (input.files.length > 0) uploadDocument(projectId, input.files[0]);
  });

  // Basic drag-and-drop support — visual feedback only via the
  // .dragover class defined in projects.css.
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) uploadDocument(projectId, e.dataTransfer.files[0]);
  });
}

async function uploadDocument(projectId, file) {
  const formData = new FormData();
  formData.append('file', file);

  const zone = document.getElementById('upload-zone');
  zone.textContent = 'Uploading…';

  try {
    const res = await fetch(`/projects/${projectId}/documents`, { method: 'POST', body: formData });
    if (!res.ok) throw new Error(await res.text());
    await selectProject(projectId); // refresh the detail view to show the new document
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
    await selectProject(projectId); // reset the upload zone even on failure
  }
}

async function triggerIndexing(projectId) {
  const btn = document.getElementById('index-btn');
  btn.disabled = true;
  btn.textContent = 'Indexing… this may take a moment';

  try {
    const res = await fetch(`/projects/${projectId}/index`, { method: 'POST' });
    if (!res.ok) throw new Error((await res.json()).detail || 'Indexing failed');
    await selectProject(projectId); // refresh to show updated status + Run Experiment enabled
  } catch (err) {
    alert(`Indexing failed: ${err.message}`);
    await selectProject(projectId);
  }
}

function escapeHtml(str) {
  // Minimal XSS guard — project/document names come from user input and
  // get inserted via innerHTML above; without this, a project named
  // "<script>..." would execute. Not a full sanitizer, but sufficient
  // for the text-content contexts used on this page.
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// --- Init ---

document.getElementById('create-project-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const name = document.getElementById('project-name').value.trim();
  const description = document.getElementById('project-description').value.trim();

  const res = await fetch('/projects', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, description: description || null }),
  });

  if (res.ok) {
    const project = await res.json();
    document.getElementById('create-project-form').reset();
    await selectProject(project.id);
  } else {
    alert('Failed to create project');
  }
});

// Initial load
fetchProjects().then(renderProjectList);