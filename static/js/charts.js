/*
 * Renders the four Chart.js bar charts from CHART_DATA (injected into
 * the page by dashboard.html via Jinja2's |tojson) and wires up the
 * pipeline detail expand/collapse toggles.
 *
 * Note: this file does NOT fetch anything — all data it needs is
 * already server-rendered into the page. This is the multi-page /
 * server-rendered approach paying off: no client-side data-fetching
 * logic needed for the dashboard at all.
 */

// Shared Chart.js styling so all four charts look consistent without
// repeating the same options object four times.
const chartDefaults = {
  type: 'bar',
  options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: {
      x: {
        ticks: {
          color: '#9aa1ad',
          font: { family: 'JetBrains Mono', size: 9 },
          maxRotation: 45,   // caps rotation instead of letting Chart.js auto-rotate to 90°+
          minRotation: 45,
        },
        grid: { display: false },
      },
      y: { ticks: { color: '#9aa1ad' }, grid: { color: '#3a3f4b' } },
    },
  },
};

function truncateLabel(label, maxLen = 14) {
  // Pipeline keys like "hybrid_multiquery_compression_crossencoder" are
  // 44 characters — no rotation angle makes that fit in a 320px chart.
  // Truncate for the axis label; the full name still shows in the tooltip
  // on hover (see chartDefaults below), so no information is actually lost.
  return label.length > maxLen ? label.slice(0, maxLen - 1) + '…' : label;
}

function renderChart(canvasId, series, label, color) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || series.labels.length === 0) {
    if (canvas) canvas.closest('.chart-card').style.display = 'none';
    return;
  }

  new Chart(canvas, {
    ...chartDefaults,
    data: {
      labels: series.labels.map(l => truncateLabel(l)),
      datasets: [{ label, data: series.values, backgroundColor: color, borderRadius: 4 }],
    },
    options: {
      ...chartDefaults.options,
      plugins: {
        ...chartDefaults.options.plugins,
        tooltip: {
          callbacks: {
            // Show the FULL untruncated pipeline key in the tooltip,
            // even though the axis shows the shortened version.
            title: (items) => series.labels[items[0].dataIndex],
          },
        },
      },
    },
  });
}

renderChart('chart-faithfulness', CHART_DATA.faithfulness, 'Faithfulness', '#4a90d9');
renderChart('chart-relevancy', CHART_DATA.answer_relevancy, 'Answer Relevancy', '#5fb87a');

renderChart('chart-latency', CHART_DATA.latency_ms, 'Total Runtime (ms)', '#d9704a');

// --- Pipeline detail expand/collapse ---
// Each detail panel already exists in the DOM (server-rendered by
// dashboard.html, hidden via CSS) — this just toggles visibility,
// no fetch needed, since the data was already in the page.
document.querySelectorAll('.expand-toggle').forEach(el => {
  el.addEventListener('click', () => {
    const panel = document.getElementById(`detail-${el.dataset.pipeline}`);
    if (panel) {
      panel.classList.toggle('expanded');
      el.textContent = panel.classList.contains('expanded') ? 'Hide' : 'Details';
    }
  });
});