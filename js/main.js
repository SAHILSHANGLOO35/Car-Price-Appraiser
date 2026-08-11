/**
 * main.js — UI glue: generate data, train the pipeline, render
 * metrics/charts, and power the interactive appraiser form.
 */
(function () {
  'use strict';

  const { generateDataset, CAR_CATALOG, TRIMS, CONDITIONS, FUELS, TRANSMISSIONS, LUXURY_MAKES, CURRENT_YEAR } = window.CarData;
  const { trainPipeline, appraise } = window.CarML;

  /* ---------------- 1. Data + training ---------------- */
  const rows = generateDataset(4000, 42);
  const pipeline = trainPipeline(rows, { testSize: 0.2, seed: 42, smoothing: 10, alpha: 2.0 });

  const fmtUSD = v => '$' + Math.round(v).toLocaleString('en-US');

  /* ---------------- 2. Dataset stat chips ---------------- */
  const uniqueCombos = new Set(rows.map(r => `${r.make}|${r.model}|${r.trim}`)).size;
  const uniqueModels = new Set(rows.map(r => `${r.make}|${r.model}`)).size;
  document.getElementById('dataset-stats').innerHTML = [
    [rows.length.toLocaleString(), 'Listings generated'],
    [Object.keys(CAR_CATALOG).length, 'Makes'],
    [uniqueModels, 'Make · Model pairs'],
    [uniqueCombos, 'Make · Model · Trim combos'],
  ].map(([num, txt]) =>
    `<div class="stat-chip"><div class="stat-num">${num}</div><div class="stat-txt">${txt}</div></div>`
  ).join('');

  /* ---------------- 3. Metric cards ---------------- */
  const m = pipeline.metrics;
  document.getElementById('metric-cards').innerHTML = [
    { v: fmtUSD(m.test.mae), l: 'Test MAE', icon: 'fa-bullseye', color: 'text-emerald-400' },
    { v: m.test.r2.toFixed(3), l: 'Test R²', icon: 'fa-square-poll-vertical', color: 'text-cyan-400' },
    { v: fmtUSD(m.baseline.mae), l: 'Baseline MAE (mean)', icon: 'fa-scale-unbalanced', color: 'text-slate-500' },
    { v: fmtUSD(m.train.mae) + ' / ' + m.train.r2.toFixed(3), l: 'Train MAE / R² (overfit check)', icon: 'fa-magnifying-glass-chart', color: 'text-amber-400' },
  ].map(c =>
    `<div class="metric-card">
       <i class="fa-solid ${c.icon} ${c.color} text-lg"></i>
       <div class="metric-value">${c.v}</div>
       <div class="metric-label">${c.l}</div>
     </div>`
  ).join('');

  /* ---------------- 4. Charts ---------------- */
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.borderColor = 'rgba(51,65,85,0.4)';

  // 4a. Predicted vs actual scatter (sample 400 pts for speed)
  const sampleIdx = [];
  for (let i = 0; i < pipeline.yTestTrue.length && sampleIdx.length < 400; i += Math.ceil(pipeline.yTestTrue.length / 400)) sampleIdx.push(i);
  const scatterData = sampleIdx.map(i => ({ x: pipeline.yTestTrue[i], y: pipeline.yTestPred[i] }));
  const maxP = Math.max(...pipeline.yTestTrue);

  new Chart(document.getElementById('scatter-chart'), {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Test cars', data: scatterData,
          backgroundColor: 'rgba(52,211,153,0.55)', pointRadius: 3,
        },
        {
          label: 'Perfect prediction', type: 'line',
          data: [{ x: 0, y: 0 }, { x: maxP, y: maxP }],
          borderColor: 'rgba(34,211,238,0.8)', borderDash: [6, 6],
          borderWidth: 1.5, pointRadius: 0, fill: false,
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Actual price ($)' }, ticks: { callback: v => '$' + (v / 1000) + 'k' } },
        y: { title: { display: true, text: 'Predicted price ($)' }, ticks: { callback: v => '$' + (v / 1000) + 'k' } },
      },
      plugins: { legend: { labels: { boxWidth: 12 } } },
    },
  });

  // 4b. Error histogram
  const errors = pipeline.yTestTrue.map((t, i) => pipeline.yTestPred[i] - t);
  const binW = 1000, binMin = -12000, binMax = 12000;
  const bins = new Array((binMax - binMin) / binW).fill(0);
  errors.forEach(e => {
    const b = Math.floor((Math.min(Math.max(e, binMin), binMax - 1) - binMin) / binW);
    bins[b]++;
  });
  new Chart(document.getElementById('error-chart'), {
    type: 'bar',
    data: {
      labels: bins.map((_, i) => (binMin + i * binW + binW / 2) / 1000 + 'k'),
      datasets: [{
        label: 'Test cars', data: bins,
        backgroundColor: bins.map((_, i) => (binMin + i * binW + binW / 2) < 0 ? 'rgba(251,113,133,0.6)' : 'rgba(52,211,153,0.6)'),
        borderRadius: 3,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Prediction error ($, predicted − actual)' } },
        y: { title: { display: true, text: 'Count' } },
      },
      plugins: { legend: { display: false } },
    },
  });

  // 4c. Encoding values per make (sorted)
  const makeEnc = [...pipeline.encoder.maps['make'].entries()].sort((a, b) => b[1] - a[1]);
  new Chart(document.getElementById('encoding-chart'), {
    type: 'bar',
    data: {
      labels: makeEnc.map(e => e[0]),
      datasets: [{
        label: 'Target-encoded value (mean log-price)',
        data: makeEnc.map(e => e[1]),
        backgroundColor: 'rgba(251,191,36,0.6)', borderRadius: 3,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      scales: { x: { min: 9, title: { display: true, text: 'Encoded value (log $)' } } },
      plugins: { legend: { display: false },
        tooltip: { callbacks: { label: ctx => `enc = ${ctx.parsed.x.toFixed(3)}  (≈ ${fmtUSD(Math.exp(ctx.parsed.x))})` } } },
    },
  });

  // 4d. Model coefficients
  const wPairs = pipeline.featureNames.map((n, i) => [n, pipeline.weights[i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  new Chart(document.getElementById('weights-chart'), {
    type: 'bar',
    data: {
      labels: wPairs.map(p => p[0]),
      datasets: [{
        label: 'Coefficient (log-price per std)',
        data: wPairs.map(p => p[1]),
        backgroundColor: wPairs.map(p => p[1] >= 0 ? 'rgba(52,211,153,0.6)' : 'rgba(251,113,133,0.6)'),
        borderRadius: 3,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'Standardized coefficient' } } },
    },
  });

  /* ---------------- 5. Appraiser form ---------------- */
  const $ = id => document.getElementById(id);
  const makeSel = $('input-make'), modelSel = $('input-model'), trimSel = $('input-trim');

  function fillSelect(sel, values, selected) {
    sel.innerHTML = values.map(v => `<option value="${v}"${v === selected ? ' selected' : ''}>${v}</option>`).join('');
  }

  fillSelect(makeSel, Object.keys(CAR_CATALOG).sort(), 'Toyota');
  fillSelect($('input-condition'), CONDITIONS, 'Good');
  fillSelect($('input-fuel'), FUELS, 'Gasoline');
  fillSelect($('input-transmission'), TRANSMISSIONS, 'Automatic');

  function syncModels() {
    fillSelect(modelSel, Object.keys(CAR_CATALOG[makeSel.value].models));
    syncTrims();
  }
  function syncTrims() {
    const pool = LUXURY_MAKES.has(makeSel.value) ? TRIMS.luxury : TRIMS.economy;
    fillSelect(trimSel, pool);
  }

  function currentSpec() {
    return {
      make: makeSel.value,
      model: modelSel.value,
      trim: trimSel.value,
      year: parseInt($('input-year').value, 10),
      mileage: parseInt($('input-mileage').value, 10),
      condition: $('input-condition').value,
      fuel: $('input-fuel').value,
      transmission: $('input-transmission').value,
      accident: $('input-accident').checked,
      owners: parseInt($('input-owners').value, 10),
    };
  }

  function renderEncodingBreakdown(spec) {
    const enc = pipeline.encoder;
    const items = [
      ['Make', enc.encodeValue(spec, 'make')],
      ['Make · Model', enc.encodeValue(spec, 'make+model')],
      ['Model · Trim', enc.encodeValue(spec, 'model+trim')],
      ['Condition', enc.encodeValue(spec, 'condition')],
    ];
    const vals = items.map(i => i[1]);
    const lo = Math.min(...vals, enc.globalMean) - 0.05;
    const hi = Math.max(...vals, enc.globalMean) + 0.05;
    document.getElementById('encoding-breakdown').innerHTML = items.map(([name, v]) => {
      const pct = ((v - lo) / (hi - lo)) * 100;
      return `<div class="enc-row">
        <span class="enc-name">${name}</span>
        <span class="enc-bar-track"><span class="enc-bar-fill" style="width:${pct.toFixed(1)}%"></span></span>
        <span class="enc-val">${fmtUSD(Math.exp(v))}</span>
      </div>`;
    }).join('') +
    `<p class="text-xs text-slate-500 mt-2">Encoded values shown as equivalent prices (exp of mean log-price, smoothed).</p>`;
  }

  function updateAppraisal() {
    $('year-value').textContent = $('input-year').value;
    $('mileage-value').textContent = parseInt($('input-mileage').value, 10).toLocaleString('en-US') + ' mi';

    const spec = currentSpec();
    const { price, low, high } = appraise(pipeline, spec);

    const out = $('price-output');
    out.textContent = fmtUSD(price);
    out.classList.remove('price-pop');
    void out.offsetWidth; // restart animation
    out.classList.add('price-pop');

    $('price-range').innerHTML =
      `<i class="fa-solid fa-arrows-left-right text-slate-500 mr-1"></i> Likely range ${fmtUSD(low)} – ${fmtUSD(high)} <span class="text-slate-500">(± test MAE)</span>`;

    renderEncodingBreakdown(spec);
  }

  makeSel.addEventListener('change', () => { syncModels(); updateAppraisal(); });
  modelSel.addEventListener('change', updateAppraisal);
  ['input-trim', 'input-condition', 'input-fuel', 'input-transmission', 'input-owners'].forEach(id =>
    $(id).addEventListener('change', updateAppraisal));
  ['input-year', 'input-mileage'].forEach(id => $(id).addEventListener('input', updateAppraisal));
  $('input-accident').addEventListener('change', updateAppraisal);

  syncModels();
  updateAppraisal();

  /* ---------------- 6. Copy Python code ---------------- */
  document.getElementById('copy-code-btn').addEventListener('click', async function () {
    try {
      await navigator.clipboard.writeText(document.getElementById('python-code').innerText);
      this.innerHTML = '<i class="fa-solid fa-check mr-1"></i>Copied!';
      setTimeout(() => { this.innerHTML = '<i class="fa-regular fa-copy mr-1"></i>Copy'; }, 1600);
    } catch (e) {
      this.textContent = 'Select & copy manually';
    }
  });

  console.log('[CarAppraiser] Trained. Test MAE:', Math.round(m.test.mae), 'R²:', m.test.r2.toFixed(4));
})();
