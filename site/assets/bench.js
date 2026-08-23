/* ------------------------------------------------------------------
   Benchmarks page. Renders the two-column comparison from
   assets/benchmarks.json. Any field left null renders as an em dash,
   so a partially completed run is still publishable.
   ------------------------------------------------------------------ */
(function benchmarks() {
  var rowsEl = document.getElementById('benchRows');
  if (!rowsEl) return;

  var footEl = document.getElementById('footprintRows');
  var descEl = document.getElementById('workloadDesc');
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.wl-tab'));

  // `graded` marks the fields where a direction is genuinely better. The two
  // count fields describe how much input or output was processed, not a
  // performance objective: an early EOS lowers the decode count without being
  // a regression, and extra context raises the prefill count without being
  // worse. Those rows render a value with no delta and no colour.
  var METRICS = [
    { key: 'init_time_in_second',            label: 'Initialization',      unit: 's',        graded: true,  lowerIsBetter: true },
    { key: 'time_to_first_token_in_second',  label: 'Time to first token', unit: 's',        graded: true,  lowerIsBetter: true },
    { key: 'last_prefill_token_count',       label: 'Prefill tokens',      unit: 'tokens',   graded: false },
    { key: 'last_prefill_tokens_per_second', label: 'Prefill throughput',  unit: 'tokens/s', graded: true,  lowerIsBetter: false },
    { key: 'last_decode_token_count',        label: 'Decode tokens',       unit: 'tokens',   graded: false },
    { key: 'last_decode_tokens_per_second',  label: 'Decode throughput',   unit: 'tokens/s', graded: true,  lowerIsBetter: false }
  ];

  var FOOTPRINT = [
    // The event log is one append-only file whose model events inline the
    // turn receipt, so log and receipt bytes are a single measurable quantity.
    { key: 'event_log_per_turn',         label: 'Event log, receipts inlined', note: 'Appended per turn' },
    { key: 'canonical_replay_entry',     label: 'Canonical replay entry',      note: 'Written once per request key' },
    // dpm_main passes a null checkpoint repository, so nothing ships that
    // writes these two. They are listed so the rows exist once one does.
    { key: 'session_checkpoint_capsule', label: 'Session checkpoint capsule',  note: 'No shipped entry point writes this' },
    { key: 'capsule_restore_evidence',   label: 'Capsule restore evidence',    note: 'No shipped entry point writes this' }
  ];

  var EMPTY = '—';

  function fmt(value, unit) {
    if (value === null || value === undefined) return EMPTY;
    if (typeof value !== 'number') return String(value);
    var text;
    if (unit === 's') text = value.toFixed(3);
    else if (unit === 'tokens') text = value.toLocaleString('en-US');
    else text = value.toLocaleString('en-US', { maximumFractionDigits: 1 });
    return text + (unit ? ' ' + unit : '');
  }

  // Bars are drawn relative to the larger of the two values, so an empty
  // pair draws nothing rather than a misleading full bar.
  function widths(a, b) {
    if (typeof a !== 'number' || typeof b !== 'number') return [0, 0];
    var max = Math.max(a, b, 0);
    if (max <= 0) return [0, 0];
    return [(a / max) * 100, (b / max) * 100];
  }

  function delta(stock, dpm, lowerIsBetter) {
    if (typeof stock !== 'number' || typeof dpm !== 'number' || stock === 0) return null;
    var pct = ((dpm - stock) / stock) * 100;
    var better = lowerIsBetter ? pct < 0 : pct > 0;
    return {
      text: (pct > 0 ? '+' : '') + pct.toFixed(1) + '%',
      tone: Math.abs(pct) < 1 ? 'neutral' : (better ? 'good' : 'bad')
    };
  }

  function buildRow(label, sub, leftText, rightText, wl, wr, deltaInfo) {
    var row = document.createElement('div');
    row.className = 'bench-row';

    var left = document.createElement('div');
    left.className = 'bench-cell left';
    left.innerHTML =
      '<span class="bench-value">' + leftText + '</span>' +
      '<span class="bench-bar"><i class="stock" style="width:' + wl + '%"></i></span>';

    var mid = document.createElement('div');
    mid.className = 'bench-cell mid';
    var midHtml = '<span class="bench-label">' + label + '</span>';
    if (sub) midHtml += '<span class="bench-sub">' + sub + '</span>';
    if (deltaInfo) midHtml += '<span class="chip ' + deltaInfo.tone + '">' + deltaInfo.text + '</span>';
    mid.innerHTML = midHtml;

    var right = document.createElement('div');
    right.className = 'bench-cell right';
    right.innerHTML =
      '<span class="bench-bar"><i class="dpm" style="width:' + wr + '%"></i></span>' +
      '<span class="bench-value">' + rightText + '</span>';

    row.appendChild(left);
    row.appendChild(mid);
    row.appendChild(right);
    return row;
  }

  function renderWorkload(data, name) {
    var wl = data.workloads[name];
    rowsEl.textContent = '';
    if (descEl) descEl.textContent = wl.description;

    METRICS.forEach(function (m) {
      var s = wl.stock[m.key];
      var d = wl.dpm[m.key];
      var w = widths(s, d);
      rowsEl.appendChild(buildRow(
        m.label, m.unit,
        fmt(s, m.unit), fmt(d, m.unit),
        w[0], w[1],
        m.graded ? delta(s, d, m.lowerIsBetter) : null
      ));
    });
    reveal(rowsEl);
  }

  function renderFootprint(data) {
    if (!footEl) return;
    footEl.textContent = '';
    FOOTPRINT.forEach(function (f) {
      var entry = (data.footprint && data.footprint[f.key]) || {};
      var s = entry.stock;
      var d = entry.dpm;
      // The control writes none of these artifacts at all.
      var leftText = (s === null || s === undefined) ? 'not written' : fmt(s, 'bytes');
      var rightText = (d === null || d === undefined) ? EMPTY : fmt(d, 'bytes');
      footEl.appendChild(buildRow(f.label, f.note, leftText, rightText, 0, 0, null));
    });
    reveal(footEl);
  }

  // Bars grow in as the block scrolls into view.
  function reveal(container) {
    var bars = Array.prototype.slice.call(container.querySelectorAll('.bench-bar i'));
    bars.forEach(function (b) {
      b.dataset.target = b.style.width;
      b.style.width = '0%';
    });
    requestAnimationFrame(function () {
      bars.forEach(function (b, i) {
        setTimeout(function () { b.style.width = b.dataset.target; }, i * 45);
      });
    });
  }

  function renderEnvironment(data) {
    var env = data.environment || {};
    var parts = [];
    if (env.model) parts.push(env.model);
    if (env.backend) parts.push(env.backend);
    if (env.device) parts.push(env.device);
    if (env.activation_data_type) parts.push(env.activation_data_type);
    if (env.prefill_tokens !== null && env.prefill_tokens !== undefined) {
      parts.push('prefill ' + env.prefill_tokens);
    }
    if (env.decode_tokens !== null && env.decode_tokens !== undefined) {
      parts.push('decode ' + env.decode_tokens);
    }
    if (env.runs !== null && env.runs !== undefined) parts.push(env.runs + ' runs');
    if (env.measured_at) parts.push(env.measured_at);
    // Never leave the placeholder label standing over real numbers: an
    // unrecorded environment must read as unrecorded.
    var text = parts.length ? parts.join(' · ') : 'environment not recorded';
    ['benchModelL', 'benchModelR'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.textContent = text;
    });
  }

  function hasAnyValue(data) {
    var inWorkloads = Object.keys(data.workloads).some(function (name) {
      var wl = data.workloads[name];
      return METRICS.some(function (m) {
        return typeof wl.stock[m.key] === 'number' || typeof wl.dpm[m.key] === 'number';
      });
    });
    // Footprint figures can land before any workload run does.
    var inFootprint = Object.keys(data.footprint || {}).some(function (key) {
      var entry = data.footprint[key] || {};
      return typeof entry.stock === 'number' || typeof entry.dpm === 'number';
    });
    return inWorkloads || inFootprint;
  }

  fetch('./assets/benchmarks.json')
    .then(function (r) {
      if (!r.ok) throw new Error('benchmarks.json returned ' + r.status);
      return r.json();
    })
    .then(function (data) {
      renderEnvironment(data);
      renderFootprint(data);
      renderWorkload(data, 'cold');

      // Once real values land, the measurement-status callout no longer applies.
      var banner = document.getElementById('data-state');
      if (banner && hasAnyValue(data)) banner.hidden = true;

      tabs.forEach(function (tab) {
        tab.addEventListener('click', function () {
          tabs.forEach(function (t) {
            t.classList.remove('active');
            t.setAttribute('aria-selected', 'false');
          });
          tab.classList.add('active');
          tab.setAttribute('aria-selected', 'true');
          renderWorkload(data, tab.dataset.workload);
        });
      });
    })
    .catch(function (err) {
      rowsEl.innerHTML =
        '<p class="bench-error">Could not load <code>assets/benchmarks.json</code>: ' +
        String(err.message) + '</p>';
    });
})();
