/* ------------------------------------------------------------------
   Benchmarks page. Consumes the receipt emitted by
   runtime/benchmark/dpm_memory_benchmark.py verbatim (format_version 1).
   Any figure the receipt does not carry renders as an em dash.
   ------------------------------------------------------------------ */
(function benchmarks() {
  var cellsEl = document.getElementById('cellRows');
  if (!cellsEl) return;

  var EMPTY = '—';

  // The three comparison arms, in the order the page reads left to right.
  var ARMS = [
    { key: 'stock_incremental',      label: 'Stock incremental',  cls: 'stock' },
    { key: 'lmx_direct_full_replay', label: 'Direct full replay', cls: 'mid' },
    { key: 'lmx_dpm_durable',        label: 'Durable DPM',        cls: 'dpm' }
  ];

  var CELL_LABELS = {
    remember_fact:        'Remember a fact',
    recall_fixed_memory:  'Recall, memory unchanged',
    recall_growing_memory:'Recall, memory growing'
  };

  function ms(v) {
    return typeof v === 'number' ? v.toFixed(1) + ' ms' : EMPTY;
  }
  function bytes(v) {
    if (typeof v !== 'number') return EMPTY;
    if (v < 1024) return v + ' B';
    if (v < 1024 * 1024) return (v / 1024).toFixed(1) + ' KiB';
    return (v / (1024 * 1024)).toFixed(2) + ' MiB';
  }
  function ratio(v) {
    return typeof v === 'number' ? v.toFixed(2) + '×' : EMPTY;
  }

  function cellTitle(id, cell) {
    var base = CELL_LABELS[id] || id;
    if (cell && cell.axis_name && cell.axis_value !== undefined) {
      return base + ' · ' + cell.axis_name + ' ' + cell.axis_value;
    }
    return base;
  }

  // Bars are drawn against the slowest arm in the row, so a row with no
  // data draws nothing rather than a misleading full bar.
  function widths(values) {
    var nums = values.filter(function (v) { return typeof v === 'number'; });
    if (!nums.length) return values.map(function () { return 0; });
    var max = Math.max.apply(null, nums);
    if (max <= 0) return values.map(function () { return 0; });
    return values.map(function (v) {
      return typeof v === 'number' ? (v / max) * 100 : 0;
    });
  }

  function renderCells(data) {
    var byCell = data.summary_by_cell || {};
    var ids = Object.keys(byCell).sort();
    cellsEl.textContent = '';

    if (!ids.length) {
      var note = document.createElement('p');
      note.className = 'bench-empty';
      note.textContent =
        'No run recorded yet. Paste a receipt from dpm_memory_benchmark.py into ' +
        'assets/benchmarks.json and every checkpoint below fills in.';
      cellsEl.appendChild(note);
      return;
    }

    ids.forEach(function (id) {
      var cell = byCell[id] || {};
      var lat = cell.turn_latency_ms || {};
      var medians = ARMS.map(function (a) {
        return lat[a.key] ? lat[a.key].median : undefined;
      });
      var w = widths(medians);

      var block = document.createElement('div');
      block.className = 'cell-block';

      var head = document.createElement('div');
      head.className = 'cell-head';
      head.innerHTML =
        '<span class="cell-name">' + cellTitle(id, cell) + '</span>' +
        '<span class="cell-ratio">' +
        (typeof lat.dpm_over_stock_median_ratio === 'number'
          ? 'DPM ' + ratio(lat.dpm_over_stock_median_ratio) + ' stock'
          : '') + '</span>';
      block.appendChild(head);

      ARMS.forEach(function (a, i) {
        var row = document.createElement('div');
        row.className = 'arm-row';
        row.innerHTML =
          '<span class="arm-label">' + a.label + '</span>' +
          '<span class="arm-bar"><i class="' + a.cls + '" style="width:' + w[i] + '%"></i></span>' +
          '<span class="arm-value">' + ms(medians[i]) + '</span>';
        block.appendChild(row);
      });

      // The interesting delta: what DPM's own bookkeeping costs once the
      // same full replay is held constant.
      var extra = document.createElement('div');
      extra.className = 'cell-extra';
      var shape = cell.memory_and_replay_shape || {};
      var dur = cell.durability_latency || {};
      var recov = dur.recover_committed_without_model_ms;
      extra.innerHTML =
        '<span>bookkeeping vs direct replay <b>' +
          ms(lat.dpm_minus_direct_full_replay && lat.dpm_minus_direct_full_replay.median) + '</b></span>' +
        '<span>structured memory <b>' + bytes(shape.canonical_memory_bytes) + '</b></span>' +
        '<span>durable log <b>' + bytes(shape.durable_log_bytes) + '</b></span>' +
        '<span>model-free recovery <b>' + ms(recov && recov.median) + '</b></span>';
      block.appendChild(extra);

      cellsEl.appendChild(block);
    });
    reveal(cellsEl);
  }

  function renderChecks(data) {
    var el = document.getElementById('checkRows');
    if (!el) return;
    var groups = [
      ['Verification', data.verification || {}],
      ['Fairness controls', data.fairness_controls || {}]
    ];
    el.textContent = '';
    groups.forEach(function (g) {
      var h = document.createElement('h3');
      h.textContent = g[0];
      el.appendChild(h);
      var list = document.createElement('div');
      list.className = 'check-list';
      Object.keys(g[1]).forEach(function (k) {
        var v = g[1][k];
        var state = v === true ? 'good' : (v === false ? 'bad' : 'neutral');
        var mark = v === true ? '✓' : (v === false ? '✗' : '—');
        var row = document.createElement('div');
        row.className = 'check-row';
        row.innerHTML = '<span class="chip ' + state + '">' + mark + '</span>' +
                        '<code>' + k + '</code>';
        list.appendChild(row);
      });
      el.appendChild(list);
    });
  }

  function renderEnvironment(data) {
    var m = data.measurement || {};
    var art = (data.artifacts && data.artifacts.model) || {};
    var parts = [];
    if (m.backend) parts.push(m.backend);
    if (m.num_cpu_threads) parts.push(m.num_cpu_threads + ' threads');
    if (m.max_output_tokens) parts.push('max ' + m.max_output_tokens + ' tokens');
    if (m.actual_comparison_seconds) {
      parts.push(Math.round(m.actual_comparison_seconds) + 's measured');
    }
    if (art.sha256) parts.push('model ' + String(art.sha256).slice(0, 12) + '…');
    var el = document.getElementById('benchEnv');
    if (el) el.textContent = parts.length ? parts.join(' · ') : 'environment not recorded';
  }

  function reveal(container) {
    var bars = Array.prototype.slice.call(container.querySelectorAll('.arm-bar i'));
    bars.forEach(function (b) { b.dataset.target = b.style.width; b.style.width = '0%'; });
    requestAnimationFrame(function () {
      bars.forEach(function (b, i) {
        setTimeout(function () { b.style.width = b.dataset.target; }, i * 40);
      });
    });
  }

  function hasRun(data) {
    return Object.keys(data.summary_by_cell || {}).length > 0;
  }

  fetch('./assets/benchmarks.json')
    .then(function (r) {
      if (!r.ok) throw new Error('benchmarks.json returned ' + r.status);
      return r.json();
    })
    .then(function (data) {
      renderEnvironment(data);
      renderCells(data);
      renderChecks(data);
      var banner = document.getElementById('data-state');
      if (banner && hasRun(data)) banner.hidden = true;
    })
    .catch(function (err) {
      cellsEl.innerHTML = '<p class="bench-empty">Could not load ' +
        '<code>assets/benchmarks.json</code>: ' + String(err.message) + '</p>';
    });
})();
