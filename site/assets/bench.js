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

  // Cell ids are path-like (e.g. "growing-memory/recall-8-facts"); the
  // operation name that maps to a friendly label is a field on the cell.
  function cellTitle(id, cell) {
    var base = (cell && CELL_LABELS[cell.operation]) || id;
    if (cell && cell.axis_name && cell.axis_value !== undefined) {
      return base + ' · ' + cell.axis_name.replace(/_/g, ' ') + ' ' + cell.axis_value;
    }
    return base;
  }

  // Lexicographic order would list every recall before the remember turn it
  // depends on. Order by journey, then position along the axis, then
  // remember-before-recall.
  function journeyOrder(byCell) {
    var scenarioRank = { 'fixed-memory': 0, 'growing-memory': 1 };
    return Object.keys(byCell).sort(function (a, b) {
      var ca = byCell[a] || {}, cb = byCell[b] || {};
      var sa = scenarioRank[a.split('/')[0]], sb = scenarioRank[b.split('/')[0]];
      if (sa === undefined) sa = 99;
      if (sb === undefined) sb = 99;
      if (sa !== sb) return sa - sb;
      var va = Number(ca.axis_value), vb = Number(cb.axis_value);
      if (va !== vb && !isNaN(va) && !isNaN(vb)) return va - vb;
      var oa = ca.operation === 'remember_fact' ? 0 : 1;
      var ob = cb.operation === 'remember_fact' ? 0 : 1;
      if (oa !== ob) return oa - ob;
      return a < b ? -1 : 1;
    });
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
    var ids = journeyOrder(byCell);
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

      // A ratio against an arm that did not return the required fact is not a
      // direct comparison, so the cell reports the recall outcome with it.
      var recall = (cell.stock_outcomes || {}).required_recall_correct;
      var stockFailed = recall && typeof recall.success_rate === 'number' &&
                        recall.success_rate < 1;
      var ratioText = '';
      if (typeof lat.dpm_over_stock_median_ratio === 'number') {
        ratioText = stockFailed
          ? '<span class="cell-ratio warned">DPM ' +
            ratio(lat.dpm_over_stock_median_ratio) + ' stock (recall failed)</span>'
          : '<span class="cell-ratio">DPM ' +
            ratio(lat.dpm_over_stock_median_ratio) + ' stock</span>';
      }
      var head = document.createElement('div');
      head.className = 'cell-head';
      head.innerHTML = '<span class="cell-name">' + cellTitle(id, cell) + '</span>' + ratioText;
      block.appendChild(head);

      if (recall && typeof recall.success_rate === 'number') {
        var note = document.createElement('div');
        note.className = 'cell-outcome ' + (stockFailed ? 'bad' : 'good');
        note.textContent = stockFailed
          ? 'Stock returned the required fact on ' + recall.successes + ' of ' +
            recall.samples + ' samples at this checkpoint (' +
            Math.round(recall.success_rate * 100) + '%). DPM returned it on all samples. ' +
            'The arms did not produce the same outcome, so the timings below are not directly comparable.'
          : 'Both arms returned the required fact on all ' + recall.samples + ' samples.';
        block.appendChild(note);
      }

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

  // A passing receipt deliberately records these as false. They describe how
  // the comparison was configured, not a control that failed.
  var SETTINGS_NOT_ASSERTIONS = {
    exact_measured_output_bytes_required_to_match: true,
    prompt_template_applied: true,
    cache_mode: true,
    unmeasured_stock_filler_output_divergences: true,
    api_semantics: true,
    compared_exact_output_stock_samples: true,
    content_token_mismatches: true,
    terminal_stop_sequences_removed_when_present: true,
    token_comparison_skipped_for_output_difference: true,
    unique_decision_outputs: true,
    stock_required_memory_recall_success_rate: true
  };

  // A long string or array would blow out the row; show it truncated.
  function settingValue(v) {
    if (v === null || v === undefined) return EMPTY;
    var t = Array.isArray(v) ? v.length + ' recorded' : String(v);
    return t.length > 60 ? t.slice(0, 57) + '…' : t;
  }

  function renderChecks(data) {
    var el = document.getElementById('checkRows');
    if (!el) return;
    el.textContent = '';

    [['Verification', data.verification || {}],
     ['Fairness controls', data.fairness_controls || {}]].forEach(function (g) {
      var asserts = [], settings = [];
      Object.keys(g[1]).forEach(function (k) {
        (SETTINGS_NOT_ASSERTIONS[k] || typeof g[1][k] !== 'boolean'
          ? settings : asserts).push(k);
      });

      var h = document.createElement('h3');
      h.textContent = g[0];
      el.appendChild(h);

      var list = document.createElement('div');
      list.className = 'check-list';
      asserts.forEach(function (k) {
        var v = g[1][k];
        var state = v === true ? 'good' : (v === false ? 'bad' : 'neutral');
        var mark = v === true ? '✓' : (v === false ? '✗' : '—');
        var row = document.createElement('div');
        row.className = 'check-row';
        row.innerHTML = '<span class="chip ' + state + '">' + mark + '</span>' +
                        '<code>' + k + '</code>';
        list.appendChild(row);
      });
      settings.forEach(function (k) {
        var v = g[1][k];
        var shown = settingValue(v);
        var row = document.createElement('div');
        row.className = 'check-row';
        row.innerHTML = '<span class="chip neutral">set</span>' +
                        '<code>' + k + '</code>' +
                        '<span class="check-value">' + shown + '</span>';
        list.appendChild(row);
      });
      el.appendChild(list);
    });
  }

  // The narrative figures are derived from whatever receipt is loaded, so
  // swapping benchmarks.json can never leave prose describing a different run.
  // What the run actually asserts about DPM, rather than a fixed claim: a
  // --quick_smoke receipt records independent-store reproduction as false.
  function dpmRecallClause(data) {
    var v = data.verification || {};
    var recalled = v.dpm_all_required_memory_recalls_correct === true;
    var reproduced = v.independent_dpm_stores_reproduced_request_memory_output_and_tokens === true;
    if (recalled && reproduced) {
      return 'DPM returned it on all of them and reproduced the exact request, structured ' +
             'memory, output bytes and processed token IDs in independent stores.';
    }
    if (recalled) {
      return 'DPM returned it on all of them. This receipt does not record independent-store ' +
             'reproduction as passing, so that part is not claimed here.';
    }
    return 'This receipt does not record DPM recall as passing, so no correctness claim is ' +
           'made from it.';
  }

  function renderSummary(data, complete) {
    var box = document.getElementById('runSummary');
    if (!box) return;
    var title = box.querySelector('.callout-title');
    if (title) title.textContent = complete ? 'Published Run' : 'Partial Receipt';
    box.classList.toggle('warn', !complete);
    var cells = data.summary_by_cell || {};
    var ids = Object.keys(cells);
    if (!ids.length) return;

    var m = data.measurement || {};
    var secs = (data.scope && data.scope.actual_comparison_seconds) || 0;
    var model = ((data.artifacts || {}).model || {}).path || '';
    var modelName = model.split('/').pop().replace('.litertlm', '') || 'the model';

    var books = [], ratios = [], failedCells = [], totalS = 0, totalN = 0;
    ids.forEach(function (id) {
      var c = cells[id], lat = c.turn_latency_ms || {};
      var bk = (lat.dpm_minus_direct_full_replay || {}).median;
      if (typeof bk === 'number') books.push(bk);
      if (typeof lat.dpm_over_stock_median_ratio === 'number') {
        ratios.push(lat.dpm_over_stock_median_ratio);
      }
      var r = (c.stock_outcomes || {}).required_recall_correct;
      if (r && typeof r.success_rate === 'number') {
        // The rate the harness publishes counts recall checkpoints only;
        // including the remember turns would report a different denominator.
        if (RECALL_OPS[c.operation]) { totalS += r.successes; totalN += r.samples; }
        if (r.success_rate < 1) failedCells.push(cellTitle(id, c));
      }
    });

    var absMax = books.length ? Math.max.apply(null, books.map(Math.abs)) : null;
    var faster = books.filter(function (b) { return b < 0; }).length;

    document.getElementById('sumIntro').innerHTML =
      'The figures below come from a ' + (secs ? Math.round(secs) + '-second ' : '') +
      modelName + (m.backend ? ' ' + m.backend.toUpperCase() : '') + ' run across ' +
      ids.length + ' checkpoints.';

    document.getElementById('sumBookkeeping').textContent = absMax === null ? '' :
      'Holding full replay constant, durable DPM lands within about ' + absMax.toFixed(0) +
      ' ms of direct full replay, and on ' + faster + ' of ' + books.length +
      ' checkpoints it is faster.' +
      (ratios.length ? ' Against stock the ratio runs from ' + ratio(Math.min.apply(null, ratios)) +
        ' to ' + ratio(Math.max.apply(null, ratios)) + '.' : '');

    // Prefer the rate the receipt publishes over anything recomputed here.
    var published = (data.verification || {}).stock_required_memory_recall_success_rate;
    var pct = typeof published === 'number'
      ? Math.round(published * 100)
      : (totalN ? Math.round((totalS / totalN) * 100) : null);

    document.getElementById('sumRecall').textContent = !totalN ? '' :
      'Stock incremental returned the required fact on ' + totalS + ' of ' + totalN +
      ' recall samples (' + pct + '%)' +
      (failedCells.length
        ? ', with the failures concentrated in ' + failedCells.join(' and ') + '. '
        : '. ') +
      dpmRecallClause(data);

    var host = data.host || {};
    document.getElementById('sumHost').innerHTML =
      'Read the millisecond figures as a within-run comparison between arms, not a portable ' +
      'performance number. The receipt pins the model artifact by hash and both source revisions ' +
      'by commit, but its host record identifies only the platform (<code>' +
      (host.platform || 'unrecorded') + '</code>' +
      (host.logical_cpu_count ? ', ' + host.logical_cpu_count + ' logical CPUs' : '') +
      ') — not the processor generation, clock behaviour, or thermal profile. Ratios between the ' +
      'three arms on one machine carry over; the absolute latencies do not.';

    box.hidden = false;
  }

  function renderEnvironment(data) {
    var m = data.measurement || {};
    var art = (data.artifacts && data.artifacts.model) || {};
    var parts = [];
    if (m.backend) parts.push(m.backend);
    if (m.num_cpu_threads) parts.push(m.num_cpu_threads + ' threads');
    if (m.max_output_tokens) parts.push('max ' + m.max_output_tokens + ' tokens');
    // The runner writes this under scope, not measurement.
    var measured = (data.scope && data.scope.actual_comparison_seconds) ||
                   m.actual_comparison_seconds;
    if (measured) parts.push(Math.round(measured) + 's measured');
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

  var EXPECTED_SCHEMA = 'litert-lm-vs-litert-lmx-memory-benchmark';

  // The exact set the harness defines as EXPECTED_FULL_CELLS. A count alone
  // would accept a different six-checkpoint workload as this one.
  var EXPECTED_CELLS = [
    'fixed-memory/recall-after-1-turns',
    'fixed-memory/recall-after-8-turns',
    'growing-memory/remember-1-facts',
    'growing-memory/recall-1-facts',
    'growing-memory/remember-8-facts',
    'growing-memory/recall-8-facts'
  ];

  var RECALL_OPS = { recall_fixed_memory: true, recall_growing_memory: true };

  // A --quick_smoke receipt carries a subset of checkpoints and records
  // independent-store reproduction as false. Only a complete, passing run of
  // the expected schema clears the measurement-status notice.
  function hasCompleteRun(data) {
    if (data.schema !== EXPECTED_SCHEMA) return false;
    if (data.format_version !== 1) return false;
    if (data.status !== 'passed') return false;
    if ((data.measurement || {}).quick_smoke === true) return false;
    // The harness compares cell sets for equality, so a receipt carrying the
    // six expected IDs plus extras is a different workload, not this one.
    var present = Object.keys(data.summary_by_cell || {});
    if (present.length !== EXPECTED_CELLS.length) return false;
    var hasAll = EXPECTED_CELLS.every(function (id) {
      return present.indexOf(id) !== -1;
    });
    if (!hasAll) return false;
    var v = data.verification || {};
    return v.dpm_all_required_memory_recalls_correct === true &&
           v.independent_dpm_stores_reproduced_request_memory_output_and_tokens === true;
  }

  fetch('./assets/benchmarks.json')
    .then(function (r) {
      if (!r.ok) throw new Error('benchmarks.json returned ' + r.status);
      return r.json();
    })
    .then(function (data) {
      renderEnvironment(data);
      renderSummary(data, hasCompleteRun(data));
      renderCells(data);
      renderChecks(data);
      var banner = document.getElementById('data-state');
      if (banner && hasCompleteRun(data)) {
        banner.hidden = true;
      } else if (banner && Object.keys(data.summary_by_cell || {}).length) {
        // Partial data is shown, but not as a published result.
        banner.querySelector('p').innerHTML =
          '<b>This receipt is partial or did not pass.</b> Figures below are rendered ' +
          'from it, but it is not a complete published run: a full run carries ' +
          EXPECTED_CELLS.length + ' named checkpoints, <code>status: passed</code>, and DPM recall ' +
          'and independent-store reproduction both true.';
      }
    })
    .catch(function (err) {
      cellsEl.innerHTML = '<p class="bench-empty">Could not load ' +
        '<code>assets/benchmarks.json</code>: ' + String(err.message) + '</p>';
    });
})();
