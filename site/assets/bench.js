/* ------------------------------------------------------------------
   Benchmarks page. Consumes the receipt emitted by
   runtime/benchmark/dpm_memory_benchmark.py verbatim (format_version 1).
   Any figure the receipt does not carry renders as an em dash.
   ------------------------------------------------------------------ */
(function benchmarks() {
  var cellsEl = document.getElementById('cellRows');
  if (!cellsEl) return;

  var EMPTY = '—';

  // The three configurations the harness runs, in the order the page reads
  // top to bottom. The keys are the ones the receipt uses.
  var CONFIGS = [
    { key: 'stock_incremental',      label: 'LiteRT-LM',                     cls: 'stock' },
    { key: 'lmx_direct_full_replay', label: 'LiteRT-LMx, no durable memory', cls: 'mid' },
    { key: 'lmx_dpm_durable',        label: 'LiteRT-LMx, durable memory',    cls: 'dpm' }
  ];

  // The two the charts compare: the unmodified runtime against this fork.
  var SERIES = [
    { key: 'stock_incremental', label: 'LiteRT-LM',  cls: 'stock' },
    { key: 'lmx_dpm_durable',   label: 'LiteRT-LMx', cls: 'lmx' }
  ];

  var CELL_LABELS = {
    remember_fact:        'Store a fact',
    recall_fixed_memory:  'Recall, memory unchanged',
    recall_growing_memory:'Recall, memory growing'
  };

  function ms(v) {
    return typeof v === 'number' ? v.toFixed(1) + ' ms' : EMPTY;
  }
  function msShort(v) {
    if (typeof v !== 'number') return EMPTY;
    return (v >= 1000 ? Math.round(v).toLocaleString('en-US') : v.toFixed(0)) + ' ms';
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
  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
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
  // depends on. Order by scenario, then position along the axis, then
  // store-before-recall.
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

  /* ---------------- latency charts ----------------
     One small multiple per scenario, all three on a shared y scale so the
     panels can be read against each other. */

  var CHARTS = [
    { scenario: 'fixed-memory',   operation: 'recall_fixed_memory',
      title: 'Recall After More Turns',
      sub: 'One stored fact, a longer conversation' },
    { scenario: 'growing-memory', operation: 'recall_growing_memory',
      title: 'Recall With More Facts Stored',
      sub: 'More structured memory to read back' },
    { scenario: 'growing-memory', operation: 'remember_fact',
      title: 'Storing a New Fact',
      sub: 'The turn that writes a fact' }
  ];

  var AXIS_NAMES = {
    prior_committed_turns: 'prior committed turns',
    fact_count: 'facts stored'
  };

  function niceMax(v) {
    if (!(v > 0)) return 1;
    var mag = Math.pow(10, Math.floor(Math.log10(v)));
    var steps = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10];
    for (var i = 0; i < steps.length; i++) {
      if (steps[i] * mag >= v) return steps[i] * mag;
    }
    return 10 * mag;
  }

  // Collect the points for one panel: the cells that share a scenario and an
  // operation, ordered along their axis.
  function panelPoints(byCell, spec) {
    var pts = [];
    Object.keys(byCell).forEach(function (id) {
      var c = byCell[id] || {};
      if (id.split('/')[0] !== spec.scenario) return;
      if (c.operation !== spec.operation) return;
      var lat = c.turn_latency_ms || {};
      var recall = (c.stock_outcomes || {}).required_recall_correct;
      pts.push({
        id: id,
        x: Number(c.axis_value),
        axisName: c.axis_name,
        values: SERIES.map(function (s) {
          return lat[s.key] ? lat[s.key].median : undefined;
        }),
        // A configuration that did not return the required fact here is not
        // doing the same work, so its point is drawn hollow and called out.
        stockMissed: !!(recall && typeof recall.success_rate === 'number' &&
                        recall.success_rate < 1),
        stockRecall: recall || null
      });
    });
    return pts.filter(function (p) { return !isNaN(p.x); })
              .sort(function (a, b) { return a.x - b.x; });
  }

  function chartSvg(pts, yMax, showNames) {
    var W = 346, H = 214, mT = 16, mR = 66, mB = 34, mL = 48;
    var pw = W - mL - mR, ph = H - mT - mB;
    var xs = pts.map(function (p) { return p.x; });
    var xMin = Math.min.apply(null, xs), xMax = Math.max.apply(null, xs);
    var span = xMax - xMin || 1;
    var px = function (x) { return mL + (xMax === xMin ? pw / 2 : ((x - xMin) / span) * pw); };
    var py = function (v) { return mT + ph - (v / yMax) * ph; };

    var out = ['<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" ' +
               'aria-label="Median turn latency for LiteRT-LM and LiteRT-LMx">'];

    // Recessive grid, solid hairlines.
    var ticks = [0, yMax / 2, yMax];
    ticks.forEach(function (t) {
      var y = py(t);
      out.push('<line class="chart-grid-line" x1="' + mL + '" y1="' + y.toFixed(1) +
               '" x2="' + (mL + pw) + '" y2="' + y.toFixed(1) + '"/>');
      out.push('<text class="chart-tick y" x="' + (mL - 8) + '" y="' + (y + 3.5).toFixed(1) +
               '">' + Math.round(t).toLocaleString('en-US') + '</text>');
    });
    out.push('<line class="chart-axis" x1="' + mL + '" y1="' + mT + '" x2="' + mL +
             '" y2="' + (mT + ph) + '"/>');

    pts.forEach(function (p) {
      var x = px(p.x);
      out.push('<text class="chart-tick x" x="' + x.toFixed(1) + '" y="' + (mT + ph + 15) +
               '">' + p.x + '</text>');
    });
    var axisLabel = AXIS_NAMES[pts[0].axisName] ||
                    String(pts[0].axisName || '').replace(/_/g, ' ');
    out.push('<text class="chart-axis-name" x="' + (mL + pw / 2).toFixed(1) + '" y="' +
             (H - 4) + '">' + esc(axisLabel) + '</text>');

    // Crosshair, revealed on hover or keyboard focus.
    out.push('<line class="chart-crosshair" x1="0" y1="' + mT + '" x2="0" y2="' +
             (mT + ph) + '"/>');

    SERIES.forEach(function (s, si) {
      var drawn = pts.filter(function (p) { return typeof p.values[si] === 'number'; });
      if (!drawn.length) return;
      var d = drawn.map(function (p, i) {
        return (i ? 'L' : 'M') + px(p.x).toFixed(1) + ' ' + py(p.values[si]).toFixed(1);
      }).join(' ');
      out.push('<path class="chart-line ' + s.cls + '" d="' + d + '"/>');
      drawn.forEach(function (p) {
        var hollow = s.key === 'stock_incremental' && p.stockMissed;
        out.push('<circle class="chart-dot ' + s.cls + (hollow ? ' unmatched' : '') +
                 '" cx="' + px(p.x).toFixed(1) + '" cy="' + py(p.values[si]).toFixed(1) +
                 '" r="4"/>');
      });
    });

    // Selective direct labels: the endpoint of each line, never every point.
    var ends = SERIES.map(function (s, si) {
      var drawn = pts.filter(function (p) { return typeof p.values[si] === 'number'; });
      if (!drawn.length) return null;
      var last = drawn[drawn.length - 1];
      return { s: s, v: last.values[si], x: px(last.x), y: py(last.values[si]) };
    }).filter(Boolean);
    if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 13) {
      var lo = ends[0].y < ends[1].y ? ends[0] : ends[1];
      var hi = lo === ends[0] ? ends[1] : ends[0];
      lo.y -= 6; hi.y += 7;
    }
    ends.forEach(function (e) {
      var tx = (e.x + 9).toFixed(1);
      if (showNames) {
        out.push('<text class="chart-endlabel" x="' + tx + '" y="' + (e.y - 4).toFixed(1) +
                 '">' + e.s.label + '</text>');
        out.push('<text class="chart-endlabel" x="' + tx + '" y="' + (e.y + 7).toFixed(1) +
                 '">' + msShort(e.v) + '</text>');
      } else {
        out.push('<text class="chart-endlabel" x="' + tx + '" y="' + (e.y + 3.5).toFixed(1) +
                 '">' + msShort(e.v) + '</text>');
      }
    });

    // Hit areas are a full-height band per x position, well past the 4px dot.
    pts.forEach(function (p, i) {
      var x = px(p.x);
      var left = i === 0 ? mL : (px(pts[i - 1].x) + x) / 2;
      var right = i === pts.length - 1 ? mL + pw : (px(pts[i + 1].x) + x) / 2;
      out.push('<rect class="chart-hit" x="' + left.toFixed(1) + '" y="' + mT +
               '" width="' + Math.max(right - left, 24).toFixed(1) + '" height="' + ph +
               '" tabindex="0" data-i="' + i + '" data-x="' + x.toFixed(1) + '"></rect>');
    });

    out.push('</svg>');
    return out.join('');
  }

  var tip = null;
  function ensureTip() {
    if (!tip) {
      tip = document.createElement('div');
      tip.className = 'chart-tip';
      tip.setAttribute('role', 'status');
      document.body.appendChild(tip);
    }
    return tip;
  }
  function hideTip() { if (tip) tip.classList.remove('show'); }

  function showTip(anchor, point, spec) {
    var t = ensureTip();
    var axis = AXIS_NAMES[point.axisName] ||
               String(point.axisName || '').replace(/_/g, ' ');
    var rows = SERIES.map(function (s, si) {
      return '<div class="tip-row"><i class="' + s.cls + '"></i>' + s.label +
             ' <b>' + ms(point.values[si]) + '</b></div>';
    }).join('');
    var note = '';
    if (point.stockMissed && point.stockRecall) {
      note = '<div class="tip-note">LiteRT-LM returned the required fact on ' +
             point.stockRecall.successes + ' of ' + point.stockRecall.samples +
             ' samples here, so the two are not doing the same work.</div>';
    }
    t.innerHTML = '<div class="tip-head">' + esc(spec.title) + ' · ' +
                  esc(axis) + ' ' + point.x + '</div>' + rows + note;
    t.classList.add('show');
    var tr = t.getBoundingClientRect();
    var left = Math.min(Math.max(8, anchor.x - tr.width / 2),
                        window.innerWidth - tr.width - 8);
    var top = anchor.y - tr.height - 14;
    if (top < 8) top = anchor.y + 18;
    t.style.left = left + 'px';
    t.style.top = top + 'px';
  }

  function renderCharts(data) {
    var host = document.getElementById('latencyCharts');
    if (!host) return;
    var byCell = data.summary_by_cell || {};
    var panels = CHARTS.map(function (spec) {
      return { spec: spec, pts: panelPoints(byCell, spec) };
    }).filter(function (p) { return p.pts.length; });

    host.textContent = '';
    if (!panels.length) {
      var empty = document.createElement('p');
      empty.className = 'bench-empty';
      empty.textContent = 'No run recorded yet, so there is nothing to plot. ' +
        'Paste a receipt from dpm_memory_benchmark.py into assets/benchmarks.json.';
      host.appendChild(empty);
      return;
    }

    // One shared y scale across the panels.
    var all = [];
    panels.forEach(function (p) {
      p.pts.forEach(function (pt) {
        pt.values.forEach(function (v) { if (typeof v === 'number') all.push(v); });
      });
    });
    var yMax = niceMax(Math.max.apply(null, all));

    var legend = document.createElement('div');
    legend.className = 'chart-legend';
    legend.innerHTML = SERIES.map(function (s) {
      return '<span><i class="' + s.cls + '"></i>' + s.label + '</span>';
    }).join('') + '<span>Median turn latency, milliseconds. Lower is faster.</span>';
    host.appendChild(legend);

    var grid = document.createElement('div');
    grid.className = 'chart-grid';
    var anyMissed = false;

    panels.forEach(function (p, pi) {
      var card = document.createElement('div');
      card.className = 'chart-card';
      card.innerHTML =
        '<p class="chart-title">' + esc(p.spec.title) + '</p>' +
        '<p class="chart-sub">' + esc(p.spec.sub) + '</p>' +
        chartSvg(p.pts, yMax, pi === 0);
      p.pts.forEach(function (pt) { if (pt.stockMissed) anyMissed = true; });

      var cross = card.querySelector('.chart-crosshair');
      var hitRects = Array.prototype.slice.call(card.querySelectorAll('.chart-hit'));

      function activate(i, anchor) {
        var hit = hitRects[i];
        if (!hit) return;
        if (cross) {
          cross.setAttribute('x1', hit.getAttribute('data-x'));
          cross.setAttribute('x2', hit.getAttribute('data-x'));
        }
        card.classList.add('hovered');
        showTip(anchor, p.pts[i], p.spec);
      }
      function clear() { card.classList.remove('hovered'); hideTip(); }

      // Pointer tracking lives on the card rather than on the SVG bands:
      // boundary events on an SVG child are not dispatched consistently, and
      // the whole card is a comfortably large target either way.
      card.addEventListener('mousemove', function (ev) {
        var best = 0, bestD = Infinity;
        hitRects.forEach(function (hit, i) {
          var r = hit.getBoundingClientRect();
          var d = Math.abs((r.left + r.width / 2) - ev.clientX);
          if (d < bestD) { bestD = d; best = i; }
        });
        activate(best, { x: ev.clientX, y: ev.clientY });
      });
      card.addEventListener('mouseleave', clear);

      // Keyboard reaches the same values through the focusable bands.
      hitRects.forEach(function (hit, i) {
        hit.addEventListener('focus', function () {
          var r = hit.getBoundingClientRect();
          activate(i, { x: r.left + r.width / 2, y: r.top + r.height / 2 });
        });
        hit.addEventListener('blur', clear);
      });
      grid.appendChild(card);
    });
    host.appendChild(grid);

    if (anyMissed) {
      var foot = document.createElement('p');
      foot.className = 'chart-foot';
      foot.textContent = 'A hollow marker means that configuration did not return ' +
        'the required fact at that point, so its latency there is not a like-for-like ' +
        'comparison. Every plotted value is listed in the table below.';
      host.appendChild(foot);
    }

    renderChartTable(panels);
  }

  // The table twin: every plotted value in text, so nothing is reachable only
  // by hovering a line.
  function renderChartTable(panels) {
    var el = document.getElementById('chartTable');
    if (!el) return;
    var rows = '';
    panels.forEach(function (p) {
      p.pts.forEach(function (pt) {
        var axis = AXIS_NAMES[pt.axisName] ||
                   String(pt.axisName || '').replace(/_/g, ' ');
        var a = pt.values[0], b = pt.values[1];
        var diff = (typeof a === 'number' && typeof b === 'number')
          ? ratio(b / a) : EMPTY;
        rows += '<tr><td>' + esc(p.spec.title) + '</td><td>' + esc(axis) + ' ' + pt.x +
                '</td><td>' + ms(a) + (pt.stockMissed ? ' *' : '') +
                '</td><td>' + ms(b) + '</td><td>' + diff + '</td></tr>';
      });
    });
    el.innerHTML =
      '<table class="api-table"><thead><tr>' +
      '<th>Chart</th><th>Point</th><th>LiteRT-LM</th><th>LiteRT-LMx</th>' +
      '<th>LiteRT-LMx ÷ LiteRT-LM</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<p class="chart-foot">* LiteRT-LM did not return the required fact at this ' +
      'point, so the ratio beside it is not a like-for-like comparison.</p>';
  }

  // Bars are drawn against the slowest configuration in the row, so a row with
  // no data draws nothing rather than a misleading full bar.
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
      var medians = CONFIGS.map(function (a) {
        return lat[a.key] ? lat[a.key].median : undefined;
      });
      var w = widths(medians);

      var block = document.createElement('div');
      block.className = 'cell-block';

      // A ratio against a configuration that did not return the required fact
      // is not a direct comparison, so the cell reports the recall outcome.
      var recall = (cell.stock_outcomes || {}).required_recall_correct;
      var stockFailed = recall && typeof recall.success_rate === 'number' &&
                        recall.success_rate < 1;
      var ratioText = '';
      if (typeof lat.dpm_over_stock_median_ratio === 'number') {
        ratioText = stockFailed
          ? '<span class="cell-ratio warned">LiteRT-LMx ' +
            ratio(lat.dpm_over_stock_median_ratio) + ' LiteRT-LM (recall failed)</span>'
          : '<span class="cell-ratio">LiteRT-LMx ' +
            ratio(lat.dpm_over_stock_median_ratio) + ' LiteRT-LM</span>';
      }
      var head = document.createElement('div');
      head.className = 'cell-head';
      head.innerHTML = '<span class="cell-name">' + cellTitle(id, cell) + '</span>' + ratioText;
      block.appendChild(head);

      if (recall && typeof recall.success_rate === 'number') {
        var note2 = document.createElement('div');
        note2.className = 'cell-outcome ' + (stockFailed ? 'bad' : 'good');
        note2.textContent = stockFailed
          ? 'LiteRT-LM returned the required fact on ' + recall.successes + ' of ' +
            recall.samples + ' samples at this checkpoint (' +
            Math.round(recall.success_rate * 100) + '%). LiteRT-LMx returned it on all ' +
            'samples. The two did not produce the same outcome, so the timings below ' +
            'are not directly comparable.'
          : 'Both returned the required fact on all ' + recall.samples + ' samples.';
        block.appendChild(note2);
      }

      CONFIGS.forEach(function (a, i) {
        var row = document.createElement('div');
        row.className = 'arm-row';
        row.innerHTML =
          '<span class="arm-label">' + a.label + '</span>' +
          '<span class="arm-bar"><i class="' + a.cls + '" style="width:' + w[i] + '%"></i></span>' +
          '<span class="arm-value">' + ms(medians[i]) + '</span>';
        block.appendChild(row);
      });

      // The interesting delta: what the durable memory work costs once the
      // same full replay is held constant.
      var extra = document.createElement('div');
      extra.className = 'cell-extra';
      var shape = cell.memory_and_replay_shape || {};
      var dur = cell.durability_latency || {};
      var recov = dur.recover_committed_without_model_ms;
      extra.innerHTML =
        '<span>durable memory work <b>' +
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
                        '<span class="check-value">' + esc(shown) + '</span>';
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
      renderCharts(data);
      renderCells(data);
      renderChecks(data);
      var banner = document.getElementById('data-state');
      if (banner && hasCompleteRun(data)) {
        banner.hidden = true;
      } else if (banner && Object.keys(data.summary_by_cell || {}).length) {
        // Partial data is shown, but not as a finished result.
        banner.querySelector('p').innerHTML =
          '<b>This receipt is partial or did not pass.</b> Figures below are rendered ' +
          'from it, but it is not a complete run: a full run carries ' +
          EXPECTED_CELLS.length + ' named checkpoints, <code>status: passed</code>, and ' +
          'both the recall and independent-store reproduction checks true.';
      }
    })
    .catch(function (err) {
      cellsEl.innerHTML = '<p class="bench-empty">Could not load ' +
        '<code>assets/benchmarks.json</code>: ' + esc(err.message) + '</p>';
    });
})();
