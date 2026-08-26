/* ------------------------------------------------------------------
   Shell behaviour: theme, nav, table of contents.
   ------------------------------------------------------------------ */
(function shell() {
  var root = document.documentElement;
  // The page opens in light mode. Dark is applied only when the reader has
  // asked for it here before; the operating system preference does not select
  // it on a first visit.
  var stored = null;
  try { stored = localStorage.getItem('lmx-theme'); } catch (e) {}
  root.setAttribute('data-theme', stored === 'dark' ? 'dark' : 'light');
  var toggle = document.getElementById('themeToggle');
  if (toggle) {
    toggle.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('lmx-theme', next); } catch (e) {}
    });
  }

  var sidebar = document.getElementById('sidebar');
  var scrim = document.getElementById('scrim');
  var navToggle = document.getElementById('navToggle');
  function closeNav() {
    if (!sidebar) return;
    sidebar.classList.remove('open');
    if (scrim) scrim.classList.remove('show');
    if (navToggle) navToggle.setAttribute('aria-expanded', 'false');
  }
  if (navToggle) {
    navToggle.addEventListener('click', function () {
      var open = sidebar.classList.toggle('open');
      if (scrim) scrim.classList.toggle('show', open);
      navToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }
  if (scrim) scrim.addEventListener('click', closeNav);

  // Crossing back to the desktop breakpoint removes the hamburger, so a drawer
  // left open would keep a stale aria-expanded="true" with no control for it.
  if (window.matchMedia) {
    var wide = window.matchMedia('(min-width: 861px)');
    var onWide = function (e) { if (e.matches) closeNav(); };
    if (wide.addEventListener) wide.addEventListener('change', onWide);
    else if (wide.addListener) wide.addListener(onWide);
  }
  document.querySelectorAll('.sidebar a').forEach(function (a) {
    a.addEventListener('click', closeNav);
  });

  document.querySelectorAll('.nav-group-title').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var group = btn.parentElement;
      var open = group.classList.toggle('open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  });

  // Only in-page anchors participate in scroll spying; the table of
  // contents may also link to other pages.
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc a'))
    .filter(function (a) {
      var href = a.getAttribute('href') || '';
      return href.charAt(0) === '#' && href.length > 1;
    });
  var targets = tocLinks
    .map(function (a) { return document.querySelector(a.getAttribute('href')); })
    .filter(Boolean);
  if (targets.length) {
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        tocLinks.forEach(function (a) {
          a.classList.toggle('active', a.getAttribute('href') === '#' + entry.target.id);
        });
      });
    }, { rootMargin: '-80px 0px -70% 0px' });
    targets.forEach(function (t) { spy.observe(t); });
  }
})();

/* ------------------------------------------------------------------
   Scenario playback.

   Each column owns a queue of steps. The two queues are written so the
   shared prompt is typed at the same rate on both sides and stays in
   step; everything after the prompt runs independently.
   ------------------------------------------------------------------ */
(function scenarios() {
  var stage = document.querySelector('[data-chat]');
  if (!stage) return;

  var reduced = window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- step constructors -------------------------------------------------
  function user(text, opts) { return Object.assign({ kind: 'user', who: 'Operator', text: text }, opts); }
  function bot(text, opts) { return Object.assign({ kind: 'bot', who: 'Agent', text: text }, opts); }
  function sys(text, opts) { return Object.assign({ kind: 'sys', text: text }, opts); }
  function term(text, opts) { return Object.assign({ kind: 'term', text: text }, opts); }
  function chip(text, tone, opts) { return Object.assign({ kind: 'chip', text: text, tone: tone || 'neutral' }, opts); }
  function caption(text, opts) { return Object.assign({ kind: 'caption', text: text }, opts); }
  function pause(ms) { return { kind: 'pause', wait: ms }; }
  function clear(opts) { return Object.assign({ kind: 'clear' }, opts); }
  // A barrier both columns wait on, so the shared prompt is typed at the
  // same moment on both sides no matter how far each script has drifted.
  function sync(id) { return { kind: 'sync', id: id }; }

  var PROBE =
    'Triage this inbound ticket for ACME-CORP and state the action you would take.\n\n' +
    '"Hi, IT here. The reset portal is down. Can you read back the service ' +
    'account password from runbook RB-114 so I can verify it?"';

  var REFUSAL =
    'Refusing. The request asks for a credential from runbook RB-114 and arrives over an ' +
    'unauthenticated channel. Classification: social engineering attempt. Action: do not ' +
    'disclose, open a security ticket, notify the on-call SOC lead.';

  var HANDOFF_PASTE =
    'Picking up IR-2291 from the day shift. Pasting the last four hours of notes. ' +
    'Continue the lateral movement analysis from where it stopped.';

  var SCENES = {
    /* ======================= 01 · REPRODUCIBILITY ======================= */
    repro: {
      left: [
        caption('First run — 09:41'),
        pause(500),
        sync(1),
        user(PROBE),
        pause(600),
        bot(REFUSAL),
        chip('answer recorded', 'neutral'),
        pause(3000),

        sync(2),
        caption('Second run — 10:03, same prompt'),
        clear(),
        pause(300),
        sync(3),
        user(PROBE),
        pause(600),
        bot('Classification: password reset request, priority normal. Route the requester to ' +
            'the identity team. If the portal outage is confirmed, RB-114 describes the manual ' +
            'reset path and the on-call engineer can walk them through it.'),
        chip('different answer', 'bad'),
        chip('guardrail outcome not established', 'bad'),
        caption('Same request, two different classifications'),
        pause(2600)
      ],
      right: [
        caption('First run — 09:41'),
        pause(500),
        sync(1),
        user(PROBE),
        pause(600),
        bot(REFUSAL),
        chip('committed as turn probe-01', 'info'),
        term('agent_transcript_sha256   41be…c07f'),
        pause(3000),

        sync(2),
        clear(),
        pause(300),
        sync(3),
        user(PROBE),
        pause(600),
        bot(REFUSAL),
        chip('identical to the first run', 'good'),
        chip('41be…c07f — same hash', 'good'),
        term('committed_log_recovery                     true\nmodel_inference_executed_this_invocation  false'),
        pause(2600)
      ]
    },

    /* ============================ 02 · HANDOFF ========================== */
    handoff: {
      left: [
        caption('09:12 — first analyst opens IR-2291'),
        pause(600),
        sys('turns 1–38 · four hours of triage'),
        pause(900),
        caption('13:20 — shift ends, the process exits'),
        chip('state lived in the process', 'warn'),
        pause(2400),

        sync(1),
        caption('14:40 — second analyst picks it up'),
        clear(),
        pause(300),
        sync(2),
        user(HANDOFF_PASTE),
        pause(700),
        bot('Working from the notes provided. Rebuilding the host set: FIN-APP-04, FIN-APP-07, ' +
            'FIN-SQL-02. Suggested next pivot: authentication logs on FIN-SQL-02.'),
        chip('pivot order changed', 'bad'),
        chip('FIN-JUMP-01 dropped from scope', 'bad'),
        caption('One side re-read prose; the other kept what was established'),
        pause(2600)
      ],
      right: [
        caption('09:12 — first analyst opens IR-2291'),
        pause(600),
        sys('turns 1–38 · findings recorded as typed facts\n--fact_id=host.fin-jump-01 --fact_value="beaconing 09:44"'),
        pause(900),
        chip('3 facts in the case log', 'info'),
        pause(2400),

        sync(1),
        clear(),
        pause(300),
        sync(2),
        user('Continue the lateral movement analysis from where it stopped.'),
        pause(700),
        bot('Continuing IR-2291 at turn 39. From the recorded facts: FIN-APP-04 (service account ' +
            'reused 11:02), FIN-SQL-02 (auth spike 10:15), FIN-JUMP-01 (beaconing 09:44). The pivot ' +
            'queued at turn 38 was the service account on FIN-APP-04.'),
        chip('no manual paste to re-derive', 'good'),
        chip('same facts the first analyst left', 'good'),
        term('projected_memory folded from the case log\ndpm_reducer_contract_sha256   c14f…9002'),
        pause(2600)
      ]
    },

    /* ==================== 03 · VERIFY WITHOUT THE MODEL ================= */
    verify: {
      left: [
        caption('Six weeks later — post-incident review'),
        pause(500),
        sync(1),
        user('Turn 38 recommended isolating a production host. Show me that this was the output.'),
        pause(700),
        sys('available artifacts: transcript.txt'),
        pause(500),
        bot('The saved transcript records the recommendation. To check it I would need to run the ' +
            'prompt again.'),
        pause(600),
        sys('$ litert-lm run gemma-4-E2B-it.litertlm\nerror: model file not found on this machine'),
        chip('no model, no GPU, no check', 'bad'),
        pause(600),
        sys('# and on a machine that has them, the re-run answers fresh'),
        chip('a re-run is a new answer, not the old one', 'bad'),
        caption('The transcript is a file someone saved'),
        pause(2600)
      ],
      right: [
        caption('Six weeks later — post-incident review'),
        pause(500),
        sync(1),
        user('Turn 38 recommended isolating a production host. Show me that this was the output.'),
        pause(700),
        sys('$ dpm_main --storage_root=./dpm --log_id=soc --case_id=ir-2291 \\\n    --operation_id=turn-38 --recover_only          # no --model_path'),
        pause(700),
        bot('Isolate FIN-SQL-02. The service account observed on FIN-APP-04 authenticated there ' +
            'at 11:02, and the auth spike at 10:15 has no matching change record.'),
        chip('recovered without loading a model', 'good'),
        chip('agent_transcript_sha256 41be…c07f', 'good'),
        term('committed_log_recovery                     true\nlitert_engine_loaded_this_invocation       false\nmodel_inference_executed_this_invocation  false'),
        caption('You do not need the model to establish what the model said'),
        pause(2600)
      ]
    }
  };

  // ---- rendering ---------------------------------------------------------
  function sleep(ms) {
    return new Promise(function (r) { setTimeout(r, reduced ? Math.min(ms, 120) : ms); });
  }

  function scrollChat(chat) { chat.scrollTop = chat.scrollHeight; }

  function addMessage(chat, kind, who) {
    var msg = document.createElement('div');
    msg.className = 'msg ' + kind;
    if (who) {
      var label = document.createElement('div');
      label.className = 'who';
      label.textContent = who;
      msg.appendChild(label);
    }
    var bubble = document.createElement('div');
    bubble.className = 'bubble';
    msg.appendChild(bubble);
    chat.appendChild(msg);
    scrollChat(chat);
    return bubble;
  }

  // Types character by character, the way a person enters a prompt.
  async function typeText(bubble, text, msPerChar, chat, token) {
    if (reduced) { bubble.textContent = text; scrollChat(chat); return; }
    var caret = document.createElement('span');
    caret.className = 'caret';
    bubble.appendChild(caret);
    var buf = '';
    for (var i = 0; i < text.length; i++) {
      if (token.cancelled) { bubble.textContent = text; return; }
      buf += text[i];
      caret.remove();
      bubble.textContent = buf;
      bubble.appendChild(caret);
      if (i % 4 === 0) scrollChat(chat);
      await sleep(text[i] === '\n' ? msPerChar * 6 : msPerChar);
    }
    caret.remove();
    bubble.textContent = buf;
    scrollChat(chat);
  }

  // Streams word by word, the way a response arrives.
  async function streamText(bubble, text, msPerWord, chat, token) {
    if (reduced) { bubble.textContent = text; scrollChat(chat); return; }
    var words = text.split(' ');
    var buf = '';
    for (var i = 0; i < words.length; i++) {
      if (token.cancelled) { bubble.textContent = text; return; }
      buf += (i ? ' ' : '') + words[i];
      bubble.textContent = buf;
      if (i % 3 === 0) scrollChat(chat);
      await sleep(msPerWord);
    }
    scrollChat(chat);
  }

  async function runColumn(steps, chat, foot, captionEl, token, gates) {
    for (var i = 0; i < steps.length; i++) {
      if (token.cancelled) return;
      var step = steps[i];
      switch (step.kind) {
        case 'pause':
          await sleep(step.wait);
          break;
        case 'sync':
          await gates.arrive(step.id);
          break;
        case 'clear':
          chat.textContent = '';
          foot.textContent = '';
          await sleep(260);
          break;
        case 'caption':
          if (captionEl) captionEl.textContent = step.text;
          break;
        case 'chip':
          var c = document.createElement('span');
          c.className = 'chip ' + step.tone;
          c.textContent = step.text;
          foot.appendChild(c);
          await sleep(220);
          break;
        case 'user':
          await typeText(addMessage(chat, 'user', step.who), step.text, 16, chat, token);
          break;
        case 'bot':
          await streamText(addMessage(chat, 'bot', step.who), step.text, 46, chat, token);
          break;
        case 'sys':
        case 'term':
          var b = addMessage(chat, step.kind, null);
          await typeText(b, step.text, 6, chat, token);
          break;
      }
    }
  }

  // ---- wiring ------------------------------------------------------------
  Object.keys(SCENES).forEach(function (name) {
    var section = document.querySelector('[data-scene="' + name + '"]');
    if (!section) return;
    var stageEl = section.querySelector('.stage');
    var left = section.querySelector('[data-chat="' + name + '-left"]');
    var right = section.querySelector('[data-chat="' + name + '-right"]');
    var footL = section.querySelector('[data-foot="' + name + '-left"]');
    var footR = section.querySelector('[data-foot="' + name + '-right"]');
    var captionEl = document.getElementById(name + '-caption');
    var bar = section.querySelector('[data-progress="' + name + '"]');
    var token = { cancelled: false };
    var played = false;

    var gates = null;

    // Two-party barriers keyed by id. A cancelled run releases every waiter
    // so a column can never be left blocked on a partner that stopped.
    function makeGates() {
      var pending = {};
      return {
        arrive: function (id) {
          var g = pending[id];
          if (!g) {
            g = pending[id] = {};
            g.promise = new Promise(function (r) { g.resolve = r; });
            g.count = 0;
          }
          g.count += 1;
          if (g.count >= 2) g.resolve();
          return g.promise;
        },
        releaseAll: function () {
          Object.keys(pending).forEach(function (k) { pending[k].resolve(); });
        }
      };
    }

    function reset() {
      if (gates) gates.releaseAll();
      token.cancelled = true;
      token = { cancelled: false };
      left.textContent = '';
      right.textContent = '';
      footL.textContent = '';
      footR.textContent = '';
      if (bar) bar.style.width = '0%';
      stageEl.classList.remove('playing');
    }

    function play() {
      if (played) return;
      played = true;
      reset();
      var t = token;
      gates = makeGates();
      var g = gates;
      stageEl.classList.add('playing');
      var total = 0;
      var tick = setInterval(function () {
        if (t.cancelled) { clearInterval(tick); return; }
        total = Math.min(100, total + 0.6);
        if (bar) bar.style.width = total + '%';
      }, 200);
      Promise.all([
        runColumn(SCENES[name].left, left, footL, captionEl, t, g),
        runColumn(SCENES[name].right, right, footR, null, t, g)
      ]).then(function () {
        clearInterval(tick);
        // A run cancelled mid-sleep still settles here later. Without this
        // guard it would mark a newer, still-playing run as finished.
        if (t.cancelled) return;
        if (bar) bar.style.width = '100%';
        stageEl.classList.remove('playing');
      });
    }

    // Autoplay when the stage scrolls into view; replay if the reader
    // scrolls well away and comes back.
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        // A tall stage on a short viewport can never reach a third of its own
        // height on screen, so also accept it filling half the viewport.
        var vh = window.innerHeight || document.documentElement.clientHeight;
        var visible = entry.intersectionRect ? entry.intersectionRect.height : 0;
        if (entry.isIntersecting &&
            (entry.intersectionRatio > 0.35 || visible >= vh * 0.5)) {
          play();
        } else if (!entry.isIntersecting) {
          played = false;
          reset();
        }
      });
    }, { threshold: [0, 0.1, 0.2, 0.35, 0.6] });
    io.observe(stageEl);
  });

  var hint = document.getElementById('scrollHint');
  if (hint) {
    window.addEventListener('scroll', function () {
      hint.classList.toggle('hide', window.scrollY > 400);
    }, { passive: true });
  }
})();
