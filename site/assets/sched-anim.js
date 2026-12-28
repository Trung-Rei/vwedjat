// The scheduler animation of docs/architecture: one scenario per core scheduler, each step
// computed with the scheduler's own rules (src/scheduling/), and the call each layer makes,
// from the endpoint down to the ModelRunner.
(function () {
  "use strict";

  // ---------------------------------------------------------------- simulation

  // A request in a stage, as the Scheduler keeps it.
  function request(id, src) {
    return { id, src, pending: 0, past: 0, closed: false, phase: "prefill", lastStep: -1, gen: 0, done: false };
  }

  const byId = (a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

  // SimpleScheduler: closed requests in arrival order, each in full, until one does not fit.
  function selectSimple(reqs, p, notes) {
    const out = [];
    for (const r of reqs) {
      if (!r.closed) { notes.push(`${r.id}: its input is not complete yet`); continue; }
      if (out.length >= p.maxSeqs) break;
      const n = r.pending;
      if (out.length && !p.fits(out, r, n)) {
        notes.push(`${r.id} does not fit: the batch stops here, so ${r.id} runs first next step`);
        break;
      }
      out.push({ id: r.id, n, phase: "prefill" });
    }
    return out;
  }

  // the step of SessionScheduler and StreamingSimpleScheduler (round_robin.hpp)
  function selectRoundRobin(reqs, p, notes) {
    const ready = reqs.filter((r) => {
      const ok = p.isReady(r);
      if (!ok && !r.done && p.whyNotReady) notes.push(p.whyNotReady(r));
      return ok;
    });
    ready.sort((a, b) => p.before(a, b) || byId(a, b));
    const out = [];
    for (const r of ready) {
      if (out.length >= p.maxSeqs) { notes.push(`${r.id} is ready, but the batch is full: next step`); continue; }
      const decode = r.phase === "decode";
      const n = decode ? 1 : p.stepUnits(r);
      if (out.length && !p.fits(out, r, n)) {
        notes.push(p.whyNotFit ? p.whyNotFit(r, n, out) : `${r.id} does not fit: next step`);
        continue;
      }
      out.push({ id: r.id, n, phase: r.phase });
    }
    return out;
  }

  // OmniScheduler: one token for every decoding request, then chunked prefill.
  function selectOmni(reqs, p, notes) {
    let budget = p.budget;
    const out = [];
    for (const r of reqs) {
      if (r.phase === "decode" && budget > 0) { out.push({ id: r.id, n: 1, phase: "decode" }); budget -= 1; }
    }
    for (const r of reqs) {
      if (r.phase !== "prefill" || r.pending === 0) continue;
      if (budget <= 0) { notes.push(`${r.id}: no budget left this step`); continue; }
      const n = Math.min(r.pending, p.prefillChunk, budget);
      if (n < r.pending) notes.push(`${r.id}: ${n} of its ${r.pending} prompt tokens (prefill_chunk ${p.prefillChunk})`);
      out.push({ id: r.id, n, phase: "prefill" });
      budget -= n;
    }
    return out;
  }

  // Runs a scenario to the end and keeps every step: the requests after the input of that
  // step arrived, the batch picked, why, and the call of each layer.
  // the calls of `calls`, each marked with the way it goes: ↓ input, ↑ output
  function marked(calls, mark) {
    return Object.fromEntries(Object.keys(calls).map((k) => [k, { push: (s) => calls[k].push(`${mark} ${s}`) }]));
  }

  function simulate(sc) {
    const reqs = [];
    const find = (id) => reqs.find((r) => r.id === id);
    const frames = [];
    for (let t = 0; t < 40; t++) {
      const calls = { endpoint: [], client: [], coordinator: [], scheduler: [], runner: [] };
      for (const ev of sc.events(t)) {
        let r = find(ev.id);
        if (!r) { r = request(ev.id, ev.src); reqs.push(r); }
        r.pending += ev.n || 0;
        if (ev.close) r.closed = true;
        sc.callsIn(ev, r, marked(calls, "↓"));
      }
      const live = reqs.filter((r) => !r.done).sort(byId);
      if (!live.length && t > 0 && sc.events(t + 1).length === 0 && !sc.more(t)) break;
      const notes = [];
      const batch = sc.select(live, sc.params, notes);
      calls.scheduler.push(batch.length ? `next_batch() → ${batch.map((b) => `${b.id} ${label(sc, b)}`).join(" · ")}`
                                        : "next_batch() → nothing ready");
      if (batch.length) calls.runner.push(sc.runnerCall(batch));
      frames.push({ t, reqs: live.map((r) => Object.assign({}, r)), batch, notes, calls });

      // commit, as Scheduler::commit and update() do
      for (const b of batch) {
        const r = find(b.id);
        r.lastStep = t;
        if (b.phase === "prefill") { r.pending -= b.n; r.past += b.n; } else { r.gen += b.n; }
      }
      for (const b of batch) {
        const r = find(b.id);
        const ended = sc.ends(r, b);
        const up = marked(calls, "↑");
        if (ended) { r.done = true; sc.callsOut(r, up, true); continue; }
        if (r.phase === "prefill" && r.closed && r.pending === 0) {
          if (sc.decodes) r.phase = "decode"; else { r.done = true; sc.callsOut(r, up, true); continue; }
        }
        sc.callsOut(r, up, false, b);
      }
    }
    return frames;
  }

  function label(sc, b) {
    if (b.phase === "decode") return sc.decodeLabel || "decode";
    return `${b.n} ${sc.unit}`;
  }

  // ---------------------------------------------------------------- scenarios

  const SCENARIOS = [
    {
      key: "simple",
      tab: "SimpleScheduler",
      model: "Zipformer offline", stage: "encoder", cls: "ZipformerOfflineEncoderSimpleScheduler",
      intro: "Uploads come whole. A request runs once all its input is in, in arrival order, and a batch is bounded by its audio padded to the longest request (24 s here).",
      unit: "s",
      params: {
        maxSeqs: 4,
        fits(batch, r, n) {
          const longest = Math.max(n, ...batch.map((b) => b.n));
          return longest * (batch.length + 1) <= 24;
        },
      },
      select: selectSimple,
      decodes: false,
      events(t) {
        return ({
          0: [{ id: "A", src: "upload", n: 6, close: true }, { id: "B", src: "upload", n: 4, close: true }],
          1: [{ id: "C", src: "upload", n: 10, close: true }, { id: "D", src: "upload", n: 3, close: true },
              { id: "E", src: "upload", n: 8, close: true }],
          2: [{ id: "F", src: "upload", n: 5, close: true }],
        })[t] || [];
      },
      more: (t) => t < 2,
      callsIn(ev, r, c) {
        c.endpoint.push(`POST /v1/audio/transcriptions: ${ev.n} s (${r.id})`);
        c.client.push(`submit(${r.id})`);
        c.coordinator.push(`${r.id} → stage encoder`);
        c.scheduler.push(`submit() + push_input(${r.id}, ${ev.n}, close)`);
      },
      runnerCall(batch) {
        const longest = Math.max(...batch.map((b) => b.n));
        return `run_batch(${batch.length}): fbank + encoder, padded to ${longest} s = ${longest * batch.length} s`;
      },
      ends: () => false,
      callsOut(r, c) { c.coordinator.push(`encoder → decoder: frames of ${r.id}`); },
    },
    {
      key: "session",
      tab: "SessionScheduler",
      model: "Nemotron 3.5 ASR", stage: "features", cls: "NemotronFeaturesSessionScheduler",
      intro: "A microphone sends audio as it is spoken; an upload sends it all at once. This stage turns whatever has arrived into mel frames, for every stream with input, and does not wait for a full chunk. A flush ends a stream.",
      unit: "",
      decodeLabel: "flush",
      params: {
        maxSeqs: 4,
        isReady: (r) => r.phase === "decode" || r.pending > 0,
        whyNotReady: (r) => `${r.id} has no new audio`,
        stepUnits: (r) => r.pending,
        before: (a, b) => a.lastStep - b.lastStep,
        fits: () => true,
      },
      select: selectRoundRobin,
      decodes: true,
      events(t) {
        const ev = [];
        if (t <= 6) ev.push({ id: "A", src: "mic", n: 2, close: t === 6 });
        if (t === 1) ev.push({ id: "B", src: "upload", n: 10, close: true });
        if (t >= 2 && t <= 4) ev.push({ id: "C", src: "mic", n: 3, close: t === 4 });
        return ev;
      },
      more: (t) => t < 6,
      callsIn(ev, r, c) {
        if (r.src === "upload") {
          c.endpoint.push(`POST /v1/audio/transcriptions: ${ev.n} units (${r.id})`);
          c.client.push(`submit(${r.id})`);
        } else {
          const first = r.past === 0 && r.pending === ev.n;
          c.endpoint.push(`${first ? "WS /v1/realtime opened; " : ""}input_audio_buffer.append (${r.id})${ev.close ? ", then .commit" : ""}`);
          c.client.push(`${first ? `open_session() → ${r.id}; ` : ""}append_session(${r.id}, ${ev.n})${ev.close ? `; close_session(${r.id})` : ""}`);
        }
        c.coordinator.push(`${r.id}: ${ev.n} units → stage features`);
        c.scheduler.push(`push_input(${r.id}, ${ev.n}${ev.close ? ", close" : ""})`);
      },
      runnerCall(batch) {
        const n = batch.filter((b) => b.phase === "prefill").length, f = batch.length - n;
        return `run_batch: ${n ? `mel frames of ${n} stream${n > 1 ? "s" : ""}` : ""}${n && f ? ", " : ""}${f ? `${f} flush` : ""}`;
      },
      ends: (r, b) => b.phase === "decode",
      callsOut(r, c, done) { c.coordinator.push(`features → encoder: ${done ? `end of ${r.id}` : `mel frames of ${r.id}`}`); },
    },
    {
      key: "streaming",
      tab: "StreamingSimpleScheduler",
      model: "Nemotron 3.5 ASR", stage: "encoder", cls: "NemotronEncoderStreamingSimpleScheduler",
      intro: "Mel frames come from the features stage. A stream takes a place once it has a full chunk (4 here) and gives one chunk a step, because the next chunk needs the cache this one writes. The stream that ran longest ago goes first.",
      unit: "",
      decodeLabel: "flush",
      params: {
        maxSeqs: 2,
        isReady: (r) => r.phase === "decode" || r.pending >= 4 || (r.closed && r.pending > 0),
        whyNotReady: (r) => `${r.id} has ${r.pending} of a chunk of 4: it keeps its slot and waits`,
        stepUnits: (r) => Math.min(4, r.pending),
        before: (a, b) => a.lastStep - b.lastStep,
        fits: () => true,
      },
      select: selectRoundRobin,
      decodes: true,
      events(t) {
        const ev = [];
        if (t <= 5) ev.push({ id: "A", src: "mic", n: 2, close: t === 5 });
        if (t === 1) ev.push({ id: "B", src: "upload", n: 10, close: true });
        if (t >= 1 && t <= 4) ev.push({ id: "C", src: "mic", n: 3, close: t === 4 });
        return ev;
      },
      more: (t) => t < 5,
      callsIn(ev, r, c) {
        c.coordinator.push(`features → encoder: ${ev.n} units of ${r.id}${ev.close ? " (the last)" : ""}`);
        c.scheduler.push(`push_input(${r.id}, ${ev.n}${ev.close ? ", close" : ""})`);
      },
      runnerCall(batch) {
        const n = batch.filter((b) => b.phase === "prefill").length, f = batch.length - n;
        return `run_batch: ${n ? `${n} chunk${n > 1 ? "s" : ""} through the encoder cache` : ""}${n && f ? ", " : ""}${f ? `${f} flush` : ""}`;
      },
      ends: (r, b) => b.phase === "decode", // the runner ends the stream after the flush
      callsOut(r, c, done) { c.coordinator.push(`encoder → decoder: ${done ? `end of ${r.id}` : `frames of ${r.id}`}`); },
    },
    {
      key: "omni",
      tab: "OmniScheduler",
      model: "CosyVoice3", stage: "tts_engine", cls: "CosyVoice3TtsEngineOmniScheduler",
      intro: "The language model writes speech tokens one at a time. Each step every decoding request gets its next token first; what is left of the budget (6 here) prefills new prompts, at most 3 tokens each.",
      unit: "tok",
      decodeLabel: "+1 token",
      params: { budget: 6, prefillChunk: 3 },
      select: selectOmni,
      decodes: true,
      targets: { A: 4, B: 3, C: 3 },
      events(t) {
        return ({
          0: [{ id: "A", src: "speech", n: 5, close: true }],
          1: [{ id: "B", src: "speech", n: 7, close: true }],
          3: [{ id: "C", src: "speech", n: 2, close: true }],
        })[t] || [];
      },
      more: (t) => t < 3,
      callsIn(ev, r, c) {
        c.endpoint.push(`POST /v1/audio/speech (${r.id})`);
        c.client.push(`submit(${r.id})`);
        c.coordinator.push(`${r.id} → preprocessing → tts_engine: ${ev.n} text tokens`);
        c.scheduler.push(`push_input(${r.id}, ${ev.n}, close)`);
      },
      runnerCall(batch) {
        const d = batch.filter((b) => b.phase === "decode").length, pf = batch.length - d;
        return `run_batch: ${d ? `${d} decode` : ""}${d && pf ? ", " : ""}${pf ? `${pf} prefill` : ""}`;
      },
      ends(r) { return r.gen >= this.targets[r.id]; },
      callsOut(r, c, done, b) {
        if (b && b.phase === "decode" || done) c.coordinator.push(`tts_engine → vocoder: a speech token of ${r.id}${done ? " (the last)" : ""}`);
      },
    },
    {
      key: "vocoder",
      tab: "StreamingVocoderScheduler",
      model: "CosyVoice3", stage: "vocoder", cls: "CosyVoice3VocoderStreamingVocoderScheduler",
      intro: "Speech tokens come from the stage before, as the language model writes them. A request's first chunk is 2 tokens so that audio starts early, later ones 4, and requests with no audio out yet go first.",
      unit: "tok",
      params: {
        maxSeqs: 4,
        chunkOf: (r) => (r.past === 0 ? 2 : 4),
        isReady(r) { return r.pending >= this.chunkOf(r) || (r.closed && r.pending > 0); },
        whyNotReady(r) { return `${r.id} has ${r.pending} of the ${this.chunkOf(r)} tokens it needs`; },
        stepUnits(r) { return Math.min(this.chunkOf(r), r.pending); },
        before: (a, b) => ((a.past === 0) !== (b.past === 0) ? (a.past === 0 ? -1 : 1) : a.lastStep - b.lastStep),
        fits: () => true,
      },
      select: selectRoundRobin,
      decodes: false,
      events(t) {
        const ev = [];
        if (t <= 5) ev.push({ id: "A", src: "speech", n: t === 0 ? 1 : 2, close: t === 5 });
        if (t >= 2 && t <= 5) ev.push({ id: "B", src: "speech", n: 2, close: t === 5 });
        return ev;
      },
      more: (t) => t < 5,
      callsIn(ev, r, c) {
        if (r.past === 0 && r.pending === ev.n) {
          c.endpoint.push(`POST /v1/audio/speech (${r.id}), earlier`);
          c.client.push(`submit(${r.id}), earlier`);
        }
        c.coordinator.push(`tts_engine → vocoder: ${ev.n} tokens of ${r.id}${ev.close ? " (the last)" : ""}`);
        c.scheduler.push(`push_input(${r.id}, ${ev.n}${ev.close ? ", close" : ""})`);
      },
      runnerCall: (batch) => `run_batch(${batch.length}): flow + HiFT → audio`,
      ends: () => false,
      callsOut(r, c, done) {
        c.coordinator.push(`vocoder → ${r.id}: audio`);
        c.client.push(`recv(${r.id})`);
        c.endpoint.push(`audio chunk (${r.id})${done ? ", the last" : ""}`);
      },
    },
  ];

  // ---------------------------------------------------------------- drawing

  const LAYERS = [
    ["endpoint", "Endpoint", "HTTP, SSE, WebSocket"],
    ["client", "Client", "submit, sessions, recv"],
    ["coordinator", "Coordinator", "routes between stages"],
    ["scheduler", "Stage · Scheduler", "keeps requests, picks the batch"],
    ["runner", "ModelRunner", "runs the batch as ggml graphs"],
  ];

  const SRC = { mic: "microphone", upload: "upload", speech: "speech request" };

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function mount(root) {
    let sc = SCENARIOS[1], frames = simulate(sc), i = 0, hold = 0, visible = false;

    const tabs = el("div", "sa-tabs");
    tabs.setAttribute("role", "tablist");
    const head = el("div", "sa-head");
    const grid = el("div", "sa-grid");
    const layers = el("div", "sa-layers");
    const stage = el("div", "sa-stage");
    grid.append(layers, stage);
    const caption = el("div", "sa-caption");
    caption.setAttribute("aria-live", "polite");
    const progress = el("div", "sa-progress");
    progress.setAttribute("aria-hidden", "true");
    root.append(tabs, head, grid, caption, progress);

    for (const s of SCENARIOS) {
      const b = el("button", "sa-tab", s.tab);
      b.setAttribute("role", "tab");
      b.addEventListener("click", () => { sc = s; frames = simulate(s); i = 0; hold = 0; render(); });
      tabs.append(b);
    }

    function render() {
      const f = frames[i];
      [...tabs.children].forEach((b, k) => b.setAttribute("aria-selected", String(SCENARIOS[k] === sc)));
      head.replaceChildren();
      const id = el("div", "sa-id");
      id.append(el("span", "", `${sc.model} · stage `), el("code", "", sc.stage), el("span", "", " · "), el("code", "", sc.cls));
      head.append(id, el("p", "sa-intro", sc.intro));

      layers.replaceChildren();
      LAYERS.forEach(([key, name, role], k) => {
        const box = el("div", "sa-layer" + (f.calls[key].length ? " on" : ""));
        const top = el("div", "sa-layer-name");
        top.append(el("strong", "", name), el("span", "", role));
        box.append(top);
        const calls = el("div", "sa-calls");
        for (const c of f.calls[key].slice(0, 4)) calls.append(el("code", c[0] === "↑" ? "up" : "", c));
        if (!f.calls[key].length) calls.append(el("span", "sa-idle", "—"));
        box.append(calls);
        layers.append(box);
        if (k < LAYERS.length - 1) layers.append(el("div", "sa-arrow", "↓ ↑"));
      });

      stage.replaceChildren();
      stage.append(el("div", "sa-title", "Requests in the stage"));
      const picked = Object.fromEntries(f.batch.map((b) => [b.id, b]));
      for (const r of f.reqs) {
        const row = el("div", "sa-req");
        const name = el("div", "sa-req-name");
        name.append(el("strong", "", r.id), el("span", "", SRC[r.src] || r.src));
        const cells = el("div", "sa-cells");
        const b = picked[r.id];
        for (let k = 0; k < r.past; k++) cells.append(el("i", "done"));
        for (let k = 0; k < r.pending; k++) cells.append(el("i", b && b.phase === "prefill" && k < b.n ? "pick" : "pend"));
        if (sc.key === "omni") for (let k = 0; k < r.gen; k++) cells.append(el("i", "gen"));
        if (b && b.phase === "decode") cells.append(el("i", sc.key === "omni" ? "pick gen" : "pick flush"));
        const state = r.phase === "decode" ? (sc.key === "omni" ? "decoding" : "flushing")
                    : r.closed ? "input complete" : "input open";
        row.append(name, cells, el("span", "sa-state", state));
        stage.append(row);
      }
      if (!f.reqs.length) stage.append(el("div", "sa-idle", "no requests"));
      const batch = el("div", "sa-batch");
      batch.append(el("span", "sa-title", "Batch this step"));
      if (!f.batch.length) batch.append(el("span", "sa-idle", "empty: nothing is ready"));
      for (const it of f.batch) batch.append(el("span", "sa-chip", `${it.id} ${label(sc, it)}`.trim()));
      stage.append(batch);
      const legend = el("div", "sa-legend");
      [["done", "run"], ["pend", "waiting"], ["pick", "in this batch"]].concat(sc.key === "omni" ? [["gen", "generated"]] : [])
        .forEach(([c, t]) => { const s = el("span"); s.append(el("i", c), document.createTextNode(t)); legend.append(s); });
      stage.append(legend);

      caption.textContent = f.notes.length ? f.notes.join(". ") + "." : "Everything ready runs.";
      progress.replaceChildren(...frames.map((_, k) => el("i", k === i ? "on" : k < i ? "past" : "")));
    }

    // a step every 2.6 s while on screen; the last one stays twice as long, then it starts again
    setInterval(() => {
      if (!visible) return;
      if (i < frames.length - 1) i++;
      else if (++hold >= 2) { i = 0; hold = 0; }
      render();
    }, 2600);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((es) => { visible = es.some((e) => e.isIntersecting); }, { threshold: 0.3 }).observe(root);
    } else {
      visible = true;
    }
    render();
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", () => document.querySelectorAll("[data-sched-anim]").forEach(mount));
  }
  if (typeof module !== "undefined") module.exports = { SCENARIOS, simulate };
})();
