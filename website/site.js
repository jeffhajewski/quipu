(function () {
  "use strict";

  /* ---------- The memory graph ---------- */

  const NS = "http://www.w3.org/2000/svg";
  const graph = document.getElementById("graph");

  if (graph) {
    const messages = [
      { id: "m1", date: "11 Jan", text: "Ran 5 km this morning, then coffee at Otto's." },
      { id: "m2", date: "25 Jan", text: "Did the Sunday run, 6 km. Otto's after, as always." },
      { id: "m3", date: "8 Feb", text: "8 km today! Skipped the coffee, I had to get home." },
      { id: "m4", date: "3 Mar", text: "I've switched my long run to Saturdays." },
      { id: "m5", date: "14 Mar", text: "Signed up for the Lakefront 10K on May 10." },
      { id: "m6", date: "2 May", text: "My knee is sore. I'm dropping out of the 10K." },
    ];
    const facts = [
      { id: "f1", from: "m1", label: "Ran 5 km", km: 5, coffee: true, text: "The user ran 5 km on 11 January and had coffee at Otto's afterwards." },
      { id: "f2", from: "m2", label: "Ran 6 km", km: 6, coffee: true, text: "The user ran 6 km on 25 January and had coffee at Otto's afterwards." },
      { id: "f3", from: "m3", label: "Ran 8 km", km: 8, coffee: false, text: "The user ran 8 km on 8 February and skipped the coffee." },
      { id: "f4", from: "m4", label: "Moved to Saturdays", text: "From 3 March the user's long run is on Saturday. Sunday stays in the record as the earlier day." },
      { id: "f5", from: "m5", label: "Entered the 10K", text: "The user plans to run the Lakefront 10K on 10 May." },
      { id: "f6", from: "m6", label: "Withdrew", text: "On 2 May the user withdrew from the Lakefront 10K because of a sore knee. The earlier plan stays in the record as history." },
    ];
    const forgotten = new Set();
    let selected = "p1";

    const liveFacts = (ids) => facts.filter((f) => ids.includes(f.id) && !forgotten.has(f.from));
    const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");

    // Threads, patterns and summaries are computed from the facts that remain.
    const derived = [
      {
        id: "t1", layer: "thread", label: "Long runs", span: [1, 4], members: ["f1", "f2", "f3", "f4"], over: [],
        text(fs) {
          const runs = fs.filter((f) => f.km);
          const day = fs.some((f) => f.id === "f4") ? "The long run is now on Saturday." : "";
          if (!runs.length) return day;
          const kms = runs.map((f) => f.km);
          const range = runs.length > 1 ? ", from " + Math.min(...kms) + " to " + Math.max(...kms) + " km" : " of " + kms[0] + " km";
          return (plural(runs.length, "long run") + range + ". " + day).trim();
        },
      },
      {
        id: "t2", layer: "thread", label: "Lakefront 10K", span: [5, 6], members: ["f5", "f6"], over: [],
        text(fs) {
          const plan = fs.some((f) => f.id === "f5");
          if (fs.some((f) => f.id === "f6")) return "Withdrawn on 2 May with a sore knee" + (plan ? ". It had been planned for 10 May." : ".");
          return "Planned for 10 May.";
        },
      },
      {
        id: "p1", layer: "pattern", label: "Coffee after runs", span: [1, 3], members: ["f1", "f2", "f3"], over: ["t1"], needs: 2,
        text(fs) {
          return "Coffee at Otto's followed " + fs.filter((f) => f.coffee).length + " of " + plural(fs.length, "long run") + ".";
        },
      },
      {
        id: "s1", layer: "pattern", label: "Running summary", span: [4, 6], members: ["f1", "f2", "f3", "f4", "f5", "f6"], over: ["t1", "t2"],
        text(fs) {
          return derived.slice(0, 2).map((t) => {
            const own = fs.filter((f) => t.members.includes(f.id));
            return own.length ? t.label + ": " + t.text(own) : "";
          }).filter(Boolean).join(" ");
        },
      },
    ];

    const layers = [
      { name: "Patterns and summaries", kind: "pattern" },
      { name: "Threads", kind: "thread" },
      { name: "Facts", kind: "fact" },
      { name: "Original messages", kind: "message" },
    ];
    const kindName = { pattern: "Derived from the facts below", thread: "Thread of related facts", fact: "Fact", message: "Original message" };

    const svg = document.getElementById("edges");
    const evidence = document.getElementById("evidence");
    const restore = document.getElementById("restore");
    const buttons = {};

    const alive = (id) => {
      if (id[0] === "m") return !forgotten.has(id);
      if (id[0] === "f") return !forgotten.has(facts.find((f) => f.id === id).from);
      const d = derived.find((x) => x.id === id);
      return liveFacts(d.members).length >= (d.needs || 1);
    };
    // Everything a node rests on, down to the messages.
    const support = (id) => {
      if (id[0] === "m") return [id];
      if (id[0] === "f") return [id, facts.find((f) => f.id === id).from];
      const d = derived.find((x) => x.id === id);
      const fs = liveFacts(d.members);
      return [id, ...d.over.filter(alive), ...fs.map((f) => f.id), ...fs.map((f) => f.from)];
    };
    // Everything built on a node.
    const dependents = (id) => [...facts.map((f) => f.id), ...derived.map((d) => d.id)]
      .filter((other) => other !== id && alive(other) && support(other).includes(id));

    const edges = [];
    facts.forEach((f) => edges.push([f.id, f.from]));
    derived.forEach((d) => (d.over.length ? d.over : d.members).forEach((lower) => edges.push([d.id, lower])));

    layers.forEach((layer) => {
      const row = document.createElement("div");
      row.className = "layer layer-" + layer.kind;
      const name = document.createElement("p");
      name.className = "layer-name";
      name.textContent = layer.name;
      const nodes = document.createElement("div");
      nodes.className = "layer-nodes";
      const items = layer.kind === "message" ? messages.map((m, i) => ({ id: m.id, label: m.date, span: [i + 1, i + 1] }))
        : layer.kind === "fact" ? facts.map((f, i) => ({ id: f.id, label: f.label, span: [i + 1, i + 1] }))
        : derived.filter((d) => d.layer === layer.kind);
      items.forEach((item) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "node";
        b.style.gridColumn = item.span[0] + " / " + (item.span[1] + 1);
        b.dataset.label = item.label;
        b.addEventListener("click", () => { selected = item.id; render(); });
        buttons[item.id] = b;
        nodes.appendChild(b);
      });
      row.append(name, nodes);
      graph.appendChild(row);
    });

    function drawEdges(lit) {
      const box = graph.getBoundingClientRect();
      svg.textContent = "";
      svg.setAttribute("viewBox", "0 0 " + box.width + " " + box.height);
      edges.forEach(([upper, lower]) => {
        if (!alive(upper) || !alive(lower)) return;
        const a = buttons[upper].getBoundingClientRect();
        const b = buttons[lower].getBoundingClientRect();
        const x1 = Math.min(Math.max(b.left + b.width / 2, a.left + 14), a.right - 14) - box.left;
        const y1 = a.bottom - box.top;
        const x2 = b.left + b.width / 2 - box.left;
        const y2 = b.top - box.top;
        const mid = (y1 + y2) / 2;
        const path = document.createElementNS(NS, "path");
        path.setAttribute("d", "M" + x1 + "," + y1 + " C" + x1 + "," + mid + " " + x2 + "," + mid + " " + x2 + "," + y2);
        path.setAttribute("class", "edge" + (lit.has(upper) && lit.has(lower) ? " is-lit" : ""));
        svg.appendChild(path);
      });
    }

    function describe(id) {
      if (id[0] === "m") return "“" + messages.find((m) => m.id === id).text + "”";
      if (id[0] === "f") return facts.find((f) => f.id === id).text;
      const d = derived.find((x) => x.id === id);
      return d.text(liveFacts(d.members));
    }

    function drawEvidence() {
      evidence.textContent = "";
      if (!selected || !alive(selected)) {
        const p = document.createElement("p");
        p.className = "evidence-empty";
        p.textContent = "Pick a node to see what it says and the messages behind it.";
        evidence.appendChild(p);
        return;
      }
      const kind = selected[0] === "m" ? "message" : selected[0] === "f" ? "fact" : derived.find((d) => d.id === selected).layer;
      const head = document.createElement("p");
      head.className = "evidence-kind";
      head.textContent = kindName[kind];
      const body = document.createElement("blockquote");
      body.textContent = describe(selected);
      const meta = document.createElement("p");
      meta.className = "evidence-meta";
      const dates = support(selected).filter((x) => x[0] === "m").map((x) => messages.find((m) => m.id === x).date);
      if (kind === "message") {
        const n = dependents(selected).length;
        meta.textContent = "Sent on " + dates[0] + ". " + (n === 1 ? "1 memory is" : n + " memories are") + " built on it.";
      } else {
        meta.textContent = "Rests on the " + (dates.length === 1 ? "message" : "messages") + " of " + dates.join(", ") + ".";
      }
      evidence.append(head, body, meta);
      if (kind === "message") {
        const forget = document.createElement("button");
        forget.type = "button";
        forget.className = "link-button";
        forget.textContent = "Forget this message";
        forget.addEventListener("click", () => {
          forgotten.add(selected);
          selected = null;
          render();
        });
        evidence.appendChild(forget);
      }
    }

    function render() {
      const lit = new Set(selected && alive(selected) ? [...support(selected), ...dependents(selected)] : []);
      Object.keys(buttons).forEach((id) => {
        const b = buttons[id];
        const here = alive(id);
        b.disabled = !here;
        b.textContent = here ? b.dataset.label : id[0] === "m" ? "Forgotten" : "Removed";
        b.classList.toggle("is-gone", !here);
        b.classList.toggle("is-selected", id === selected && here);
        b.classList.toggle("is-dim", here && lit.size > 0 && !lit.has(id));
        b.setAttribute("aria-pressed", id === selected && here);
      });
      restore.hidden = forgotten.size === 0;
      drawEdges(lit);
      drawEvidence();
    }

    restore.addEventListener("click", () => {
      forgotten.clear();
      render();
    });
    if (window.ResizeObserver) new ResizeObserver(() => render()).observe(graph);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render);
    render();
  }

  /* ---------- Quickstart tabs ---------- */

  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const show = (tab) => {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", on);
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => show(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      const next = tabs[(i + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      show(next);
      next.focus();
    });
  });

  const copy = document.getElementById("copy");
  if (copy && navigator.clipboard) {
    copy.addEventListener("click", () => {
      const panel = document.querySelector('[role="tabpanel"]:not([hidden])');
      navigator.clipboard.writeText(panel.textContent).then(() => {
        copy.textContent = "Copied";
        setTimeout(() => { copy.textContent = "Copy"; }, 1600);
      });
    });
  } else if (copy) {
    copy.hidden = true;
  }
})();
