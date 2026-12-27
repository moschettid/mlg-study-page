/* Home: the course drawn as a prerequisite graph. */
MLG.page({
  id: 'home',
  kind: 'home',
  html: () => String.raw`
<section class="hero">
  <div class="eyebrow">Unofficial study companion · 2025/26 · 16 lectures</div>
  <h1>Machine Learning on <span>Graphs</span></h1>
  <p>The topics of the course, one page each: explanations step by step, small examples, figures to play with, and a short quiz at the end. Built from the lecture notes.</p>
</section>

<div class="fig wide"><div class="figtitle">Course map</div>
  <div class="stage" id="coursemap"></div>
  <div class="map-legend"><span><i style="background:var(--node-soft);border:1.5px solid var(--node)"></i>studied</span><span><i style="background:var(--surface);border:1.5px solid var(--line)"></i>not yet</span><span>arrows = “builds on”. Click a box to open the topic.</span></div>
</div>

<h2>How to use this site</h2>
<div class="cols">
  <div class="box"><div class="lbl" style="color:var(--node)">Read in order</div><p>Each part builds on the previous one. The basic machine-learning words are on the <a href="#ml-toolbox">ML toolbox</a> page.</p></div>
  <div class="box"><div class="lbl" style="color:var(--node)">Play with figures</div><p>Boxes tagged <b>Interactive</b> respond to sliders, buttons and dragging. Most graphs let you drag nodes around.</p></div>
  <div class="box"><div class="lbl" style="color:var(--node)">Check yourself</div><p>Every page ends with a quiz that explains each answer. Mark a page as studied and it fills in on the map.</p></div>
</div>
<h2>How each page is built</h2>
<ul>
<li>Each topic starts from a <strong>problem</strong>, then gives the intuition and a small example, and only then the formula.</li>
<li>Boxes with a <strong>question mark</strong> open with a click. They hold proofs, formal definitions, code, and slips in the notes. You can skip them on a first read.</li>
<li>Near the end, <strong>“Say it in one minute”</strong> is what you could say aloud at the oral. Try it yourself first, then compare.</li>
</ul>
<p>Each named method has a box “in three lines”: what it starts from, what it does, what you get. Read it before the details, and again when you revise.</p>

<h2>What matters most</h2>
<p>Under each section title there is a study priority. It is <strong>one student’s judgement</strong>, based on how much weight the topic had in the 2025/26 lectures. Use it to plan your time: it is not a prediction of the questions, and it does not come from the professor.</p>
<div class="priokey">
<p class="prio core"><b>Core</b> Be able to explain it from scratch, with an example.</p>
<p class="prio know"><b>Know the idea</b> What it is for and how it works in two sentences. No derivation.</p>
<p class="prio detail"><b>Detail</b> Recognise it if it comes up.</p>
<p class="prio none"><b>No label</b> No priority is suggested, for example for all of L15 and L16. It does not mean unimportant.</p>
</div>

<h2>The exam</h2>
<p>The exam is an individual oral discussion of <strong>one paper</strong> from the instructor’s list: its content and its code. The <a href="#papers">Exam papers</a> page has the details and lists every candidate paper, linked to the topic page it belongs to.</p>

<h2>About this site</h2>
<div class="warn box"><div class="lbl">Please read this</div>
<p>This site is meant to <strong>accompany</strong> the official course material, <strong>not to replace it</strong>. Follow the lectures and study the professor’s notes: use these pages when you want another explanation, an example or a figure to play with.</p>
<p>A student prepared it with the help of an AI model (Claude), while studying for the exam. It is not official and the professor has not reviewed it. <strong>It may contain mistakes, and it comes with no guarantee: the author takes no responsibility for errors or for the result of your exam.</strong> When something is important, check it in the lecture notes or in the original paper.</p></div>
`,
  init(root) {
    const { el } = MLG;
    const stage = root.querySelector('#coursemap');
    const pages = MLG.pages.filter(p => p.kind !== 'home').sort((a, b) => (a.order ?? 99) - (b.order ?? 99));
    const parts = []; pages.forEach(p => { if (!parts.includes(p.part)) parts.push(p.part); });
    const colW = 168, boxW = 150, boxH = 50, gapY = 16, padX = 10, padY = 28;
    const cols = parts.map(pt => pages.filter(p => p.part === pt));
    const H = padY + Math.max(...cols.map(c => c.length)) * (boxH + gapY) + 6;
    const W = padX * 2 + parts.length * colW - (colW - boxW);
    const pos = {};
    cols.forEach((c, ci) => {
      const total = c.length * (boxH + gapY) - gapY, y0 = padY + (H - padY - total) / 2;
      c.forEach((p, k) => { pos[p.id] = { x: padX + ci * colW, y: y0 + k * (boxH + gapY) }; });
    });
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'Course map' });
    const defs = el('defs', {}, svg);
    const m = el('marker', { id: 'maparr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' }, defs);
    el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--line)' }, m);
    parts.forEach((pt, ci) => el('text', { x: padX + ci * colW, y: 14, text: pt.toUpperCase(), style: 'fill:var(--muted);font:600 9.5px var(--f-mono);letter-spacing:.08em' }, svg));
    pages.forEach(p => (p.prereqs || []).forEach(q => {
      if (!pos[q] || !pos[p.id]) return;
      const a = pos[q], b = pos[p.id];
      let d;
      if (a.x === b.x) { const x = a.x + boxW, y1 = a.y + boxH / 2, y2 = b.y + boxH / 2; d = `M${x},${y1} C${x + 14},${y1} ${x + 14},${y2} ${x + 2},${y2}`; }
      else { const x1 = a.x + boxW, y1 = a.y + boxH / 2, x2 = b.x - 2, y2 = b.y + boxH / 2, mx = (x1 + x2) / 2; d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`; }
      el('path', { class: 'mapedge', d, 'marker-end': 'url(#maparr)' }, svg);
    }));
    pages.forEach(p => {
      const { x, y } = pos[p.id];
      const g = el('g', { class: 'mapnode' + (MLG.done.has(p.id) ? ' done' : ''), transform: `translate(${x},${y})`, tabindex: 0, role: 'link', 'aria-label': p.title }, svg);
      el('rect', { width: boxW, height: boxH, rx: 9 }, g);
      const words = (p.short || p.title).split(' '); const lines = ['']; words.forEach(w => { if ((lines[lines.length - 1] + ' ' + w).trim().length > 21) lines.push(w); else lines[lines.length - 1] = (lines[lines.length - 1] + ' ' + w).trim(); });
      lines.slice(0, 2).forEach((ln, i) => el('text', { x: 10, y: (lines.length > 1 ? 18 : 24) + i * 14, text: ln }, g));
      if (p.lectures) el('text', { class: 'sub', x: 10, y: boxH - 7, text: p.lectures.toUpperCase() }, g);
      const go = () => { location.hash = p.id; };
      g.addEventListener('click', go); g.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
    });
    stage.appendChild(svg);
  }
});
