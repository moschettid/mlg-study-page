/* ML toolbox: the basic ML vocabulary used in the other pages. */
MLG.page({
  id: 'ml-toolbox',
  order: 1,
  part: 'Start here',
  title: 'The ML toolbox',
  short: 'ML toolbox',
  blurb: 'The basics of machine learning used in all the other pages: what a model is, how it learns, how you check it worked. Read this first and come back whenever a page says “ML toolbox”.',
  html: String.raw`
<div class="idea box"><div class="lbl">The one-sentence version</div>
<p class="lead">Machine learning = pick a family of functions $f_\theta$ with knobs $\theta$, write down a number $\mathcal{L}(\theta)$ that says how wrong the function is on known examples, and turn the knobs to make that number small.</p></div>

<p>This page collects the main words and habits of machine learning. Each section below is one of them, often with a small experiment you can play with.</p>

<h2>Models, parameters, data</h2>
<p>A <strong>dataset</strong> is a collection of examples $(x_i, y_i)$: an input $x_i$ (a feature vector, a node, a whole graph) and a <strong>label</strong> or target $y_i$ (a class, a number). A <strong>model</strong> is a function $\hat y = f_\theta(x)$. The <strong>parameters</strong> $\theta$ are the numbers the computer is allowed to change. <strong>Training</strong> means choosing $\theta$.</p>
<div class="cols">
  <div class="box"><div class="lbl">Classification</div><p>$y$ is one of $C$ categories. “Is this user a bot?”, “Which research field is this paper in?”. Output: a probability per class.</p></div>
  <div class="box"><div class="lbl">Regression</div><p>$y$ is a real number. “What is the solubility of this molecule?”. Output: one number.</p></div>
</div>
<p>On graphs, the same two tasks show up at three levels, which is how the whole course is organised:</p>
<div class="tbl"><table>
<tr><th>Level</th><th>One example is…</th><th>Typical question</th></tr>
<tr><td>Node</td><td>a node $v$</td><td>Which community / class does $v$ belong to?</td></tr>
<tr><td>Edge (link)</td><td>a pair $(u,v)$</td><td>Will $u$ and $v$ become friends? Is this (head, relation, tail) fact true?</td></tr>
<tr><td>Graph</td><td>a whole graph $G$</td><td>Is this molecule toxic?</td></tr>
</table></div>

<h2>Features and embeddings</h2>
<p>Models eat <strong>vectors</strong>. A <strong>feature vector</strong> $x_v \in \mathbb{R}^d$ describes an object with $d$ numbers. Stack one row per node and you get the feature matrix $X \in \mathbb{R}^{n \times d}$. Features can be hand-made (degree, clustering coefficient, PageRank…) or <em>learned</em>.</p>
<p>A learned feature vector is called an <strong>embedding</strong>: a map $z: V \to \mathbb{R}^d$ chosen so that geometry in $\mathbb{R}^d$ reflects structure in the graph. “Similar nodes get nearby vectors.” The two ways to measure “nearby” you will see constantly:</p>
<div class="formula">$$\text{dot product } \; z_u^\top z_v = \sum_k z_{u,k} z_{v,k} \qquad\qquad \text{cosine } \; \cos(z_u,z_v)=\frac{z_u^\top z_v}{\lVert z_u\rVert\,\lVert z_v\rVert}$$</div>

<h2>Loss functions</h2>
<p>The <strong>loss</strong> turns “how wrong” into one number, averaged over training examples. For regression it is usually the mean squared error $\frac1N\sum_i (\hat y_i - y_i)^2$. For classification the model first outputs one raw score per class (a <strong>logit</strong>), turns them into probabilities with <strong>softmax</strong>, and pays $-\log(\text{probability of the true class})$: the <strong>cross-entropy</strong>.</p>
<div class="formula">$$\operatorname{softmax}(s)_c=\frac{e^{s_c}}{\sum_{c'} e^{s_{c'}}}\qquad\qquad \mathcal{L}_{CE} = -\log \operatorname{softmax}(s)_{y}$$</div>
<div class="fig" id="fig-softmax"><div class="figtitle">Softmax and cross-entropy</div>
  <div class="controls" id="sm-ctrl"></div>
  <div class="stage" id="sm-stage"></div>
  <p class="cap">Move the logits. The true class is <b>B</b>. The loss is small only when B gets most of the probability, and it explodes when the model is confidently wrong.</p>
</div>
<div class="ml box"><div class="lbl">Binary version</div><p>With two classes softmax becomes the <strong>sigmoid</strong> $\sigma(s)=1/(1+e^{-s})$ and the loss is <strong>binary cross-entropy</strong> $-[y\log\sigma(s)+(1-y)\log(1-\sigma(s))]$. Link prediction uses exactly this: score a pair, squash with $\sigma$, compare with “edge exists: yes/no”.</p></div>

<h2>Gradient descent</h2>
<p>To make the loss small, compute its <strong>gradient</strong> $\nabla_\theta \mathcal{L}$ (the direction of steepest increase) and step the other way. The step size $\eta$ is the <strong>learning rate</strong>.</p>
<div class="formula">$$\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}(\theta)$$</div>
<div class="fig" id="fig-gd"><div class="figtitle">Rolling down a loss curve</div>
  <div class="controls">
    <label>learning rate η <input type="range" id="gd-lr" min="0.01" max="1.1" step="0.01" value="0.15"><output id="gd-lro">0.15</output></label>
    <button class="btn" id="gd-step" type="button">Step</button>
    <button class="btn ghost" id="gd-run" type="button">Run 20 steps</button>
    <button class="btn ghost" id="gd-reset" type="button">Reset</button>
  </div>
  <div class="stage" id="gd-stage"></div>
  <div class="readout" id="gd-read"></div>
  <p class="cap">Try η ≈ 0.05 (slow), 0.3 (good) and 1.0 (it overshoots and bounces). Start points on the left fall into the shallow local minimum: gradient descent only sees the local slope.</p>
</div>
<p>In practice nobody computes gradients by hand. Libraries like PyTorch do <strong>automatic differentiation</strong>: you write the forward computation, call <code>loss.backward()</code>, and an <strong>optimizer</strong> (SGD, Adam) does the update. <strong>Stochastic</strong> gradient descent estimates the gradient on a small random <strong>mini-batch</strong> instead of the whole dataset; one full pass over the data is an <strong>epoch</strong>.</p>

<h2>Neural networks in one picture</h2>
<p>A <strong>layer</strong> is a matrix multiply followed by a simple nonlinear function applied entrywise:</p>
<div class="formula">$$h = \sigma(Wx + b),\qquad \text{e.g. } \sigma=\mathrm{ReLU}(t)=\max(0,t)$$</div>
<p>Stack layers and you get a <strong>multilayer perceptron (MLP)</strong>: $f(x) = W_3\,\sigma(W_2\,\sigma(W_1 x))$. The nonlinearity matters. Without it, a stack of matrices is just one matrix. $W$ and $b$ are the parameters $\theta$. A <strong>graph neural network</strong> is the same idea, except that before applying $W$, every node first mixes its vector with its neighbours' vectors. That one change is the whole second half of the course.</p>

<h2>Generalisation: train, validation, test</h2>
<p>A model that memorises its training data is useless. What we care about is performance on <em>unseen</em> examples. So the labelled data is split:</p>
<ul>
<li><strong>Training set</strong>: used to compute the loss and update $\theta$.</li>
<li><strong>Validation set</strong>: used to choose <strong>hyperparameters</strong> (learning rate, embedding dimension, number of layers…) and to decide when to stop.</li>
<li><strong>Test set</strong>: touched once, at the end, to report the final number.</li>
</ul>
<div class="fig" id="fig-overfit"><div class="figtitle">Underfitting and overfitting</div>
  <div class="controls"><label>model complexity (polynomial degree) <input type="range" id="of-deg" min="0" max="9" step="1" value="3"><output id="of-dego">3</output></label></div>
  <div class="row"><div class="stage" id="of-stage"></div><div class="stage" id="of-err"></div></div>
  <p class="cap">Blue dots are training points, peach dots are held-out test points. As complexity grows the training error keeps falling, but the test error turns back up: the model starts fitting the noise.</p>
</div>
<div class="warn box"><div class="lbl">Graph-specific twist</div><p>Nodes in one graph are not independent examples: test nodes are connected to training nodes. Two settings matter. <strong>Transductive</strong>: the whole graph (including test nodes, without their labels) is visible during training, and you predict labels for nodes you have already seen. <strong>Inductive</strong>: the model must work on nodes or whole graphs it never saw. Shallow embeddings like DeepWalk are transductive. GraphSAGE was designed to be inductive.</p></div>
<p>The usual remedies for overfitting are <strong>regularisation</strong> (add $\lambda\lVert\theta\rVert^2$ to the loss so weights stay small), <strong>dropout</strong> (randomly zero some activations during training), and <strong>early stopping</strong> (stop when validation loss stops improving).</p>

<h2>Measuring success</h2>
<p>For node classification the default metric is <strong>accuracy</strong>, or macro/micro <strong>F1</strong> when classes are unbalanced. Link prediction is different. You score candidate pairs and care about the <em>ranking</em>. Positives are the held-out true edges, negatives are sampled non-edges.</p>
<div class="fig" id="fig-rank"><div class="figtitle">Threshold, precision, recall, AUC</div>
  <div class="controls"><label>decision threshold <input type="range" id="rk-th" min="0" max="1" step="0.01" value="0.5"><output id="rk-tho">0.50</output></label></div>
  <div class="row"><div class="stage" id="rk-list"></div><div class="stage" id="rk-roc"></div></div>
  <div class="readout" id="rk-read"></div>
  <p class="cap">Ten candidate links, sorted by model score. Filled rows are real edges. Everything above the threshold is predicted “link”. AUC does not depend on the threshold: it is the probability that a random true edge scores higher than a random non-edge.</p>
</div>
<div class="tbl"><table>
<tr><th>Metric</th><th>Meaning</th><th>Used for</th></tr>
<tr><td>Precision</td><td>of the pairs I called links, what fraction are links</td><td>link prediction (Liben-Nowell &amp; Kleinberg), classification</td></tr>
<tr><td>Recall</td><td>of the true links, what fraction did I find</td><td>same</td></tr>
<tr><td>ROC-AUC</td><td>P(random positive scored above random negative)</td><td>link prediction, binary classification</td></tr>
<tr><td>MRR</td><td>mean of $1/\text{rank}$ of the correct answer</td><td>knowledge-graph completion</td></tr>
<tr><td>Hits@k</td><td>fraction of queries whose correct answer is in the top $k$</td><td>knowledge-graph completion, recommendation</td></tr>
</table></div>

<h2>What the code looks like</h2>
<p>For the exam you study a paper and its code. In this field, code almost always means <strong>PyTorch</strong> plus <strong>PyTorch Geometric (PyG)</strong>. Here is the whole shape of a node-classification experiment on the Cora citation graph. Every paper you could pick is a variation of these 25 lines.</p>
<pre><code>import torch, torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

data = Planetoid(root='data', name='Cora')[0]   # x: [2708, 1433], edge_index: [2, 10556], y, train/val/test masks

class GCN(torch.nn.Module):
    def __init__(self, d_in, d_hid, n_cls):
        super().__init__()
        self.c1, self.c2 = GCNConv(d_in, d_hid), GCNConv(d_hid, n_cls)
    def forward(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.c2(h, edge_index)                 # logits, one row per node

model = GCN(data.num_features, 16, 7)
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

for epoch in range(200):
    model.train(); opt.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])   # only labelled nodes
    loss.backward(); opt.step()

model.eval()
pred = model(data.x, data.edge_index).argmax(dim=1)
print('test acc', (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item())</code></pre>
<p>Notice <code>edge_index</code>: PyG stores the graph as a $2 \times |E|$ list of (source, target) columns. That is the COO sparse format from lectures 1–2.</p>
`,
  init(root) {
    const { el, plot, color, fmt, la } = MLG;

    // --- softmax ---
    (function () {
      const ctrl = root.querySelector('#sm-ctrl'), stage = root.querySelector('#sm-stage');
      const s = [1.0, 2.0, 0.2]; const names = ['A', 'B', 'C']; const truth = 1;
      names.forEach((nm, i) => {
        const lab = el('label', { html: `logit ${nm} ` }, ctrl);
        const r = el('input', { type: 'range', min: -4, max: 4, step: 0.1, value: s[i], id: 'sm-' + nm }, lab);
        const o = el('output', { text: s[i].toFixed(1) }, lab);
        r.addEventListener('input', () => { s[i] = +r.value; o.textContent = s[i].toFixed(1); draw(); });
      });
      function draw() {
        const p = la.softmax(s); const W = 460, H = 190;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W });
        p.forEach((pi, i) => {
          const x = 30 + i * 110, h = pi * 130;
          const r = el('rect', { x, y: 150 - h, width: 70, height: h, rx: 6 }, svg); r.style.fill = i === truth ? color.token('--node') : color.token('--line');
          el('text', { class: 'p-label', x: x + 35, y: 168, 'text-anchor': 'middle', text: names[i] + (i === truth ? ' (true)' : '') }, svg);
          el('text', { class: 'p-tick', x: x + 35, y: 144 - h, 'text-anchor': 'middle', text: pi.toFixed(2) }, svg);
        });
        const loss = -Math.log(p[truth]);
        el('text', { class: 'p-label', x: 360, y: 60, text: 'loss' }, svg);
        el('text', { x: 360, y: 92, text: loss.toFixed(2), style: `font:700 28px var(--f-display);fill:${loss > 1.5 ? color.token('--mark') : color.token('--ink')}` }, svg);
        el('text', { class: 'p-tick', x: 360, y: 112, text: '= −log p(B)' }, svg);
        stage.innerHTML = ''; stage.appendChild(svg);
      }
      draw();
    })();

    // --- gradient descent ---
    (function () {
      const L = w => 0.12 * (w - 2.2) ** 2 * (w + 1.6) ** 2 / 4 + 0.35 * w + 1.2 - 0.3 * Math.sin(1.4 * w);
      const dL = w => (L(w + 1e-4) - L(w - 1e-4)) / 2e-4;
      let w = 3.8, trail = [w];
      const lr = root.querySelector('#gd-lr'), lro = root.querySelector('#gd-lro');
      const stage = root.querySelector('#gd-stage'), read = root.querySelector('#gd-read');
      const curve = []; for (let x = -3; x <= 4.5; x += 0.05) curve.push([x, L(x)]);
      function draw() {
        const pts = trail.map((t, i) => ({ x: Math.max(-3, Math.min(4.5, t)), y: Math.min(8, L(t)), r: i === trail.length - 1 ? 7 : 4, color: i === trail.length - 1 ? color.token('--mark') : color.token('--node') }));
        const pl = plot(stage, { width: 520, height: 250, x: [-3, 4.5], y: [0, 8], xlabel: 'parameter θ', ylabel: 'loss', lines: [{ pts: curve }, { pts: pts.map(p => [p.x, p.y]), color: color.token('--mark'), dash: '3 3', width: 1.3 }], points: pts });
        pl.svg.style.cursor = 'crosshair';
        pl.svg.addEventListener('click', ev => {
          const pt = pl.svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const q = pt.matrixTransform(pl.svg.getScreenCTM().inverse());
          w = -3 + (q.x - 44) / (520 - 58) * 7.5; trail = [w]; draw();
        });
        read.textContent = `step ${trail.length - 1}   θ = ${fmt(w)}   loss = ${fmt(L(w))}   gradient = ${fmt(dL(w))}` + (Math.abs(w) > 6 ? '   ← diverged!' : '') + '\n(click on the plot to choose a new starting point)';
      }
      function step() { if (Math.abs(w) > 50) return; w = w - (+lr.value) * dL(w); trail.push(w); draw(); }
      lr.addEventListener('input', () => { lro.textContent = (+lr.value).toFixed(2); });
      root.querySelector('#gd-step').addEventListener('click', step);
      root.querySelector('#gd-run').addEventListener('click', () => { let k = 0; const t = setInterval(() => { step(); if (++k >= 20) clearInterval(t); }, 90); });
      root.querySelector('#gd-reset').addEventListener('click', () => { w = 3.8; trail = [w]; draw(); });
      draw();
    })();

    // --- overfitting ---
    (function () {
      const R = MLG.rng(11); const f = x => Math.sin(2.6 * x) * 0.8 + 0.3 * x;
      const train = Array.from({ length: 12 }, (_, i) => { const x = -1 + 2 * (i + R() * 0.6) / 12; return [x, f(x) + R.normal() * 0.22]; });
      const test = Array.from({ length: 14 }, () => { const x = -1 + 2 * R(); return [x, f(x) + R.normal() * 0.22]; });
      function fit(d) { // ridge-free least squares via normal equations (tiny ridge for stability)
        const X = train.map(([x]) => Array.from({ length: d + 1 }, (_, k) => x ** k)), y = train.map(p => p[1]);
        const A = la.mul(la.T(X), X).map((r, i) => r.map((v, j) => v + (i === j ? 1e-6 : 0))), b = la.mul(la.T(X), y);
        const n = A.length, M = A.map((r, i) => [...r, b[i]]);
        for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;[M[c], M[p]] = [M[p], M[c]]; for (let r = 0; r < n; r++) if (r !== c) { const k = M[r][c] / M[c][c]; for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j]; } }
        const w = M.map((r, i) => r[n] / r[i]); return x => w.reduce((s, wk, k) => s + wk * x ** k, 0);
      }
      const mse = (g, pts) => pts.reduce((s, [x, y]) => s + (g(x) - y) ** 2, 0) / pts.length;
      const errs = Array.from({ length: 10 }, (_, d) => { const g = fit(d); return [mse(g, train), Math.min(mse(g, test), 1.2)]; });
      const deg = root.querySelector('#of-deg'), dego = root.querySelector('#of-dego');
      function draw() {
        const d = +deg.value; dego.textContent = d; const g = fit(d);
        const curve = []; for (let x = -1; x <= 1.001; x += 0.01) curve.push([x, Math.max(-2, Math.min(2, g(x)))]);
        plot(root.querySelector('#of-stage'), { width: 330, height: 230, x: [-1, 1], y: [-2, 2], lines: [{ pts: curve }], points: [...train.map(([x, y]) => ({ x, y, r: 4.5 })), ...test.map(([x, y]) => ({ x, y, r: 4, color: color.token('--mark') }))] });
        plot(root.querySelector('#of-err'), { width: 300, height: 230, x: [0, 9], y: [0, 1.2], xticks: 9, xlabel: 'degree', ylabel: 'error (MSE)', tickFmt: v => Number.isInteger(v) ? v : v.toFixed(1),
          lines: [{ pts: errs.map((e, i) => [i, e[0]]) }, { pts: errs.map((e, i) => [i, e[1]]), color: color.token('--mark') }],
          points: [{ x: d, y: errs[d][0], label: 'train' }, { x: d, y: errs[d][1], color: color.token('--mark'), label: 'test' }] });
      }
      deg.addEventListener('input', draw); draw();
    })();

    // --- ranking metrics ---
    (function () {
      const cands = [['(a,b)', .95, 1], ['(c,d)', .88, 1], ['(a,e)', .81, 0], ['(b,f)', .74, 1], ['(d,g)', .62, 0], ['(e,h)', .55, 1], ['(c,h)', .41, 0], ['(f,g)', .33, 0], ['(a,h)', .21, 1], ['(b,g)', .08, 0]];
      const th = root.querySelector('#rk-th'), tho = root.querySelector('#rk-tho');
      const P = cands.filter(c => c[2]).length, N = cands.length - P;
      let pairs = 0; cands.forEach(a => { if (a[2]) cands.forEach(b => { if (!b[2]) pairs += a[1] > b[1] ? 1 : 0; }); });
      const auc = pairs / (P * N);
      const roc = [[0, 0]]; let tp = 0, fp = 0; cands.forEach(c => { c[2] ? tp++ : fp++; roc.push([fp / N, tp / P]); });
      function draw() {
        const t = +th.value; tho.textContent = t.toFixed(2);
        const pred = cands.map(c => c[1] >= t);
        const TP = cands.filter((c, i) => pred[i] && c[2]).length, FP = cands.filter((c, i) => pred[i] && !c[2]).length;
        const prec = TP + FP ? TP / (TP + FP) : 1, rec = TP / P, f1 = prec + rec ? 2 * prec * rec / (prec + rec) : 0;
        let h = '<table class="mat"><tr><th>pair</th><th>score</th><th>true edge?</th><th>predicted</th></tr>';
        cands.forEach((c, i) => { h += `<tr><td>${c[0]}</td><td>${c[1].toFixed(2)}</td><td class="${c[2] ? 'on' : ''}">${c[2] ? 'yes' : 'no'}</td><td style="${pred[i] ? 'background:var(--mark-soft)' : ''}">${pred[i] ? 'link' : '—'}</td></tr>`; });
        root.querySelector('#rk-list').innerHTML = h + '</table>';
        const fpr = FP / N, tpr = rec;
        plot(root.querySelector('#rk-roc'), { width: 280, height: 250, x: [0, 1], y: [0, 1], xlabel: 'false positive rate', ylabel: 'true positive rate', lines: [{ pts: [[0, 0], [1, 1]], color: color.token('--line'), dash: '4 4' }, { pts: roc }], points: [{ x: fpr, y: tpr, color: color.token('--mark'), r: 6 }] });
        root.querySelector('#rk-read').textContent = `TP=${TP} FP=${FP}   precision=${fmt(prec)}   recall=${fmt(rec)}   F1=${fmt(f1)}   ROC-AUC=${fmt(auc)} (threshold-free)`;
      }
      th.addEventListener('input', draw); draw();
    })();
  },
  quiz: [
    { q: 'Your model reaches 99% training accuracy and 61% test accuracy. What is the most likely diagnosis?', a: ['Underfitting: the model is too simple', 'Overfitting: it memorised the training set', 'The learning rate is too small', 'The test set is mislabelled'], correct: 1, why: 'A large train/test gap is the signature of overfitting. Regularisation, dropout, fewer parameters or early stopping on the validation set are the usual fixes.' },
    { q: 'You tune the embedding dimension by picking the value with the best <em>test</em> accuracy, then report that test accuracy. What is wrong?', a: ['Nothing', 'The test set was used for a decision, so the reported number is optimistically biased', 'Embedding dimension cannot be tuned', 'You should tune on the training set'], correct: 1, why: 'Hyperparameters are chosen on the validation set. The test set is only for the final, untouched estimate.' },
    { q: 'Logits are $(2, 2, 2)$ for three classes. What does softmax output?', a: ['$(2,2,2)$', '$(1,1,1)$', '$(1/3, 1/3, 1/3)$', '$(0,1,0)$'], correct: 2, why: 'Softmax is invariant to adding a constant to all logits, and equal logits give equal probabilities.' },
    { q: 'DeepWalk learns one vector per node of the training graph. A brand-new user joins the network. Which statement is true?', a: ['DeepWalk gives it an embedding for free', 'DeepWalk is transductive: there is no vector for the new node without retraining', 'DeepWalk is inductive', 'The new node gets the mean embedding automatically'], correct: 1, why: 'Shallow embeddings are a lookup table indexed by node id, so unseen nodes have no entry. That limitation motivates inductive methods like GraphSAGE.' },
    { q: 'For link prediction, why is ROC-AUC often preferred over accuracy?', a: ['It is faster to compute', 'Non-edges vastly outnumber edges, so “predict no link everywhere” already has near-perfect accuracy', 'Accuracy needs labels', 'AUC uses the graph structure'], correct: 1, why: 'Real graphs are sparse: $|E| \\ll n^2$. AUC compares the ranking of positives against negatives and is not fooled by the class imbalance.' }
  ]
});
