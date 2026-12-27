/* GNN depth: oversmoothing (Dirichlet energy, MAD), remedies (skip, gating, JK), graph pooling, coarsening, generalised message passing. */
(function () {
  const num = (x, d = 2) => { if (Math.abs(x) < 1e-12) x = 0; if (x !== 0 && Math.abs(x) < 1e-3) return x.toExponential(1); return String(+x.toFixed(d)); };
  const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  const sup = k => String(k).split('').map(c => SUP[+c]).join('');

  // shared community graph: two-block SBM, ~20 nodes (seeded, connected)
  function community() {
    const g = MLG.samples.sbm({ sizes: [10, 10], pin: 0.45, pout: 0.05, seed: 7 });
    const n = g.nodes.length, E = g.edges.map(e => [e.s, e.t]);
    const N = Array.from({ length: n }, () => []); E.forEach(([s, t]) => { N[s].push(t); N[t].push(s); });
    const At = MLG.la.add(MLG.la.adj(n, E), MLG.la.eye(n)), dt = MLG.la.degrees(At);
    const P = At.map((r, i) => r.map(x => x / dt[i]));               // D~^-1 A~ (mean with self-loop)
    return { g, n, E, N, P, block: g.block };
  }
  function feats(n, seed) { const R = MLG.rng(seed); return Array.from({ length: n }, () => [R.normal() + 0.6, R.normal() + 0.3]); }
  // notes' Dirichlet energy: (1/n) sum_u sum_{v in N(u)} ||x_u - x_v||^2 ; MAD: (1/n) sum_u sum_v (1 - cos)
  function energy(X, N) { let s = 0; N.forEach((nb, u) => nb.forEach(v => { X[u].forEach((x, j) => { s += (x - X[v][j]) ** 2; }); })); return s / X.length; }
  function mad(X, N) { let s = 0; N.forEach((nb, u) => nb.forEach(v => { s += 1 - MLG.la.cos(X[u], X[v]); })); return s / X.length; }

  MLG.page({
    id: 'gnn-depth',
    order: 14,
    part: 'Graph neural networks',
    title: 'Depth, oversmoothing and graph pooling',
    short: 'Depth, oversmoothing, pooling',
    lectures: 'L11–L12',
    prereqs: ['gnn-aggregators'],
    blurb: 'Why stacking many GNN layers makes all nodes look alike, how to measure it (Dirichlet energy), the UPDATE tricks that fight it (skip connections, gating, jumping knowledge), and how to turn node embeddings into one embedding for a whole graph.',
    html: String.raw`
<style>.fig mjx-container:not([display="true"]) > svg { display: inline; }</style>
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Every layer mixes a node with its neighbours, so after many layers all the nodes look the same: this is <strong>oversmoothing</strong>. The remedies all give the node a <strong>memory</strong> of what it was before. The second half of the page goes from one vector per node to <strong>one vector for the whole graph</strong>.</p></div>

<p>Notation as on the previous pages: $h_u^k$ (row $u$ of $H^k$) is the embedding of $u$ after $k$ layers, and $n=|V|$. The notes switch between $k$, $\ell$ and $t$ for the layer; here it is always $k$.</p>

<h2>Oversmoothing: why deeper is not better</h2>
<p class="prio core"><b>Core</b> The problem behind every remedy of this page (L12).</p>
<p>Networks for images have tens to hundreds of layers. Successful GNNs have at most 2 or 3. Why?</p>
<p>Think of a drop of ink in water. Mixing with the neighbours is what a GNN is for: it brings in the local context. But the mixing never stops. After many layers the messages still arrive through the neighbours, but they carry information from the <em>whole graph</em>. Everybody receives the same thing, so everybody gets almost the same vector.</p>
<p><strong>A small example.</strong> Take the path a–b–c with one number per node. At each layer, every node takes the mean of itself and its neighbours:</p>
<div class="tbl"><table>
<tr><th>Layer</th><th>$a$</th><th>$b$</th><th>$c$</th></tr>
<tr><td>0</td><td>0</td><td>6</td><td>3</td></tr>
<tr><td>1</td><td>3</td><td>3</td><td>4.5</td></tr>
<tr><td>2</td><td>3</td><td>3.5</td><td>3.75</td></tr>
<tr><td>3</td><td>3.25</td><td>3.42</td><td>3.63</td></tr>
<tr><td>many</td><td>3.43</td><td>3.43</td><td>3.43</td></tr>
</table></div>
<p>At the start $a$ and $b$ are very different: 0 and 6. After one layer they are already equal, and after three layers all the nodes are close to $3.43$.</p>
<p><strong>Why it is a problem.</strong> A model has two parts. The <strong>encoder</strong> is the stack of message-passing layers, which produces the embeddings. On top of it there is a module for the task, for example a classifier, which reads the embeddings and gives the answer. Oversmoothed nodes are like a <strong>single point</strong>. You cannot give two different classes to the same point, so whatever comes after the encoder is stuck.</p>
<p><strong>Why it is fast.</strong> The differences between nodes shrink <strong>exponentially</strong> with depth: each layer removes a fixed <em>fraction</em> of what is left. Suppose each layer halves the differences. After 10 layers about one thousandth is left. If instead each layer removed a fixed <em>amount</em>, say 1% of the initial difference, 90% would still be there. That would be a linear decay, and you would need many layers to notice it.</p>
<p><strong>Why 5 layers are already a lot.</strong> Real graphs are small worlds. The average distance in the Facebook graph is about 4, so with 5 layers a node hears, on average, from everyone.</p>
<details class="think"><summary><span>The mathematics: a random walk that forgets where it started</span></summary><div><p>One layer of mean aggregation with self-loops, without weights, is $H^k = \tilde D^{-1}\tilde A H^{k-1}$: one step of a random walk. On a connected graph, $(\tilde D^{-1}\tilde A)^k$ converges to a matrix whose rows are all equal to the <strong>stationary distribution</strong>: the probability of finding the walk at each node after a long time, wherever it started. So every row of $H^k$ converges to the <em>same</em> weighted average of the initial features. The weights are proportional to the degrees counted with the self-loop. In the example these are $2,3,2$, and the limit is $(2\cdot0+3\cdot6+2\cdot3)/7=3.43$.</p><p>The speed is set by $\lambda_2$, the second-largest eigenvalue in absolute value: the differences shrink like $|\lambda_2|^{\,k}$. In the example $\lambda_2=\tfrac12$, so in the long run they halve at each layer.</p></div></details>

<h2>Measuring it: the Dirichlet energy</h2>
<p class="prio core"><b>Core</b> It connects to label propagation. That $\sqrt E$ satisfies the triangle inequality is a detail (L12).</p>
<p>We want one number that says how different the nodes still are. We already have it: the energy of <a href="#label-prop">label propagation</a>, with the labels replaced by the embeddings. Think of each edge as a spring between two nodes. The further apart their vectors are, the more energy is in the spring.</p>
<div class="formula">$$E(X) = \frac{1}{n}\sum_{u\in V}\sum_{v\in N(u)}\lVert x_u - x_v\rVert_2^2$$</div>
<ul>
<li>$X$ is the table of embeddings, and $x_u$ is the vector of node $u$.</li>
<li>$\lVert x_u - x_v\rVert_2^2$ is the squared distance between two neighbours. It is 0 when they have the same vector, and grows quickly when they differ.</li>
<li>The two sums go over every node and each of its neighbours. Dividing by $n$ lets us compare graphs of different size.</li>
</ul>
<p>We will also use its square root, $\mu(X)=\sqrt{E(X)}$.</p>
<p><strong>On the path above:</strong> at layer 0 the two edges have differences 6 and 3. The double sum visits each edge twice, so $E=\frac13\cdot2\,(6^2+3^2)=30$. Then:</p>
<div class="tbl"><table>
<tr><th>Layer</th><th>0</th><th>1</th><th>2</th><th>3</th></tr>
<tr><td>Energy $E$</td><td>30</td><td>1.5</td><td>0.21</td><td>0.05</td></tr>
</table></div>
<p>In label propagation you <em>wanted</em> a low energy, because neighbours should get the same label. Here, if it goes to zero, you have lost the nodes: they cannot be told apart.</p>
<h3>The formal definition</h3>
<p class="prio know"><b>Know the idea</b> Know the three properties of the definition, and the exponential rate (L12).</p>
<p>Many formulas could measure how different the nodes are. Which ones can we trust? The definition asks for three things: two properties of the measure, and one property of the speed.</p>
<p>A <strong>node-similarity measure</strong> is a function $\mu$ that takes the table of embeddings and returns one number, $\mu:\mathbb{R}^{n\times d}\to\mathbb{R}_{\ge 0}$, with two properties (axioms):</p>
<ol>
<li><strong>Zero only when all nodes are equal</strong>: $\mu(X) = 0 \iff x_u = c$ for all $u\in V$. So a zero always means a complete collapse, and a complete collapse always gives zero.</li>
<li><strong>Triangle inequality</strong>: $\mu(X+Y)\le \mu(X)+\mu(Y)$. If $X$ and $Y$ are smooth, $X+Y$ cannot suddenly be rough. This excludes unstable measures.</li>
</ol>
<p>A GNN <strong>oversmooths with respect to $\mu$</strong> if, in addition, $\mu$ goes to zero exponentially with the depth $k$:</p>
<div class="formula">$$\mu(H^k)\le C_1\, e^{-C_2 k}\qquad\text{for constants } C_1, C_2 > 0$$</div>
<p>Read it as a ceiling that comes down at every layer. $C_1$ is the height of the ceiling at layer 0. $C_2$ is the speed: with $C_2=0.69$ the ceiling halves at each layer, because $e^{-0.69}\approx0.5$.</p>
<p>The <em>rate</em> is part of the definition. Some loss of variation is normal, and it is even the point of message passing. The problem is an exponential collapse.</p>
<p><strong>Does the Dirichlet energy qualify?</strong> Its square root does: $\mu=\sqrt E$ satisfies both axioms on a connected graph. $E$ itself does not satisfy the triangle inequality.</p>
<details class="think"><summary><span>The proof of the two axioms, and a factor of 2 in the notes</span></summary><div>
<p><strong>Why $E$ alone fails.</strong> Take $Y=X$. All the differences double, so their squares become 4 times larger: $E(X+X)=4E(X)$, which is more than $E(X)+E(X)=2E(X)$. With the root, $\mu(X+X)=2\mu(X)$, and the inequality holds.</p>
<p><strong>The energy as a norm.</strong> Use the <strong>incidence matrix</strong> $B\in\mathbb{R}^{n\times |E|}$. Orient each edge $e=(u,v)$ in any way, and in column $e$ put $+1$ at $u$ and $-1$ at $v$. Then row $e$ of $B^\top X$ is $x_u - x_v$. The squared Frobenius norm (the sum of the squares of all entries) adds up the squared differences over the edges:</p>
<div class="formula">$$E(X) = \frac{1}{n}\lVert B^\top X\rVert_F^2 \qquad\Longrightarrow\qquad \mu(X) = \sqrt{\tfrac1n}\,\lVert B^\top X\rVert_F$$</div>
<p><strong>Axiom 2</strong> follows from the triangle inequality of the Frobenius norm:</p>
<div class="formula">$$\mu(X+Y) = \sqrt{\tfrac1n}\,\lVert B^\top X + B^\top Y\rVert_F \le \sqrt{\tfrac1n}\big(\lVert B^\top X\rVert_F + \lVert B^\top Y\rVert_F\big) = \mu(X)+\mu(Y)$$</div>
<p><strong>Axiom 1</strong>: $\mu(X)=0$ means $B^\top X = 0$, so $x_u = x_v$ along every edge. On a connected graph, all rows are then equal. With two components it fails: each can sit at its own constant, and the energy is still 0. So we assume a connected graph, or apply the definition to each component.</p>
<p><strong>Link with the Laplacian</strong>: $BB^\top = L$, so $\lVert B^\top X\rVert_F^2 = \operatorname{tr}(X^\top L X)$, the smoothness term of <a href="#label-spreading">manifold regularisation</a>.</p>
<p><strong>The factor of 2.</strong> The double sum visits every edge twice, and $\lVert B^\top X\rVert_F^2$ visits it once. So with the first formula, $E(X) = \frac{2}{n}\lVert B^\top X\rVert_F^2$. The notes write $\frac1n$ in both places. A constant changes neither the axioms nor the exponential rate.</p>
</div></details>
<h3>A popular measure that fails: MAD</h3>
<p class="prio know"><b>Know the idea</b> Know why it fails: cosine 1 means same direction, not same vector (L12).</p>
<p>The <strong>Mean Average Distance</strong> (MAD) looks at the angle between two vectors instead of their distance. The <strong>cosine</strong> of the angle is 1 when they point the same way and 0 when they are perpendicular. So $1-\cos$ is 0 for two vectors with the same direction:</p>
<div class="formula">$$\mathrm{MAD}(X) = \frac{1}{n}\sum_{u\in V}\sum_{v\in N(u)}\big(1-\cos(x_u, x_v)\big)$$</div>
<p><strong>Why it fails.</strong> Take two linked nodes with vectors $(1,0)$ and $(5,0)$. They point the same way, so MAD is $0$ and says “collapsed”. But the vectors are different, and a classifier can still separate them. The Dirichlet energy sees the squared distance $4^2=16$.</p>
<p>So axiom 1 fails, and MAD is <strong>not</strong> a valid node-similarity measure. The notes prefer the Dirichlet energy.</p>

<h2>Watching it happen</h2>
<p class="prio know"><b>Know the idea</b> For the plots, know the trend: exponential decay, and no architecture escapes (L12).</p>
<p>In the figure, the vertical axis of the plot is <strong>logarithmic</strong>: each step down divides the energy by the same factor. On such an axis, exponential decay is a straight line going down.</p>
<div class="fig wide" id="dp-os"><div class="figtitle">Oversmoothing, layer by layer</div>
  <div class="controls">
    <label>depth $k$ <input type="range" id="dp-os-k" min="0" max="30" step="1" value="0"><output id="dp-os-ko">0</output></label>
    <label>update <select id="dp-os-mode">
      <option value="plain">plain: H ← D̃⁻¹ÃH</option>
      <option value="res">residual: H ← αH + (1−α)D̃⁻¹ÃH</option>
      <option value="skip">skip to input: H ← (1−α)D̃⁻¹ÃH + αH⁰</option>
    </select></label>
    <label>α <input type="range" id="dp-os-a" min="0" max="0.9" step="0.05" value="0.3"><output id="dp-os-ao">0.30</output></label>
    <button class="btn ghost" id="dp-os-new" type="button">New random features</button>
  </div>
  <div class="row"><div class="stage" id="dp-os-g"></div><div class="stage" id="dp-os-sc"></div><div class="stage" id="dp-os-pl"></div></div>
  <div class="readout" id="dp-os-read"></div>
  <p class="cap">Two communities of 10 nodes, random 2-D features. Each layer is pure mean propagation with self-loops (no weights, no activation). Node colour shows feature 1; the scatter shows both features, coloured by community (axes fixed at depth 0). Drag the depth slider: the scatter collapses to a point and the Dirichlet energy (solid) and MAD (dashed) fall, after a quick first drop, along a straight line on the log scale, which means exponential decay. "Residual" only slows the decay down. "Skip to input" keeps re-injecting $H^0$, so the energy levels off (the faint line is the plain curve for comparison).</p>
</div>
<p>The notes show the same experiment with trained models, from the oversmoothing survey of Rusch, Bronstein and Mishra (2023): <strong>GCN, GAT and GraphSAGE</strong> on three datasets, up to 128 layers. Every architecture on every dataset shows <strong>exponential convergence to zero</strong>.</p>
<p><strong>Who suffers?</strong> Node-level and link-level tasks, because they need to tell nodes apart. It hurts most on <strong>heterophilic graphs</strong>, where neighbours tend to have <em>different</em> labels. There, even the first few averages mix away the signal that separates a node from its neighbours.</p>
<details class="think"><summary><span>How to read those plots, dataset by dataset</span></summary><div>
<p>Both axes are logarithmic. So exponential decay is a curve that bends downwards, not a straight line as in the figure above, where only the vertical axis is logarithmic. MAD starts lower than the Dirichlet energy and reaches zero earlier.</p>
<div class="tbl"><table>
<tr><th>Dataset</th><th>Scale</th><th>What the curves do</th></tr>
<tr><td>Texas</td><td>small (WebKB web pages)</td><td>Dirichlet energies start near $10^0$; GAT collapses first, then GraphSAGE, then GCN. GAT's MAD reaches $10^{-16}$ (machine zero) by about 16 layers</td></tr>
<tr><td>Cora</td><td>medium citation network</td><td>Dirichlet energies start near $10^{-1}$; GAT collapses first, then GraphSAGE, then GCN (around 90 layers)</td></tr>
<tr><td>Cornell5</td><td>large Facebook network</td><td>GCN and GraphSAGE collapse by 50–64 layers; GAT decays slowest</td></tr>
</table></div>
<p>Texas is one of the heterophilic graphs.</p>
</div></details>

<h2>The remedies: give the node a memory</h2>
<p class="prio core"><b>Core</b> Skip connections and gating. They act on UPDATE, because that is where the node’s past and the message are balanced (L12).</p>
<p>In each layer, UPDATE combines two things: the node's own past, $h_u^{k-1}$, and the message from its neighbours, $m_u^k$. In an oversmoothed network the message wins, and the node's own past is lost.</p>
<p>The remedies share one idea: do not let the node forget what it was. The first three change UPDATE. The last one, Jumping Knowledge, changes the output.</p>
<h3>Skip connection: put the old vector next to the new one</h3>
<p>The simplest memory is a copy. Compute the new vector as usual, then attach the old one to it, unchanged:</p>
<div class="formula">$$\mathrm{UPDATE}_{concat}(h_u, m_u) = \big[\,\mathrm{UPDATE}_{base}(h_u, m_u)\,\Vert\, h_u\,\big]$$</div>
<p>$\mathrm{UPDATE}_{base}$ is the update you had before, and $\Vert$ is concatenation (sometimes written $\oplus$). The old vector now counts twice: once mixed with the message, once untouched.</p>
<p><strong>Example.</strong> In the path of the first section, $a$ goes from 0 to 3 and $b$ goes from 6 to 3. After one layer they are equal, and nothing can separate them. With the skip connection, $a$ has $(3,\,0)$ and $b$ has $(3,\,6)$. The first number is the new information, the second is the memory, and the two nodes are still different.</p>
<p>The two kinds of information stay separate. The price is a longer vector, so the next layer needs a larger matrix. This idea was introduced in <a href="#gnn-aggregators">GraphSAGE</a>.</p>
<h3>Gating: choose how much new information to let in</h3>
<p class="prio core"><b>Core</b> The distinction to know: $\alpha$ computed from each node, or one vector shared by all (L12).</p>
<p>Concatenation keeps everything. Gating keeps the size of the vector fixed and <em>mixes</em> new and old, like a tap that you can open more or less:</p>
<div class="formula">$$\mathrm{UPDATE}_{interpolate}(h_u, m_u) = \alpha_1\odot \mathrm{UPDATE}_{base}(h_u, m_u) + (1-\alpha_1)\odot h_u$$</div>
<p>This is a <strong>linear interpolation</strong> between new and old. $\alpha_1\in[0,1]^{d}$ is the <strong>gating vector</strong>, with one number per coordinate, and $\odot$ multiplies coordinate by coordinate. For one coordinate:</p>
<ul>
<li>gate $1$: only the new value, so no memory;</li>
<li>gate $0$: only the old value, so the layer has no effect;</li>
<li>gate $0.9$: 90% new and 10% old. In the path, $a$ gets $0.9\cdot3+0.1\cdot0=2.7$ and $b$ gets $0.9\cdot3+0.1\cdot6=3.3$. They are no longer equal.</li>
</ul>
<p>Because each coordinate has its own gate, the node can refresh some features and protect others.</p>
<p><strong>Where does $\alpha_1$ come from?</strong> It is learned, and the notes give three ways. The distinction that matters is this one:</p>
<ul>
<li><strong>One vector shared by all nodes.</strong> It is a parameter like any other, with no extra network. Every node uses the same mix.</li>
<li><strong>Computed for each node</strong> from its representation, by an MLP or by a second GNN (Pham et al., 2017). Now one node can let in more of the message than another.</li>
</ul>
<p><strong>What you gain.</strong> Skip connections and gating also make training numerically more stable. They allow deeper models, from 2 up to about 5 layers, mainly for node classification on homophilic graphs (where neighbours tend to have the same label).</p>
<p><strong>Try it in the figure above.</strong> There are two options with memory:</p>
<ul>
<li><strong>“Residual”</strong> is this rule with one fixed number $\alpha$, which there multiplies the <em>old</em> vector. It is still an average, only a lazier one, so it collapses too, just more slowly.</li>
<li><strong>“Skip to input”</strong> adds the <em>original</em> features $H^0$ again at every layer, and the energy stops falling. It is the idea of <a href="#label-spreading">label spreading</a>, where each step pulls the node back to its original label.</li>
</ul>
<h3>GRU and LSTM: let a memory cell do it</h3>
<p class="prio know"><b>Know the idea</b> An analogy only: the equations of the cell are a detail (L12).</p>
<p>A recurrent network (RNN) reads a sequence, for example a sentence, one word at a time. It keeps a <strong>hidden state</strong>, its memory, and updates it at each word. A node in a GNN does the same: its embedding is the memory, and each layer brings a new input, the message.</p>
<p>So we can take the update rule of an RNN, called a <strong>cell</strong>, and use it as UPDATE. <strong>GRU</strong> and <strong>LSTM</strong> are two well-known cells, designed to remember over many steps. The parameters are shared by all nodes:</p>
<div class="formula">$$h_u^{k} = \mathrm{GRU}\big(h_u^{k-1}, m_u^{k}\big)\qquad\text{or}\qquad h_u^{k} = \mathrm{LSTM}\big(h_u^{k-1}, m_u^{k}\big)$$</div>
<p>What goes in is the old memory and the message. What comes out is the new memory. The cell learns when to overwrite and when to keep.</p>
<p>Inside a GRU there is the gating rule again. It computes a new proposal for the memory, the <em>candidate</em>, and a gate $z\in[0,1]^d$. Then it returns $z\odot\text{candidate} + (1-z)\odot\text{old state}$. The gate is computed from the data at every step.</p>
<p>It works for deeper GNNs (around 10 layers), and is used where long-range reasoning matters, such as program analysis and combinatorial optimisation.</p>

<h3>Jumping Knowledge: remember every layer</h3>
<p class="prio core"><b>Core</b> Presented as the stronger form of skip connection (L12).</p>
<div class="box"><div class="lbl">Jumping Knowledge in three lines</div><ol>
<li><strong>Start:</strong> run the GNN as usual, but keep the vector of the node after <em>every</em> layer.</li>
<li><strong>Collect:</strong> at the end, put all these vectors together.</li>
<li><strong>Combine:</strong> a simple function turns them into the final vector $z_u$.</li>
</ol><p>So a skip connection remembers one step, while Jumping Knowledge remembers the whole history.</p></div>
<p><strong>Why.</strong> Normally the output is the last layer, $z_u = h_u^K$. But the best depth is not the same for every node and task: a node in a dense cluster may need one hop, a peripheral node may need four. <strong>Jumping Knowledge</strong> (JK) connections let the final vector look at all the layers:</p>
<div class="formula">$$z_u = f_{JK}\big(h_u^0\,\Vert\, h_u^1\,\Vert\,\dots\,\Vert\, h_u^K\big)$$</div>
<p>$f_{JK}$ is any differentiable function. The usual choices are:</p>
<ul>
<li>the identity, which is plain <strong>concatenation</strong>: keep everything;</li>
<li>the element-wise <strong>max</strong>: for each coordinate, keep the largest value over the layers;</li>
<li>an <strong>LSTM with attention</strong> over the layers: each node learns which depths count most for it.</li>
</ul>
<p>The notes report “consistent improvements”, without numbers. They mean the <strong>quality of the results</strong> on the task, for example accuracy, and not the Dirichlet energy. The energy benefits too, but for a simpler reason: with concatenation, $h_u^0$ is still inside $z_u$, so the final vectors cannot all become equal (unless they already were at the start).</p>
<p><strong>Example.</strong> In the path with $K=2$, concatenation gives $z_a=(0,\,3,\,3)$ and $z_b=(6,\,3,\,3.5)$. Layer 1 cannot tell them apart, but layer 0 still can.</p>
<p>With concatenation, $z_u$ contains $h_u^0$. The energy of $Z$ is the sum of the energies of the layers, so it can never fall below the energy of $H^0$. The deep layers still collapse, but they cannot pull the early ones down with them.</p>
<div class="fig wide" id="dp-jk"><div class="figtitle">Jumping knowledge: keep every layer</div>
  <div class="controls">
    <label>layers $K$ <input type="range" id="dp-jk-k" min="1" max="16" step="1" value="6"><output id="dp-jk-ko">6</output></label>
    <label>$f_{JK}$ <select id="dp-jk-f">
      <option value="last">none: z = h^K (last layer)</option>
      <option value="concat">concatenate all layers</option>
      <option value="max">element-wise max over layers</option>
      <option value="mean">mean over layers</option>
    </select></label>
    <span class="mono">click a node in the scatter to inspect it</span>
  </div>
  <div class="row"><div class="stage" id="dp-jk-stack"></div><div class="stage" id="dp-jk-sc"></div><div class="stage" id="dp-jk-pl"></div></div>
  <div class="readout" id="dp-jk-read"></div>
  <p class="cap">Same graph and propagation as above. Left: the selected node's representation at every layer, $h^0$ to $h^K$ (rows), and the resulting $z$. Middle: $z$ for all nodes (for concatenation, projected on its first two principal components), same axes as $h^0$. Right: $\mu(Z)=\sqrt{E(Z)}$ against $K$ for the four choices of $f_{JK}$. Without JK it falls exponentially. Concatenation contains $h^0$, so $\mu(Z)\ge\mu(H^0)$ for every $K$; max and mean decay far more slowly.</p>
</div>
<details class="think"><summary><span>If concatenation can never oversmooth, why not use 50 layers with JK?</span></summary><div><p>The deep layers are almost identical for all nodes. They add dimensions, and parameters in the next module, but no new information. JK protects the early layers; it does not make the late ones useful. In practice JK networks keep a moderate depth.</p></div></details>
<h3>The remedies side by side</h3>
<div class="tbl"><table>
<tr><th>Remedy</th><th>What the node remembers</th><th>Depth</th></tr>
<tr><td>Skip connection</td><td>the previous step, explicitly</td><td rowspan="2">up to about 5 layers</td></tr>
<tr><td>Gating</td><td>a part of the previous step, coordinate by coordinate</td></tr>
<tr><td>GRU / LSTM</td><td>what the cell decides to keep; the memory is hidden inside it</td><td>around 10 layers</td></tr>
<tr><td>Jumping Knowledge</td><td>all the layers</td><td>moderate</td></tr>
</table></div>

<h2>Graph pooling: one vector per graph</h2>
<p class="prio core"><b>Core</b> The result must be <em>invariant</em>, not equivariant. Sum and mean are the baseline, enough for small graphs such as molecules (L12).</p>
<p>Is this molecule toxic? The question is about the whole graph, so we need one vector $z_G\in\mathbb{R}^d$ instead of one per node. Building it from the node embeddings is <strong>graph pooling</strong>. The order of the nodes must not matter, so the result must be permutation <a href="#gnn-basics">invariant</a>: rename the nodes, and $z_G$ stays the same.</p>
<p>Equivariant would mean that the output is reordered together with the nodes. That is right for a table of node vectors, but here there is only one vector.</p>
<p>It is the problem of the <a href="#gnn-aggregators">previous page</a> again, with all the nodes in place of the neighbours, so every set aggregator can be used.</p>
<h3>a) Sum or mean</h3>
<div class="formula">$$z_G = \frac{\sum_{u\in V} z_u}{f_n(|V|)}$$</div>
<p>Add up all the node vectors, then divide by $f_n$, a function of the number of nodes. With $f_n = 1$ you get the sum, with $f_n(|V|) = |V|$ the mean.</p>
<p><strong>Which one?</strong> The sum keeps the size of the graph, and the mean forgets it. Suppose two nodes carry $1$ and $3$: the sum is 4 and the mean is 2. Two copies of the same graph give sum 8, but the mean is still 2.</p>
<p>This is sufficient for small graphs. In a large graph, one sum or mean over very many nodes hides most of the details.</p>
<h3>b) LSTM + attention (Set2Set-style)</h3>
<p class="prio know"><b>Know the idea</b> The graph vector is the query, and each node is weighted by how much it helps to describe the graph (L12).</p>
<p>In a sum all nodes count the same. But for the question “is this molecule toxic?” a few atoms may matter much more than the others. So use <a href="#gnn-aggregators">attention</a>, with the graph as the one who asks.</p>
<div class="box"><div class="lbl">Set2Set in three lines</div><ol>
<li><strong>Ask:</strong> build a query vector, the current question about the graph.</li>
<li><strong>Answer:</strong> score every node against the query, turn the scores into weights with a softmax, and take the weighted sum of the nodes.</li>
<li><strong>Repeat $T$ times:</strong> an LSTM reads the answer and forms a better query. At the end, join all the answers.</li>
</ol><p>So it is a weighted sum where the weights are learned and refined, while in the plain sum they are all 1.</p></div>
<p><strong>One round, with numbers.</strong> Three nodes carry $1,3,5$, and their scores are $0,0,2$. The softmax gives the weights $0.11, 0.11, 0.79$, and the answer is about $4.4$. The plain mean is 3: the third node counts most.</p>
<p>A weighted sum ignores the order of the nodes, so the result is invariant.</p>
<details class="think"><summary><span>The equations of one step</span></summary><div>
<p>Start from $q_0 = o_0 = \mathbf 0$. At step $t=1,\dots,T$:</p>
<div class="formula">$$q_t = \mathrm{LSTM}(o_{t-1}, q_{t-1}),\quad e_{u,t} = f_a(z_u, q_t),\quad a_{u,t} = \operatorname{softmax}_u(e_{u,t}),\quad o_t = \sum_{u\in V} a_{u,t}\, z_u$$</div>
<ul>
<li>$q_t$ is the <strong>query vector</strong>: the question. The LSTM makes it depend on the previous answers.</li>
<li>$e_{u,t}$ is the score of node $u$, from an attention function $f_a$. The softmax turns the scores into weights $a_{u,t}$.</li>
<li>$o_t$ is the answer: a weighted sum of the nodes.</li>
</ul>
<p>The graph vector is all the answers together: $z_G = o_1\,\Vert\, o_2\,\Vert\,\dots\,\Vert\, o_T$.</p>
</div></details>

<h2>Graph coarsening: pool in steps, following the structure</h2>
<p class="prio core"><b>Core</b> The only thing you need is the assignment matrix $S$ (L12).</p>
<p>The methods above throw all the nodes into one bag and ignore the edges. <strong>Graph coarsening</strong> uses them. Think of a road map: from far away you see cities instead of streets, and from further away regions instead of cities.</p>
<div class="box"><div class="lbl">Graph coarsening in three lines</div><ol>
<li><strong>Group:</strong> put the nodes into clusters.</li>
<li><strong>Shrink:</strong> each cluster becomes one node of a smaller graph, with new features and new edges.</li>
<li><strong>Repeat:</strong> run a GNN on the small graph, then cluster the clusters, until one big node covers the graph. Its vector is $z_G$.</li>
</ol><p>So sum pooling goes from $n$ nodes to one vector in a single jump, while coarsening goes there in steps that follow the structure.</p></div>
<p><strong>All you need is the assignment matrix $S$.</strong> It has one row per node and one column per cluster, and no negative entries: $S\in\mathbb{R}^{n\times c}_{\ge 0}$. The entry $S_{u,i}$ says how strongly node $u$ belongs to cluster $i$. In the simplest case each row has a single 1. A row like $(0.8,\,0.2)$ is also allowed: the node belongs mostly to the first cluster.</p>
<p>$S$ comes from a clustering function, $S = f_C(G, Z)$, which can look at the graph and at the embeddings. Then two products give the smaller graph:</p>
<div class="formula">$$A_{new} = S^\top A S\in\mathbb{R}^{c\times c}, \qquad X_{new} = S^\top X\in\mathbb{R}^{c\times d}$$</div>
<p>$X_{new}$ holds one feature vector per cluster. $A_{new}$ says how strongly the clusters are connected.</p>
<p><strong>Example.</strong> The path 1–2–3 with features $5,1,4$ and clusters $\{1,2\}$ and $\{3\}$:</p>
<div class="formula">$$S=\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix},\qquad A_{new}=\begin{bmatrix}2&1\\1&0\end{bmatrix},\qquad X_{new}=\begin{bmatrix}5+1\\4\end{bmatrix}=\begin{bmatrix}6\\4\end{bmatrix}$$</div>
<ul>
<li>$X_{new}$ <strong>sums the features</strong> inside each cluster.</li>
<li>Off the diagonal, $A_{new}$ counts the (weighted) <strong>edges between two clusters</strong>: here one, the edge 2–3. On the diagonal, each <strong>internal</strong> edge is counted twice: here 1–2 gives 2. In formulas, $(S^\top AS)_{ij} = \sum_{u,v} S_{ui}A_{uv}S_{vj}$.</li>
</ul>
<p>Running a GNN at each level gives a hierarchy of GNNs, at coarser and coarser scale.</p>
<div class="fig wide" id="dp-co"><div class="figtitle">Coarsening calculator</div>
  <div class="controls">
    <span class="mono">paint cluster:</span>
    <button class="btn ghost on" id="dp-co-c0" type="button">cluster 1</button>
    <button class="btn ghost" id="dp-co-c1" type="button">cluster 2</button>
    <button class="btn ghost" id="dp-co-c2" type="button">cluster 3</button>
    <button class="btn ghost" id="dp-co-tri" type="button">three triangles</button>
    <button class="btn ghost" id="dp-co-two" type="button">two halves</button>
    <label><input type="checkbox" id="dp-co-soft"> soft assignment</label>
  </div>
  <div class="row"><div class="stage" id="dp-co-g"></div><div class="stage" id="dp-co-cg"></div></div>
  <div class="stage" id="dp-co-m"></div>
  <div class="readout" id="dp-co-read"></div>
  <p class="cap">Pick a cluster colour and click nodes to assign them. $S$ has one row per node and one column per cluster. Right: the coarsened graph $A_{new}=S^\top AS$, edge labels = off-diagonal entries, "self" = diagonal (twice the internal edges). "Soft assignment" gives each node 0.8 to its cluster and 0.1 to the others, as a learned pooling layer such as DiffPool would: every cluster pair now gets a small fractional connection.</p>
</div>
<p><strong>Who makes $S$?</strong> For the formulas it does not matter. You can run a classic algorithm first, such as Louvain or spectral clustering. Then $S$ is just a constant, like $A$. Or the clustering can be differentiable, that is, a part of the network. Then training also adjusts the clusters to suit the task.</p>
<div class="warn box"><div class="lbl">The catch</div><p>Coarsening can give strong results, but the notes call it unstable and difficult to train. When the clustering is learned, errors early in the hierarchy propagate to the next levels.</p></div>
<details class="think"><summary><span>Is $S^\top AS$ permutation invariant?</span></summary><div><p>Relabel the nodes: $A\to PAP^\top$. If the clustering is equivariant, $S\to PS$ (each node keeps its cluster row). Then $(PS)^\top PAP^\top (PS) = S^\top P^\top P A P^\top P S = S^\top AS$. The same holds for $S^\top X$. So the coarsened graph does not depend on the node order, as long as the cluster labels themselves come out the same.</p></div></details>

<h2>Generalised message passing: edges and graph have states too</h2>
<p class="prio know"><b>Know the idea</b> The overall picture (L12).</p>
<p>So far only the nodes carry vectors. But edges can have information of their own, such as the type of a chemical bond. And sometimes it helps to have a vector for the whole graph, like a noticeboard that every node can read and that is rewritten at each layer.</p>
<p>Battaglia et al. (2018) give a <strong>state</strong> (a vector that is updated at each layer) to the <strong>edges</strong> and to the <strong>whole graph</strong> as well. Each layer updates the three in this order: edges, nodes, graph. Each step uses what the previous step has just computed.</p>
<div class="tbl"><table>
<tr><th>Step</th><th>Reads</th><th>Writes</th></tr>
<tr><td>1. edge update</td><td>the edge, its two endpoints, the graph state</td><td>a new state per edge (the "message")</td></tr>
<tr><td>2. node aggregate + update</td><td>incoming edge states, own state, graph state</td><td>a new state per node</td></tr>
<tr><td>3. graph update</td><td>all nodes, all edges (pooled), old graph state</td><td>a new global state $h_G$</td></tr>
</table></div>
<details class="think"><summary><span>The same three steps as formulas</span></summary><div>
<div class="formula">$$\begin{aligned}
h_{(u,v)}^{k} &= \mathrm{UPDATE}_{edge}\big(h_{(u,v)}^{k-1},\, h_u^{k-1},\, h_v^{k-1},\, h_G^{k-1}\big)\\
m_u^{k} &= \mathrm{AGGREGATE}_{node}\big(\{h_{(u,v)}^{k} : v\in N(u)\}\big)\\
h_u^{k} &= \mathrm{UPDATE}_{node}\big(h_u^{k-1},\, m_u^{k},\, h_G^{k-1}\big)\\
h_G^{k} &= \mathrm{UPDATE}_{graph}\big(h_G^{k-1},\, \{h_u^{k} : u\in V\},\, \{h_{(u,v)}^{k} : (u,v)\in E\}\big)
\end{aligned}$$</div>
<p><strong>Indices.</strong> The notes mix $t-1$, $t$ and $t+1$ in the same equations. The consistent reading, used here: each layer reads the states of layer $k-1$, and the node and graph steps also use the states just computed in the same layer.</p>
</div></details>
<p>Every model of these three pages is a special case:</p>
<ul>
<li>GCN, GAT and GraphSAGE use only the node part. The “state” of an edge is just the embedding of the sender (in GAT, multiplied by a weight that also depends on the receiver).</li>
<li>The pooling of a whole graph is a final graph update.</li>
</ul>
<p>With explicit edge and graph states, you can also define losses for <strong>edge-level and graph-level tasks</strong> directly on those vectors.</p>
<p>Generality has a price: training is less stable and needs much more data. You can drop the steps you do not need.</p>
<details class="think"><summary><span>JK, pooling and generalised message passing in PyTorch Geometric</span></summary><div>
<pre><code>from torch_geometric.nn import JumpingKnowledge, global_mean_pool, global_add_pool, Set2Set, MetaLayer

jk = JumpingKnowledge(mode='cat')          # or 'max', or 'lstm'
z_u = jk([h0, h1, h2, h3])                 # list of per-layer node embeddings
z_G = global_mean_pool(z_u, batch.batch)   # one vector per graph in the mini-batch
readout = Set2Set(in_channels=z_u.size(-1), processing_steps=3)   # LSTM + attention readout
# MetaLayer(edge_model, node_model, global_model) implements Battaglia's GN block</code></pre>
</div></details>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Each layer averages a node with its neighbours, so with many layers all the embeddings become equal, and no classifier can separate them. We measure this with the Dirichlet energy: oversmoothing means that it goes to zero exponentially with depth. MAD is not a valid measure, because cosine 1 means same direction, not same vector. The remedies act on UPDATE and give the node a memory: a skip connection, a gate that mixes old and new, a GRU, or Jumping Knowledge, which uses all the layers. For a whole graph we need an invariant pooling. Sum or mean is enough for small graphs. Coarsening follows the structure: an assignment matrix $S$ gives a smaller graph, $S^\top AS$ and $S^\top X$, and we repeat.”</p></div>

<h2>Papers from the exam list</h2>
<div class="paper"><b>Relational Inductive Biases, Deep Learning, and Graph Networks</b><span class="who">Battaglia, Hamrick, Bapst, Sanchez-Gonzalez, Zambaldi, Malinowski, et al. · 2018</span>
<p class="note">A position paper plus framework. It argues that structured, relational representations are needed for combinatorial generalisation, and defines the <strong>graph network (GN) block</strong>: edge, node and global update functions with aggregations between them, as in the generalised message passing above. MPNNs, GCN-style models, Deep Sets and relation networks appear as special cases. Implementing it means building GN blocks (PyG's <code>MetaLayer</code> or DeepMind's graph_nets library) and testing which components matter, for example on graph-level prediction such as molecules (QM9) or simple physical systems where edge and global states are natural.</p></div>
`,
    init(root) {
      const { el, graph, plot, matrix, color, la } = MLG;
      const q = s => root.querySelector(s);
      const C = community();
      const sc = 0.66;

      // ---------- oversmoothing live ----------
      (function () {
        let seed = 3, X0 = feats(C.n, seed);
        const ks = q('#dp-os-k'), ko = q('#dp-os-ko'), mode = q('#dp-os-mode'), as = q('#dp-os-a'), ao = q('#dp-os-ao');
        const g = graph(q('#dp-os-g'), { nodes: C.g.nodes.map(nd => ({ id: nd.id, label: nd.label, x: nd.x * sc, y: nd.y * sc })), edges: C.g.edges }, { width: 346, height: 228, r: 10 });
        function run(m, a) {
          const out = [X0]; for (let k = 1; k <= 30; k++) {
            const H = out[k - 1], PH = la.mul(C.P, H);
            out.push(m === 'plain' ? PH : m === 'res' ? la.add(la.scale(H, a), la.scale(PH, 1 - a)) : la.add(la.scale(PH, 1 - a), la.scale(X0, a)));
          }
          return out;
        }
        function draw() {
          const k = +ks.value, a = +as.value; ko.textContent = k; ao.textContent = a.toFixed(2);
          as.disabled = mode.value === 'plain';
          const Hs = run(mode.value, a), H = Hs[k];
          const m0 = Math.max(...X0.map(r => Math.abs(r[0] - 0.6))) || 1;
          g.nodeStyle((nd, i) => ({ fill: color.div((H[i][0] - 0.6) / m0), light: Math.abs((H[i][0] - 0.6) / m0) < 0.5 }));
          // scatter with axes fixed by X0
          const xs = X0.map(r => r[0]), ys = X0.map(r => r[1]);
          const pad = 0.3, xr = [Math.min(...xs) - pad, Math.max(...xs) + pad], yr = [Math.min(...ys) - pad, Math.max(...ys) + pad];
          plot(q('#dp-os-sc'), { width: 250, height: 250, x: xr, y: yr, xlabel: 'feature 1', ylabel: 'feature 2', xticks: 4, yticks: 4,
            points: H.map((r, i) => ({ x: r[0], y: r[1], r: 4.5, color: color.cat(C.block[i] ? 1 : 0) })) });
          // energy plot
          const lg = x => Math.log10(Math.max(x, 1e-12));
          const En = Hs.map(h => energy(h, C.N)), Md = Hs.map(h => mad(h, C.N));
          const plain = mode.value === 'plain' ? null : run('plain', 0).map(h => energy(h, C.N));
          const all = [...En, ...Md, ...(plain || [])].map(lg);
          const y0 = Math.floor(Math.min(...all)), y1 = Math.ceil(Math.max(...all));
          const lines = [];
          if (plain) lines.push({ pts: plain.map((e, i) => [i, lg(e)]), color: color.token('--line'), width: 1.5 });
          lines.push({ pts: En.map((e, i) => [i, lg(e)]), color: color.token('--node') }, { pts: Md.map((e, i) => [i, lg(e)]), color: color.token('--mark'), dash: '5 3' });
          const pl = plot(q('#dp-os-pl'), { width: 290, height: 250, x: [0, 30], y: [y0, y1], xticks: 6, yticks: Math.min(6, y1 - y0), xlabel: 'depth k', ylabel: 'log₁₀', tickFmt: v => Number.isInteger(v) ? v : '',
            lines, points: [{ x: k, y: lg(En[k]), color: color.token('--node'), r: 6 }, { x: k, y: lg(Md[k]), color: color.token('--mark'), r: 5 }] });
          const t1 = el('text', { x: 250, y: 26, 'text-anchor': 'end', text: '— Dirichlet E' }, pl.svg); t1.style.fill = color.token('--node'); t1.style.font = '600 10px var(--f-mono)';
          const t2 = el('text', { x: 250, y: 40, 'text-anchor': 'end', text: '- - MAD' }, pl.svg); t2.style.fill = color.token('--mark'); t2.style.font = '600 10px var(--f-mono)';
          const rate = k > 0 ? Math.pow(En[k] / En[0], 1 / k) : null;
          q('#dp-os-read').textContent =
            `depth k = ${k}    E(H${sup(k)}) = ${num(En[k], 4)}    μ = √E = ${num(Math.sqrt(En[k]), 4)}    MAD = ${num(Md[k], 4)}\n` +
            `E(H${sup(k)}) / E(H⁰) = ${num(En[k] / En[0], 4)}` + (rate ? `    average shrink factor per layer = ${num(rate, 3)}` : '') +
            `\nnode 0 now: (${num(H[0][0], 3)}, ${num(H[0][1], 3)})    node 19 now: (${num(H[19][0], 3)}, ${num(H[19][1], 3)})`;
        }
        [ks, as].forEach(c => c.addEventListener('input', draw)); mode.addEventListener('change', draw);
        q('#dp-os-new').addEventListener('click', () => { seed++; X0 = feats(C.n, seed); draw(); });
        draw();
      })();

      // ---------- jumping knowledge ----------
      (function () {
        const X0 = feats(C.n, 3);
        const Hs = [X0]; for (let k = 1; k <= 16; k++) Hs.push(la.mul(C.P, Hs[k - 1]));
        const ks = q('#dp-jk-k'), ko = q('#dp-jk-ko'), fs = q('#dp-jk-f');
        let sel = 0;
        function Z(K, f) {
          return X0.map((_, u) => {
            const L = Hs.slice(0, K + 1).map(H => H[u]);
            if (f === 'last') return L[K].slice();
            if (f === 'concat') return L.flat();
            if (f === 'max') return [0, 1].map(j => Math.max(...L.map(h => h[j])));
            return [0, 1].map(j => L.reduce((s, h) => s + h[j], 0) / L.length);
          });
        }
        function pca2(Zm) {
          const n = Zm.length, d = Zm[0].length, mu = Array.from({ length: d }, (_, j) => Zm.reduce((s, r) => s + r[j], 0) / n);
          const Cz = Zm.map(r => r.map((x, j) => x - mu[j])); const Cov = la.mul(la.T(Cz), Cz);
          const { vectors } = la.eigSym(Cov); const v1 = vectors[d - 1], v2 = vectors[d - 2];
          const m0 = X0.reduce((s, r) => s + r[0], 0) / n, m1 = X0.reduce((s, r) => s + r[1], 0) / n;
          return Cz.map(r => [m0 + la.dot(r, v1), m1 + la.dot(r, v2)]);
        }
        const mu = Zm => Math.sqrt(energy(Zm, C.N));
        const curves = {}; ['last', 'concat', 'max', 'mean'].forEach(f => { curves[f] = Array.from({ length: 16 }, (_, i) => mu(Z(i + 1, f))); });
        const names = { last: 'last layer', concat: 'concat', max: 'max', mean: 'mean' };
        function draw() {
          const K = +ks.value, f = fs.value; ko.textContent = K;
          const Zm = Z(K, f);
          // stack for the selected node
          const stack = Hs.slice(0, K + 1).map(H => H[sel]);
          const box = q('#dp-jk-stack'); box.innerHTML = '';
          el('div', { class: 'mono', text: `node ${sel}: h⁰ … h${sup(K)}` }, box);
          const m1 = el('div', {}, box); matrix(m1, stack, { rows: stack.map((_, k) => 'h' + sup(k)), cols: ['1', '2'], fmt: x => num(x, 2), heat: 'div' });
          el('div', { class: 'mono', text: f === 'concat' ? `z = all ${2 * (K + 1)} numbers above, in one vector` : `z (${names[f]})`, style: 'margin-top:6px' }, box);
          if (f !== 'concat') { const m2 = el('div', {}, box); matrix(m2, [Zm[sel]], { rows: ['z'], cols: ['1', '2'], fmt: x => num(x, 2), heat: 'div' }); }
          // scatter
          const P2 = f === 'concat' ? pca2(Zm) : Zm;
          const xs = X0.map(r => r[0]), ys = X0.map(r => r[1]);
          const all = [...P2, ...X0];
          const xr = [Math.min(...all.map(r => r[0])) - .3, Math.max(...all.map(r => r[0])) + .3], yr = [Math.min(...all.map(r => r[1])) - .3, Math.max(...all.map(r => r[1])) + .3];
          const sp = plot(q('#dp-jk-sc'), { width: 250, height: 250, x: xr, y: yr, xticks: 4, yticks: 4, xlabel: f === 'concat' ? 'PC 1' : 'z₁', ylabel: f === 'concat' ? 'PC 2' : 'z₂',
            points: P2.map((r, i) => ({ x: r[0], y: r[1], r: i === sel ? 7 : 4.5, color: i === sel ? color.token('--ink') : color.cat(C.block[i] ? 1 : 0), title: 'node ' + i })) });
          sp.svg.querySelectorAll('circle').forEach((c, i) => { c.style.cursor = 'pointer'; c.addEventListener('click', () => { sel = i; draw(); }); });
          // mu curves
          const lg = x => Math.log10(Math.max(x, 1e-12));
          const vals = Object.values(curves).flat().map(lg); const y0 = Math.floor(Math.min(...vals)), y1 = Math.ceil(Math.max(...vals));
          const keys = ['last', 'concat', 'max', 'mean'];
          const pl = plot(q('#dp-jk-pl'), { width: 290, height: 250, x: [1, 16], y: [y0, y1], xticks: 5, yticks: Math.min(6, y1 - y0), xlabel: 'layers K', ylabel: 'log₁₀ μ(Z)', tickFmt: v => Number.isInteger(v) ? v : v.toFixed(0),
            lines: keys.map((key, c) => ({ pts: curves[key].map((v, i) => [i + 1, lg(v)]), color: color.cat(c), width: key === f ? 3 : 1.4 })),
            points: [{ x: K, y: lg(curves[f][K - 1]), r: 6, color: color.cat(keys.indexOf(f)) }] });
          keys.forEach((key, c) => { const t = el('text', { x: 54, y: 168 + 12 * c, text: names[key] }, pl.svg); t.style.fill = color.cat(c); t.style.font = '600 10px var(--f-mono)'; });
          q('#dp-jk-read').textContent =
            `K = ${K}, f_JK = ${names[f]}:  μ(Z) = ${num(curves[f][K - 1], 4)}    (last layer only: ${num(curves.last[K - 1], 4)};  μ(H⁰) = ${num(mu(X0), 3)})\n` +
            `dimension of z: ${f === 'concat' ? 2 * (K + 1) : 2}`;
        }
        ks.addEventListener('input', draw); fs.addEventListener('change', draw); draw();
      })();

      // ---------- coarsening ----------
      (function () {
        const pos = [[50, 70], [60, 190], [135, 130], [225, 130], [290, 55], [300, 200], [385, 130], [455, 65], [460, 195]];
        const E = [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5], [6, 7], [6, 8], [7, 8], [2, 3], [5, 6], [4, 7]];
        const X = [[1, 0], [1, 1], [0, 1], [2, 0], [1, 0], [0, 2], [1, 1], [0, 0], [2, 1]];
        const n = 9, A = la.adj(n, E);
        let asg = [0, 0, 0, 1, 1, 1, 2, 2, 2], paint = 0;
        const soft = q('#dp-co-soft');
        const g = graph(q('#dp-co-g'), { nodes: pos.map((p, i) => ({ id: i, label: String(i + 1), x: p[0], y: p[1] })), edges: E.map(([s, t]) => ({ s, t })) }, { width: 500, height: 250, r: 15 });
        g.onClick(id => { asg[id] = paint; draw(); });
        const btns = [0, 1, 2].map(c => q('#dp-co-c' + c));
        btns.forEach((b, c) => { b.style.borderColor = color.cat(c); b.addEventListener('click', () => { paint = c; btns.forEach((x, j) => x.classList.toggle('on', j === c)); }); });
        q('#dp-co-tri').addEventListener('click', () => { asg = [0, 0, 0, 1, 1, 1, 2, 2, 2]; draw(); });
        q('#dp-co-two').addEventListener('click', () => { asg = [0, 0, 0, 0, 1, 1, 1, 1, 1]; draw(); });
        soft.addEventListener('change', draw);
        function draw() {
          const S = asg.map(c => [0, 1, 2].map(j => soft.checked ? (j === c ? 0.8 : 0.1) : +(j === c)));
          const An = la.mul(la.mul(la.T(S), A), S), Xn = la.mul(la.T(S), X);
          g.nodeStyle((nd, i) => ({ fill: color.cat(asg[i]) }));
          const used = [0, 1, 2].filter(c => asg.includes(c));
          // coarsened graph
          const W = 300, H = 250, svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'coarsened graph' });
          const cp = [0, 1, 2].map(c => { const mem = asg.map((a, i) => a === c ? i : -1).filter(i => i >= 0); if (!mem.length) return null; return [20 + mem.reduce((s, i) => s + pos[i][0], 0) / mem.length * 0.52, 40 + mem.reduce((s, i) => s + pos[i][1], 0) / mem.length * 0.62]; });
          // spread overlapping centroids
          for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) if (cp[i] && cp[j] && Math.hypot(cp[i][0] - cp[j][0], cp[i][1] - cp[j][1]) < 70) { cp[j] = [cp[j][0] + 40, cp[j][1] + 60]; }
          const maxW = Math.max(1e-9, ...[0, 1, 2].flatMap(i => [0, 1, 2].filter(j => j !== i).map(j => An[i][j])));
          for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) {
            if (!cp[i] || !cp[j] || An[i][j] < 1e-9) continue;
            const l = el('line', { x1: cp[i][0], y1: cp[i][1], x2: cp[j][0], y2: cp[j][1] }, svg); l.style.stroke = color.token('--edge'); l.style.strokeWidth = 1 + 5 * An[i][j] / maxW; l.style.opacity = .7;
            const t = el('text', { class: 'g-elab', x: (cp[i][0] + cp[j][0]) / 2, y: (cp[i][1] + cp[j][1]) / 2, text: num(An[i][j], 2) }, svg);
          }
          [0, 1, 2].forEach(c => {
            if (!cp[c]) return;
            const mem = asg.filter(a => a === c).length;
            const r = 14 + 4 * Math.sqrt(mem);
            const ci = el('circle', { cx: cp[c][0], cy: cp[c][1], r }, svg); ci.style.fill = color.cat(c); ci.style.stroke = color.token('--surface'); ci.style.strokeWidth = 2.5;
            const t = el('text', { x: cp[c][0], y: cp[c][1] + 4, 'text-anchor': 'middle', text: 'C' + (c + 1) }, svg); t.style.fill = '#fff'; t.style.font = '700 12px var(--f-display)';
            el('text', { class: 'p-tick', x: cp[c][0], y: cp[c][1] + r + 13, 'text-anchor': 'middle', text: 'self ' + num(An[c][c], 2) }, svg);
          });
          el('text', { class: 'p-label', x: 8, y: 16, text: 'A_new = SᵀAS' }, svg);
          const cg = q('#dp-co-cg'); cg.innerHTML = ''; cg.appendChild(svg);
          // matrices
          const box = q('#dp-co-m'); box.innerHTML = ''; box.style.display = 'flex'; box.style.flexWrap = 'wrap'; box.style.gap = '14px';
          const part = (title, M, o) => { const d = el('div', {}, box); el('div', { class: 'mono', text: title }, d); const m = el('div', {}, d); matrix(m, M, o); };
          const cl = ['C1', 'C2', 'C3'];
          part('S  (n × c)', S, { rows: pos.map((_, i) => i + 1), cols: cl, fmt: x => num(x, 1) });
          part('Aₙₑw = SᵀAS', An, { rows: cl, cols: cl, fmt: x => num(x, 2), heat: true, hot: (i, j) => i === j });
          part('Xₙₑw = SᵀX', Xn, { rows: cl, cols: ['x₁', 'x₂'], fmt: x => num(x, 2), heat: true });
          const internal = c => E.filter(([s, t]) => asg[s] === c && asg[t] === c).length;
          q('#dp-co-read').textContent = soft.checked
            ? 'soft S: every entry of SᵀAS is a weighted edge count Σ S_uc·A_uv·S_vc′, so even clusters with no edge between them get a small positive weight.'
            : used.map(c => `C${c + 1}: ${asg.filter(a => a === c).length} nodes, ${internal(c)} internal edges → diagonal ${num(An[c][c], 0)} = 2 × ${internal(c)};  features summed: (${num(Xn[c][0], 1)}, ${num(Xn[c][1], 1)})`).join('\n') +
              '\noff-diagonal entries = number of edges between the two clusters';
        }
        draw();
      })();
    },
    quiz: [
      { q: String.raw`Path graph 1–2–3 with scalar features $x = (0, 1, 3)$. Using the notes' definition $E(X)=\frac1n\sum_u\sum_{v\in N(u)}(x_u-x_v)^2$, what is $E$?`, a: ['$5/3$', '$10/3$', '$10$', '$5$'], correct: 1, why: String.raw`The edges contribute $(0-1)^2=1$ and $(1-3)^2=4$. The double sum counts each edge from both ends: $2(1+4)=10$, divided by $n=3$ gives $10/3$. ($5/3$ is the version that counts each edge once, $\frac1n\lVert B^\top X\rVert_F^2$.)` },
      { q: 'All neighbouring node embeddings have cosine similarity exactly 1, so MAD $= 0$. What can you conclude?', a: ['All embeddings are equal', 'The Dirichlet energy is also 0', 'The graph is disconnected', 'Neighbouring embeddings point in the same direction, but they may have different lengths'], correct: 3, why: 'Cosine ignores length: $x$ and $5x$ have cosine 1. So MAD $=0$ does not imply equal embeddings, axiom 1 fails, and the Dirichlet energy can still be large. That is why the notes prefer the Dirichlet energy.' },
      { q: String.raw`Which fact gives the triangle inequality $\mu(X+Y)\le\mu(X)+\mu(Y)$ for $\mu=\sqrt{E}$?`, a: [String.raw`$\mu(X)$ is a constant times $\lVert B^\top X\rVert_F$, $B^\top$ is linear, and the Frobenius norm satisfies the triangle inequality`, String.raw`$E$ is a sum of squares, so it is non-negative`, 'Mean aggregation is a contraction', 'The Laplacian is positive semi-definite'], correct: 0, why: String.raw`$\mu(X+Y)=c\lVert B^\top X+B^\top Y\rVert_F\le c(\lVert B^\top X\rVert_F+\lVert B^\top Y\rVert_F)$. Without the square root ($E$ itself) the triangle inequality would fail.` },
      { q: String.raw`Path 1–2–3–4, hard clusters $\{1,2\}$ and $\{3,4\}$. What is $S^\top A S$?`, a: [String.raw`$\begin{bmatrix}1&1\\1&1\end{bmatrix}$`, String.raw`$\begin{bmatrix}2&1\\1&2\end{bmatrix}$`, String.raw`$\begin{bmatrix}2&0\\0&2\end{bmatrix}$`, String.raw`$\begin{bmatrix}1&0\\0&1\end{bmatrix}$`], correct: 1, why: 'Each cluster has one internal edge, counted twice on the diagonal (once as $(u,v)$, once as $(v,u)$): 2. One edge (2–3) joins the clusters: off-diagonal 1.' },
      { q: 'In the oversmoothing figure, which update keeps the Dirichlet energy away from zero however deep you go?', a: ['plain mean propagation', String.raw`residual $H\leftarrow\alpha H+(1-\alpha)\tilde D^{-1}\tilde AH$`, String.raw`skip to input $H\leftarrow(1-\alpha)\tilde D^{-1}\tilde AH+\alpha H^0$`, 'none of them, oversmoothing is unavoidable'], correct: 2, why: String.raw`The residual version is still a (lazy) averaging operator, so it converges to consensus, only more slowly. Re-injecting $H^0$ at every layer gives a fixed point $\alpha\big(I-(1-\alpha)\tilde D^{-1}\tilde A\big)^{-1}H^0$ that keeps differences between nodes.` },
      { q: String.raw`Why can a JK network with $f_{JK}=$ concatenation not oversmooth in the sense $\mu(Z)\to 0$?`, a: [String.raw`Because $z_u$ contains $h_u^0$, so $\mu(Z)\ge\mu(H^0)$`, 'Because concatenation is non-linear', 'Because JK removes the self-loops', 'Because the layers are trained jointly'], correct: 0, why: String.raw`The Dirichlet energy of a concatenation is the sum of the energies of its blocks, $E(Z)=\sum_k E(H^k)\ge E(H^0)$. The deep blocks still collapse; they just cannot drag the early ones with them.` },
      { q: 'Spot the mistake: "A GNN oversmooths if its Dirichlet energy decreases as layers are added."', a: ['Correct as stated', 'The definition requires exponential decay towards zero, $\\mu(H^k)\\le C_1e^{-C_2k}$, not just any decrease', 'Oversmoothing means the energy increases', 'Oversmoothing is defined with MAD, not energy'], correct: 1, why: 'Some smoothing is the point of message passing. The axiomatic definition is about collapse at an exponential rate in the depth.' },
      { q: 'In a Battaglia-style graph network block, in which order are the states updated within one layer?', a: ['graph, then nodes, then edges', 'nodes, then edges, then graph', 'edges, then nodes, then graph', 'all at the same time from the previous layer'], correct: 2, why: 'Edges first (they use endpoints and the global state), then nodes aggregate their new edge states, then the global state pools the new nodes and edges.' }
    ]
  });
})();
