/* Node embeddings I: the encoder–decoder framework and the matrix-factorization family
   (LLE, Laplacian Eigenmaps, Graph Factorization, GraRep, HOPE). Lectures 7–8. */
MLG.page({
  id: 'embed-factor',
  order: 10,
  part: 'Node embeddings',
  title: 'Node embeddings by matrix factorization',
  short: 'Embeddings by factorization',
  lectures: 'L7–L8',
  prereqs: ['label-spreading', 'ml-toolbox'],
  blurb: 'How to turn every node into a short vector so that geometry reflects the graph. One framework (encoder, decoder, similarity, loss) and five classic methods that solve it with linear algebra: LLE, Laplacian Eigenmaps, Graph Factorization, GraRep and HOPE.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Give every node a short vector, so that nodes that are similar in the graph have similar vectors. A method is defined by three choices: how to compare two vectors, which similarity of the graph to keep, and how to measure the error. This page shows five classic methods.</p></div>

<h2>From one number to a vector per node</h2>
<p class="prio core"><b>Core</b> This framework is used for every method that follows (L7).</p>
<p>In <a href="#label-spreading">label spreading</a> each node had one score $f_u$ per class, kept smooth along the edges, and labels to hold it in place. Now we drop the labels and learn $d$ numbers per node, its <strong>embedding</strong>. We get a table of features built from the graph alone, which any ordinary classifier can use.</p>
<p>Think of drawing a map of a social network. Each person gets coordinates. Later someone takes a ruler and guesses from the map who knows whom. A good map is one where the guesses match the real relationships. In this picture:</p>
<ul>
<li>the <strong>encoder</strong> gives the coordinates: $\mathrm{ENC}: V\to\mathbb{R}^d$, $\;\mathrm{ENC}(u)=\mathbf{z}_u$;</li>
<li>the <strong>decoder</strong> is the ruler: $\mathrm{DEC}: \mathbb{R}^d\times\mathbb{R}^d\to\mathbb{R}^+$ takes two vectors and returns a similarity, or the probability of a link. Typical choices are $\mathbf{z}_u^\top\mathbf{z}_v$ and $\lVert\mathbf{z}_u-\mathbf{z}_v\rVert^2$;</li>
<li>the <strong>graph-based similarity</strong> $S_{uv}$ is the truth that the ruler should recover. The simplest is $S=A$: reconstruct the neighbourhood.</li>
</ul>
<p>We want $\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)\approx S_{uv}$, so we minimise an <strong>empirical reconstruction loss</strong> over a set $\mathcal{D}$ of node pairs:</p>
<div class="formula">$$\mathcal{L} = \sum_{(u,v)\in\mathcal{D}} \ell\big(\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v),\, S_{u,v}\big)$$</div>
<p>$\ell:\mathbb{R}\times\mathbb{R}\to\mathbb{R}$ measures the mismatch (squared error, cross-entropy…). The pairs in $\mathcal{D}$ need not be connected, and which pairs you choose matters a lot, as Graph Factorization will show. Some methods minimise the loss by stochastic gradient descent, others exactly, with an eigen- or singular-value decomposition.</p>
<p>Notation: $|V| = n$ nodes, embedding dimension $d \ll n$, and $Z\in\mathbb{R}^{n\times d}$ has the vector $\mathbf{z}_u$ as its row $u$.</p>

<h3>Shallow means: the encoder is a lookup table</h3>
<p>In a <strong>shallow embedding</strong> you <strong>fix</strong> the decoder, the similarity and the loss. The encoder is the table that results: $\mathrm{ENC}(u) = Z_{u,:}$, <span class="hl">read row $u$ of $Z$</span>. It has no formula of its own. The decoder has nothing to learn, which is good news: learning both at once would mean chasing a moving target.</p>
<p>The $n\cdot d$ entries of $Z$ are the only parameters. Nothing is shared between nodes, and node features are not an input of the encoder. Two consequences:</p>
<ul>
<li>It is <strong>transductive</strong>: a node that was not in the graph at training time has no row in $Z$.</li>
<li>The number of parameters grows with the graph.</li>
</ul>
<p>Graph neural networks fix both, by computing $\mathbf{z}_u$ with a shared function of the neighbourhood (see the <a href="#ml-toolbox">ML toolbox</a> on transductive vs inductive).</p>

<h2>One table, many methods</h2>
<p class="prio core"><b>Core</b> The map of L7 and L8. Know which slot each method changes.</p>
<p>Hamilton's book, which the course follows, shows that the classic shallow methods differ only in three slots:</p>
<div class="tbl"><table>
<tr><th>Method</th><th>Decoder</th><th>Similarity $S$</th><th>Loss $\ell$</th></tr>
<tr><td>Laplacian Eigenmaps</td><td>$\lVert\mathbf{z}_u-\mathbf{z}_v\rVert_2^2$</td><td>general</td><td>$\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)\cdot S[u,v]$</td></tr>
<tr><td>Graph Factorization</td><td>$\mathbf{z}_u^\top\mathbf{z}_v$</td><td>$A[u,v]$</td><td>$\lVert\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)-S[u,v]\rVert_2^2$</td></tr>
<tr><td>GraRep</td><td>$\mathbf{z}_u^\top\mathbf{z}_v$</td><td>$A[u,v],\dots,A^k[u,v]$</td><td>$\lVert\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)-S[u,v]\rVert_2^2$</td></tr>
<tr><td>HOPE</td><td>$\mathbf{z}_u^\top\mathbf{z}_v$</td><td>general</td><td>$\lVert\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)-S[u,v]\rVert_2^2$</td></tr>
<tr><td>DeepWalk</td><td>$\dfrac{e^{\mathbf{z}_u^\top\mathbf{z}_v}}{\sum_{k\in V}e^{\mathbf{z}_u^\top\mathbf{z}_k}}$</td><td>$p_G(v\mid u)$</td><td>$-S[u,v]\log\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)$</td></tr>
<tr><td>node2vec</td><td>same as DeepWalk</td><td>$p_G(v\mid u)$ (biased walk)</td><td>$-S[u,v]\log\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)$</td></tr>
</table></div>
<p>The rows form two families:</p>
<ul>
<li><strong>Matrix factorization</strong> (first four rows, plus LLE). Some methods do <em>matrix reconstruction</em>: approximate $S\approx ZZ^\top$ directly (Graph Factorization, GraRep, HOPE). Others are <em>spectral / energy-based</em>: they use $S$ as a smoothness penalty $S_{uv}\lVert\mathbf{z}_u-\mathbf{z}_v\rVert^2$, exactly like graph-based semi-supervised learning (LLE, Laplacian Eigenmaps).</li>
<li><strong>Random-walk approaches</strong> (last two rows): $S$ is a probability estimated from random walks. That is the <a href="#random-walks">next page</a>.</li>
</ul>
<p>In this table DeepWalk and node2vec look almost the same, and they are: same decoder, same loss. The difference is <em>how the walk moves</em>. DeepWalk picks any neighbour with equal probability, while node2vec prefers some of them, through two parameters $p$ and $q$.</p>

<h2>Laplacian Eigenmaps: the energy again, with vectors</h2>
<p class="prio core"><b>Core</b> Remember the matrix form $\mathrm{tr}(Z^\top LZ)$ and why the constraint is needed. How the matrix is decomposed is not important (L8).</p>
<div class="box"><div class="lbl">Laplacian Eigenmaps in three lines</div><ol>
<li><strong>Start:</strong> only the graph is needed. Edges may have weights.</li>
<li><strong>Ask for smoothness:</strong> look for vectors such that linked nodes are close to each other. A constraint keeps the vectors from all becoming equal.</li>
<li><strong>Solve ($Z$):</strong> the answer is a set of eigenvectors: skip the constant one and take the next $d$ smoothest. Each eigenvector is one coordinate for all the nodes, so the vector of a node is a <em>row</em> of $Z$.</li>
</ol><p>So the graph is used as a set of <em>springs</em>: every edge pulls its two nodes together.</p></div>
<p>Laplacian Eigenmaps (Belkin and Niyogi) is <strong>label propagation with embeddings in place of labels</strong>: connected nodes should get nearly the same vector. For one number per node, the energy with $L=D-A$ was</p>
<div class="formula">$$f^\top L f = \tfrac12\sum_{u,v}A_{uv}(f_u-f_v)^2 .$$</div>
<p>Now each column of $Z$ is one such $f$. Add up the energies of the $d$ columns:</p>
<div class="formula">$$\min_Z \tfrac12\sum_{u,v}A_{uv}\lVert\mathbf{z}_u-\mathbf{z}_v\rVert_2^2 = \min_Z \operatorname{tr}(Z^\top L Z)\quad\text{s.t.}\quad Z^\top D Z = I$$</div>
<p><strong>Why the constraint?</strong> An energy only <em>pulls</em> connected nodes together, and nothing pushes anyone apart. Without labels there is a cheap trick: put all nodes at the origin, or all at one other point. Every distance is zero, so the energy is zero, and the embedding is useless. This is called <strong>collapse</strong>. The constraint $Z^\top DZ=I$ forbids it. It is a small $d\times d$ matrix that compares <em>coordinates with coordinates</em>, and each node counts as much as its degree:</p>
<ul>
<li><strong>1 on the diagonal:</strong> each coordinate has a fixed size, so the points cannot all shrink to zero.</li>
<li><strong>0 elsewhere:</strong> two coordinates cannot repeat the same information. Otherwise a 2-D embedding could be a line.</li>
</ul>
<p><strong>The solution</strong> comes from a <strong>generalized eigenproblem</strong> (one Lagrange multiplier per column):</p>
<div class="formula">$$L\mathbf{z} = \lambda D\mathbf{z}\qquad\Longleftrightarrow\qquad \big(D^{-1/2}LD^{-1/2}\big)\mathbf{y}=\lambda\mathbf{y},\;\; \mathbf{z}=D^{-1/2}\mathbf{y}$$</div>
<p>The smallest eigenvalue is $\lambda_1=0$, and its eigenvector is constant: it gives every node the same coordinate, so we skip it. The embedding is made of the next $d$ eigenvectors, $\mathbf{z}^{(2)},\dots,\mathbf{z}^{(d+1)}$, and the energy equals $\lambda_2+\dots+\lambda_{d+1}$. (The notes say “the smallest non-zero eigenvalues of $L$”. With this constraint, they are those of the pair $(L,D)$.)</p>
<p><strong>Example.</strong> On the path 1–2–3–4 the first two useful eigenvectors are the columns below (each one still has to be divided by $\sqrt3$ to have size 1):</p>
<div class="tbl"><table>
<tr><th>Node</th><th>Eigenvector 1</th><th>Eigenvector 2</th><th>Embedding of the node</th></tr>
<tr><td>1</td><td>1</td><td>1</td><td>(1, 1)</td></tr>
<tr><td>2</td><td>0.5</td><td>−0.5</td><td>(0.5, −0.5)</td></tr>
<tr><td>3</td><td>−0.5</td><td>−0.5</td><td>(−0.5, −0.5)</td></tr>
<tr><td>4</td><td>−1</td><td>1</td><td>(−1, 1)</td></tr>
</table></div>
<p>A <strong>column</strong> is an eigenvector: one number for each of the $n$ nodes. A <strong>row</strong> is the embedding of a node: $d$ numbers, one per eigenvector. Each eigenvector is like a question asked to all the nodes. The first asks “towards which end are you?”, the second “are you at an end or in the middle?”.</p>
<div class="fig wide" id="ef-le"><div class="figtitle">Laplacian Eigenmaps, computed live</div>
  <div class="controls">
    <label>bridge weight <input type="range" id="ef-le-w" min="0.02" max="2" step="0.02" value="0.3"><output id="ef-le-wo">0.30</output></label>
    <label>axes <select id="ef-le-ax"><option value="1,2" selected>z₂ vs z₃ (the embedding)</option><option value="0,1">z₁ vs z₂ (includes the trivial one)</option><option value="2,3">z₃ vs z₄</option></select></label>
  </div>
  <div class="row"><div class="stage" id="ef-le-g"></div><div class="stage" id="ef-le-sc"></div></div>
  <div class="readout" id="ef-le-read"></div>
  <p class="cap">Three communities of five nodes, joined by three peach bridge edges whose weight you control. Hover a node (left or right) to find it in the other view. Weak bridges: each community collapses to one tight point, three corners of a triangle. Strong bridges: the corners blur together. Switch to z₁: the first eigenvector is constant, so every node sits on one vertical line.</p>
</div>
<p><strong>Node features</strong> are not used directly. They can enter through the edge weights, typically with the <strong>heat kernel</strong>, where $U_u$ is the feature vector of $u$:</p>
<div class="formula">$$w(u,v) = \exp\!\Big(-\frac{\lVert U_u - U_v\rVert_2^2}{t}\Big)$$</div>
<div class="warn box"><div class="lbl">Tied to this graph</div><p>The method is <strong>transductive</strong>. A new node needs a new eigendecomposition, which costs $O(n^3)$ for a dense matrix (sparse solvers help for small $d$). Also, eigenvectors are defined only up to sign, and up to rotation when eigenvalues repeat. Two runs can give mirrored pictures, so compare embeddings through distances, not raw coordinates.</p></div>
<details class="think"><summary><span>The method in five lines of Python</span></summary><div>
<pre><code>import networkx as nx, numpy as np, scipy.linalg as sla
G = nx.karate_club_graph()
A = nx.to_numpy_array(G); D = np.diag(A.sum(1)); L = D - A
vals, vecs = sla.eigh(L, D)          # generalized problem L z = λ D z, ascending
Z = vecs[:, 1:3]                     # skip the constant eigenvector, keep d = 2</code></pre>
</div></details>

<h2>LLE: keep the same averages</h2>
<p class="prio core"><b>Core</b> The two steps: $B$ from the features, then $Z$ from $B$. The derivation of $M$ and its decomposition are details (L7, L8).</p>
<p><strong>Locally Linear Embedding</strong> comes from the manifold assumption. Locally the data look flat, so each point should be an average of its neighbours. LLE first learns <em>which</em> average, in the space of the features. Then it looks for short vectors where the same averages still hold.</p>
<div class="box"><div class="lbl">LLE in three lines</div><ol>
<li><strong>Start:</strong> every node already has a (long) vector of features, and the graph says who its neighbours are.</li>
<li><strong>Learn the recipes ($B$):</strong> write the features of each node as a weighted sum of the features of its neighbours, as well as possible. It is a linear function, and the weights of each node sum to 1.</li>
<li><strong>Find the short vectors ($Z$):</strong> forget the features, keep the recipes, and look for much shorter vectors that respect them as well as possible, for all nodes at once.</li>
</ol><p>So LLE <em>compresses</em> vectors that already exist, while Laplacian Eigenmaps needs only the graph.</p></div>
<p>The graph $G$ is undirected and connected (so $k(u)\gt 0$), and the node features are $U\in\mathbb{R}^{n\times K}$. The weights are a matrix $B\in\mathbb{R}^{n\times n}$, with $B_{uv}=0$ whenever $A_{uv}=0$. Keep in mind that <span class="hl">$B$ is the unknown in step 1 and a constant in step 2</span>.</p>
<p><strong>Step 1: find the weights that rebuild each node from its neighbours.</strong></p>
<div class="formula">$$\min_B \sum_{u=1}^n \Big\lVert U_{u:} - \sum_{v\in N(u)} B_{uv}U_{v:}\Big\rVert^2 = \min_B \lVert U - BU\rVert_F^2 \quad\text{s.t.}\quad \sum_v B_{uv}=1 \;\Leftrightarrow\; B\mathbf{1}=\mathbf{1}$$</div>
<p>In words: row $u$ of $B$ is the <strong>recipe</strong> of node $u$, how much each neighbour counts. The formula measures how far each node is from its own recipe, and we want the smallest total error. ($\lVert X\rVert_F$ is the Frobenius norm: square all the entries, add them, take the root.) The nodes do not interact here, so this is one small least-squares problem per node.</p>
<p><strong>Example.</strong> Node $u$ has one feature, with value 5. Its neighbours are $a$ with value 2 and $b$ with value 6. The recipe is $B_{ua}=0.25$ and $B_{ub}=0.75$, because $0.25\cdot2+0.75\cdot6=5$. With two features it is the same: $u=(1,1)$, $a=(0,1)$ and $b=(2,1)$ give $\tfrac12$ and $\tfrac12$.</p>
<p>Weights can also be negative. If $b$ had value 4, both neighbours would be on the same side of $u$, and the recipe would be $-0.5\cdot2+1.5\cdot4=5$. So a recipe says in which <em>direction</em> the neighbours are, not only how far.</p>
<p><strong>Step 2: keep $B$, find the vectors.</strong> The features are no longer used. The short vector of $u$ should follow the same recipe: $\mathbf{z}_u\approx0.25\,\mathbf{z}_a+0.75\,\mathbf{z}_b$. The neighbours are not fixed either, because they have their own recipes, so all the positions are found together:</p>
<div class="formula">$$\min_Z \sum_{u}\Big\lVert \mathbf{z}_u - \sum_v B_{uv}\mathbf{z}_v\Big\rVert^2\quad\text{s.t.}\quad Z^\top Z=I,\; Z^\top\mathbf{1}=\mathbf{0}$$</div>
<p>The two conditions have the usual job: the points cannot all collapse to one place, and they are centred around the origin.</p>
<p>This is almost the problem of Laplacian Eigenmaps: <strong>only the matrix changes</strong>, $M=(I-B)^\top(I-B)$ in place of $L$. Again the solution is a set of eigenvectors, those of the smallest eigenvalues <em>except the very smallest</em>.</p>
<details class="think"><summary><span>Where $M$ comes from</span></summary><div><p>$Z-BZ=(I-B)Z$ holds the error of every node. So the objective is</p>
<div class="formula">$$\lVert (I-B)Z\rVert_F^2 = \operatorname{tr}\big(Z^\top \underbrace{(I-B)^\top(I-B)}_{M} Z\big)$$</div>
<p>$M$ is symmetric and positive semidefinite, so $M=Q\Lambda Q^\top$. You take the eigenvectors of $\lambda_2\le\lambda_3\le\dots\le\lambda_{d+1}$.</p></div></details>
<details class="think"><summary><span>Why is the eigenvector of the smallest eigenvalue thrown away?</span></summary><div><p>Because $B\mathbf{1}=\mathbf{1}$, we have $(I-B)\mathbf{1}=\mathbf{0}$, so $M\mathbf{1}=\mathbf{0}$. The constant vector is an eigenvector with eigenvalue $0$. It gives every node the same coordinate, which carries no information. The constraint $Z^\top\mathbf{1}=\mathbf{0}$ removes it.</p></div></details>
<p><strong>No node features?</strong> The notes suggest building $U$ from network properties: centralities, clustering coefficient, or graphlet degree vectors from <a href="#graphlets">the graphlets page</a>.</p>

<h2>Graph Factorization: rebuild the edges</h2>
<p class="prio core"><b>Core</b> Compare it with the previous methods. The gradient is “know the idea”: read the update term by term (L8).</p>
<div class="box"><div class="lbl">Graph Factorization in three lines</div><ol>
<li><strong>Start:</strong> only the graph is needed. Give every node a random short vector.</li>
<li><strong>Compare:</strong> for each <em>edge</em>, the inner product of the two vectors should be close to the weight of the edge (1 if there are no weights).</li>
<li><strong>Correct ($Z$):</strong> if it is not, move the two vectors a little, and repeat over the edges many times (gradient descent).</li>
</ol><p>So the vectors should <em>rebuild the edges</em>. It is fast because it only looks at edges, but for the same reason it never learns which nodes are <em>not</em> linked.</p></div>
<p>Now a <em>reconstruction</em> method. Two vectors should have a large inner product when the nodes are linked: $\hat A_{uv}=\mathrm{DEC}(\mathbf{z}_u,\mathbf{z}_v)=\mathbf{z}_u^\top\mathbf{z}_v$. For the whole matrix, this approximates $A$ by a product of rank at most $d$:</p>
<div class="formula">$$A \approx ZZ^\top,\qquad (ZZ^\top)_{uv}=\sum_w Z_{uw}Z_{vw}=\mathbf{z}_u^\top\mathbf{z}_v$$</div>
<p>The loss looks at <span class="hl">only the observed edges</span>, plus an $L_2$ penalty on the size of the vectors:</p>
<div class="formula">$$\mathcal{L}(Z)=\frac12\sum_{(u,v)\in E}\big(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v\big)^2+\frac{\lambda}{2}\sum_u\lVert\mathbf{z}_u\rVert_2^2$$</div>
<p>It sees the ones of $A$ and never the zeros. This is its strength: real graphs are large but sparse, with $|E|\approx n$ edges against $n^2$ pairs, so the method scales to hundreds of millions of nodes.</p>
<p><strong>It is also its weakness.</strong> Nothing tells non-edges to have a small product. Give <em>every</em> node the vector $(1,0)$: every product is 1, so on an unweighted graph every edge is rebuilt perfectly. But the unlinked pairs get 1 too, and the loss never notices. It is like an exam where the right answer is always “yes”: a student who always says “yes” gets full marks and learns nothing. With weighted edges this exact trick fails, because the products must differ, but non-edges are still never checked.</p>
<div class="fig wide" id="ef-gf"><div class="figtitle">Graph Factorization, trained by gradient descent in 2-D</div>
  <div class="controls">
    <button class="btn" id="ef-gf-play" type="button">Play</button>
    <button class="btn ghost" id="ef-gf-step" type="button">Step</button>
    <button class="btn ghost" id="ef-gf-reset" type="button">New start</button>
    <label>learning rate η <input type="range" id="ef-gf-lr" min="0.005" max="0.3" step="0.005" value="0.05"><output id="ef-gf-lro">0.050</output></label>
    <label>λ <input type="range" id="ef-gf-lam" min="0" max="0.5" step="0.01" value="0.05"><output id="ef-gf-lamo">0.05</output></label>
    <label>pairs in 𝒟 <select id="ef-gf-mode"><option value="edges" selected>edges only (Graph Factorization)</option><option value="all">all pairs (full A, zeros included)</option></select></label>
  </div>
  <div class="row"><div class="stage" id="ef-gf-g"></div><div class="stage" id="ef-gf-sc"></div><div class="stage" id="ef-gf-loss"></div></div>
  <div class="row"><div class="stage" id="ef-gf-mat"></div><div class="readout" id="ef-gf-read" style="flex:1;min-width:220px"></div></div>
  <p class="cap">Ten nodes, two communities, d = 2. The heatmap is the decoded matrix ZZᵀ; outlined cells are true edges. With <b>edges only</b>, nothing in the loss mentions non-edges, so the cheapest fix is to point every vector the same way: the loss drops, yet non-edges decode to almost the same value as edges (see the readout). Switch to <b>all pairs</b> and the communities split into two directions. Try η = 0.3 to watch gradient descent overshoot. Hover a node to find it.</p>
</div>
<p>The $\lambda$ term does not help, because it only shrinks the vectors. The remedy is to show the model some “no” examples too. For each edge, later methods draw a <em>few random nodes</em>, treat those pairs as not linked, and push their vectors apart. The graph does not change: only the training examples do. This is <strong>negative sampling</strong>, the key ingredient of the <a href="#random-walks">random-walk methods</a>.</p>
<h3>The update, in words</h3>
<p>One step for one edge $(u,v)$: <strong>look at your neighbour, then correct your own vector</strong>.</p>
<div class="formula">$$\mathbf{z}_u\leftarrow\mathbf{z}_u+\eta\,\underbrace{(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v)}_{\text{error on this edge}}\,\mathbf{z}_v-\underbrace{\eta\lambda\,\mathbf{z}_u}_{\text{shrink a little}}$$</div>
<p>If the product is too small, the error is positive and $\mathbf{z}_u$ moves towards $\mathbf{z}_v$. If it is too large, $\mathbf{z}_u$ moves away. $\eta$ is the learning rate. The same step is then done for $\mathbf{z}_v$.</p>
<details class="think"><summary><span>The gradient, the full updates, and two slips in the notes</span></summary><div>
<p>For one edge, $\ell_{uv}=\tfrac12(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v)^2$ has gradient $\partial\ell_{uv}/\partial\mathbf{z}_u=(\mathbf{z}_u^\top\mathbf{z}_v-A_{uv})\,\mathbf{z}_v$. Summing over the edges at $u$:</p>
<div class="formula">$$\nabla_{\mathbf{z}_u}\mathcal{L}=-\sum_{v\in N(u)}\big(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v\big)\mathbf{z}_v+\lambda\mathbf{z}_u$$</div>
<p><strong>Gradient descent</strong>, all edges at once:</p>
<div class="formula">$$\mathbf{z}_u\leftarrow\mathbf{z}_u+\eta\sum_{v\in N(u)}\big(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v\big)\mathbf{z}_v-\eta\lambda\mathbf{z}_u$$</div>
<p><strong>SGD</strong>, one edge $(u,v)$ at a time:</p>
<div class="formula">$$\begin{aligned}\mathbf{z}_u&\leftarrow\mathbf{z}_u+\eta\,(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v)\,\mathbf{z}_v-\eta\lambda\mathbf{z}_u\\ \mathbf{z}_v&\leftarrow\mathbf{z}_v+\eta\,(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v)\,\mathbf{z}_u-\eta\lambda\mathbf{z}_v\end{aligned}$$</div>
<p><strong>Slip 1.</strong> The full-gradient update in the notes drops the factor $\mathbf{z}_v$ inside the sum. Without it you would add a scalar to a vector.</p>
<p><strong>Slip 2.</strong> The second SGD line in the notes starts with “$\mathbf{z}_v\leftarrow\mathbf{z}_u+\dots$”. It should be $\mathbf{z}_v\leftarrow\mathbf{z}_v+\dots$: each vector is updated from its own old value.</p>
</div></details>
<p>General lesson, valid for GNNs too: <strong>keep the decoder simple and put the complexity in the encoder</strong>.</p>

<h2>GraRep: one embedding for each number of steps</h2>
<p class="prio core"><b>Core</b> One embedding per power of $P$, then concatenated: that is the point of the method (L8).</p>
<div class="box"><div class="lbl">GraRep in three lines</div><ol>
<li><strong>Start:</strong> only the graph is needed. For each number of steps $1,2,\dots,K$, compute the probability that a random walk from $u$ ends at $v$.</li>
<li><strong>Clean:</strong> keep only the pairs where $v$ is reached from $u$ more often than its popularity predicts.</li>
<li><strong>Factorize and join ($Z$):</strong> for each number of steps, compress the cleaned matrix into short vectors with an SVD. Then put the vectors of each node one after the other.</li>
</ol><p>So it goes <em>beyond direct edges</em>, and describes a node at several distances separately. The price is one large, dense matrix for each number of steps.</p></div>
<p>Graph Factorization only looks at direct edges. GraRep (Cao, Lu, Xu) also asks where a <strong>random walk</strong> can be after $2, 3, \dots, K$ steps. The transition matrix $P$ holds the one-step probabilities, and its power $P^K$ holds the probabilities after <em>exactly</em> $K$ steps:</p>
<div class="formula">$$P = D^{-1}A,\qquad P^K_{uv}=p_K(v\mid u)$$</div>
<p><strong>Example</strong>, on the graph of the figure (from lecture 8). From $u$, one step goes to $1$ or $2$, with probability $\tfrac12$ each. Both have degree 3 with neighbours $\lbrace u,3,6\rbrace$. So after two steps $P^2_{u,u}=P^2_{u,3}=P^2_{u,6}=\tfrac13$, and the two-step neighbourhood of $u$ contains $u$ itself.</p>
<div class="fig wide" id="ef-gr"><div class="figtitle">GraRep: how K-step neighbourhoods grow</div>
  <div class="controls">
    <label>steps K <input type="range" id="ef-gr-k" min="1" max="6" step="1" value="1"><output id="ef-gr-ko">1</output></label>
    <label>show <select id="ef-gr-m"><option value="P" selected>Pᴷ (transition probabilities)</option><option value="X">Xᴷ = max(log(Pᴷ/Γᴷ) − log β, 0), β = 1/n</option></select></label>
  </div>
  <div class="row"><div class="stage" id="ef-gr-g"></div><div class="stage" id="ef-gr-mat"></div></div>
  <div class="readout" id="ef-gr-read"></div>
  <p class="cap">Click a node to choose the start of the walk (its row is outlined in the matrix). Badges show the row of Pᴷ: where a K-step walk from that node ends. Move K from 1 to 6: the matrix fills up quickly, which is GraRep's scalability problem. Switch to Xᴷ: popular nodes such as 3 and 6 get damped, and only "more than expected" entries survive.</p>
</div>
<p>Small $K$ describes local structure, large $K$ global structure. Each power sees one kind of similarity. So GraRep computes a <span class="hl">separate embedding for each $K$ and concatenates them</span>, which keeps them separate instead of mixing them.</p>
<h3>Popular nodes are discounted</h3>
<p class="prio know"><b>Know the idea</b> The meaning of the two terms. The passages from there to $X^K$ are only algebra, so they are folded (L8).</p>
<p><strong>The problem.</strong> A walk often ends at a hub, wherever it started. So “from $u$ I often reach the hub” says little about $u$: it is noise, not similarity. If we both watched the most popular film of the year, that says little about our tastes. If we both watched the same obscure documentary, it says a lot.</p>
<p><strong>The fix.</strong> Do not ask “how often do I reach $c$ from $u$?”, but “do I reach $c$ from $u$ <span class="hl">more often than from an average node</span>?”. So GraRep compares two numbers:</p>
<ul>
<li>$p_K(c\mid u)$: the probability that a walk of $K$ steps from $u$ ends at $c$;</li>
<li>$p_K(c)$: the <strong>popularity</strong> of $c$, which is the same probability averaged over all the starting nodes.</li>
</ul>
<div class="tbl"><table>
<tr><th>Walk ends at</th><th>From $u$</th><th>Popularity</th><th>Ratio</th><th>What we learn about $u$</th></tr>
<tr><td>$h$, a hub</td><td>0.30</td><td>0.30</td><td>1</td><td>nothing: everybody reaches it this often</td></tr>
<tr><td>$a$</td><td>0.20</td><td>0.05</td><td>4</td><td><strong>a real connection</strong>: 4 times more than average</td></tr>
<tr><td>$b$</td><td>0.02</td><td>0.10</td><td>0.2</td><td>nothing to keep: less than average</td></tr>
</table></div>
<p>Looking only at the column “From $u$”, the hub would win. After the comparison, only $a$ is left.</p>
<p><strong>The two terms are a tug of war.</strong> For each pair, two forces act on the product $\mathbf{z}_u^\top\mathbf{z}_c$:</p>
<div class="formula">$$\underbrace{p_K(c\mid u)\,\log\sigma(\mathbf{z}_u^\top\mathbf{z}_c)}_{\text{A) pulls } u \text{ and } c \text{ together}}\;+\;\underbrace{\lambda\,p_K(c)\,\log\sigma(-\mathbf{z}_u^\top\mathbf{z}_c)}_{\text{B) pushes them apart}}$$</div>
<ul>
<li><strong>Term A, attraction.</strong> It is satisfied when the product is large. It pulls with a strength equal to how often $u$ reaches $c$.</li>
<li><strong>Term B, repulsion.</strong> It has a minus sign inside, so it is satisfied when the product is very negative. It pushes with a strength equal to how popular $c$ is. The number $\lambda$ sets how much repulsion counts. This is negative sampling: nodes that are popular appear more often as negatives.</li>
</ul>
<p>($\sigma$ is the sigmoid: it turns any number into a value between 0 and 1.) Neither force wins completely. They balance when the product is the logarithm of the ratio between them. With $\lambda=1$:</p>
<div class="formula">$$\mathbf{z}_u^\top\mathbf{z}_c=\log\frac{p_K(c\mid u)}{p_K(c)}$$</div>
<p>In the table, the hub has equal forces and $\log 1=0$. Node $a$ is pulled 4 times harder than it is pushed, and gets $\log 4\approx1.39$. Node $b$ gets a negative number.</p>
<p><strong>What is kept.</strong> These values fill a matrix $X^K$, and the negative ones are cut to 0, because “less than average” is treated as noise too. So <span class="hl">a large $X^K_{uc}$ means that $u$ reaches $c$ in $K$ steps more often than its popularity predicts</span>.</p>
<p><strong>Last step.</strong> Row $u$ of $X^K$ is the profile of $u$: its special destinations after $K$ steps. An <strong>SVD</strong> compresses each row into $d$ numbers, called $W^K$. Nodes with similar profiles get similar vectors. Do this for every number of steps and put the results side by side:</p>
<div class="formula">$$Z=\big[W^1,W^2,\dots,W^K\big]$$</div>
<p>With 3 numbers of steps and $d=2$, the vector of a node has $3\times2=6$ entries.</p>
<details class="think"><summary><span>The passages: from the two terms to $X^K$, and the SVD</span></summary><div>
<p><strong>Popularity as a formula.</strong> It is the average of column $c$ of $P^K$:</p>
<div class="formula">$$p_K(c)=\frac1n\sum_v P^K_{vc}=\frac{\Gamma^K_c}{n},\qquad \Gamma^K_c=\sum_v P^K_{vc}\;\;(\text{column sum})$$</div>
<p><strong>The balance.</strong> Call $x=\mathbf{z}_u^\top\mathbf{z}_c$ and $\ell_K(u,c)$ the sum of the two terms. The derivative in $x$ is zero when</p>
<div class="formula">$$p_K(c\mid u)\,\big(1-\sigma(x)\big)=\lambda\,p_K(c)\,\sigma(x)\quad\Rightarrow\quad x=\log\frac{p_K(c\mid u)}{\lambda\,p_K(c)}$$</div>
<p>Write it with the matrices, and cut the negative values:</p>
<div class="formula">$$Y^K_{uv}=\log\frac{P^K_{uv}}{\Gamma^K_v}-\log\beta,\quad \beta=\frac{\lambda}{n},\qquad X^K_{uv}=\max\big(Y^K_{uv},0\big)$$</div>
<p>With $\lambda\gt1$ the test is stricter: the ratio must be above $\lambda$, not just above 1.</p>
<p><strong>The SVD</strong> keeps the top $d$ singular values and splits them between the two sides:</p>
<div class="formula">$$X^K\approx U^K_d\Sigma^K_d(V^K_d)^\top=\underbrace{U^K_d(\Sigma^K_d)^{1/2}}_{W^K}\;\underbrace{(\Sigma^K_d)^{1/2}(V^K_d)^\top}_{C^K}$$</div>
<p><strong>Maximise or minimise?</strong> We <strong>maximise</strong> $\ell_K$: it is a log-likelihood, with both terms $\le 0$ and as close to $0$ as possible. The notes call it a loss to reduce, meaning $-\ell_K$.</p>
</div></details>
<p><strong>Cost.</strong> $P^1$ is sparse, but $P^2, P^3,\dots$ become dense. You need one expensive SVD of an $n\times n$ matrix per power, and $K$ times the space. GraRep captures much more than direct edges, but it is <strong>less scalable than Graph Factorization</strong>.</p>
<details class="think"><summary><span>A symbol to read with care in the notes</span></summary><div><p>The second version of $\ell_K$ in the notes writes $A^K_{uc}$. It means the $K$-step transition probability $P^K_{uc}$ (the GraRep paper also calls the transition matrix $A$).</p></div></details>

<h2>HOPE: directed graphs need two vectors</h2>
<p class="prio core"><b>Core</b> Source and target vectors are the reason the method exists; remember $S=M_g^{-1}M_l$. The inside of the generalised SVD is “know the idea” (L8).</p>
<div class="box"><div class="lbl">HOPE in three lines</div><ol>
<li><strong>Start:</strong> a <em>directed</em> graph, and a similarity $S$ that looks beyond direct edges, such as Katz.</li>
<li><strong>Two vectors per node:</strong> one for when the node is the source of a link, one for when it is the target. The source vector of $u$ times the target vector of $v$ should be close to $S_{uv}$.</li>
<li><strong>Solve ($U_s$, $U_t$):</strong> use a generalized SVD, which finds the vectors without ever building the large matrix $S$.</li>
</ol><p>So $u\to v$ and $v\to u$ can get <em>different</em> scores, which is impossible with one vector per node and an inner product.</p></div>
<p>If I follow you and you follow a celebrity, I probably follow the celebrity. The celebrity probably does not follow me. In a directed graph, a path $u\to v\to w$ makes the edge $u\to w$ likely and says nothing in favour of $w\to u$. This is <strong>asymmetric transitivity</strong>.</p>
<p>One vector per node with a dot product cannot express it, because $\mathbf{z}_u^\top\mathbf{z}_w=\mathbf{z}_w^\top\mathbf{z}_u$ always. So HOPE (High-Order Proximity preserved Embedding, Ou et al.) gives each node <strong>two</strong> vectors: a <em>source</em> vector $\mathbf{u}^s_u$, for when $u$ starts a relation, and a <em>target</em> vector $\mathbf{u}^t_u$, for when it receives one. To score the link $u\to v$, take the <span class="hl">source vector of $u$ and the target vector of $v$</span>:</p>
<div class="formula">$$\mathrm{DEC}(u,v)=\mathbf{u}^{s\top}_u\mathbf{u}^t_v\ \ne\ \mathrm{DEC}(v,u)\ \text{ in general}$$</div>
<p><strong>Example.</strong> A fan $f$ has source vector $(1,0)$ and target vector $(0,0)$: they follow, and nobody follows them. A celebrity $c$ has source $(0,0)$ and target $(1,0)$. The score of $f\to c$ is $(1,0)\cdot(1,0)=1$, and the score of $c\to f$ is $(0,0)\cdot(0,0)=0$.</p>
<p>Swapping them is an error. Stack the vectors into $U_s, U_t\in\mathbb{R}^{n\times d}$ (the notes call them $U$ and $T$). HOPE fits a <strong>high-order</strong> proximity matrix $S$, one that sees beyond direct neighbours:</p>
<div class="formula">$$\min_{U_s,U_t}\ \big\lVert S-U_sU_t^\top\big\rVert_F^2$$</div>
<p>In words: the table of all the scores, $U_sU_t^\top$, should be as close as possible to the table of the similarities, $S$. Here <em>all</em> the pairs count, zeros included, so the weakness of Graph Factorization is gone.</p>
<h3>Which similarity?</h3>
<p>Four choices, all used in <a href="#link-heuristics">link prediction</a> too:</p>
<ul>
<li><strong>Katz</strong>: all walks from $u$ to $v$ count, short ones more. A walk of length $\ell$ weighs $\beta^\ell$.</li>
<li><strong>Rooted PageRank</strong>: where a walk that keeps restarting from $u$ spends its time.</li>
<li><strong>Common neighbours</strong>: friends share many friends, strangers few or none.</li>
<li><strong>Adamic–Adar</strong>: a common neighbour counts less if it is a hub. Send a message from $u$ through a middle node. If that node has one exit, the message always reaches $v$. With two exits it arrives half of the time, and through a hub almost never.</li>
</ul>
<div class="tbl"><table>
<tr><th>Proximity</th><th>Formula</th><th>$M_g$ (global)</th><th>$M_l$ (local)</th></tr>
<tr><td>Katz</td><td>$\sum_{\ell\ge1}\beta^\ell A^\ell=(I-\beta A)^{-1}\beta A$, valid for $\beta\lt 1/\rho(A)$</td><td>$I-\beta A$</td><td>$\beta A$</td></tr>
<tr><td>Rooted PageRank</td><td>$(1-\alpha)(I-\alpha P)^{-1}$: where a walk from $u$ with restart probability $1-\alpha$ spends its time</td><td>$I-\alpha P$</td><td>$(1-\alpha)I$</td></tr>
<tr><td>Common neighbours</td><td>$A^2$: number of two-hop paths $u\to w\to v$</td><td>$I$</td><td>$A^2$</td></tr>
<tr><td>Adamic–Adar</td><td>$ADA$ with $D$ diagonal inverse degrees: $\sum_{w\in N^+(u)\cap N^-(v)} 1/k^+(w)$</td><td>$I$</td><td>$ADA$</td></tr>
</table></div>
<p>All four have the form</p>
<div class="formula">$$\boxed{\;S=M_g^{-1}M_l\;}$$</div>
<p>Read it as two parts. $M_l$ is <strong>local</strong>: it looks at most two steps away. $M_g^{-1}$ is <strong>global</strong>: it spreads that local information along longer and longer walks. For Katz, $M_l=\beta A$ is one step, and $M_g^{-1}=(I-\beta A)^{-1}=I+\beta A+\beta^2A^2+\dots$ adds all the longer ones. Common neighbours and Adamic–Adar stop at two steps, so their global part is just $I$: nothing to spread.</p>
<p><strong>Why this form matters.</strong> $S$ is dense, and for Katz the inverse alone costs $O(n^3)$. With the common form, HOPE <span class="hl">never builds $S$</span>. An <strong>SVD</strong> compresses a matrix into two sets of short vectors, one for the rows and one for the columns, whose products rebuild it as well as possible. In $S$, rows are sources and columns are targets, so these are exactly the two vectors we want. A <strong>generalized SVD</strong> gets the same result from the pair $(M_g, M_l)$, which are sparse or easy to handle, without computing $S$ first.</p>
<details class="think"><summary><span>The formulas for the two matrices</span></summary><div>
<p>Call $\sigma_i$ the singular values of $S$, and $\mathbf{v}^s_i$ and $\mathbf{v}^t_i$ its left and right singular vectors. The left ones give the source vectors, the right ones the target vectors.</p>
<p>If $S$ were available, you could take its SVD, as in GraRep: $S_d=V_{s,d}\Sigma_dV_{t,d}^\top$, then $U_s=V_{s,d}\Sigma_d^{1/2}$ and $U_t=V_{t,d}\Sigma_d^{1/2}$. The generalized SVD gives the same singular values as ratios, $\sigma_i=\sigma^l_i/\sigma^g_i$, and</p>
<div class="formula">$$U_s=\big[\sqrt{\sigma_1}\,\mathbf{v}^s_1,\dots,\sqrt{\sigma_d}\,\mathbf{v}^s_d\big],\qquad U_t=\big[\sqrt{\sigma_1}\,\mathbf{v}^t_1,\dots,\sqrt{\sigma_d}\,\mathbf{v}^t_d\big]$$</div>
</div></details>
<p><strong>Cost</strong>: $O(|E|\,d^2 L)$ with $L$ iterations (the notes write $m=|E|$), so linear in the number of <strong>edges</strong>. Linear does not mean cheap: with $d\approx100$ and about 50 iterations, the “constant” $d^2L$ is large.</p>
<div class="fig wide" id="ef-hp"><div class="figtitle">HOPE on a directed graph: source vs target vectors</div>
  <div class="controls">
    <label>proximity <select id="ef-hp-prox"><option value="katz" selected>Katz</option><option value="rpr">Rooted PageRank</option><option value="cn">Common neighbours A²</option><option value="aa">Adamic–Adar ADA</option></select></label>
    <label><span id="ef-hp-bl">β · ρ(A)</span> <input type="range" id="ef-hp-b" min="0.05" max="0.95" step="0.01" value="0.5"><output id="ef-hp-bo">0.50</output></label>
  </div>
  <div class="row"><div class="stage" id="ef-hp-g"></div><div class="stage" id="ef-hp-mat"></div></div>
  <div class="row"><div class="stage" id="ef-hp-sc"></div><div class="readout" id="ef-hp-read" style="flex:1;min-width:220px"></div></div>
  <p class="cap">The directed graph from lecture 2. Click two nodes in turn to pick a source and a target (default A → E). The heatmap is S; the two outlined cells are S[u,v] and S[v,u]. The scatter shows the rank-2 HOPE solution: blue dots (ˢ) are source vectors, peach dots (ᵗ) are target vectors, and the reconstructed Ŝ[u,v] is the dot product of blue u with peach v. There is a path A → B → E but none back from E, so S[A,E] &gt; 0 while S[E,A] = 0, and HOPE keeps that asymmetry. Push β towards 1/ρ(A): long paths start to count and the matrix fills in.</p>
</div>
<details class="think"><summary><span>Katz: a slip in the notes, and why the series needs a small $\beta$</span></summary><div>
<p>The notes write $S_{\text{Katz}}=(1-\beta A)^{-1}\beta A$ with a “1”. It must be the identity matrix: $S_{\text{Katz}}=(I-\beta A)^{-1}\beta A$, which equals $(I-\beta A)^{-1}-I$.</p>
<p>It is the geometric series of matrices from <a href="#label-prop">label propagation</a>: $\sum_{\ell\ge0}(\beta A)^\ell=(I-\beta A)^{-1}$. It converges only when $\beta\lt 1/\rho(A)$, with $\rho(A)$ the spectral radius. Katz starts from $\ell=1$, so you subtract the first term, $I$.</p>
</div></details>
<div class="warn box"><div class="lbl">Two versions of Adamic–Adar</div><p>HOPE's version weighs a common neighbour by $1/\text{degree}$. The classic index from link prediction uses $1/\log(\text{degree})$.</p></div>

<h2>The five methods side by side</h2>
<p>All five are shallow and <strong>transductive</strong>.</p>
<div class="tbl"><table>
<tr><th>Method</th><th>What it keeps</th><th>How it is solved</th><th>Weak point</th></tr>
<tr><td>Laplacian Eigenmaps</td><td>linked nodes are close</td><td>eigenvectors of $(L,D)$</td><td>needs a constraint against collapse</td></tr>
<tr><td>LLE</td><td>each node is the same average of its neighbours</td><td>eigenvectors of $M$</td><td>step 1 needs features</td></tr>
<tr><td>Graph Factorization</td><td>the edges of $A$</td><td>SGD, edge by edge</td><td>never sees non-edges</td></tr>
<tr><td>GraRep</td><td>$1,\dots,K$ steps, separately</td><td>one SVD per power</td><td>dense matrices, does not scale</td></tr>
<tr><td>HOPE</td><td>direction and high-order proximity</td><td>generalized SVD, without building $S$</td><td>large constant $d^2L$</td></tr>
</table></div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“A shallow embedding is a learned lookup table with one vector per node. I fix a decoder, a graph similarity and a loss, and the table is what results. Laplacian Eigenmaps uses the energy of label propagation with vectors, and needs a constraint, or all nodes collapse to one point. LLE learns how each node is an average of its neighbours, then keeps those averages. Graph Factorization approximates $A$ with inner products, only on the edges, so it scales. GraRep makes one embedding per power of the transition matrix and concatenates them. HOPE gives each node a source and a target vector for directed graphs, and writes the similarity as $M_g^{-1}M_l$ so that it never builds it. All of them are transductive.”</p></div>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>Laplacian Eigenmaps for Dimensionality Reduction and Data Representation</b><span class="who">Belkin, Niyogi · Neural Computation 2003</span><p class="note">Builds a neighbourhood graph on data points (heat-kernel weights), then embeds with the bottom generalized eigenvectors of $(L,D)$, exactly the section above. The paper also explains the link to the Laplace–Beltrami operator on the manifold. A project would implement it on a graph (or a kNN graph of data), compare with spectral clustering and with learnt embeddings on node classification (Cora, CiteSeer), and study the choice of $t$ and of $d$.</p></div>
<div class="paper"><b>GraRep: Learning Graph Representations with Global Structural Information</b><span class="who">Cao, Lu, Xu · CIKM 2015</span><p class="note">The $K$-step log-ratio matrices $X^K$, one truncated SVD each, concatenated. Implementing it is mostly NumPy/SciPy: dense matrix powers, a log, a clip, <code>svds</code>. Typical evaluation: clustering and classification on 20 Newsgroups, BlogCatalog and a DBLP network, plus t-SNE pictures. A good analysis is how accuracy and runtime change with $K$.</p></div>
<div class="paper"><b>Asymmetric Transitivity Preserving Graph Embedding (HOPE)</b><span class="who">Ou, Cui, Pei, Zhang, Zhu · KDD 2016</span><p class="note">Source and target embeddings from a generalized SVD of $S=M_g^{-1}M_l$ (Katz, rooted PageRank, CN, AA). Evaluated on directed graphs for graph reconstruction, link prediction and node recommendation. A project would implement the Katz version, compare against an undirected method that ignores direction, and check the claimed speed-up of the generalized SVD over building $S$.</p></div>
<div class="paper"><b>Network Embedding as Matrix Factorization: Unifying DeepWalk, LINE, PTE, and node2vec (NetMF)</b><span class="who">Qiu, Dong, Ma, Li, Wang, Tang · WSDM 2018</span><p class="note">The bridge between this page and the next: skip-gram with negative sampling on random walks implicitly factorizes a closed-form matrix built from $\sum_{r=1}^{T}P^r$, close in spirit to GraRep. NetMF computes that matrix and factorizes it directly with SVD. See <a href="#random-walks">random-walk embeddings</a> for the formula and an interactive check. Benchmarks: BlogCatalog, PPI, Wikipedia, Flickr (multi-label node classification).</p></div>
</div>
`,
  init(root) {
    const { el, plot, color, fmt, la, graph, matrix } = MLG;
    const q = (s) => root.querySelector(s);
    const tok = color.token;

    // ---------- helpers ----------
    function inv(M) { // Gauss–Jordan inverse (small dense)
      const n = M.length, A = M.map((r, i) => [...r, ...la.eye(n)[i]]);
      for (let c = 0; c < n; c++) {
        let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
        [A[c], A[p]] = [A[p], A[c]];
        const d = A[c][c]; for (let j = 0; j < 2 * n; j++) A[c][j] /= d;
        for (let r = 0; r < n; r++) if (r !== c) { const k = A[r][c]; if (k) for (let j = 0; j < 2 * n; j++) A[r][j] -= k * A[c][j]; }
      }
      return A.map(r => r.slice(n));
    }
    function svdTop(S, d) { // top-d singular triplets of a small (possibly non-symmetric) matrix
      const n = S.length, ev = la.eigSym(la.mul(la.T(S), S)), out = { s: [], u: [], v: [] };
      for (let k = 0; k < d; k++) {
        const i = n - 1 - k, v = ev.vectors[i].slice(), s = Math.sqrt(Math.max(ev.values[i], 0));
        let u = s > 1e-12 ? la.mul(S, v).map(x => x / s) : v.map(() => 0);
        const sg = (u.reduce((a, b) => a + b, 0) + v.reduce((a, b) => a + b, 0)) < 0 ? -1 : 1;
        out.s.push(s); out.u.push(u.map(x => x * sg)); out.v.push(v.map(x => x * sg));
      }
      return out;
    }
    const nice = (m) => { const steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10]; const s = steps.find(x => x * 4 >= m) || Math.ceil(m); return Math.ceil(m / s) * s || 1; };
    const hoverCircles = (svg, fn) => svg.querySelectorAll('circle').forEach((c, i) => {
      c.style.cursor = 'pointer';
      c.addEventListener('pointerenter', () => fn(i)); c.addEventListener('pointerleave', () => fn(null));
    });

    // ---------- (a) Laplacian Eigenmaps ----------
    (function () {
      const W = 300, H = 270, centres = [[150, 68], [64, 202], [236, 202]], rad = 40;
      const nodes = [];
      centres.forEach(([cx, cy], c) => { for (let k = 0; k < 5; k++) { const a = -Math.PI / 2 + 2 * Math.PI * k / 5 + c * 0.63; nodes.push({ id: 5 * c + k, label: String(5 * c + k + 1), x: cx + rad * Math.cos(a), y: cy + rad * Math.sin(a), c }); } });
      const edges = [];
      for (let c = 0; c < 3; c++) [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2], [1, 3]].forEach(([a, b]) => edges.push({ s: 5 * c + a, t: 5 * c + b, br: false }));
      [[0, 1], [1, 2], [2, 0]].forEach(([c1, c2]) => { // bridge = closest pair of nodes between two communities
        let best = null;
        for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) { const a = nodes[5 * c1 + i], b = nodes[5 * c2 + j], dd = Math.hypot(a.x - b.x, a.y - b.y); if (!best || dd < best[2]) best = [a.id, b.id, dd]; }
        edges.push({ s: best[0], t: best[1], br: true });
      });
      const n = 15, g = graph(q('#ef-le-g'), { nodes, edges }, { width: W, height: H, r: 12, drag: false });
      const wIn = q('#ef-le-w'), wOut = q('#ef-le-wo'), ax = q('#ef-le-ax'), sc = q('#ef-le-sc'), read = q('#ef-le-read');
      let hl = null, prev = null, res = null;
      function solve() {
        const wb = +wIn.value, A = la.zeros(n);
        edges.forEach(e => { const w = e.br ? wb : 1; A[e.s][e.t] = A[e.t][e.s] = w; });
        const d = la.degrees(A);
        const Ln = A.map((r, i) => r.map((x, j) => ((i === j ? d[i] : 0) - x) / Math.sqrt(d[i] * d[j])));
        const ev = la.eigSym(Ln);
        let Z = ev.vectors.map(y => y.map((x, i) => x / Math.sqrt(d[i])));
        Z = Z.map((z, k) => { // keep signs continuous while the slider moves
          let ref = prev ? prev[k] : nodes.map((_, i) => i - 7);
          return la.dot(z, ref) < 0 ? z.map(x => -x) : z;
        });
        prev = Z; res = { vals: ev.values, Z };
      }
      function draw() {
        const [a, b] = ax.value.split(',').map(Number), Z = res.Z;
        const pts = nodes.map((nd, i) => ({ x: Z[a][i], y: Z[b][i], color: color.cat(nd.c), r: hl === i ? 9 : 6, label: hl === i ? nd.label : null, title: 'node ' + nd.label }));
        let m = 0; pts.forEach(p => { m = Math.max(m, Math.abs(p.x), Math.abs(p.y)); });
        m = nice(m * 1.1);
        const pl = plot(sc, { width: 300, height: 270, x: [-m, m], y: [-m, m], xlabel: 'z' + (a + 1), ylabel: 'z' + (b + 1), xticks: 4, yticks: 4, tickFmt: v => String(+v.toFixed(2)), points: pts });
        hoverCircles(pl.svg, i => { hl = i; draw(); });
        g.nodeStyle((nd, i) => ({ fill: color.cat(nd.c), ring: hl === i, dim: hl != null && hl !== i && !g.neighbors(hl).includes(i) }));
        const wb = +wIn.value;
        g.edgeStyle(e => e.br ? { color: tok('--mark'), width: 1 + 2.2 * wb } : { hot: hl != null && (e.s === hl || e.t === hl) });
        const v = res.vals;
        read.textContent = `generalized eigenvalues λ of (L, D): ${v.slice(0, 6).map(x => fmt(x, 3)).join(', ')} …\n` +
          `λ₁ = 0 belongs to the constant vector. Embedding = (z₂, z₃), objective tr(ZᵀLZ) = λ₂ + λ₃ = ${fmt(v[1] + v[2], 3)}\n` +
          (hl != null ? `node ${nodes[hl].label}: z${a + 1} = ${fmt(Z[a][hl], 3)}, z${b + 1} = ${fmt(Z[b][hl], 3)}` : 'hover a node to inspect its coordinates');
      }
      g.onHover(id => { hl = id; draw(); });
      wIn.addEventListener('input', () => { wOut.textContent = (+wIn.value).toFixed(2); solve(); draw(); });
      ax.addEventListener('change', draw);
      solve(); draw();
    })();

    // ---------- (b) Graph Factorization by gradient descent ----------
    (function () {
      const sb = MLG.samples.sbm({ sizes: [5, 5], pin: 0.7, pout: 0.1, seed: 4 });
      const n = 10, E = sb.edges.map(e => [e.s, e.t]), A = la.adj(n, E);
      const GW = 230, GH = 210;
      const nodes = sb.nodes.map(nd => ({ ...nd, x: 15 + (nd.x - 30) / 460 * (GW - 30), y: 15 + (nd.y - 30) / 280 * (GH - 30) }));
      const g = graph(q('#ef-gf-g'), { nodes, edges: sb.edges }, { width: GW, height: GH, r: 12, drag: false });
      const lr = q('#ef-gf-lr'), lam = q('#ef-gf-lam'), mode = q('#ef-gf-mode'), play = q('#ef-gf-play');
      let Z, step, losses, seed = 5, timer = null, hl = null;
      function reset() { const R = MLG.rng(seed++); Z = Array.from({ length: n }, () => [R.normal() * 0.5, R.normal() * 0.5]); step = 0; losses = [[0, lossOf()]]; }
      function pairs() { const P = []; if (mode.value === 'edges') E.forEach(e => P.push(e)); else for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) P.push([i, j]); return P; }
      function lossOf() {
        const l = +lam.value; let L = 0;
        pairs().forEach(([u, v]) => { const r = A[u][v] - la.dot(Z[u], Z[v]); L += 0.5 * r * r; });
        Z.forEach(z => { L += l / 2 * la.dot(z, z); }); return L;
      }
      function gdStep() {
        const l = +lam.value, eta = +lr.value, G = Z.map(z => z.map(x => l * x));
        pairs().forEach(([u, v]) => { const r = A[u][v] - la.dot(Z[u], Z[v]); for (let k = 0; k < 2; k++) { G[u][k] -= r * Z[v][k]; G[v][k] -= r * Z[u][k]; } });
        Z = Z.map((z, i) => z.map((x, k) => x - eta * G[i][k]));
        if (Z.some(z => z.some(x => !isFinite(x) || Math.abs(x) > 1e3))) { Z = Z.map(z => z.map(x => Math.max(-1e3, Math.min(1e3, isFinite(x) ? x : 0)))); }
        step++; losses.push([step, lossOf()]); if (losses.length > 400) losses.shift();
      }
      function draw() {
        const pts = Z.map((z, i) => ({ x: z[0], y: z[1], color: color.cat(sb.block[i]), r: hl === i ? 9 : 6, label: String(i), title: 'node ' + i }));
        let m = 1; Z.forEach(z => { m = Math.max(m, Math.abs(z[0]), Math.abs(z[1])); }); m = nice(m * 1.1);
        const pl = plot(q('#ef-gf-sc'), { width: 250, height: 230, x: [-m, m], y: [-m, m], xlabel: 'z[0]', ylabel: 'z[1]', xticks: 4, yticks: 4, tickFmt: v => String(+v.toFixed(2)), points: pts, lines: [{ pts: [[-m, 0], [m, 0]], color: tok('--line'), width: 1 }, { pts: [[0, -m], [0, m]], color: tok('--line'), width: 1 }] });
        hoverCircles(pl.svg, i => { hl = i; draw(); });
        const x1 = Math.max(50, step), y1 = nice(Math.max(...losses.map(p => Math.min(p[1], 1e3))) * 1.05);
        plot(q('#ef-gf-loss'), { width: 250, height: 230, x: [losses[0][0], x1], y: [0, y1], xticks: 4, tickFmt: v => v >= 10 ? String(Math.round(v)) : String(+v.toFixed(1)), xlabel: 'step', ylabel: 'loss', lines: [{ pts: losses.map(p => [p[0], Math.min(p[1], y1)]) }], points: [{ x: step, y: Math.min(losses[losses.length - 1][1], y1), r: 4, color: tok('--mark') }] });
        const ZZ = Z.map(a => Z.map(b => la.dot(a, b)));
        matrix(q('#ef-gf-mat'), ZZ, { heat: 'div', fmt: x => { const r = Math.round(x * 10) / 10; return r === 0 ? '0' : Math.abs(r) >= 10 ? String(Math.round(r)) : r.toFixed(1).replace(/^(-?)0\./, '$1.'); }, hot: (i, j) => A[i][j] === 1, on: () => false });
        g.nodeStyle((nd, i) => ({ fill: color.cat(sb.block[i]), ring: hl === i }));
        g.edgeStyle(e => ({ hot: hl != null && (e.s === hl || e.t === hl) }));
        let se = 0, ne = 0, sn = 0, nn = 0;
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { if (A[i][j]) { se += ZZ[i][j]; ne++; } else { sn += ZZ[i][j]; nn++; } }
        q('#ef-gf-read').textContent = `step ${step}   loss ${fmt(losses[losses.length - 1][1], 3)}\n` +
          `mean ẑ on edges     = ${fmt(se / ne)}  (target 1)\nmean ẑ on non-edges = ${fmt(sn / nn)}  (target 0${mode.value === 'edges' ? ', not in the loss' : ''})` +
          (hl != null ? `\nnode ${hl}: z = (${fmt(Z[hl][0])}, ${fmt(Z[hl][1])})` : '');
      }
      function stop() { if (timer) clearInterval(timer); timer = null; play.textContent = 'Play'; }
      play.addEventListener('click', () => {
        if (timer) return stop();
        play.textContent = 'Pause';
        timer = setInterval(() => {
          if (!root.contains(play)) return stop();
          gdStep(); gdStep(); draw();
          if (step >= 3000) stop();
        }, 60);
      });
      q('#ef-gf-step').addEventListener('click', () => { gdStep(); draw(); });
      q('#ef-gf-reset').addEventListener('click', () => { reset(); draw(); });
      lr.addEventListener('input', () => { q('#ef-gf-lro').textContent = (+lr.value).toFixed(3); });
      lam.addEventListener('input', () => { q('#ef-gf-lamo').textContent = (+lam.value).toFixed(2); losses.push([step, lossOf()]); draw(); });
      mode.addEventListener('change', () => { losses = [[step, lossOf()]]; draw(); });
      g.onHover(id => { hl = id; draw(); });
      reset(); draw();
    })();

    // ---------- (c) GraRep ----------
    (function () {
      const labs = ['u', '1', '2', '3', '4', '5', '6', '7'];
      const pos = [[34, 128], [118, 56], [118, 200], [212, 118], [246, 34], [300, 182], [200, 202], [234, 252]];
      const E = [[0, 1], [0, 2], [1, 3], [1, 6], [2, 3], [2, 6], [3, 6], [3, 4], [3, 5], [6, 7]];
      const n = 8, A = la.adj(n, E), deg = la.degrees(A), P = A.map((r, i) => r.map(x => x / deg[i]));
      const g = graph(q('#ef-gr-g'), { nodes: labs.map((l, i) => ({ id: i, label: l, x: pos[i][0], y: pos[i][1] })), edges: E }, { width: 330, height: 275, r: 14, drag: false });
      const kIn = q('#ef-gr-k'), mSel = q('#ef-gr-m');
      let sel = 0;
      const powers = [la.eye(n)]; for (let k = 1; k <= 6; k++) powers.push(la.mul(powers[k - 1], P));
      function draw() {
        const K = +kIn.value, PK = powers[K];
        const Gam = PK[0].map((_, v) => PK.reduce((s, r) => s + r[v], 0));
        const X = PK.map(r => r.map((x, v) => x > 1e-12 ? Math.max(Math.log(x / Gam[v]) + Math.log(n), 0) : 0));
        const M = mSel.value === 'P' ? PK : X;
        matrix(q('#ef-gr-mat'), M, { rows: labs, cols: labs, heat: true, fmt: x => Math.abs(x) < 1e-9 ? '·' : x.toFixed(2).replace(/^0\./, '.'), hot: (i) => i === sel, on: () => false });
        const row = PK[sel], mx = Math.max(...row);
        g.nodeStyle((nd, i) => row[i] > 1e-12 ? { fill: color.seq(0.25 + 0.75 * row[i] / mx), ring: i === sel } : { fill: tok('--sunk'), light: true, ring: i === sel });
        g.badges((nd, i) => row[i] > 1e-12 ? row[i].toFixed(2) : '');
        g.edgeStyle(e => ({ dim: row[e.s] < 1e-12 && row[e.t] < 1e-12 }));
        const nnz = PK.flat().filter(x => x > 1e-12).length, nnzX = X.flat().filter(x => x > 1e-12).length;
        const sup = (k) => String(k).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
        q('#ef-gr-read').textContent = `K = ${K}: P${sup(K)} has ${nnz}/${n * n} non-zero entries (${Math.round(100 * nnz / (n * n))}%), X${sup(K)} keeps ${nnzX} positive entries.\n` +
          `From ${labs[sel]}, a ${K}-step walk ends at: ${row.map((x, i) => x > 1e-12 ? labs[i] + ' ' + x.toFixed(3) : null).filter(Boolean).join(', ')}  (row sums to ${fmt(row.reduce((a, b) => a + b, 0))})\n` +
          `Γ${sup(K)} (column sums, global popularity): ${Gam.map((x, i) => labs[i] + ' ' + x.toFixed(2)).join('  ')}\n` +
          `GraRep with steps 1…${K} and d dimensions per step: Z = [W¹ … W${sup(K)}] has ${K}·d columns.`;
      }
      g.onClick(id => { sel = id; draw(); });
      kIn.addEventListener('input', () => { q('#ef-gr-ko').textContent = kIn.value; draw(); });
      mSel.addEventListener('change', draw);
      draw();
    })();

    // ---------- (d) HOPE ----------
    (function () {
      const base = MLG.samples.notesDigraph();
      const ids = base.nodes.map(nd => nd.id), n = ids.length, ix = Object.fromEntries(ids.map((id, i) => [id, i]));
      const nodes = base.nodes.map(nd => ({ ...nd, x: 20 + (nd.x - 50) * 0.78, y: 28 + (nd.y - 50) * 0.84 }));
      const g = graph(q('#ef-hp-g'), { nodes, edges: base.edges, directed: true }, { width: 330, height: 230, r: 14, drag: false });
      const A = la.zeros(n); base.edges.forEach(e => { A[ix[e.s]][ix[e.t]] = 1; });
      const kout = la.degrees(A), P = A.map((r, i) => r.map(x => x / kout[i]));
      let rho = 1; { let v = new Array(n).fill(1); const B = la.add(A, la.eye(n)); for (let it = 0; it < 500; it++) { const w = la.mul(B, v); const s = la.norm(w); rho = s / la.norm(v); v = w.map(x => x / s); } rho -= 1; }
      const prox = q('#ef-hp-prox'), bIn = q('#ef-hp-b'), bOut = q('#ef-hp-bo'), bLab = q('#ef-hp-bl');
      let src = ix.A, tgt = ix.E, clickSrc = true;
      function S() {
        const t = +bIn.value, I = la.eye(n);
        if (prox.value === 'katz') { const beta = t / rho; return la.mul(inv(la.add(I, A, -beta)), la.scale(A, beta)); }
        if (prox.value === 'rpr') { return la.scale(inv(la.add(I, P, -t)), 1 - t); }
        if (prox.value === 'cn') return la.mul(A, A);
        const Dinv = la.zeros(n); kout.forEach((k, i) => { Dinv[i][i] = k ? 1 / k : 0; });
        return la.mul(la.mul(A, Dinv), A);
      }
      function draw() {
        const p = prox.value, slider = p === 'katz' || p === 'rpr';
        bIn.disabled = !slider; bLab.textContent = p === 'rpr' ? 'α' : 'β · ρ(A)';
        bOut.textContent = slider ? (+bIn.value).toFixed(2) : '—';
        const M = S(), sv = svdTop(M, 2);
        const Us = ids.map((_, i) => sv.u.map((u, k) => u[i] * Math.sqrt(sv.s[k]))), Ut = ids.map((_, i) => sv.v.map((v, k) => v[i] * Math.sqrt(sv.s[k])));
        const hat = (i, j) => la.dot(Us[i], Ut[j]);
        matrix(q('#ef-hp-mat'), M, { rows: ids, cols: ids, heat: true, fmt: x => Math.abs(x) < 5e-3 ? '·' : (x >= 10 ? x.toFixed(0) : x.toFixed(2).replace(/^0\./, '.')), hot: (i, j) => (i === src && j === tgt) || (i === tgt && j === src), on: () => false });
        g.nodeStyle((nd, i) => ({ fill: i === src ? tok('--c1') : i === tgt ? tok('--c2') : tok('--c6'), ring: i === src || i === tgt }));
        g.edgeStyle(() => ({}));
        const pts = [{ x: 0, y: 0, r: 3, color: tok('--muted'), title: 'origin' }];
        ids.forEach((id, i) => pts.push({ x: Us[i][0], y: Us[i][1], color: tok('--c1'), r: i === src ? 8 : 5, label: id + 'ˢ', title: id + ' as source' }));
        ids.forEach((id, i) => pts.push({ x: Ut[i][0], y: Ut[i][1], color: tok('--c2'), r: i === tgt ? 8 : 5, label: id + 'ᵗ', title: id + ' as target' }));
        const xs = pts.map(pp => pp.x).concat(0), ys = pts.map(pp => pp.y).concat(0);
        const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 0.2) * 0.58;
        const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
        plot(q('#ef-hp-sc'), { width: 380, height: 300, x: [cx - span, cx + span], y: [cy - span, cy + span], xticks: 4, yticks: 4, xlabel: 'dimension 1', ylabel: 'dimension 2', tickFmt: v => v.toFixed(2), points: pts,
          lines: [{ pts: [[0, 0], [Us[src][0], Us[src][1]]], color: tok('--c1'), width: 1.5 }, { pts: [[0, 0], [Ut[tgt][0], Ut[tgt][1]]], color: tok('--c2'), width: 1.5 }] });
        let err = 0, nrm = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { err += (M[i][j] - hat(i, j)) ** 2; nrm += M[i][j] ** 2; }
        const a = ids[src], b = ids[tgt];
        q('#ef-hp-read').textContent = `ρ(A) = ${fmt(rho, 3)}` + (p === 'katz' ? `,  β = ${fmt(+bIn.value / rho, 3)}` : '') + '\n' +
          `S[${a},${b}] = ${fmt(M[src][tgt], 3)}    S[${b},${a}] = ${fmt(M[tgt][src], 3)}\n` +
          `rank-2 HOPE:\n  u_s(${a})·u_t(${b}) = ${fmt(hat(src, tgt), 3)}\n  u_s(${b})·u_t(${a}) = ${fmt(hat(tgt, src), 3)}\n` +
          `singular values kept: ${sv.s.map(x => fmt(x, 3)).join(', ')}\nrelative error ‖S − U_sU_tᵀ‖/‖S‖ = ${fmt(Math.sqrt(err / (nrm || 1)), 3)}\n` +
          `next click sets the ${clickSrc ? 'source' : 'target'}`;
      }
      g.onClick(id => { const i = ix[id]; if (clickSrc) src = i; else tgt = i; clickSrc = !clickSrc; draw(); });
      bIn.addEventListener('input', draw); prox.addEventListener('change', draw);
      draw();
    })();
  },
  quiz: [
    { q: 'In the encoder–decoder framework, what is the encoder of a <em>shallow</em> embedding method?', a: ['A neural network applied to the node features', 'A lookup table: $\\mathrm{ENC}(u)$ is row $u$ of a learnt matrix $Z$', 'The adjacency matrix row $A_{u:}$', 'The decoder applied to $u$ and its neighbours'], correct: 1, why: 'Shallow methods learn one free vector per node and nothing else: $\\mathbf{z}_u = Z_{u,:}$. That is why they are transductive and why their parameter count is $n\\cdot d$.' },
    { q: 'On the lecture-8 graph ($u$ adjacent to 1 and 2; both 1 and 2 have neighbours $\\lbrace u,3,6\\rbrace$), what is $P^2_{u,3}$?', a: ['$1/6$', '$1/2$', '$1/3$', '$0$'], correct: 2, why: 'From $u$ go to 1 or 2 with probability $1/2$. From either, go to 3 with probability $1/3$. So $P^2_{u,3} = \\tfrac12\\cdot\\tfrac13+\\tfrac12\\cdot\\tfrac13 = \\tfrac13$.' },
    { q: String.raw`Spot the mistake in this SGD step for Graph Factorization on edge $(u,v)$: "$\mathbf{z}_v \leftarrow \mathbf{z}_u + \eta(A_{uv}-\mathbf{z}_u^\top\mathbf{z}_v)\mathbf{z}_u - \eta\lambda\mathbf{z}_v$".`, a: ['The sign of the regularisation term', 'The update starts from $\\mathbf{z}_u$; it must start from $\\mathbf{z}_v$', 'The gradient should use $\\mathbf{z}_v$ instead of $\\mathbf{z}_u$', 'Nothing, it is correct'], correct: 1, why: 'Gradient descent moves each parameter from its own current value: $\\mathbf{z}_v \\leftarrow \\mathbf{z}_v + \\eta(A_{uv}-\\mathbf{z}_u^\\top\\mathbf{z}_v)\\mathbf{z}_u - \\eta\\lambda\\mathbf{z}_v$. The factor $\\mathbf{z}_u$ in the middle term is right, because $\\partial(\\mathbf{z}_u^\\top\\mathbf{z}_v)/\\partial\\mathbf{z}_v = \\mathbf{z}_u$. This is a slip in the notes.' },
    { q: 'Why does Laplacian Eigenmaps impose $Z^\\top D Z = I$?', a: ['To make the problem convex', 'To make the embedding inductive', 'To speed up the eigendecomposition', 'Without it, $Z=0$ (or all rows equal) minimises $\\operatorname{tr}(Z^\\top L Z)$ trivially'], correct: 3, why: 'The energy $\\sum A_{uv}\\lVert\\mathbf{z}_u-\\mathbf{z}_v\\rVert^2$ only pulls neighbours together, so collapsing everything costs nothing. The constraint fixes the scale and, together with skipping the constant eigenvector, rules out the trivial answers. It turns the problem into $L\\mathbf{z}=\\lambda D\\mathbf{z}$.' },
    { q: 'You train Graph Factorization with a dot-product decoder, summing the loss over edges only. What typically happens to the embeddings?', a: ['They line up in roughly the same direction, so non-edges also decode as "linked"', 'Communities separate perfectly', 'All vectors become zero', 'The loss cannot decrease'], correct: 0, why: 'Nothing in the loss asks non-edges to have small dot products. Pointing all vectors the same way with norm near 1 satisfies every edge. You saw this in the interactive figure. Adding non-edges (all pairs, or a few sampled negatives) fixes it.' },
    { q: 'Why does HOPE learn two vectors per node?', a: ['To double the embedding dimension cheaply', 'Because one is for features and one for structure', 'A single-vector dot product is symmetric, but directed proximity has $S_{uv}\\neq S_{vu}$', 'Because SVD always returns two matrices, and both must be used'], correct: 2, why: '$\\mathbf{z}_u^\\top\\mathbf{z}_v = \\mathbf{z}_v^\\top\\mathbf{z}_u$, so it cannot encode asymmetric transitivity. With source and target vectors, $\\mathbf{u}^{s\\top}_u\\mathbf{u}^t_v$ and $\\mathbf{u}^{s\\top}_v\\mathbf{u}^t_u$ can differ.' },
    { q: String.raw`Which expression equals the Katz proximity $\sum_{\ell\ge1}\beta^\ell A^\ell$, and when is it valid?`, a: [String.raw`$(1-\beta A)^{-1}\beta A$, for any $\beta$`, String.raw`$(I-\beta A)^{-1}$, for $\beta \lt 1$`, String.raw`$(I-\beta A)^{-1}-I$, for $\beta \lt 1/\rho(A)$`, String.raw`$(I+\beta A)^{-1}\beta A$, for $\beta \gt 0$`], correct: 2, why: String.raw`The geometric series $\sum_{\ell\ge0}(\beta A)^\ell = (I-\beta A)^{-1}$ converges iff $\beta\rho(A)\lt1$. Dropping the $\ell=0$ term gives $(I-\beta A)^{-1}-I = (I-\beta A)^{-1}\beta A$. The "1" in the notes stands for $I$.` },
    { q: 'In LLE, why is the eigenvector of $M=(I-B)^\\top(I-B)$ with the smallest eigenvalue discarded?', a: ['Because $B\\mathbf{1}=\\mathbf{1}$ makes $\\mathbf{1}$ an eigenvector with eigenvalue 0, which gives every node the same coordinate', 'Because it is numerically unstable', 'Because it always has a negative eigenvalue', 'Because it corresponds to the largest community'], correct: 0, why: 'The sum-to-one constraint gives $(I-B)\\mathbf{1}=\\mathbf{0}$, so $M\\mathbf{1}=\\mathbf{0}$. A constant coordinate carries no information, and the constraint $Z^\\top\\mathbf{1}=0$ excludes it. Laplacian Eigenmaps skips its constant eigenvector for the same reason.' }
  ]
});
