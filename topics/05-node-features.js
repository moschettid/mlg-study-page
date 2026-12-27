/* Node features & centrality (Lecture 4): the classic pipeline, degree, eigenvector centrality and the
   power method, betweenness/closeness, clustering coefficient, the Cora feature-engineering example, walks/paths. */
MLG.page({
  id: 'node-features',
  order: 5,
  part: 'Classic graph ML',
  title: 'Node features and centrality',
  short: 'Node features & centrality',
  lectures: 'L4',
  prereqs: ['tasks-tools'],
  blurb: 'How graph ML worked before deep learning: describe every node with hand-made numbers (degree, centralities, clustering coefficient), stack them in a table, and give the table to an ordinary classifier. You will see why the power method finds eigenvector centrality and build a feature table yourself.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A classifier cannot read a graph, so we <em>describe</em> each node with a few numbers and give it the resulting table. Choosing these numbers is called <strong>feature engineering</strong>. This page builds the classic ones (degree, centralities, clustering coefficient), and on the way it meets the idea behind every GNN: collect from your neighbours, sum, repeat.</p></div>

<h2>The pipeline: graph, features, table, classifier</h2>
<p class="prio core"><b>Core</b> The frame of the whole lecture. Only the feature step is about graphs; the rest is ordinary ML (L4).</p>
<p>This is how node classification was done before deep learning. There are two steps:</p>
<ol>
<li><strong>Extract statistics</strong> for every node. How many neighbours does it have? How central is it? How tightly knit is its neighbourhood? Here you use domain knowledge and heuristics.</li>
<li><strong>Feed the features to a standard classifier.</strong> The classifier never sees the graph, only the table.</li>
</ol>
<div class="fig static"><div class="figtitle">Graph → features → table → classifier</div>
<div class="stage"><svg viewBox="0 0 520 150" width="520" role="img" aria-label="pipeline diagram">
  <g style="stroke:var(--edge);stroke-width:2;opacity:.8">
    <line x1="30" y1="40" x2="70" y2="75"/><line x1="70" y1="75" x2="110" y2="40"/><line x1="70" y1="75" x2="40" y2="120"/><line x1="70" y1="75" x2="105" y2="115"/>
  </g>
  <g style="fill:var(--node);stroke:var(--surface);stroke-width:2">
    <circle cx="30" cy="40" r="10"/><circle cx="110" cy="40" r="10"/><circle cx="70" cy="75" r="10"/><circle cx="40" cy="120" r="10"/><circle cx="105" cy="115" r="10"/>
  </g>
  <g style="fill:var(--surface);font:600 10px var(--f-display)" text-anchor="middle" dominant-baseline="central">
    <text x="30" y="40">A</text><text x="110" y="40">B</text><text x="70" y="75">C</text><text x="40" y="120">D</text><text x="105" y="115">E</text>
  </g>
  <g style="stroke:var(--muted);stroke-width:1.6;fill:none"><path d="M135 78 H170 M163 72 L170 78 L163 84"/><path d="M262 78 H292 M285 72 L292 78 L285 84"/><path d="M414 78 H444 M437 72 L444 78 L437 84"/></g>
  <rect x="176" y="50" width="80" height="56" rx="10" style="fill:var(--mark-soft);stroke:var(--mark)"/>
  <text x="216" y="72" text-anchor="middle" style="fill:var(--ink);font:600 11px var(--f-display)">feature</text>
  <text x="216" y="88" text-anchor="middle" style="fill:var(--ink);font:600 11px var(--f-display)">engineering</text>
  <g style="fill:var(--sunk);stroke:var(--line)">
    <rect x="300" y="30" width="105" height="18"/><rect x="300" y="48" width="105" height="18"/><rect x="300" y="66" width="105" height="18"/><rect x="300" y="84" width="105" height="18"/><rect x="300" y="102" width="105" height="18"/>
  </g>
  <g style="fill:var(--muted);font:10px var(--f-mono)">
    <text x="306" y="43">A  1  .35  0</text><text x="306" y="61">B  1  .35  0</text><text x="306" y="79">C  4  .71  0</text><text x="306" y="97">D  1  .35  0</text><text x="306" y="115">E  1  .35  0</text>
  </g>
  <text x="352" y="140" text-anchor="middle" style="fill:var(--muted);font:10px var(--f-mono)">one row per node</text>
  <rect x="452" y="54" width="52" height="48" rx="8" style="fill:var(--node-soft);stroke:var(--node)"/>
  <text x="478" y="83" text-anchor="middle" style="fill:var(--ink);font:700 18px var(--f-display)">M</text>
  <text x="478" y="122" text-anchor="middle" style="fill:var(--muted);font:10px var(--f-mono)">classifier</text>
</svg></div>
<p class="cap">The pipeline: a 5-node graph goes through a “brain” labelled feature engineering, becomes a feature matrix with one row per node, and lands in a box M, the classifier. Columns here are degree, eigenvector centrality and clustering coefficient.</p></div>
<p><strong>What the classifier does.</strong> Each node is now a row of $d$ numbers, its feature vector $x_u\in\mathbb{R}^d$. For some rows we know the class: they are the <strong>training set</strong>. The <strong>classifier</strong> looks at them and finds a rule that goes from the numbers to the class, for example “high degree and low clustering usually means class A”. Finding the rule is called <strong>training</strong>, or fitting. Then we apply the rule to the rows without a label. Three common classifiers differ in the kind of rule they look for:</p>
<ul>
<li><strong>Logistic regression</strong>: a weighted sum of the features for each class. The class with the largest sum wins.</li>
<li><strong>Random forest</strong>: many small trees of yes/no questions (“is the degree above 4?”), which then vote.</li>
<li><strong>SVM</strong> (support vector machine): a border between two classes that stays as far as possible from the points of both.</li>
</ul>
<p>All of them read one row at a time and treat the rows as independent examples. They do not know that node 3 is linked to node 8. So <span class="hl">everything the classifier knows about the graph must already be in the columns</span>. The <a href="#ml-toolbox">ML toolbox</a> has the details.</p>
<p>Two consequences:</p>
<ul>
<li><strong>Good features must tell nodes apart.</strong> Two nodes with the same row always get the same prediction, even if their true classes differ. This is the thread of the page: each new feature separates nodes that the previous one confuses.</li>
<li><strong>Domain knowledge decides.</strong> If you know what drives the labels, simple and fast features can be enough. If you do not, you are unlikely to find good ones. In any case this pipeline is the baseline that a more complex method must beat, and it often does as well.</li>
</ul>

<h2>Degree: how many neighbours?</h2>
<p class="prio core"><b>Core</b> Simple but fundamental: a row of $A$ selects the neighbours, and that returns in every GNN. Strength is “know the idea” (L4).</p>
<p>The simplest feature is the degree $K(u)$: the size of the <strong>neighbourhood</strong> $N(u)=\{v\in V\mid\{u,v\}\in E\}$. What matters is how to write it with matrices, because PyTorch and GNNs work with matrices.</p>
<p>Row $u$ of the adjacency matrix $A$ has a 1 for each neighbour of $u$ and a 0 elsewhere. It works as a <strong>filter</strong>: multiply it by a vector of values, and only the neighbours' values are kept and summed.</p>
<p>Take the graph with edges $\{1,2\},\{2,3\},\{2,4\},\{3,4\}$, and suppose the four nodes hold the values 10, 20, 30, 40. Row 2 of $A$ is $(1,0,1,1)$. Multiplying gives $1\cdot10+0\cdot20+1\cdot30+1\cdot40=80$: node 2 has received the values of its neighbours 1, 3 and 4, and not its own. Now give every node the value 1. The same sum just counts the neighbours, so it is the degree:</p>
<div class="formula">$$A=\begin{pmatrix}0&1&0&0\\1&0&1&1\\0&1&0&1\\0&1&1&0\end{pmatrix},\qquad A\mathbb{1}=\begin{pmatrix}1\\3\\2\\2\end{pmatrix}$$</div>
<p>Here $\mathbb{1}$ is the all-ones vector. In general, for an undirected graph:</p>
<div class="formula">$$K(u)=|N(u)|=\sum_{v\in V}A_{uv}=(A\,\mathbb{1})_u$$</div>
<p>In a <strong>directed</strong> graph the row sums of $A$ give the out-degrees and the column sums give the in-degrees. In a <strong>weighted</strong> graph the same sums, done on the weights, give the <strong>strength</strong> of a node.</p>
<details class="think"><summary><span>In-degree, out-degree and strength: formulas and an example</span></summary><div>
<p><strong>Directed graphs.</strong> A node has successors $N^+(u)$ and predecessors $N^-(u)$. Rows of $A$ hold the outgoing edges and columns hold the incoming ones, so a row sum gives the out-degree and a column sum the in-degree:</p>
<div class="formula">$$K^+(u)=(A\,\mathbb{1})_u\;\;\text{(out-degree)},\qquad K^-(u)=(A^\top\mathbb{1})_u\;\;\text{(in-degree)}$$</div>
<p>With edges $2\to1,\ 2\to3,\ 4\to2,\ 4\to3$:</p>
<div class="formula">$$A=\begin{pmatrix}0&0&0&0\\1&0&1&0\\0&0&0&0\\0&1&1&0\end{pmatrix},\qquad A\mathbb{1}=\begin{pmatrix}0\\2\\0\\2\end{pmatrix},\qquad A^\top\mathbb{1}=\begin{pmatrix}1\\1\\2\\0\end{pmatrix}$$</div>
<p><strong>Weighted graphs.</strong> With a weight matrix $W$ in place of $A$, the same sums give the <strong>strength</strong>: out-strength $s^+(u)=(W\mathbb{1})_u$ and in-strength $s^-(u)=(W^\top\mathbb{1})_u$.</p>
</div></details>
<p><strong>Why degree is not enough.</strong> It only measures the <em>size</em> of $N(u)$. A node inside a clique and the hub of a star can have the same degree. It is also easy to cheat: a bot raises its out-degree by following thousands of accounts. So importance should depend on <strong>who</strong> your neighbours are, not only on how many you have.</p>

<h2>Eigenvector centrality: important neighbours count more</h2>
<p class="prio core"><b>Core</b> “Collect from the neighbours, sum, repeat” is the point. It already contains the idea of message passing (L4).</p>
<p>Degree treats all neighbours as equal, but a link from a hub should count more than a link from a leaf. We want a node to be important when its neighbours are important. That sounds circular: to score me, you first need the scores of my neighbours. The way out is to <strong>start with a guess and repeat</strong>.</p>
<div class="box"><div class="lbl">Eigenvector centrality in three lines</div><ol>
<li><strong>Start:</strong> give every node the value 1.</li>
<li><strong>Repeat:</strong> every node replaces its value with the sum of its neighbours' values. Then rescale all the values together, so that they do not explode.</li>
<li><strong>Stop</strong> when the values no longer change. They are the centralities.</li>
</ol><p>So degree is the result of one round, and eigenvector centrality is the result of many.</p></div>
<p>On the undirected 4-node graph above, without rescaling:</p>
<div class="tbl"><table>
<tr><th>Step</th><th>node 1</th><th>node 2</th><th>node 3</th><th>node 4</th><th>What it contains</th></tr>
<tr><td>$e^0=\mathbb{1}$</td><td>1</td><td>1</td><td>1</td><td>1</td><td>the starting guess</td></tr>
<tr><td>$e^1=Ae^0$</td><td>1</td><td>3</td><td>2</td><td>2</td><td>the degrees</td></tr>
<tr><td>$e^2=Ae^1$</td><td>3</td><td>5</td><td>5</td><td>5</td><td>the sum of the neighbours' degrees</td></tr>
<tr><td>$e^3=Ae^2$</td><td>5</td><td>13</td><td>10</td><td>10</td><td>information from 3 hops away</td></tr>
</table></div>
<p>Each step looks one hop further. In graph terms: $e^t=A^te^0$, so $e^t_u$ is the number of walks of length $t$ that start in $u$. A node is central if many long walks start from it.</p>
<p><strong>Why we normalise.</strong> The numbers grow without limit, but we only care about who is larger than whom. So after each step we divide the vector by its length. For example $e^1=(1,3,2,2)$ has length $\sqrt{1+9+4+4}\approx4.24$ and becomes $(0.24,\,0.71,\,0.47,\,0.47)$. The proportions $1:3:2:2$ are the same as before.</p>
<p><strong>What we reach.</strong> After some steps the proportions settle down, here near $0.46 : 1 : 0.85 : 0.85$. This procedure is the <strong>power method</strong>, and the proportions it reaches are the <strong>eigenvector centrality</strong>.</p>
<p><strong>Why the word “eigenvector”.</strong> When the proportions have settled, one more round of “collect and sum” multiplies every value by the same number $\lambda$ and changes nothing else. Check it on node 2: its neighbours have $0.46+0.85+0.85\approx2.17$, which is $2.17$ times its own value 1. Node 1 collects 1 from its only neighbour, and $1\approx2.17\cdot0.46$. A vector that $A$ only stretches is, by definition, an eigenvector of $A$, and the stretch $\lambda$ is its eigenvalue:</p>
<div class="formula">$$Ae=\lambda e\iff e_u=\frac1\lambda\sum_{v\in V}A_{uv}\,e_v$$</div>
<p>Read it aloud: my centrality is <strong>proportional to the sum of my neighbours' centralities</strong>. That is exactly the circular definition we wanted. $A$ has several eigenvectors; the one we reach is the <strong>leading</strong> one, with the largest eigenvalue. In code:</p>
<pre><code>e = ones(m)                       # e^0 != 0, usually the all-ones vector
while True:
    e_new = A @ e
    e_new = e_new / norm(e_new)   # normalisation
    if norm(e_new - e) &lt; eps:     # stop condition
        break
    e = e_new</code></pre>
<div class="fig wide" id="nf-fig-power"><div class="figtitle">The power method, step by step</div>
  <div class="controls">
    <label>graph <select id="nf-pw-graph"><option value="cora">Cora example (12 nodes)</option><option value="four">notes' 4-node graph</option><option value="star">4-node graph without edge 3–4 (bipartite)</option></select></label>
    <label>start e⁰ <select id="nf-pw-init"><option value="ones">all ones</option><option value="one">one-hot on the first node</option></select></label>
    <button class="btn" id="nf-pw-step" type="button">Step</button>
    <button class="btn ghost" id="nf-pw-run" type="button">Run to convergence</button>
    <button class="btn ghost" id="nf-pw-reset" type="button">Reset</button>
  </div>
  <div class="row"><div class="stage" id="nf-pw-stage"></div><div class="stage" id="nf-pw-plot"></div></div>
  <div class="readout" id="nf-pw-read"></div>
  <p class="cap">Node size and colour show the current normalised vector eᵗ/‖eᵗ‖. The plot tracks log₁₀‖eᵗ − eᵗ⁻¹‖. On the Cora graph it drops on a straight line: the error shrinks by about |λ₂/λ₁| ≈ 0.76 per step. Now pick the bipartite star: the vector flips between two shapes forever and the curve goes flat.</p>
</div>
<p><strong>This is a GNN without the learning.</strong> A row of $A$ selects the neighbours, you receive their values, you sum them. The sum does not depend on the order of the neighbours (the mean and the maximum have the same property). After $k$ rounds a node has collected information from $k$ hops away, which will later be called its “receptive field”. A <a href="#gnn-basics">GNN</a> does the same, but it also <em>learns</em> how to transform the values before summing.</p>

<h3>When and why does it converge?</h3>
<p class="prio know"><b>Know the idea</b> Know the result, and which graph property gives which matrix property (this link is core). The algebra is a detail (L4).</p>
<p><strong>The idea: a race between eigenvectors.</strong> The start vector is a mixture of the eigenvectors of $A$. Each multiplication by $A$ stretches every ingredient by its own eigenvalue. The ingredient with the largest eigenvalue grows fastest, so after normalising all the others shrink to zero.</p>
<p>In the 4-node graph the largest eigenvalue is about $2.17$, and the next one in absolute value is about $1.48$. So at each step the runner-up shrinks to $1.48/2.17\approx0.68$ of its size relative to the winner. After 10 steps it is at $0.68^{10}\approx0.02$: only 2% is left.</p>
<p>For this to work we need that the ingredients exist, that the winner is unique and positive, and that nobody ties with it. Each need corresponds to one property of the graph:</p>
<div class="tbl"><table>
<tr><th>If $G$ is…</th><th>then $A$ is…</th><th>which gives us</th></tr>
<tr><td><strong>undirected</strong></td><td>symmetric, $A=A^\top$</td><td>a basis of eigenvectors (<strong>spectral theorem</strong>)</td></tr>
<tr><td><strong>connected</strong></td><td>irreducible: no reordering of the nodes shows a block of zeros</td><td>a leading eigenvector that is positive and unique up to scaling (<strong>Perron–Frobenius</strong>, which also uses $A_{uv}\ge0$)</td></tr>
<tr><td><strong>not bipartite</strong></td><td>such that $\lambda_1>|\lambda_i|$ for all $i\ge2$</td><td>every other component fades, so the iteration converges</td></tr>
</table></div>
<div class="warn box"><div class="lbl">Watch out: bipartite graphs</div><p>For a connected graph, $-\lambda_1$ is also an eigenvalue exactly when the graph is bipartite. That component flips sign at every step and never fades, so the normalised vector jumps between two vectors forever. The leading eigenvector still exists and is still positive; only this plain iteration fails to reach it. Libraries iterate with $A+I$ instead: every eigenvalue shifts by $+1$ and the tie is broken. NetworkX's <code>eigenvector_centrality</code> does this.</p></div>
<details class="think"><summary><span>The two theorems and the full proof</span></summary><div>
<p><strong>Spectral theorem.</strong> If $A\in\mathbb{R}^{n\times n}$ is symmetric, then $A=Q\Lambda Q^\top$ with $Q$ orthogonal ($Q^\top Q=I$) and $\Lambda=\mathrm{diag}(\lambda_1,\dots,\lambda_n)$ real. The eigenvectors $v_1,\dots,v_n$ form an orthonormal basis of $\mathbb{R}^n$.</p>
<p><strong>Irreducible</strong> means that there is no permutation matrix $P$ with $PAP^\top=\begin{pmatrix}B&C\\0&D\end{pmatrix}$: you cannot reorder the nodes so that one group never reaches the other.</p>
<p><strong>Perron–Frobenius.</strong> If $A\ge0$ is irreducible, its spectral radius $\rho(A)$ is a positive eigenvalue with multiplicity 1, it has an eigenvector $x>0$ (all entries positive), and $|\lambda|\le\rho(A)$ for every eigenvalue.</p>
<p><strong>Proof.</strong> Write $e^0=\sum_i c_iv_i$. Applying $A$ multiplies each component by its eigenvalue, so by induction</p>
<div class="formula">$$e^t=A^te^0=\sum_{i=1}^n c_i\,\lambda_i^t\,v_i=\lambda_1^t\Big(c_1v_1+\sum_{i=2}^n c_i\Big(\frac{\lambda_i}{\lambda_1}\Big)^tv_i\Big)$$</div>
<p>If $\lambda_1>|\lambda_i|$ for all $i\ge2$, every ratio $(\lambda_i/\lambda_1)^t$ goes to 0 and $e^t\approx\lambda_1^tc_1v_1$. Normalising removes the growing factor:</p>
<div class="formula">$$\frac{e^t}{\lVert e^t\rVert}\;\longrightarrow\;\operatorname{sign}(c_1)\,v_1=v_1$$</div>
<p>Two details:</p>
<ul>
<li>We need $c_1=\langle e^0,v_1\rangle\ne0$. It holds: $v_1>0$ by Perron–Frobenius, $e^0\ge0$ and $e^0\ne0$, so $c_1>0$.</li>
<li>Perron–Frobenius only promises $|\lambda_i|\le\lambda_1$. The <em>strict</em> inequality is where we need $G$ to be non-bipartite. If it is bipartite, $\lambda_n=-\lambda_1$ and the term $c_n(-1)^tv_n$ never fades.</li>
</ul>
</div></details>
<details class="think"><summary><span>Why does “connected” give “irreducible”?</span></summary><div><p>If $PAP^\top=\begin{pmatrix}B&C\\0&D\end{pmatrix}$, with $B$ of size $k$, the last $n-k$ nodes (after reordering) have no edges into the first $k$. For an undirected graph $A$ is symmetric, so $C=0$ too, and the graph splits into two pieces with no edges between them. A connected graph cannot be split like that. For directed graphs, irreducible is the same as strongly connected.</p></div></details>
<details class="think"><summary><span>How fast does it converge?</span></summary><div><p>It depends on the ratio $|\lambda_2|/\lambda_1$, where $\lambda_2$ is the eigenvalue with the second-largest absolute value. The error behaves like $(|\lambda_2|/\lambda_1)^t$. In the Cora example the ratio is about 0.76, so each step cuts the error by a quarter and about 50 steps reach $10^{-6}$. A ratio close to 1 (two nearly separate communities, or a nearly bipartite graph) means slow convergence.</p></div></details>

<h2>Betweenness and closeness: use shortest paths</h2>
<p class="prio know"><b>Know the idea</b> Idea and formula only (L4).</p>
<p>Two other classic measures ask where a node sits with respect to shortest paths. They answer different questions: “would the network suffer without me?” and “can I reach everybody quickly?”.</p>
<div class="cols">
<div class="box"><div class="lbl">Betweenness: am I a bottleneck?</div><p>A node is important if many shortest paths between <em>other</em> nodes pass through it. It is a broker, or a bridge.</p><p>$$b(u)=\sum_{s\ne u\ne d}\frac{\sigma_{sd}(u)}{\sigma_{sd}}$$</p><p>$\sigma_{sd}$ is the number of shortest $s$–$d$ paths, and $\sigma_{sd}(u)$ is how many of them pass through $u$. So each pair $s,d$ gives $u$ a score between 0 (never on the way) and 1 (cannot be avoided by a shortest path), and we add the scores.</p></div>
<div class="box"><div class="lbl">Closeness: am I near everybody?</div><p>A node is important if its total distance to all the others is small.</p><p>$$C(u)=\frac{1}{\sum_{v\ne u}d(u,v)}$$</p><p>$d(u,v)$ is the length of a shortest path. The fraction turns a <em>small</em> total distance into a <em>large</em> score. It is defined for connected graphs.</p></div>
</div>
<p><strong>Example.</strong> Take two triangles and a middle node $m$ joined to one corner of each. The degree of $m$ is only 2. But the $3\cdot3=9$ pairs with one node in each triangle must all pass through $m$, so $b(m)=9$, the largest in the graph. The two corners joined to $m$ have degree 3 and $b=8$; the other nodes have $b=0$. The middle is also closest to everybody: its distances are $1,1,2,2,2,2$, so $C(m)=1/10$, against $1/15$ for a far corner.</p>
<p><strong>A limit of the idea.</strong> Real information does not choose shortest paths. Betweenness describes the path of least effort, not what actually flows. It is also expensive: the exact value was too slow even on Cora, so in practice one estimates it from a random sample of nodes.</p>
<div class="fig wide" id="nf-fig-cent"><div class="figtitle">Five measures, one graph</div>
  <div class="controls">
    <label>colour nodes by <select id="nf-ce-measure"><option value="deg">degree K(u)</option><option value="eig">eigenvector centrality</option><option value="btw" selected>betweenness</option><option value="clo">closeness</option><option value="cc">clustering coefficient</option></select></label>
  </div>
  <div class="row"><div class="stage" id="nf-ce-stage"></div><div class="stage" id="nf-ce-table"></div></div>
  <div class="readout" id="nf-ce-read"></div>
  <p class="cap">All values are computed live on the 12-node Cora example. Click a node to see its five scores and its rank (1 = most central) under each. Node 8 has the top degree and the top eigenvector score. Node 3 has degree 4 but ranks near the top for betweenness, because every path from the yellow corner to the rest goes through it. Leaves like 7 have betweenness 0.</p>
</div>
<details class="think"><summary><span>The code, and why libraries give different numbers</span></summary><div>
<pre><code>import networkx as nx
G = nx.Graph([(0,1),(0,2),(1,2),(1,3),(2,3),(3,4),(3,8),(4,5),(4,6),(5,6),
              (6,7),(6,8),(8,9),(8,10),(9,10),(9,11),(10,11),(8,11)])
deg = dict(G.degree())
eig = nx.eigenvector_centrality(G)               # power method on A + I
btw = nx.betweenness_centrality(G, normalized=False)
clo = nx.closeness_centrality(G)                 # (m-1) / sum of distances
cc  = nx.clustering(G)</code></pre>
<p><strong>Betweenness.</strong> The formula sums over pairs $s,d$. If you sum over <em>ordered</em> pairs, each undirected pair is counted twice. The figure counts each unordered pair once, like NetworkX with <code>normalized=False</code>. With <code>normalized=True</code> NetworkX divides by $\binom{n-1}{2}$.</p>
<p><strong>Closeness.</strong> NetworkX's <code>closeness_centrality</code> returns $(n-1)/\sum_vd(u,v)$, which is the value above times $n-1$.</p>
<p>The ranking of the nodes never changes, but the numbers do, so state your convention in a report.</p>
</div></details>

<h2>Clustering coefficient: do my neighbours know each other?</h2>
<p class="prio core"><b>Core</b> The bridge to graphlets. Remember “<em>all</em> the links” in a node-induced subgraph (L4).</p>
<p>Two nodes can have the same degree and very different surroundings. In a <strong>tight-knit neighbourhood</strong> the neighbours know each other. In a <strong>star</strong> they do not. The clustering coefficient measures the difference. We need two definitions first.</p>
<p><strong>Node-induced subgraph.</strong> Choose a set of nodes $S$. The induced subgraph $G[S]$ has exactly the nodes of $S$ and <span class="hl"><em>all</em> the edges of $G$ between them</span>: $G[S]=(S,E_S)$ with $E_S=\{\{u,v\}\in E\mid u,v\in S\}$. For example, take $G$ on nodes 1–5 with edges 12, 13, 23, 34, 35, 45, 25, and $S=\{3,4,5\}$. Then $G[S]$ is the triangle 3–4–5. Two typical mistakes are adding node 1 (it is not in $S$) and dropping the edge 3–5 (an induced subgraph keeps every edge).</p>
<p><strong>Ego-network.</strong> The induced subgraph around $u$: either $G[N(u)]$, without the ego $u$, or $G[\{u\}\cup N(u)]$, with it.</p>
<p>Now take every pair of neighbours of $u$. A pair $v,w$ gives a <strong>triad</strong> $v$–$u$–$w$ centred in $u$. The triad is <strong>closed</strong> if $v$ and $w$ are adjacent, which makes a triangle. The clustering coefficient is the fraction of closed triads:</p>
<div class="formula">$$cc(u)=\frac{|E(G[N(u)])|}{\binom{K(u)}{2}}=\frac{\#\text{ triangles containing }u}{\#\text{ triads centred in }u}\in[0,1]$$</div>
<p>Read it as a probability: pick two of my neighbours at random; how likely is it that they know each other? The value is 0 in a star (nobody knows anybody) and 1 in a clique (everybody knows everybody). The denominator $\binom{K(u)}2$ is the number of pairs of neighbours. Without it, nodes with many neighbours would score high only because they have more pairs.</p>
<p>The two fractions are two ways to compute the same number: count the edges in the ego-network, or count the triangles. In the notes' example, $u$ has neighbours A, B, C, D, E, and the edges among them are AB, AE, BC, BE, CE, DE. Six of the $\binom52=10$ triads are closed, so $cc(u)=6/10=0.6$.</p>
<div class="fig" id="nf-fig-cc"><div class="figtitle">Closing triads</div>
  <div class="controls">
    <button class="btn ghost" id="nf-cc-notes" type="button">notes' example</button>
    <button class="btn ghost" id="nf-cc-star" type="button">star</button>
    <button class="btn ghost" id="nf-cc-clique" type="button">tight-knit</button>
  </div>
  <div class="row"><div class="stage" id="nf-cc-stage"></div><div id="nf-cc-triads" style="display:grid;grid-template-columns:repeat(2,auto);gap:6px;align-content:start"></div></div>
  <div class="readout" id="nf-cc-read"></div>
  <p class="cap">Each button on the right is one triad centred in u. Click it to add or remove the edge between the two neighbours. The degree of u stays 5 the whole time, while cc(u) moves from 0 (star) to 1 (tight-knit).</p>
</div>
<p><strong>The bridge to graphlets.</strong> Computing $cc(u)$ means counting <strong>one</strong> small subgraph (the triangle) in <strong>one</strong> neighbourhood (the ego-network). <a href="#graphlets">Graphlets</a>, on the next page, generalise both: a larger neighbourhood and <em>every</em> small subgraph. This gives a finer description, and the limit is the cost of counting.</p>
<p>The definition above is for undirected graphs. Newman's <em>Networks</em> (2018) has directed extensions.</p>
<details class="think"><summary><span>What is $cc(u)$ for a node of degree 1?</span></summary><div><p>$\binom12=0$, so the formula is $0/0$ and undefined. Libraries pick a convention: NetworkX returns 0. When you use $cc$ as a feature, this matters: a leaf and a star centre both get 0, for different reasons. If the degree is also in the table, the classifier can separate them.</p></div></details>

<h2>The whole pipeline on Cora</h2>
<p class="prio know"><b>Know the idea</b> Mostly code: a baseline that you can extend for a project (L4).</p>
<p>The notes close the lecture with a toy version of the Cora citation task: twelve nodes in three classes (yellow 0–3, green 4–8, blue 9–11). The steps are exactly the pipeline:</p>
<ol>
<li><strong>Feature engineering</strong>: compute a feature vector for every $u$ (in code, with a scikit-learn transformer). This gives a $12\times d$ matrix.</li>
<li><strong>Node masking</strong>: split the nodes. The notes' train mask is <code>0 1 1 0 1 0 1 1 0 1 1 0</code>, so nodes 1, 2, 4, 6, 7, 9, 10 are for training and 0, 3, 5, 8, 11 are held out.</li>
<li><strong>Training</strong> on the train rows, then <strong>testing</strong> on the others. Using a trained model on new rows is also called <strong>inference</strong>.</li>
<li><strong>Model selection</strong>: try several classifiers and keep the best on validation data, which are labelled rows used neither for training nor for the final test. The notes sketch <em>logistic regression</em> and <em>stacking</em>.</li>
</ol>
<p><strong>Logistic regression</strong> gives each class its own weight for every feature. The score of a class is the weighted sum of the features of the node. A positive weight on “degree” for the class green means that a high degree is evidence for green; a negative weight is evidence against it. A function called <strong>softmax</strong> then turns the scores into probabilities that sum to 1: for example, the scores $2,1,0$ become about $0.67,\,0.24,\,0.09$. Training adjusts the weights until the true classes of the training rows get high probability.</p>
<p><strong>Stacking</strong> works like a committee. Several different classifiers each give their prediction. A last classifier takes these predictions as its input features, and learns whom to trust and when. It helps when the members make different mistakes.</p>
<div class="fig wide" id="nf-fig-cora"><div class="figtitle">Build the feature table, train a classifier</div>
  <div class="controls" id="nf-co-feats"></div>
  <div class="controls">
    <label>classifier <select id="nf-co-model"><option value="lr">logistic regression</option><option value="nc">nearest centroid</option></select></label>
    <button class="btn ghost" id="nf-co-mask" type="button">restore notes' train mask</button>
  </div>
  <div class="row"><div class="stage" id="nf-co-stage"></div><div class="stage" id="nf-co-table"></div></div>
  <div class="readout" id="nf-co-read"></div>
  <p class="cap">Tick features to add columns; the classifier is retrained in your browser every time. Click a node to move it between train (ringed) and test. Badges show the predicted class; a cross marks a wrong test prediction. The default (degree + clustering) predicts node 0 as blue: like 9 and 10 it has cc = 1, so its <em>role</em> looks the same. With all five centrality features 3 of 5 test nodes are right. Purely structural features describe a node's <em>role</em> (hub, bridge, leaf), not <em>which</em> group it sits in, so some mistakes cannot be fixed by adding more of them.</p>
</div>
<div class="ml box"><div class="lbl">Standardise the features first</div><p><strong>The problem.</strong> The features have very different ranges: here betweenness reaches 28, while a clustering coefficient stays in $[0,1]$. If a method compares two nodes by distance, a gap of 20 in betweenness hides any gap in clustering, only because of the units.</p>
<p><strong>The fix.</strong> We <strong>standardise</strong> each column: subtract the mean and divide by the standard deviation. The new number says how many standard deviations a node is above or below the average. For node 8:</p>
<ul>
<li>betweenness 28, with mean 4.7 and standard deviation 5.4, becomes about $+4.3$: far above average;</li>
<li>clustering 0.30, with mean 0.55 and standard deviation 0.36, becomes about $-0.7$: a bit below average.</li>
</ul>
<p>Now the two columns can be compared. The mean and the deviation are computed on the <strong>training rows only</strong>. Using the test rows too would let information about the test set enter the training (<strong>leakage</strong>), and the test would no longer be honest.</p></div>
<details class="think"><summary><span>The two classifiers in the figure, and the code</span></summary><div>
<p><strong>Logistic regression</strong> in symbols: one weight vector $w_c$ and one constant $b_c$ per class, a score $s_c=w_c^\top x+b_c$, probabilities by softmax. It is a <strong>linear</strong> model, because the score is a weighted sum. It is trained by gradient descent on the cross-entropy loss (both are in the <a href="#ml-toolbox">ML toolbox</a>). <strong>Nearest centroid</strong> is even simpler: average the training rows of each class and predict the class with the closest average. Both care about scale. In the code, the <code>Pipeline</code> fits the scaler on the training rows automatically.</p>
<pre><code>from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.array([[deg[u], eig[u], btw[u], clo[u], cc[u]] for u in G.nodes()])
y = np.array([0,0,0,0, 1,1,1,1,1, 2,2,2])
train = np.array([0,1,1,0,1,0,1,1,0,1,1,0], dtype=bool)

clf = make_pipeline(StandardScaler(), LogisticRegression())
clf.fit(X[train], y[train])
print((clf.predict(X[~train]) == y[~train]).mean())</code></pre>
</div></details>
<div class="warn box"><div class="lbl">What the toy example can and cannot show</div><p>It shows the <em>workflow</em>. With only 5 test nodes the accuracy is noise: one node changes it by 20 points. On the real Cora (2708 nodes), hand-made structural features do poorly. The reason is that the classes are research topics, and a topic is better predicted by <em>who you cite</em> (homophily) than by how central you are. <a href="#label-prop">Label propagation</a> and later <a href="#gnn-basics">GNNs</a> use exactly that.</p></div>

<h2>Vocabulary: walks, paths, connectivity</h2>
<p class="prio detail"><b>Detail</b> The words used to define the measures above (L4).</p>
<p>These words are behind the measures above. Closeness needs a <strong>connected</strong> graph, and so does the power method. On real data you usually compute these features per connected component, or only on the largest one. The three words that are easy to mix up:</p>
<ul>
<li>a <strong>walk</strong> of length $k$ is a sequence $v_0,\dots,v_k$ with $\{v_i,v_{i+1}\}\in E$ for all $i$;</li>
<li>a <strong>trail</strong> is a walk with no repeated edge;</li>
<li>a <strong>path</strong> is a walk with no repeated node (except possibly $v_0=v_k$).</li>
</ul>
<div class="fig" id="nf-fig-walk"><div class="figtitle">Walk, trail or path?</div>
  <div class="controls">
    <button class="btn ghost" id="nf-wk-yellow" type="button">notes' yellow example</button>
    <button class="btn ghost" id="nf-wk-orange" type="button">notes' orange example</button>
    <button class="btn ghost" id="nf-wk-undo" type="button">Undo</button>
    <button class="btn ghost" id="nf-wk-clear" type="button">Clear</button>
  </div>
  <div class="stage" id="nf-wk-stage"></div>
  <div class="readout" id="nf-wk-read"></div>
  <p class="cap">Click nodes in order to build a sequence. The yellow example v₀ v₁ v₃ v₂ v₁ v₄ revisits v₁ but no edge: a trail, not a path. The orange one v₀ v₁ v₂ v₃ v₄ uses the long arc for its last step and is a path.</p>
</div>
<details class="think"><summary><span>All the definitions, including directed graphs</span></summary><div>
<div class="tbl"><table>
<tr><th>Object</th><th>Definition</th></tr>
<tr><td><strong>Walk</strong> of length $k$</td><td>$v_0,\dots,v_k$ with $\{v_i,v_{i+1}\}\in E$ for all $i$</td></tr>
<tr><td><strong>Trail</strong></td><td>a walk with no repeated edge</td></tr>
<tr><td><strong>Path</strong></td><td>a walk with no repeated node (except possibly $v_0=v_k$)</td></tr>
<tr><td><strong>Connected</strong> $u,v$</td><td>there is a path between them; $G$ is connected if every pair is</td></tr>
<tr><td><strong>Connected component</strong></td><td>a maximal set of pairwise connected nodes</td></tr>
<tr><td><strong>Directed walk</strong> $u\to v$</td><td>$u=v_0,\dots,v_k=v$ with $(v_i,v_{i+1})\in E$ for all $i$: every arc is followed in its own direction</td></tr>
<tr><td><strong>Directed path</strong></td><td>a directed walk with no repeated node</td></tr>
<tr><td><strong>Reachable</strong></td><td>$v$ is reachable from $u$ if there is a directed path $u\to v$. Not symmetric: $u$ may not be reachable from $v$</td></tr>
<tr><td><strong>Strongly connected</strong> (digraph)</td><td>for all $u,v$: a directed path $u\to v$ <em>and</em> one $v\to u$</td></tr>
<tr><td><strong>Strongly connected component</strong> (SCC)</td><td>a maximal $C\subseteq V$ in which every two nodes are mutually reachable</td></tr>
<tr><td><strong>Underlying undirected graph</strong></td><td>ignore directions: each arc $(u,v)$ becomes the edge $\{u,v\}$</td></tr>
<tr><td><strong>Weakly connected</strong> (digraph)</td><td>the underlying undirected graph is connected</td></tr>
<tr><td><strong>Weakly connected component</strong> (WCC)</td><td>a maximal set of nodes that forms a connected component of the underlying undirected graph</td></tr>
</table></div>
<p><strong>Example.</strong> Take the arcs $a\to b$, $b\to c$, $c\to a$, $c\to d$. Node $d$ is reachable from $a$, but $a$ is not reachable from $d$. The SCCs are $\{a,b,c\}$ and $\{d\}$. There is a single WCC, $\{a,b,c,d\}$. So the digraph is weakly but not strongly connected.</p>
</div></details>

<h2>The five features side by side</h2>
<p>The last column compares three nodes of the 12-node graph used in the figures.</p>
<div class="tbl"><table>
<tr><th>Feature</th><th>The question it asks</th><th>How far it looks</th><th>nodes 8 / 3 / 10</th></tr>
<tr><td>Degree</td><td>how many neighbours?</td><td>1 hop</td><td>5 / 4 / 3</td></tr>
<tr><td>Eigenvector centrality</td><td>are my neighbours important?</td><td>whole graph, by repeated sums</td><td>0.51 / 0.32 / 0.37</td></tr>
<tr><td>Betweenness</td><td>am I a bottleneck?</td><td>whole graph, shortest paths</td><td>28 / 26 / 0</td></tr>
<tr><td>Closeness</td><td>am I near everybody?</td><td>whole graph, shortest paths</td><td>0.056 / 0.053 / 0.038</td></tr>
<tr><td>Clustering coefficient</td><td>do my neighbours know each other?</td><td>1 hop, only triangles</td><td>0.30 / 0.17 / 1</td></tr>
</table></div>
<p>Node 10 has a smaller degree than node 3, but it sits in the dense group around the hub 8, so it has a higher eigenvector centrality. Yet no shortest path needs it, so its betweenness is 0.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Before deep learning, we described each node with hand-made features and gave the table to an ordinary classifier. The features must tell nodes apart. Degree counts the neighbours: it is $A$ times the all-ones vector, because a row of $A$ selects the neighbours. Eigenvector centrality repeats this: collect the neighbours' values, sum, normalise. If the graph is undirected, connected and not bipartite, it converges to the leading eigenvector of $A$. This is already message passing, without the learning. Betweenness finds bottlenecks, and closeness finds nodes near everybody. The clustering coefficient is the fraction of pairs of neighbours that are linked. It counts triangles, and graphlets extend it to every small induced subgraph.”</p></div>
`,
  init(root) {
    const { el, graph, plot, color, fmt, la } = MLG;
    const q = (s) => root.querySelector(s);

    // ---------- shared graph helpers ----------
    const CORA_E = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4], [3, 8], [4, 5], [4, 6], [5, 6], [6, 7], [6, 8], [8, 9], [8, 10], [9, 10], [9, 11], [10, 11], [8, 11]];
    const CORA_P = [[30, 156], [32, 25], [89, 85], [194, 74], [194, 186], [192, 252], [258, 257], [315, 287], [366, 156], [433, 122], [374, 85], [431, 32]].map(([x, y]) => [x + 15, y + 12]);
    const CORA_Y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2];
    const NOTES_MASK = [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0];
    const adjList = (n, E) => { const N = Array.from({ length: n }, () => []); E.forEach(([a, b]) => { N[a].push(b); N[b].push(a); }); return N; };
    function bfs(N, s) {
      const d = new Array(N.length).fill(-1), sig = new Array(N.length).fill(0), order = [], pred = N.map(() => []);
      d[s] = 0; sig[s] = 1; const Q = [s];
      while (Q.length) { const v = Q.shift(); order.push(v); N[v].forEach(w => { if (d[w] < 0) { d[w] = d[v] + 1; Q.push(w); } if (d[w] === d[v] + 1) { sig[w] += sig[v]; pred[w].push(v); } }); }
      return { d, sig, order, pred };
    }
    function betweenness(N) { // Brandes; unordered pairs
      const b = new Array(N.length).fill(0);
      N.forEach((_, s) => {
        const { sig, order, pred } = bfs(N, s); const delta = new Array(N.length).fill(0);
        for (let i = order.length - 1; i >= 0; i--) { const w = order[i]; pred[w].forEach(v => { delta[v] += sig[v] / sig[w] * (1 + delta[w]); }); if (w !== s) b[w] += delta[w]; }
      });
      return b.map(x => x / 2);
    }
    const closeness = N => N.map((_, u) => { const { d } = bfs(N, u); const s = d.reduce((a, x) => a + Math.max(x, 0), 0); return s ? 1 / s : 0; });
    const clustering = N => N.map((nb, u) => { const k = nb.length; if (k < 2) return 0; let t = 0; for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) if (N[nb[i]].includes(nb[j])) t++; return t / (k * (k - 1) / 2); });
    function eigcent(A) { const ev = la.eigSym(A); let v = ev.vectors[A.length - 1]; if (v.reduce((s, x) => s + x, 0) < 0) v = v.map(x => -x); return v.map(x => Math.abs(x) < 1e-12 ? 0 : x); }

    // ---------- 1. power method ----------
    (function () {
      const graphs = {
        cora: { n: 12, E: CORA_E, P: CORA_P, lab: i => String(i) },
        four: { n: 4, E: [[0, 1], [1, 2], [1, 3], [2, 3]], P: [[70, 160], [210, 160], [350, 70], [350, 250]], lab: i => String(i + 1) },
        star: { n: 4, E: [[0, 1], [1, 2], [1, 3]], P: [[70, 160], [210, 160], [350, 70], [350, 250]], lab: i => String(i + 1) }
      };
      const gs = q('#nf-pw-graph'), init = q('#nf-pw-init'), stage = q('#nf-pw-stage'), pstage = q('#nf-pw-plot'), read = q('#nf-pw-read');
      let G, A, e, hist, t, g, v1, lam, timer = null;
      function setup() {
        if (timer) { clearInterval(timer); timer = null; }
        G = graphs[gs.value]; A = la.adj(G.n, G.E);
        const ev = la.eigSym(A); lam = ev.values; v1 = eigcent(A);
        e = init.value === 'ones' ? new Array(G.n).fill(1) : Array.from({ length: G.n }, (_, i) => +(i === 0));
        e = la.scale(e, 1 / la.norm(e)); hist = []; t = 0;
        stage.innerHTML = '';
        g = graph(stage, { nodes: G.P.map((p, i) => ({ id: i, x: p[0], y: p[1], label: G.lab(i) })), edges: G.E }, { width: 480, height: 330, r: 14 });
        draw();
      }
      function step() {
        const nx = la.mul(A, e); const nn = la.norm(nx); const next = la.scale(nx, 1 / nn);
        hist.push(Math.max(la.norm(la.add(next, e, -1)), 1e-12)); e = next; t++; draw();
      }
      function draw() {
        const mx = Math.max(...e.map(Math.abs)) || 1;
        g.nodeStyle((n, i) => { const s = Math.abs(e[i]) / mx; return { r: 8 + 16 * s, fill: color.seq(0.15 + 0.85 * s), light: s < 0.5 }; });
        g.badges((n, i) => fmt(e[i], 3));
        const T = Math.max(20, hist.length);
        plot(pstage, { width: 330, height: 250, x: [0, T], y: [-8, 1], xlabel: 'iteration t', ylabel: 'log10 ‖eᵗ − eᵗ⁻¹‖', yticks: 9,
          lines: hist.length ? [{ pts: hist.map((h, i) => [i + 1, Math.max(-8, Math.log10(h))]) }] : [],
          points: hist.length ? [{ x: hist.length, y: Math.max(-8, Math.log10(hist[hist.length - 1])), color: color.token('--mark') }] : [] });
        const n = G.n; const l1 = lam[n - 1], l2 = Math.max(Math.abs(lam[n - 2]), Math.abs(lam[0]));
        const err = Math.min(la.norm(la.add(e, v1, -1)), la.norm(la.add(e, v1, 1)));
        const bip = Math.abs(lam[0] + l1) < 1e-9;
        read.textContent = `t = ${t}    ‖eᵗ − eᵗ⁻¹‖ = ${hist.length ? hist[hist.length - 1].toExponential(2) : '—'}    distance to v₁ = ${err.toExponential(2)}\n` +
          `eᵗ = [${e.map(x => fmt(x, 3)).join(', ')}]\n` +
          `v₁ = [${v1.map(x => fmt(x, 3)).join(', ')}]   (from an eigendecomposition)\n` +
          `λ₁ = ${fmt(l1, 3)}   largest other |λ| = ${fmt(l2, 3)}   ratio = ${fmt(l2 / l1, 3)}` + (bip ? `   ← λ_min = −λ₁: bipartite, no convergence` : '');
      }
      q('#nf-pw-step').addEventListener('click', step);
      q('#nf-pw-run').addEventListener('click', () => {
        if (timer) return; let k = 0;
        timer = setInterval(() => {
          if (!root.contains(stage)) { clearInterval(timer); timer = null; return; }
          step(); k++;
          if ((hist.length && hist[hist.length - 1] < 1e-7) || k >= 60) { clearInterval(timer); timer = null; }
        }, 70);
      });
      q('#nf-pw-reset').addEventListener('click', setup);
      gs.addEventListener('change', setup); init.addEventListener('change', setup);
      setup();
    })();

    // ---------- Cora features (shared by figures 2 and 4) ----------
    const N = adjList(12, CORA_E), A12 = la.adj(12, CORA_E);
    const F = { deg: N.map(x => x.length), eig: eigcent(A12), btw: betweenness(N), clo: closeness(N), cc: clustering(N) };
    F.and = N.map(nb => nb.reduce((s, v) => s + N[v].length, 0) / nb.length);
    const FNAME = { deg: 'degree', eig: 'eigenvector', btw: 'betweenness', clo: 'closeness', cc: 'clustering', and: 'mean nbr degree' };
    const FFMT = { deg: x => String(x), eig: x => fmt(x, 3), btw: x => fmt(x, 2), clo: x => fmt(x, 4), cc: x => fmt(x, 2), and: x => fmt(x, 2) };
    const rankOf = (arr, i) => 1 + arr.filter(x => x > arr[i] + 1e-9).length;
    const classCol = c => color.cat([4, 2, 0][c]);   // yellow-ish, green, blue
    const coraNodes = () => CORA_P.map((p, i) => ({ id: i, x: p[0], y: p[1] }));

    // ---------- 2. centrality comparison ----------
    (function () {
      const sel = q('#nf-ce-measure'), stage = q('#nf-ce-stage'), tbl = q('#nf-ce-table'), read = q('#nf-ce-read');
      const g = graph(stage, { nodes: coraNodes(), edges: CORA_E }, { width: 480, height: 330, r: 15 });
      let cur = 3;
      function draw() {
        const m = sel.value, v = F[m], mx = Math.max(...v), mn = Math.min(...v);
        g.nodeStyle((n, i) => { const s = (v[i] - mn) / ((mx - mn) || 1); return { fill: color.seq(0.12 + 0.88 * s), light: s < 0.5, ring: i === cur }; });
        g.badges((n, i) => FFMT[m](v[i]));
        let h = '<table class="mat"><tr><th>measure</th><th>node ' + cur + '</th><th>rank</th></tr>';
        ['deg', 'eig', 'btw', 'clo', 'cc'].forEach(k => { h += `<tr><th style="text-align:left">${FNAME[k]}</th><td>${FFMT[k](F[k][cur])}</td><td class="${rankOf(F[k], cur) === 1 ? 'on' : ''}">${rankOf(F[k], cur)}</td></tr>`; });
        tbl.innerHTML = h + '</table>';
        const top = v.indexOf(mx);
        read.textContent = `node ${cur}: neighbours {${N[cur].join(', ')}}\nhighest ${FNAME[m]}: node ${top} (${FFMT[m](mx)})    ties share a rank`;
      }
      g.onClick(id => { cur = id; draw(); });
      sel.addEventListener('change', draw); draw();
    })();

    // ---------- 3. clustering coefficient explorer ----------
    (function () {
      const L = ['A', 'B', 'C', 'D', 'E'];
      const pairs = []; for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++) pairs.push([i, j]);
      const notes = ['01', '04', '12', '14', '24', '34'];
      let on = new Set(notes);
      const stage = q('#nf-cc-stage'), box = q('#nf-cc-triads'), read = q('#nf-cc-read');
      const pos = [[120, 32], [205, 92], [175, 192], [65, 192], [35, 92]];
      const btns = pairs.map(([i, j]) => { const b = el('button', { class: 'btn ghost', type: 'button', text: `${L[i]}–u–${L[j]}` }, box); b.addEventListener('click', () => { const k = '' + i + j; on.has(k) ? on.delete(k) : on.add(k); draw(); }); return b; });
      function draw() {
        stage.innerHTML = '';
        const nodes = [{ id: 'u', x: 120, y: 118 }, ...pos.map((p, i) => ({ id: L[i], x: p[0], y: p[1] }))];
        const edges = L.map(x => ['u', x]).concat(pairs.filter(([i, j]) => on.has('' + i + j)).map(([i, j]) => [L[i], L[j]]));
        const g = graph(stage, { nodes, edges }, { width: 240, height: 225, r: 14, drag: false });
        g.nodeStyle(n => n.id === 'u' ? { fill: color.token('--ok') } : { fill: color.token('--mark') });
        g.edgeStyle(e => e.s === 'u' ? { dim: true } : { hot: true });
        btns.forEach((b, k) => b.classList.toggle('on', on.has('' + pairs[k][0] + pairs[k][1])));
        read.textContent = `K(u) = 5    triads centred in u = C(5,2) = 10    closed triads = |E(G[N(u)])| = ${on.size}\ncc(u) = ${on.size}/10 = ${fmt(on.size / 10, 1)}`;
      }
      q('#nf-cc-notes').addEventListener('click', () => { on = new Set(notes); draw(); });
      q('#nf-cc-star').addEventListener('click', () => { on = new Set(); draw(); });
      q('#nf-cc-clique').addEventListener('click', () => { on = new Set(pairs.map(([i, j]) => '' + i + j)); draw(); });
      draw();
    })();

    // ---------- 4. feature table + classifier ----------
    (function () {
      const feats = ['deg', 'eig', 'btw', 'clo', 'cc', 'and'];
      const chosen = new Set(['deg', 'cc']);
      const fbox = q('#nf-co-feats');
      el('span', { text: 'features:' }, fbox);
      feats.forEach(k => {
        const lab = el('label', {}, fbox); const cb = el('input', { type: 'checkbox', id: 'nf-co-f-' + k }, lab); cb.checked = chosen.has(k);
        el('span', { text: FNAME[k] }, lab);
        cb.addEventListener('change', () => { cb.checked ? chosen.add(k) : chosen.delete(k); draw(); });
      });
      let mask = NOTES_MASK.slice();
      const model = q('#nf-co-model'), stage = q('#nf-co-stage'), tbl = q('#nf-co-table'), read = q('#nf-co-read');
      const g = graph(stage, { nodes: coraNodes(), edges: CORA_E }, { width: 480, height: 330, r: 14 });
      g.onClick(id => { mask[id] = 1 - mask[id]; draw(); });
      q('#nf-co-mask').addEventListener('click', () => { mask = NOTES_MASK.slice(); draw(); });
      model.addEventListener('change', draw);

      function train(X, y, tr) {
        const d = X[0].length, C = 3, idx = tr;
        if (model.value === 'nc') {
          const cen = [0, 1, 2].map(c => { const rows = idx.filter(i => y[i] === c); return rows.length ? Array.from({ length: d }, (_, k) => rows.reduce((s, i) => s + X[i][k], 0) / rows.length) : null; });
          return x => { let best = -1, bd = Infinity; cen.forEach((m, c) => { if (!m) return; const dd = x.reduce((s, v, k) => s + (v - m[k]) ** 2, 0); if (dd < bd) { bd = dd; best = c; } }); return best; };
        }
        let W = la.zeros(C, d + 1);
        for (let it = 0; it < 600; it++) {
          const G = la.zeros(C, d + 1);
          idx.forEach(i => { const xi = [...X[i], 1]; const p = la.softmax(W.map(w => la.dot(w, xi))); p.forEach((pc, c) => { const gc = pc - (y[i] === c ? 1 : 0); for (let k = 0; k <= d; k++) G[c][k] += gc * xi[k]; }); });
          W = W.map((w, c) => w.map((wk, k) => wk - 0.5 * (G[c][k] / idx.length + (k < d ? 0.01 * wk : 0))));
        }
        return x => { const s = W.map(w => la.dot(w, [...x, 1])); return s.indexOf(Math.max(...s)); };
      }
      function draw() {
        const cols = feats.filter(k => chosen.has(k));
        const tr = mask.map((m, i) => m ? i : -1).filter(i => i >= 0), te = mask.map((m, i) => m ? -1 : i).filter(i => i >= 0);
        let pred = null;
        if (cols.length && tr.length) {
          const raw = CORA_Y.map((_, i) => cols.map(k => F[k][i]));
          const mu = cols.map((_, k) => tr.reduce((s, i) => s + raw[i][k], 0) / tr.length);
          const sd = cols.map((_, k) => Math.sqrt(tr.reduce((s, i) => s + (raw[i][k] - mu[k]) ** 2, 0) / tr.length) || 1);
          const X = raw.map(r => r.map((v, k) => (v - mu[k]) / sd[k]));
          const f = train(X, CORA_Y, tr); pred = X.map(f);
        }
        g.nodeStyle((n, i) => ({ fill: classCol(CORA_Y[i]), ring: !!mask[i] }));
        g.badges((n, i) => pred ? (mask[i] ? '' : (pred[i] === CORA_Y[i] ? '✓' : '✗ ' + ['yel', 'grn', 'blu'][pred[i]])) : '');
        let h = '<table class="mat"><tr><th>u</th><th>split</th>' + cols.map(k => `<th>${FNAME[k]}</th>`).join('') + '<th>pred</th></tr>';
        CORA_Y.forEach((c, i) => {
          const sp = mask[i] ? 'train' : 'test';
          h += `<tr><th><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${classCol(c)}"></span> ${i}</th><td style="background:${mask[i] ? 'var(--mark-soft)' : 'var(--ok-soft)'}">${sp}</td>` +
            cols.map(k => `<td>${FFMT[k](F[k][i])}</td>`).join('') +
            `<td>${pred ? `<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${classCol(pred[i])}"></span>` : '—'}</td></tr>`;
        });
        tbl.innerHTML = h + '</table>';
        if (!cols.length) { read.textContent = 'Tick at least one feature.'; return; }
        if (!tr.length) { read.textContent = 'No training nodes: click nodes to put some in the training set.'; return; }
        const acc = ids => ids.length ? ids.filter(i => pred[i] === CORA_Y[i]).length + ' / ' + ids.length : '—';
        const miss = new Set(tr.map(i => CORA_Y[i]));
        read.textContent = `${model.value === 'lr' ? 'logistic regression (softmax, 600 GD steps, small L2)' : 'nearest centroid'} on ${cols.length} standardised feature${cols.length > 1 ? 's' : ''}\n` +
          `train accuracy ${acc(tr)}    test accuracy ${acc(te)}` + (miss.size < 3 ? `\nwarning: some class has no training node, so it can never be predicted` : '');
      }
      draw();
    })();

    // ---------- 5. walk / trail / path checker ----------
    (function () {
      const nodes = [{ id: 0, x: 150, y: 150, label: 'v0' }, { id: 1, x: 245, y: 150, label: 'v1' }, { id: 2, x: 370, y: 150, label: 'v2' }, { id: 3, x: 275, y: 40, label: 'v3' }, { id: 4, x: 275, y: 260, label: 'v4' }];
      const edges = [{ s: 0, t: 1 }, { s: 0, t: 4 }, { s: 1, t: 3 }, { s: 1, t: 2 }, { s: 2, t: 3 }, { s: 1, t: 4 }, { s: 3, t: 4, bend: 340 }];
      const stage = q('#nf-wk-stage'), read = q('#nf-wk-read');
      const g = graph(stage, { nodes, edges }, { width: 430, height: 300, r: 16, drag: false });
      const key = (a, b) => Math.min(a, b) + '-' + Math.max(a, b);
      const E = new Set(edges.map(e => key(e.s, e.t)));
      let seq = [];
      function draw() {
        const used = new Map(); for (let i = 0; i + 1 < seq.length; i++) { const k = key(seq[i], seq[i + 1]); used.set(k, (used.get(k) || 0) + 1); }
        g.edgeStyle(e => { const c = used.get(key(e.s, e.t)) || 0; return c ? { hot: true, color: c > 1 ? color.token('--bad') : null } : {}; });
        g.nodeStyle((n) => { const c = seq.filter(x => x === n.id).length; return { ring: c > 0, fill: c > 1 ? color.token('--mark') : null }; });
        g.badges(n => { const at = seq.map((x, i) => x === n.id ? i : -1).filter(i => i >= 0); return at.length ? at.join(',') : ''; });
        if (!seq.length) { read.textContent = 'Click a node to start the sequence.'; return; }
        const s = 'sequence: ' + seq.map(i => 'v' + i).join(' → ') + `    length k = ${seq.length - 1}\n`;
        for (let i = 0; i + 1 < seq.length; i++) if (!E.has(key(seq[i], seq[i + 1]))) { read.textContent = s + `not a walk: {v${seq[i]}, v${seq[i + 1]}} is not an edge`; return; }
        const repE = [...used.values()].some(c => c > 1);
        const inner = seq.slice(0, -1), closed = seq.length > 1 && seq[0] === seq[seq.length - 1];
        const nodesToCheck = closed ? inner : seq;
        const repV = new Set(nodesToCheck).size < nodesToCheck.length;
        let verdict;
        if (seq.length === 1) verdict = 'a single node: a walk of length 0 (trivially a path)';
        else if (repE) verdict = 'a WALK only: an edge is used twice (red), so not a trail';
        else if (repV) verdict = 'a TRAIL but not a path: no edge repeats, but a node does (peach)';
        else verdict = closed ? 'a closed PATH (a cycle): only v_0 = v_k repeats' : 'a PATH (so also a trail and a walk): no node repeats';
        read.textContent = s + verdict;
      }
      g.onClick(id => { seq.push(id); draw(); });
      q('#nf-wk-undo').addEventListener('click', () => { seq.pop(); draw(); });
      q('#nf-wk-clear').addEventListener('click', () => { seq = []; draw(); });
      q('#nf-wk-yellow').addEventListener('click', () => { seq = [0, 1, 3, 2, 1, 4]; draw(); });
      q('#nf-wk-orange').addEventListener('click', () => { seq = [0, 1, 2, 3, 4]; draw(); });
      draw();
    })();
  },
  quiz: [
    { q: "For the notes' directed graph with edges $2\\to1,\\ 2\\to3,\\ 4\\to2,\\ 4\\to3$, which vector holds the in-degrees?", a: ["$A\\mathbb{1}=(0,2,0,2)$","$A^\\top\\mathbb{1}=(1,1,2,0)$","$A^2\\mathbb{1}$","$(1,1,1,1)$"], correct: 1, why: "Row $u$ of $A$ lists the edges leaving $u$, so row sums $A\\mathbb{1}$ are out-degrees. In-degrees are column sums, i.e. $A^\\top\\mathbb{1}=(1,1,2,0)$: node 3 receives from 2 and 4." },
    { q: "With $e^0=\\mathbb{1}$, what does the first power-method step $e^1=Ae^0$ contain (before normalising)?", a: ["The eigenvector centrality","The clustering coefficients","The degrees","The number of triangles per node"], correct: 2, why: "Each row of $A$ masks the all-ones vector, so $(A\\mathbb{1})_u=K(u)$. The second step gives each node the sum of its neighbours' degrees, and the iterations converge to the leading eigenvector." },
    { q: "Why does the notes' convergence proof require $G$ to be <em>not bipartite</em>?", a: ["Otherwise $A$ is not symmetric","Otherwise the leading eigenvector has negative entries","Otherwise $A$ is not irreducible","Otherwise $-\\lambda_1$ is also an eigenvalue, so $(\\lambda_n/\\lambda_1)^t=(-1)^t$ does not vanish"], correct: 3, why: "Perron–Frobenius gives $|\\lambda_i|\\le\\lambda_1$ only. For a connected graph, $-\\lambda_1$ is an eigenvalue exactly when the graph is bipartite. That component flips sign every step, so the normalised iterate oscillates. The leading eigenvector is still positive; only the plain iteration fails." },
    { q: "Node $u$ has 4 neighbours and there are 3 edges among them. What is $cc(u)$?", a: ["$1/2$","$3/4$","$3/10$","$1/4$"], correct: 0, why: "There are $\\binom42=6$ triads centred in $u$ (pairs of neighbours) and 3 of them are closed. $cc(u)=3/6=0.5$. Dividing by the degree instead ($3/4$) is a common slip." },
    { q: "A student computes $cc(u)$ by taking the subgraph on $N(u)$ but only copying the edges they remember from the drawing, missing one. Which definition did they violate?", a: ["Ego-network including the ego","Strong connectivity","Node-induced subgraph: $G[S]$ must contain <em>all</em> edges of $G$ between nodes of $S$","Graph isomorphism"], correct: 2, why: "The notes' “wrong answer 2” is exactly this: nodes 3, 4, 5 with only edges 3–4 and 4–5. An induced subgraph keeps every edge of $G$ whose endpoints are both in $S$." },
    { q: "In a “barbell” graph (two cliques joined by a single bridge path), which node has the largest betweenness?", a: ["A node in the middle of the bridge path","Any clique node","All nodes tie","The node with the highest clustering coefficient"], correct: 0, why: "Every shortest path between the two cliques must cross the bridge, so bridge nodes lie on a quadratic number of shortest paths. Clique nodes have high clustering but low betweenness." },
    { q: "You standardise features using the mean and standard deviation of <em>all 12</em> nodes, test nodes included. What is the issue?", a: ["None; more data gives better estimates","Standardisation changes the class labels","Logistic regression cannot use standardised features","Information from the test set leaks into training; statistics should come from the training rows"], correct: 3, why: "Anything fitted, including scaler statistics, should be fitted on training data only. Using test rows is a (small) form of data leakage. In scikit-learn, putting the scaler inside a <code>Pipeline</code> and calling <code>fit</code> on the training rows does this automatically." },
    { q: "The sequence $v_0, v_1, v_3, v_2, v_1, v_4$ on the notes' graph is…", a: ["a path","a trail but not a path","not a walk","a walk but not a trail"], correct: 1, why: "All consecutive pairs are edges and no edge repeats, so it is a trail. Node $v_1$ appears twice (and is not the endpoint), so it is not a path." }
  ]
});
