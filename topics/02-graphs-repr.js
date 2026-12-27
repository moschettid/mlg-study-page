/* Graphs & representations: lecture 1 (definitions, operations, line graphs, attributes)
   and the storage formats of the running 7-node digraph A–G (adjacency, COO, CSR, lists, incidence). */
MLG.page({
  id: 'graphs-repr',
  order: 2,
  part: 'Foundations',
  title: 'Graphs and how a computer stores them',
  short: 'Graphs & representations',
  lectures: 'L1–L2',
  prereqs: [],
  blurb: 'A fast pass through the course notation for graphs, then the part ML code actually depends on: the same 7-node digraph written as an adjacency matrix, COO (PyG’s edge_index), CSR, lists and an incidence matrix.',
  html: String.raw`
<style>
.gr-panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px 18px; }
.gr-panel { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.gr-panel h4 { font: 650 .92rem var(--f-display); margin: 0; }
.gr-panel h4 small { font: 500 .72rem var(--f-mono); color: var(--muted); margin-left: 6px; }
.gr-panel .stage { overflow-x: auto; }
.mat td.gr-scan-o { background: var(--mark-soft); }
.mat td.gr-scan-i { background: var(--ok-soft); }
.mat td.on.gr-o, .mat td.gr-o.on { background: var(--mark); color: #fff; }
.mat td.on.gr-i, .mat td.gr-i.on { background: var(--ok); color: #fff; }
.mat td.gr-o { outline: 2px solid var(--mark); }
.mat td.gr-i { outline: 2px solid var(--ok); }
.mat td.gr-sum { background: transparent; color: var(--muted); font-weight: 600; }
.mat td.gr-neg { background: var(--node-soft); color: var(--ink); }
.mat td.gr-neg.gr-o { background: var(--mark); color: #fff; }
.mat td.gr-neg.gr-i { background: var(--ok); color: #fff; }
.mat td.gr-loop { outline: 2px dashed var(--bad); }
.mat th.gr-hd { color: var(--mark); }
.mat td.gr-dim { background: transparent; color: var(--muted); }
.gr-list { font: .82rem/1.75 var(--f-mono); background: var(--sunk); border-radius: 8px; padding: 8px 12px; }
.gr-list span { padding: 1px 3px; border-radius: 4px; }
.gr-list span.gr-o { background: var(--mark); color: #fff; }
.gr-list span.gr-i { background: var(--ok); color: #fff; }
.gr-list div.gr-scan-o { background: var(--mark-soft); border-radius: 4px; }
.gr-grid rect { stroke: var(--surface); stroke-width: 1; }
.gr-panel.gr-full { grid-column: 1 / -1; }
.fig mjx-container > svg { display: inline; }
</style>

<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A graph is a <strong>set of links</strong>, and it is also a <strong>selection of cells in a table</strong> with one row and one column per node. Each view gives a way to store it: a list of links (COO, CSR) or an adjacency matrix. Real graphs fill very few cells, so libraries store the list.</p></div>

<h2>Two ways to look at a graph</h2>
<p class="prio core"><b>Core</b> The two views, and undirected, directed and simple graphs. Everything else builds on this (L1).</p>
<p>A <strong>graph</strong> $G=(V,E)$ is made of two disjoint sets: the nodes $V$ and the edges $E\subseteq V\times V$. You can read $E$ in two ways:</p>
<ol>
<li><strong>A set of links</strong>: a list of pairs $(u,v)$.</li>
<li><strong>A subset of $V\times V$.</strong> Draw a table with the nodes on the rows and on the columns. Every cell is a possible link, and the graph is the set of cells you mark, as in battleship.</li>
</ol>
<div class="fig static" id="gr-fig-vv"><div class="figtitle">$E$ is a selection of cells of $V\times V$</div>
  <div class="row"><div class="stage" id="gr-vv-g"></div><div class="stage" id="gr-vv-t"></div></div>
  <p class="cap">The lecture’s 4-node digraph. Every ordered pair is a cell of $V\times V$; the filled cells are the edges, including the self-loop $v_2v_2$. This table is already an adjacency matrix in disguise.</p>
</div>
<p>With no other condition the pairs are ordered, and you have a <strong>directed graph</strong>. Constraints on the cells give the other cases:</p>
<ul>
<li><strong>Symmetry</strong>: $(u,v)\in E \Leftrightarrow (v,u)\in E$. Order no longer matters, we write $\{u,v\}$, and the graph is <strong>undirected</strong>.</li>
<li><strong>No self-loops</strong>: $(v,v)\notin E$ for every $v$. With symmetry, this gives a <strong>simple graph</strong>.</li>
</ul>
<p>In ML, self-loops are sometimes added on purpose. Graph neural networks often replace $A$ by $A+I$, so that every node also listens to itself.</p>
<p><strong>What direction means.</strong> Cause and effect, before and after, dependence, citation, transfer, flow. The two endpoints have different <strong>roles</strong>:</p>
<div class="tbl"><table>
<tr><th>$u$ in $(u,v)$</th><th>$v$ in $(u,v)$</th></tr>
<tr><td>source · sender · head · subject</td><td>target · destination · receiver · tail · object</td></tr>
</table></div>
<div class="warn box"><div class="lbl">Watch out: head and tail</div><p>In lecture 1, and in knowledge graphs, the source (the subject) is the head. In directed <em>hypergraphs</em> (<a href="#beyond-simple">next page</a>) an edge goes from tail to head. Always check the convention of the paper you read.</p></div>
<details class="think"><summary><span>Names: endpoint, adjacent, incident, consecutive</span></summary><div>
<p>The two nodes of an edge are its <strong>endpoints</strong>: they are <strong>adjacent</strong> to each other and <strong>incident</strong> with the edge. Two edges are <strong>adjacent</strong> if they share exactly one endpoint. For two arcs $(u,v)$ and $(w,z)$ there are four cases: they leave the same node ($u=w$), they enter the same node ($v=z$), or they are <strong>consecutive</strong> ($v=w$ or $z=u$), so you can walk one after the other. The consecutive case is the one to remember: it defines the directed line graph at the end of this page.</p>
</div></details>

<h2>Sparse or dense?</h2>
<p class="prio core"><b>Core</b> Sparse against dense, because it decides how you store the graph. The density formula itself is a detail (L1).</p>
<p>The <strong>order</strong> of a graph is its number of nodes, $n=|V|$. The <strong>size</strong> is its number of edges, $\ell=|E|$. <strong>Density</strong> says how much of the table is filled: the links you have, divided by the links that could exist (self-loops excluded).</p>
<p>The running example of this page has 7 nodes and 12 arcs. $7\cdot6=42$ arcs are possible, so the density is $12/42\approx0.29$. In an undirected graph there are half as many possible links, $n(n-1)/2$.</p>
<details class="think"><summary><span>The density formulas</span></summary><div>
<div class="formula">$$\operatorname{dens}(G)=\frac{\ell}{n(n-1)}\ \ \text{(directed)}\qquad\qquad \operatorname{dens}(G)=\frac{2\ell}{n(n-1)}\ \ \text{(undirected)}$$</div>
</div></details>
<p>A graph is <strong>sparse</strong> if $\ell=O(n)$ and <strong>dense</strong> if $\ell=O(n^2)$. Almost every real network is sparse: a person has a few hundred friends, not a few billion. Nearly all the cells of its table are zeros, which all repeat the same message, “no link”. Storing them wastes memory, so <span class="hl">use sparse data structures</span>.</p>
<div class="fig" id="gr-fig-dens"><div class="figtitle">Density and memory calculator</div>
  <div class="controls">
    <label>preset <select id="gr-d-pre">
      <option value="ex">running example (7 nodes, 12 arcs)</option>
      <option value="cora">Cora citation graph</option>
      <option value="soc">social network, 1M users</option>
      <option value="full">complete digraph, 50 nodes</option>
    </select></label>
    <label><input type="checkbox" id="gr-d-dir" checked> directed</label>
    <label>bytes per entry $K$ <select id="gr-d-k"><option value="4">4 (int32 / float32)</option><option value="8" selected>8 (int64 / double)</option></select></label>
  </div>
  <div class="controls">
    <label>order $n$ <input type="range" id="gr-d-n" min="0.6" max="8" step="0.01"><output id="gr-d-no"></output></label>
    <label>average degree $\ell/n$ <input type="range" id="gr-d-deg" min="-1" max="3" step="0.01"><output id="gr-d-dego"></output></label>
  </div>
  <div class="row"><div class="stage" id="gr-d-grid"></div><div class="stage" id="gr-d-bars"></div></div>
  <div class="readout" id="gr-d-read"></div>
  <p class="cap">The grid (shown for $n\le 14$) is the notes’ picture of the denominator: the upper triangle for undirected graphs, everything except the diagonal for digraphs. Push $n$ to a million with a realistic average degree and watch the dense matrix go from bytes to terabytes while the sparse formats stay in megabytes.</p>
</div>

<h2>Features: what we know about nodes and edges</h2>
<p class="prio core"><b>Core</b> The node and edge feature matrices are the starting point of any GNN code (L1).</p>
<p>Links and nodes can carry <strong>attributes</strong>. A link may have a distance, a cost, a probability, a capacity, a timestamp or a type. A node may have a text, an image, a category or some numbers. Models work on matrices, so we turn attributes into numbers and stack them, one row per object:</p>
<div class="tbl"><table>
<tr><th></th><th>One object</th><th>All of them</th><th>In PyG</th></tr>
<tr><td><strong>Nodes</strong></td><td>a vector $\vec u\in\mathbb{R}^{d_v}$</td><td><strong>node feature matrix</strong> $U\in\mathbb{R}^{n\times d_v}$</td><td><code>x</code>, shape <code>[n, d_v]</code></td></tr>
<tr><td><strong>Edges</strong></td><td>a vector $\vec e\in\mathbb{R}^{d_e}$</td><td><strong>edge feature matrix</strong> $E\in\mathbb{R}^{\ell\times d_e}$</td><td><code>edge_attr</code>, shape <code>[ℓ, d_e]</code></td></tr>
</table></div>
<p>For example, three papers described by two numbers each, the year and the number of pages:</p>
<div class="formula">$$U=\begin{pmatrix}2019&12\\2021&8\\2020&30\end{pmatrix}\in\mathbb{R}^{3\times2}$$</div>
<p>Row $i$ of $U$ is everything we know about node $i$, and each column is one feature. This is why nodes need integer ids $0,\dots,n-1$: <span class="hl">the id is the row number</span>. Row $k$ of <code>edge_attr</code> belongs to column $k$ of <code>edge_index</code>, the list of links described below.</p>
<details class="think"><summary><span>The formal version: attribute functions, and dictionaries in Python</span></summary><div>
<p>The letter $E$ is used both for the set of edges and for the edge feature matrix, so look at the context.</p>
<p>An <strong>edge-attributed graph</strong> adds a set of attribute functions $\{f_1,\dots,f_{d_e}\}$ with $f_i:E\to S_i$. The set $S_i$ holds the possible values of attribute $i$ (distance, strength, similarity, frequency, correlation, relation type…). If every $S_i=\mathbb{R}$, each edge gets the vector $\vec e$ above. A single real attribute $w:E\to\mathbb{R}$ is a <strong>weight function</strong>. A <strong>node-attributed graph</strong> does the same with $f_i:V\to S_i$. (The notes write $f_i:E\to S_i$ for nodes too: a slip.)</p>
<p>A function fits naturally in a dictionary. The key is the node or the edge (a tuple, or a frozenset if the edge is undirected). The value maps attribute names to values, for example <code>(u,v)['f1'] = 4.75</code>. NetworkX stores attributes in this way (<a href="#tasks-tools">Tasks, PyG &amp; NetworkX</a>).</p>
</div></details>

<h2>One digraph, six representations</h2>
<p>All the formats below describe the <span class="hl">same digraph</span>, with nodes A–G (integer ids A=0 … G=6) and 12 arcs: $A\to B$, $A\to C$, $A\to F$, $B\to D$, $B\to E$, $B\to F$, $C\to D$, $D\to C$, $E\to G$, $F\to F$, $F\to B$, $G\to E$. Click a node or an arc and find it in every format.</p>
<div class="fig wide" id="gr-fig-repr"><div class="figtitle">The running digraph in every format</div>
  <div class="controls"><button class="btn ghost" type="button" id="gr-r-clear">clear selection</button><span class="mono">click a node (its out- and in-links) or an arc</span></div>
  <div class="row" style="align-items:stretch">
    <div class="stage" id="gr-r-g" style="flex:1 1 360px;max-width:460px"></div>
    <div style="flex:1 1 300px;display:flex;flex-direction:column;gap:10px;min-width:0">
      <div class="readout" id="gr-r-read" style="flex:1"></div>
    </div>
  </div>
  <div class="gr-panels">
    <div class="gr-panel"><h4>Adjacency matrix $A$<small>rows = source, cols = target</small></h4><div class="stage" id="gr-r-adj"></div></div>
    <div class="gr-panel"><h4>Adjacency list</h4><div id="gr-r-al"></div></div>
    <div class="gr-panel"><h4>Edge list<small>tuples e1 … e12</small></h4><div id="gr-r-el"></div></div>
    <div class="gr-panel gr-full"><h4>CSR<small><code>row</code> pointers + <code>col_ind</code></small></h4><div class="stage" id="gr-r-csr"></div></div>
    <div class="gr-panel gr-full"><h4>COO = PyG <code>edge_index</code><small>column order as in the notes</small></h4><div class="stage" id="gr-r-coo"></div></div>
    <div class="gr-panel gr-full"><h4>Incidence matrix $A_I$<small>$n\times\ell$, one column per edge</small></h4><div class="stage" id="gr-r-inc"></div></div>
  </div>
  <p class="cap">Peach = outgoing / the selected arc, green = incoming. Light shading shows what a lookup has to scan. Notice that the same arc sits at different positions in COO, CSR and the edge list: only CSR forces an order (grouped by source). The dashed red cell is the self-loop $F\to F$ in the incidence matrix, which should be $+1$ and $-1$ at once.</p>
</div>

<h3>Adjacency matrix: the whole table</h3>
<p class="prio core"><b>Core</b> With a sanity check: row sums are out-degrees, column sums are in-degrees (L1).</p>
<p>Take the $V\times V$ table and write 1 in the marked cells, 0 elsewhere: $A\in\mathbb{R}^{n\times n}$ with $A_{u,v}=1\Leftrightarrow (u,v)\in E$. Rows are sources, columns are targets.</p>
<ul>
<li>The sum of row $u$, $\sum_v A_{u,v}$, is its <strong>out-degree</strong>. The sum of column $v$, $\sum_u A_{u,v}$, is its <strong>in-degree</strong>. Both add up to $\ell=12$.</li>
<li>For an undirected graph $A=A^T$: an undirected edge is two opposite arcs. In a digraph only reciprocal pairs, such as $C\leftrightarrow D$, are symmetric.</li>
</ul>
<p><strong>The cost.</strong> With $K$ bytes per entry (here $K$ is not a degree), the matrix takes $n^2K$ bytes, but only $\ell$ entries are useful. Storing only the positions $(u,v)$ of the ones takes $2\ell K$ bytes. For the running example with $K=8$ (a C <code>double</code>):</p>
<div class="formula">$$n^2K = 7^2\cdot 8 = 392 \text{ bytes}\qquad\text{vs}\qquad 2\ell K = 2\cdot 12\cdot 8 = 192\text{ bytes}$$</div>
<p>Even on a tiny graph the list takes half the memory, and for sparse graphs the gap grows like $n$. (The notes write 196 instead of 192.)</p>

<h3>COO: the list of links (PyG’s format)</h3>
<p class="prio core"><b>Core</b> You need it to read other people’s PyG code (L1).</p>
<p>COO means <em>coordinate list</em>: for each 1 in the matrix, store its row, its column and, if needed, its value. Put the rows in one array and the columns in another, and you have PyG’s <code>edge_index</code>, an integer tensor of shape <code>[2, ℓ]</code>, with <strong>sources in the first row and targets in the second</strong>. The three arcs that leave A are:</p>
<div class="formula">$$\begin{matrix}\text{source}\\ \text{target}\end{matrix}\ \begin{bmatrix}0&0&0\\1&2&5\end{bmatrix}\qquad A\to B,\ \ A\to C,\ \ A\to F$$</div>
<p>The order of the columns does not matter: the notes list B’s targets as F, D, E, and D, E, F is just as valid. In an unweighted graph the values are all 1, so they are dropped; weights go in a separate tensor.</p>

<h3>CSR: the same list, without repeating the source</h3>
<p class="prio core"><b>Core</b> A longer worked example: follow it step by step (L1).</p>
<p>Sort the COO list by source. The first row becomes <code>0 0 0 1 1 1 2 3 …</code>, which repeats itself. It is enough to say <strong>where the block of each node starts</strong>. This is CSR, <em>compressed sparse row</em>:</p>
<ul>
<li><code>col_ind</code> $\in\mathbb{N}^{\ell}$, the targets, grouped by source: <code>[1, 2, 5, 3, 4, 5, 3, 2, 6, 1, 5, 4]</code>.</li>
<li><code>row</code> $\in\mathbb{N}^{n+1}$, the block starts: <code>[0, 3, 6, 7, 8, 9, 11, 12]</code>. Think of them as <strong>separators</strong> in the long list of targets.</li>
<li><code>val</code> $\in\mathbb{R}^{\ell}$, the weights or attributes, in the same order as <code>col_ind</code>.</li>
</ul>
<p><strong>How to read it.</strong> The out-neighbours of node $j$ are <code>col_ind[row[j] : row[j+1]]</code>. For B, $j=1$: the block goes from 3 to 6, so <code>col_ind[3:6]</code> = <code>[3, 4, 5]</code>, that is D, E, F. The source is never written: it is the position in <code>row</code>. The difference between two consecutive entries, here $6-3=3$, is the out-degree. Inside a block the order of the targets does not matter.</p>
<p>The final $\ell=12$ gives G’s block an end: <code>col_ind[11:12]</code> = <code>[4]</code>, that is E. The notes forget it, but standard CSR has $n+1$ entries.</p>

<h3>Adjacency list and edge list</h3>
<p class="prio know"><b>Know the idea</b> One is NetworkX’s format, the other the usual text file (L1).</p>
<ul>
<li>The <strong>adjacency list</strong> stores the neighbours of each node, as CSR does, but with <em>pointers</em> instead of positions in one long array: a list or hash map of nodes, each pointing to its own set or list of neighbours. Adding an edge is easy, because nothing else has to shift.</li>
<li>The <strong>edge list</strong> is “a graph is a set of links” taken literally: a list of tuples <code>(u, v, weight?)</code>. It is COO written one link at a time, and most datasets are distributed like this, as text files.</li>
</ul>

<h3>Incidence matrix</h3>
<p class="prio detail"><b>Detail</b> Rarely used for ordinary graphs. It becomes useful for hypergraphs and bipartite graphs (L1, L2).</p>
<p>$A_I\in\mathbb{R}^{n\times\ell}$ has one row per node and one <strong>column per edge</strong>. In a directed graph, the column of $(u,v)$ has $+1$ in row $u$, $-1$ in row $v$, and zeros elsewhere, so it sums to 0. In an undirected graph both endpoints get $+1$, so it sums to 2.</p>
<p>A directed <strong>self-loop</strong> breaks the rule: $(F,F)$ would need $+1$ and $-1$ in the same cell.</p>
<details class="think"><summary><span>What to do with self-loops, and what $A_I A_I^T$ is</span></summary><div>
<p>The notes write $1$ in cell $(F,e_{10})$ and flag it. In practice self-loops are forbidden or stored in a separate vector.</p>
<p>Now take the undirected matrix and compute $A_IA_I^T$. Entry $(u,v)$ counts the edges incident to both $u$ and $v$. Off the diagonal that is $A_{u,v}$; on the diagonal it is the degree. So $A_IA_I^T = D + A$, where $D$ is the diagonal matrix of the degrees. With the signed (directed) version you get $D - A$ of the underlying undirected graph: the <strong>graph Laplacian</strong>, which comes back in spectral methods and label spreading.</p>
</div></details>

<h3>Which one should you use?</h3>
<div class="tbl"><table>
<tr><th>Format</th><th>Memory</th><th>Is $(u,v)$ an edge?</th><th>Out-neighbours of $u$</th><th>In-neighbours of $v$</th><th>Where you meet it</th></tr>
<tr><td>Adjacency matrix</td><td>$n^2$</td><td>$O(1)$</td><td>$O(n)$ (scan a row)</td><td>$O(n)$ (scan a column)</td><td>small/dense graphs, maths, spectral methods</td></tr>
<tr><td>COO / edge list</td><td>$2\ell$</td><td>$O(\ell)$</td><td>$O(\ell)$</td><td>$O(\ell)$</td><td>PyG <code>edge_index</code>, dataset files</td></tr>
<tr><td>CSR</td><td>$n+1+\ell$</td><td>$O(d_u)$</td><td>$O(d_u)$</td><td>$O(\ell)$ (use CSC instead)</td><td>SciPy, sparse matrix products, neighbour sampling</td></tr>
<tr><td>Adjacency list</td><td>$\approx n+\ell$ (+pointers)</td><td>$O(d_u)$, $O(1)$ with hash sets</td><td>$O(d_u)$</td><td>$O(\ell)$ unless a pred-list is kept</td><td>NetworkX (dict of dicts), graph algorithms</td></tr>
<tr><td>Incidence matrix</td><td>$n\ell$</td><td>$O(\ell)$</td><td>$O(\ell)$</td><td>$O(\ell)$</td><td>hypergraphs, Laplacians, flows</td></tr>
</table></div>
<div class="idea box"><div class="lbl">Big idea</div><p>The adjacency matrix is how we <em>write</em> graph algorithms on paper. COO and CSR are how libraries <em>run</em> them. When a GNN formula multiplies the adjacency matrix by a feature matrix $H$, PyG does not build the matrix. It walks through <code>edge_index</code> and adds the row of each source to the row of its target. In the running example the arcs into B are $A\to B$ and $F\to B$, so B receives $H_A+H_F$. The 5 zeros in its column are never touched. Same result, $O(\ell)$ work instead of $O(n^2)$.</p></div>
<details class="think"><summary><span>The code: build the formats and check every array above</span></summary><div>
<pre><code>import torch
from scipy.sparse import coo_matrix

src = [0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 5, 6]          # A A A B B B C D E F F G
dst = [1, 2, 5, 3, 4, 5, 3, 2, 6, 1, 5, 4]
edge_index = torch.tensor([src, dst], dtype=torch.long)   # COO, shape [2, 12]

A = coo_matrix(([1] * 12, (src, dst)), shape=(7, 7))
print(A.toarray().sum(axis=1))   # out-degrees [3 3 1 1 1 2 1]
print(A.toarray().sum(axis=0))   # in-degrees  [0 2 2 2 2 3 1]
csr = A.tocsr()
print(csr.indptr)                # [ 0  3  6  7  8  9 11 12]   ← "row" with the sentinel
print(csr.indices)               # [1 2 5 3 4 5 3 2 6 1 5 4]   ← "col_ind"</code></pre>
<p>One detail about direction. With sources on the rows, “add each source into its target” is the product $A^TH$. For undirected graphs $A^T=A$, so there is no difference.</p>
</div></details>
<details class="think"><summary><span>Cora has 2708 nodes and its <code>edge_index</code> has 10556 columns. How many bytes for <code>edge_index</code> (int64) versus a dense float32 adjacency matrix?</span></summary><div>
<p><code>edge_index</code>: $2\cdot 10556\cdot 8 = 168{,}896$ bytes, about 0.17 MB. Dense: $2708^2\cdot 4 \approx 29.3$ MB, about 170 times more, and 99.86% of it zeros (density $10556/(2708\cdot 2707)\approx 0.0014$).</p>
</div></details>

<h2>Reciprocity: do links come back?</h2>
<p class="prio know"><b>Know the idea</b> Two definitions. The second is the subtle one (L1).</p>
<p>In a digraph, pick a link $(u,v)$ at random. How likely is it that the opposite link $(v,u)$ exists too?</p>
<div class="formula">$$\operatorname{rec}(G)=\frac{\ell_{\leftrightarrow}}{\ell},\qquad \ell_{\leftrightarrow}=\text{number of links whose reciprocal is also in } E$$</div>
<p>A second definition counts <strong>pairs</strong> instead of links: among the pairs that are connected at all, how many are connected both ways? That is $\dfrac{\ell_\leftrightarrow/2}{\#\text{connected pairs}}$.</p>
<p>The two numbers differ, so say which one you use. On the running example they are about $0.55$ and $0.375$.</p>
<details class="think"><summary><span>Compute both on the running example</span></summary><div>
<p>The notes point out $C\leftrightarrow D$, but $B\leftrightarrow F$ and $E\leftrightarrow G$ are reciprocal too, so $\ell_\leftrightarrow=6$. The self-loop $F\to F$ is its own reverse, and the usual convention leaves self-loops out of both counts. The first definition gives $6/11\approx0.55$ (or $6/12=0.5$ if you count the self-loop in $\ell$ only). For the second, 8 pairs are connected and 3 of them both ways: $3/8=0.375$.</p>
</div></details>

<h2>New graphs from old: the complement</h2>
<p class="prio core"><b>Core</b> The complement: negative examples come from it. Union, intersection and difference are a detail (L1).</p>
<p>The <strong>complement</strong> of $G$ contains all the possible links that are <em>not</em> in $G$: pairs that are not linked now, but might be one day. </p>
<p><strong>Why ML needs it.</strong> A model that predicts links must learn to answer “yes” and “no”. The links of $G$ are the examples with answer “yes”, called <strong>positives</strong>. If you gave it only those, a model that always says “yes” would be right every time and would have learned nothing. The examples with answer “no”, called <strong>negatives</strong>, are sampled from the complement. We sample only a few, because in a sparse graph the complement is enormous.</p>
<div class="formula">$$\{(u,v)\in V^2\mid (u,v)\notin E\}\ \ \text{(directed)}\qquad \{\{u,v\}\mid u,v\in V,\ \{u,v\}\notin E\}\ \ \text{(undirected)}$$</div>
<p><strong>Union</strong> $G\cup G'$, <strong>intersection</strong> $G\cap G'$ and <strong>difference</strong> $G-G'$ do the same set operation on the links: $E(G)\cup E(G')$, $E(G)\cap E(G')$, $E(G)-E(G')$.</p>
<div class="fig" id="gr-fig-sets"><div class="figtitle">Set-operations playground (the notes’ example)</div>
  <div class="controls" id="gr-s-btns">
    <button class="btn ghost" type="button" data-op="comp">complement of $G$</button>
    <button class="btn ghost on" type="button" data-op="union">$G\cup G'$</button>
    <button class="btn ghost" type="button" data-op="inter">$G\cap G'$</button>
    <button class="btn ghost" type="button" data-op="diff">$G-G'$</button>
    <button class="btn ghost" type="button" data-op="rdiff">$G'-G$</button>
  </div>
  <div class="row"><div class="stage" id="gr-s-g1"></div><div class="stage" id="gr-s-g2"></div><div class="stage" id="gr-s-res"></div></div>
  <div class="readout" id="gr-s-read"></div>
  <p class="cap">Left $G$, middle $G'$, right the result. Edge colours in the result: blue from $G$ only, green from $G'$ only, peach from both (or, for the complement, the new links).</p>
</div>
<div class="warn box"><div class="lbl">Watch out: complement is not reverse</div><p>The notes label the complement “≈ reverse graph”. In standard usage the <em>reverse</em> (or transpose) graph flips every arc, $A\mapsto A^T$, which is a different object.</p></div>

<h2>Line graphs: when edges become nodes</h2>
<p class="prio know"><b>Know the idea</b> An interesting graph operation, but not used much afterwards (L1).</p>
<p>In the <strong>line graph</strong> $L(G)$ every edge of $G$ becomes a node, $V(L(G))=E(G)$, and two of these nodes are linked when the edges touch. It lets you study relations <em>between relationships</em>: higher-order interactions, overlapping communities (cluster the edges, not the nodes), graph similarity.</p>
<div class="tbl"><table>
<tr><th>$G$ is…</th><th>Link in $L(G)$ when…</th><th>A node of $G$ creates…</th></tr>
<tr><td><strong>undirected</strong></td><td>$e\cap f\neq\emptyset$: the two edges share an endpoint</td><td>$\binom{d}{2}$ edges, if its degree is $d$</td></tr>
<tr><td><strong>directed</strong></td><td>from $(u,v)$ to $(w,z)$ when $v=w$: you can walk $u\to v\to z$</td><td>$d^-d^+$ arcs, with in-degree $d^-$ and out-degree $d^+$</td></tr>
</table></div>
<div class="fig" id="gr-fig-line"><div class="figtitle">Line-graph builder</div>
  <div class="controls">
    <button class="btn ghost on" type="button" id="gr-l-und">undirected $G$ (5 nodes)</button>
    <button class="btn ghost" type="button" id="gr-l-dir">directed example (6 nodes)</button>
    <button class="btn ghost" type="button" id="gr-l-reset">reset edges</button>
  </div>
  <div class="row"><div class="stage" id="gr-l-g"></div><div class="stage" id="gr-l-lg"></div></div>
  <div class="readout" id="gr-l-read"></div>
  <p class="cap">Left: $G$. Click one node, then another, to add or remove that edge (for digraphs: first click = source). Right: $L(G)$, recomputed live; node “13” is the edge $v_1v_3$, node “16” the arc $(1,6)$. Click a node of $L(G)$ to see which edge of $G$ it is and which edges it touches.</p>
</div>
<details class="think"><summary><span>Missing edges in the notes’ drawings</span></summary><div><ul>
<li><strong>Complement of $G$.</strong> The drawing shows $v_1v_4$, $v_4v_5$ and $v_2v_3$. On 5 nodes there are 10 possible pairs and $G$ uses 5, so the complement has 5 links: add $v_1v_5$ and $v_2v_5$.</li>
<li><strong>Undirected line graph.</strong> The link between $v_3v_4$ and $v_3v_5$ is missing (both contain $v_3$).</li>
<li><strong>Directed line graph.</strong> Three arcs are missing: $(5,1)\to(1,2)$, $(5,1)\to(1,3)$ and $(4,5)\to(5,1)$.</li>
</ul><p>The two interactive figures compute the complete versions.</p></div></details>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“A graph is a set of links, or a selection of cells in the table $V\times V$. The table is the adjacency matrix: row sums are out-degrees, column sums are in-degrees. Real graphs are sparse, so we store only the links. COO keeps two rows, sources and targets: this is PyG’s <code>edge_index</code>. CSR groups the targets by source and stores where each block starts, so reading out-neighbours is fast. Next to the links we keep a node feature matrix and an edge feature matrix, with one row per object. Finally, the complement contains the pairs that are not linked, and we sample negative examples from it.”</p></div>
`,
  init(root) {
    const { el, la, color, fmt } = MLG;
    const $ = (s) => root.querySelector(s);
    const tok = color.token;

    // ---------- 4-node V×V example ----------
    (function () {
      const nodes = [{ id: 1, label: 'v1', x: 50, y: 50 }, { id: 2, label: 'v2', x: 50, y: 190 }, { id: 3, label: 'v3', x: 210, y: 50 }, { id: 4, label: 'v4', x: 210, y: 190 }];
      const E = [[1, 2], [2, 2], [2, 3], [2, 4], [3, 1], [3, 2], [3, 4], [4, 1]];
      MLG.graph($('#gr-vv-g'), { nodes, edges: E.map(([s, t]) => ({ s, t })), directed: true }, { width: 260, height: 240, r: 16 });
      const has = new Set(E.map(e => e.join('-')));
      let h = '<table class="mat"><tr><th></th>' + [1, 2, 3, 4].map(j => `<th>v${j}</th>`).join('') + '</tr>';
      [1, 2, 3, 4].forEach(i => { h += `<tr><th>v${i}</th>` + [1, 2, 3, 4].map(j => `<td class="${has.has(i + '-' + j) ? 'on' : ''}" style="min-width:38px">v${i}v${j}</td>`).join('') + '</tr>'; });
      $('#gr-vv-t').innerHTML = h + '</table>';
    })();

    // ---------- density & memory calculator ----------
    (function () {
      const nS = $('#gr-d-n'), dS = $('#gr-d-deg'), nO = $('#gr-d-no'), dO = $('#gr-d-dego'), dir = $('#gr-d-dir'), kS = $('#gr-d-k'), pre = $('#gr-d-pre');
      const st = { n: 7, ell: 12 };
      const presets = { ex: { n: 7, ell: 12, d: true }, cora: { n: 2708, ell: 10556, d: true }, soc: { n: 1e6, ell: 7.5e7, d: false }, full: { n: 50, ell: 50 * 49, d: true } };
      const bytes = (b) => { const u = ['B', 'kB', 'MB', 'GB', 'TB', 'PB']; let i = 0; while (b >= 1000 && i < u.length - 1) { b /= 1000; i++; } return (i ? b.toFixed(b < 10 ? 2 : b < 100 ? 1 : 0) : Math.round(b)) + ' ' + u[i]; };
      const big = (x) => x >= 1e6 ? x.toExponential(2).replace('e+', '·10^') : Math.round(x).toLocaleString('en-US');
      function maxL(n, d) { return d ? n * (n - 1) : n * (n - 1) / 2; }
      function sync() { nS.value = Math.log10(st.n); dS.max = Math.log10(Math.max(1.01, (dir.checked ? 1 : 0.5) * (st.n - 1))); dS.value = Math.log10(Math.max(0.1, st.ell / st.n)); }
      function draw() {
        const n = st.n, d = dir.checked, K = +kS.value;
        st.ell = Math.min(st.ell, maxL(n, d));
        const ell = st.ell, dens = ell / maxL(n, d);
        nO.textContent = big(n); dO.textContent = (ell / n).toFixed(ell / n < 10 ? 2 : 0);
        const arcs = d ? ell : 2 * ell; // stored directions (PyG stores undirected edges twice)
        const mem = [['dense A', '(n²·K)', n * n * K], ['COO / edge_index', '(2·arcs·K)', 2 * arcs * K], ['CSR', '((n+1+arcs)·K)', (n + 1 + arcs) * K]];
        // bars on a log scale
        const W = 380, H = 150, lo = 0, hi = 16; const sx = v => 150 + (Math.log10(Math.max(1, v)) - lo) / (hi - lo) * (W - 160);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W });
        [0, 3, 6, 9, 12, 15].forEach(p => { el('line', { class: 'p-grid', x1: sx(10 ** p), x2: sx(10 ** p), y1: 8, y2: H - 22 }, svg); el('text', { class: 'p-tick', x: sx(10 ** p), y: H - 8, 'text-anchor': 'middle', text: ['1 B', '1 kB', '1 MB', '1 GB', '1 TB', '1 PB'][p / 3] }, svg); });
        mem.forEach(([lab, sub, v], i) => {
          const y = 14 + i * 40; const r = el('rect', { x: 150, y, width: Math.max(2, sx(v) - 150), height: 22, rx: 4 }, svg);
          r.style.fill = i === 0 ? tok('--mark') : tok('--node');
          el('text', { class: 'p-tick', x: 146, y: y + 9, 'text-anchor': 'end', text: lab }, svg);
          el('text', { class: 'p-tick', x: 146, y: y + 20, 'text-anchor': 'end', text: sub }, svg);
          el('text', { class: 'p-label', x: Math.min(W - 4, sx(v) + 5), y: y + 15, 'text-anchor': sx(v) > W - 60 ? 'end' : 'start', text: bytes(v) }, svg).style.fill = sx(v) > W - 60 ? '#fff' : '';
        });
        const bars = $('#gr-d-bars'); bars.innerHTML = ''; bars.appendChild(svg);
        // grid of possible links
        const grid = $('#gr-d-grid'); grid.innerHTML = '';
        if (n <= 14) {
          const nn = Math.round(n), c = Math.floor(150 / nn); const g = el('svg', { viewBox: `0 0 ${nn * c + 2} ${nn * c + 2}`, width: nn * c + 2, class: 'gr-grid' });
          // fill `ell` cells in reading order for illustration (the real edges for the running example)
          const exE = new Set(['0-1', '0-2', '0-5', '1-3', '1-4', '1-5', '2-3', '3-2', '4-6', '5-5', '5-1', '6-4']);
          const isEx = pre.value === 'ex' && nn === 7 && d && ell === 12;
          let filled = 0;
          for (let i = 0; i < nn; i++) for (let j = 0; j < nn; j++) {
            const allowed = i !== j && (d || j > i);
            let on = false;
            if (isEx) on = exE.has(i + '-' + j) && allowed; else if (allowed && filled < Math.round(ell)) { on = true; filled++; }
            const r = el('rect', { x: 1 + j * c, y: 1 + i * c, width: c, height: c }, g);
            r.style.fill = i === j ? tok('--mark-soft') : !allowed ? tok('--surface') : on ? tok('--node') : tok('--node-soft');
            if (isEx && i === j && exE.has(i + '-' + j)) r.style.fill = tok('--mark');
          }
          grid.appendChild(g);
        } else grid.innerHTML = '<p class="cap" style="max-width:150px">grid hidden for n &gt; 14</p>';
        $('#gr-d-read').textContent =
          `n = ${big(n)}   ℓ = ${big(ell)}${d ? '' : ' undirected edges (stored as ' + big(2 * ell) + ' arcs)'}\n` +
          `possible links = ${big(maxL(n, d))}   density = ${dens < 1e-3 ? dens.toExponential(2) : dens.toFixed(4)}   ${ell / n <= 50 ? '→ sparse regime (ℓ ≈ c·n)' : dens > 0.3 ? '→ dense' : ''}\n` +
          `dense A: ${bytes(n * n * K)}   COO: ${bytes(2 * arcs * K)}   CSR: ${bytes((n + 1 + arcs) * K)}   dense / COO = ${(n * n / (2 * arcs)).toFixed(1)}×` +
          (pre.value === 'ex' && n === 7 && ell === 12 ? '\n(the self-loop F→F is one of the 12 arcs; strictly it lives on the diagonal, outside n(n−1))' : '');
      }
      function load() { const p = presets[pre.value]; st.n = p.n; st.ell = p.ell; dir.checked = p.d; sync(); draw(); }
      nS.addEventListener('input', () => { const r = st.ell / st.n; st.n = Math.max(2, Math.round(10 ** +nS.value)); st.ell = Math.round(r * st.n); sync(); draw(); });
      dS.addEventListener('input', () => { st.ell = Math.max(1, Math.round(10 ** +dS.value * st.n)); draw(); });
      dir.addEventListener('change', () => { sync(); draw(); }); kS.addEventListener('change', draw); pre.addEventListener('change', load);
      load();
    })();

    // ---------- set operations ----------
    (function () {
      const P = { 1: [45, 45], 3: [185, 45], 2: [45, 165], 4: [185, 165], 5: [285, 105] };
      const G1 = ['1-3', '1-2', '3-4', '2-4', '3-5'], G2 = ['1-3', '2-3'];
      const key = (a, b) => (a < b ? a + '-' + b : b + '-' + a);
      const all = []; for (let i = 1; i <= 5; i++) for (let j = i + 1; j <= 5; j++) all.push(i + '-' + j);
      const mk = (ids, edges, styleFn) => ({ nodes: ids.map(i => ({ id: i, label: 'v' + i, x: P[i][0], y: P[i][1] })), edges: edges.map(k => { const [s, t] = k.split('-').map(Number); return { s, t, k }; }) });
      function show(container, ids, edges, colorOf) {
        container.innerHTML = '';
        const api = MLG.graph(container, mk(ids, edges), { width: 330, height: 210, r: 15, drag: false });
        api.svg.style.width = '220px';
        if (colorOf) api.edgeStyle(e => ({ color: colorOf(e.k), width: 3 }));
        return api;
      }
      const t1 = el('div', { class: 'mono', text: 'G' }), t2 = el('div', { class: 'mono', text: "G'" });
      show($('#gr-s-g1'), [1, 2, 3, 4, 5], G1); $('#gr-s-g1').prepend(t1);
      show($('#gr-s-g2'), [1, 2, 3], G2); $('#gr-s-g2').prepend(t2);
      const s1 = new Set(G1), s2 = new Set(G2);
      const ops = {
        comp: { name: 'complement of G', E: all.filter(k => !s1.has(k)) },
        union: { name: "G ∪ G'", E: [...new Set([...G1, ...G2])] },
        inter: { name: "G ∩ G'", E: G1.filter(k => s2.has(k)) },
        diff: { name: "G − G'", E: G1.filter(k => !s2.has(k)) },
        rdiff: { name: "G' − G", E: G2.filter(k => !s1.has(k)) }
      };
      function run(op) {
        root.querySelectorAll('#gr-s-btns .btn').forEach(b => b.classList.toggle('on', b.dataset.op === op));
        const o = ops[op]; const box = $('#gr-s-res');
        const col = k => op === 'comp' ? tok('--mark') : s1.has(k) && s2.has(k) ? tok('--mark') : s1.has(k) ? tok('--node') : tok('--c3');
        show(box, [1, 2, 3, 4, 5], o.E, col); box.prepend(el('div', { class: 'mono', text: o.name }));
        const lst = o.E.map(k => 'v' + k.replace('-', 'v')).join(', ');
        $('#gr-s-read').textContent = `${o.name}: ${o.E.length} edge${o.E.length === 1 ? '' : 's'}  { ${lst || '∅'} }` +
          (op === 'comp' ? '\n10 possible pairs on 5 nodes − 5 edges of G = 5. The notes draw only v1v4, v4v5, v2v3.' : '');
      }
      root.querySelectorAll('#gr-s-btns .btn').forEach(b => b.addEventListener('click', () => run(b.dataset.op)));
      run('union');
    })();

    // ---------- line-graph builder ----------
    (function () {
      const ex = {
        und: { directed: false, nodes: [[1, 50, 50], [3, 190, 50], [2, 50, 180], [4, 190, 180], [5, 290, 115]], edges: [[1, 3], [1, 2], [3, 4], [2, 4], [3, 5]], pre: 'v',
          drawn: ['12|13', '12|24', '13|34', '24|34', '13|35'] },
        dir: { directed: true, nodes: [[6, 55, 50], [1, 165, 115], [2, 260, 40], [3, 300, 175], [5, 70, 205], [4, 200, 235]], edges: [[1, 2], [2, 3], [1, 3], [1, 6], [6, 1], [5, 1], [5, 6], [4, 5]], pre: '',
          drawn: ['16>61', '61>16', '61>12', '61>13', '12>23', '51>16', '56>61', '45>56'] }
      };
      let mode = 'und', st, sel = null, pick = null;
      function reset() { const e = ex[mode]; st = { nodes: e.nodes.map(([id, x, y]) => ({ id, x, y, label: e.pre + id })), edges: e.edges.map(x => x.slice()) }; sel = null; pick = null; draw(); }
      const ek = (e) => '' + e[0] + e[1];
      function lineGraph() {
        const d = ex[mode].directed, V = st.edges, L = [];
        for (let i = 0; i < V.length; i++) for (let j = 0; j < V.length; j++) {
          if (i === j) continue; const a = V[i], b = V[j];
          if (d) { if (a[1] === b[0]) L.push([i, j]); }
          else if (i < j && (a[0] === b[0] || a[0] === b[1] || a[1] === b[0] || a[1] === b[1])) L.push([i, j]);
        }
        return L;
      }
      function draw() {
        const d = ex[mode].directed;
        const gBox = $('#gr-l-g'); gBox.innerHTML = '';
        const keyOf = (e) => d ? ek(e) : ek(e.slice().sort((x, y) => x - y));
        const g = MLG.graph(gBox, { nodes: st.nodes, edges: st.edges.map(([s, t]) => ({ s, t })), directed: d }, { width: 340, height: 260, r: 16 });
        g.svg.style.width = '330px';
        g.onClick((id) => {
          st.nodes = g.nodes.map(n => ({ ...n }));
          if (sel == null) sel = id; else if (sel === id) sel = null;
          else {
            const i = st.edges.findIndex(([s, t]) => (s === sel && t === id) || (!d && s === id && t === sel));
            if (i >= 0) st.edges.splice(i, 1); else st.edges.push([sel, id]);
            sel = null; pick = null;
          }
          draw();
        });
        const L = lineGraph();
        const n = st.edges.length;
        const lgBox = $('#gr-l-lg'); lgBox.innerHTML = '';
        if (!n) { lgBox.innerHTML = '<p class="cap">no edges, empty line graph</p>'; }
        let lg = null;
        if (n) {
          const pos = MLG.layout.force(n, L, { w: 330, h: 260, seed: 5, pad: 26 });
          lg = MLG.graph(lgBox, { nodes: st.edges.map((e, i) => ({ id: i, label: ek(d ? e : e.slice().sort((x, y) => x - y)), x: pos[i].x, y: pos[i].y })), edges: L.map(([a, b]) => ({ s: a, t: b })), directed: d }, { width: 330, height: 260, r: 16 });
          lg.svg.style.width = '330px';
          lg.onClick((id) => { pick = pick === id ? null : id; style(); });
        }
        function style() {
          g.nodeStyle(nd => ({ ring: nd.id === sel }));
          if (pick == null) { g.edgeStyle(() => ({})); lg && lg.nodeStyle(() => ({})) && lg.edgeStyle(() => ({})); return; }
          const nb = new Set(L.filter(([a, b]) => a === pick || b === pick).map(([a, b]) => (a === pick ? b : a)));
          g.edgeStyle((e, i) => (i === pick ? { hot: true } : nb.has(i) ? { color: tok('--ok'), width: 3 } : { dim: true }));
          lg.nodeStyle(nd => ({ ring: nd.id === pick, fill: nb.has(nd.id) ? tok('--ok') : nd.id === pick ? tok('--mark') : '' }));
          lg.edgeStyle(e => ((e.s === pick || e.t === pick) ? { hot: true } : { dim: true }));
        }
        style();
        // readout
        const deg = {}; st.nodes.forEach(nd => { deg[nd.id] = { i: 0, o: 0, u: 0 }; });
        st.edges.forEach(([s, t]) => { deg[s].o++; deg[t].i++; deg[s].u++; deg[t].u++; });
        const formula = d ? st.nodes.map(nd => deg[nd.id].i * deg[nd.id].o).reduce((a, b) => a + b, 0) : st.nodes.map(nd => deg[nd.id].u * (deg[nd.id].u - 1) / 2).reduce((a, b) => a + b, 0);
        const lab = (i) => { const e = st.edges[i]; return d ? `(${e[0]},${e[1]})` : (ex[mode].pre + Math.min(...e) + ex[mode].pre + Math.max(...e)); };
        const lk = ([a, b]) => d ? ek(st.edges[a]) + '>' + ek(st.edges[b]) : [ek(st.edges[a].slice().sort()), ek(st.edges[b].slice().sort())].sort().join('|');
        const drawn = new Set(ex[mode].drawn);
        const missing = L.filter(p => !drawn.has(lk(p)));
        const same = JSON.stringify(st.edges.map(e => d ? ek(e) : ek(e.slice().sort())).sort()) === JSON.stringify(ex[mode].edges.map(e => d ? ek(e) : ek(e.slice().sort())).sort());
        let txt = `G: ${st.nodes.length} nodes, ${n} ${d ? 'arcs' : 'edges'}   →   L(G): ${n} nodes, ${L.length} ${d ? 'arcs' : 'edges'}\n` +
          (d ? `check: Σ_v indeg(v)·outdeg(v) = ${formula}` : `check: Σ_v C(deg(v), 2) = ${formula}`);
        if (same && missing.length) txt += `\nin L(G) but not in the notes' drawing: ${missing.map(([a, b]) => lab(a) + (d ? ' → ' : ' – ') + lab(b)).join(',  ')}`;
        if (pick != null) txt += `\nselected ${lab(pick)}: ${d ? 'can be followed by / follows' : 'shares an endpoint with'} ${L.filter(([a, b]) => a === pick || b === pick).map(([a, b]) => lab(a === pick ? b : a)).join(', ') || 'nothing'}`;
        if (sel != null) txt += `\nnode ${ex[mode].pre}${sel} selected: click another node to toggle the ${d ? 'arc from it' : 'edge'}`;
        $('#gr-l-read').textContent = txt;
        if (lg) lg.onClick(() => { const r = $('#gr-l-read'); const lines = r.textContent.split('\n').filter(l => !l.startsWith('selected')); if (pick != null) lines.push(`selected ${lab(pick)}: ${d ? 'can be followed by / follows' : 'shares an endpoint with'} ${L.filter(([a, b]) => a === pick || b === pick).map(([a, b]) => lab(a === pick ? b : a)).join(', ') || 'nothing'}`); r.textContent = lines.join('\n'); });
      }
      $('#gr-l-und').addEventListener('click', () => { mode = 'und'; $('#gr-l-und').classList.add('on'); $('#gr-l-dir').classList.remove('on'); reset(); });
      $('#gr-l-dir').addEventListener('click', () => { mode = 'dir'; $('#gr-l-dir').classList.add('on'); $('#gr-l-und').classList.remove('on'); reset(); });
      $('#gr-l-reset').addEventListener('click', reset);
      reset();
    })();

    // ---------- the centerpiece: one digraph, six representations ----------
    (function () {
      const ids = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
      const pos = [[150, 45], [330, 45], [55, 150], [125, 262], [425, 135], [235, 150], [425, 255]];
      const EL = [[0, 1], [0, 2], [0, 5], [1, 3], [1, 4], [1, 5], [2, 3], [3, 2], [4, 6], [5, 5], [5, 1], [6, 4]]; // e1..e12 (edge list / incidence order)
      const COO = [[0, 1], [0, 2], [0, 5], [1, 5], [1, 3], [1, 4], [2, 3], [3, 2], [4, 6], [5, 5], [5, 1], [6, 4]]; // notes' COO column order
      const CSR = EL.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const rowPtr = [0]; for (let u = 0; u < 7; u++) rowPtr.push(rowPtr[u] + CSR.filter(e => e[0] === u).length);
      const ADJL = [[1, 2, 5], [3, 4, 5], [3], [2], [6], [5, 1], [4]]; // notes' order (F → {F, B})
      const n = 7, A = la.zeros(n); EL.forEach(([s, t]) => { A[s][t] = 1; });
      const outd = A.map(r => r.reduce((a, b) => a + b, 0)), ind = A[0].map((_, j) => A.reduce((s, r) => s + r[j], 0));
      const same = (e, s, t) => e[0] === s && e[1] === t;
      let sel = null; // {node:u} | {edge:[s,t]}

      // graph
      const gBox = $('#gr-r-g');
      const data = { nodes: ids.map((id, i) => ({ id: i, label: id, x: pos[i][0], y: pos[i][1] })), edges: EL.map(([s, t]) => ({ s, t, bend: s === 1 && t === 3 ? -150 : 0 })), directed: true };
      const g = MLG.graph(gBox, data, { width: 470, height: 300, r: 16, drag: false });
      const paths = Array.from(g.svg.querySelectorAll('path.g-edge'));
      paths.forEach((p, i) => {
        const hit = el('path', { d: p.getAttribute('d') }); hit.style.stroke = 'transparent'; hit.style.strokeWidth = 14; hit.style.fill = 'none'; hit.style.cursor = 'pointer';
        hit.addEventListener('click', () => { const [s, t] = EL[i]; sel = sel && sel.edge && same(sel.edge, s, t) ? null : { edge: [s, t] }; render(); });
        el('title', { text: `${ids[EL[i][0]]} → ${ids[EL[i][1]]}` }, hit);
        p.parentNode.appendChild(hit);
      });
      g.onClick((id) => { sel = sel && sel.node === id ? null : { node: id }; render(); });
      $('#gr-r-clear').addEventListener('click', () => { sel = null; render(); });

      // class for an arc (s,t) given the selection: 'o' outgoing/selected, 'i' incoming, '' none
      function arcCls(s, t) {
        if (!sel) return '';
        if (sel.edge) return same(sel.edge, s, t) ? 'o' : '';
        if (s === sel.node) return 'o';
        if (t === sel.node) return 'i';
        return '';
      }
      const C = (c) => (c ? ' gr-' + c : '');

      function render() {
        // graph styling
        g.edgeStyle(e => { const c = arcCls(e.s, e.t); return c === 'o' ? { hot: true } : c === 'i' ? { color: tok('--ok'), width: 3.2 } : sel ? { dim: true } : {}; });
        g.nodeStyle(nd => ({ ring: sel && (sel.node === nd.id || (sel.edge && (sel.edge[0] === nd.id || sel.edge[1] === nd.id))) }));

        // adjacency matrix + sums
        const u = sel && sel.node != null ? sel.node : null;
        let h = '<table class="mat"><tr><th></th>' + ids.map((c, j) => `<th class="${u === j ? 'gr-hd' : ''}">${c}</th>`).join('') + '<th>out</th></tr>';
        A.forEach((r, i) => {
          h += `<tr><th class="${u === i ? 'gr-hd' : ''}">${ids[i]}</th>` + r.map((x, j) => {
            let c = x ? 'on' : ''; const ac = x ? arcCls(i, j) : '';
            if (ac) c += C(ac);
            else if (u === i) c += ' gr-scan-o'; else if (u === j) c += ' gr-scan-i';
            return `<td class="${c}">${x}</td>`;
          }).join('') + `<td class="gr-sum${u === i ? ' gr-o' : ''}">${outd[i]}</td></tr>`;
        });
        h += '<tr><th>in</th>' + ind.map((x, j) => `<td class="gr-sum${u === j ? ' gr-i' : ''}">${x}</td>`).join('') + '<td class="gr-sum">12</td></tr></table>';
        $('#gr-r-adj').innerHTML = h;

        // incidence matrix
        h = '<table class="mat"><tr><th></th>' + EL.map((e, k) => `<th class="${sel && sel.edge && same(sel.edge, e[0], e[1]) ? 'gr-hd' : ''}">e${k + 1}</th>`).join('') + '</tr>';
        ids.forEach((nm, i) => {
          h += `<tr><th class="${u === i ? 'gr-hd' : ''}">${nm}</th>` + EL.map(([s, t], k) => {
            let v = 0; if (s === i) v = 1; else if (t === i) v = -1;
            const loop = s === t && s === i;
            let c = v === 1 ? 'on' : v === -1 ? 'gr-neg' : '';
            const ac = arcCls(s, t);
            if (u != null) { if (u === i) c += ac && v ? C(ac) : ' gr-scan-o'; }
            else if (ac) c += v ? C(ac) : ' gr-scan-o';
            if (loop) c += ' gr-loop';
            return `<td class="${c}" ${loop ? 'title="self-loop: should be +1 and −1 at once"' : ''}>${v === 0 ? 0 : v === 1 ? 1 : '−1'}</td>`;
          }).join('') + '</tr>';
        });
        $('#gr-r-inc').innerHTML = h + '</table>';

        // COO
        h = '<table class="mat"><tr><th>k</th>' + COO.map((_, k) => `<th>${k}</th>`).join('') + '</tr>';
        h += '<tr><th>row</th>' + COO.map(([s, t]) => { const c = arcCls(s, t); return `<td class="${c ? 'on' + C(c) : u != null ? 'gr-scan-o' : ''}">${s}</td>`; }).join('') + '</tr>';
        h += '<tr><th>col</th>' + COO.map(([s, t]) => { const c = arcCls(s, t); return `<td class="${c ? 'on' + C(c) : u != null ? 'gr-scan-o' : ''}">${t}</td>`; }).join('') + '</tr>';
        h += '<tr><th></th>' + COO.map(([s, t]) => `<td class="gr-dim">${ids[s]}${ids[t]}</td>`).join('') + '</tr></table>';
        $('#gr-r-coo').innerHTML = h;

        // CSR
        h = '<table class="mat"><tr><th>j</th>' + rowPtr.map((_, j) => `<th>${j < 7 ? ids[j] + '=' + j : 'end'}</th>`).join('') + '</tr><tr><th>row</th>' +
          rowPtr.map((p, j) => { const on = u != null && (j === u || j === u + 1); const eon = sel && sel.edge && (j === sel.edge[0] || j === sel.edge[0] + 1); return `<td class="${on ? 'on gr-o' : eon ? 'gr-scan-o' : ''}">${p}</td>`; }).join('') + '</tr></table>';
        h += '<table class="mat" style="margin-top:6px"><tr><th>k</th>' + CSR.map((_, k) => `<th>${k}</th>`).join('') + '</tr><tr><th>col_ind</th>' +
          CSR.map(([s, t]) => {
            const c = arcCls(s, t);
            let cls = c ? 'on' + C(c) : '';
            if (u != null && c === 'i') cls = 'on gr-i';
            if (!c && u != null) cls = 'gr-scan-i';
            if (u != null && c === 'o') cls = 'on gr-o';
            if (sel && sel.edge && !c && s === sel.edge[0]) cls = 'gr-scan-o';
            return `<td class="${cls}">${t}</td>`;
          }).join('') + '</tr><tr><th></th>' + CSR.map(([, t]) => `<td class="gr-dim">${ids[t]}</td>`).join('') + '</tr></table>';
        $('#gr-r-csr').innerHTML = h;

        // adjacency list
        h = '<div class="gr-list">' + ADJL.map((nb, i) => `<div class="${u === i ? 'gr-scan-o' : ''}">${ids[i]} → { ${nb.map(t => { const c = arcCls(i, t); return `<span class="${c ? 'gr-' + c : ''}">${ids[t]}</span>`; }).join(', ')} }</div>`).join('') + '</div>';
        $('#gr-r-al').innerHTML = h;
        // edge list
        h = '<div class="gr-list">[' + EL.map(([s, t], k) => { const c = arcCls(s, t); return `<span class="${c ? 'gr-' + c : ''}" title="e${k + 1}">(${ids[s]},${ids[t]})</span>`; }).join(', ') + ']</div>';
        $('#gr-r-el').innerHTML = h;

        // readout
        let txt;
        if (!sel) txt = 'Nothing selected.\n\nClick a node to see its out-links (peach) and in-links (green) in every format, with what each lookup costs.\nClick an arc to find it in every format.\n\nn = 7, ℓ = 12, density = 12/42 ≈ 0.29, reciprocity = 6/12 (B↔F, C↔D, E↔G).';
        else if (sel.node != null) {
          const v = sel.node, out = CSR.filter(e => e[0] === v).map(e => ids[e[1]]), inn = EL.filter(e => e[1] === v).map(e => ids[e[0]]);
          txt = `node ${ids[v]} (id ${v})\nout-neighbours {${out.join(', ')}}  = row sum ${outd[v]}\nin-neighbours  {${inn.join(', ')}}  = column sum ${ind[v]}\n\n` +
            `cost of "who does ${ids[v]} point to?"\n  matrix: read row ${ids[v]}, 7 cells\n  CSR: col_ind[row[${v}]:row[${v + 1}]] = col_ind[${rowPtr[v]}:${rowPtr[v + 1]}], ${outd[v]} cell${outd[v] === 1 ? '' : 's'}\n  adjacency list: follow ${ids[v]}'s chain, ${outd[v]} cell${outd[v] === 1 ? '' : 's'}\n  COO / edge list: scan all 12 columns\n` +
            `cost of "who points to ${ids[v]}?"\n  matrix: read column ${ids[v]}, 7 cells\n  CSR / adjacency list: scan everything (12), since they are grouped by source\n  incidence: row ${ids[v]}, −1 entries = incoming, +1 = outgoing`;
          if (v === 5) txt += '\n\nF has the self-loop e10: it is both an out- and an in-neighbour of itself.';
        } else {
          const [s, t] = sel.edge, k = EL.findIndex(e => same(e, s, t)), kc = COO.findIndex(e => same(e, s, t)), ks = CSR.findIndex(e => same(e, s, t));
          txt = `arc ${ids[s]} → ${ids[t]}  (ids ${s} → ${t})\n  adjacency:  A[${ids[s]}][${ids[t]}] = 1\n  COO:        column ${kc} of edge_index = [${s}, ${t}]ᵀ\n  CSR:        col_ind[${ks}] = ${t}, inside ${ids[s]}'s block col_ind[${rowPtr[s]}:${rowPtr[s + 1]}]\n  adj. list:  ${ids[t]} ∈ list of ${ids[s]}\n  edge list:  tuple #${k + 1} (${ids[s]},${ids[t]})\n  incidence:  column e${k + 1}: +1 at ${ids[s]}, −1 at ${ids[t]}`;
          if (s === t) txt += '\n\nSelf-loop! The incidence column would need +1 and −1 in the same cell; the notes write 1 and flag it.';
          if (A[t][s] && s !== t) txt += `\n\nReciprocal: ${ids[t]} → ${ids[s]} also exists, so A[${ids[s]}][${ids[t]}] = A[${ids[t]}][${ids[s]}].`;
        }
        $('#gr-r-read').textContent = txt;
      }
      render();
    })();
  },
  quiz: [
    { q: 'The running digraph has $n=7$ nodes and $\\ell=12$ arcs. Using the directed formula, what is its density?', a: ['$12/49\\approx 0.24$', '$12/42\\approx 0.29$', '$24/42\\approx 0.57$', '$12/21\\approx 0.57$'], correct: 1, why: 'Directed density is $\\ell/(n(n-1)) = 12/(7\\cdot 6) = 12/42$. The factor 2 belongs to the undirected formula $2\\ell/(n(n-1))$, and $n^2=49$ would count self-loops as possible links.' },
    { q: 'CSR arrays: <code>row = [0, 3, 6, 7, 8, 9, 11, 12]</code>, <code>col_ind = [1, 2, 5, 3, 4, 5, 3, 2, 6, 1, 5, 4]</code>. What are the out-neighbours of node 5 (F)?', a: ['col_ind[5:6] = {F}', 'col_ind[11:12] = {E}', 'all $j$ with col_ind[$j$] = 5: positions 2, 5, 10', 'col_ind[9:11] = {B, F}'], correct: 3, why: 'Out-neighbours of $j$ are <code>col_ind[row[j]:row[j+1]]</code> = <code>col_ind[9:11]</code> = [1, 5] = B and F (F has a self-loop). Searching for the positions where col_ind equals 5 finds the <em>in</em>-neighbours of F, which needs a full scan in CSR.' },
    { q: 'Spot the mistake. “Dense storage costs $7^2\\cdot 8=392$ bytes, the sparse positions cost $12\\cdot 2\\cdot 8=196$ bytes.”', a: ['$7^2\\cdot 8$ is 448', 'The sparse cost should be $12\\cdot 8$', '$12\\cdot 2\\cdot 8 = 192$, not 196', 'Nothing, both numbers are right'], correct: 2, why: 'This is the slip in the notes: $12\\cdot 2\\cdot 8=192$. The factor 2 is right (one integer for the source and one for the target of each arc).' },
    { q: 'In the directed incidence matrix every column has one $+1$ and one $-1$. Which edge of the running example breaks this rule?', a: ['$F\\to F$, a self-loop: the same cell would need $+1$ and $-1$', '$C\\to D$, because $D\\to C$ also exists', '$B\\to D$, because it is drawn as a long arc', 'None, the incidence matrix handles every digraph'], correct: 0, why: 'For $(F,F)$ the source and target rows coincide, so $A_I(F,e_{10})$ would have to be both $+1$ and $-1$. Reciprocal pairs are fine: they are two different columns.' },
    { q: 'In the directed line graph, when is there an arc from node $(u,v)$ to node $(w,z)$?', a: ['When $u=w$', 'When the two arcs share any endpoint', 'When $v=w$: the arcs can be traversed one after the other', 'When $u=z$ and $v=w$'], correct: 2, why: 'Directed adjacency in $L(G)$ is the “consecutive” case $u\\to v=w\\to z$. Sharing any endpoint is the undirected rule. The total number of arcs is $\\sum_v d^-(v)\\,d^+(v)$.' },
    { q: 'You build a PyG <code>edge_index</code> for an <em>undirected</em> graph with the single edge A–B (A=0, B=1). Which tensor does PyG expect?', a: ['<code>[[0],[1]]</code>', '<code>[[0,1]]</code>', '<code>[[\'A\'],[\'B\']]</code>', '<code>[[0,1],[1,0]]</code>'], correct: 3, why: 'PyG stores undirected edges in both directions, so A–B becomes the two columns $(0,1)$ and $(1,0)$. Indices must be integers in $[0,n-1]$, never node names.' },
    { q: 'C↔D is one reciprocal pair of the running example, but not the only one. With the convention “self-loops excluded”, what is $\\operatorname{rec}(G)$ of the running example?', a: ['$4/12$', '$4/11$', '$6/12$', '$6/11$'], correct: 3, why: 'C↔D, E↔G and B↔F are the reciprocal pairs, so 6 arcs have their reverse. Excluding the self-loop $F\\to F$ from both counts gives $6/11\\approx 0.55$; counting it in $\\ell$ but not in $\\ell_\\leftrightarrow$ gives $6/12$. Either way, B↔F is the one people miss.' },
    { q: 'Which statement about COO and CSR is correct?', a: ['CSR needs $n+1+\\ell$ integers, COO needs $2\\ell$, and CSR gives out-neighbours in $O(d_u)$', 'COO requires entries sorted by row; CSR does not', 'CSR is better for finding in-neighbours', 'COO cannot store weights'], correct: 0, why: 'CSR replaces the $\\ell$ row indices by $n+1$ pointers and groups arcs by source, so a row slice is the out-neighbourhood. COO is an unordered set of (row, col, value) triples. In-neighbours need the transposed format, CSC.' }
  ]
});
