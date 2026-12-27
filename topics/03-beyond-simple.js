/* Beyond simple graphs: lecture 2. Hypergraphs, bipartite networks and projections,
   multilayer / multiplex / multi-slice networks and supra-adjacency matrices, temporal networks. */
MLG.page({
  id: 'beyond-simple',
  order: 3,
  part: 'Foundations',
  title: 'Beyond simple graphs: hyperedges, layers and time',
  short: 'Beyond simple graphs',
  lectures: 'L2',
  prereqs: ['graphs-repr'],
  blurb: 'Real systems have group interactions, several kinds of relationships and timestamps. You will see how each one is modelled (hypergraph, bipartite projection, multilayer network, link stream) and what it costs to squash it back into an ordinary graph.',
  html: String.raw`
<style>
.fig mjx-container > svg { display: inline; }
.bs-mat td.bs-gap, .bs-mat th.bs-gap { min-width: 5px; width: 5px; padding: 0; background: transparent; cursor: default; }
.bs-mat tr.bs-gaprow td { height: 5px; background: transparent; cursor: default; }
.bs-mat td { cursor: pointer; }
.bs-mat td.bs-sel { background: var(--mark); color: #fff; }
.bs-mat td.bs-row { background: var(--mark-soft); }
.bs-mat td.bs-I { background: var(--sunk); color: var(--ink); outline: 1.5px dashed var(--muted); outline-offset: -2px; }
.bs-mat td.bs-I.on { background: var(--muted); color: var(--surface); }
.bs-mat th.bs-hd { color: var(--mark); }
.bs-arc { fill: none; stroke-width: 2.2; }
.bs-arc.dash { stroke-dasharray: 5 4; }
.bs-arc.hot { stroke: var(--mark) !important; stroke-width: 3.6; }
.bs-arc.dim { opacity: .18; }
.bs-hit { fill: none; stroke: transparent; stroke-width: 12; cursor: pointer; }
.bs-lab { font: 600 11px var(--f-display); fill: #fff; text-anchor: middle; dominant-baseline: central; pointer-events: none; }
.bs-txt { font: 600 12px var(--f-display); fill: var(--ink); }
.bs-small { font: 10px var(--f-mono); fill: var(--muted); }
</style>

<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">In a simple graph, a link joins two nodes, has one meaning, and lasts forever. Real data breaks all three rules: a paper has five authors, two people are colleagues <em>and</em> friends, an email is sent at 9:14. This page gives a model for each case, and says what you lose when you go back to an ordinary graph.</p></div>

<h2>One recipe for every model</h2>
<p class="prio core"><b>Core</b> A method that returns for density and for temporal graphs (L2).</p>
<p>A graph is a subset of $V\times V$. <span class="hl">Change what you put in that product, and you get a new kind of graph</span>. Density and the rest follow.</p>
<div class="tbl"><table>
<tr><th>What the data has</th><th>What changes</th><th>Model</th></tr>
<tr><td>groups that interact together</td><td>a link joins <em>sets</em> of nodes</td><td>hypergraph</td></tr>
<tr><td>two kinds of nodes</td><td>links only go from one kind to the other</td><td>bipartite network</td></tr>
<tr><td>several kinds of relationship</td><td>a node becomes a pair (node, layer)</td><td>multilayer network</td></tr>
<tr><td>interactions with a date</td><td>a link also has a time</td><td>temporal network</td></tr>
</table></div>

<h2>Hypergraphs: links between groups</h2>
<p class="prio core"><b>Core</b> The idea of a group interaction and the undirected definition. The directed version, its density and the incidence graph are “know the idea” (L2).</p>
<p>In a meeting, everyone interacts at once. One large edge around the group describes this better than many pairs. A <strong>hyperedge</strong> joins any number $k\ge 2$ of nodes at once, $e=\{v_1,\dots,v_k\}$, and a graph whose edges are hyperedges is a <strong>hypergraph</strong>. Other examples: a co-authored paper, a chemical reaction.</p>
<ul>
<li><strong>Undirected hypergraph.</strong> Each hyperedge is a set of nodes: $E\subseteq 2^V$, where $2^V$ is the power set of $V$ (all its subsets).</li>
<li><strong>Directed hypergraph.</strong> A hyperedge goes from one group to another, as when some armies attack others in a board game. It is a pair $(U,W)$ of sets, the <strong>tail</strong> $U$ and the <strong>head</strong> $W$, so $E\subseteq 2^V\times 2^V$. (Knowledge graphs use the two words the other way round.)</li>
</ul>
<p><strong>How to store one.</strong> Give each hyperedge its own node. The result is an ordinary digraph with two kinds of nodes, $V_I=V\cup E$, called the <strong>incidence structure</strong>. An arc $v\to e$ means that $v$ is in the tail of $e$; an arc $e\to v$, that it is in the head:</p>
<div class="formula">$$E_I=\{(u,e)\mid u\in \mathrm{TAIL}(e)\}\ \cup\ \{(e,u)\mid u\in\mathrm{HEAD}(e)\}$$</div>
<div class="fig" id="bs-fig-hyp"><div class="figtitle">The 6-hyperedge example as an incidence structure</div>
  <div class="controls">
    <button class="btn ghost on" type="button" id="bs-h-dir">directed (tail → head)</button>
    <button class="btn ghost" type="button" id="bs-h-und">undirected ($U\cup W$)</button>
  </div>
  <div class="stage" id="bs-h-g"></div>
  <div class="stage" id="bs-h-t"></div>
  <div class="readout" id="bs-h-read"></div>
  <p class="cap">Top: the vertices $v_1..v_4$. Bottom: one node per hyperedge. Blue arcs go into a hyperedge from its tail, peach arcs leave it towards its head. Click a hyperedge node, a vertex, or a table cell. Note $v_2$ in $e_1$ and $v_4$ in $e_2$: a vertex can be in both tail and head.</p>
</div>
<details class="think"><summary><span>Exercise Q1 from the notes: what is the density of a hypergraph with $n$ nodes and $\ell$ hyperedges?</span></summary><div>
<p>Density is $\ell$ divided by the number of hyperedges that could exist. The trick is to treat every subset of nodes as a “super node”. There are $2^n$ of them, and then the usual reasoning applies. The answer depends on which subsets you accept:</p>
<div class="tbl"><table>
<tr><th></th><th>Every subset counts</th><th>Without the useless subsets</th></tr>
<tr><td>Undirected</td><td>$\ell/2^n$</td><td>$\ell/(2^n-n-1)$: no empty set, no single nodes</td></tr>
<tr><td>Directed</td><td>$\ell/\big(2^n(2^n-1)\big)$</td><td>$\ell/(2^n-1)^2$: tail and head are not empty</td></tr>
</table></div>
<p>In the directed case there are fewer possibilities if you forbid tail and head to overlap; $e_1$ in the figure does overlap. If you are asked, say which subsets you count. In all versions the denominator is exponential in $n$, so every real hypergraph has density close to 0. This is one reason to store them as sparse incidence structures. (A Python library for this is <strong>HGX</strong>, hypergraphx.)</p>
</div></details>

<h2>Bipartite networks: members and groups</h2>
<p class="prio core"><b>Core</b> The definition, the drawing, and the matrix $B$ built step by step (L2).</p>
<p>A <strong>bipartite graph</strong>, or <strong>two-mode network</strong>, has two types of nodes, say people $V$ and groups $C$, and edges only run between the two types. An undirected hypergraph is exactly this: nodes on one side, hyperedges on the other.</p>
<p>Its matrix is rectangular, $B\in\mathbb{R}^{|V|\times|C|}$, with $B_{u,c}=1$ if $u$ belongs to group $c$. Row $u$ is a yes/no list of the groups of $u$: a <strong>mask</strong>. Take two people:</p>
<div class="formula">$$\begin{aligned}u&=1\ 0\ 0\ 1\ 0\ 1\\ v&=1\ 1\ 0\ 1\ 0\ 1\end{aligned}\qquad\text{multiply entry by entry:}\quad 1\ 0\ 0\ 1\ 0\ 1\qquad\text{sum:}\quad 3$$</div>
<p>They share 3 groups. This trick matters more than the matrix itself, because masks are everywhere in graph ML.</p>

<h3>One-mode projection</h3>
<p class="prio core"><b>Core</b> The set version, the matrix version, and what you lose (L2).</p>
<p>Many algorithms accept only one type of node. The <strong>one-mode projection</strong> keeps one side and links two of its nodes if they share at least one neighbour on the other side. For example, two people are linked if they watched the same film:</p>
<div class="formula">$$(u,v)\in E(G_p)\iff \exists\, c\in V(B)-V(G_p):\ (u,c),(c,v)\in E(B)$$</div>
<p>As a weight, use the number of shared groups. This is the trick above, done for all pairs of rows at once:</p>
<div class="formula">$$P_{u,v}=\sum_{c=1}^{|C|}B_{u,c}B_{v,c}=B_{u:}B_{v:}^T\qquad\Longrightarrow\qquad P=BB^T,\ \text{then set the diagonal to } 0$$</div>
<p>The diagonal entry $P_{u,u}$ is the number of groups of $u$, its degree in the bipartite graph. As a weight it would be a self-loop, so we remove it.</p>
<div class="fig" id="bs-fig-proj"><div class="figtitle">Bipartite graph → weighted projection</div>
  <div class="controls">
    <label>example <select id="bs-p-pre"><option value="grp">people &amp; groups (notes’ rows u, v)</option><option value="hyp">hypergraph e1–e6 as B</option></select></label>
    <label>project onto <select id="bs-p-side"><option value="rows">rows (B·Bᵀ)</option><option value="cols">columns (Bᵀ·B)</option></select></label>
  </div>
  <div class="row"><div class="stage" id="bs-p-bip"></div><div class="stage" id="bs-p-B"></div></div>
  <div class="row"><div class="stage" id="bs-p-proj"></div><div class="stage" id="bs-p-P"></div></div>
  <div class="readout" id="bs-p-read"></div>
  <p class="cap">Click cells of $B$ to change memberships. Click a column header to see that group’s clique light up in the projection. Click two nodes in the projected graph to see the AND of their rows and the sum that becomes the weight.</p>
</div>
<div class="warn box"><div class="lbl">Watch out: the projection has a cost</div><ul>
<li><strong>It loses information.</strong> Without weights, sharing one group looks the same as sharing ten.</li>
<li><strong>It becomes dense.</strong> Each group turns into a <strong>clique</strong> among its members, so the projection is a <strong>union of cliques</strong>. In a large group, many of those links were never real interactions.</li>
</ul></div>

<h2>Multilayer networks: several kinds of links</h2>
<p class="prio core"><b>Core</b> The three ingredients (layers, graphs, links between layers), multiplex and replica nodes. Network of networks is a detail (L2).</p>
<p>On Twitter you can follow, retweet or mention. A city has bus, metro and walking connections. Put each kind of link in its own <strong>layer</strong>. In the city, the bus network is one layer and the metro network is another. You also need to say where you can change from bus to metro. So the general model has three ingredients: the names of the layers, one graph per layer, and the links between layers:</p>
<div class="formula">$$\mathcal{M}=(Y,\ \vec G,\ \vec B)$$</div>
<ol>
<li>$Y=\{1,\dots,M\}$: the <strong>layers</strong>.</li>
<li>$\vec G=(G_1,\dots,G_M)$: one <strong>graph per layer</strong>, $G_\alpha=(V_\alpha,E_\alpha)$. Its links $E_\alpha$ are <strong>intralinks</strong>, inside a layer.</li>
<li>$\vec B$: for each pair of layers, the <strong>links between them</strong>, $B_{\alpha,\beta}=(V_\alpha,V_\beta,E_{\alpha,\beta})$. The links $E_{\alpha,\beta}$ are <strong>interlinks</strong> (think of “international”: between nations).</li>
</ol>
<p>$\vec G$ and $\vec B$ are ordered lists, because the order of the layers can matter: think of time.</p>
<p><strong>Entity and node.</strong> One account is one <em>entity</em>, but it has a separate <em>node</em> in the “like” layer, in the “follow” layer and in the “mention” layer. The node $(i,\alpha)$ is the <strong>replica</strong> of entity $i$ in layer $\alpha$, and the entity is the set of its replicas.</p>
<p>There is no agreed terminology. The course fixes three special cases, which differ in the interlinks they allow:</p>
<div class="tbl"><table>
<tr><th>Model</th><th>Nodes across layers</th><th>Interlinks allowed</th><th>Example</th></tr>
<tr><td><strong>Multiplex</strong></td><td>the same $n$ nodes in every layer: <strong>replica nodes</strong> $(i,\alpha)$</td><td>only between replicas of the same node, $(i,\alpha)$–$(i,\beta)$</td><td>one population, several relationship types</td></tr>
<tr><td><strong>Multi-slice</strong></td><td>replica nodes</td><td>only between replicas in <em>consecutive</em> layers, $(i,\alpha)\to(i,\alpha+1)$</td><td>snapshots of a network over time</td></tr>
<tr><td><strong>Network of networks</strong></td><td>any</td><td>only between layers connected in a <strong>supernetwork</strong> $L$</td><td>power grid coupled to the internet</td></tr>
</table></div>

<h3>Do you need the interlinks?</h3>
<ul>
<li><strong>Yes, if changing layer means something.</strong> In a transport network, an interlink is the cost of changing from bus to metro. Each node $i$ keeps $M$ replicas, joined by $E_{\alpha,\beta}=\{((i,\alpha),(i,\beta))\}$.</li>
<li><strong>No, if replicas have no separate identity.</strong> Keep one node set $V$ and one adjacency matrix $A^\alpha$ per layer. The layers can then be processed separately. The same object can be seen as a <strong>multigraph with edge labels</strong>, $G=(V,E,L)$ with $E\subseteq V\times V\times L$: parallel edges, coloured by type of relation.</li>
</ul>
<p>Ignore the type too, and you get the <strong>aggregated network</strong>: two nodes are linked if they are linked in at least one layer.</p>
<div class="formula">$$\tilde A_{u,v}=\begin{cases}1&\text{if }\sum_{\alpha=1}^M A^\alpha_{u,v}>0\\0&\text{otherwise}\end{cases}$$</div>
<p><strong>In code.</strong> PyG’s <code>HeteroData</code> (<a href="#tasks-tools">next page</a>) is a multilayer network: one feature matrix per node type, and one <code>edge_index</code> per triple (source type, relation, target type), which plays the role of $B_{\alpha,\beta}$. Knowledge graphs, later in the course, are of this kind.</p>

<h2>Supra-adjacency: all the layers in one matrix</h2>
<p class="prio know"><b>Know the idea</b> Know how to read the blocks: diagonal = layers, off-diagonal = how layers connect, identity = same entity (L2).</p>
<p>Give one row and one column to every pair (node, layer), one layer after the other. The matrix splits into blocks: the <strong>diagonal blocks</strong> are the layers, the <strong>off-diagonal blocks</strong> are the interlinks. In a multiplex, interlinks join only replicas of the same entity, so those blocks are identity matrices:</p>
<div class="formula">$$\mathcal{A}=\begin{pmatrix}A^1&I&\cdots&I\\ I&A^2&&I\\ \vdots&&\ddots&\vdots\\ I&I&\cdots&A^M\end{pmatrix}\in\mathbb{R}^{nM\times nM},\qquad \mathcal{A}_{i\alpha,\,j\beta}=\begin{cases}A^\alpha_{ij}&\alpha=\beta\\ \delta(i,j)&\alpha\ne\beta\end{cases}$$</div>
<p>Here $\delta(i,j)$ is 1 if $i=j$ and 0 otherwise. Read one row, say person $i$ in layer 1. In the first block you find the neighbours of $i$ inside layer 1. In every other block there is a single 1, in the column of $i$ itself: from here you can only move to your own replica in another layer.</p>
<p><strong>Why do this?</strong> The result is an ordinary adjacency matrix, so any method for ordinary graphs can run on it, for example a random walk that moves inside a layer or changes layer. The other models change only the off-diagonal blocks:</p>
<ul>
<li><strong>Multi-slice</strong>: you can move only to the next moment. The blocks $I$ are only just above the diagonal, in positions $(\alpha,\alpha+1)$ (block upper bi-diagonal).</li>
<li><strong>General case</strong>: layers can have different sizes $n_\alpha$, and the blocks $B^{\alpha,\beta}\in\mathbb{R}^{n_\alpha\times n_\beta}$ can be anything. The matrix is $\hat n\times\hat n$ with $\hat n=\sum_\alpha n_\alpha$.</li>
</ul>
<div class="fig" id="bs-fig-scheme"><div class="figtitle">Same layers, different interlink rules</div>
  <div class="controls" id="bs-k-btns">
    <button class="btn ghost" type="button" data-m="none">multiplex, no interlinks</button>
    <button class="btn ghost on" type="button" data-m="mux">multiplex</button>
    <button class="btn ghost" type="button" data-m="slice">multi-slice</button>
    <button class="btn ghost" type="button" data-m="non">network of networks</button>
    <button class="btn ghost" type="button" data-m="agg">aggregated</button>
  </div>
  <div class="stage" id="bs-k-g"></div>
  <div class="stage" id="bs-k-m"></div>
  <div class="readout" id="bs-k-read"></div>
  <p class="cap">Three layers on the same 4 nodes. The diagonal blocks never change; only the off-diagonal blocks do. Dashed cells are identity blocks $I$. For the network of networks the supernetwork links layers 1–2 and 2–3 but not 1–3.</p>
</div>
<p>And here is the general case, the example from the notes, with layers of 5, 3 and 4 nodes. The matrix is $12\times12$:</p>
<div class="fig wide" id="bs-fig-supra"><div class="figtitle">The notes’ 3-layer example and its supra-adjacency matrix</div>
  <div class="row"><div class="stage" id="bs-s-g" style="flex:1 1 380px;max-width:470px"></div><div class="stage" id="bs-s-m" style="flex:1 1 400px"></div></div>
  <div class="readout" id="bs-s-read"></div>
  <p class="cap">Layers α (5 nodes), β (3) and γ (4), so $\hat n=12$. Solid arcs are intralinks (diagonal blocks), dashed arcs interlinks (off-diagonal blocks). Click a 1 in the matrix to find its arc, or click an arc to find its 1. Interlinks here are not restricted to replicas: $1\alpha\to 2\gamma$ joins different nodes.</p>
</div>
<details class="think"><summary><span>One cell in the notes’ matrix is wrong</span></summary><div><p>Row $1\gamma$ of the handwritten matrix has its second 1 in column $1\gamma$, a self-loop that is not in the drawing. The drawing has the intralink $1\gamma\to 2\gamma$, which is otherwise missing from the matrix, so the figure uses $1\gamma\to 2\gamma$.</p></div></details>
<details class="think"><summary><span>Network of networks: a graph that says which layers may connect</span></summary><div>
<p>The <strong>supernetwork</strong> is a graph whose nodes are the layers: $G_L=(V_L,E_L)$ with $V_L=\{1,\dots,M\}$. Its adjacency matrix has $L_{\alpha,\beta}=1$ if layer $\alpha$ is connected to layer $\beta$, and $0$ otherwise. It works as a set of rules: an interlink $((u,\alpha),(v,\beta))$ is allowed only if $L_{\alpha,\beta}=1$. There are two cases:</p>
<ul>
<li><strong>With replica nodes</strong>: interlinks join replicas of the same node, $B^{\alpha,\beta}_{u,v}=L_{\alpha,\beta}\,\delta(u,v)$. Each block is $I$ if the layers are connected and $0$ otherwise.</li>
<li><strong>Without replica nodes</strong>: interlinks may join any two nodes of connected layers. If $L_{\alpha,\beta}=0$ the block is all zeros. If $L_{\alpha,\beta}=1$ then $\sum_{u,v}B^{\alpha,\beta}_{u,v}>0$: there is at least one interlink, but the pattern inside the block is free.</li>
</ul>
</div></details>

<h2>Why time matters</h2>
<p class="prio core"><b>Core</b> Above all the feed-forward loop. The many names of temporal graphs are a detail (L2).</p>
<p>The <strong>feed-forward loop</strong> $a\to b$, $a\to c$, $c\to b$ is one of the most frequent small patterns in real networks. Without times, $c$ always looks like an intermediary between $a$ and $b$. But if $c$ writes to $b$ <em>before</em> hearing from $a$, it cannot pass on what $a$ said. A real path is <strong>time-respecting</strong>: it uses its edges in increasing order of time.</p>
<div class="fig" id="bs-fig-ffl"><div class="figtitle">Feed-forward loop: does $c$ relay information?</div>
  <div class="controls" id="bs-f-btns"></div>
  <div class="row"><div class="stage" id="bs-f-g"></div><div class="readout" id="bs-f-read" style="flex:1 1 220px"></div></div>
  <p class="cap">Each button is an ordering of the three activation times. A time-respecting path must use edges in increasing time. $c$ is an <strong>intermediator</strong> only if $a\to c$ happens before $c\to b$. The first three orderings are the ones drawn in the notes.</p>
</div>
<p>Time also opens new tasks: finding small synchronised groups (botnets) or bursts of connected interactions (events), studying how timing speeds up or slows down information, and predicting the next interactions from the past ones.</p>
<h3>The data: a table of interactions</h3>
<p>Every source of temporal data can be written as a set $I=\{(s,d,t,\Delta t)\}$: who, with whom, when, for how long. One interaction per row; $\Delta t$ is optional, so at least 3 columns. The running example has 15 interactions among 6 nodes:</p>
<div class="tbl"><table class="mat" id="bs-tab"></table></div>
<details class="think"><summary><span>A warning about names</span></summary><div><p>Temporal, dynamic, evolving, time-varying, time-dependent, evolutionary graph or network: all are used, often for the same thing. The notes quote P. Holme (2015): “temporal distance”, for example, can mean at least three different things, so look up the definitions paper by paper. It is still this way.</p></div></details>

<h2>Link streams: keep every time</h2>
<p class="prio core"><b>Core</b> The link stream and the interval graph, because that is what gets implemented. The stream graph is “know the idea”: the most expressive model, for reference (L2).</p>
<p>Draw one horizontal life line per node. An interaction is a jump between two lines, at a given time. This is a <strong>link stream</strong>: nodes are always there, links come and go. If nodes come and go too (think of a router that is sometimes down), a <strong>stream graph</strong> also records when each node is present. It keeps two lists of times:</p>
<ul>
<li><strong>for each node</strong>, when it is present. In the figure, $b$ is present in $[0,3]$ and again in $[5,10]$;</li>
<li><strong>for each link</strong>, when it is active. In the figure, $ab$ is active in $[1,3]$ and in $[7,8]$.</li>
</ul>
<p>There is one rule: a link can be active only while both its endpoints are present.</p>
<details class="think"><summary><span>The formal definition of a stream graph</span></summary><div>
<div class="formula">$$\begin{gathered}G=(T,V,W,E),\qquad W\subseteq T\times V,\qquad E\subseteq T\times V\otimes V\\ (t,\{u,v\})\in E\ \Rightarrow\ (t,u)\in W\ \text{and}\ (t,v)\in W\end{gathered}$$</div>
<ul>
<li>$T$ is the time domain. $W$ says when each node is present: $T_u$ is the set of instants of $u$.</li>
<li>$E$ says when each link is active: $T_{uv}$ is the set of instants of $\{u,v\}$. The symbol $\otimes$ is the unordered product, which gives pairs $\{u,v\}$.</li>
<li>The last condition: a link can exist only while both endpoints are present.</li>
</ul>
<p>Without $W$, every node is always present ($T_u=T$) and you are back to the link stream.</p>
</div></details>
<div class="fig" id="bs-fig-stream"><div class="figtitle">Stream graph: slide a time cursor</div>
  <div class="controls"><label>time $t$ <input type="range" id="bs-st-t" min="0" max="10" step="0.25" value="6.5"><output id="bs-st-to">6.5</output></label></div>
  <div class="row"><div class="stage" id="bs-st-tl"></div><div class="stage" id="bs-st-g"></div></div>
  <div class="readout" id="bs-st-read"></div>
  <p class="cap">Grey segments: node presence $W$. Vertical bars: links $E$. On the right, the graph at instant $t$: absent nodes are faded. Interactions $(a,b,1,2)$, $(b,d,2,1)$, $(a,c,4,4)$, $(b,c,6,3)$, $(a,b,7,1)$; node lives $(a,0,10)$, $(b,0,3)$, $(b,5,5)$, $(c,4,5)$, $(d,1,2)$.</p>
</div>
<details class="think"><summary><span>An inconsistent $T_c$ on the slide</span></summary><div><p>The slide lists $T_c=[5..10]$, but node life $(c,4,5)$ and the set $W$ both give $T_c=[4,9]$. Only $[4,9]$ is consistent: the link $ac$ is active from $t=4$, and a link needs both endpoints present.</p></div></details>
<p><strong>How it is implemented.</strong> A link stream needs no special structure. Keep the static set of edges, and give each edge an attribute $\tau$: the set of intervals when it is active. This is the <strong>interval graph</strong>. For the link $ab$ above, $\tau(ab)=\{[1,3],[7,8]\}$.</p>
<div class="fig static" id="bs-fig-ig"><div class="figtitle">Interval graph of the 15-interaction stream</div>
  <div class="stage" id="bs-ig"></div>
  <p class="cap">Same information as the table above, grouped by node pair: edge labels are the activity intervals $[t,t+\Delta t]$. Node pairs that interact several times keep every interval.</p>
</div>
<details class="think"><summary><span>The same thing in another notation: time-varying graph</span></summary><div><p>$G=(V,E,T,\rho,\lambda)$, with a presence function $\rho:E\times T\to\{0,1\}$ (is this edge active at time $t$?) and a duration function $\lambda:E\times T\to\mathbb{R}^+$.</p></div></details>

<h2>Snapshots: cut time into windows</h2>
<p class="prio core"><b>Core</b> Lossy vs lossless is the key question (L2).</p>
<p>Most ML code uses something simpler: a <strong>sequence of static graphs</strong> $\vec G=[G_1,\dots,G_{T_s}]$. Cut time into windows, and let $G_i=(V_i,E_i)$ contain the links active in window $i$ (usually $V_i=V$). This is a multi-slice network.</p>
<p>Inside one window all the links look simultaneous, so their order is lost. Take two messages: $c\to b$ at time 2 and $a\to c$ at time 5. News from $a$ cannot reach $b$ through $c$, because $c$ wrote to $b$ too early.</p>
<ul>
<li><strong>Windows of length 3.</strong> $c\to b$ is in the first snapshot and $a\to c$ in the second. The order is still visible.</li>
<li><strong>One window of length 6.</strong> Both links are in the same snapshot, and the path $a\to c\to b$ looks possible. It never was.</li>
</ul>
<p>This is why <span class="hl">the time window is fundamental</span>:</p>
<div class="tbl"><table>
<tr><th>Window</th><th>What you lose</th></tr>
<tr><td>fine</td><td>almost nothing</td></tr>
<tr><td>coarse (6, 12, 18 in the notes)</td><td>the order of the events inside each window</td></tr>
<tr><td><strong>variable resolution</strong>: cut where the set of active links changes</td><td>almost nothing, because each snapshot is constant over its window</td></tr>
<tr><td>one single window $S=[a,b]$</td><td>all the order. This is the <strong>temporal projected graph</strong></td></tr>
</table></div>
<p>The temporal projected graph keeps every link that is active at least once during $S$:</p>
<div class="formula">$$G_S=(V_S,E_S),\qquad E_S=\{(u,v)\mid S\cap T_{uv}\ne\emptyset\},\qquad V_S=\{u,v\mid (u,v)\in E_S\}$$</div>
<p>You can add weights to it, such as the total duration or the number of interactions.</p>
<div class="fig wide" id="bs-fig-win"><div class="figtitle">Link stream → snapshots: what the window hides</div>
  <div class="controls">
    <label>window size <input type="range" id="bs-w-w" min="1" max="24" step="1" value="6"><output id="bs-w-wo">6</output></label>
    <label>show window <input type="range" id="bs-w-k" min="0" max="3" step="1" value="0"><output id="bs-w-ko">1</output></label>
    <label>source <select id="bs-w-src"><option>a</option><option>b</option><option>c</option><option>d</option><option>e</option><option selected>f</option></select></label>
    <label><input type="checkbox" id="bs-w-dur" checked> use durations $\Delta t$</label>
  </div>
  <div class="stage" id="bs-w-tl"></div>
  <div class="row"><div class="stage" id="bs-w-g"></div><div class="readout" id="bs-w-read" style="flex:1 1 300px"></div></div>
  <p class="cap">Top: the 15 interactions as node timelines, cut into windows (the selected one is shaded). Bottom: snapshot $G_k$. Node colours: blue = reachable from the source by a time-respecting path by the end of the window, peach = reachable only in the snapshot sequence (a <strong>spurious</strong> path that goes back in time inside a window), grey = not reached. With window 6 (the notes’ coarse resolution) everything is faithful from $f$; at window 12, $b$ becomes spuriously reachable; at 24 you have the temporal projected graph.</p>
</div>
<details class="think"><summary><span>You train a temporal link-prediction model on daily snapshots of an email network. What could go wrong with weekly snapshots instead?</span></summary><div>
<p>Within a week the order of emails is lost, so paths that go backwards in time look valid. Repeated interactions collapse into one edge, unless you add weights. And a link that will appear on Friday may already be in the snapshot you use to predict Thursday. The window is a modelling choice: report it, and keep training windows strictly before test windows.</p>
</div></details>

<h2>The price of an ordinary graph</h2>
<p>Every algorithm accepts an ordinary graph, so we often reduce these models to one. Each reduction hides something:</p>
<div class="tbl"><table>
<tr><th>From</th><th>To</th><th>What you can no longer see</th></tr>
<tr><td>bipartite network</td><td>one-mode projection</td><td>which groups two people share (and how many, if there are no weights)</td></tr>
<tr><td>multilayer network</td><td>aggregated network</td><td>which type of relation a link had</td></tr>
<tr><td>link stream</td><td>snapshots, or one projected graph</td><td>whether $c$ heard the news before or after passing it on</td></tr>
</table></div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“A graph is a subset of $V\times V$. If I change what goes into that product, I get richer models. With sets of nodes I get hypergraphs, for group interactions. With two types of nodes I get a bipartite graph with matrix $B$: $BB^T$ counts shared groups and gives the projection, which loses information and becomes dense. With several types of relation I get a multilayer network. In a multiplex, each entity has one replica per layer. With time, order matters: in a feed-forward loop, $c$ passes on information only if it hears from $a$ first. A link stream keeps all the times, as intervals on the edges. Snapshots are simpler, but the window decides how much order I lose.”</p></div>
`,
  init(root) {
    const { el, color } = MLG;
    const $ = (s) => root.querySelector(s);
    const tok = color.token;
    // local arrow-capable SVG helper
    function svgWithMarkers(W, H, names) {
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W });
      const uid = 'bs' + Math.random().toString(36).slice(2, 7);
      const defs = el('defs', {}, svg);
      const mk = {};
      names.forEach(nm => {
        const m = el('marker', { id: uid + nm.replace(/[^a-z0-9]/gi, ''), viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6.5, markerHeight: 6.5, orient: 'auto-start-reverse' }, defs);
        el('path', { d: 'M0,1 L10,5 L0,9 z', style: `fill:var(${nm})` }, m);
        mk[nm] = `url(#${uid + nm.replace(/[^a-z0-9]/gi, '')})`;
      });
      return { svg, mk };
    }
    const gapify = (h) => h.replace(/<(td|th) class="([^"]*\bbs-bl\b[^"]*)"/g, '<$1 class="bs-gap"></$1><$1 class="$2"').replace(/<tr class="bs-bt">/g, '<tr class="bs-gaprow"><td colspan="99"></td></tr><tr>');
    function arcPath(a, b, r, bend) {
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, ux = dx / d, uy = dy / d;
      if (!bend) return `M${a.x + ux * r},${a.y + uy * r} L${b.x - ux * (r + 2)},${b.y - uy * (r + 2)}`;
      const cx = (a.x + b.x) / 2 - uy * bend, cy = (a.y + b.y) / 2 + ux * bend;
      const s1 = Math.hypot(cx - a.x, cy - a.y), s2 = Math.hypot(b.x - cx, b.y - cy);
      return `M${a.x + (cx - a.x) / s1 * r},${a.y + (cy - a.y) / s1 * r} Q${cx},${cy} ${b.x - (b.x - cx) / s2 * (r + 2)},${b.y - (b.y - cy) / s2 * (r + 2)}`;
    }

    // ---------- hypergraph incidence structure ----------
    (function () {
      const HE = [[[1, 2], [2, 3]], [[2, 3, 4], [1, 4]], [[1], [3]], [[4], [3, 1]], [[3, 1], [4]], [[3], [2, 1]]];
      let directed = true, sel = null; // {v:i} | {e:k}
      const set = (a) => '{' + a.slice().sort().map(i => 'v' + i).join(',') + '}';
      function draw() {
        const nodes = [1, 2, 3, 4].map(i => ({ id: 'v' + i, label: 'v' + i, x: 90 + (i - 1) * 100, y: 45 }))
          .concat(HE.map((_, k) => ({ id: 'e' + (k + 1), label: 'e' + (k + 1), x: 45 + k * 78, y: 205 })));
        const edges = [];
        HE.forEach(([U, W], k) => {
          if (directed) { U.forEach(v => edges.push({ s: 'v' + v, t: 'e' + (k + 1), kind: 'tail', k })); W.forEach(v => edges.push({ s: 'e' + (k + 1), t: 'v' + v, kind: 'head', k })); }
          else [...new Set([...U, ...W])].forEach(v => edges.push({ s: 'v' + v, t: 'e' + (k + 1), kind: 'und', k }));
        });
        const box = $('#bs-h-g'); box.innerHTML = '';
        const g = MLG.graph(box, { nodes, edges, directed }, { width: 500, height: 245, r: 16, drag: false });
        g.onClick(id => { const s = id[0] === 'v' ? { v: +id.slice(1) } : { e: +id.slice(1) - 1 }; sel = sel && JSON.stringify(sel) === JSON.stringify(s) ? null : s; style(g, edges); });
        style(g, edges);
      }
      function style(g, edges) {
        const on = (e) => !sel || (sel.e != null ? e.k === sel.e : (e.s === 'v' + sel.v || e.t === 'v' + sel.v));
        g.edgeStyle(e => ({ color: e.kind === 'head' ? tok('--c2') : tok('--c1'), width: on(e) && sel ? 3.2 : 2, dim: !on(e) }));
        g.nodeStyle(n => ({ fill: n.id[0] === 'e' ? tok('--c4') : '', ring: sel && ((sel.e != null && n.id === 'e' + (sel.e + 1)) || (sel.v != null && n.id === 'v' + sel.v)) }));
        // table
        let h = '<table class="mat"><tr><th></th>' + HE.map((_, k) => `<th class="${sel && sel.e === k ? 'gr-hd' : ''}" style="${sel && sel.e === k ? 'color:var(--mark)' : ''}">e${k + 1}</th>`).join('') + '</tr>';
        [1, 2, 3, 4].forEach(v => {
          h += `<tr><th style="${sel && sel.v === v ? 'color:var(--mark)' : ''}">v${v}</th>` + HE.map(([U, W], k) => {
            const t = U.includes(v) ? 1 : 0, hd = W.includes(v) ? 1 : 0;
            const txt = directed ? `${t},${hd}` : `${t || hd ? 1 : 0}`;
            const hit = sel && (sel.e === k || sel.v === v);
            const bg = (t || hd) ? (hit ? 'background:var(--mark);color:#fff' : 'background:var(--node);color:#fff') : (hit ? 'background:var(--mark-soft)' : '');
            return `<td data-v="${v}" data-k="${k}" style="cursor:pointer;min-width:38px;${bg}">${txt}</td>`;
          }).join('') + '</tr>';
        });
        $('#bs-h-t').innerHTML = h + '</table>';
        root.querySelectorAll('#bs-h-t td').forEach(td => td.addEventListener('click', () => { sel = { e: +td.dataset.k }; style(g, edges); }));
        let txt = directed ? 'entries are (in tail, in head).  ' : 'undirected view: e = U ∪ W, entries are plain membership.  ';
        if (!sel) txt += '\nClick a hyperedge or a vertex.';
        else if (sel.e != null) { const [U, W] = HE[sel.e]; txt += `\ne${sel.e + 1} = (${set(U)}, ${set(W)})` + (directed ? `\n  tail ${set(U)} → head ${set(W)}` : `\n  as a set: ${set([...new Set([...U, ...W])])}  (size ${new Set([...U, ...W]).size})`); }
        else { const v = sel.v; const inT = HE.map((x, k) => x[0].includes(v) ? 'e' + (k + 1) : null).filter(Boolean), inH = HE.map((x, k) => x[1].includes(v) ? 'e' + (k + 1) : null).filter(Boolean); txt += `\nv${v}: in the tail of {${inT.join(', ')}}, in the head of {${inH.join(', ')}}` + (directed ? `\n  out-degree ${inT.length} and in-degree ${inH.length} in the incidence digraph` : ''); }
        $('#bs-h-read').textContent = txt;
      }
      $('#bs-h-dir').addEventListener('click', () => { directed = true; $('#bs-h-dir').classList.add('on'); $('#bs-h-und').classList.remove('on'); draw(); });
      $('#bs-h-und').addEventListener('click', () => { directed = false; $('#bs-h-und').classList.add('on'); $('#bs-h-dir').classList.remove('on'); draw(); });
      draw();
    })();

    // ---------- bipartite projection ----------
    (function () {
      const pres = {
        grp: { rows: ['u', 'v', 'w', 'x', 'y', 'z'], cols: ['c1', 'c2', 'c3', 'c4', 'c5', 'c6'], B: [[1, 0, 0, 1, 0, 1], [1, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 1, 1], [0, 0, 1, 0, 1, 0]] },
        hyp: { rows: ['v1', 'v2', 'v3', 'v4'], cols: ['e1', 'e2', 'e3', 'e4', 'e5', 'e6'], B: [[1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 1, 0]] }
      };
      let st, pickCol = null, pair = [];
      const preS = $('#bs-p-pre'), sideS = $('#bs-p-side');
      function load() { const p = pres[preS.value]; st = { rows: p.rows.slice(), cols: p.cols.slice(), B: p.B.map(r => r.slice()) }; pickCol = null; pair = []; draw(); }
      function draw() {
        const byRows = sideS.value === 'rows';
        const R = st.rows, Cc = st.cols, B = st.B;
        const keep = byRows ? R : Cc, other = byRows ? Cc : R;
        const M = byRows ? B : B[0].map((_, j) => B.map(r => r[j]));   // rows = kept side
        const P = M.map((a, i) => M.map((b, j) => i === j ? 0 : a.reduce((s, x, c) => s + x * b[c], 0)));
        // bipartite drawing
        const bip = $('#bs-p-bip'); bip.innerHTML = '';
        const W = 330, top = Cc.map((c, j) => ({ id: 'C' + j, label: c, x: 30 + j * (W - 60) / Math.max(1, Cc.length - 1), y: 35 })), bot = R.map((r, i) => ({ id: 'R' + i, label: r, x: 30 + i * (W - 60) / Math.max(1, R.length - 1), y: 165 }));
        const be = []; B.forEach((r, i) => r.forEach((x, j) => { if (x) be.push({ s: 'R' + i, t: 'C' + j, j }); }));
        const gb = MLG.graph(bip, { nodes: top.concat(bot), edges: be }, { width: W, height: 200, r: 14, drag: false });
        gb.nodeStyle(n => ({ fill: n.id[0] === 'C' ? tok('--c4') : '' }));
        if (pickCol != null) gb.edgeStyle(e => (byRows ? e.j === pickCol : +e.s.slice(1) === pickCol) ? { hot: true } : { dim: true });
        // B matrix
        let h = '<table class="mat"><tr><th>B</th>' + Cc.map((c, j) => `<th data-col="${j}" style="cursor:pointer;${byRows && pickCol === j ? 'color:var(--mark)' : ''}">${c}</th>`).join('') + '</tr>';
        B.forEach((r, i) => { h += `<tr><th data-row="${i}" style="cursor:pointer;${!byRows && pickCol === i ? 'color:var(--mark)' : ''}">${R[i]}</th>` + r.map((x, j) => { const hl = byRows ? pair.includes(i) : pair.includes(j); return `<td data-i="${i}" data-j="${j}" class="${x ? 'on' : ''}" style="cursor:pointer;${hl ? 'outline:2px solid var(--mark)' : ''}">${x}</td>`; }).join('') + '</tr>'; });
        $('#bs-p-B').innerHTML = h + '</table>';
        root.querySelectorAll('#bs-p-B td').forEach(td => td.addEventListener('click', () => { const i = +td.dataset.i, j = +td.dataset.j; st.B[i][j] = 1 - st.B[i][j]; draw(); }));
        root.querySelectorAll('#bs-p-B th[data-col]').forEach(th => th.addEventListener('click', () => { if (!byRows) return; const j = +th.dataset.col; pickCol = pickCol === j ? null : j; draw(); }));
        root.querySelectorAll('#bs-p-B th[data-row]').forEach(th => th.addEventListener('click', () => { if (byRows) return; const i = +th.dataset.row; pickCol = pickCol === i ? null : i; draw(); }));
        // projected graph
        const pBox = $('#bs-p-proj'); pBox.innerHTML = '';
        const pos = MLG.layout.circle(keep.length, 300, 230, 34);
        const pe = []; P.forEach((r, i) => r.forEach((w, j) => { if (j > i && w > 0) pe.push({ s: i, t: j, w, label: w }); }));
        const gp = MLG.graph(pBox, { nodes: keep.map((k, i) => ({ id: i, label: k, x: pos[i].x, y: pos[i].y })), edges: pe }, { width: 300, height: 230, r: 15, drag: false, edgeLabels: true });
        const maxW = Math.max(1, ...pe.map(e => e.w));
        const clique = pickCol == null ? null : new Set(M.map((r, i) => r[pickCol] ? i : -1).filter(i => i >= 0));
        gp.edgeStyle(e => ({ width: 1.2 + 3 * e.w / maxW, color: clique ? (clique.has(e.s) && clique.has(e.t) ? tok('--mark') : '') : '', dim: clique && !(clique.has(e.s) && clique.has(e.t)) }));
        gp.nodeStyle(n => ({ ring: pair.includes(n.id), fill: clique && clique.has(n.id) ? tok('--mark') : '' }));
        gp.onClick(id => { if (pair.includes(id)) pair = pair.filter(x => x !== id); else { pair.push(id); if (pair.length > 2) pair.shift(); } draw(); });
        // P matrix
        MLG.matrix($('#bs-p-P'), P, { rows: keep, cols: keep, heat: true, hot: (i, j) => pair.length === 2 && ((i === pair[0] && j === pair[1]) || (i === pair[1] && j === pair[0])) });
        $('#bs-p-P').prepend(el('div', { class: 'mono', text: (byRows ? 'P = BBᵀ' : 'P = BᵀB') + ', diagonal set to 0' }));
        // readout
        let txt = `projected graph on ${byRows ? 'rows' : 'columns'}: ${keep.length} nodes, ${pe.length} weighted edges (union of ${other.length} cliques)`;
        if (pickCol != null) txt += `\n${other[pickCol]} has members {${[...clique].map(i => keep[i]).join(', ')}} → a clique of ${clique.size} nodes, ${clique.size * (clique.size - 1) / 2} edges`;
        if (pair.length === 2) {
          const [a, b] = pair, ra = M[a], rb = M[b], and = ra.map((x, c) => x * rb[c]);
          txt += `\nrow ${keep[a]}: ${ra.join(' ')}\nrow ${keep[b]}: ${rb.join(' ')}\nAND:   ${and.join(' ')}   → sum = ${and.reduce((s, x) => s + x, 0)} = P[${keep[a]}][${keep[b]}]` + (and.some(x => x) ? `  (shared: ${and.map((x, c) => x ? other[c] : null).filter(Boolean).join(', ')})` : '  (no shared neighbour: no edge)');
        } else txt += '\nclick two nodes of the projected graph to compare their rows';
        $('#bs-p-read').textContent = txt;
      }
      preS.addEventListener('change', load); sideS.addEventListener('change', () => { pickCol = null; pair = []; draw(); });
      load();
    })();

    // ---------- supra-adjacency worked example ----------
    (function () {
      const L = ['α', 'β', 'γ'], sizes = [5, 3, 4], off = [0, 5, 8];
      const lab = []; L.forEach((l, a) => { for (let i = 1; i <= sizes[a]; i++) lab.push(i + l); });
      const ix = (s) => lab.indexOf(s);
      const ones = { '1α': ['1β', '2γ'], '2α': ['1α', '3α', '4α'], '3α': ['2β'], '4α': ['5α', '4γ'], '5α': ['4α', '3γ'], '1β': ['1α', '1γ'], '2β': ['3α', '1β', '3β'], '3β': ['5α', '3γ'], '1γ': ['1α', '2γ'], '2γ': ['3γ', '4γ'], '3γ': ['5α'], '4γ': ['2γ', '3γ'] };
      const arcs = []; Object.entries(ones).forEach(([s, ts]) => ts.forEach(t => arcs.push([ix(s), ix(t)])));
      const layerOf = (i) => i < 5 ? 0 : i < 8 ? 1 : 2;
      const P = { '1α': [95, 92], '2α': [165, 42], '3α': [250, 88], '4α': [300, 50], '5α': [425, 38], '1β': [85, 222], '2β': [225, 228], '3β': [320, 168], '1γ': [70, 358], '2γ': [170, 318], '3γ': [300, 362], '4γ': [400, 300] };
      const lc = ['--c1', '--c2', '--c3'];
      let sel = null;
      const W = 480, H = 395;
      const { svg, mk } = svgWithMarkers(W, H, ['--c1', '--c2', '--c3', '--edge', '--mark']);
      const bands = [[18, 118], [148, 248], [278, 380]];
      bands.forEach(([y0, y1], a) => {
        const poly = el('polygon', { points: `${70},${y0} ${470},${y0} ${410},${y1} ${10},${y1}` }, svg);
        poly.style.fill = tok(lc[a]); poly.style.opacity = .13; poly.style.stroke = tok(lc[a]); poly.style.strokeOpacity = .5;
        el('text', { class: 'bs-txt', x: 18, y: y0 + 16, text: L[a] }, svg).style.fill = tok(lc[a]);
      });
      const has = new Set(arcs.map(([a, b]) => a + '-' + b));
      const arcEls = arcs.map(([a, b], k) => {
        const A = { x: P[lab[a]][0], y: P[lab[a]][1] }, B = { x: P[lab[b]][0], y: P[lab[b]][1] };
        const intra = layerOf(a) === layerOf(b), recip = has.has(b + '-' + a);
        const d = arcPath(A, B, 13, recip ? 14 : 0);
        const col = intra ? lc[layerOf(a)] : '--edge';
        const p = el('path', { d, class: 'bs-arc' + (intra ? '' : ' dash'), 'marker-end': mk[col] }, svg); p.style.stroke = tok(col); p.dataset.col = col;
        const hit = el('path', { d, class: 'bs-hit' }, svg);
        el('title', { text: lab[a] + ' → ' + lab[b] }, hit);
        hit.addEventListener('click', () => { sel = sel === k ? null : k; render(); });
        return p;
      });
      lab.forEach((s, i) => {
        const c = el('circle', { cx: P[s][0], cy: P[s][1], r: 13 }, svg); c.style.fill = tok(lc[layerOf(i)]); c.style.stroke = tok('--surface'); c.style.strokeWidth = 2;
        el('text', { class: 'bs-lab', x: P[s][0], y: P[s][1], text: s.slice(0, -1) }, svg);
      });
      $('#bs-s-g').appendChild(svg);
      function render() {
        arcEls.forEach((p, k) => { p.classList.toggle('hot', sel === k); p.classList.toggle('dim', sel != null && sel !== k); p.setAttribute('marker-end', mk[sel === k ? '--mark' : p.dataset.col]); });
        const n = lab.length; const [sa, sb] = sel != null ? arcs[sel] : [-1, -1];
        let h = '<table class="mat bs-mat"><tr><th></th>' + lab.map((l, j) => `<th class="${off.includes(j) && j ? 'bs-bl' : ''} ${j === sb ? 'bs-hd' : ''}">${l}</th>`).join('') + '</tr>';
        for (let i = 0; i < n; i++) {
          h += `<tr class="${off.includes(i) && i ? 'bs-bt' : ''}"><th class="${i === sa ? 'bs-hd' : ''}">${lab[i]}</th>`;
          for (let j = 0; j < n; j++) { const v = has.has(i + '-' + j) ? 1 : 0; const cls = [v ? 'on' : '', off.includes(j) && j ? 'bs-bl' : '', i === sa && j === sb ? 'bs-sel' : (i === sa || j === sb) && sel != null ? 'bs-row' : ''].join(' '); h += `<td class="${cls}" data-i="${i}" data-j="${j}">${v || ''}</td>`; }
          h += '</tr>';
        }
        $('#bs-s-m').innerHTML = gapify(h + '</table>');
        root.querySelectorAll('#bs-s-m td[data-i]').forEach(td => td.addEventListener('click', () => { const k = arcs.findIndex(([a, b]) => a === +td.dataset.i && b === +td.dataset.j); sel = k >= 0 && k !== sel ? k : null; render(); }));
        let txt = `ĥ = 5 + 3 + 4 = 12;  ${arcs.length} ones: ${arcs.filter(([a, b]) => layerOf(a) === layerOf(b)).length} intralinks (diagonal blocks), ${arcs.filter(([a, b]) => layerOf(a) !== layerOf(b)).length} interlinks (off-diagonal blocks)`;
        if (sel != null) {
          const la = layerOf(sa), lb = layerOf(sb);
          txt += `\nselected ${lab[sa]} → ${lab[sb]}: row ${sa + 1}, column ${sb + 1}, block (${L[la]},${L[lb]}) = ${la === lb ? 'A^' + L[la] + ' (intralink)' : 'B^' + L[la] + ',' + L[lb] + ' (interlink' + (lab[sa].slice(0, -1) === lab[sb].slice(0, -1) ? ', between replicas' : ', between different nodes') + ')'}`;
        } else txt = txt.replace('ĥ', 'n̂') + '\nclick a 1 or an arc';
        $('#bs-s-read').textContent = txt.replace('ĥ', 'n̂');
      }
      render();
    })();

    // ---------- interlink schemes ----------
    (function () {
      const n = 4, M = 3;
      const LE = [[[0, 1], [1, 2], [2, 3]], [[0, 2], [1, 3], [0, 1]], [[0, 3], [2, 3]]];
      const Lsup = [[0, 1, 0], [1, 0, 1], [0, 1, 0]];
      let mode = 'mux';
      function blocks() {
        const S = MLG.la.zeros(n * M), kind = MLG.la.zeros(n * M);
        LE.forEach((es, a) => es.forEach(([i, j]) => { S[a * n + i][a * n + j] = S[a * n + j][a * n + i] = 1; kind[a * n + i][a * n + j] = kind[a * n + j][a * n + i] = a + 1; }));
        for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) {
          if (a === b) continue;
          const on = mode === 'mux' || (mode === 'slice' && b === a + 1) || (mode === 'non' && Lsup[a][b]);
          for (let i = 0; i < n; i++) { kind[a * n + i][b * n + i] = on ? -1 : -2; if (on) S[a * n + i][b * n + i] = 1; }
        }
        return { S, kind };
      }
      function draw() {
        root.querySelectorAll('#bs-k-btns .btn').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
        const gBox = $('#bs-k-g'), mBox = $('#bs-k-m'); gBox.innerHTML = ''; mBox.innerHTML = '';
        const W = 500, H = mode === 'agg' ? 200 : 250;
        const { svg, mk } = svgWithMarkers(W, H, ['--muted']);
        const npos = [[30, 40], [110, 40], [30, 120], [110, 120]];
        if (mode === 'agg') {
          const Agg = MLG.la.zeros(n); LE.forEach(es => es.forEach(([i, j]) => { Agg[i][j] = Agg[j][i] = 1; }));
          const cnt = MLG.la.zeros(n); LE.forEach(es => es.forEach(([i, j]) => { cnt[i][j]++; cnt[j][i]++; }));
          const ox = 180;
          const pairs = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (Agg[i][j]) pairs.push([i, j]);
          pairs.forEach(([i, j]) => { const p = el('line', { x1: ox + npos[i][0] * 1.4, y1: 20 + npos[i][1] * 1.2, x2: ox + npos[j][0] * 1.4, y2: 20 + npos[j][1] * 1.2 }, svg); p.style.stroke = tok('--edge'); p.style.strokeWidth = 2; el('text', { class: 'bs-small', x: ox + (npos[i][0] + npos[j][0]) * .7 + 4, y: 20 + (npos[i][1] + npos[j][1]) * .6 - 4, text: '×' + cnt[i][j] }, svg); });
          npos.forEach(([x, y], i) => { const c = el('circle', { cx: ox + x * 1.4, cy: 20 + y * 1.2, r: 13 }, svg); c.style.fill = tok('--node'); c.style.stroke = tok('--surface'); el('text', { class: 'bs-lab', x: ox + x * 1.4, y: 20 + y * 1.2, text: i + 1 }, svg); });
          el('text', { class: 'bs-txt', x: ox - 10, y: 16, text: 'aggregated network Ã (labels: in how many layers)' }, svg);
          gBox.appendChild(svg);
          MLG.matrix(mBox, Agg, { rows: [1, 2, 3, 4], cols: [1, 2, 3, 4] });
          $('#bs-k-read').textContent = 'Ã[u][v] = 1 if Σ_α A^α[u][v] > 0. 3 + 3 + 2 = 8 layer edges collapse to ' + pairs.length + ' edges: the layer of each link (and the multiplicity, unless you keep it as a weight) is gone.';
          return;
        }
        // three layer panels
        const gx = [20, 190, 360], oy = 40;
        LE.forEach((es, a) => {
          const r = el('rect', { x: gx[a] - 10, y: oy - 2, width: 140, height: 150, rx: 10 }, svg); r.style.fill = tok('--c' + (a + 1)); r.style.opacity = .12; r.style.stroke = tok('--c' + (a + 1));
          el('text', { class: 'bs-txt', x: gx[a], y: oy + 14, text: 'layer ' + (a + 1) }, svg);
          es.forEach(([i, j]) => { const p = el('line', { x1: gx[a] + npos[i][0], y1: oy + npos[i][1], x2: gx[a] + npos[j][0], y2: oy + npos[j][1] }, svg); p.style.stroke = tok('--c' + (a + 1)); p.style.strokeWidth = 2.4; });
        });
        // interlinks
        for (let a = 0; a < M; a++) for (let b = a + 1; b < M; b++) {
          const on = mode === 'mux' || (mode === 'slice' && b === a + 1) || (mode === 'non' && Lsup[a][b]);
          if (!on) continue;
          for (let i = 0; i < n; i++) {
            const x1 = gx[a] + npos[i][0], y1 = oy + npos[i][1], x2 = gx[b] + npos[i][0];
            const up = npos[i][1] < 80, sg = up ? -1 : 1, bulge = 34 + (i % 2) * 10;
            const d = b - a > 1 ? `M${x1},${y1 + sg * 12} C${x1 + 50},${y1 + sg * bulge * 1.6} ${x2 - 50},${y1 + sg * bulge * 1.6} ${x2},${y1 + sg * 12}` : `M${x1 + 9},${y1 + sg * 9} Q${(x1 + x2) / 2},${y1 + sg * 44} ${x2 - 10},${y1 + sg * 10}`;
            const p = el('path', { d, class: 'bs-arc dash' }, svg); p.style.stroke = tok('--muted'); p.style.strokeWidth = 1.3;
            if (mode === 'slice') p.setAttribute('marker-end', mk['--muted']);
          }
        }
        LE.forEach((_, a) => npos.forEach(([x, y], i) => { const c = el('circle', { cx: gx[a] + x, cy: oy + y, r: 12 }, svg); c.style.fill = tok('--c' + (a + 1)); c.style.stroke = tok('--surface'); el('text', { class: 'bs-lab', x: gx[a] + x, y: oy + y, text: i + 1 }, svg); }));
        if (mode === 'non') el('text', { class: 'bs-small', x: 250, y: H - 6, 'text-anchor': 'middle', text: 'supernetwork L: 1–2, 2–3 connected; 1–3 not' }, svg);
        if (mode === 'slice') el('text', { class: 'bs-small', x: 250, y: H - 6, 'text-anchor': 'middle', text: 'time →   interlinks only (i, α) → (i, α+1)' }, svg);
        gBox.appendChild(svg);
        const { S, kind } = blocks();
        const lab = []; for (let a = 0; a < M; a++) for (let i = 0; i < n; i++) lab.push((i + 1) + '·' + (a + 1));
        let h = '<table class="mat bs-mat"><tr><th></th>' + lab.map((l, j) => `<th class="${j % n === 0 && j ? 'bs-bl' : ''}">${l}</th>`).join('') + '</tr>';
        S.forEach((r, i) => {
          h += `<tr class="${i % n === 0 && i ? 'bs-bt' : ''}"><th>${lab[i]}</th>` + r.map((x, j) => {
            const k = kind[i][j]; let st = '';
            if (k > 0) st = `background:var(--c${k});color:#fff`;
            const cls = [k === -1 ? 'bs-I on' : '', j % n === 0 && j ? 'bs-bl' : ''].join(' ');
            return `<td class="${cls}" style="cursor:default;${st}">${x || ''}</td>`;
          }).join('') + '</tr>';
        });
        mBox.innerHTML = gapify(h + '</table>');
        const desc = {
          none: 'Only diagonal blocks A¹, A², A³: equivalent to one node set with 3 adjacency matrices (or an edge-labelled multigraph). Replica identity is collapsed.',
          mux: 'Every off-diagonal block is I: 𝒜[iα][jβ] = δ(i,j) for α ≠ β. Each node is linked to all its replicas.',
          slice: 'Only the super-diagonal blocks (α, α+1) are I: block upper bi-diagonal. Interlinks point forward in time; non-consecutive layers are not linked.',
          non: 'B^{α,β} = L[α][β] · δ(u,v): identity blocks only where the supernetwork connects the layers (1–2 and 2–3), zero block for (1,3).'
        };
        $('#bs-k-read').textContent = desc[mode] + `\nsupra-adjacency is ${n * M}×${n * M} = nM × nM, with ${S.flat().filter(x => x).length} non-zeros.`;
      }
      root.querySelectorAll('#bs-k-btns .btn').forEach(b => b.addEventListener('click', () => { mode = b.dataset.m; draw(); }));
      draw();
    })();

    // ---------- feed-forward loop ----------
    (function () {
      const orders = [[3, 1, 2], [1, 3, 2], [3, 2, 1], [2, 1, 3], [1, 2, 3], [2, 3, 1]]; // times for [a→b, a→c, c→b]
      let cur = 0;
      const box = $('#bs-f-btns');
      orders.forEach((o, k) => { const b = el('button', { class: 'btn ghost' + (k === 0 ? ' on' : ''), type: 'button', text: `a→b:${o[0]}  a→c:${o[1]}  c→b:${o[2]}` }, box); b.addEventListener('click', () => { cur = k; box.querySelectorAll('.btn').forEach((x, i) => x.classList.toggle('on', i === k)); draw(); }); });
      function draw() {
        const [tab, tac, tcb] = orders[cur];
        const g$ = $('#bs-f-g'); g$.innerHTML = '';
        const relay = tac < tcb;
        const g = MLG.graph(g$, { nodes: [{ id: 'a', x: 210, y: 45 }, { id: 'b', x: 60, y: 120 }, { id: 'c', x: 200, y: 200 }], edges: [{ s: 'a', t: 'b', label: 't=' + tab }, { s: 'a', t: 'c', label: 't=' + tac }, { s: 'c', t: 'b', label: 't=' + tcb }], directed: true }, { width: 270, height: 240, r: 17, edgeLabels: true, drag: false });
        g.svg.style.width = '260px';
        g.edgeStyle(e => (e.s === 'a' && e.t === 'b' ? {} : relay ? { hot: true } : { color: tok('--muted'), width: 1.6 }));
        g.nodeStyle(n => ({ fill: n.id === 'c' ? (relay ? tok('--ok') : tok('--muted')) : n.id === 'a' ? tok('--c4') : '' }));
        const arrive = Math.min(tab, relay ? tcb : Infinity);
        let roles = relay ? 'a = source, b = target, c = INTERMEDIATOR' : 'c is NOT an intermediator';
        if (!relay && tcb < tac && tcb < tab) roles += ' (c talked to b before hearing from a; the notes call a a "late source")';
        $('#bs-f-read').textContent = `time-respecting path a → c → b?  ${relay ? 'yes' : 'no'}  (needs t(a→c)=${tac} < t(c→b)=${tcb})\n${roles}\n\nb first hears from a at t=${arrive}${relay && tcb < tab ? ' via c, before the direct link' : ' via the direct link a→b'}.\nThe static graph is identical in all six cases.`;
      }
      draw();
    })();

    // ---------- link-stream data ----------
    const LS = [['e', 'f', 0, 4], ['a', 'c', 2, 4], ['a', 'b', 4, 4], ['b', 'c', 4, 2], ['d', 'e', 6, 2], ['c', 'e', 8, 2], ['c', 'd', 10, 2], ['e', 'f', 10, 2], ['a', 'b', 12, 4], ['c', 'e', 12, 2], ['d', 'f', 12, 10], ['a', 'c', 18, 2], ['d', 'e', 20, 2], ['e', 'f', 20, 4], ['c', 'd', 22, 2]];
    const NV = ['a', 'b', 'c', 'd', 'e', 'f'];
    (function () {
      let h = '<tr><th>s</th>' + LS.map(r => `<td>${r[0]}</td>`).join('') + '</tr><tr><th>d</th>' + LS.map(r => `<td>${r[1]}</td>`).join('') + '</tr><tr><th>t</th>' + LS.map(r => `<td>${r[2]}</td>`).join('') + '</tr><tr><th>Δt</th>' + LS.map(r => `<td>${r[3]}</td>`).join('') + '</tr>';
      $('#bs-tab').innerHTML = h;
      // interval graph
      const pos = { a: [70, 60], b: [70, 200], c: [220, 130], d: [370, 210], e: [370, 60], f: [500, 135] };
      const groups = {}; LS.forEach(([s, d, t, dt]) => { const k = [s, d].sort().join(''); (groups[k] = groups[k] || []).push(`[${t},${t + dt}]`); });
      const edges = Object.entries(groups).map(([k, iv]) => ({ s: k[0], t: k[1], label: iv.join(' ') }));
      const g = MLG.graph($('#bs-ig'), { nodes: NV.map(v => ({ id: v, x: pos[v][0], y: pos[v][1] })), edges }, { width: 560, height: 260, r: 16, edgeLabels: true });
      g.svg.style.width = '100%';
    })();

    // ---------- stream graph with time cursor ----------
    (function () {
      const nodes = ['a', 'b', 'c', 'd'];
      const Wp = { a: [[0, 10]], b: [[0, 3], [5, 10]], c: [[4, 9]], d: [[1, 3]] };
      const Ep = [['a', 'b', 1, 3], ['b', 'd', 2, 3], ['a', 'c', 4, 8], ['b', 'c', 6, 9], ['a', 'b', 7, 8]];
      const tS = $('#bs-st-t'), tO = $('#bs-st-to');
      const inI = (t, iv) => iv.some(([a, b]) => t >= a && t <= b);
      function draw() {
        const t = +tS.value; tO.textContent = t;
        const W = 330, H = 190, x0 = 30, x1 = 315, sx = v => x0 + v / 10 * (x1 - x0), sy = i => 26 + i * 38;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W });
        nodes.forEach((v, i) => {
          el('text', { class: 'bs-txt', x: 8, y: sy(i) + 4, text: v }, svg);
          const base = el('line', { x1: sx(0), x2: sx(10), y1: sy(i), y2: sy(i) }, svg); base.style.stroke = tok('--line'); base.style.strokeWidth = 1;
          Wp[v].forEach(([a, b]) => { const l = el('line', { x1: sx(a), x2: sx(b), y1: sy(i), y2: sy(i) }, svg); l.style.stroke = tok('--muted'); l.style.strokeWidth = 6; l.style.opacity = .45; l.style.strokeLinecap = 'round'; });
        });
        Ep.forEach(([u, v, a, b], q) => {
          const i = nodes.indexOf(u), j = nodes.indexOf(v), act = t >= a && t <= b;
          for (let x = a; x <= b + 1e-9; x += 0.25) {
            const l = el('line', { x1: sx(x) + q * 1.5, x2: sx(x) + q * 1.5, y1: sy(i), y2: sy(j) }, svg);
            l.style.stroke = act ? tok('--mark') : tok('--node'); l.style.strokeWidth = 1.6; l.style.opacity = act ? .95 : .55;
          }
        });
        for (let k = 0; k <= 10; k += 2) el('text', { class: 'p-tick', x: sx(k), y: H - 8, 'text-anchor': 'middle', text: k }, svg);
        const cur = el('line', { x1: sx(t), x2: sx(t), y1: 10, y2: H - 22 }, svg); cur.style.stroke = tok('--mark'); cur.style.strokeWidth = 2;
        const tl = $('#bs-st-tl'); tl.innerHTML = ''; tl.appendChild(svg);
        const present = nodes.filter(v => inI(t, Wp[v])), active = Ep.filter(([, , a, b]) => t >= a && t <= b);
        const gb = $('#bs-st-g'); gb.innerHTML = '';
        const pos = { a: [50, 50], b: [150, 50], c: [50, 150], d: [150, 150] };
        const g = MLG.graph(gb, { nodes: nodes.map(v => ({ id: v, x: pos[v][0], y: pos[v][1] })), edges: active.map(([u, v]) => ({ s: u, t: v })) }, { width: 200, height: 200, r: 16, drag: false });
        g.nodeStyle(n => ({ dim: !present.includes(n.id) }));
        g.edgeStyle(() => ({ hot: true }));
        const Tuv = { ab: '[1,3] ∪ [7,8]', bd: '[2,3]', ac: '[4,8]', bc: '[6,9]' };
        $('#bs-st-read').textContent = `t = ${t}:  present nodes {${present.join(', ')}}   active links {${active.map(e => e[0] + e[1]).join(', ') || '∅'}}\n` +
          `T_a = [0,10]  T_b = [0,3] ∪ [5,10]  T_c = [4,9]  T_d = [1,3]\nT_ab = ${Tuv.ab}  T_bd = ${Tuv.bd}  T_ac = ${Tuv.ac}  T_bc = ${Tuv.bc}` +
          (t > 3 && t < 5 ? '\nb is absent now, so no link can touch b.' : '');
      }
      tS.addEventListener('input', draw); draw();
    })();

    // ---------- window / snapshot explorer ----------
    (function () {
      const wS = $('#bs-w-w'), kS = $('#bs-w-k'), srcS = $('#bs-w-src'), durC = $('#bs-w-dur');
      const T = 24, EPS = 1e-6;
      const iv = (r) => [r[2], durC.checked ? r[2] + r[3] : r[2] + EPS]; // half-open [t0, t1)
      function earliest(src) { // time-respecting earliest arrival in the link stream (undirected, instantaneous traversal)
        const arr = {}; NV.forEach(v => { arr[v] = Infinity; }); arr[src] = 0;
        for (let it = 0; it < 20; it++) {
          let ch = false;
          LS.forEach(r => { const [t0, t1] = iv(r); [[r[0], r[1]], [r[1], r[0]]].forEach(([u, v]) => { if (arr[u] < t1) { const a = Math.max(arr[u], t0); if (a < arr[v]) { arr[v] = a; ch = true; } } }); });
          if (!ch) break;
        }
        return arr;
      }
      function windows(w) { const K = Math.ceil(T / w), out = []; for (let k = 0; k < K; k++) out.push([k * w, (k + 1) * w]); return out; }
      function inWin(r, [a, b], last) { const [t0, t1] = iv(r); return durC.checked ? (t0 < b && t1 > a) || (last && t0 === b) : (t0 >= a && (t0 < b || (last && t0 === b))); }
      function snapReach(src, wins) { // reachable set after each window, any order inside a window
        const reached = new Set([src]), hist = [];
        wins.forEach((W, k) => {
          const E = LS.filter(r => inWin(r, W, k === wins.length - 1));
          let ch = true; while (ch) { ch = false; E.forEach(r => { if (reached.has(r[0]) && !reached.has(r[1])) { reached.add(r[1]); ch = true; } if (reached.has(r[1]) && !reached.has(r[0])) { reached.add(r[0]); ch = true; } }); }
          hist.push(new Set(reached));
        });
        return hist;
      }
      function draw() {
        const w = +wS.value; $('#bs-w-wo').textContent = w;
        const wins = windows(w); kS.max = wins.length - 1; if (+kS.value > wins.length - 1) kS.value = wins.length - 1;
        const k = +kS.value; $('#bs-w-ko').textContent = `${k + 1} of ${wins.length}  [${wins[k][0]}, ${Math.min(T, wins[k][1])}${wins[k][1] >= T ? ']' : ')'}`;
        const src = srcS.value;
        // timeline
        const Wd = 900, H = 230, x0 = 34, x1 = 880, sx = v => x0 + v / T * (x1 - x0), sy = i => 22 + i * 30;
        const svg = el('svg', { viewBox: `0 0 ${Wd} ${H}`, width: Wd });
        wins.forEach(([a, b], kk) => { const r = el('rect', { x: sx(a), y: 6, width: sx(Math.min(T, b)) - sx(a), height: H - 36 }, svg); r.style.fill = kk === k ? tok('--mark-soft') : kk % 2 ? tok('--sunk') : 'transparent'; const l = el('line', { x1: sx(a), x2: sx(a), y1: 6, y2: H - 30 }, svg); l.style.stroke = tok('--ok'); l.style.strokeWidth = 1.2; });
        NV.forEach((v, i) => { el('text', { class: 'bs-txt', x: 10, y: sy(i) + 4, text: v }, svg); const l = el('line', { x1: x0, x2: x1, y1: sy(i), y2: sy(i) }, svg); l.style.stroke = tok('--line'); });
        LS.forEach(r => {
          const i = NV.indexOf(r[0]), j = NV.indexOf(r[1]); const ya = Math.min(sy(i), sy(j)), yb = Math.max(sy(i), sy(j));
          const bar = el('line', { x1: sx(r[2]), x2: sx(r[2]), y1: ya, y2: yb }, svg); bar.style.stroke = tok('--edge'); bar.style.strokeWidth = 2;
          [ya, yb].forEach(y => { const c = el('circle', { cx: sx(r[2]), cy: y, r: 3 }, svg); c.style.fill = tok('--edge'); });
          if (durC.checked) [ya, yb].forEach(y => { const s = el('line', { x1: sx(r[2]), x2: sx(r[2] + r[3]), y1: y, y2: y }, svg); s.style.stroke = tok('--node'); s.style.strokeWidth = 3; s.style.opacity = .8; });
        });
        for (let t = 0; t <= T; t += 2) el('text', { class: 'p-tick', x: sx(t), y: H - 12, 'text-anchor': 'middle', text: t }, svg);
        const tl = $('#bs-w-tl'); tl.innerHTML = ''; tl.appendChild(svg);
        // reachability
        const arr = earliest(src), hist = snapReach(src, wins);
        const endK = Math.min(T, wins[k][1]);
        const trueBy = new Set(NV.filter(v => arr[v] < endK || (k === wins.length - 1 && arr[v] <= T)));
        const snapBy = hist[k];
        const E = LS.filter(r => inWin(r, wins[k], k === wins.length - 1));
        const pairs = [...new Set(E.map(r => [r[0], r[1]].sort().join('')))];
        const gb = $('#bs-w-g'); gb.innerHTML = '';
        const pos = { a: [60, 50], b: [60, 170], c: [170, 110], d: [280, 170], e: [280, 50], f: [380, 110] };
        const g = MLG.graph(gb, { nodes: NV.map(v => ({ id: v, x: pos[v][0], y: pos[v][1] })), edges: pairs.map(p => ({ s: p[0], t: p[1] })) }, { width: 430, height: 220, r: 17, drag: false });
        g.svg.style.width = '400px';
        g.nodeStyle(n => ({ fill: trueBy.has(n.id) ? tok('--node') : snapBy.has(n.id) ? tok('--mark') : tok('--muted'), ring: n.id === src }));
        // overall comparison
        const trueAll = NV.filter(v => arr[v] < Infinity), snapAll = [...hist[hist.length - 1]];
        const spur = snapAll.filter(v => !trueAll.includes(v));
        const totalSnapEdges = wins.reduce((s, W, kk) => s + new Set(LS.filter(r => inWin(r, W, kk === wins.length - 1)).map(r => [r[0], r[1]].sort().join(''))).size, 0);
        $('#bs-w-read').textContent =
          `window ${k + 1}: snapshot G_${k + 1} has ${pairs.length} edge${pairs.length === 1 ? '' : 's'} {${pairs.join(', ')}}\n` +
          `${wins.length} snapshots hold ${totalSnapEdges} (window, pair) edges for 15 interactions${totalSnapEdges < 15 ? ' (repeats merged: lossy)' : ''}\n\n` +
          `from ${src}, time-respecting (link stream):\n  reachable {${trueAll.filter(v => v !== src).join(', ') || '∅'}}  earliest arrival ${trueAll.filter(v => v !== src).map(v => v + ':' + arr[v]).join(' ')}\n` +
          `from ${src}, through the snapshot sequence:\n  reachable {${snapAll.filter(v => v !== src).join(', ') || '∅'}}\n` +
          (spur.length ? `  spurious: {${spur.join(', ')}}  (needs links in the wrong time order inside one window)` : '  no spurious paths at this window size');
      }
      [wS, kS].forEach(s => s.addEventListener('input', draw)); [srcS, durC].forEach(s => s.addEventListener('change', draw));
      draw();
    })();
  },
  quiz: [
    { q: 'In $B$, row $u$ is <code>1 0 0 1 0 1</code> and row $v$ is <code>1 1 0 1 0 1</code>. What is $P_{u,v}$ in $P=BB^T$?', a: ['2', '3', '4', '6'], correct: 1, why: 'Multiply entrywise (AND) and sum: <code>1 0 0 1 0 1</code> → 3. $u$ and $v$ share three groups, so their projected edge has weight 3.' },
    { q: 'Why does the notes’ recipe set the diagonal of $P=BB^T$ to zero?', a: ['Because $P$ must be invertible', 'Because the diagonal is always negative', 'To make $P$ symmetric', 'Because $P_{u,u}$ is the number of groups $u$ belongs to, which would become a self-loop weight'], correct: 3, why: '$P_{u,u}=\\sum_c B_{u,c}^2$ is $u$’s bipartite degree. The projection is a graph on one node type without self-loops, so those entries are dropped. $P$ is symmetric either way.' },
    { q: 'A general multilayer network has layers with 5, 3 and 4 nodes. What is the shape of its supra-adjacency matrix?', a: ['$5\\times 5$ per layer, stored separately', '$15\\times 15$', '$12\\times 12$', '$60\\times 60$'], correct: 2, why: '$\\hat n=\\sum_\\alpha n_\\alpha = 5+3+4=12$. The diagonal blocks are $5\\times5$, $3\\times3$ and $4\\times4$; the off-diagonal blocks are rectangular.' },
    { q: 'In a multi-slice network with $M$ layers on $n$ replica nodes, which off-diagonal blocks of the supra-adjacency matrix are identity matrices?', a: ['Only $(\\alpha,\\alpha+1)$, the super-diagonal', 'All of them', 'Only $(\\alpha,\\alpha-1)$', 'None: multi-slice networks have no interlinks'], correct: 0, why: 'Interlinks connect $(i,\\alpha)$ only to $(i,\\alpha+1)$, the next time slice, so $\\mathcal A$ is block upper bi-diagonal. All off-diagonal blocks equal to $I$ is the multiplex.' },
    { q: 'Feed-forward loop with times $a\\to b$: 3, $a\\to c$: 2, $c\\to b$: 1. Is $c$ an intermediator?', a: ['Yes, the static path $a\\to c\\to b$ exists', 'No: $c\\to b$ happens before $a\\to c$, so no time-respecting path goes through $c$', 'Yes, because $a\\to b$ happens last', 'Only if durations are known'], correct: 1, why: 'A time-respecting path uses its edges in increasing time order. Here $c$ talks to $b$ at $t=1$ and only hears from $a$ at $t=2$. This is the notes’ third case, “late source”.' },
    { q: 'You turn a link stream into snapshots with a very large window. What typically goes wrong?', a: ['Some real time-respecting paths disappear', 'The snapshot graphs become directed', 'Nothing, larger windows are always more accurate', 'Paths that use links in the wrong time order look valid (spurious reachability), and repeated interactions merge'], correct: 3, why: 'Inside one snapshot all links are treated as simultaneous, so you can chain them in any order. In the explorer, from $f$ with window 12, $b$ becomes reachable although no time-respecting path reaches it.' },
    { q: 'What distinguishes a stream graph $(T,V,W,E)$ from a link stream?', a: ['A stream graph also records when each node is present ($W$); in a link stream $T_u=T$ for every node', 'A link stream has no timestamps', 'A stream graph must be directed', 'They are unrelated models'], correct: 0, why: 'Drop $W$ and every node exists all the time: that is the link stream. A stream graph additionally requires links to exist only while both endpoints are present.' },
    { q: 'How many hyperedges can an undirected hypergraph on $n$ nodes have at most (hyperedges of size $\\ge 2$, no repeats)?', a: ['$n(n-1)/2$', '$2^n$', '$2^n-n-1$', '$n^2$'], correct: 2, why: 'All subsets ($2^n$) minus the empty set and the $n$ singletons. That denominator makes hypergraph density astronomically small, an answer to exercise Q1 in the notes.' }
  ]
});
