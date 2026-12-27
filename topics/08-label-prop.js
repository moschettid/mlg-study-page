/* Label propagation: graph-based semi-supervised learning, Gaussian random fields, harmonic solution (L5–L6). */
MLG.page({
  id: 'label-prop',
  order: 8,
  part: 'Semi-supervised',
  title: 'Graph-based semi-supervised learning and label propagation',
  short: 'Label propagation',
  lectures: 'L5–L6',
  prereqs: ['tasks-tools', 'ml-toolbox'],
  blurb: 'How a handful of labels plus a lot of unlabelled data can classify everything: build a similarity graph, ask for labels that vary smoothly over it, and solve. You will see why the answer is a Laplacian linear system, why the iterative algorithm reaches it, and when the whole idea breaks.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Connect similar points into a graph. Keep the few known labels fixed, and let every other node take the average of its neighbours, again and again, until nothing changes. The result is the smoothest labelling that respects the known labels: the one with the lowest “energy” $f^\top L f$.</p></div>

<h2>Few labels, many points</h2>
<p class="prio core"><b>Core</b> The manifold / smoothness assumption is the basis of graph-based semi-supervised learning (L5).</p>
<p>Labels are expensive: someone has to read the paper, inspect the molecule, check the account. Raw data is cheap. <strong>Supervised</strong> learning uses only labelled examples. <strong>Unsupervised</strong> learning has no labels and looks for structure, such as clusters. <strong>Semi-supervised learning (SSL)</strong> uses both: few labels and many unlabelled examples. The textbook case is Cora, with 140 labelled nodes out of 2708.</p>
<p>How can a point <em>without</em> a label help? Take two labelled points and nothing else. Any sensible classifier draws the boundary halfway between them. Now add a few dozen unlabelled points. They say nothing about labels, but they show the <em>shape</em> of the data: two curved clouds. A boundary that cuts through a cloud now looks absurd.</p>
<div class="fig" id="lp-fig-why"><div class="figtitle">Two labels, forty points</div>
  <div class="controls">
    <button class="btn ghost on" type="button" id="lp-why-l">Labelled only</button>
    <button class="btn ghost" type="button" id="lp-why-u">Show unlabelled points</button>
    <button class="btn ghost" type="button" id="lp-why-nn">Classify: nearest labelled point</button>
    <button class="btn ghost" type="button" id="lp-why-g">Classify: follow the cloud</button>
  </div>
  <div class="stage" id="lp-why-stage"></div>
  <div class="readout" id="lp-why-read"></div>
  <p class="cap">Big ringed dots are the only labels (peach = class A, blue = class B). "Nearest labelled point" ignores the unlabelled data and cuts both moons in half. "Follow the cloud" runs the label propagation of this page on a 4-nearest-neighbour graph and gets every point right.</p>
</div>
<p>Behind this there is an assumption, which papers write in three closely related ways:</p>
<ul>
<li><strong>Smoothness assumption</strong>: if two points are close, their labels are probably the same. The label does not jump suddenly from one point to the next.</li>
<li><strong>Cluster assumption</strong>: points in the same cluster share a label. So the boundary should pass through the empty gaps, never through a dense region.</li>
<li><strong>Manifold assumption</strong>: high-dimensional data lie near a low-dimensional surface (a <em>manifold</em>), and “close” should be measured <em>along</em> that surface. In the figure the moons are 1-dimensional curves living in $\mathbb{R}^2$.</li>
</ul>
<div class="warn box"><div class="lbl">A strong assumption: the bomb in the notes</div><p>The notes draw “graph + manifold assumption” as a bomb. It can be read in two ways. A graph is a cheap stand-in for the manifold, so the combination is powerful. But if connected nodes do <em>not</em> tend to share a label, the same assumption is dangerous.</p></div>

<h2>The recipe: build a graph, then spread the labels</h2>
<div class="box"><div class="lbl">Label propagation in three lines</div><ol>
<li><strong>Start:</strong> a graph that joins similar points, and a few nodes with a known label.</li>
<li><strong>Average and reset:</strong> every node takes the average of its neighbours, then the labelled nodes go back to their given label. Repeat until nothing changes.</li>
<li><strong>Read the answer:</strong> each unlabelled node now has a score for each class. Take the class with the largest score.</li>
</ol><p>So nothing like a formula of the features is learned. You get one answer per node, and only for the nodes that were in the graph.</p></div>
<p>The data are $D = X_L \cup X_U$. The labelled points $X_L$ have labels $y_i \in Y_C=\{\ell_1,\dots,\ell_c\}$. The unlabelled points $X_U$ are many more: $|X_L| \ll |X_U|$. We want a classifier $f: D \to Y_C$. <strong>Graph-based SSL (GSSL)</strong> finds it in two steps:</p>
<ol>
<li><strong>Graph construction.</strong> Make a (weighted) similarity graph with one node per point $x_i\in D$. Nodes joined by heavy edges should end up with the same label. Often the graph is simply given and unweighted, like a citation or a social network.</li>
<li><strong>Label inference.</strong> Let label information flow through the graph, from labelled to unlabelled nodes.</li>
</ol>

<h3>The answer is a table, not a function</h3>
<p class="prio core"><b>Core</b> Transductive vs inductive: it returns in almost every later topic (L5, L6).</p>
<p>In label propagation, $f$ is a <strong>lookup table</strong> with one row per node. Want the label of node 7? Read row 7. A new node has no row, so there is nothing to read. Methods like this are called transductive:</p>
<div class="tbl"><table>
<tr><th>Setting</th><th>What you learn</th><th>A new point arrives…</th></tr>
<tr><td><strong>Transductive</strong></td><td>labels for exactly the unlabelled points $X_U$ you were given</td><td>no answer: add it to the graph and solve again</td></tr>
<tr><td><strong>Inductive</strong></td><td>a function $f:\mathcal{X}\to Y_C$ defined on the whole input space</td><td>evaluate $f(x_{\text{new}})$ directly</td></tr>
</table></div>
<p>Transductive methods fit a <em>closed world</em>, where every node is known from the start. Label propagation and label spreading (<a href="#label-spreading">next page</a>) are transductive. Manifold regularisation, also on the next page, is inductive.</p>

<h2>Step 1: building the graph</h2>
<p class="prio know"><b>Know the idea</b> In this course the graph is usually given. $b$-matching and the LLR formula are details, so they are folded (L5).</p>
<p>If you only have feature vectors, you need a distance $d(x_u,x_v)$ and two decisions: <strong>which pairs to link</strong> (edge generation) and <strong>how strongly</strong> (weight assignment). The result is a simple undirected graph $G=(V,E,w)$.</p>
<div class="idea box"><div class="lbl">A recipe if you have no graph</div><p>Start from <strong>mutual kNN</strong> with <strong>Gaussian weights</strong>, and raise $k$ until the graph is connected.</p></div>
<h3>Which pairs to link</h3>
<div class="tbl"><table>
<tr><th>Graph</th><th>Rule</th><th>What to expect</th></tr>
<tr><td><strong>kNN</strong></td><td>each point picks its $k$ nearest points. Keep an edge if <em>either</em> endpoint picked the other</td><td>every degree is at least $k$; popular points become hubs</td></tr>
<tr><td><strong>Mutual kNN</strong></td><td>keep the edge only if <em>both</em> endpoints picked each other</td><td>every degree is at most $k$, so no hubs. It can disconnect the graph; one repair is to add a minimum spanning tree</td></tr>
<tr><td><strong>ε-neighbourhood</strong></td><td>link every pair closer than a fixed distance ε</td><td>no control of the degrees; often disconnected, with isolated points in sparse regions</td></tr>
</table></div>
<p><strong>Being a nearest neighbour is not symmetric.</strong> Take three points on a line, at positions $0$, $1$ and $1.5$, with $k=1$. The point at $0$ picks the point at $1$. But the point at $1$ picks the one at $1.5$, which is closer. The kNN graph keeps both edges, so the middle point has degree 2: a kNN graph is <strong>not</strong> $k$-regular. Mutual kNN drops the edge between $0$ and $1$, and the point at $0$ is left alone.</p>
<p>The example shows the two things that can go wrong for the next step:</p>
<ul>
<li><strong>Hubs</strong> dominate the diffusion, because they speak to many nodes. Every point should count about equally.</li>
<li><strong>Isolated pieces</strong> are cut off: <span class="hl">a component without a labelled node never receives a label</span>.</li>
</ul>
<h3>How strongly</h3>
<p>The standard choice is the <strong>Gaussian (RBF) kernel</strong>, which turns a distance into a similarity between 0 and 1:</p>
<div class="formula">$$w_{uv}=\exp\!\Big(-\frac{\lVert x_u-x_v\rVert^2}{2\sigma^2}\Big)$$</div>
<p>The weight is 1 when the points coincide and falls quickly as they move apart. With $\sigma=1$:</p>
<div class="tbl"><table>
<tr><th>distance</th><th>0</th><th>1</th><th>2</th><th>3</th></tr>
<tr><td>weight</td><td>1</td><td>0.61</td><td>0.14</td><td>0.01</td></tr>
</table></div>
<p>The width $\sigma$ decides what counts as “close”. With a small $\sigma$, only very near points have a real weight. With a large $\sigma$, all the edges weigh almost the same. (The notes write $d(x_u,x_v)$ in the exponent: read it as the squared Euclidean distance.)</p>
<p>Two other options have a name you should recognise. <strong>b-matching</strong> chooses the edges so that every node has degree exactly $b$. <strong>Locally linear reconstruction (LLR)</strong> chooses the weights so that each point is rebuilt as a combination of its neighbours.</p>
<details class="think"><summary><span>The rules in symbols, b-matching and LLR</span></summary><div>
<p><strong>The neighbourhoods.</strong> For kNN, $N(v)=\{u \mid x_u\in kNN(x_v)\}$. Mutual kNN keeps $(u,v)$ only if $v\in N(u)$ and $u\in N(v)$. For the ε-graph, $N(v)=\{u \mid d(x_v,x_u)\le\varepsilon\}$.</p>
<p><strong>b-matching</strong> is the cheapest graph in which every node has degree exactly $b$. It is regular by construction, but you must solve an optimisation problem. $a_{uv}=1$ if the edge is chosen, and $d_{uv}$ is its cost, the distance (the notes write it $w_{uv}$):</p>
<div class="formula">$$\min_{a\in\{0,1\}^{n\times n}} \sum_{u,v} a_{uv}\,d_{uv}\quad \text{s.t.}\quad \sum_v a_{uv}=b\ \ \forall u,\quad a_{uv}=a_{vu},\quad a_{uu}=0$$</div>
<p><strong>LLR.</strong> Find the weights that rebuild each point best:</p>
<div class="formula">$$\min_W \sum_{u\in V}\Big\lVert x_u-\sum_{v\in N(u)}W_{uv}\,x_v\Big\rVert^2$$</div>
<p>usually with $\sum_v W_{uv}=1$. The same trick returns in LLE on the <a href="#embed-factor">embeddings page</a>.</p>
</div></details>
<div class="fig" id="lp-fig-build"><div class="figtitle">Graph construction sandbox</div>
  <div class="controls">
    <label>method <select id="lp-b-mode"><option value="knn">kNN (symmetrised)</option><option value="mknn">mutual kNN</option><option value="eps">ε-neighbourhood</option></select></label>
    <label>k <input type="range" id="lp-b-k" min="1" max="10" step="1" value="4"><output id="lp-b-ko">4</output></label>
    <label>ε <input type="range" id="lp-b-e" min="0.1" max="1" step="0.05" value="0.35"><output id="lp-b-eo">0.35</output></label>
    <label>σ <input type="range" id="lp-b-s" min="0.1" max="1.5" step="0.05" value="0.4"><output id="lp-b-so">0.40</output></label>
  </div>
  <div class="stage" id="lp-b-stage"></div>
  <div class="readout" id="lp-b-read"></div>
  <p class="cap">Edge thickness is the Gaussian weight. The ringed node has the largest degree. Try kNN with k = 1 (many pieces), k = 4 (two clean moons), k = 10 (edges jump between moons). Switch to mutual kNN at the same k and watch hubs disappear and pieces split off. With ε below 0.3 isolated points appear. The label propagation figure further down uses whatever graph you build here.</p>
</div>

<h2>Step 2: what makes a labelling good?</h2>
<p class="prio core"><b>Core</b> It links L5 and L6. Remember why the unsupervised term disappears.</p>
<p>As always, we write a <strong>loss</strong>, a number that says how bad an answer is, and minimise it (see the <a href="#ml-toolbox">ML toolbox</a>). A good labelling should satisfy several wishes at once, so the general loss is a sum of three parts:</p>
<div class="formula">$$\mathcal{L}(f)=\underbrace{\mathcal{L}_S(f,X_L)}_{\text{supervised}}+\lambda\,\underbrace{\mathcal{L}_U(f,X_U)}_{\text{unsupervised}}+\mu\,\underbrace{\mathcal{L}_R(f,D)}_{\text{regularisation}}$$</div>
<div class="tbl"><table>
<tr><th>Part</th><th>The question it asks</th><th>Looks at</th></tr>
<tr><td>$\mathcal{L}_S$ supervised</td><td>Do the predictions agree with the <strong>known labels</strong>?</td><td>labelled points only</td></tr>
<tr><td>$\mathcal{L}_U$ unsupervised</td><td>Do the predictions fit the <strong>structure</strong> of the unlabelled data?</td><td>unlabelled points only</td></tr>
<tr><td>$\mathcal{L}_R$ regularisation</td><td>Do <strong>neighbours</strong> get similar predictions?</td><td>all points; never uses a label</td></tr>
</table></div>
<p>$\lambda$ and $\mu$ are numbers you choose. They say how much the second and third parts count.</p>
<p><strong>Why the unsupervised part disappears.</strong> Look at the last row. The regulariser covers <em>all</em> the points, so also the unlabelled ones, and it needs no labels. It already does the unsupervised job. So we can set $\lambda=0$, and two parts remain:</p>
<div class="formula">$$\mathcal{L}(f)=\underbrace{\sum_{(x_v,y_v)\in X_L}\mathcal{L}_S\big(f(x_v),y_v\big)}_{\text{fit the labels}}+\mu\,\underbrace{\mathcal{L}_R(f,D)}_{\text{stay smooth}}$$</div>
<p>The two parts can disagree, and $\mu$ is the referee. With $\mu=0$ only the known labels count, and the other nodes may take any value. With a huge $\mu$ only smoothness counts, and the best answer is almost the same value everywhere in each connected piece.</p>
<p><strong>What “regularisation” means.</strong> Many answers fit the few known labels equally well. A regulariser adds a preference among them. The ordinary one in machine learning, $\lambda\lVert\theta\rVert^2$, prefers models with small weights $\theta$. This one prefers <em>predictions that are smooth over the graph</em>. Both express a belief about what a good answer looks like.</p>
<p>Label inference methods come in two families. <strong>Graph regularisation</strong> chooses an $\mathcal{L}_R$ that rewards agreement across edges (this page and the next). <strong>Graph embedding</strong> first maps the nodes into $\mathbb{R}^d$, where class boundaries are easier to find (the <a href="#embed-factor">embedding pages</a>).</p>

<h2>Smooth means low energy</h2>
<p class="prio core"><b>Core</b> Energy and $f^\top Lf$ are core: remember “Laplacian = smoothness”. The probabilistic view is “know the idea” (L6).</p>
<p>We need a number that says how smooth a labelling is. Take two classes and give each node a real score $f_u$: near 1 means “class B”, near 0 means “class A”. Then <strong>every edge pays the squared difference of its two endpoints</strong>:</p>
<div class="formula">$$\mathcal{L}_R(G,f)=E(G,f)=\frac12\sum_{u,v\in V}A_{uv}\,(f_u-f_v)^2$$</div>
<p>The $\frac12$ is there because the sum meets each edge twice, as $(u,v)$ and as $(v,u)$. This <strong>quadratic energy</strong> is the regulariser of the <strong>Gaussian random field (GRF)</strong> method of Zhu and Ghahramani. It is zero when $f$ is constant on every connected component, and grows with every disagreement, above all across heavy edges.</p>
<p><strong>Example.</strong> On the path $a - b - c$:</p>
<ul>
<li>$f=(1,0,0)$: one edge disagrees, by 1. $E=1$.</li>
<li>$f=(1,\tfrac12,0)$: both edges disagree, by $\tfrac12$. $E=\tfrac14+\tfrac14=\tfrac12$.</li>
</ul>
<p>Because the cost is squared, <span class="hl">many small steps are cheaper than one big jump</span>. This is why the solution will change gradually along the graph.</p>
<div class="fig" id="lp-fig-energy"><div class="figtitle">Feel the energy</div>
  <div class="controls">
    <label>graph <select id="lp-en-g"><option value="homo">homophilic (two groups, one bridge)</option><option value="hetero">heterophilic (edges only across groups)</option></select></label>
    <button class="btn ghost" type="button" id="lp-en-true">true labels</button>
    <button class="btn ghost" type="button" id="lp-en-zero">all 0</button>
    <button class="btn ghost" type="button" id="lp-en-rand">random</button>
  </div>
  <div class="stage" id="lp-en-stage"></div>
  <div class="readout" id="lp-en-read"></div>
  <p class="cap">Click a node to flip its value between 0 (peach) and 1 (blue). Highlighted edges join a 0 to a 1, and each costs 1. On the homophilic graph the true labels cost only 1. On the heterophilic graph the true labels cost the maximum: every edge disagrees, so a method that minimises energy is pushed towards the wrong answer.</p>
</div>
<p>The same energy has a compact matrix form:</p>
<div class="formula">$$\boxed{\;\mathcal{L}_R(G,f)=f^\top L f,\qquad L=D-A\;}$$</div>
<p>$f=(f_1,\dots,f_n)^\top\in\mathbb{R}^n$ holds the scores of the $n=|V|$ nodes, $D=\mathrm{diag}(K(1),\dots,K(n))$ holds the degrees, and $L$ is the <strong>combinatorial</strong> (or <strong>unnormalised</strong>) <strong>graph Laplacian</strong>. With weights, replace $A$ by $W$ and use weighted degrees.</p>
<p><strong>Why this matrix measures smoothness.</strong> Multiply $L$ by $f$ and read one entry:</p>
<div class="formula">$$(Lf)_u=K(u)\,f_u-\sum_{v\in N(u)}f_v=\sum_{v\in N(u)}(f_u-f_v)$$</div>
<p>It says how far node $u$ is from its neighbours, all together. If $u$ equals the average of its neighbours, the entry is 0. On the path $a-b-c$ with $f=(1,0,0)$ you get $Lf=(1,-1,0)$: $a$ is above its neighbour, $b$ is below its neighbours, $c$ agrees. Then $f^\top Lf=1\cdot1+0\cdot(-1)+0\cdot0=1$, the energy found before.</p>
<p>If you remember one thing: <strong>the Laplacian measures how much $f$ changes across the edges</strong>.</p>
<details class="think"><summary><span>Why the two forms are equal</span></summary><div>
<p>Expand the square, then use $\sum_v A_{uv}=K(u)$ and the symmetry of $A$:</p>
<div class="formula">$$E=\tfrac12\sum_u K(u)f_u^2-\sum_{u,v}A_{uv}f_uf_v+\tfrac12\sum_v K(v)f_v^2 = f^\top Df-f^\top Af=f^\top(D-A)f$$</div>
</div></details>
<div class="warn box"><div class="lbl">Homophily is an assumption</div><p>Minimising $E$ copies labels along edges. That helps when the graph is <strong>homophilic</strong> for the label you want: friends share interests, papers cite papers on the same topic. It hurts on <strong>heterophilic</strong> graphs: buyers link to sellers, proteins bind to different kinds of proteins. Always ask whether neighbours tend to share the label you want to predict.</p></div>
<h3>The probabilistic view</h3>
<p>Imagine writing down <strong>every possible lookup table</strong> and giving each one a probability. A smooth table is plausible, a table full of jumps is not. So: low energy, high probability.</p>
<div class="formula">$$p(f)\propto e^{-\beta E(G,f)},\qquad \beta>0$$</div>
<p>The symbol $\propto$ means “proportional to”: we only compare tables with each other. The minus sign makes a high energy unlikely, and $\beta$ says how strict we are. With $\beta=1$, the two labellings of the path above get $e^{-1}\approx0.37$ for $E=1$ and $e^{-1/2}\approx0.61$ for $E=\tfrac12$. The smoother one is about 1.6 times more probable.</p>
<p>Since $E$ is quadratic, this is a Gaussian (hence the name of the method): a bell over the space of all tables. The graph decides where the bell sits, and the best labelling is its peak. So <span class="hl">“most probable” and “lowest energy” are the same thing</span>.</p>
<p>All this needs $f$ to be continuous, not just 0 or 1. The trick is the one of logistic regression: work with real scores, so that you can take derivatives, and choose the class only at the end.</p>
<details class="think"><summary><span>With no labels at all, what minimises $f^\top L f$?</span></summary><div><p>Any $f$ that is constant on each connected component gives energy $0$, since $L\mathbb{1}=0$. So the energy alone gives a useless answer. The labels make the problem interesting: they fix some values, and the energy decides how the others fill the space between them.</p></div></details>

<h2>Fix the labels, minimise the rest</h2>
<p class="prio core"><b>Core</b> Clamping. For the closed form, know how to read it; the block algebra is a detail (L6).</p>
<p>What happens to the labelled nodes? <strong>Nothing: they are never changed.</strong> Their labels are treated as observed facts, and we fix them. This is called <strong>clamping</strong>. So the two parts of the loss are handled in two different ways:</p>
<ul>
<li><strong>fit the labels</strong> becomes a rule that cannot be broken: $f_u=y_u$ on every labelled node;</li>
<li><strong>stay smooth</strong> is what we minimise, and only the values of the <em>unlabelled</em> nodes can move.</li>
</ul>
<p>Write the labelled nodes first, so that $f=\begin{bmatrix} y_L\\ f_U\end{bmatrix}$. We look for the most probable $f_U$ given the labels, which is the one with the lowest energy:</p>
<div class="formula">$$f_U^*=\arg\max_{f_U}P(f_U\mid f_L=y_L)\iff f_U^*=\arg\min_{f_U}E(f_U;y_L)$$</div>

<h3>What the solution means</h3>
<p>Look at one unlabelled node $u$, with its neighbours held still. Which value makes its edges cheapest? The <strong>average of the neighbours</strong>. If one neighbour says 1 and the other says 0, the cheapest value is $\tfrac12$. At the minimum this must be true at every unlabelled node at the same time:</p>
<div class="formula">$$f_u=\frac{1}{K(u)}\sum_{v\in N(u)}A_{uv}\,f_v\qquad\text{for every unlabelled }u$$</div>
<p>A function with this property is called <strong>harmonic</strong>, so $f_U^*$ is called the <strong>harmonic solution</strong>. “Harmonic” means nothing more than “each free node is the average of its neighbours”.</p>
<p><strong>Example.</strong> On the path $a-b-c-d$, clamp $f_a=1$ and $f_d=0$. The two conditions are $f_b=\frac{1+f_c}{2}$ and $f_c=\frac{f_b+0}{2}$. Solve them: $f_b=\tfrac23$ and $f_c=\tfrac13$. The values go down in equal steps, $1,\tfrac23,\tfrac13,0$, like voltages along a chain of equal resistors.</p>
<p>Two consequences help you read any result:</p>
<ul>
<li>All values stay between the smallest and the largest label, because an average never leaves the range of the numbers it averages.</li>
<li>$f_u$ is a probability: start a random walk at $u$, and $f_u$ is the chance that it meets a class-B label before a class-A one. In the example, $b$ is closer to $a$, so it gets $\tfrac23$.</li>
</ul>

<h3>The closed formula</h3>
<p>All those averages together form one linear system. Its solution is</p>
<div class="formula">$$\boxed{\;f_U^*=(D_{UU}-A_{UU})^{-1}A_{UL}\,y_L\;}$$</div>
<p>The index $UL$ means “rows of unlabelled nodes, columns of labelled nodes”, and similarly for $UU$. Read the formula <strong>from right to left</strong>, and follow it on the path $a-b-c-d$ with $f_a=1$ and $f_d=0$:</p>
<ol>
<li><strong>$y_L$: the known labels.</strong> Here $1$ for $a$ and $0$ for $d$.</li>
<li><strong>$A_{UL}\,y_L$: cross the boundary.</strong> Each unlabelled node adds up the labels it touches directly. Node $b$ touches $a$ and gets $1$; node $c$ touches $d$ and gets $0$.</li>
<li><strong>The inverse: spread inside the unlabelled part.</strong> What entered at $b$ also travels between $b$ and $c$, back and forth, and gets weaker at each step. Here the inverse is $\frac13\begin{bmatrix}2&1\\1&2\end{bmatrix}$. So the $1$ that entered at $b$ gives $\tfrac23$ to $b$ and $\tfrac13$ to $c$, the same values as before.</li>
</ol>
<details class="think"><summary><span>The derivation, block by block</span></summary><div>
<p>Split $L$ into labelled and unlabelled blocks and expand:</p>
<div class="formula">$$E=\begin{bmatrix} y_L\\ f_U\end{bmatrix}^{\!\top}\begin{bmatrix}L_{LL}&L_{LU}\\ L_{UL}&L_{UU}\end{bmatrix}\begin{bmatrix} y_L\\ f_U\end{bmatrix}=\underbrace{y_L^\top L_{LL}y_L}_{\text{constant}}+2f_U^\top L_{UL}y_L+f_U^\top L_{UU}f_U$$</div>
<p>This is a convex quadratic in $f_U$, so set the gradient to zero:</p>
<div class="formula">$$\nabla_{f_U}E=2L_{UL}\,y_L+2L_{UU}\,f_U=0\quad\Longrightarrow\quad f_U^*=-L_{UU}^{-1}L_{UL}\,y_L$$</div>
<p>Off the diagonal $L=-A$, so $L_{UL}=-A_{UL}$ and $L_{UU}=D_{UU}-A_{UU}$. That is the boxed formula. Read row by row, it says $K(u)f_u=\sum_v A_{uv}f_v$: the average rule again.</p>
<p><strong>Check on the path</strong> $a-b-c-d$: $L_{UU}=\begin{bmatrix}2&-1\\-1&2\end{bmatrix}$ and $A_{UL}y_L=\begin{bmatrix}1\\0\end{bmatrix}$ give $f_b=\tfrac23$, $f_c=\tfrac13$.</p>
<p><strong>Slip in the notes.</strong> In the gradient they write “$2U_{UL}\,y_L$”. It should be $2L_{UL}\,y_L$, the off-diagonal block of the Laplacian. Their final formula is correct.</p>
</div></details>
<details class="think"><summary><span>When does the inverse exist?</span></summary><div><p>When every connected component contains at least one labelled node. Then $L_{UU}=D_{UU}-A_{UU}$ is positive definite. If a component has no label, you can add a constant to $f$ on it without changing $E$, so there is no unique answer and $L_{UU}$ is singular.</p></div></details>

<h2>The algorithm: average, then clamp</h2>
<p class="prio core"><b>Core</b> The pseudo-code, then the code line by line (L6).</p>
<p>You do not need to invert a matrix. The solution says “each node is the average of its neighbours”, so just do it repeatedly. Each round has two moves:</p>
<ol>
<li><strong>Propagate</strong>: every node takes the average of its neighbours.</li>
<li><strong>Clamp</strong>: the labelled nodes go back to their given label. Move 1 touched them too, but this undoes it at once, so they give information and never change.</li>
</ol>
<pre><code>Algorithm 1  Framework of LP-based methods
Data:   similarity graph G(V,E) with weight matrix W,
        propagation matrix P, label matrix Y_l
Result: predicted label f(x_i) for every node i
Initialise soft label matrix F(0) = (Y_l, O)
repeat
    F(t+1)   &lt;- P F(t)          # propagate
    F_l(t+1) &lt;- Y_l             # clamp the labelled rows
    t &lt;- t+1
until F(t) converges to F*
f(x_i) = argmax_j F*_ij</code></pre>
<ul>
<li><strong>$P=D^{-1}A$ is the averaging matrix.</strong> Multiplying by it gives each node the average of its neighbours: $f_i^{t+1}=\frac{1}{K(i)}\sum_j A_{ij}f_j^t$. Its entry $P_{ij}$ is also the probability of going from $i$ to $j$ when you choose one neighbour uniformly at random.</li>
<li><strong>$F$ holds the scores</strong>: one row per node and one column per class ($c$ columns). The known labels $Y_l$ are <strong>one-hot</strong>: a 1 in the column of the right class, 0 elsewhere. So more than two classes need no extra work.</li>
<li><strong>Rows may sum to less than 1</strong> before convergence: a row holds the label mass that has arrived so far.</li>
<li><strong>The class is chosen only at the end</strong>: the column with the largest score in the row. This is the argmax.</li>
</ul>
<p><strong>Example.</strong> The path again, with $f_a=1$ and $f_d=0$ clamped and the other two starting at 0. At step 1, $f_b=\frac{1+0}{2}=0.5$. At step 2, $f_c=\frac{0.5+0}{2}=0.25$: the information from $a$ needs two steps to reach $c$.</p>
<div class="tbl"><table>
<tr><th>step $t$</th><th>0</th><th>1</th><th>2</th><th>3</th><th>4</th><th>…</th><th>limit</th></tr>
<tr><td>$f_b$</td><td>0</td><td>0.5</td><td>0.5</td><td>0.625</td><td>0.625</td><td>…</td><td>$\tfrac23$</td></tr>
<tr><td>$f_c$</td><td>0</td><td>0</td><td>0.25</td><td>0.25</td><td>0.3125</td><td>…</td><td>$\tfrac13$</td></tr>
</table></div>
<p>It approaches the harmonic solution, where one more step changes nothing. In the words of the notes, the closed form is a <strong>fixed point</strong> of the algorithm.</p>
<div class="fig" id="lp-fig-run"><div class="figtitle">Label propagation, step by step</div>
  <div class="controls">
    <button class="btn" type="button" id="lp-r-step">Step</button>
    <button class="btn ghost" type="button" id="lp-r-run">Run to convergence</button>
    <button class="btn ghost" type="button" id="lp-r-cf">Jump to closed form</button>
    <button class="btn ghost" type="button" id="lp-r-reset">Reset</button>
  </div>
  <div class="stage" id="lp-r-stage"></div>
  <div class="readout" id="lp-r-read"></div>
  <p class="cap">Same points and graph as the sandbox above. Click any node to cycle it through unlabelled → class A → class B (2–4 labels work well). Grey nodes have received no label mass yet; colour strength shows how much has arrived. Notice how slowly mass travels along the thin moons: the change per step shrinks geometrically, but with a small rate. "Jump to closed form" solves the linear system of the previous section directly; one more Step then changes nothing. Build an ε-graph with isolated pieces and those pieces stay grey forever.</p>
</div>
<p>On Cora, the runs in the lecture gave a micro-F1 (here simply the fraction of nodes classified correctly) of about <strong>0.83</strong> on Planetoid, the standard split of this dataset, and about <strong>0.86</strong> on a stratified split, where every class keeps its proportion. Feature engineering had given about 0.5, on other splits, so this is only a rough comparison. A useful <strong>sanity check</strong>: predict on the training nodes. With clamping the score must be exactly 1; if not, there is a bug.</p>
<details class="think"><summary><span>The method in NumPy</span></summary><div>
<pre><code>import numpy as np
from sklearn.neighbors import kneighbors_graph

W = kneighbors_graph(X, n_neighbors=5, mode='distance')           # step 1: kNN graph
W.data = np.exp(-W.data**2 / (2 * sigma**2))                      # Gaussian weights
W = W.maximum(W.T).toarray()                                      # symmetrise (union)
Lap = np.diag(W.sum(1)) - W                                       # L = D - W

Y_L = np.eye(C)[y[lab]]                                           # one-hot labels, shape (l, C)
F_U = np.linalg.solve(Lap[np.ix_(unl, unl)], W[np.ix_(unl, lab)] @ Y_L)   # closed form
pred = F_U.argmax(1)

P = W / W.sum(1, keepdims=True)                                   # or iterate: P = D^-1 W
F = np.zeros((len(X), C)); F[lab] = Y_L
for t in range(1000):
    F = P @ F; F[lab] = Y_L                                       # propagate, then clamp</code></pre>
<p>For a graph given as an edge list (Cora in PyG), build a sparse $W$ and use a sparse solver instead of the dense <code>solve</code>. scikit-learn ships the method as <code>sklearn.semi_supervised.LabelPropagation</code> (kernel <code>'rbf'</code> or <code>'knn'</code>).</p>
</div></details>

<h2>Why it converges: two roads to the same place</h2>
<p class="prio know"><b>Know the idea</b> Know the plan of the proof. The one part to really know is the geometric series of matrices, because it returns for label spreading and Katz (L6).</p>
<ul>
<li><strong>Road 1, minimise a loss</strong>: energy → derivative → closed formula.</li>
<li><strong>Road 2, run the algorithm</strong>: repeat until nothing changes → fixed point.</li>
</ul>
<p>The proof shows that both roads end at the same $f_U^*$. Why bother? The closed formula needs the inverse of a large matrix, which is expensive. The iteration avoids it.</p>
<p><strong>What one step does.</strong> The labelled rows are overwritten in each round, so follow only the unlabelled ones. A node hears from two sides:</p>
<div class="formula">$$f_U^{t+1}=\underbrace{P_{UU}\,f_U^t}_{\text{from unlabelled neighbours}}+\underbrace{P_{UL}\,y_L}_{\text{from labelled neighbours}}$$</div>
<p>The second term is the same at every step: a constant supply of fresh label information. The first term passes on what the unlabelled nodes already had. So after many steps the scores contain two things: what is left of the starting values, and all the supplies received so far. The proof has one part for each.</p>
<p><strong>Part 1: the start is forgotten.</strong> The starting values get multiplied by $P_{UU}$ at every step, so we need $P_{UU}^t\to0$. Think of a random walk that stops when it meets a labelled node. Entry $(i,j)$ of $P_{UU}^t$ is the probability that a walk from $i$ is at $j$ after $t$ steps <em>and has not stopped yet</em>. If a label can be reached from everywhere, no walk can avoid the labels forever, so this probability goes to zero.</p>
<p>In matrix words: each row of $P$ sums to 1, but $P_{UU}$ has lost the columns of the labelled nodes, so its rows sum to 1 or less. Such a matrix is called <strong>substochastic</strong>. Some mass leaks out towards the labels at every step.</p>
<p><strong>Part 2: the supplies add up to a finite total.</strong> The supply that arrived $i$ steps ago has been multiplied $i$ times by $P_{UU}$, so old supplies count less and less. We have to add infinitely many terms that shrink. For numbers you know the answer: $1+\tfrac12+\tfrac14+\dots=2$, and in general $1+x+x^2+\dots=\frac{1}{1-x}$ for $|x|\lt 1$. The same is true for matrices. The notes call it R1; its usual name is the <strong>Neumann series</strong>:</p>
<div class="formula">$$\boxed{\;\sum_{i=0}^{\infty}X^i=(I-X)^{-1}\qquad\text{if }\rho(X)\lt 1\;}$$</div>
<p>Here $\rho(X)=\max|\lambda_i(X)|$ is the <strong>spectral radius</strong>, the largest eigenvalue in absolute value. It plays the role of $|x|$: below 1, multiplying by $X$ again and again makes everything fade. Remember this series, because it returns for label spreading and Katz. <span class="hl">An inverse of the form $(I-X)^{-1}$ means “add up the effect of all the steps”</span>.</p>
<p>If every component contains a label, $\rho(P_{UU})\lt1$. The start disappears, the supplies add up to $(I-P_{UU})^{-1}P_{UL}\,y_L$, and this is exactly the closed formula $f_U^*$ of the previous section.</p>
<p><strong>On the path</strong>, node $a$ supplies $\tfrac12$ to $b$ at every step. Follow one supply. It is halved each time it moves, and it alternates between $b$ and $c$:</p>
<div class="tbl"><table>
<tr><th>age of the supply</th><th>0</th><th>1</th><th>2</th><th>3</th><th>…</th><th>total</th></tr>
<tr><td>at $b$</td><td>$\tfrac12$</td><td>0</td><td>$\tfrac18$</td><td>0</td><td>…</td><td>$\tfrac23$</td></tr>
<tr><td>at $c$</td><td>0</td><td>$\tfrac14$</td><td>0</td><td>$\tfrac1{16}$</td><td>…</td><td>$\tfrac13$</td></tr>
</table></div>
<div class="fig wide" id="lp-fig-conv"><div class="figtitle">Watching P<sub>UU</sub><sup>t</sup> fade</div>
  <div class="controls">
    <label>power t <input type="range" id="lp-c-t" min="0" max="40" step="1" value="1"><output id="lp-c-to">1</output></label>
  </div>
  <div class="row"><div class="stage" id="lp-c-g"></div><div class="stage" id="lp-c-m"></div></div>
  <div class="readout" id="lp-c-read"></div>
  <p class="cap">The friends graph: Ann is labelled class A, Hal class B, the other six are unlabelled. The heatmap is P<sub>UU</sub><sup>t</sup> with its row sums in the last column; node colours and badges show F<sup>t</sup> after t steps from F<sup>0</sup> = 0. At t = 1 Fay's row sums to exactly 1, since none of her neighbours is labelled. From t = 2 every row sum is below 1 and they shrink geometrically, at the rate of the spectral radius ρ(P<sub>UU</sub>).</p>
</div>
<details class="think"><summary><span>The proof in detail, and two slips in the notes</span></summary><div>
<p><strong>The blocks.</strong></p>
<div class="formula">$$Pf=\begin{bmatrix}P_{LL}f_L+P_{LU}f_U\\ P_{UL}f_L+P_{UU}f_U\end{bmatrix}\ \Longrightarrow\ f_U^{t+1}=P_{UU}f_U^t+P_{UL}\,y_L$$</div>
<p><strong>Unrolling.</strong> Repeat the step $t$ times:</p>
<div class="formula">$$f_U^{t}=\underbrace{P_{UU}^{t}\,f_U^0}_{\text{what is left of the start}}+\underbrace{\Big(\sum_{i=0}^{t-1}P_{UU}^{i}\Big)P_{UL}\,y_L}_{\text{all the label information received}}$$</div>
<p><strong>The limit.</strong> The first term vanishes and R1 gives the second:</p>
<div class="formula">$$f_U^{\infty}=(I-P_{UU})^{-1}P_{UL}\,y_L=(D_{UU}-A_{UU})^{-1}A_{UL}\,y_L=f_U^*$$</div>
<p><strong>On the path</strong>, $P_{UU}=\begin{bmatrix}0&\frac12\\\frac12&0\end{bmatrix}$. Every step halves the row sums, so they are $1,\tfrac12,\tfrac14,\dots\to0$.</p>
<p><strong>The powers.</strong> Row $i$ of $P_{UU}$ sums to $1-(\text{fraction of } i\text{'s edge weight going to labelled nodes})\le 1$. If every row summed to at most $\gamma \lt 1$, then by induction</p>
<div class="formula">$$\sum_j\big(P_{UU}^t\big)_{ij}=\sum_k\big(P_{UU}^{t-1}\big)_{ik}\sum_j\big(P_{UU}\big)_{kj}\le\gamma\sum_k\big(P_{UU}^{t-1}\big)_{ik}\le\gamma^t\ \xrightarrow{t\to\infty}\ 0.$$</div>
<p><strong>Slip 1.</strong> The notes end this line with “$\le\gamma^n$”. The exponent is the number of steps: $\gamma^t$.</p>
<p><strong>Slip 2.</strong> “Every row sums to at most $\gamma \lt 1$” holds only if every unlabelled node touches a labelled one. Fay in the figure does not. The repair: let every component contain a label, and let $r$ be the largest distance from an unlabelled node to a labelled one. After $r$ steps every row has leaked some mass, so $P_{UU}^r$ has row sums $\le\gamma_r \lt 1$, and $P_{UU}^{rt}$ has row sums $\le\gamma_r^t\to0$.</p>
<p><strong>The condition for R1.</strong> It needs the spectral radius (largest $|\lambda|$) below 1, not just the largest eigenvalue. Then $I-X$ is automatically invertible.</p>
<p><strong>The two formulas are equal.</strong> Use $P_{UU}=D_{UU}^{-1}A_{UU}$, $P_{UL}=D_{UU}^{-1}A_{UL}$ and $(AB)^{-1}=B^{-1}A^{-1}$:</p>
<div class="formula">$$(I-D_{UU}^{-1}A_{UU})^{-1}D_{UU}^{-1}A_{UL}=\big(D_{UU}(I-D_{UU}^{-1}A_{UU})\big)^{-1}A_{UL}=(D_{UU}-A_{UU})^{-1}A_{UL}.\ \square$$</div>
</div></details>
<details class="think"><summary><span>Does the starting value of the unlabelled nodes matter?</span></summary><div><p>No. The term $P_{UU}^tf_U^0$ vanishes whatever $f_U^0$ is. The start only changes how many iterations you need, so Algorithm 1 can simply begin with zeros.</p></div></details>

<h2>What label propagation cannot do</h2>
<p>It cannot <strong>doubt a label</strong>, because clamping puts a wrong label back at every step. And it cannot <strong>answer for a new node</strong>, because the result is a lookup table. The <a href="#label-spreading">next page</a> repairs both.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“We have few labels and many unlabelled nodes, and we assume that connected nodes tend to share a label. The energy $f^\top Lf$ sums the squared differences across the edges, so low energy means smooth. We clamp the known labels and minimise the energy over the other nodes. At the minimum each unlabelled node is the average of its neighbours: the harmonic solution. We can solve a linear system, or repeat ‘average, then clamp’. The iteration converges to the same solution, because the start fades and a geometric series of matrices remains, as long as every component has a label. The result is a lookup table, so the method is transductive.”</p></div>

<h2>Papers from the exam list</h2>
<div class="paper"><b>Learning from Labeled and Unlabeled Data with Label Propagation</b><div class="who">Xiaojin Zhu, Zoubin Ghahramani · CMU technical report, 2002</div>
<p class="note">The source of Algorithm 1: build a fully connected graph with Gaussian weights, propagate with the row-normalised transition matrix, clamp the labels, repeat. The report proves convergence to the fixed point you derived above and discusses how to set the kernel width σ (including a heuristic based on a minimum spanning tree). The harmonic-function / Gaussian-field view and its closed form were developed in the follow-up by Zhu, Ghahramani and Lafferty (ICML 2003). To implement it: run both the iterative and closed-form versions on feature data (digits, text) with a kNN or RBF graph, and on citation graphs (Cora, CiteSeer, PubMed with the Planetoid splits), varying the number of labels per class, σ and k, and comparing against a feature-only classifier and a GCN.</p></div>
`,
  init(root) {
    const { el, color, fmt, la } = MLG;
    const $ = (s) => root.querySelector(s);
    const tok = (n) => color.token(n);
    const clsCol = (c) => tok(c ? '--node' : '--mark');

    // ---------- shared helpers ----------
    function solve(A, B) { // Gaussian elimination with partial pivoting; B is a matrix (n x c)
      const n = A.length; if (!n) return [];
      const c = B[0].length, M = A.map((r, i) => [...r, ...B[i]]);
      for (let col = 0; col < n; col++) {
        let p = col; for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[p][col])) p = r;
        [M[col], M[p]] = [M[p], M[col]];
        for (let r = 0; r < n; r++) if (r !== col) { const k = M[r][col] / M[col][col]; if (k) for (let j = col; j < n + c; j++) M[r][j] -= k * M[col][j]; }
      }
      return M.map((r, i) => r.slice(n).map((x) => x / r[i]));
    }
    function moons(n, seed, noise) {
      const R = MLG.rng(seed), P = [];
      for (let i = 0; i < n; i++) { const t = Math.PI * (i + 0.5) / n; P.push({ x: Math.cos(t) + R.normal() * noise, y: Math.sin(t) + R.normal() * noise, c: 0 }); }
      for (let i = 0; i < n; i++) { const t = Math.PI * (i + 0.5) / n; P.push({ x: 1 - Math.cos(t) + R.normal() * noise, y: 0.5 - Math.sin(t) + R.normal() * noise, c: 1 }); }
      return P;
    }
    function buildGraph(P, mode, k, eps, sigma) {
      const n = P.length, D = P.map((a) => P.map((b) => Math.hypot(a.x - b.x, a.y - b.y)));
      const nn = D.map((r, i) => r.map((d, j) => [d, j]).filter((p) => p[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, k).map((p) => p[1]));
      const W = la.zeros(n), edges = [];
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        let e;
        if (mode === 'knn') e = nn[i].includes(j) || nn[j].includes(i);
        else if (mode === 'mknn') e = nn[i].includes(j) && nn[j].includes(i);
        else e = D[i][j] <= eps;
        if (e) { const w = Math.exp(-(D[i][j] * D[i][j]) / (2 * sigma * sigma)); W[i][j] = W[j][i] = w; edges.push({ s: i, t: j, w }); }
      }
      return { W, edges };
    }
    function components(W) {
      const n = W.length, comp = new Array(n).fill(-1); let c = 0;
      for (let s = 0; s < n; s++) {
        if (comp[s] >= 0) continue; comp[s] = c; const st = [s];
        while (st.length) { const v = st.pop(); for (let j = 0; j < n; j++) if (W[v][j] && comp[j] < 0) { comp[j] = c; st.push(j); } }
        c++;
      }
      return { comp, count: c };
    }
    // harmonic (closed form) solution; lab: Map node -> class 0/1. Nodes in label-free components get F = [0,0].
    function harmonic(W, lab) {
      const n = W.length, { comp } = components(W);
      const ok = new Set([...lab.keys()].map((i) => comp[i]));
      const U = []; for (let i = 0; i < n; i++) if (!lab.has(i) && ok.has(comp[i])) U.push(i);
      const d = W.map((r) => r.reduce((a, b) => a + b, 0));
      const M = U.map((i) => U.map((j) => (i === j ? d[i] : 0) - W[i][j]));
      const B = U.map((i) => [0, 1].map((c) => { let s = 0; lab.forEach((cl, l) => { if (cl === c) s += W[i][l]; }); return s; }));
      const X = solve(M, B);
      const F = Array.from({ length: n }, () => [0, 0]);
      U.forEach((u, a) => { F[u] = X[a]; });
      lab.forEach((c, l) => { F[l] = [0, 0]; F[l][c] = 1; });
      return { F, reach: new Set([...U, ...lab.keys()]) };
    }
    function propagate(W, F, lab) {
      return F.map((row, i) => {
        if (lab.has(i)) { const r = [0, 0]; r[lab.get(i)] = 1; return r; }
        let s = 0; const r = [0, 0];
        W[i].forEach((w, j) => { if (w) { s += w; r[0] += w * F[j][0]; r[1] += w * F[j][1]; } });
        return s ? [r[0] / s, r[1] / s] : row.slice();
      });
    }
    const energy2 = (W, F) => { let e = 0; for (let i = 0; i < W.length; i++) for (let j = i + 1; j < W.length; j++) if (W[i][j]) e += W[i][j] * ((F[i][0] - F[j][0]) ** 2 + (F[i][1] - F[j][1]) ** 2); return e; };
    const softFill = (Fi) => color.div(Fi[1] - Fi[0]);

    const PTS = moons(20, 5, 0.05); // 0..19 upper moon (class A), 20..39 lower moon (class B)
    const CW = 520, CH = 290, SC = 145;
    const sx = (x) => 20 + (x + 1.15) * SC, sy = (y) => 278 - (y + 0.6) * SC;
    // draws the point cloud as SVG; o: {edges, fill(i), r(i), ring(i), stroke(i), onClick(i), extra(svg)}
    function cloud(stage, o) {
      const svg = el('svg', { viewBox: `0 0 ${CW} ${CH}`, width: CW, role: 'img', 'aria-label': 'point cloud graph' });
      if (o.under) o.under(svg);
      const maxw = Math.max(1e-9, ...(o.edges || []).map((e) => e.w));
      (o.edges || []).forEach((e) => {
        const a = PTS[e.s], b = PTS[e.t];
        const ln = el('line', { x1: sx(a.x), y1: sy(a.y), x2: sx(b.x), y2: sy(b.y) }, svg);
        ln.style.stroke = tok('--edge'); ln.style.strokeWidth = 0.6 + 2.6 * e.w / maxw; ln.style.opacity = 0.25 + 0.55 * e.w / maxw;
      });
      if (o.over) o.over(svg);
      PTS.forEach((p, i) => {
        const g = el('g', { transform: `translate(${sx(p.x)},${sy(p.y)})` }, svg);
        if (o.ring && o.ring(i)) { const rg = el('circle', { r: (o.r ? o.r(i) : 6) + 4 }, g); rg.style.fill = 'none'; rg.style.stroke = tok('--ink'); rg.style.strokeWidth = 2; }
        const c = el('circle', { r: o.r ? o.r(i) : 6 }, g);
        c.style.fill = o.fill(i); c.style.stroke = o.stroke ? o.stroke(i) : tok('--surface'); c.style.strokeWidth = 1.5;
        if (o.onClick) { g.style.cursor = 'pointer'; g.setAttribute('tabindex', 0); g.addEventListener('click', () => o.onClick(i)); g.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); o.onClick(i); } }); }
      });
      stage.innerHTML = ''; stage.appendChild(svg);
      return svg;
    }

    // ---------- fig 1: why unlabelled data helps ----------
    (function () {
      const stage = $('#lp-why-stage'), read = $('#lp-why-read');
      const LA = 19, LB = 39; // outer tips of the two moons
      const lab = new Map([[LA, 0], [LB, 1]]);
      const G = buildGraph(PTS, 'knn', 4, 0, 0.4), H = harmonic(G.W, lab).F;
      const a = PTS[LA], b = PTS[LB];
      const nnCls = (p) => (Math.hypot(p.x - a.x, p.y - a.y) > Math.hypot(p.x - b.x, p.y - b.y) ? 1 : 0);
      let mode = 'l';
      const btns = { l: $('#lp-why-l'), u: $('#lp-why-u'), nn: $('#lp-why-nn'), g: $('#lp-why-g') };
      function draw() {
        Object.entries(btns).forEach(([k, bt]) => bt.classList.toggle('on', k === mode));
        const showU = mode !== 'l';
        cloud(stage, {
          edges: mode === 'g' ? G.edges : [],
          r: (i) => (lab.has(i) ? 9 : 5.5),
          ring: (i) => lab.has(i),
          fill: (i) => {
            if (lab.has(i)) return clsCol(lab.get(i));
            if (!showU) return 'transparent';
            if (mode === 'nn') return clsCol(nnCls(PTS[i]));
            if (mode === 'g') return clsCol(H[i][1] > H[i][0] ? 1 : 0);
            return tok('--muted');
          },
          over: (svg) => {
            if (mode !== 'nn' && mode !== 'l') return;
            const ax = sx(a.x), ay = sy(a.y), bx = sx(b.x), by = sy(b.y), mx = (ax + bx) / 2, my = (ay + by) / 2;
            const dx = -(by - ay), dy = bx - ax, L = Math.hypot(dx, dy);
            const ln = el('line', { x1: mx - dx / L * 400, y1: my - dy / L * 400, x2: mx + dx / L * 400, y2: my + dy / L * 400, 'stroke-dasharray': '6 5' }, svg);
            ln.style.stroke = tok('--ink'); ln.style.strokeWidth = 1.6; ln.style.opacity = 0.7;
          }
        });
        const acc = (fn) => PTS.filter((p, i) => !lab.has(i) && fn(p, i) === p.c).length;
        const msg = {
          l: 'Two labelled points. The natural boundary (dashed) is the perpendicular bisector: everything closer to A is A.',
          u: '38 unlabelled points appear. Their labels are unknown, but their shape is not: two interleaved moons.',
          nn: `Nearest labelled point: ${acc((p) => nnCls(p))} / 38 unlabelled points correct. The bisector cuts through both moons.`,
          g: `Follow the cloud (label propagation on a 4-NN graph): ${acc((p, i) => (H[i][1] > H[i][0] ? 1 : 0))} / 38 correct. Labels travel along the moons, never across the gap.`
        };
        read.textContent = msg[mode];
      }
      Object.entries(btns).forEach(([k, bt]) => bt.addEventListener('click', () => { mode = k; draw(); }));
      draw();
    })();

    // ---------- fig 2: graph construction sandbox (publishes the graph for fig 4) ----------
    const shared = { G: null, desc: '', listeners: [] };
    (function () {
      const mode = $('#lp-b-mode'), k = $('#lp-b-k'), e = $('#lp-b-e'), s = $('#lp-b-s');
      const ko = $('#lp-b-ko'), eo = $('#lp-b-eo'), so = $('#lp-b-so'), stage = $('#lp-b-stage'), read = $('#lp-b-read');
      function draw() {
        const m = mode.value, kk = +k.value, ee = +e.value, ss = +s.value;
        ko.textContent = kk; eo.textContent = ee.toFixed(2); so.textContent = ss.toFixed(2);
        k.disabled = m === 'eps'; e.disabled = m !== 'eps';
        const G = buildGraph(PTS, m, kk, ee, ss);
        const deg = G.W.map((r) => r.filter((x) => x > 0).length);
        const hub = deg.indexOf(Math.max(...deg));
        const { comp, count } = components(G.W);
        const cross = G.edges.filter((ed) => PTS[ed.s].c !== PTS[ed.t].c).length;
        const isolated = deg.filter((d) => d === 0).length;
        cloud(stage, { edges: G.edges, fill: (i) => (deg[i] === 0 ? tok('--line') : color.cat(comp[i] % 6)), ring: (i) => i === hub, r: () => 5.5 });
        const name = m === 'knn' ? `kNN, k = ${kk}` : m === 'mknn' ? `mutual kNN, k = ${kk}` : `ε-graph, ε = ${ee.toFixed(2)}`;
        const reg = Math.min(...deg) === Math.max(...deg) ? 'yes' : 'no';
        read.textContent = `${name}, σ = ${ss.toFixed(2)}:  |E| = ${G.edges.length}   degree min / mean / max = ${Math.min(...deg)} / ${fmt(2 * G.edges.length / PTS.length, 1)} / ${Math.max(...deg)}   regular? ${reg}\n` +
          `connected components = ${count}${isolated ? ` (${isolated} isolated)` : ''}   edges joining the two moons = ${cross}` +
          (cross ? '  ← label information can leak across the gap' : '') + '\n(nodes coloured by connected component)';
        shared.G = G; shared.desc = name;
        shared.listeners.forEach((f) => f());
      }
      [mode, k, e, s].forEach((c) => c.addEventListener('input', draw));
      draw();
    })();

    // ---------- fig 3: energy toy ----------
    (function () {
      const stage = $('#lp-en-stage'), read = $('#lp-en-read'), sel = $('#lp-en-g');
      const pos = [];
      for (let k = 0; k < 5; k++) { const a = (-90 + 72 * k) * Math.PI / 180; pos.push([140 + 78 * Math.cos(a), 128 + 78 * Math.sin(a)]); }
      for (let k = 0; k < 5; k++) { const a = (-90 - 72 * k) * Math.PI / 180; pos.push([380 + 78 * Math.cos(a), 128 + 78 * Math.sin(a)]); }
      const truth = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
      const EH = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2], [5, 6], [6, 7], [7, 8], [8, 9], [9, 5], [5, 7], [1, 6]];
      const EX = []; for (let k = 0; k < 5; k++) { EX.push([k, 5 + k]); EX.push([k, 5 + (k + 1) % 5]); }
      EX.push([0, 7]); EX.push([4, 8]); EX.push([2, 5]);
      let f = truth.slice(), api = null;
      function build() {
        const E = sel.value === 'homo' ? EH : EX;
        stage.innerHTML = '';
        api = MLG.graph(stage, { nodes: pos.map((p, i) => ({ id: i, x: p[0], y: p[1], label: '' })), edges: E.map(([s, t]) => ({ s, t })) }, { width: 520, height: 250, r: 17, drag: false, label: "energy graph" });
        api.onClick((id) => { f[id] = 1 - f[id]; paint(); });
        paint();
      }
      function paint() {
        const E = api.edges, n = 10;
        const A = la.adj(n, E.map((e) => [e.s, e.t])), D = la.degrees(A);
        const Lm = A.map((r, i) => r.map((v, j) => (i === j ? D[i] : 0) - v));
        const quad = la.dot(f, la.mul(Lm, f));
        let half = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) half += A[i][j] * (f[i] - f[j]) ** 2; half /= 2;
        const eTrue = E.filter((e) => truth[e.s] !== truth[e.t]).length;
        api.nodeStyle((nd, i) => ({ fill: clsCol(f[i]), label: String(f[i]) }));
        api.edgeStyle((e) => ({ hot: f[e.s] !== f[e.t] }));
        read.textContent = `½ Σ A_uv (f_u − f_v)² = ${fmt(half, 0)}      fᵀ L f = ${fmt(quad, 0)}      (|E| = ${E.length})\n` +
          `true labels on this graph would cost ${eTrue}` + (sel.value === 'homo' ? '  (only the bridge)' : '  (every single edge)');
      }
      $('#lp-en-true').addEventListener('click', () => { f = truth.slice(); paint(); });
      $('#lp-en-zero').addEventListener('click', () => { f = new Array(10).fill(0); paint(); });
      let seed = 3;
      $('#lp-en-rand').addEventListener('click', () => { const R = MLG.rng(seed++); f = f.map(() => (R() < 0.5 ? 0 : 1)); paint(); });
      sel.addEventListener('input', () => { f = truth.slice(); build(); });
      build();
    })();

    // ---------- fig 4: label propagation stepper ----------
    (function () {
      const stage = $('#lp-r-stage'), read = $('#lp-r-read'), runBtn = $('#lp-r-run');
      let lab = new Map([[19, 0], [39, 1]]), F, t, last, mode, timer = null;
      function stop() { if (timer) { clearInterval(timer); timer = null; } runBtn.textContent = 'Run to convergence'; }
      function reset() {
        stop();
        F = PTS.map((_, i) => { const r = [0, 0]; if (lab.has(i)) r[lab.get(i)] = 1; return r; });
        t = 0; last = null; mode = 'iter'; draw();
      }
      function step() { const N = propagate(shared.G.W, F, lab); last = Math.max(...N.map((r, i) => Math.max(Math.abs(r[0] - F[i][0]), Math.abs(r[1] - F[i][1])))); F = N; t++; mode = 'iter'; }
      function draw() {
        const G = shared.G, H = harmonic(G.W, lab);
        cloud(stage, {
          edges: G.edges, r: (i) => (lab.has(i) ? 8 : 6), ring: (i) => lab.has(i),
          fill: (i) => (lab.has(i) ? clsCol(lab.get(i)) : softFill(F[i])),
          stroke: (i) => (lab.has(i) ? tok('--surface') : tok('--muted')),
          onClick: (i) => { if (!lab.has(i)) lab.set(i, 0); else if (lab.get(i) === 0) lab.set(i, 1); else lab.delete(i); reset(); }
        });
        const unl = PTS.map((p, i) => i).filter((i) => !lab.has(i));
        const correct = unl.filter((i) => F[i][0] + F[i][1] > 1e-12 && (F[i][1] > F[i][0] ? 1 : 0) === PTS[i].c).length;
        const reached = unl.filter((i) => F[i][0] + F[i][1] > 1e-12).length;
        const dist = Math.max(0, ...unl.filter((i) => H.reach.has(i)).map((i) => Math.max(Math.abs(F[i][0] - H.F[i][0]), Math.abs(F[i][1] - H.F[i][1]))));
        const nA = [...lab.values()].filter((c) => c === 0).length, nB = lab.size - nA;
        let s = `graph: ${shared.desc} · labels: ${nA} × A, ${nB} × B${(!nA || !nB) ? '  (label at least one node of each class)' : ''}\n`;
        if (mode === 'cf') {
          const N = propagate(G.W, F, lab); const fix = Math.max(...N.map((r, i) => Math.max(Math.abs(r[0] - F[i][0]), Math.abs(r[1] - F[i][1]))));
          s += `closed form F_U* = (D_UU − A_UU)⁻¹ A_UL Y_L\nfixed-point check: one more propagation step changes F by at most ${fix.toExponential(1)}\n`;
        } else {
          s += `t = ${t}   max |F(t) − F(t−1)| = ${last == null ? '—' : last.toExponential(2)}   max |F(t) − F*| = ${dist.toExponential(2)}\n`;
        }
        s += `energy ½Σ w‖F_u − F_v‖² = ${fmt(energy2(G.W, F), 3)}   reached ${reached}/${unl.length} unlabelled · correct (vs. true moon) ${correct}/${unl.length}`;
        if (H.reach.size < PTS.length) s += `\n${PTS.length - H.reach.size} nodes sit in components with no label: they can never be reached`;
        read.textContent = s;
      }
      $('#lp-r-step').addEventListener('click', () => { stop(); step(); draw(); });
      runBtn.addEventListener('click', () => {
        if (timer) { stop(); return; }
        runBtn.textContent = 'Pause';
        timer = setInterval(() => {
          if (!root.contains(stage)) { stop(); return; }
          for (let k = 0; k < 6; k++) { step(); if (last < 1e-6 || t >= 4000) break; }
          draw();
          if (last < 1e-6 || t >= 4000) stop();
        }, 50);
      });
      $('#lp-r-cf').addEventListener('click', () => { stop(); F = harmonic(shared.G.W, lab).F; mode = 'cf'; draw(); });
      $('#lp-r-reset').addEventListener('click', reset);
      shared.listeners.push(reset);
      reset();
    })();

    // ---------- fig 5: P_UU^t fading on the friends graph ----------
    (function () {
      const g = MLG.samples.friends(); const n = 8;
      const A = la.adj(n, g.edges.map((e) => [e.s, e.t])), d = la.degrees(A);
      const L = [0, 7], U = [1, 2, 3, 4, 5, 6], YL = [[1, 0], [0, 1]];
      const Puu = U.map((i) => U.map((j) => A[i][j] / d[i])), Pul = U.map((i) => L.map((j) => A[i][j] / d[i]));
      const Ssym = U.map((i) => U.map((j) => A[i][j] / Math.sqrt(d[i] * d[j])));
      const rho = Math.max(...la.eigSym(Ssym).values.map(Math.abs));
      const lab = new Map([[0, 0], [7, 1]]);
      const Fstar = harmonic(A, lab).F;
      const names = U.map((i) => g.nodes[i].name);
      const api = MLG.graph($('#lp-c-g'), g, { width: 480, height: 290, r: 17, drag: false, label: 'friends graph' });
      const tIn = $('#lp-c-t'), tOut = $('#lp-c-to'), read = $('#lp-c-read');
      function draw() {
        const t = +tIn.value; tOut.textContent = t;
        let Pt = la.eye(U.length), Fu = U.map(() => [0, 0]);
        const PulY = la.mul(Pul, YL);
        for (let s = 0; s < t; s++) { Fu = la.add(la.mul(Puu, Fu), PulY); Pt = la.mul(Pt, Puu); }
        const rows = Pt.map((r) => r.reduce((a, b) => a + b, 0));
        MLG.matrix($('#lp-c-m'), Pt.map((r, i) => [...r, rows[i]]), { rows: names.map((x) => x.slice(0, 3)), cols: [...names.map((x) => x.slice(0, 2)), 'Σ'], heat: true, fmt: (x) => x.toFixed(2) });
        const Fall = Array.from({ length: n }, (_, i) => (i === 0 ? [1, 0] : i === 7 ? [0, 1] : Fu[U.indexOf(i)]));
        api.nodeStyle((nd, i) => ({ fill: (i === 0 || i === 7) ? clsCol(i === 7 ? 1 : 0) : softFill(Fall[i]), ring: i === 0 || i === 7, light: !(i === 0 || i === 7) && Math.abs(Fall[i][1] - Fall[i][0]) < 0.45 }));
        api.badges((nd, i) => (i === 0 || i === 7 ? (i ? 'B' : 'A') : fmt(Fall[i][1], 2)));
        const err = Math.max(...U.map((i, a) => Math.abs(Fu[a][1] - Fstar[i][1])));
        read.textContent = `max row sum of P_UU^t = ${fmt(Math.max(...rows), 3)}   ρ(P_UU) = ${fmt(rho, 3)}   ρ^t = ${fmt(rho ** t, 3)}\n` +
          `badges: f^t = F^t[class B]   max |f^t − f*| = ${fmt(err, 3)}   (f* = harmonic solution: ${U.map((i) => g.nodes[i].label + ' ' + fmt(Fstar[i][1], 2)).join(', ')})`;
      }
      tIn.addEventListener('input', draw);
      draw();
    })();
  },
  quiz: [
    { q: 'Path $a-b-c-d$ (unweighted). $f_a=1$ and $f_d=0$ are clamped. What is the harmonic value $f_b$?', a: ['$1/2$', '$1/3$', '$2/3$', '$3/4$'], correct: 2, why: 'Harmonic means $f_b=\\frac12(f_a+f_c)$ and $f_c=\\frac12(f_b+f_d)$. Solving gives $f_b=2/3$, $f_c=1/3$: values interpolate linearly along the path. Equivalently $(D_{UU}-A_{UU})^{-1}A_{UL}y_L$ with $D_{UU}-A_{UU}=\\begin{bmatrix}2&-1\\\\-1&2\\end{bmatrix}$ and $A_{UL}y_L=(1,0)^\\top$.' },
    { q: 'On the path $a-b-c$, what is the energy $f^\\top L f$ of $f=(1,0,1)$?', a: ['$2$', '$0$', '$1$', '$4$'], correct: 0, why: 'Both edges join a 1 to a 0, each costing $(1-0)^2=1$. Note that $\\frac12\\sum_{u,v}$ runs over ordered pairs, so each edge is counted twice and halved: total $2$.' },
    { q: 'A classmate copies the GRF derivation as: $\\nabla_{f_U}E = 2U_{UL}y_L + 2L_{UU}f_U = 0$. What is wrong?', a: ['Nothing, $U_{UL}$ is the unlabelled block of the features', 'The factor 2 should not be there', '$U_{UL}$ should be $L_{UL}$, the off-diagonal block of the Laplacian', 'The sign of the second term should be negative'], correct: 2, why: 'Expanding $[y_L;f_U]^\\top L[y_L;f_U]$ gives the cross term $2f_U^\\top L_{UL}y_L$, whose gradient is $2L_{UL}y_L$. The notes contain exactly this slip. With $L_{UL}=-A_{UL}$ you get $f_U^*=(D_{UU}-A_{UU})^{-1}A_{UL}y_L$.' },
    { q: 'You run label propagation on a dating network where almost every edge joins two people of different gender, to predict gender. What happens?', a: ['It works well because the graph is connected', 'It fails: the graph is heterophilic, and minimising $f^\\top Lf$ pushes neighbours towards the same label', 'It works if you clamp more labels', 'It fails only because the graph is bipartite and $L$ is singular'], correct: 1, why: 'GRF assumes homophily: low energy = neighbours agree. Here the true labelling has maximal energy, so the smoothest solution is close to the opposite of the truth. More labels do not fix a wrong assumption. ($L$ is always singular; that is not the issue.)' },
    { q: 'Which statement about the symmetrised kNN graph is true?', a: ['It is always $k$-regular', 'Every node has degree at most $k$', 'It is always connected', 'Every node has degree at least $k$, and some nodes can become hubs'], correct: 3, why: 'Each node keeps the $k$ edges it chose and also gets the edges of everyone who chose it, so degrees are $\\ge k$ and popular points become hubs. Mutual kNN keeps an edge only if both chose it, giving degrees $\\le k$ (and possibly a disconnected graph).' },
    { q: 'The convergence proof needs $P_{UU}^t\\to 0$. Under which condition does this hold?', a: ['When every connected component of the graph contains at least one labelled node', 'Always, because $P$ is stochastic', 'Only when every unlabelled node is adjacent to a labelled node', 'Only for regular graphs'], correct: 0, why: 'Mass leaks out of $P_{UU}$ only through edges to labelled nodes. If each component has a label, after $r$ steps (the largest distance to a label) every row of $P_{UU}^r$ sums to less than 1, so $\\rho(P_{UU})<1$. Adjacency to a label for every node is sufficient (that is the simplified bound in the notes) but not necessary.' },
    { q: 'After running label propagation on your graph, a new data point arrives. What do you do?', a: ['Evaluate the learned $f$ at the new point', 'Use the label of node 0', 'Nothing: label propagation is inductive', 'Add it to the graph (new edges) and solve again: the method is transductive'], correct: 3, why: 'Label propagation only produces values on the nodes it was given. There is no formula $f(x)$ for arbitrary $x$. Manifold regularisation (next page) learns a kernel expansion $f(x)=\\sum\\alpha_iK(x_i,x)$ and is inductive.' },
    { q: 'In the ε-neighbourhood graph you pick ε too small. What is the most likely effect on label propagation?', a: ['Labels propagate faster', 'Some points become isolated or form components with no labelled node, so they never receive a label', 'The result becomes identical to the nearest-neighbour rule', 'The Laplacian becomes non-symmetric'], correct: 1, why: 'Small ε breaks the graph into pieces. A piece without a label has $L_{UU}$ singular on it: its values are never determined (they stay at their initial value in the iterative algorithm).' }
  ]
});
