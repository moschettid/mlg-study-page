/* GNNs in practice (L13): heads, supervision, losses, splits, leakage, sampling, layer design. */
MLG.page({
  id: 'gnn-practice',
  order: 15,
  part: 'Graph neural networks',
  title: 'GNNs in practice: from encoder to a trustworthy experiment',
  short: 'GNNs in practice',
  lectures: 'L13',
  prereqs: ['gnn-depth'],
  blurb: 'A GNN only produces embeddings. This page covers everything around it that turns it into an experiment: the graph it runs on, the prediction head, the labels and loss, how to split the data without leaking the answer, and how to scale it. This is the checklist for your exam project.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A GNN is an <strong>encoder</strong>: it takes a graph and returns one vector per node, and nothing more. The <em>task</em> comes from what you put around it: the input features, the graph it may see, the prediction head, the loss, the split and the metric. If one of these is wrong, even a perfect encoder gives a meaningless number.</p></div>

<h2>The pipeline: six decisions around one GNN</h2>
<p class="prio core"><b>Core</b> Encoder, head and task (L13).</p>
<p>The previous pages built the message-passing layers. Each node starts from its features $x_v$. In every layer it does two things: AGG summarises the vectors of its neighbours $\mathcal N(v)$, and UPDATE mixes that summary with the node's own vector. After $L$ layers we read off the final vector $z_v$, the <strong>embedding</strong> of the node:</p>
<div class="formula">$$h_v^{(0)} = x_v,\qquad h_v^{(\ell+1)} = \mathrm{UPDATE}^{(\ell)}\Big(h_v^{(\ell)},\ \mathrm{AGG}^{(\ell)}\big(\{h_u^{(\ell)} : u\in\mathcal N(v)\}\big)\Big),\qquad z_v = h_v^{(L)}$$</div>
<p>Nothing here says <em>what</em> we predict. The same $z_v$ could be used to classify nodes, predict links or classify molecules. The task appears only when we add a <strong>prediction head</strong> $\hat y = g_\phi(z)$. This is a small function with its own weights $\phi$ that turns embeddings into an answer.</p>
<p>Think of the encoder as someone who reads the graph and writes a short report on each node. The head is the person who reads the reports and answers one precise question. With another question you need another reader. The encoder is only one module, so it can also work next to others: a language model can write a vector for the text of a node, and the two vectors are then joined.</p>
<div class="fig static" id="gp-fig-pipe"><div class="figtitle">The pipeline from the notes</div>
  <div class="stage" id="gp-pipe"></div>
  <p class="cap">Graph → GNN encoder → embeddings → prediction head → predictions → loss and metrics. The loss sends gradients back through the head <em>and</em> the encoder, so both are trained together.</p>
</div>
<p>So an experiment is a list of decisions, and this page takes them in order: <strong>1</strong> features, <strong>2</strong> the graph the encoder sees, <strong>3</strong> head, <strong>4</strong> loss, <strong>5</strong> split, <strong>6</strong> evaluation. The table shows the usual combinations. Do not worry about the names of the losses and metrics yet: each one is explained in its step.</p>
<div class="tbl"><table>
<tr><th>Task</th><th>Head input</th><th>Typical head</th><th>Loss</th><th>Metric</th></tr>
<tr><td>Node classification</td><td>$z_v$</td><td>linear + softmax</td><td>cross-entropy on $V_\text{train}$</td><td>accuracy, macro-F1</td></tr>
<tr><td>Link prediction</td><td>$(z_u, z_v)$</td><td>dot product, bilinear, MLP on $[z_u\Vert z_v]$</td><td>BCE with sampled negatives</td><td>ROC-AUC, Hits@K, MRR</td></tr>
<tr><td>Graph classification / regression</td><td>$z_G = \mathrm{READOUT}(\{z_v\})$</td><td>MLP</td><td>cross-entropy / MSE</td><td>accuracy, ROC-AUC / MAE, RMSE</td></tr>
</table></div>
<details class="think"><summary><span>You trained a GCN for node classification on Cora. Can you reuse it for link prediction?</span></summary><div><p>The encoder, yes: it is just a function from (graph, features) to embeddings. But you need a new head (pairs instead of single nodes), a new loss (binary cross-entropy on edges and non-edges, see step 4) and a new split (held-out edges). Embeddings trained to separate topics are not necessarily good at predicting links, so in practice you retrain, or at least fine-tune, with the link objective.</p></div></details>

<h2>Steps 1 and 2: what the encoder receives</h2>
<p class="prio core"><b>Core</b> The difference between the raw graph and the computational graph (L13).</p>
<p>The graph you were given may be too sparse, too dense, too large, incomplete, or without node features. So keep two graphs apart:</p>
<ul>
<li>the <strong>raw graph</strong> $G_\text{raw} = (V, E_\text{raw})$: your data;</li>
<li>the <strong>computational graph</strong> $G_\text{comp} = (V_\text{comp}, E_\text{comp})$: the one on which messages travel. You choose it.</li>
</ul>
<p>Why separate them? The raw graph says <em>which relations were recorded</em>. The computational graph says <em>who listens to whom</em>. These are different questions. Two colleagues who never signed a paper together have no edge in the data, but it may still be useful that they hear each other.</p>
<p>$G_\text{comp}=G_\text{raw}$ is only the simplest choice. You have already broken it in the previous pages (first two rows), and you can go further:</p>
<div class="tbl"><table>
<tr><th>What you do to the graph</th><th>What changes for the messages</th></tr>
<tr><td>Add self-loops</td><td>each node also listens to itself</td></tr>
<tr><td>Normalise $A$</td><td>same edges, but with weights: a hub no longer shouts louder than the others</td></tr>
<tr><td>Add virtual edges or a virtual node</td><td>distant nodes hear each other in fewer layers</td></tr>
<tr><td>Remove or sample edges</td><td>fewer messages, so less cost</td></tr>
<tr><td>Join every pair of nodes and use attention</td><td>everybody can listen to everybody: something like a Transformer whose tokens are nodes</td></tr>
</table></div>
<p>Information travels <strong>only along the edges of the computational graph</strong>. If there is no short path from $u$ to $v$ in it, no choice of weights can bring the features of $u$ to $v$. So the edges decide the <strong>inductive bias</strong>, that is, what the model finds easy to learn.</p>

<h3>Features: what if the nodes have no attributes?</h3>
<p class="prio know"><b>Know the idea</b> Mostly a recap. The exception is the triangle vs square example, which is important (L13).</p>
<p>Then we must invent the starting vector $x_v$. There are three standard choices. In the table, <strong>inductive</strong> means that the model also works on nodes it never saw in training, and <strong>transductive</strong> means that it works only on the nodes of the training graph (step 5 comes back to this). A <strong>one-hot ID</strong> is a vector of zeros with a single 1, in the position reserved for that node.</p>
<div class="tbl"><table>
<tr><th>Choice</th><th>$x_v$</th><th>Strength</th><th>Weakness</th></tr>
<tr><td>Constant</td><td>$x_v = 1$</td><td>simple; <span class="yes">inductive</span> (a new node gets the same constant); forces the GNN to use structure</td><td>cannot tell apart nodes whose rooted neighbourhoods look the same up to depth $L$</td></tr>
<tr><td>One-hot ID</td><td>$x_v = e_v \in \mathbb{R}^{|V|}$</td><td>very expressive in a <span class="yes">transductive</span> setting (node-specific behaviour)</td><td>$|V|$ input dimensions; <span class="no">not inductive</span> (a new node needs a coordinate the model never saw)</td></tr>
<tr><td>Structural</td><td>$[d_v,\ c_v,\ \mathrm{PageRank}(v),\ \mathrm{cycle}_3(v),\ \mathrm{cycle}_4(v),\dots]$</td><td>gives the model facts message passing cannot easily compute (cycle membership, centrality)</td><td>you must choose them; cost of computing them</td></tr>
</table></div>
<p><strong>Why constant features can fail: triangle vs square.</strong> Give every node the feature 1, and let each node sum what its neighbours say.</p>
<div class="tbl"><table>
<tr><th></th><th>Triangle</th><th>Square</th></tr>
<tr><td>Start</td><td>1, 1, 1</td><td>1, 1, 1, 1</td></tr>
<tr><td>After layer 1 (each node hears $1+1$)</td><td>2, 2, 2</td><td>2, 2, 2, 2</td></tr>
<tr><td>After layer 2 (each node hears $2+2$)</td><td>4, 4, 4</td><td>4, 4, 4, 4</td></tr>
<tr><td>Graph vector with mean or max</td><td>4</td><td>4 (<strong>the same</strong>)</td></tr>
<tr><td>Graph vector with sum</td><td>12</td><td>16 (different)</td></tr>
</table></div>
<p>A node only knows what arrives, and in both graphs exactly the same things arrive: two neighbours, each with two neighbours, and so on. Every node unrolls into the same binary tree. So all the nodes get the same embedding in <em>any</em> message-passing GNN, however well you train it. A node never learns that its two neighbours are also linked to each other. If the triangle were a toxic molecule and the square a safe one, a model with mean or max pooling could not say so. Two things help:</p>
<ul>
<li>a <strong>structural feature</strong> such as $\mathrm{cycle}_3(v)$, the number of triangles through $v$: it is 1 on the triangle and 0 on the square;</li>
<li><strong>sum</strong> pooling, because it counts nodes: 3 against 4.</li>
</ul>
<p>This is the limit of the WL test from the <a href="#graphlets">isomorphism page</a>.</p>
<p><strong>What to choose?</strong> Let the task guide you. If labels depend on attributes, you need rich node features. If they depend on structural roles, use degree, centrality, motif counts or positional features. Structural features help most when they are global, like PageRank or betweenness. A local one, like the degree, adds less, because message passing can recover it alone: just count the messages that arrive.</p>
<details class="think"><summary><span>In PyG</span></summary><div><p>Each choice is one line: <code>T.Constant()</code>, <code>T.OneHotDegree(max_degree)</code>, <code>T.LocalDegreeProfile()</code>, <code>T.AddRandomWalkPE(walk_length)</code>.</p></div></details>

<h3>Edges: shorten the paths, or cut the cost</h3>
<p class="prio know"><b>Know the idea</b> The purpose is to need fewer layers (L13).</p>
<p>An $L$-layer GNN sees only $L$ hops. Long distances need many layers. Many layers are hard to train, and they bring <a href="#gnn-depth">oversmoothing</a>: after many rounds of mixing, all the nodes look the same. Instead of a deeper network, you can use a graph with shorter paths:</p>
<ul>
<li><strong>Virtual edges.</strong> Connect nodes at distance two: $E_\text{comp} = E\cup\{(u,v):\mathrm{dist}_G(u,v)=2\}$. With matrices, $A_\text{comp} = A + A^2$, because $A^2$ counts the paths of length two. The result is usually cut to 0/1 and normalised. This is natural for bipartite graphs. In an author–paper graph two co-authors are at distance 2, so they need 2 layers to hear each other. The new edges <em>are</em> the collaboration graph, and 1 layer is enough.</li>
<li><strong>Virtual node.</strong> Add a node $v^\star$ joined to every node: $E_\text{comp} = E\cup\{(v,v^\star),(v^\star,v): v\in V\}$. Any two nodes can now talk in two steps, $u\to v^\star\to v$. (You can also add one per community.) The cost is a <strong>bottleneck</strong>: one vector mixes useful global information with noise. If its messages dominate the local ones, all node representations drift towards each other.</li>
<li><strong>Sampling.</strong> If the graph is too dense or too large, remove edges or run each mini-batch on a sampled graph. This is cheaper, and it may also regularise: the model sees a slightly different graph each time, so it is harder to learn it by heart. Removing edges at random can lose important links, so a better choice is a biased sampling that keeps the backbone. (Details in the sampling section.)</li>
</ul>
<div class="fig" id="gp-fig-cg"><div class="figtitle">Computational-graph editor: the author–paper example</div>
  <div class="controls">
    <button class="btn ghost" id="gp-cg-a2" type="button">add 2-hop edges (A + A²)</button>
    <button class="btn ghost" id="gp-cg-vn" type="button">add virtual node v*</button>
  </div>
  <div class="stage" id="gp-cg-stage"></div>
  <div class="readout" id="gp-cg-read"></div>
  <p class="cap">Papers on top, authors below. Click two nodes to pick a pair; the highlighted path is the shortest route a message can take, and its length is the number of layers needed before the two can influence each other. Turn on the 2-hop edges: the author–author arcs are exactly the co-authorship graph and the distance halves. The virtual node makes every pair at most 2 apart, which is also why it can oversmooth.</p>
</div>

<h2>Step 3: the head matches what you predict</h2>
<p class="prio core"><b>Core</b> Above all the edge heads (L13).</p>
<h3>One node</h3>
<p>We have a vector $z_v$ and we want one of $C$ classes. A linear layer gives one raw score per class, called a <strong>logit</strong>:</p>
<div class="formula">$$o_v = Wz_v + b,\qquad W\in\mathbb{R}^{C\times d}$$</div>
<p>Each row of $W$ is the “ideal profile” of one class, and the score says how well $z_v$ matches it. The vector $b$ is a constant added to each score. Then <strong>softmax</strong> (see the <a href="#ml-toolbox">ML toolbox</a>) turns the scores into probabilities that sum to 1. With three classes and scores $(2,1,0)$ it gives about $(0.67,\ 0.24,\ 0.09)$. The prediction is the class with the largest probability, here the first.</p>
<p>To predict numbers instead of classes (regression), keep the linear layer and drop the softmax: $\hat y_v = Wz_v+b\in\mathbb{R}^q$, for $q$ numbers. No pooling is needed, because one node has one vector. Examples: topic of a paper, protein function, fraud on transactions.</p>
<details class="think"><summary><span>Softmax and prediction as formulas</span></summary><div><div class="formula">$$\hat y_{vc} = \frac{\exp(o_{vc})}{\sum_{r=1}^{C}\exp(o_{vr})},\qquad \text{predicted class}=\arg\max_c \hat y_{vc}$$</div></div></details>
<h3>A pair of nodes</h3>
<p>Now we have two vectors, and we want one score that says how plausible the link is. The question to ask is: <strong>should the score change if I swap $u$ and $v$?</strong> For “is a friend of”, no. For “follows” or “cites”, yes. <span class="hl">The head must match the meaning of the relation.</span></p>
<div class="tbl"><table>
<tr><th>Head</th><th>Formula</th><th>If you swap $u$ and $v$</th><th>Good for</th></tr>
<tr><td>Dot product</td><td>$s(u,v)=z_u^\top z_v$</td><td>same score, always</td><td>undirected relations; the default for links</td></tr>
<tr><td>Bilinear</td><td>$s(u,v)=z_u^\top R\,z_v$</td><td>changes if $R$ is not symmetric</td><td>directed relations</td></tr>
<tr><td>Concatenation</td><td>$\hat y_{uv}=W[z_u\Vert z_v]+b$, or an MLP</td><td>changes: each half has its own weights</td><td>directed relations</td></tr>
</table></div>
<ul>
<li>The <strong>dot product</strong> asks “do the two vectors point in the same direction?”. It has no weights to learn, and similar nodes get a high score.</li>
<li>The <strong>bilinear</strong> head first transforms one of the two vectors with a learned matrix $R$, and then takes the dot product. So it can learn that <em>one kind</em> of node points to <em>another kind</em>.</li>
<li><strong>Concatenation</strong> writes the two vectors one after the other and lets a layer, or a small neural network (MLP), find the rule.</li>
</ul>
<p><strong>Example.</strong> Let $z_u=(1,0)$ be a fan and $z_v=(0,1)$ a celebrity, and take $R=\begin{bmatrix}0&1\\0&0\end{bmatrix}$, which means “the first kind follows the second kind”. The bilinear score is 1 for $u\to v$ and 0 for $v\to u$. The dot product gives 0 in both directions: it only sees that the two nodes are different.</p>
<p>A <strong>sigmoid</strong> $\sigma(s)=1/(1+e^{-s})$ turns any score into a probability: $\hat p_{uv}=\sigma(s(u,v))$. A very negative score becomes almost 0, a score of 0 becomes 0.5, a large one almost 1.</p>
<p><strong>Both mistakes exist.</strong> A dot product is wrong for a directed relation. Concatenation is wrong for an <em>undirected</em> graph if each edge is stored in one direction only, because then the score depends on an arbitrary order. (PyG stores an undirected graph with both directions.) The course notebook concatenates $z_u\odot z_v$ and $|z_u-z_v|$. (Here $\odot$ is the product entry by entry.) Both are the same after a swap, so there concatenation is safe.</p>
<div class="fig" id="gp-fig-hd"><div class="figtitle">Prediction-head playground</div>
  <div class="controls">
    <label>bilinear <i>R</i> <select id="gp-hd-R"><option value="I">identity (= dot product)</option><option value="rot">rotation by 90°</option><option value="shear">[[1, 1], [0, 1]]</option><option value="sym">[[2, 0], [0, 0.5]] (symmetric)</option></select></label>
    <label>label <i>y</i> <select id="gp-hd-y"><option value="1">1 (real edge)</option><option value="0">0 (non-edge)</option></select></label>
    <button class="btn ghost" id="gp-hd-swap" type="button">swap u ↔ v</button>
  </div>
  <div class="row"><div class="stage" id="gp-hd-plane"></div><div class="stage" id="gp-hd-sig"></div></div>
  <div class="stage" id="gp-hd-tab"></div>
  <p class="cap">Drag the tips of <i>z<sub>u</sub></i> (blue) and <i>z<sub>v</sub></i> (peach). The dashed arrow is <i>R z<sub>v</sub></i>, so the bilinear score is the dot product of <i>z<sub>u</sub></i> with it. Press “swap”: the dot product never changes, the concatenation head (fixed weights <i>w<sub>u</sub></i> = (0.9, −0.4), <i>w<sub>v</sub></i> = (0.3, 0.8)) and the shear or rotation bilinear heads do. Switch the label to 0 to see how the BCE loss punishes a confident score on a non-edge.</p>
</div>
<h3>A whole graph</h3>
<p>A molecule with 9 atoms has 9 vectors, one with 20 atoms has 20. But the head needs an input of fixed size. So we squeeze all the node embeddings of a graph $G$ into one vector $z_G$. This is called pooling, or <strong>readout</strong>. It must be <strong>permutation-invariant</strong>: the numbering of the nodes is arbitrary, so changing it must not change the result. After that, the head works as before: $\hat y_G = \mathrm{Head}_\text{graph}(z_G)$.</p>
<p>Take a graph with three nodes, with vectors $(1,0)$, $(1,0)$ and $(0,3)$:</p>
<div class="tbl"><table>
<tr><th>Readout</th><th>$z_G$</th><th>In the example</th><th>What it keeps</th></tr>
<tr><td>Sum</td><td>$\sum_{v\in V} z_v$</td><td>$(2,\,3)$</td><td>the size of the graph and the total signal</td></tr>
<tr><td>Mean</td><td>$\tfrac{1}{|V|}\sum_{v\in V} z_v$</td><td>$(0.67,\,1)$</td><td>the average node; more stable when graph sizes differ a lot</td></tr>
<tr><td>Max (per component)</td><td>$\max_{v\in V} z_v$</td><td>$(1,\,3)$</td><td>the strongest activation: <em>whether</em> a pattern is present, not how often (a toxic group in a molecule)</td></tr>
</table></div>
<p>A link can be seen in the same way: it is a very small subgraph, so its head can also be a pooling (sum, mean or max) of two vectors.</p>
<details class="think"><summary><span>Graph A has 3 nodes, graph B has 6, and every node in both has embedding $z_v = (1, 0)$. Which readouts can tell them apart?</span></summary><div><p>Sum gives $(3,0)$ vs $(6,0)$: different. Mean gives $(1,0)$ for both, and so does max: identical. Mean and max cannot count, sum can. That is why GIN (previous pages) uses sum.</p></div></details>

<h2>Step 4: labels and loss</h2>
<p class="prio core"><b>Core</b> Above all the log-sigmoid loss. The cross-entropy formulas are standard material, and the regression loss is a detail (L13).</p>
<p>The model has given an answer. The <strong>loss</strong> is one number that says how wrong the answer is, and training changes the weights to make it smaller. To compute it we need the right answers, the labels.</p>
<h3>Where do the labels come from?</h3>
<p><strong>Supervised</strong> labels come from the application: labelled nodes $\{(v,y_v): v\in V_\text{lab}\}$, labelled pairs $\{((u,v),y_{uv}) : (u,v)\in P\}$ or labelled graphs $\{(G_i,y_i)\}_{i=1}^N$. Ask two questions: are the labels informative, and does the split look like the real use? A model for future molecules must be tested on molecules it never saw.</p>
<p><strong>Self-supervised</strong> labels come from the graph itself, so they are free. The idea is masking: BERT hides words, link prediction hides edges.</p>
<div class="tbl"><table>
<tr><th>Level</th><th>Self-supervised target</th></tr>
<tr><td>Node</td><td>$y_v = d_v$, $y_v = c_v$ (clustering), $y_v = \mathrm{PageRank}(v)$</td></tr>
<tr><td>Edge</td><td>link prediction, $y_{uv} = \mathbb{1}[(u,v)\in E]$: tell observed edges from sampled non-edges</td></tr>
<tr><td>Graph</td><td>predict global statistics; tell real from corrupted graphs; recognise whether two augmented views come from the same graph</td></tr>
</table></div>
<p>You hide a piece of the data, ask the model to guess it, and compare with the truth, which you already have. To guess well, the model must learn how the data are organised. There are three risks:</p>
<ul>
<li>a task that is too easy teaches trivial patterns;</li>
<li>a task unrelated to the final one gives useless representations;</li>
<li>message passing already encodes the local neighbourhood, so asking the model to rebuild it can be redundant.</li>
</ul>

<h3>Links: always the same trick</h3>
<p>We want high scores on true pairs and low scores on false pairs. So take <strong>the log-sigmoid of the score for true pairs, and the log-sigmoid of <em>minus</em> the score for false pairs</strong>:</p>
<div class="formula">$$\mathcal L_\text{link} = -\sum_{(u,v)\in E^+}\log\sigma\big(s(u,v)\big) - \sum_{(u,v)\in E^-}\log\sigma\big(-s(u,v)\big)$$</div>
<p>$E^+$ are the true pairs and $E^-$ the sampled non-edges. The formula has two halves, and each one pushes in its own direction:</p>
<ul>
<li>The first half is small when true pairs have <strong>large positive</strong> scores. It pulls linked nodes together.</li>
<li>The second half has a minus sign inside. It is small when false pairs have <strong>large negative</strong> scores. It pushes unlinked nodes apart. Without it the model could cheat: give a high score to everybody.</li>
</ul>
<p><strong>Why the log of a sigmoid?</strong> The sigmoid turns the score into the probability of a link. Minus the logarithm turns a probability into a <em>penalty</em>: 0 if the model gives probability 1 to the truth, and larger and larger as that probability goes to 0.</p>
<div class="tbl"><table>
<tr><th>Score $s$</th><th>Probability $\sigma(s)$</th><th>Penalty if the pair is true</th><th>Penalty if the pair is false</th></tr>
<tr><td>5</td><td>0.993</td><td>0.007</td><td>5.007</td></tr>
<tr><td>2</td><td>0.881</td><td>0.127</td><td>2.127</td></tr>
<tr><td>0 (no idea)</td><td>0.5</td><td>0.693</td><td>0.693</td></tr>
<tr><td>−5</td><td>0.007</td><td>5.007</td><td>0.007</td></tr>
</table></div>
<p>Being right costs almost nothing. Being unsure costs a little. Being sure and wrong costs a lot, so training works mostly on those pairs.</p>
<p><strong>Example.</strong> One true pair has score $s=2$, one false pair has $s=0.5$. Their losses are $-\log\sigma(2) = 0.127$ and $-\log\sigma(-0.5) = 0.974$, so $\mathcal L_\text{link} = 1.10$. Almost all of it comes from the false pair, whose score is too high. For a non-edge, a low score gives a low loss.</p>
<p>You have met this loss in GraRep and node2vec, and it returns in <a href="#knowledge-graphs">knowledge graphs</a>. Its usual name is <strong>binary cross-entropy (BCE)</strong>: the two classes are “edge” and “no edge”.</p>
<details class="think"><summary><span>Why this is the binary cross-entropy</span></summary><div>
<p>Let $y_i$ be 1 for a true pair and 0 for a false one, and $\hat p_i=\sigma(s_i)$. The BCE is</p>
<div class="formula">$$\mathrm{BCE}(y_i,\hat p_i) = -y_i\log\hat p_i - (1-y_i)\log(1-\hat p_i)$$</div>
<p>For a true pair only the first term is left, and for a false pair only the second. Since $1-\sigma(s) = \sigma(-s)$, they are exactly the two halves of $\mathcal L_\text{link}$.</p></div></details>

<h3>Choosing the false pairs</h3>
<p>The complement of a sparse graph is dense. With 1,000 nodes and 5,000 edges there are 499,500 pairs, so 494,500 non-edges: about 99 for each edge. Using them all is slow. It also unbalances the loss: a model that always answers “no edge” would be right 99% of the time and learn nothing. So we <strong>sample</strong> the false pairs, usually 5 to 10 per true pair. Which ones?</p>
<ul>
<li><strong>Far-apart pairs</strong> are too easy and teach little.</li>
<li><strong>Hard negatives</strong> are pairs with common neighbours but no edge: triadic closure says yes, the data say no. To get them right, the model must learn something finer than “close means linked”.</li>
<li><strong>Uniform or degree-aware?</strong> Uniform sampling takes any node with the same probability. Degree-aware sampling takes popular nodes more often. True edges often touch hubs, so with uniform negatives the model can win by learning only “popular means linked”.</li>
<li>In the course notebook, going from uniform to degree-aware negatives changes the ROC-AUC (the probability that a true pair gets a higher score than a false one), not drastically but enough to matter. So always report how you sample.</li>
</ul>
<div class="warn box"><div class="lbl">A missing edge is not always a false edge</div><p>Treating every missing pair as a true negative is right only if your data are complete. In biological networks, knowledge graphs and recommender systems, many non-edges are just <em>unobserved</em>. Negative sampling is therefore a modelling assumption, not an implementation detail, and your protocol must reflect what a missing edge means.</p></div>

<h3>Nodes and graphs: the standard losses</h3>
<p>For classes, use <strong>cross-entropy</strong>: look only at the probability that the model gave to the <em>correct</em> class, and pay minus its logarithm. It is the same penalty as above, with more than two classes. If the correct class got probability 0.9, the node pays 0.105. If it got 0.1, the node pays 2.303. The loss is the sum over the training nodes, where $c_v$ is the correct class of $v$:</p>
<div class="formula">$$\mathcal L_\text{node} = -\sum_{v\in V_\text{train}}\log\hat y_{v,c_v}$$</div>
<p>The GNN computes embeddings for <em>all</em> nodes, but the loss uses only the training labels. Graph classification uses the same formula with graphs as the unit.</p>
<p>To predict numbers, use the <strong>mean squared error (MSE)</strong>: the average of (true − predicted)². An error of 10 costs 100 times more than an error of 1, so a few outliers can dominate the loss.</p>
<details class="think"><summary><span>The general formulas: cross-entropy and regression</span></summary><div>
<p>Let $y_{ic}$ be 1 for the correct class $c_i$ and 0 otherwise. Only one term of the sum survives:</p>
<div class="formula">$$\mathrm{CE}(y_i,\hat y_i) = -\sum_{c=1}^C y_{ic}\log\hat y_{ic} = -\log \hat y_{i,c_i}$$</div>
<div class="formula">$$\mathrm{MSE}(y_i,\hat y_i) = \frac1q\sum_{j=1}^q (y_{ij}-\hat y_{ij})^2,\qquad \mathcal L_\text{graph-reg} = \sum_{G_i\in\mathcal D_\text{train}}\big\Vert \mathrm{Head}_\text{graph}(z_{G_i}) - y_{G_i}\big\Vert_2^2$$</div></div></details>
<div class="ml box"><div class="lbl">Logits in, loss out</div><p>In PyTorch, pass <em>raw scores</em> to the loss. <code>F.cross_entropy(logits, y)</code> applies log-softmax itself, and <code>F.binary_cross_entropy_with_logits(s, y)</code> applies the sigmoid itself, in a numerically stable way (no overflow with large scores). Applying softmax or sigmoid first is a classic bug: the model still trains, but worse. Use <code>.sigmoid()</code> or <code>.softmax(-1)</code> only when you need probabilities for a metric.</p></div>

<h2>Step 5: splitting nodes and graphs</h2>
<p class="prio core"><b>Core</b> Splitting is the core of this lecture (L13).</p>
<p>We hide some labels and use them at the end to check the model. This is a fair test only if the model could not use the hidden part. With ordinary data (independent examples, “i.i.d.”), you shuffle, cut, and you are done: a photo in the test set tells nothing to a photo in the training set.</p>
<p>On a graph the examples are connected. Through message passing, the vector of a training node can depend on the features of a test node. So one question decides everything: <strong>what information is available during training?</strong> There are two answers for nodes.</p>
<div class="tbl"><table>
<tr><th>During training, can the model see…</th><th>Transductive</th><th>Inductive</th></tr>
<tr><td>the features of test nodes?</td><td class="yes">yes</td><td class="no">no</td></tr>
<tr><td>the edges of test nodes?</td><td class="yes">yes</td><td class="no">no</td></tr>
<tr><td>the <strong>labels</strong> of test nodes?</td><td class="no">no</td><td class="no">no</td></tr>
</table></div>
<div class="cols">
  <div class="box"><div class="lbl">Transductive</div><p>There is <strong>one graph</strong>, with $V = V_\text{train}\cup V_\text{val}\cup V_\text{test}$, and messages travel on all of it. Only the validation and test <em>labels</em> are hidden, so the loss uses only the training nodes.</p><p>Like a crossword: the whole grid is in front of you, and some words are missing. Example: all papers and citations are known, some topics are missing.</p></div>
  <div class="box"><div class="lbl">Inductive</div><p>There are <strong>two graphs</strong>, $G_\text{train}=(V_\text{train},E_\text{train})$ and $G_\text{test}=(V_\text{test},E_\text{test})$, with $V_\text{train}\cap V_\text{test}=\emptyset$. Edges across the splits are removed.</p><p>Like a new crossword: only the skill helps. The model cannot rely on the identity of a node, so this is more demanding. Example: new users join a social network.</p></div>
  <div class="box"><div class="lbl">Graph-level</div><p>The data are many labelled graphs, $\mathcal D=\{(G_i,y_i)\}_{i=1}^N$, cut into $\mathcal D_\text{train}$, $\mathcal D_\text{val}$ and $\mathcal D_\text{test}$.</p><p>Each graph is one data point, and no edge joins two graphs. So this is the ordinary split, and it is <strong>naturally inductive</strong>: different molecules in train and test.</p></div>
</div>
<div class="fig" id="gp-fig-sp"><div class="figtitle">Transductive vs inductive on the same graph</div>
  <div class="controls">
    <button class="btn ghost on" id="gp-sp-tr" type="button">transductive</button>
    <button class="btn ghost" id="gp-sp-in" type="button">inductive</button>
    <button class="btn ghost" id="gp-sp-new" type="button">new random split</button>
  </div>
  <div class="stage" id="gp-sp-stage"></div>
  <div class="readout" id="gp-sp-read"></div>
  <p class="cap">Fill colour = split (peach train, blue validation, green test). Training nodes show their class (A/B); the others show “?” because their labels are hidden in both settings. Click a training node to see its 2-layer receptive field during training. In the transductive setting it often reaches validation and test nodes (allowed: their features and edges are visible, their labels are not). In the inductive setting the dashed cross-split edges are gone and the field stays inside <i>G</i><sub>train</sub>.</p>
</div>
<div class="warn box"><div class="lbl">Watch out</div><p>Transductive does <strong>not</strong> mean using test labels. It means that test nodes and their edges may be visible while learning. Something can still leak a little through the features, if they correlate with the labels. And a model with one-hot node IDs is transductive by construction, because it has no trained weights for the ID of a new node: do not present it as inductive.</p></div>
<p><strong>Fixed or random?</strong> The training set fits the parameters. The validation set selects the hyperparameters (choices such as the number of layers) and decides when to stop training. The test set gives the final number.</p>
<ul>
<li><strong>Fixed split</strong>: one partition for everybody, like Planetoid's split of Cora. Reproducible and comparable with papers.</li>
<li><strong>Random splits</strong>: repeat with several seeds and report mean ± standard deviation, so that a lucky split does not decide the result. This is good practice, even if many papers use one fixed split. It matters most on small datasets, where the split itself changes the result a lot. A random split can leak if you do not control the dependencies between the parts.</li>
</ul>
<details class="think"><summary><span>In PyG</span></summary><div><p><code>T.RandomNodeSplit(num_val=0.1, num_test=0.2)</code> creates the masks for a transductive split. For an inductive one, build the training graph with <code>train_graph = data.subgraph(data.train_mask)</code>, so that cross-split edges disappear.</p></div></details>

<h2>Step 5 for links: do not show the answer</h2>
<p class="prio core"><b>Core</b> The most important topic of L13.</p>
<p>In link prediction edges play <strong>two roles</strong>: they <strong>build</strong> the representation, and they are what you <strong>predict</strong>. We cannot give up the first role, because without links a graph is just a table. But if one edge plays both roles at once, the model can “predict” it by finding it in its own input. It is like an exam with the solution printed under the question. This mistake is very easy to make. The rule is:</p>
<div class="idea box"><p><strong>An edge cannot be used as input when it is also the target to be predicted.</strong></p></div>
<div class="box"><div class="lbl">The edge split in three lines</div><ol>
<li><strong>Divide the training edges:</strong> some are <strong>message-passing edges</strong> $E_\text{msg}$, the others are <strong>supervision edges</strong> $E_\text{sup}$.</li>
<li><strong>Encode:</strong> the GNN runs on $G_\text{msg}=(V,E_\text{msg})$ only. It never sees the supervision edges.</li>
<li><strong>Predict:</strong> the loss is computed on $E_\text{sup}$, together with sampled false pairs.</li>
</ol><p>So in training the model practises the same task it will have in the test: guess links that are <em>not</em> in its input.</p></div>
<p>The validation and test edges must be hidden too, so one graph is cut in four:</p>
<div class="formula">$$E = E_\text{train-msg}\cup E_\text{train-sup}\cup E_\text{val}\cup E_\text{test}$$</div>
<div class="tbl"><table>
<tr><th>Stage</th><th>Message passing on</th><th>Predict (positives)</th><th>Hidden</th></tr>
<tr><td>Training</td><td>$E_\text{train-msg}$</td><td>$E_\text{train-sup}$</td><td>$E_\text{val}$, $E_\text{test}$</td></tr>
<tr><td>Validation</td><td>$E_\text{train-msg}\cup E_\text{train-sup}$</td><td>$E_\text{val}$</td><td>$E_\text{test}$</td></tr>
<tr><td>Test</td><td>$E_\text{train-msg}\cup E_\text{train-sup}\cup E_\text{val}$</td><td>$E_\text{test}$</td><td>nothing</td></tr>
</table></div>
<p><strong>Example with 100 edges</strong>, cut into 60, 20, 10 and 10. In training, messages travel on 60 edges and the model predicts the other 20. In validation, messages travel on 80 edges and it predicts 10. In the test, messages travel on 90 edges and it predicts the last 10.</p>
<p>Why does the input grow? Think of time. At each stage the encoder sees what would be known at that moment, so the targets of one stage become input for the next. You need not delete the held-out edges; just do not pass messages on them. Negatives $E^-\subseteq (V\times V)\setminus E$ are sampled at every stage, and the loss is $\mathcal L_\text{link}$ from step 4.</p>
<div class="fig wide" id="gp-fig-ls"><div class="figtitle">Edge-split visualiser</div>
  <div class="controls">
    <label>validation <input type="range" id="gp-ls-val" min="5" max="30" step="1" value="15"><output id="gp-ls-valo">15%</output></label>
    <label>test <input type="range" id="gp-ls-test" min="5" max="30" step="1" value="15"><output id="gp-ls-testo">15%</output></label>
    <label>supervision share of train <input type="range" id="gp-ls-sup" min="10" max="60" step="5" value="30"><output id="gp-ls-supo">30%</output></label>
    <button class="btn ghost" id="gp-ls-shuf" type="button">reshuffle</button>
  </div>
  <div class="controls">
    <span>stage:</span>
    <button class="btn ghost on" id="gp-ls-s0" type="button">training</button>
    <button class="btn ghost" id="gp-ls-s1" type="button">validation</button>
    <button class="btn ghost" id="gp-ls-s2" type="button">test</button>
    <label><input type="checkbox" id="gp-ls-leak"> leaky setup (pass all edges to the encoder)</label>
  </div>
  <div class="row"><div class="stage" id="gp-ls-stage"></div><div id="gp-ls-legend" style="display:flex;flex-direction:column;gap:6px;font-family:var(--f-mono);font-size:.78rem;min-width:200px;flex:1"></div></div>
  <div class="readout" id="gp-ls-read"></div>
  <p class="cap">Solid lines are the message-passing input at this stage; thick dashed lines are the targets; faint dotted lines are hidden. The AUC numbers are computed live: an <em>untrained</em> 2-layer mean-aggregation encoder on random features, scoring pairs by cosine similarity, ranking the targets against every non-edge. Tick “leaky setup” and the same untrained encoder suddenly looks good, because each target edge is in its own input.</p>
</div>
<p><strong>Why does a leak inflate the score so much?</strong> If $(u,v)$ is in the message-passing graph, after one layer $h_u$ already contains $x_v$, and $h_v$ contains $x_u$. The two vectors become similar even if the model learned nothing.</p>
<p>Take two nodes with $x_u=(1,0)$ and $x_v=(0,1)$ and no other neighbours. The layer just sums a node and its neighbours, with no training at all:</p>
<div class="tbl"><table>
<tr><th>Is $(u,v)$ in the input?</th><th>$h_u$</th><th>$h_v$</th><th>Score $h_u^\top h_v$</th></tr>
<tr><td>no (correct)</td><td>$(1,0)$</td><td>$(0,1)$</td><td>0</td></tr>
<tr><td>yes (leak)</td><td>$(1,1)$</td><td>$(1,1)$</td><td><strong>2</strong></td></tr>
</table></div>
<p>The edge raised its own score. The test then measures “can you spot an edge you were shown?”, which is not the real task.</p>
<details class="think"><summary><span>A classmate writes <code>z = model(data.x, data.edge_index)</code> with the <em>original, unsplit</em> <code>data</code> and evaluates on the test edges. Test AUC is 0.99 (1 is perfect, 0.5 is random guessing). What happened?</span></summary><div><p>The original <code>edge_index</code> contains the test edges, so every test edge is part of the message-passing graph: exactly the leaky setup in the figure. The evaluation must use <code>test_data.edge_index</code>, which contains train and validation edges but not the test edges.</p></div></details>
<details class="think"><summary><span>The code: the four-way split and a complete link-prediction loop in PyG</span></summary><div>
<pre><code>import torch, torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score

split = T.RandomLinkSplit(num_val=0.1, num_test=0.1, is_undirected=True,
                          add_negative_train_samples=False,  # fresh negatives every epoch instead
                          disjoint_train_ratio=0.3)          # 30% of train edges = E_train-sup
dataset = Planetoid('data', 'Cora', transform=T.Compose([T.NormalizeFeatures(), split]))
train_data, val_data, test_data = dataset[0]
# train_data.edge_index        = E_train-msg          train_data.edge_label_index = E_train-sup
# val_data.edge_index          = E_train-msg + sup    val_data.edge_label_index   = E_val + negatives
# test_data.edge_index         = ... + E_val          test_data.edge_label_index  = E_test + negatives</code></pre>
<p><code>disjoint_train_ratio</code> is the $E_\text{train-msg}$ / $E_\text{train-sup}$ split. With the default 0, the training targets are also training message edges. Validation and test stay clean, but the model is trained on a leaky task and meets a different situation at evaluation time.</p>
<p>The loop, with a dot-product head:</p>
<pre><code>class Encoder(torch.nn.Module):
    def __init__(self, d_in, d_hid):
        super().__init__()
        self.c1, self.c2 = SAGEConv(d_in, d_hid), SAGEConv(d_hid, d_hid)
    def forward(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.c2(h, edge_index)

def decode(z, pairs):                        # dot-product head: s(u,v) = z_u . z_v
    return (z[pairs[0]] * z[pairs[1]]).sum(dim=-1)

model = Encoder(dataset.num_features, 64)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

def train_epoch():
    model.train(); opt.zero_grad()
    z = model(train_data.x, train_data.edge_index)            # message passing on E_train-msg only
    pos = train_data.edge_label_index                          # E_train-sup
    known = torch.cat([train_data.edge_index, pos], dim=1)     # never sample a known edge as negative
    neg = negative_sampling(known, num_nodes=train_data.num_nodes, num_neg_samples=pos.size(1))
    pairs = torch.cat([pos, neg], dim=1)
    y = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))])
    loss = F.binary_cross_entropy_with_logits(decode(z, pairs), y)   # = L_link
    loss.backward(); opt.step()
    return loss.item()

@torch.no_grad()
def evaluate(data):                                            # val_data or test_data
    model.eval()
    z = model(data.x, data.edge_index)                         # the stage-specific message graph
    s = decode(z, data.edge_label_index).sigmoid()
    return roc_auc_score(data.edge_label.numpy(), s.numpy())

best_val, best_test = 0, 0
for epoch in range(1, 201):
    loss = train_epoch()
    val_auc = evaluate(val_data)
    if val_auc &gt; best_val:                                     # model selection on validation only
        best_val, best_test = val_auc, evaluate(test_data)
print(f'val AUC {best_val:.3f}  test AUC {best_test:.3f}')</code></pre>
</div></details>

<h2>When the graph is too large: sampling</h2>
<p class="prio none"><b>No label</b> From the typed notes of L13. The same sampling idea is <strong>core</strong> in L11 (<a href="#gnn-aggregators">GraphSAGE</a>).</p>
<p>Training on the full graph costs $O(|E|d)$ per layer for the messages plus $O(|V|d^2)$ for the node-wise transforms, and every activation must stay in memory. The obvious fix is to work on a few nodes at a time (a <strong>mini-batch</strong>). But a target node needs its neighbours, which need theirs, and so on. Even a small batch pulls in a large part of the graph: the <strong>neighbourhood explosion</strong>.</p>
<p><strong>Neighbourhood sampling</strong> keeps only $s_\ell$ random neighbours per node at each hop. With $B$ targets and $L$ layers, the number of nodes involved is about</p>
<div class="formula">$$B\,\big(1 + s_L + s_Ls_{L-1} + \dots + s_Ls_{L-1}\cdots s_1\big)$$</div>
<p>Read the bracket as the size of one tree: 1 is the target, $s_L$ its sampled neighbours, the next term the neighbours of those. With $B=512$, 25 neighbours and then 10, it is $512\cdot(1+25+250)=141{,}312$ at most. Without sampling, replace each $s_\ell$ by the average degree and watch it explode. Sampling bounds the cost and introduces an approximation. It also regularises, because each epoch (one full pass over the data) sees a different computational graph.</p>
<div class="fig" id="gp-fig-nx"><div class="figtitle">Neighbourhood explosion calculator</div>
  <div class="controls">
    <label>dataset <select id="gp-nx-ds"></select></label>
    <label>batch <i>B</i> <input type="range" id="gp-nx-B" min="0" max="6" step="1" value="4"><output id="gp-nx-Bo"></output></label>
    <label>layers <i>L</i> <input type="range" id="gp-nx-L" min="1" max="4" step="1" value="2"><output id="gp-nx-Lo"></output></label>
    <label>avg degree <input type="range" id="gp-nx-d" min="2" max="500" step="1" value="50"><output id="gp-nx-do"></output></label>
  </div>
  <div class="controls" id="gp-nx-fan"></div>
  <div class="stage" id="gp-nx-bars"></div>
  <div class="stage" id="gp-nx-tree"></div>
  <div class="readout" id="gp-nx-read"></div>
  <p class="cap">Grey bars: nodes needed at each hop with the full neighbourhood (capped at the size of the graph). Blue bars: with sampling. The scale is logarithmic, so each grid line is ×10. The tree below shows the sampled computation tree of a single target (drawn with at most 4 children per node). Try Reddit with 3 layers and no sampling: one batch already touches the whole graph.</p>
</div>
<ul>
<li><strong>Neighbour sampling</strong> (GraphSAGE, PinSage) builds a computation tree around each target. You control the cost exactly, but edges among sampled nodes that are not on the tree are ignored.</li>
<li><strong>Subgraph sampling</strong> (Cluster-GCN, GraphSAINT) samples a smaller graph $G_S=(V_S,E_S)$ and runs ordinary message passing inside it. All edges among the sampled nodes are kept, so local connectivity is preserved better. Good when the graph does not fit in memory.</li>
</ul>
<details class="think"><summary><span>The code: mini-batches with NeighborLoader</span></summary><div>
<pre><code>from torch_geometric.loader import NeighborLoader
loader = NeighborLoader(data, num_neighbors=[25, 10],    # hop 1: 25 neighbours, hop 2: 10 each
                        batch_size=512, input_nodes=data.train_mask, shuffle=True)
for batch in loader:
    opt.zero_grad()
    out = model(batch.x, batch.edge_index)
    n = batch.batch_size                                  # the first n rows are the target nodes
    loss = F.cross_entropy(out[:n], batch.y[:n])
    loss.backward(); opt.step()</code></pre>
<p>Note the order: PyG's <code>num_neighbors[0]</code> is the hop nearest the targets, which is $s_L$ in the formula. For link prediction use <code>LinkNeighborLoader</code>; for subgraph sampling, <code>ClusterLoader</code> and <code>GraphSAINTRandomWalkSampler</code>.</p>
</div></details>

<h2>Inside one layer of the encoder</h2>
<p class="prio none"><b>No label</b> From the typed notes of L13: batch norm, dropout, activation and other choices.</p>
<p>A practical layer is a chain of small parts: $h_v^{(\ell+1)} = \mathrm{AGG}^{(\ell)}\{\psi^{(\ell)}(h_u^{(\ell)}): u\in\mathcal N(v)\}$, where $\psi^{(\ell)}$ groups the linear map, normalisation, dropout, activation, and attention or gating. The notes stress that these choices matter for performance as much as the name of the architecture. Three of them appear in the code of the course notebook:</p>
<ul>
<li><strong>Batch normalisation</strong> puts each coordinate on a common scale, so the numbers do not explode or vanish from layer to layer.</li>
<li><strong>Activation</strong> (usually ReLU, which replaces negative numbers with 0) makes the layer nonlinear. Without it, many layers would be equal to one.</li>
<li><strong>Dropout</strong> switches off random entries during training, so the model cannot depend on a single one. It fights overfitting, that is, learning the training data by heart.</li>
</ul>
<p>The one distinction to remember is between two ways of weighting messages:</p>
<ul>
<li><strong>Attention</strong> <em>redistributes</em> importance. Its weights sum to 1, so a neighbour gains only if another loses.</li>
<li><strong>Gating</strong> decides how much of each message gets through, one message at a time. Every gate can be closed at once.</li>
</ul>
<p><strong>Example.</strong> A node has two neighbours, and both are useless: each gets the score $-4$. Attention gives them weights $0.5$ and $0.5$, because something must sum to 1. Two gates give $0.018$ and $0.018$: almost nothing passes.</p>
<details class="think"><summary><span>Each part, with its formula and one block in code</span></summary><div>
<ul>
<li><strong>Linear map</strong>: $m_u^{(\ell)} = W^{(\ell)}h_u^{(\ell)}$, before aggregation, $\sum_{u}W^{(\ell)}h_u^{(\ell)}$, or after, $W^{(\ell)}\sum_{u}h_u^{(\ell)}$. For sum aggregation these are equal; the order only changes the cost. Sharing one $W^{(\ell)}$ across all neighbours keeps permutation invariance.</li>
<li><strong>Batch normalisation</strong> keeps the scale stable across layers. On $H\in\mathbb{R}^{B\times d}$, per dimension $j$: $\mu_j=\frac1B\sum_i H_{ij}$, $\sigma_j^2=\frac1B\sum_i (H_{ij}-\mu_j)^2$, $\hat H_{ij}=(H_{ij}-\mu_j)/\sqrt{\sigma_j^2+\epsilon}$, $Y_{ij}=\gamma_j\hat H_{ij}+\beta_j$ with learned $\gamma_j,\beta_j$. Nodes in a graph mini-batch are correlated, so the statistics are less clean than with i.i.d. data. It still works well in practice.</li>
<li><strong>Dropout</strong> (inverted) sets random entries to zero while training: $r_j\sim\mathrm{Bernoulli}(1-p)$, $\tilde h = (r\odot h)/(1-p)$. Dividing by $1-p$ keeps the expected activation unchanged, so nothing has to be rescaled at test time. It can act on input features, hidden embeddings or messages. The graph version is <strong>edge dropout</strong>: remove random edges at each epoch.</li>
<li><strong>Activations</strong>: without them, stacked layers collapse into one linear map of features and adjacency. ReLU $\max(x,0)$ in hidden layers; PReLU $\max(x,0)+a\min(x,0)$ with a learnable slope $a$; sigmoid for probabilities and gates (it saturates for large $|x|$).</li>
<li><strong>Attention</strong>: $m_v^{(\ell)}=\sum_{u\in\mathcal N(v)}\alpha_{vu}^{(\ell)}m_u^{(\ell)}$ with $\alpha_{vu}\ge0$ and $\sum_u\alpha_{vu}=1$.</li>
<li><strong>Gating</strong>: $g_{vu}^{(\ell)}=\sigma(a_{vu}^{(\ell)})$ and $\tilde m_{u\to v}^{(\ell)} = g_{vu}^{(\ell)}\odot m_{u\to v}^{(\ell)}$. The gate is one number per message (scalar) or one per dimension (vector).</li>
<li><strong>Parameter sharing across layers</strong>, $\theta^{(1)}=\dots=\theta^{(L)}$, like a recurrent network: fewer parameters, better generalisation with few labels, more stable deep message passing.</li>
</ul>
<p>Attention and gating add parameters, so both need regularisation. The toolkit in the notes: dropout, weight decay, early stopping on validation, edge dropout, and neighbour or subgraph sampling.</p>
<pre><code>from torch_geometric.nn import GCNConv
from torch_geometric.utils import dropout_edge

class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv, self.bn = GCNConv(d, d), torch.nn.BatchNorm1d(d)
    def forward(self, x, edge_index):
        edge_index, _ = dropout_edge(edge_index, p=0.2, training=self.training)  # edge dropout
        h = self.conv(x, edge_index)                                            # linear + aggregate
        h = F.relu(self.bn(h))                                                  # normalise, activate
        return F.dropout(h, p=0.5, training=self.training)                      # feature dropout</code></pre>
</div></details>

<h2>Step 6: evaluation, and a checklist before you report a number</h2>
<p class="prio none"><b>No label</b> From the typed notes. Points 1 to 3 repeat core ideas from the sections above.</p>
<p>First, what the metrics of the table at the top of the page measure:</p>
<div class="tbl"><table>
<tr><th>Metric</th><th>In words</th><th>Used for</th></tr>
<tr><td>Accuracy</td><td>fraction of correct answers</td><td>balanced classes</td></tr>
<tr><td>Macro-F1</td><td>one quality score per class (it balances false alarms and misses), then the average: a rare class counts as much as a common one</td><td>unbalanced classes</td></tr>
<tr><td>ROC-AUC</td><td>probability that a random true example scores above a random false one: 1 is perfect, 0.5 is random</td><td>links, yes/no labels</td></tr>
<tr><td>Hits@K, MRR</td><td>how high the true answer is in a ranking (see <a href="#knowledge-graphs">knowledge graphs</a>)</td><td>links, facts</td></tr>
<tr><td>MAE, RMSE</td><td>average size of the error. RMSE squares the errors first, so large ones weigh more</td><td>regression</td></tr>
</table></div>
<p>Then the checklist:</p>
<ol>
<li><strong>Transductive or inductive?</strong> Say which. One-hot IDs or shallow embeddings mean transductive.</li>
<li><strong>Is there leakage in link prediction?</strong> Check which <code>edge_index</code> each forward pass receives, separately for training, validation and test.</li>
<li><strong>Are missing edges really negative?</strong> State how you sample negatives.</li>
<li><strong>Does the metric match the use?</strong> Accuracy means nothing on very unbalanced binary tasks: with 1% of fraud, “never fraud” is 99% accurate. Link prediction wants ranking or threshold-free metrics (AUC, Hits@K, MRR).</li>
<li><strong>Which computational graph?</strong> Virtual edges or nodes, sampling and edge removal change the model. Report and justify them: naming the layer is not enough.</li>
<li><strong>Is the test set used once?</strong> Tune on validation only (see the <a href="#ml-toolbox">ML toolbox</a>).</li>
<li><strong>Is the comparison fair?</strong> Use the same split protocol as the paper. A random split and the public split of the same dataset can differ by several accuracy points.</li>
</ol>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“A GNN is an encoder that gives one vector per node. The task comes from the head: a classifier on a node, a score on a pair, or a pooling over the graph. I also choose the graph on which messages travel. For links the loss is the log-sigmoid of the score on true pairs, and of minus the score on sampled false pairs. Splitting is the delicate part. In the transductive setting test nodes are visible but their labels are hidden; in the inductive setting they are absent. In link prediction, edges both build the representation and are predicted, so I separate message-passing edges from supervision edges. Otherwise the model sees the answer in its input.”</p></div>

<h2>Papers from the exam list</h2>
<p>Both recommender papers on the list are <strong>link prediction on a bipartite user–item graph</strong>. Users and items are the two node sets; an interaction (a click, a pin saved to a board, a rating) is an edge. Recommending means scoring the missing user–item pairs and showing the top of the ranking, so everything on this page applies: an encoder over the bipartite graph, an edge head (dot product or MLP), BCE or a ranking loss with negative samples, a leakage-free edge split (often by time), and ranking metrics such as Hits@K and MRR. Two co-interacted items are at distance 2, which is the $A + A^2$ trick from section 2.</p>
<div class="box">
<div class="paper"><b>Graph Convolutional Neural Networks for Web-Scale Recommender Systems (PinSage)</b><span class="who">Ying, He, Chen, Eksombatchai, Hamilton, Leskovec · KDD 2018</span><div class="tags"><span class="chip">recommendation</span><span class="chip">sampling</span></div>
<p class="note">A GraphSAGE-style encoder run on Pinterest's pin–board graph with billions of nodes. Its key ideas are exactly those of the sampling section: neighbourhoods are defined by short random walks (the most-visited nodes become the sampled neighbours, with visit counts as importance weights in the aggregation), training uses mini-batches of computation trees, and a max-margin ranking loss with increasingly hard negatives. To implement it on a public dataset (MovieLens, Amazon reviews), build the bipartite graph, use <code>NeighborLoader</code> or a random-walk sampler, a dot-product head, and evaluate Hits@K / MRR on held-out interactions.</p></div>
<div class="paper"><b>Graph Neural Networks for Social Recommendation (GraphRec)</b><span class="who">Fan, Ma, Li, He, Zhao, Tang, Yin · WWW 2019</span><div class="tags"><span class="chip">recommendation</span><span class="chip">attention</span></div>
<p class="note">Combines two graphs: the user–item rating graph and the user–user social graph. A user's representation aggregates the items they rated (with the rating as an “opinion” embedding) and their friends, both with attention; an item's representation aggregates the users who rated it. The head concatenates user and item vectors and passes them through an MLP to predict the rating, trained with MSE, so it is edge-level <em>regression</em> with a concatenation head. Evaluated with MAE and RMSE on the Ciao and Epinions datasets.</p></div>
</div>
`,
  init(root) {
    const { el, graph, plot, color, fmt, la, rng } = MLG;
    const q = s => root.querySelector(s);
    const tok = color.token;

    // ---------- shared 13-node graph (figures: split, edge split) ----------
    const P13 = [[60, 60], [170, 40], [285, 55], [400, 45], [40, 170], [150, 150], [265, 160], [375, 145], [470, 190], [80, 265], [200, 255], [320, 265], [440, 280]];
    const E13 = [[0, 1], [0, 4], [0, 5], [1, 2], [1, 5], [1, 6], [2, 3], [2, 6], [2, 7], [3, 7], [3, 8], [4, 5], [4, 9], [5, 6], [5, 10], [6, 7], [6, 10], [6, 11], [7, 8], [7, 11], [8, 12], [9, 10], [10, 11], [11, 12]];
    const N13 = P13.length;
    const nodes13 = () => P13.map((p, i) => ({ id: i, x: p[0], y: p[1], label: String(i) }));
    function shuffle(arr, R) { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
    function dash(api, fn) { api.svg.querySelectorAll('path.g-edge').forEach((p, i) => { const d = fn(i); p.style.strokeDasharray = d || ''; }); }

    // ---------- pipeline (static) ----------
    (function () {
      const W = 520, H = 158, svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'GNN pipeline' });
      const defs = el('defs', {}, svg); const m = el('marker', { id: 'gp-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto' }, defs);
      el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--muted)' }, m);
      const boxes = [
        [10, 12, 'Graph G, features X', 'raw → computational graph'], [185, 12, 'GNN encoder', 'L message-passing layers'], [360, 12, 'Embeddings z_v', 'one vector per node'],
        [360, 96, 'Prediction head g_φ', 'node · edge · graph'], [185, 96, 'Predictions ŷ', 'class probs / scores / values'], [10, 96, 'Loss + metrics', 'CE, BCE, MSE · acc, AUC']];
      boxes.forEach(([x, y, t, s], i) => {
        el('rect', { x, y, width: 150, height: 50, rx: 9, style: `fill:${i === 1 || i === 3 ? 'var(--node-soft)' : 'var(--sunk)'};stroke:${i === 1 || i === 3 ? 'var(--node)' : 'var(--line)'};stroke-width:1.5` }, svg);
        el('text', { x: x + 75, y: y + 21, 'text-anchor': 'middle', text: t, style: 'fill:var(--ink);font:650 12.5px var(--f-display)' }, svg);
        el('text', { x: x + 75, y: y + 38, 'text-anchor': 'middle', text: s, style: 'fill:var(--muted);font:10px var(--f-mono)' }, svg);
      });
      const arr = (x1, y1, x2, y2) => el('line', { x1, y1, x2, y2, 'marker-end': 'url(#gp-arr)', style: 'stroke:var(--muted);stroke-width:1.6' }, svg);
      arr(161, 37, 183, 37); arr(336, 37, 358, 37); arr(435, 63, 435, 94); arr(359, 121, 337, 121); arr(184, 121, 162, 121);
      el('text', { x: 260, y: 82, 'text-anchor': 'middle', text: 'gradients flow back through head and encoder', style: 'fill:var(--mark);font:italic 10.5px var(--f-mono)' }, svg);
      q('#gp-pipe').appendChild(svg);
    })();

    // ---------- computational-graph editor ----------
    (function () {
      const stage = q('#gp-cg-stage'), read = q('#gp-cg-read');
      const papers = ['P1', 'P2', 'P3', 'P4'], authors = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6'];
      const pos = { P1: [110, 62], P2: [210, 62], P3: [310, 62], P4: [410, 62], a1: [60, 222], a2: [140, 222], a3: [220, 222], a4: [300, 222], a5: [380, 222], a6: [460, 222], V: [500, 142] };
      const raw = [['P1', 'a1'], ['P1', 'a2'], ['P2', 'a2'], ['P2', 'a3'], ['P3', 'a3'], ['P3', 'a4'], ['P3', 'a5'], ['P4', 'a5'], ['P4', 'a6']];
      const all = [...papers, ...authors];
      const nb = id => raw.filter(e => e.includes(id)).map(e => e[0] === id ? e[1] : e[0]);
      const two = [];
      all.forEach((u, i) => all.forEach((v, j) => { if (j > i && !nb(u).includes(v) && nb(u).some(w => nb(v).includes(w))) two.push([u, v]); }));
      let a2 = false, vn = false, sel = ['a1', 'a6'], pick = 0;
      const bA2 = q('#gp-cg-a2'), bVN = q('#gp-cg-vn');
      function bfs(edges, s, t) {
        const adj = {}; edges.forEach(([u, v]) => { (adj[u] = adj[u] || []).push(v); (adj[v] = adj[v] || []).push(u); });
        const par = { [s]: null }, Q = [s];
        while (Q.length) { const x = Q.shift(); if (x === t) break; (adj[x] || []).forEach(y => { if (!(y in par)) { par[y] = x; Q.push(y); } }); }
        if (!(t in par)) return null; const path = [t]; while (par[path[0]] != null) path.unshift(par[path[0]]); return path;
      }
      function draw() {
        bA2.classList.toggle('on', a2); bVN.classList.toggle('on', vn);
        const edges = raw.map(e => ({ s: e[0], t: e[1], kind: 0 }));
        if (a2) two.forEach(([u, v]) => { const top = u[0] === 'P'; const gap = Math.abs(pos[v][0] - pos[u][0]); edges.push({ s: u, t: v, kind: 1, bend: (top ? -1 : 1) * (14 + gap * 0.12) }); });
        if (vn) all.forEach(u => edges.push({ s: 'V', t: u, kind: 2 }));
        const ids = vn ? [...all, 'V'] : all;
        const nodes = ids.map(id => ({ id, x: pos[id][0], y: pos[id][1], label: id === 'V' ? 'v*' : id, r: id === 'V' ? 13 : 15 }));
        stage.innerHTML = '';
        const api = graph(stage, { nodes, edges }, { width: 520, height: 280, drag: false, label: 'author–paper graph' });
        const E = edges.map(e => [e.s, e.t]);
        const pRaw = bfs(raw, sel[0], sel[1]), pComp = bfs(E, sel[0], sel[1]);
        const onPath = new Set(); if (pComp) for (let k = 0; k + 1 < pComp.length; k++) { onPath.add(pComp[k] + '|' + pComp[k + 1]); onPath.add(pComp[k + 1] + '|' + pComp[k]); }
        api.edgeStyle(e => onPath.has(e.s + '|' + e.t) ? { hot: true } : e.kind === 1 ? { color: 'var(--mark)', width: 1.6 } : e.kind === 2 ? { color: 'var(--c4)', width: 1.1, dim: false } : {});
        dash(api, i => edges[i].kind === 2 && !onPath.has(edges[i].s + '|' + edges[i].t) ? '3 4' : '');
        api.nodeStyle(n => ({ fill: n.id === 'V' ? 'var(--c4)' : n.id[0] === 'P' ? 'var(--c6)' : 'var(--node)', ring: sel.includes(n.id) }));
        api.onClick(id => { sel[pick] = id; pick = 1 - pick; if (sel[0] === sel[1]) sel[1] = sel[0] === 'a6' ? 'a1' : 'a6'; draw(); });
        const dR = pRaw ? pRaw.length - 1 : '∞', dC = pComp ? pComp.length - 1 : '∞';
        read.textContent = `pair ${sel[0]} → ${sel[1]}   (click two nodes to change it)\n` +
          `raw graph:           distance ${dR}  ⇒ needs ${dR} layers   |E_raw|  = ${raw.length}\n` +
          `computational graph: distance ${dC}  ⇒ needs ${dC} layers   |E_comp| = ${edges.length}` +
          (a2 ? `\n  + ${two.length} two-hop edges (author–author = co-authorship, paper–paper = shared author)` : '') +
          (vn ? `\n  + ${all.length} edges to v*: every pair is now ≤ 2 hops apart, but all long-range traffic squeezes through one vector` : '') +
          `\nshortest path: ${pComp ? pComp.join(' – ') : 'none'}`;
      }
      bA2.addEventListener('click', () => { a2 = !a2; draw(); });
      bVN.addEventListener('click', () => { vn = !vn; draw(); });
      draw();
    })();

    // ---------- prediction-head playground ----------
    (function () {
      const Rs = { I: [[1, 0], [0, 1]], rot: [[0, -1], [1, 0]], shear: [[1, 1], [0, 1]], sym: [[2, 0], [0, 0.5]] };
      const wu = [0.9, -0.4], wv = [0.3, 0.8], b = 0;
      let zu = [1.4, 0.6], zv = [0.5, 1.5];
      const selR = q('#gp-hd-R'), selY = q('#gp-hd-y');
      const S = 300, LIM = 2.5, sc = v => S / 2 + v / LIM * (S / 2 - 14);
      const inv = p => (p - S / 2) / (S / 2 - 14) * LIM;
      const sig = s => 1 / (1 + Math.exp(-s));
      const svg = el('svg', { viewBox: `0 0 ${S} ${S}`, width: S, role: 'img', 'aria-label': 'two embedding vectors', style: 'touch-action:none' });
      q('#gp-hd-plane').appendChild(svg);
      const defs = el('defs', {}, svg);
      [['u', '--node'], ['v', '--mark'], ['r', '--muted']].forEach(([k, c]) => { const m = el('marker', { id: 'gp-hd-m' + k, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' }, defs); el('path', { d: 'M0,1 L10,5 L0,9 z', style: `fill:var(${c})` }, m); });
      for (let g = -2; g <= 2; g++) { el('line', { x1: sc(g), x2: sc(g), y1: 6, y2: S - 6, style: `stroke:var(--line);stroke-width:${g === 0 ? 1.4 : 0.7}` }, svg); el('line', { y1: sc(g), y2: sc(g), x1: 6, x2: S - 6, style: `stroke:var(--line);stroke-width:${g === 0 ? 1.4 : 0.7}` }, svg); }
      const lRz = el('line', { 'marker-end': 'url(#gp-hd-mr)', style: 'stroke:var(--muted);stroke-width:1.6;stroke-dasharray:4 3' }, svg);
      const lu = el('line', { 'marker-end': 'url(#gp-hd-mu)', style: 'stroke:var(--node);stroke-width:2.6' }, svg);
      const lv = el('line', { 'marker-end': 'url(#gp-hd-mv)', style: 'stroke:var(--mark);stroke-width:2.6' }, svg);
      const tRz = el('text', { class: 'p-tick', text: 'R z_v' }, svg);
      const hu = el('circle', { r: 9, style: 'fill:var(--node);fill-opacity:.25;stroke:var(--node);cursor:grab' }, svg);
      const hv = el('circle', { r: 9, style: 'fill:var(--mark);fill-opacity:.25;stroke:var(--mark);cursor:grab' }, svg);
      const tu = el('text', { class: 'p-label', text: 'z_u' }, svg), tv = el('text', { class: 'p-label', text: 'z_v' }, svg);
      function drag(handle, setter) {
        handle.addEventListener('pointerdown', ev => {
          ev.preventDefault(); handle.setPointerCapture(ev.pointerId);
          const mv = e => { const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY; const p = pt.matrixTransform(svg.getScreenCTM().inverse()); setter([Math.max(-LIM, Math.min(LIM, inv(p.x))), Math.max(-LIM, Math.min(LIM, -inv(p.y)))]); draw(); };
          const up = () => { handle.removeEventListener('pointermove', mv); handle.removeEventListener('pointerup', up); };
          handle.addEventListener('pointermove', mv); handle.addEventListener('pointerup', up);
        });
      }
      drag(hu, v => { zu = v; }); drag(hv, v => { zv = v; });
      q('#gp-hd-swap').addEventListener('click', () => { [zu, zv] = [zv, zu]; draw(); });
      selR.addEventListener('change', draw); selY.addEventListener('change', draw);
      function heads(a, c) {
        const R = Rs[selR.value], Rc = [R[0][0] * c[0] + R[0][1] * c[1], R[1][0] * c[0] + R[1][1] * c[1]];
        return { dot: la.dot(a, c), cat: la.dot(wu, a) + la.dot(wv, c) + b, bil: la.dot(a, Rc), Rc };
      }
      function draw() {
        const h = heads(zu, zv), hs = heads(zv, zu), y = +selY.value;
        const set = (ln, v, t) => { ln.setAttribute('x1', sc(0)); ln.setAttribute('y1', sc(0)); ln.setAttribute('x2', sc(v[0])); ln.setAttribute('y2', sc(-v[1])); if (t) { t.setAttribute('x', sc(v[0]) + 8); t.setAttribute('y', sc(-v[1]) - 8); } };
        set(lu, zu, tu); set(lv, zv, tv);
        const rc = h.Rc.map(x => Math.max(-LIM, Math.min(LIM, x))); set(lRz, rc, tRz); const showR = selR.value !== 'I'; lRz.style.display = tRz.style.display = showR ? '' : 'none';
        hu.setAttribute('cx', sc(zu[0])); hu.setAttribute('cy', sc(-zu[1])); hv.setAttribute('cx', sc(zv[0])); hv.setAttribute('cy', sc(-zv[1]));
        const rows = [['dot product', 'z_u·z_v', h.dot, hs.dot, 'c1'], ['concat + linear', 'w_u·z_u + w_v·z_v', h.cat, hs.cat, 'c3'], ['bilinear', 'z_uᵀ R z_v', h.bil, hs.bil, 'c4']];
        const bce = s => -(y * Math.log(sig(s)) + (1 - y) * Math.log(1 - sig(s)));
        let t = '<table class="mat" style="font-size:.8rem"><tr><th>head</th><th>score s</th><th>σ(s)</th><th>BCE (y=' + y + ')</th><th>s after swap</th></tr>';
        rows.forEach(r => { const same = Math.abs(r[2] - r[3]) < 1e-9; t += `<tr><td style="text-align:left"><span style="color:var(--${r[4]})">●</span> ${r[0]}</td><td>${fmt(r[2])}</td><td>${sig(r[2]).toFixed(3)}</td><td>${bce(r[2]).toFixed(3)}</td><td style="${same ? '' : 'background:var(--mark-soft)'}">${fmt(r[3])}${same ? ' (same)' : ' (differs)'}</td></tr>`; });
        q('#gp-hd-tab').innerHTML = t + '</table>';
        const curve = []; for (let s = -6; s <= 6.001; s += 0.1) curve.push([s, sig(s)]);
        plot(q('#gp-hd-sig'), { width: 240, height: 200, x: [-6, 6], y: [0, 1], xticks: 4, xlabel: 'score s', ylabel: 'σ(s)', lines: [{ pts: curve, color: tok('--muted') }],
          points: rows.map(r => ({ x: Math.max(-6, Math.min(6, r[2])), y: sig(r[2]), color: tok('--' + r[4]), r: 6, title: r[0] })) });
      }
      draw();
    })();

    // ---------- transductive vs inductive ----------
    (function () {
      const stage = q('#gp-sp-stage'), read = q('#gp-sp-read');
      const cls = P13.map(p => p[0] < 260 ? 'A' : 'B');
      let mode = 'tr', seed = 4, split, sel = null, api;
      const SPC = { train: 'var(--c2)', val: 'var(--c1)', test: 'var(--c3)' };
      function makeSplit() { const R = rng(seed); const order = shuffle([...Array(N13).keys()], R); split = []; order.forEach((v, k) => { split[v] = k < 7 ? 'train' : k < 10 ? 'val' : 'test'; }); }
      function draw() {
        q('#gp-sp-tr').classList.toggle('on', mode === 'tr'); q('#gp-sp-in').classList.toggle('on', mode === 'in');
        const cross = E13.map(([u, v]) => split[u] !== split[v]);
        const usable = E13.filter((e, i) => mode === 'tr' || !cross[i]);
        let field = null;
        if (sel != null) {
          field = new Map([[sel, 0]]); let frontier = [sel];
          for (let k = 1; k <= 2; k++) { const nx = []; frontier.forEach(x => usable.forEach(([a, b]) => { const y = a === x ? b : b === x ? a : null; if (y != null && !field.has(y)) { field.set(y, k); nx.push(y); } })); frontier = nx; }
        }
        stage.innerHTML = '';
        api = graph(stage, { nodes: nodes13(), edges: E13 }, { width: 510, height: 310, drag: false, label: 'node split' });
        api.nodeStyle((n, i) => ({ fill: SPC[split[i]], label: split[i] === 'train' ? cls[i] : '?', ring: i === sel, dim: field ? !field.has(i) : false }));
        api.edgeStyle((e, i) => {
          const removed = mode === 'in' && cross[i];
          const inField = field && field.has(e.s) && field.has(e.t) && usable.includes(E13[i]);
          return removed ? { color: 'var(--bad)', width: 1.2, dim: true } : inField ? { hot: true } : field ? { dim: true } : {};
        });
        dash(api, i => (mode === 'in' && cross[i]) ? '4 4' : '');
        api.onClick(id => { sel = sel === id ? null : id; draw(); });
        const nCross = cross.filter(Boolean).length, cnt = s => split.filter(x => x === s).length;
        let txt = mode === 'tr'
          ? `TRANSDUCTIVE: one graph, all ${N13} nodes and all ${E13.length} edges used for message passing.\nloss on the ${cnt('train')} training labels only; ${cnt('val')} val and ${cnt('test')} test nodes keep their features and edges but hide their labels.`
          : `INDUCTIVE: G_train, G_val, G_test are disjoint. ${nCross} of ${E13.length} edges cross splits and are removed (dashed).\nG_train keeps ${E13.filter((e, i) => !cross[i] && split[e[0]] === 'train').length} edges among its ${cnt('train')} nodes; the model must generalise to graphs/nodes it has never seen.`;
        if (field) {
          const inF = [...field.keys()].filter(x => x !== sel), other = inF.filter(x => split[x] !== 'train');
          txt += `\n\nnode ${sel} (${split[sel]}): 2-layer receptive field = {${inF.join(', ') || '—'}}` +
            (split[sel] === 'train' ? (other.length ? `\n  contains ${other.length} non-training node(s) {${other.join(', ')}}: their features shape node ${sel}'s embedding during training` + (mode === 'tr' ? ' (fine transductively)' : '') : '\n  stays inside the training split') : `\n  this node is in ${split[sel]}; its label is never used in the loss`);
        } else txt += '\n\nclick a node to see its 2-layer receptive field';
        read.textContent = txt;
      }
      q('#gp-sp-tr').addEventListener('click', () => { mode = 'tr'; draw(); });
      q('#gp-sp-in').addEventListener('click', () => { mode = 'in'; draw(); });
      q('#gp-sp-new').addEventListener('click', () => { seed++; makeSplit(); sel = null; draw(); });
      makeSplit(); draw();
    })();

    // ---------- edge-split visualiser with leakage ----------
    (function () {
      const sV = q('#gp-ls-val'), sT = q('#gp-ls-test'), sS = q('#gp-ls-sup'), leakBox = q('#gp-ls-leak');
      const stage = q('#gp-ls-stage'), read = q('#gp-ls-read'), legend = q('#gp-ls-legend');
      let seed = 3, stg = 0, cat = [];
      const NAMES = ['E_train-msg', 'E_train-sup', 'E_val', 'E_test'], COL = ['var(--edge)', 'var(--c2)', 'var(--c1)', 'var(--c3)'];
      // random node features, fixed
      const RX = rng(17); const X = Array.from({ length: N13 }, () => Array.from({ length: 8 }, () => RX.normal()));
      const key = (u, v) => u < v ? u + '-' + v : v + '-' + u;
      const eset = new Set(E13.map(([u, v]) => key(u, v)));
      const nonEdges = []; for (let u = 0; u < N13; u++) for (let v = u + 1; v < N13; v++) if (!eset.has(key(u, v))) nonEdges.push([u, v]);
      function embed(msgEdges) { // 2 rounds of mean aggregation with self loops, no parameters
        const nb = Array.from({ length: N13 }, (_, i) => [i]); msgEdges.forEach(([u, v]) => { nb[u].push(v); nb[v].push(u); });
        let H = X; for (let k = 0; k < 2; k++) H = nb.map(list => { const m = new Array(8).fill(0); list.forEach(j => H[j].forEach((x, t) => { m[t] += x / list.length; })); return m; });
        return H;
      }
      function auc(H, targets) {
        if (!targets.length) return null;
        const sc = ([u, v]) => la.cos(H[u], H[v]); const ns = nonEdges.map(sc); let w = 0;
        targets.forEach(e => { const s = sc(e); ns.forEach(n => { w += s > n ? 1 : s === n ? 0.5 : 0; }); });
        return w / (targets.length * ns.length);
      }
      function assign() {
        const R = rng(seed); const order = shuffle([...E13.keys()], R); const m = E13.length;
        const nT = Math.max(1, Math.round(m * sT.value / 100)), nV = Math.max(1, Math.round(m * sV.value / 100));
        const nTrain = m - nT - nV, nS = Math.max(1, Math.min(nTrain - 1, Math.round(nTrain * sS.value / 100)));
        cat = []; order.forEach((ei, k) => { cat[ei] = k < nT ? 3 : k < nT + nV ? 2 : k < nT + nV + nS ? 1 : 0; });
      }
      function draw() {
        q('#gp-ls-valo').textContent = sV.value + '%'; q('#gp-ls-testo').textContent = sT.value + '%'; q('#gp-ls-supo').textContent = sS.value + '%';
        [0, 1, 2].forEach(k => q('#gp-ls-s' + k).classList.toggle('on', k === stg));
        const leak = leakBox.checked, target = stg + 1; // category predicted at this stage
        const role = c => c < target ? 'msg' : c === target ? 'target' : 'hidden';
        const msgClean = E13.filter((e, i) => cat[i] < target), targets = E13.filter((e, i) => cat[i] === target);
        const msgLeak = E13.slice();
        const aClean = auc(embed(msgClean), targets), aLeak = auc(embed(msgLeak), targets);
        stage.innerHTML = '';
        const api = graph(stage, { nodes: nodes13(), edges: E13 }, { width: 510, height: 310, drag: false, label: 'edge split' });
        const ex = targets[0];
        api.nodeStyle((n, i) => ({ ring: leak && ex && (i === ex[0] || i === ex[1]) }));
        api.edgeStyle((e, i) => {
          const r = role(cat[i]);
          if (r === 'target') return { color: leak ? 'var(--bad)' : COL[cat[i]], width: 4.2 };
          if (r === 'hidden') return leak ? { color: COL[cat[i]], width: 2 } : { color: COL[cat[i]], width: 1.4, dim: true };
          return { color: COL[cat[i]], width: 2.4 };
        });
        dash(api, i => { const r = role(cat[i]); return r === 'target' ? (leak ? '' : '7 4') : r === 'hidden' ? (leak ? '' : '2 4') : ''; });
        const counts = [0, 1, 2, 3].map(c => cat.filter(x => x === c).length);
        legend.innerHTML = NAMES.map((n, c) => `<div style="display:flex;gap:8px;align-items:center"><span style="display:inline-block;width:26px;border-top:3px ${role(c) === 'target' && !leak ? 'dashed' : role(c) === 'hidden' && !leak ? 'dotted' : 'solid'} ${COL[c]}"></span>${n} (${counts[c]})<span style="color:var(--muted)">${leak ? (role(c) === 'target' ? ' target + input!' : ' input') : role(c) === 'msg' ? ' input' : role(c) === 'target' ? ' target' : ' hidden'}</span></div>`).join('') +
          `<div style="margin-top:6px;color:var(--muted)">negatives: all ${nonEdges.length} non-edges</div>`;
        const stageName = ['TRAINING', 'VALIDATION', 'TEST'][stg];
        const inputs = NAMES.slice(0, target).join(' ∪ ');
        let txt = `${stageName} stage\nmessage-passing input: ${leak ? 'ALL edges (bug)' : inputs} = ${leak ? E13.length : msgClean.length} edges\n` +
          `targets: ${NAMES[target]} (${targets.length} positives) vs ${nonEdges.length} non-edges` + (target < 3 && !leak ? `\nhidden: ${NAMES.slice(target + 1).join(', ')}` : '') +
          `\n\nAUC of an untrained encoder (random features, 2× mean aggregation, cosine):\n  clean setup: ${aClean == null ? 'n/a' : aClean.toFixed(3)}    leaky setup: ${aLeak == null ? 'n/a' : aLeak.toFixed(3)}`;
        if (leak && ex) txt += `\n\nLEAK: target edge ${ex[0]}–${ex[1]} is also an input edge. After one layer h_${ex[0]} already averages in x_${ex[1]} and vice versa,\nso the pair looks similar because the answer was in the input. Nothing was learned, yet the AUC rose by ${(aLeak - aClean).toFixed(2)}.`;
        read.textContent = txt;
      }
      [sV, sT, sS].forEach(s => s.addEventListener('input', () => { assign(); draw(); }));
      leakBox.addEventListener('change', draw);
      [0, 1, 2].forEach(k => q('#gp-ls-s' + k).addEventListener('click', () => { stg = k; draw(); }));
      q('#gp-ls-shuf').addEventListener('click', () => { seed++; assign(); draw(); });
      assign(); draw();
    })();

    // ---------- neighbourhood explosion ----------
    (function () {
      const DS = [['Cora', 2708, 4], ['ogbn-arxiv', 169343, 14], ['Reddit', 232965, 492], ['ogbn-products', 2449029, 51], ['ogbn-papers100M', 111059956, 29]];
      const BS = [1, 8, 32, 128, 512, 1024, 4096];
      const ds = q('#gp-nx-ds'); DS.forEach((d, i) => el('option', { value: i, text: `${d[0]} (|V| = ${d[1].toLocaleString('en')})` }, ds)); ds.value = 3;
      const sB = q('#gp-nx-B'), sL = q('#gp-nx-L'), sD = q('#gp-nx-d'), fanBox = q('#gp-nx-fan');
      const fans = [25, 10, 10, 5]; const fanIn = [];
      fans.forEach((f, k) => {
        const lab = el('label', { html: `fanout hop ${k + 1} ` }, fanBox);
        const r = el('input', { type: 'range', min: 1, max: 50, step: 1, value: f, id: 'gp-nx-s' + k }, lab); const o = el('output', { text: f }, lab);
        r.addEventListener('input', () => { o.textContent = r.value; draw(); }); fanIn.push({ lab, r });
      });
      const nfmt = x => x >= 1e9 ? (x / 1e9).toFixed(2) + 'B' : x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : x >= 1e4 ? (x / 1e3).toFixed(1) + 'k' : Math.round(x).toLocaleString('en');
      function draw() {
        const d = DS[+ds.value], V = d[1], B = BS[+sB.value], L = +sL.value, deg = +sD.value;
        q('#gp-nx-Bo').textContent = B; q('#gp-nx-Lo').textContent = L; q('#gp-nx-do').textContent = deg;
        fanIn.forEach((f, k) => { f.lab.style.display = k < L ? '' : 'none'; });
        const s = fanIn.map(f => +f.r.value);
        const full = [], samp = []; let pf = B, ps = B;
        for (let k = 1; k <= L; k++) { pf *= deg; ps *= s[k - 1]; full.push(Math.min(V, pf)); samp.push(Math.min(V, ps, pf)); }
        const totF = Math.min(V, B + full.reduce((a, b) => a + b, 0)), totS = Math.min(V, B + samp.reduce((a, b) => a + b, 0));
        // bars (log scale)
        const W = 500, rowH = 40, H = 36 + (L + 1) * rowH, x0 = 92, x1 = W - 70, lmax = 9;
        const sx = v => x0 + Math.log10(Math.max(1, v)) / lmax * (x1 - x0);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'nodes per hop' });
        for (let g = 0; g <= lmax; g += 1) { el('line', { x1: sx(10 ** g), x2: sx(10 ** g), y1: 8, y2: H - 22, class: 'p-grid' }, svg); if (g % 3 === 0) el('text', { class: 'p-tick', x: sx(10 ** g), y: H - 8, 'text-anchor': 'middle', text: g === 0 ? '1' : '10^' + g }, svg); }
        el('line', { x1: sx(V), x2: sx(V), y1: 4, y2: H - 22, style: 'stroke:var(--bad);stroke-width:1.5;stroke-dasharray:4 3' }, svg);
        el('text', { x: Math.min(sx(V) + 4, W - 66), y: 14, text: '|V|', style: 'fill:var(--bad);font:600 10px var(--f-mono)' }, svg);
        const rows = [['targets', B, B], ...full.map((f, k) => ['hop ' + (k + 1), f, samp[k]])];
        rows.forEach(([lab, f, sm], k) => {
          const y = 22 + k * rowH;
          el('text', { class: 'p-label', x: 6, y: y + 13, text: lab }, svg);
          el('rect', { x: x0, y, width: Math.max(1, sx(f) - x0), height: 13, rx: 3, style: 'fill:var(--c6);opacity:.55' }, svg);
          el('rect', { x: x0, y: y + 15, width: Math.max(1, sx(sm) - x0), height: 13, rx: 3, style: 'fill:var(--node)' }, svg);
          el('text', { class: 'p-tick', x: sx(f) + 4, y: y + 10, text: nfmt(f) }, svg);
          el('text', { class: 'p-tick', x: sx(sm) + 4, y: y + 25, text: nfmt(sm) }, svg);
        });
        const bars = q('#gp-nx-bars'); bars.innerHTML = ''; bars.appendChild(svg);
        // computation tree of one target
        const T = Math.min(L, 3), TH = 40 + T * 46, TW = 500, tsv = el('svg', { viewBox: `0 0 ${TW} ${TH}`, width: TW, role: 'img', 'aria-label': 'sampled computation tree' });
        let prev = [{ x: 175 + (TW - 187) / 2, y: 20 }];
        for (let k = 1; k <= T; k++) {
          const c = Math.min(4, s[k - 1]), n = prev.length * c, y = 20 + k * 46, cur = [];
          for (let j = 0; j < n; j++) { const x = 175 + (j + 0.5) * (TW - 187) / n; const p = prev[Math.floor(j / c)]; el('line', { x1: p.x, y1: p.y, x2: x, y2: y, style: 'stroke:var(--edge);stroke-width:1;opacity:.45' }, tsv); cur.push({ x, y }); }
          cur.forEach(p => { el('circle', { cx: p.x, cy: p.y, r: Math.max(2.4, 7 - 1.6 * k), style: 'fill:var(--node)' }, tsv); });
          el('text', { class: 'p-tick', x: 4, y: y + 4, text: `hop ${k}: ${s[k - 1]} per node` + (s[k - 1] > 4 ? ' (4 drawn)' : '') }, tsv);
          prev = cur;
        }
        el('circle', { cx: 175 + (TW - 187) / 2, cy: 20, r: 8, style: 'fill:var(--mark)' }, tsv);
        el('text', { class: 'p-tick', x: 175 + (TW - 187) / 2 + 12, y: 24, text: 'target' + (L > 3 ? '   (hop 4 not drawn)' : '') }, tsv);
        const tr = q('#gp-nx-tree'); tr.innerHTML = ''; tr.appendChild(tsv);
        const formula = 'B(1' + s.slice(0, L).map((_, k) => ' + ' + s.slice(0, k + 1).join('·')).join('') + ')';
        q('#gp-nx-read').textContent = `${d[0]}: |V| = ${V.toLocaleString('en')}, average degree ≈ ${deg}\n` +
          `full neighbourhoods: ${nfmt(totF)} nodes per batch (${(100 * totF / V).toFixed(1)}% of the graph)\n` +
          `with sampling:       ${nfmt(totS)} nodes per batch;  ${formula.replace('B(', B + '·(')} = ${nfmt(B * (1 + s.slice(0, L).reduce((acc, x, k) => acc + s.slice(0, k + 1).reduce((a, b) => a * b, 1), 0)))} before capping\n` +
          `activations at hidden size 256, one layer: full ≈ ${nfmt(totF * 256 * 4 / 1e6)} MB, sampled ≈ ${nfmt(totS * 256 * 4 / 1e6)} MB\n` +
          `(counts include repeats, so the true number of distinct nodes is a bit lower)`;
      }
      ds.addEventListener('change', () => { sD.value = DS[+ds.value][2]; draw(); });
      [sB, sL, sD].forEach(x => x.addEventListener('input', draw));
      sD.value = DS[3][2]; draw();
    })();
  },
  quiz: [
    { q: 'You compute <code>z = model(data.x, data.edge_index)</code> on the original graph, then score the held-out test edges and get ROC-AUC 0.99. What is the most likely problem?', a: ['The learning rate is too high', 'The dot-product head is too weak', 'Too few negative samples', 'The test edges are part of the message-passing graph, so the model sees the answer in its input'], correct: 3, why: 'This is the classic link-prediction leak. At the test stage, message passing must run on $E_\\text{train-msg}\\cup E_\\text{train-sup}\\cup E_\\text{val}$ only. If a test edge $(u,v)$ is an input edge, $h_u$ and $h_v$ already contain each other\'s features after one layer, so even an untrained model scores the pair high.' },
    { q: 'Neighbour sampling with batch size $B=100$, two layers, 10 neighbours at the first hop and 5 per node at the second hop. About how many nodes does one batch involve?', a: ['$100\\cdot(1+10+50)=6100$', '$100\\cdot(10+5)=1500$', '$100\\cdot 10\\cdot 5=5000$', '$100+10+5=115$'], correct: 0, why: 'The formula is $B(1+s_L+s_Ls_{L-1})$: the targets, their 10 sampled neighbours each, and 5 neighbours of each of those. $100(1+10+50)=6100$ (an upper bound, since repeats are counted).' },
    { q: 'You model “user $u$ follows user $v$” on a social network with the head $s(u,v)=z_u^\\top z_v$. What is wrong?', a: ['Nothing, dot products work for every edge type', 'The dot product is symmetric, so it must give $(u,v)$ and $(v,u)$ the same score, but following is directed', 'The dot product cannot be passed through a sigmoid', 'It needs a softmax over all nodes'], correct: 1, why: 'Since $z_u^\\top z_v = z_v^\\top z_u$, the head cannot express direction. Use a bilinear head $z_u^\\top R z_v$ with a non-symmetric $R$, or an MLP on the concatenation $[z_u\\Vert z_v]$.' },
    { q: 'A paper uses one-hot node identifiers as input features and claims the model is inductive. Which statement is right?', a: ['Correct: one-hot features make GNNs inductive', 'It depends on the number of layers', 'Incorrect: a new node has an input coordinate the model never learned, so the setup is transductive', 'Correct, as long as the test graph is smaller'], correct: 2, why: 'One-hot IDs are expressive in a transductive setting but not naturally inductive: the weights for a new node\'s coordinate were never trained. The notes list this exact confusion as pitfall 1.' },
    { q: 'All nodes of graph A (3 nodes) and graph B (6 nodes) have the same embedding $z_v=(1,0)$. Which readout gives the two graphs different representations?', a: ['mean', 'max', 'sum', 'none of them'], correct: 2, why: 'Sum gives $(3,0)$ vs $(6,0)$. Mean and max both give $(1,0)$, because they cannot count how many times a value occurs.' },
    { q: 'A positive pair gets score $s=0$ from a dot-product head. What is its contribution to $\\mathcal L_\\text{link}$?', a: ['$0$', '$1$', '$0.5$', '$\\log 2\\approx 0.693$'], correct: 3, why: 'The positive term is $-\\log\\sigma(s)$ and $\\sigma(0)=1/2$, so the contribution is $-\\log(1/2)=\\log 2\\approx0.693$: the model is maximally unsure.' },
    { q: 'In transductive node classification, which of these is allowed during training?', a: ['Using the features and edges of test nodes in message passing', 'Using test labels for early stopping', 'Computing the loss on validation nodes', 'Choosing the number of layers by test accuracy'], correct: 0, why: 'Transductive means the whole graph, test nodes included, is visible for representation learning, but their labels are not. Early stopping and hyperparameters use the validation set; the test set is used once at the end.' },
    { q: 'You add a virtual node connected to every node and your node-classification accuracy drops. Which explanation fits the notes?', a: ['The virtual node makes the graph disconnected', 'Virtual nodes only work for directed graphs', 'The virtual node is a bottleneck: its messages can dominate the local ones and push all node representations towards each other', 'Virtual nodes double the number of layers'], correct: 2, why: 'A virtual node gives global communication in two steps, but one vector mixes useful global information with noise. If its messages dominate, node representations become too similar, an oversmoothing-like effect.' }
  ]
});
