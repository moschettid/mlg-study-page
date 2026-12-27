/* Graph Transformers (L15): attention from scratch, attention as message passing, PE/SE, structure-aware attention, GraphGPS. */
MLG.page({
  id: 'graph-transformers',
  order: 17,
  part: 'Beyond',
  title: 'Graph Transformers',
  short: 'Graph transformers',
  lectures: 'L15',
  prereqs: ['gnn-aggregators', 'gnn-depth'],
  blurb: 'What a Transformer is, built up from one idea (every token asks every other token a question), why that idea is message passing on the complete graph, and the four ways to put the graph structure back in: tokens, positional encodings, biased attention and local GNN branches.',
  html: String.raw`
<style>[id^="gt-fig"] mjx-container:not([display="true"]) > svg { display: inline; }</style>
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A Transformer lets every node listen to every other node, with learned weights that say who listens to whom. This solves the problem of distance, but it forgets the edges. A <strong>Graph Transformer</strong> is a Transformer that gets the graph back, and this page shows the four places where you can put it.</p></div>

<h2>Why bring Transformers to graphs</h2>
<p class="prio none"><b>No labels here</b> This page follows the typed notes of L15 and has no priority labels.</p>
<p>In a message-passing GNN, information moves only along the edges, one step per layer. This is right when an edge means something local: a chemical bond, a citation, a friendship, a transaction. It becomes a problem when a node needs information from far away. To reach a node at distance 10 you need 10 layers, and two things go wrong:</p>
<ul>
<li><strong>Oversmoothing.</strong> After many layers the node vectors become too similar (see the <a href="#gnn-depth">depth page</a>).</li>
<li><strong>Oversquashing.</strong> The number of nodes within reach grows very fast with the number of layers, but each node still has one vector of fixed size. If a whole region is connected to you by one edge, everything it knows must pass through that edge. It is like summarising a library in one text message.</li>
</ul>
<p>Transformers are the architecture behind modern language models. Their main operation, <strong>self-attention</strong>, lets any two elements interact directly, in one layer. Distance no longer matters. So the idea is to use it on graphs.</p>
<p><strong>The difficulty.</strong> A graph is not a sentence. There is no first or last node, no left or right. The structure is in the edges, the paths, the edge attributes, the motifs and the roles, and a Transformer sees none of these by itself. Every Graph Transformer is therefore an answer to four questions:</p>
<ol>
<li>How do pieces of the graph become the elements that the Transformer reads (its <strong>tokens</strong>)?</li>
<li>How do we encode position and structure?</li>
<li>How does the graph change who listens to whom?</li>
<li>How do we keep the computation affordable?</li>
</ol>
<div class="idea box"><div class="lbl">The formula of the notes</div><p><strong>Graph Transformer = graph tokenization + structural encoding + structure-aware attention + possibly local message passing.</strong></p><p>The question behind it: how can we have the flexible interactions of Transformers and also the bias towards structure that graphs require?</p></div>

<h2>Attention from scratch</h2>
<p>We start from sentences, where Transformers come from. The input is a sequence of <strong>tokens</strong>: words, or pieces of words. Each token starts as a vector of numbers $x_i\in\mathbb{R}^d$, its embedding.</p>
<p><strong>The problem.</strong> Take “the cat sat on the mat”. The starting vector of <em>sat</em> is the same in every sentence. It does not know who sat. We want a new vector for <em>sat</em> that also contains information from the words that matter to it, here above all <em>cat</em>.</p>
<div class="box"><div class="lbl">Self-attention in three lines</div><ol>
<li><strong>Start:</strong> one vector $x_1,\dots,x_n$ per token.</li>
<li><strong>Compare:</strong> each token compares itself with all the tokens, and turns the comparisons into weights that sum to 1.</li>
<li><strong>Mix:</strong> its new vector $z_i$ is the average of what the tokens offer, with those weights.</li>
</ol><p>So you get $n$ new vectors $z_1,\dots,z_n$, and each one knows its context. The weights are different for every token and every input.</p></div>

<h3>Query, key and value</h3>
<p>To do this, each token produces three vectors from its embedding. Each one is a matrix of learned numbers applied to $x$:</p>
<div class="cols">
  <div class="box"><div class="lbl">Query $q_i = W_Q^\top x_i$</div><p><strong>What am I looking for?</strong> For <em>sat</em>: “who is doing this?”</p></div>
  <div class="box"><div class="lbl">Key $k_j = W_K^\top x_j$</div><p><strong>What do I offer?</strong> A label that others can match. For <em>cat</em>: “I am a noun, an animal, a possible subject”.</p></div>
  <div class="box"><div class="lbl">Value $v_j = W_V^\top x_j$</div><p><strong>What do I hand over if you choose me?</strong> The content itself.</p></div>
</div>
<p>Think of a library. The query is what you type in the search box. The keys are the entries of the catalogue. The values are the books. You compare your query with every entry, and you leave with a mix of the books: a lot of the best matches, a little of the others.</p>
<p>Nobody writes these questions by hand. The matrices $W_Q$, $W_K$ and $W_V$ are learned, and the sentences above are only a way to imagine what they may learn.</p>

<h3>One example with numbers</h3>
<p>Follow the token <em>sat</em>, and to keep it short let it look at three tokens only. Queries and keys have $d_h=4$ entries, and the query of <em>sat</em> is $q=(1,2,0,1)$.</p>
<div class="tbl"><table>
<tr><th>Token $j$</th><th>Key $k_j$</th><th>Match $q^\top k_j$</th><th>Divided by $\sqrt4$</th><th>Weight</th><th>Value $v_j$</th></tr>
<tr><td>the</td><td>$(0,0,1,0)$</td><td>0</td><td>0</td><td>0.11</td><td>$(0,0)$</td></tr>
<tr><td>cat</td><td>$(2,1,0,0)$</td><td>4</td><td>2</td><td><strong>0.79</strong></td><td>$(10,0)$</td></tr>
<tr><td>mat</td><td>$(1,0,1,-1)$</td><td>0</td><td>0</td><td>0.11</td><td>$(0,10)$</td></tr>
</table></div>
<p>The new vector of <em>sat</em> is $0.11\,(0,0)+0.79\,(10,0)+0.11\,(0,10)\approx(7.9,\,1.1)$. It is mostly the content of <em>cat</em>.</p>

<h3>The formula</h3>
<p>The same three steps, for token $i$:</p>
<div class="formula">$$\underbrace{a_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}}}_{\text{1. compare}}\qquad \underbrace{\alpha_{ij}=\frac{\exp(a_{ij})}{\sum_{r=1}^{n}\exp(a_{ir})}}_{\text{2. turn into weights}}\qquad \underbrace{z_i=\sum_{j=1}^{n}\alpha_{ij}\,v_j}_{\text{3. mix}}$$</div>
<ul>
<li><strong>Compare.</strong> The dot product $q_i^\top k_j$ is large when the two vectors point the same way. The result $a_{ij}$ is a raw score, also called a <strong>logit</strong>: it can be any number.</li>
<li><strong>Turn into weights.</strong> This is <strong>softmax</strong> (see the <a href="#ml-toolbox">ML toolbox</a>): it makes the scores positive and makes them sum to 1. A higher score gets much more weight, but nobody gets exactly 0.</li>
<li><strong>Mix.</strong> A weighted average of the values.</li>
</ul>
<p>The numbers $\alpha_{ij}$ form an $n\times n$ table, the <strong>attention matrix</strong>. Row $i$ says how much token $i$ listens to each token.</p>
<p><strong>What is learned and what is not.</strong> $W_Q$, $W_K$ and $W_V$ are the parameters, and all the tokens share them. The weights $\alpha_{ij}$ are <em>not</em> parameters: they are computed again for every input.</p>
<details class="think"><summary><span>The same thing in matrix form</span></summary><div>
<p>Put one token per row in $X\in\mathbb{R}^{n\times d}$. With $W_Q,W_K,W_V\in\mathbb{R}^{d\times d_h}$ we get $Q=XW_Q$, $K=XW_K$, $V=XW_V$, and</p>
<div class="formula">$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}}\Big)V$$</div>
<p>$QK^\top$ is the table of all the matches, softmax acts on each row, and the product with $V$ does all the averages at once.</p>
</div></details>
<div class="fig wide" id="gt-fig1"><div class="figtitle">Attention calculator</div>
  <div class="controls" id="gt-a-ctrl">
    <span>query token:</span><span id="gt-a-btns" style="display:flex;gap:6px;flex-wrap:wrap"></span>
    <label>length multiplier λ <input type="range" id="gt-a-scale" min="0.25" max="3" step="0.05" value="1"><output id="gt-a-scaleo">1.00</output></label>
    <label><input type="checkbox" id="gt-a-sqrt" checked> divide by √<i>d</i><sub>h</sub></label>
    <button class="btn ghost" type="button" id="gt-a-reset">Reset</button>
  </div>
  <div class="row">
    <div class="stage" id="gt-a-plane"></div>
    <div style="display:flex;flex-direction:column;gap:10px;min-width:0">
      <div class="stage" id="gt-a-mat"></div>
      <div class="stage" id="gt-a-bars"></div>
    </div>
  </div>
  <div class="readout" id="gt-a-read"></div>
  <p class="cap">Five tokens with 2-D queries (hollow squares) and keys (filled dots). Drag any point. The arrow is the selected token's query; a key that points the same way gets a large dot product and wins attention. The heatmap is the full attention matrix (rows = queries, click a row to select it). Push λ up: dot products grow like $\lambda^2$ and softmax turns into a hard “pick one” switch. That saturation is what dividing by $\sqrt{d_h}$ fights in high dimension.</p>
</div>

<h3>Why divide by the square root?</h3>
<p>Softmax is sensitive to the size of the scores. In the example, without the division the scores are $0,4,0$ and <em>cat</em> takes 0.96 of the weight instead of 0.79. With larger scores, softmax becomes a switch that chooses one token and ignores the rest.</p>
<p>Long vectors give large scores just because they are long: a dot product is a sum of $d_h$ terms. If the entries are roughly independent with variance 1, the sum has variance $d_h$, so its typical size is $\sqrt{d_h}$. With $d_h=64$ the scores are around $\pm8$.</p>
<p>This hurts training. When softmax is almost a switch, a small change of the parameters changes almost nothing in the output. The gradient is then nearly zero, and learning stalls. Dividing by $\sqrt{d_h}$ brings the scores back to a size around 1.</p>

<h3>The cost</h3>
<p>Every token looks at every token, so time and memory grow like $n^2$. Message passing costs only $O(|E|)$. This is why full attention is used on small graphs, such as molecules with tens of atoms.</p>
<details class="think"><summary><span>What does it cost for a graph with 100,000 nodes?</span></summary><div><p>$10^{10}$ scores, per head and per layer. Methods for large graphs use masks, sparse attention, or <strong>linear attention</strong>: approximations that never build the $n\times n$ table (Performer is one, and GraphGPS can use it).</p></div></details>

<h2>Several heads, and the block around them</h2>
<p><strong>The problem with one attention.</strong> It has one way of deciding who matters. A word may need its subject, its object and its neighbour, all at once.</p>
<p><strong>Multi-head attention</strong> runs $H$ attentions in parallel. Each has its own three matrices, so each can ask a different question. Then it puts the results side by side ($\Vert$) and mixes them with one more learned matrix $W_O$:</p>
<div class="formula">$$\mathrm{MHA}(X)=\big[\mathrm{head}_1\,\Vert\,\cdots\,\Vert\,\mathrm{head}_H\big]\,W_O,\qquad \mathrm{head}_h=\mathrm{Attn}\big(XW_Q^{(h)},XW_K^{(h)},XW_V^{(h)}\big)$$</div>
<p>On a graph, according to the notes, heads can specialise in: similar features, structural equivalence, long-range dependencies, local proximity, the meaning of a relation. GAT uses several heads for the same reason (see the <a href="#gnn-aggregators">aggregators page</a>).</p>
<p>A <strong>Transformer block</strong> puts three standard pieces around attention:</p>
<ul>
<li><strong>Feed-forward network (FFN).</strong> A small two-layer neural network, $\mathrm{FFN}(x)=W_2\,\mathrm{ReLU}(W_1x)$, applied to each token separately. Tokens talk to each other only in attention. Here each one processes alone what it has heard.</li>
<li><strong>Residual connection.</strong> The input is added to the output: $X+\mathrm{MHA}(X)$. The block only has to learn a <em>correction</em> to its input. The gradient also reaches the early layers easily through the “+”, and this makes deep networks trainable.</li>
<li><strong>Normalisation (LayerNorm).</strong> It rescales the vector of each token to mean 0 and variance 1, and then applies a learned scale and shift. The numbers stay in a stable range from layer to layer.</li>
</ul>
<div class="formula">$$X'=\mathrm{Norm}\big(X+\mathrm{MHA}(X)\big),\qquad X^{+}=\mathrm{Norm}\big(X'+\mathrm{FFN}(X')\big)$$</div>
<div class="fig static" id="gt-fig-block"><div class="figtitle">One Transformer block</div>
  <div class="stage">
  <svg viewBox="0 0 560 150" width="560" role="img" aria-label="Transformer block diagram">
    <defs><marker id="gt-arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" style="fill:var(--edge)"/></marker></defs>
    <g style="stroke:var(--edge);stroke-width:1.6;fill:none">
      <path d="M38,95 L70,95" marker-end="url(#gt-arw)"/><path d="M150,95 L178,95" marker-end="url(#gt-arw)"/><path d="M202,95 L222,95" marker-end="url(#gt-arw)"/>
      <path d="M282,95 L306,95" marker-end="url(#gt-arw)"/><path d="M380,95 L408,95" marker-end="url(#gt-arw)"/><path d="M432,95 L452,95" marker-end="url(#gt-arw)"/><path d="M512,95 L532,95" marker-end="url(#gt-arw)"/>
      <path d="M54,95 C54,40 190,40 190,82" marker-end="url(#gt-arw)" stroke-dasharray="4 3"/>
      <path d="M294,95 C294,40 420,40 420,82" marker-end="url(#gt-arw)" stroke-dasharray="4 3"/>
    </g>
    <g style="stroke:var(--line);stroke-width:1.5">
      <rect x="72" y="76" width="78" height="38" rx="7" style="fill:var(--node-soft)"/>
      <circle cx="190" cy="95" r="12" style="fill:var(--surface)"/>
      <rect x="224" y="76" width="58" height="38" rx="7" style="fill:var(--sunk)"/>
      <rect x="308" y="76" width="72" height="38" rx="7" style="fill:var(--mark-soft)"/>
      <circle cx="420" cy="95" r="12" style="fill:var(--surface)"/>
      <rect x="454" y="76" width="58" height="38" rx="7" style="fill:var(--sunk)"/>
    </g>
    <g class="p-label" text-anchor="middle">
      <text x="22" y="99">X</text><text x="111" y="93">multi-head</text><text x="111" y="106">attention</text><text x="190" y="99">+</text>
      <text x="253" y="99">Norm</text><text x="344" y="99">FFN</text><text x="420" y="99">+</text><text x="483" y="99">Norm</text><text x="548" y="99">X⁺</text>
    </g>
    <g class="p-tick" text-anchor="middle"><text x="122" y="34">residual (skip) connection</text><text x="357" y="34">residual</text>
      <text x="111" y="132">tokens talk to each other</text><text x="344" y="132">each token thinks alone</text></g>
  </svg></div>
  <p class="cap">Attention mixes information across tokens. The feed-forward network (a 2-layer MLP applied to each token separately) transforms each token's vector. The dashed arrows add the input back before normalising.</p>
</div>
<p><strong>One answer for the whole input.</strong> To classify a sentence, pool the outputs into one vector and pass it to an MLP: $h_\text{seq}=\mathrm{POOL}(z_1,\dots,z_n)$, then $\hat y=\mathrm{MLP}(h_\text{seq})$. Write “graph” instead of “sentence” and you have graph-level prediction. The analogy is useful but incomplete: a sentence comes with an order, a graph comes with relations.</p>

<h2>Self-attention is message passing on the complete graph</h2>
<p>Read attention again as if it were a GNN layer. The three steps are the same:</p>
<ol>
<li><strong>Message.</strong> Each token $j$ sends its key and its value, $(k_j,v_j)$.</li>
<li><strong>Weight.</strong> The receiver $i$ compares its query $q_i$ with each key, and softmax gives the weights.</li>
<li><strong>Aggregate.</strong> The receiver sums the values with those weights.</li>
</ol>
<p>Only one thing changes: who is allowed to send.</p>
<div class="formula">$$\underbrace{z_i=\sum_{j=1}^{n}\mathrm{softmax}_j\big(q_i^\top k_j\big)\,v_j}_{\text{Transformer: everybody sends}} \qquad\qquad \underbrace{z_i=\sum_{j\in\mathcal N(i)}\mathrm{softmax}_{j\in\mathcal N(i)}\big(q_i^\top k_j\big)\,v_j}_{\text{very close to GAT: only the neighbours send}}$$</div>
<div class="idea box"><div class="lbl">The bridge</div><p>Transformer self-attention is attention-based message passing on the <strong>complete graph</strong> of tokens. Graph attention (GAT) is attention-based message passing on the <strong>observed graph</strong>. Everything in between is a choice of which pairs may talk, and how strongly.</p></div>
<div class="fig wide" id="gt-fig2"><div class="figtitle">Attention as message passing</div>
  <div class="controls">
    <span id="gt-m-modes" style="display:flex;gap:6px;flex-wrap:wrap">
      <button class="btn ghost on" type="button" data-m="full">full attention</button>
      <button class="btn ghost" type="button" data-m="mask1">mask M = A + I</button>
      <button class="btn ghost" type="button" data-m="mask2">2-hop mask</button>
      <button class="btn ghost" type="button" data-m="gat">GAT</button>
    </span>
  </div>
  <div class="row"><div class="stage" id="gt-m-graph"></div><div class="stage" id="gt-m-mat"></div></div>
  <div class="readout" id="gt-m-read"></div>
  <p class="cap">Click a node to make it the query. Peach lines are its attention weights (thicker = more), grey lines are the real edges. In full attention node A already listens to H, five hops away, after one layer, and the real edges play no role at all. With the mask only real neighbours (and itself) get weight; GAT scores the same pairs with its own formula $\mathrm{LeakyReLU}(a^\top[Wx_i\Vert Wx_j])$. Features and weight matrices are fixed random numbers; all weights are computed live.</p>
</div>
<p><strong>Full attention ignores the edges completely. Is this good or bad?</strong> Both.</p>
<ul>
<li><strong>Good for long distances.</strong> One layer reaches everybody, and nothing is squeezed through a few edges.</li>
<li><strong>Bad for structure.</strong> The model sees only a <em>set</em> of node features. Two molecules with the same atoms and different bonds look identical.</li>
</ul>

<h2>Four places to put the structure back</h2>
<p>A Transformer without information on positions is <strong>permutation equivariant</strong>: if you reorder the input tokens, the outputs are reordered in the same way, and nothing else changes. For text this is a disaster, because “dog bites man” and “man bites dog” become the same thing. For graphs it is what we want, because the numbering of the nodes is arbitrary.</p>
<p>So we keep this property and add only what is missing: who is connected, how far apart two nodes are, what the edges say, and which role each node plays. The notes call this the <strong>graph inductive bias</strong>. An inductive bias is an assumption built into a model before it sees the data, here “the edges matter”.</p>
<div class="tbl"><table>
<tr><th>Where</th><th>Question</th><th>Examples</th></tr>
<tr><td>1. The tokens</td><td>What is a token?</td><td>nodes, edges, $k$-hop subgraphs, a virtual token for the whole graph</td></tr>
<tr><td>2. The input vectors (positional and structural encoding)</td><td>What does each token know about its place and its role?</td><td>distances to anchors, random-walk return probabilities, Laplacian eigenvectors, degree</td></tr>
<tr><td>3. The attention scores</td><td>How does the graph change who listens to whom?</td><td>shortest-path bias, edge-feature bias, masks, diffusion kernels</td></tr>
<tr><td>4. The architecture (GNN + Transformer)</td><td>Where do we put local message passing?</td><td>GNN before, GNN after, alternating, in parallel (GraphGPS)</td></tr>
</table></div>
<p>You can combine them freely. A typical model has nodes as tokens, Laplacian eigenvectors in the input, a shortest-path bias in the attention, and a GNN in parallel. The rest of the page takes the four places one by one.</p>

<h2>Place 1: what is a token?</h2>
<p>In text a token is a word. In a graph we can choose, and the choice decides <em>what</em> can listen to <em>what</em>.</p>
<ul>
<li><strong>Nodes.</strong> The usual choice: node $v$ with features $x_v$ becomes one token, and you get one output vector per node. It suits node classification, graph classification and the prediction of molecular properties. By itself it says nothing about the edges.</li>
<li><strong>Nodes and edges.</strong> Each edge becomes a token $t_{uv}$ too. Nodes can listen to their edges, edges to their endpoints, and edges to other edges. This is useful when the relation carries the information: the type of a bond, a relation in a knowledge graph, a transaction with amount, time and channel. TokenGT (exam list) is the pure version of this idea. The price is more tokens, $|V|+|E|$.</li>
<li><strong>Subgraphs.</strong> The token of $v$ describes the whole area within $k$ steps from $v$, its <strong>ego-subgraph</strong>. A small GNN, a pooling module or a kernel turns that area into one vector. This is useful when the property belongs to a group of nodes: a ring or a functional group in chemistry, the shape of a circle of friends.</li>
</ul>
<details class="think"><summary><span>The same three choices in symbols</span></summary><div><p>Node tokens: $X=[x_1,\dots,x_n]^\top$ in, $Z=[z_1,\dots,z_n]^\top$ out. Edge tokens: attention runs over $\mathcal T=\mathcal T_V\cup\mathcal T_E$. Subgraph tokens: $t_v=\phi_\text{sub}(G_v^{(k)})$, with $G_v^{(k)}=G[\{u:d_G(u,v)\le k\}]$ and $\phi_\text{sub}$ the encoder of the subgraph.</p></div></details>

<h2>Place 2: positional and structural encodings</h2>
<p>The cheapest solution is to write the structure into the input vectors before the first layer. Give each node some extra numbers that describe its place in the graph, and add them to its features:</p>
<div class="formula">$$z_v^{(0)}=\phi_x(x_v)+\phi_p(p_v)+\phi_s(s_v)$$</div>
<p>$x_v$ are the features. $p_v$ and $s_v$ are the extra numbers. $\phi_x,\phi_p,\phi_s$ are learned projections that bring the three to the same size, so that they can be added. (The alternative is to concatenate them and use an MLP: $z_v^{(0)}=\mathrm{MLP}(x_v\Vert p_v\Vert s_v)$.)</p>
<p>The two extra vectors answer two different questions:</p>
<ul>
<li><strong>Positional encoding</strong> $p_v$: <span class="hl">where is the node?</span></li>
<li><strong>Structural encoding</strong> $s_v$: <span class="hl">what role does it play?</span></li>
</ul>
<p>Two leaves at opposite ends of a tree have different positions and the same role. The border between the two is not always sharp.</p>
<p><strong>An example for the whole section.</strong> Take two triangles joined by a bridge node. The nodes 0, 1, 2 form the first triangle, node 3 is the bridge, and 4, 5, 6 form the second. This is the graph that the figure below shows first. Nodes 0 and 5 are mirror images:</p>
<div class="tbl"><table>
<tr><th>Node</th><th>Position: entry of eigenvector $u_1$</th><th>Role: back after 2 steps, after 3 steps</th></tr>
<tr><td>0 (first triangle)</td><td>$-0.42$</td><td>$0.42,\ 0.17$</td></tr>
<tr><td>3 (bridge)</td><td>$0$</td><td>$0.33,\ 0$</td></tr>
<tr><td>5 (second triangle)</td><td>$+0.42$</td><td>$0.42,\ 0.17$</td></tr>
</table></div>
<p>The position tells 0 and 5 apart. The role says they are the same, and that 3 is different. The next two methods are where these numbers come from.</p>

<h3>Laplacian eigenvectors: coordinates for the nodes</h3>
<p>We would like to give each node coordinates, like a place on a map, so that connected nodes get close values. The eigenvectors of the normalised Laplacian $L_\text{sym}=I-D^{-1/2}AD^{-1/2}$ do this. Each eigenvector gives one number to every node.</p>
<ul>
<li><strong>Small eigenvalue:</strong> the numbers change slowly along the edges, like a coordinate from one end of the graph to the other.</li>
<li><strong>Large eigenvalue:</strong> the numbers oscillate from one node to the next, and describe local detail.</li>
</ul>
<p>Take the first $k$ eigenvectors after the trivial one and put them as columns in $U_k=[u_1,\dots,u_k]$. The encoding of node $v$ is its row, $p_v=U_k[v,:]$. (The trivial one has eigenvalue 0 and depends only on the degree, so it says nothing about position.) This gives the model a global view that a few layers of message passing cannot easily recover.</p>
<div class="fig wide" id="gt-fig3"><div class="figtitle">Laplacian eigenvectors and random-walk profiles</div>
  <div class="controls">
    <label>graph <select id="gt-l-graph"><option value="path">path P₈</option><option value="cycle">cycle C₈</option><option value="grid">grid 3×4</option><option value="barbell" selected>two triangles + bridge</option></select></label>
    <label>eigenvector <i>k</i> <input type="range" id="gt-l-k" min="0" max="6" step="1" value="1"><output id="gt-l-ko">1</output></label>
    <button class="btn" type="button" id="gt-l-flip">Flip sign of <i>u</i><sub>k</sub></button>
  </div>
  <div class="row"><div class="stage" id="gt-l-stage"></div><div class="stage" id="gt-l-rw"></div></div>
  <div class="readout" id="gt-l-read"></div>
  <p class="cap">Nodes are coloured by the entries of eigenvector $u_k$ of $L_\text{sym}$ (blue positive, peach negative). Step through $k$: $u_1$ splits the graph in two halves (the Fiedler vector), higher $k$ wiggle faster. Press “flip”: $-u_k$ is an equally valid eigenvector, so the model must not depend on the sign. On the cycle, eigenvalues come in pairs, and then any rotation inside the pair is valid too. Click a node to see its random-walk return profile $(P^k)_{vv}$ on the right (the previous node stays ghosted for comparison).</p>
</div>
<div class="warn box"><div class="lbl">Sign and basis ambiguity</div><p>If $u$ is an eigenvector, so is $-u$: from $Lu=\lambda u$ you get $L(-u)=\lambda(-u)$. The software chooses one of the two arbitrarily. So in the table above node 0 could just as well get $+0.42$, and the same graph can arrive with two different encodings. A model that learned to rely on one sign fails on the other.</p><p>With repeated eigenvalues it is worse: any orthonormal basis of the eigenspace is valid.</p><p><strong>Remedies:</strong> flip the signs at random during training, so that the model learns to ignore them, or use networks that do not depend on the sign (SignNet, BasisNet). Random-walk encodings do not have this problem, which is one reason why they are popular.</p></div>

<h3>Random walks: how often do I come back?</h3>
<p>Start a random walk at $v$. What is the probability of being back at $v$ after 1, 2, 3… steps? With $P=D^{-1}A$, the matrix of the probabilities of one step:</p>
<div class="formula">$$s_v=\big[(P^1)_{vv},(P^2)_{vv},\dots,(P^K)_{vv}\big]$$</div>
<p>In a triangle or a dense group the walk is often back soon. Leaves, bridges and tree-like regions have other profiles. So this list of numbers works like a fingerprint of the surroundings of $v$.</p>
<p><strong>It can see triangles.</strong> To be back after 3 steps you must go around a triangle. So $(P^3)_{vv}\gt0$ exactly when $v$ is on a triangle. In the example, 0 and 5 have $0.17$, and the bridge has $0$.</p>
<details class="think"><summary><span>On the grid 3×4 and the path, what are the probabilities for odd k (1, 3, 5, …)? Why?</span></summary><div><p>All zero. Paths and grids are bipartite, so every closed walk has even length. A value above zero at an odd $k$ means that there is an odd cycle. Without encodings, a Transformer could never get this signal from the features alone.</p></div></details>

<h3>Distances to anchors</h3>
<p>This works like GPS, where your place is given by your distances to a few satellites. Choose some sets of nodes $S_1,\dots,S_m$, the <strong>anchor sets</strong>, and write down the distance of $v$ to each. The distance to a set is the distance to its closest member:</p>
<div class="formula">$$p_v=[d(v,S_1),\dots,d(v,S_m)],\qquad d(v,S)=\min_{u\in S}d_G(v,u)$$</div>
<p>In the example, with $S_1=\{0\}$ and $S_2=\{5\}$, node 1 gets $(1,4)$ and the bridge gets $(2,2)$. Sets can tell more nodes apart than single anchors.</p>
<p>It is good when the task depends on position, and weaker when it depends on structure: two nodes can have the same distances and be in different motifs.</p>

<h3>Degree and centrality</h3>
<p>The simplest signal is the degree. Learn one vector for each value of the degree and look it up: $p_v^\text{deg}=e(d_v)$. For directed graphs, use one table for the in-degree and one for the out-degree, and add the two: $e_\text{in}(d_v^\text{in})+e_\text{out}(d_v^\text{out})$.</p>
<p>This tells hubs from leaves. You can use any centrality of the <a href="#node-features">node features page</a> in the same way: PageRank, eigenvector, closeness, betweenness. Graphormer calls its version, based on the degree, “centrality encoding”.</p>

<h2>Place 3: let the graph change the attention</h2>
<p>An encoding describes one node at a time. But much of a graph is about <em>pairs</em>: are they adjacent, how far apart are they, what is on the edge between them? So the other solution acts on the score of each pair. Add a number $b_{ij}$, the <strong>bias</strong>, before softmax:</p>
<div class="formula">$$\tilde a_{ij}=\underbrace{\frac{q_i^\top k_j}{\sqrt{d_h}}}_{\text{content: do we match?}}+\underbrace{b_{ij}}_{\text{structure: how are we related?}},\qquad \alpha_{ij}=\frac{\exp(\tilde a_{ij})}{\sum_{r}\exp(\tilde a_{ir})}$$</div>
<ul>
<li>$b_{ij}=0$ for all pairs: the plain Transformer, which ignores the graph.</li>
<li>$b_{ij}$ positive: $i$ listens more to $j$. Negative: it listens less.</li>
<li>$b_{ij}=-\infty$: the weight is exactly 0, and $i$ cannot hear $j$ at all.</li>
</ul>

<h3>Shortest-path bias (Graphormer)</h3>
<p>The bias depends only on how far apart the two nodes are: $b_{ij}=b_{\mathrm{SPD}(i,j)}$, where SPD is the shortest-path distance. The model learns one number $b_r$ for each distance $r$. So it decides from the data how much to favour neighbours, nodes at two steps, far nodes, or nodes that cannot be reached.</p>
<p><strong>Example.</strong> A node looks at itself, at one neighbour, and at one node two steps away. Suppose the three contents match equally well, so only the bias counts. With $b_0=0$, $b_1=2$, $b_2=-2$ the weights are $0.12$, $0.87$ and $0.02$. With all the biases at zero they would be $\frac13$ each.</p>
<div class="fig wide" id="gt-fig4"><div class="figtitle">Graphormer's shortest-path bias</div>
  <div class="controls" id="gt-s-ctrl"></div>
  <div class="controls">
    <button class="btn ghost" type="button" data-p="zero">all zero (plain Transformer)</button>
    <button class="btn ghost" type="button" data-p="near">prefer near</button>
    <button class="btn ghost" type="button" data-p="mask">hard 1-hop mask</button>
    <button class="btn ghost" type="button" data-p="far">prefer far</button>
  </div>
  <div class="row"><div class="stage" id="gt-s-graph"></div><div class="stage" id="gt-s-tab"></div></div>
  <p class="cap">Click a node $i$. Badges show $\mathrm{SPD}(i,j)$; colour shows the final attention $\alpha_{ij}$. The table splits each logit into content $q_i^\top k_j/\sqrt{d_h}$ (same random features as above) plus the bias $b_{\mathrm{SPD}(i,j)}$ from the sliders. In a trained Graphormer the $b_r$ are learned per head, so different heads end up preferring different distances.</p>
</div>
<details class="think"><summary><span>With the “hard 1-hop mask” preset, what model have you built?</span></summary><div><p>Attention over the real neighbourhood plus the node itself: one layer of attention-based message passing, essentially GAT with dot-product scores. The family of biases contains both extremes. All zero is the plain Transformer, and $-\infty$ beyond distance 1 is a GNN.</p></div></details>

<h3>Edge-feature bias</h3>
<p>If there is an edge between $i$ and $j$ with features $e_{ij}$, let them set the bias: $b_{ij}=w^\top e_{ij}$, with $w$ learned. In a molecule, a double bond can then attract more attention than a single one. For two nodes that are not adjacent, walk along a shortest path between them and average what the edges say.</p>
<details class="think"><summary><span>The formula with the path</span></summary><div><p>Along the shortest path $i=v_0\to v_1\to\dots\to v_m=j$, together with the distance bias:</p>
<div class="formula">$$b_{ij}=b_{\mathrm{SPD}(i,j)}+\frac1m\sum_{r=1}^{m}w_r^\top e_{v_{r-1}v_r}$$</div>
<p>There is one learned vector $w_r$ for each position $r$ along the path.</p></div></details>

<h3>Masks: forbid some pairs</h3>
<p>A <strong>mask</strong> is a table $M$ of 0 and 1 that says which pairs may talk: $\alpha_{ij}=0$ wherever $M_{ij}=0$. In practice you set $b_{ij}=-\infty$ there.</p>
<ul>
<li>$M=A+I$ (your neighbours and yourself) gives a locality like GAT.</li>
<li>Wider masks allow all the nodes within $k$ steps, or below a chosen distance, or allowed by the task.</li>
</ul>
<p><strong>The trade-off.</strong> Masks bring back locality and can save computation. But the more you forbid, the closer you are to an ordinary GNN, with its problems at long range. To keep some global reach, use wider masks, or a different mask for each head.</p>
<details class="think"><summary><span>Hard and soft masks</span></summary><div><p>A hard mask removes a pair. A soft mask only makes it weaker or stronger. The example in the notes mixes the two: $w^\top e_{ij}$ on the edges, which is soft, and $-\infty$ everywhere else, which is hard.</p></div></details>

<h3>Diffusion kernels: a softer idea of “close”</h3>
<p>The shortest path sees only one path. Suppose two people have no direct link but twenty friends in common: they are closer than two people with one friend in common, although the distance is 2 in both cases. Diffusion sees the difference. Imagine heat that starts at $i$ and spreads along the edges, and let $K_{ij}$ be how much arrives at $j$. Add it to the score:</p>
<div class="formula">$$\tilde a_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}}+\eta K_{ij}$$</div>
<p>(This $K$ is a kernel, not the matrix of the keys.) $\eta$ sets how much diffusion counts. $K$ is the heat kernel $\exp(-\beta L)$, where a larger $\beta$ lets the heat travel further, or the random-walk kernel $P^p$: where a walk of $p$ steps ends. Nodes of the same community, joined by many short paths, attend strongly to each other even without an edge.</p>
<p>The limit is the cost: a dense $n\times n$ kernel needs $O(n^2)$ memory, and it is hard to combine with linear attention, which never builds the $n\times n$ table.</p>

<h2>Place 4: mix a GNN with a Transformer</h2>
<p>The two are good at opposite things. A GNN knows the edges but sees only nearby. A Transformer sees everything but does not know the edges. So use both. There are four ways to arrange them:</p>
<div class="tbl"><table>
<tr><th>Pattern</th><th>What it does</th></tr>
<tr><td>GNN, then Transformer</td><td>each node first summarises its neighbourhood, then the summaries talk globally</td></tr>
<tr><td>Transformer, then GNN</td><td>useful when the features are already rich (text, proteins, output of a pretrained model): the GNN then adds the relations</td></tr>
<tr><td>Interleaved</td><td>one local step, one global step, and repeat</td></tr>
<tr><td>Parallel</td><td>both at the same time, then the two results are combined</td></tr>
</table></div>
<div class="fig" id="gt-fig5"><div class="figtitle">Four ensemble patterns</div>
  <div class="controls" id="gt-e-btns">
    <button class="btn ghost on" type="button" data-e="gt">GNN → Transformer</button>
    <button class="btn ghost" type="button" data-e="tg">Transformer → GNN</button>
    <button class="btn ghost" type="button" data-e="il">interleaved</button>
    <button class="btn ghost" type="button" data-e="par">parallel</button>
  </div>
  <div class="stage" id="gt-e-stage"></div>
  <div id="gt-e-eq"></div>
  <p class="cap">Switch patterns to see the data flow and the equations from the notes.</p>
</div>

<h3>GROVER: learn chemistry before seeing a label</h3>
<div class="box"><div class="lbl">GROVER in three lines</div><ol>
<li><strong>Start:</strong> millions of molecules without labels. Atoms are nodes and bonds are edges.</li>
<li><strong>Pretrain:</strong> a model with local message passing and attention solves exercises that need no labels, such as guessing a hidden atom.</li>
<li><strong>Fine-tune:</strong> continue the training on the few molecules that do have a label.</li>
</ol><p>So the special part is the training more than the architecture. The name stands for Graph Representation frOm self-superVised mEssage passing tRansformer.</p></div>
<p><strong>The problem.</strong> To know whether a molecule is toxic, somebody must do an experiment. Labels are expensive, while molecules without labels are abundant.</p>
<p><strong>The solution: self-supervised pretraining.</strong> Invent an exercise whose answer is already in the data. Language models hide a word and try to guess it. GROVER hides atoms and bonds. To guess well, the model has to learn some chemistry, and this knowledge is then reused for the real task. There are three exercises:</p>
<div class="formula">$$\mathcal L_\text{pre}=\mathcal L_\text{node}+\mathcal L_\text{edge}+\lambda\,\mathcal L_\text{graph}$$</div>
<ul>
<li>$\mathcal L_\text{node}$: recover the masked <strong>atoms</strong> from their context. The label to guess describes the local chemical environment.</li>
<li>$\mathcal L_\text{edge}$: the same for the masked <strong>bonds</strong>.</li>
<li>$\mathcal L_\text{graph}$: say which <strong>motifs or functional groups</strong> the molecule contains.</li>
</ul>
<p>The first two teach local context. The third teaches larger patterns, which often decide the properties of a molecule. $\lambda$ sets how much the third one counts.</p>
<details class="think"><summary><span>The details: features, layers and the full losses</span></summary><div>
<p><strong>Features.</strong> Atoms: atomic number, valence, aromaticity, formal charge, chirality, hybridisation. Bonds: type, conjugation, ring membership, stereochemistry.</p>
<p><strong>Layers.</strong> They alternate or combine attention with this local step, where $\phi_m$ builds the message and $\phi_u$ updates the node:</p>
<div class="formula">$$m_v^{(\ell)}=\sum_{u\in\mathcal N(v)}\phi_m(h_u^{(\ell)},e_{uv}),\qquad h_v^{(\ell+1)}=\phi_u(h_v^{(\ell)},m_v^{(\ell)})$$</div>
<p><strong>Losses for the masked atoms $M_V$ and bonds $M_E$.</strong> $c_v$ and $c_{uv}$ are the correct answers, and $G\setminus M$ is the graph with the masked part hidden. The loss $-\log p$ is close to 0 when the right answer gets probability near 1, and large when it gets a small one:</p>
<div class="formula">$$\mathcal L_\text{node}=-\!\!\sum_{v\in M_V}\!\log p_\theta(c_v\mid G\setminus M_V),\qquad \mathcal L_\text{edge}=-\!\!\!\!\sum_{(u,v)\in M_E}\!\!\!\log p_\theta(c_{uv}\mid G\setminus M_E)$$</div>
<p><strong>Loss for the motifs.</strong> One yes/no question for each motif $j$, each with binary cross-entropy ($y_{G,j}=1$ if the motif is present):</p>
<div class="formula">$$\mathcal L_\text{graph}=-\sum_{j=1}^{m}\big[y_{G,j}\log\hat y_{G,j}+(1-y_{G,j})\log(1-\hat y_{G,j})\big]$$</div>
<p><strong>Fine-tuning.</strong> Train $\hat y_G=g_\psi(f_\theta(G))$: $f_\theta$ is the pretrained encoder and $g_\psi$ a new head for the task. Use cross-entropy for classification, or the squared error $\sum_i\Vert\hat y_i-y_i\Vert_2^2$ for regression.</p>
</div></details>

<h3>GraphGPS: local and global in every layer</h3>
<div class="box"><div class="lbl">GraphGPS in three lines</div><ol>
<li><strong>Start:</strong> nodes as tokens, with positional and structural encodings added to the features.</li>
<li><strong>Two branches in every layer:</strong> a GNN over the edges, and attention over all the nodes. Both read the same input.</li>
<li><strong>Combine:</strong> add the two results and pass them through an MLP.</li>
</ol><p>So it is a recipe more than one model: you choose the encodings, the GNN and the type of attention.</p></div>
<div class="formula">$$X^{(\ell+1)}=\mathrm{MLP}^{(\ell)}\big(\underbrace{X_M^{(\ell+1)}}_{\text{local: GNN}}+\underbrace{X_T^{(\ell+1)}}_{\text{global: attention}}\big)$$</div>
<p>How to read it for a node $v$:</p>
<ul>
<li>if $u$ is a neighbour of $v$, it contributes directly through the local branch;</li>
<li>if $u$ is not a neighbour, it may still matter, and the global branch can find it;</li>
<li>the encodings tell the attention where the nodes are and what role they play.</li>
</ul>
<p>It avoids the two extremes: a pure GNN is weak at long range, and a pure Transformer has a weak idea of the graph. Message passing is <em>not</em> replaced, it works next to attention.</p>
<p><strong>Why it scales.</strong> The local branch already carries the edges, so the global one can be a cheap approximation (linear attention). This is how GraphGPS reaches larger graphs.</p>
<details class="think"><summary><span>The full equations of a layer</span></summary><div>
<div class="formula">$$\hat X_M^{(\ell+1)}=\mathrm{MPNN}^{(\ell)}(X^{(\ell)},E,A),\qquad X_M^{(\ell+1)}=\mathrm{Norm}\big(X^{(\ell)}+\mathrm{Dropout}(\hat X_M^{(\ell+1)})\big)$$
$$\hat X_T^{(\ell+1)}=\mathrm{GlobalAttn}^{(\ell)}(X^{(\ell)}),\qquad X_T^{(\ell+1)}=\mathrm{Norm}\big(X^{(\ell)}+\mathrm{Dropout}(\hat X_T^{(\ell+1)})\big)$$</div>
<p>MPNN means message-passing neural network. Each branch has its own residual connection and normalisation. <strong>Dropout</strong> sets some numbers to zero at random during training, so that the model does not depend too much on any single one.</p>
</div></details>
<details class="think"><summary><span>GraphGPS in PyG</span></summary><div>
<p>The transforms compute the encodings once per graph. <code>GPSConv</code> is one GraphGPS layer, and you give it the GNN to use inside.</p>
<pre><code>import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import ZINC
from torch_geometric.nn import GPSConv, GINEConv

pe = T.AddRandomWalkPE(walk_length=20, attr_name='pe')      # s_v = [(P^k)_vv], k=1..20
# or T.AddLaplacianEigenvectorPE(k=8, attr_name='pe')        # p_v = U_k[v,:]  (flip signs in training!)
train = ZINC('data/ZINC', subset=True, split='train', pre_transform=pe)

local = GINEConv(torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64)))
layer = GPSConv(64, local, heads=4, attn_type='multihead')  # local MPNN + global attention + MLP
# forward: x = layer(x, edge_index, batch, edge_attr=edge_attr)</code></pre>
</div></details>

<h2>The models side by side</h2>
<div class="tbl"><table>
<tr><th></th><th>Who can talk</th><th>How it knows the graph</th><th>Main limit</th></tr>
<tr><td>GNN, GAT</td><td>neighbours</td><td>the edges decide who talks</td><td>weak at long range</td></tr>
<tr><td>Plain Transformer</td><td>everybody</td><td>it does not</td><td>blind to the edges, cost $O(n^2)$</td></tr>
<tr><td>TokenGT</td><td>everybody, nodes and edges</td><td>the tokens</td><td>more tokens, $|V|+|E|$</td></tr>
<tr><td>Graphormer</td><td>everybody</td><td>bias on the scores, degree in the input</td><td>all shortest paths, cost $O(n^2)$</td></tr>
<tr><td>GraphGPS</td><td>neighbours in one branch, everybody in the other</td><td>encodings and the local GNN</td><td>many choices to make</td></tr>
</table></div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“GNNs are local, so far information needs many layers and gets lost. In self-attention each token compares its query with the keys of all the tokens, and takes the average of their values with softmax weights. This is message passing on the complete graph, and with a mask on the neighbours it becomes essentially GAT. The price is that the edges disappear, so we must put the structure back. We can do it in four places: the choice of tokens; encodings of position and role, such as Laplacian eigenvectors and random-walk return probabilities; a bias on the attention scores, such as the shortest-path bias of Graphormer; or a GNN next to the attention. GraphGPS runs both in parallel in every layer, with encodings in the input.”</p></div>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>Graph Transformer Networks</b><span class="who">Yun, Jeong, Kim, Kang, Kim · NeurIPS 2019</span><p class="note">Despite the name, not a self-attention Transformer. On heterogeneous graphs (several node and edge types) it learns soft selections of edge types and multiplies the selected adjacency matrices to build new <em>meta-path graphs</em> (e.g. author–paper–author), then runs a GCN on them. Connects to this page through the idea of learning which multi-hop relations to attend to, and to the <a href="#knowledge-graphs">multi-relational page</a>. Implementing it means soft adjacency selection + matrix products + GCN; the usual benchmarks are node classification on DBLP, ACM and IMDB.</p></div>
<div class="paper"><b>Do Transformers Really Perform Badly for Graph Representation? (Graphormer)</b><span class="who">Ying, Cai, Luo, Zheng, Ke, He, Shen, Liu · NeurIPS 2021</span><p class="note">A plain Transformer with node tokens plus three encodings: centrality encoding (degree embeddings added to inputs), spatial encoding (the SPD bias $b_{\mathrm{SPD}(i,j)}$ in figure above) and edge encoding (edge features averaged along the shortest path), plus a virtual node connected to all. It won the OGB-LSC quantum chemistry challenge. Implementation: all-pairs shortest paths per graph, bias tables per head; datasets ZINC, ogbg-molhiv, ogbg-molpcba, PCQM4M.</p></div>
<div class="paper"><b>Structure-Aware Transformer for Graph Representation Learning (SAT)</b><span class="who">Chen, O'Bray, Borgwardt · ICML 2022</span><p class="note">Argues that positional encodings alone do not make attention aware of local structure. SAT extracts a $k$-hop subtree or subgraph around each node, encodes it with a GNN, and computes queries and keys from these subgraph representations, so attention compares local structures rather than raw features. It is subgraph tokenization feeding structure-aware attention. Benchmarks: ZINC, CLUSTER, PATTERN, OGB molecular and code datasets.</p></div>
<div class="paper"><b>Recipe for a General, Powerful, Scalable Graph Transformer (GraphGPS)</b><span class="who">Rampášek, Galkin, Dwivedi, Luu, Wolf, Beaini · NeurIPS 2022</span><p class="note">The layer described above: MPNN and global attention in parallel, plus a catalogue of PE/SE (local, global, relative) and the option of linear attention (Performer, BigBird) for scale. A modular framework, so an exam project can ablate components: with/without PE, which MPNN, full vs linear attention. PyG ships <code>GPSConv</code>; datasets ZINC, PCQM4Mv2, the Long-Range Graph Benchmark, CIFAR10/MNIST superpixels, OGB.</p></div>
<div class="paper"><b>Pure Transformers are Powerful Graph Learners (TokenGT)</b><span class="who">Kim, Nguyen, Min, Cho, Lee, Lee, Hong · NeurIPS 2022</span><p class="note">No graph-specific attention at all: every node and every edge is a token, fed to a standard Transformer. Structure enters only through token identifiers: each node gets an orthonormal vector (random orthonormal or Laplacian eigenvectors), an edge token carries the identifiers of both endpoints, plus a type embedding for node vs edge. The authors prove that, with suitable identifiers, it is at least as expressive as a second-order invariant graph network (2-IGN), hence more expressive than any message-passing GNN. Edge-level tokenization in its purest form; evaluated on PCQM4Mv2.</p></div>
</div>
`,
  init(root) {
    const { el, la, color, fmt, matrix } = MLG;
    const q = (s) => root.querySelector(s);
    const tok = (n) => color.token(n);

    // ---------- shared toy graph for figures 2 and 4 ----------
    const L8 = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
    const P8 = [[50, 60], [50, 200], [140, 130], [230, 130], [320, 130], [395, 60], [395, 200], [455, 130]];
    const E8 = [[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [4, 5], [4, 6], [5, 6], [5, 7], [6, 7]];
    const n8 = 8;
    const A8 = la.adj(n8, E8);
    function spdAll(A) {
      const n = A.length;
      return A.map((_, s) => {
        const d = new Array(n).fill(Infinity); d[s] = 0; const Q = [s];
        while (Q.length) { const u = Q.shift(); for (let v = 0; v < n; v++) if (A[u][v] && d[v] === Infinity) { d[v] = d[u] + 1; Q.push(v); } }
        return d;
      });
    }
    const SPD8 = spdAll(A8);
    const R = MLG.rng(17);
    const dIn = 4, dH = 3;
    const X8 = Array.from({ length: n8 }, () => Array.from({ length: dIn }, () => R.normal()));
    const rmat = (r, c, s) => Array.from({ length: r }, () => Array.from({ length: c }, () => R.normal() * s));
    const WQ = rmat(dIn, dH, 0.55), WK = rmat(dIn, dH, 0.55), WG = rmat(dIn, dH, 0.8), aG = Array.from({ length: 2 * dH }, () => R.normal());
    const Q8 = la.mul(X8, WQ), K8 = la.mul(X8, WK), G8 = la.mul(X8, WG);
    const content = (i, j) => la.dot(Q8[i], K8[j]) / Math.sqrt(dH);
    const nodes8 = () => P8.map((p, i) => ({ id: i, label: L8[i], x: p[0], y: p[1] }));

    // ---------- Figure 1: attention calculator ----------
    (function () {
      const names = ['the', 'cat', 'sat', 'on', 'mat'];
      const init = {
        q: [[0.3, 0.2], [0.5, 1.1], [1.3, 0.9], [-0.4, -1.2], [-1.0, 0.6]],
        k: [[-0.2, 0.3], [1.2, 0.8], [0.4, -0.3], [-1.1, 0.5], [0.2, -1.2]],
        v: [[0.1, 0.0], [1.0, 0.2], [0.0, 1.0], [-0.3, -0.2], [0.6, -0.8]]
      };
      let Qv, Kv, sel = 2;
      const reset = () => { Qv = init.q.map(r => r.slice()); Kv = init.k.map(r => r.slice()); sel = 2; };
      reset();
      const W = 300, pad = 18, rng2 = 2;
      const sx = x => pad + (x + rng2) / (2 * rng2) * (W - 2 * pad), sy = y => W - pad - (y + rng2) / (2 * rng2) * (W - 2 * pad);
      const ix = px => (px - pad) / (W - 2 * pad) * 2 * rng2 - rng2, iy = py => (W - pad - py) / (W - 2 * pad) * 2 * rng2 - rng2;
      const scale = q('#gt-a-scale'), scaleo = q('#gt-a-scaleo'), useSqrt = q('#gt-a-sqrt');
      const btnBox = q('#gt-a-btns');
      const btns = names.map((nm, i) => { const b = el('button', { class: 'btn ghost', type: 'button', text: nm }, btnBox); b.addEventListener('click', () => { sel = i; draw(); }); return b; });
      const svg = el('svg', { viewBox: `0 0 ${W} ${W}`, width: W, role: 'img', 'aria-label': 'query and key vectors' });
      q('#gt-a-plane').appendChild(svg);
      const defs = el('defs', {}, svg);
      const mk = el('marker', { id: 'gt-a-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
      el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--mark)' }, mk);
      const gGrid = el('g', {}, svg), gArr = el('g', {}, svg), gPts = el('g', {}, svg);
      for (let t = -2; t <= 2; t++) {
        el('line', { class: t === 0 ? 'p-axis' : 'p-grid', x1: sx(t), x2: sx(t), y1: sy(-2), y2: sy(2) }, gGrid);
        el('line', { class: t === 0 ? 'p-axis' : 'p-grid', y1: sy(t), y2: sy(t), x1: sx(-2), x2: sx(2) }, gGrid);
      }
      el('text', { class: 'p-tick', x: W - pad - 2, y: sy(0) - 5, 'text-anchor': 'end', text: 'dim 1' }, gGrid);
      el('text', { class: 'p-tick', x: sx(0) + 5, y: pad + 8, text: 'dim 2' }, gGrid);
      const arrow = el('line', { x1: sx(0), y1: sy(0), style: 'stroke:var(--mark);stroke-width:2.5', 'marker-end': 'url(#gt-a-arr)' }, gArr);
      function makePt(kind, i) {
        const g = el('g', { style: 'cursor:grab', tabindex: 0 }, gPts);
        const shape = kind === 'k' ? el('circle', { r: 9 }, g) : el('rect', { x: -7, y: -7, width: 14, height: 14, rx: 2 }, g);
        const lab = el('text', { class: 'p-label', x: kind === 'k' ? 11 : -10, y: kind === 'k' ? -9 : 20, 'text-anchor': kind === 'k' ? 'start' : 'end', text: (kind === 'k' ? 'k' : 'q') + '·' + names[i] }, g);
        g.addEventListener('pointerdown', ev => {
          ev.preventDefault(); g.setPointerCapture(ev.pointerId);
          const pt = svg.createSVGPoint();
          const move = mv => { pt.x = mv.clientX; pt.y = mv.clientY; const p = pt.matrixTransform(svg.getScreenCTM().inverse());
            const arr = kind === 'k' ? Kv : Qv; arr[i] = [Math.max(-2, Math.min(2, ix(p.x))), Math.max(-2, Math.min(2, iy(p.y)))]; if (kind === 'q') sel = i; draw(); };
          const up = () => { g.removeEventListener('pointermove', move); g.removeEventListener('pointerup', up); };
          g.addEventListener('pointermove', move); g.addEventListener('pointerup', up);
        });
        return { g, shape, lab };
      }
      const kp = names.map((_, i) => makePt('k', i)), qp = names.map((_, i) => makePt('q', i));
      function attn() {
        const lam = +scale.value, div = useSqrt.checked ? Math.sqrt(2) : 1;
        const logits = Qv.map(qi => Kv.map(kj => lam * lam * la.dot(qi, kj) / div));
        return { logits, alpha: logits.map(r => la.softmax(r)) };
      }
      function draw() {
        scaleo.textContent = (+scale.value).toFixed(2);
        btns.forEach((b, i) => b.classList.toggle('on', i === sel));
        kp.forEach((p, i) => {
          p.g.setAttribute('transform', `translate(${sx(Kv[i][0])},${sy(Kv[i][1])})`);
          p.shape.style.fill = color.cat(i); p.shape.style.stroke = tok('--surface'); p.shape.style.strokeWidth = 2;
        });
        qp.forEach((p, i) => {
          p.g.setAttribute('transform', `translate(${sx(Qv[i][0])},${sy(Qv[i][1])})`);
          p.shape.style.fill = tok('--surface'); p.shape.style.stroke = color.cat(i); p.shape.style.strokeWidth = i === sel ? 3.5 : 2;
          p.g.style.opacity = i === sel ? 1 : 0.45; p.lab.style.display = i === sel ? '' : 'none';
        });
        arrow.setAttribute('x2', sx(Qv[sel][0])); arrow.setAttribute('y2', sy(Qv[sel][1]));
        const { logits, alpha } = attn();
        matrix(q('#gt-a-mat'), alpha, { rows: names.map(n => 'q·' + n), cols: names, heat: true, fmt: x => x.toFixed(2), hot: (i) => i === sel });
        q('#gt-a-mat').querySelectorAll('tr').forEach((tr, r) => { if (r > 0) { tr.style.cursor = 'pointer'; tr.addEventListener('click', () => { sel = r - 1; draw(); }); } });
        // bars
        const BW = 330, BH = 150, row = alpha[sel];
        const bs = el('svg', { viewBox: `0 0 ${BW} ${BH}`, width: BW, role: 'img', 'aria-label': 'attention weights of selected query' });
        el('text', { class: 'p-tick', x: 4, y: 12, text: `softmax row for query “${names[sel]}”` }, bs);
        row.forEach((a, j) => {
          const x = 14 + j * 62, h = a * 92;
          const r = el('rect', { x, y: 118 - h, width: 44, height: Math.max(h, 0.5), rx: 4 }, bs); r.style.fill = color.cat(j);
          el('text', { class: 'p-tick', x: x + 22, y: 113 - h, 'text-anchor': 'middle', text: a.toFixed(2) }, bs);
          el('text', { class: 'p-label', x: x + 22, y: 132, 'text-anchor': 'middle', text: names[j] }, bs);
          el('text', { class: 'p-tick', x: x + 22, y: 146, 'text-anchor': 'middle', text: 'a=' + logits[sel][j].toFixed(1) }, bs);
        });
        q('#gt-a-bars').innerHTML = ''; q('#gt-a-bars').appendChild(bs);
        const z = [0, 1].map(c => row.reduce((s, a, j) => s + a * init.v[j][c], 0));
        const ent = -row.reduce((s, a) => s + (a > 1e-12 ? a * Math.log(a) : 0), 0);
        q('#gt-a-read').textContent =
          `query “${names[sel]}” q = (${fmt(Qv[sel][0])}, ${fmt(Qv[sel][1])})   logits a_ij = λ²·q·k_j${useSqrt.checked ? ' / √2' : ''}\n` +
          `α = [${row.map(a => a.toFixed(2)).join(', ')}]   largest weight ${Math.max(...row).toFixed(2)}   entropy ${ent.toFixed(2)} (max ${Math.log(5).toFixed(2)} = uniform)\n` +
          `values v_j: ${names.map((n, j) => n + '(' + init.v[j].join(',') + ')').join(' ')}\n` +
          `output z = Σ α_j v_j = (${fmt(z[0])}, ${fmt(z[1])})` + (Math.max(...row) > 0.95 ? '   ← softmax saturated: almost a hard pick' : '');
      }
      scale.addEventListener('input', draw); useSqrt.addEventListener('change', draw);
      q('#gt-a-reset').addEventListener('click', () => { reset(); scale.value = 1; useSqrt.checked = true; draw(); });
      draw();
    })();

    // ---------- Figure 2: attention as message passing ----------
    (function () {
      let mode = 'full', sel = 0;
      const stage = q('#gt-m-graph');
      const g = MLG.graph(stage, { nodes: nodes8(), edges: E8.map(([s, t]) => ({ s, t })) }, { width: 500, height: 260, drag: false, r: 15 });
      const ov = el('g', {}); g.svg.insertBefore(ov, g.svg.childNodes[3]);
      g.onClick(id => { sel = id; draw(); });
      const leaky = x => x > 0 ? x : 0.2 * x;
      function weights(i) {
        const allowed = j => mode === 'full' ? true : mode === 'mask1' || mode === 'gat' ? (i === j || A8[i][j] === 1) : SPD8[i][j] <= 2;
        const sc = L8.map((_, j) => {
          if (!allowed(j)) return -Infinity;
          if (mode === 'gat') return leaky(la.dot(aG, [...G8[i], ...G8[j]]));
          return content(i, j);
        });
        const m = Math.max(...sc.filter(isFinite));
        const e = sc.map(s => isFinite(s) ? Math.exp(s - m) : 0); const Z = e.reduce((a, b) => a + b, 0);
        return e.map(x => x / Z);
      }
      const modeBtns = Array.from(q('#gt-m-modes').querySelectorAll('button'));
      modeBtns.forEach(b => b.addEventListener('click', () => { mode = b.dataset.m; modeBtns.forEach(x => x.classList.toggle('on', x === b)); draw(); }));
      function draw() {
        const W = L8.map((_, i) => weights(i));
        const w = W[sel], mx = Math.max(...w);
        ov.innerHTML = '';
        w.forEach((a, j) => {
          if (j === sel || a <= 0) return;
          const p = g.nodes[sel], r = g.nodes[j];
          el('line', { x1: p.x, y1: p.y, x2: r.x, y2: r.y, style: `stroke:var(--mark);stroke-linecap:round;stroke-width:${1 + 11 * a};opacity:${0.25 + 0.65 * a / mx}` }, ov);
        });
        g.edgeStyle(() => ({ color: tok('--line'), width: 2 }));
        g.nodeStyle((n, j) => ({ fill: w[j] > 0 ? color.seq(0.25 + 0.75 * w[j] / mx) : tok('--line'), ring: j === sel, light: w[j] > 0 && w[j] / mx < 0.45, dim: w[j] === 0 }));
        g.badges((n, j) => w[j] > 0 ? w[j].toFixed(2) : '');
        matrix(q('#gt-m-mat'), W, { rows: L8, cols: L8, heat: true, fmt: x => x === 0 ? '·' : x.toFixed(2).replace(/^0/, ''), hot: i => i === sel });
        const nz = w.filter(a => a > 0).length;
        const top = w.map((a, j) => [a, L8[j]]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(([a, l]) => `${l} ${a.toFixed(2)}`).join(', ');
        const reach = mode === 'full' ? 'every node after 1 layer' : mode === 'mask2' ? 'the 2L-hop ball after L layers' : 'the L-hop ball after L layers (like any GNN)';
        const far = L8.map((_, j) => SPD8[sel][j]).reduce((m, d, j) => w[j] > 0 ? Math.max(m, d) : m, 0);
        q('#gt-m-read').textContent = `query node ${L8[sel]}: ${nz} of 8 tokens get nonzero weight; farthest one used is ${far} hop(s) away\n` +
          `top weights: ${top}\nreceptive field: ${reach}`;
      }
      draw();
    })();

    // ---------- Figure 3: Laplacian PE + RW profile ----------
    (function () {
      function build(kind) {
        let n, E = [], pos;
        if (kind === 'path') { n = 8; for (let i = 0; i < 7; i++) E.push([i, i + 1]); pos = Array.from({ length: n }, (_, i) => [35 + i * 61, 120 + (i % 2 ? -22 : 22)]); }
        else if (kind === 'cycle') { n = 8; for (let i = 0; i < 8; i++) E.push([i, (i + 1) % 8]); pos = MLG.layout.circle(8, 470, 240, 34).map(p => [p.x, p.y]); }
        else if (kind === 'grid') { n = 12; for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) { const v = r * 4 + c; if (c < 3) E.push([v, v + 1]); if (r < 2) E.push([v, v + 4]); } pos = Array.from({ length: n }, (_, v) => [90 + (v % 4) * 100, 45 + Math.floor(v / 4) * 75]); }
        else { n = 7; E = [[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [4, 5], [4, 6], [5, 6]]; pos = [[40, 55], [40, 185], [130, 120], [235, 120], [340, 120], [430, 55], [430, 185]]; }
        const A = la.adj(n, E), d = la.degrees(A);
        const Ls = A.map((r, i) => r.map((a, j) => (i === j ? 1 : 0) - a / Math.sqrt(d[i] * d[j])));
        const eig = la.eigSym(Ls);
        const P = A.map((r, i) => r.map(a => a / d[i]));
        const rw = []; let Pk = la.eye(n);
        for (let k = 1; k <= 8; k++) { Pk = la.mul(Pk, P); rw.push(Pk.map((r, i) => r[i])); }
        return { n, E, pos, eig, rw: Array.from({ length: n }, (_, v) => rw.map(r => r[v])) };
      }
      const selG = q('#gt-l-graph'), kS = q('#gt-l-k'), kO = q('#gt-l-ko');
      let G, g, flips, cur = 2, prev = null;
      function setup() {
        G = build(selG.value); flips = new Array(G.n).fill(1);
        kS.max = G.n - 1; if (+kS.value > G.n - 1) kS.value = 1;
        cur = Math.min(2, G.n - 1); prev = null;
        const st = q('#gt-l-stage'); st.innerHTML = '';
        g = MLG.graph(st, { nodes: G.pos.map((p, i) => ({ id: i, label: String(i), x: p[0], y: p[1] })), edges: G.E.map(([s, t]) => ({ s, t })) }, { width: 470, height: 240, r: 14 });
        g.onClick(id => { if (id !== cur) { prev = cur; cur = id; } draw(); });
        draw();
      }
      function draw() {
        const k = +kS.value; kO.textContent = k;
        const u = G.eig.vectors[k].map(x => x * flips[k]), lam = G.eig.values[k];
        const m = Math.max(...u.map(Math.abs)) || 1;
        g.nodeStyle((nd, i) => ({ fill: color.div(u[i] / m), light: Math.abs(u[i] / m) < 0.5, ring: i === cur }));
        g.badges((nd, i) => (u[i] >= 0 ? '+' : '') + u[i].toFixed(2));
        const vals = G.eig.values;
        const mult = vals.filter(x => Math.abs(x - lam) < 1e-6).length;
        const pe = [1, 2, 3].filter(c => c < G.n).map(c => (G.eig.vectors[c][cur] * flips[c]).toFixed(2));
        q('#gt-l-read').textContent =
          `λ_${k} = ${fmt(lam, 3)}   (all eigenvalues: ${vals.map(x => fmt(x)).join(', ')})\n` +
          (k === 0 ? 'k = 0 is the trivial eigenvector (λ = 0, proportional to √degree): it carries no position, so PEs start at k = 1.\n' : '') +
          (mult > 1 ? `λ_${k} has multiplicity ${mult}: the eigenspace is ${mult}-dimensional, so even the direction inside it is arbitrary, not just the sign.\n` : '') +
          `node ${cur}: p_v = U_3[v,:] = (${pe.join(', ')})   ← changes sign when you flip u_1..u_3`;
        // RW profile
        const W = 300, H = 210, prof = G.rw[cur], pp = prev != null ? G.rw[prev] : null;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'random walk return probabilities' });
        const y0 = 170, sc = 140;
        el('line', { class: 'p-axis', x1: 30, x2: W - 6, y1: y0, y2: y0 }, svg);
        [0, 0.5, 1].forEach(v => { el('text', { class: 'p-tick', x: 26, y: y0 - v * sc + 3, 'text-anchor': 'end', text: v }, svg); el('line', { class: 'p-grid', x1: 30, x2: W - 6, y1: y0 - v * sc, y2: y0 - v * sc }, svg); });
        prof.forEach((p, i) => {
          const x = 38 + i * 32;
          if (pp) { const r0 = el('rect', { x: x + 12, y: y0 - pp[i] * sc, width: 10, height: Math.max(pp[i] * sc, 0.5), rx: 2 }, svg); r0.style.fill = tok('--mark'); r0.style.opacity = 0.55; }
          const r = el('rect', { x, y: y0 - p * sc, width: 14, height: Math.max(p * sc, 0.5), rx: 2 }, svg); r.style.fill = tok('--node');
          el('text', { class: 'p-tick', x: x + 9, y: y0 + 13, 'text-anchor': 'middle', text: i + 1 }, svg);
        });
        el('text', { class: 'p-tick', x: (W + 30) / 2, y: H - 4, 'text-anchor': 'middle', text: 'k (walk length)' }, svg);
        el('text', { class: 'p-label', x: 34, y: 14, text: `(P^k)_vv for node ${cur}` + (pp ? ` (peach: node ${prev})` : '') }, svg);
        q('#gt-l-rw').innerHTML = ''; q('#gt-l-rw').appendChild(svg);
      }
      selG.addEventListener('change', setup); kS.addEventListener('input', draw);
      q('#gt-l-flip').addEventListener('click', () => { flips[+kS.value] *= -1; draw(); });
      setup();
    })();

    // ---------- Figure 4: SPD bias ----------
    (function () {
      const labels = ['b₀ (self)', 'b₁', 'b₂', 'b₃', 'b≥4'];
      const b = [0, 0, 0, 0, 0];
      const ctrl = q('#gt-s-ctrl');
      const sliders = labels.map((lb, r) => {
        const lab = el('label', { html: lb + ' ' }, ctrl);
        const s = el('input', { type: 'range', min: -4, max: 4, step: 0.1, value: 0, id: 'gt-s-b' + r }, lab);
        const o = el('output', { text: '0.0' }, lab);
        s.addEventListener('input', () => { b[r] = +s.value; o.textContent = b[r].toFixed(1); draw(); });
        return { s, o };
      });
      const presets = { zero: [0, 0, 0, 0, 0], near: [1, 2, 0.5, -1, -2], mask: [0, 0, -12, -12, -12], far: [-2, -1, 0, 1, 2] };
      root.querySelectorAll('#gt-fig4 [data-p]').forEach(btn => btn.addEventListener('click', () => {
        const p = presets[btn.dataset.p]; p.forEach((v, r) => { b[r] = v; sliders[r].s.value = Math.max(-4, v); sliders[r].o.textContent = v.toFixed(1); }); draw();
      }));
      let sel = 0;
      const g = MLG.graph(q('#gt-s-graph'), { nodes: nodes8(), edges: E8.map(([s, t]) => ({ s, t })) }, { width: 500, height: 260, drag: false, r: 15 });
      g.onClick(id => { sel = id; draw(); });
      function draw() {
        const d = SPD8[sel];
        const bias = d.map(x => b[Math.min(x, 4)]);
        const cont = L8.map((_, j) => content(sel, j));
        const tot = cont.map((c, j) => c + bias[j]);
        const al = la.softmax(tot), mx = Math.max(...al);
        g.nodeStyle((n, j) => ({ fill: color.seq(0.15 + 0.85 * al[j] / mx), light: al[j] / mx < 0.45, ring: j === sel }));
        g.badges((n, j) => 'd=' + d[j]);
        let h = '<table class="mat"><tr><th>j</th><th>SPD</th><th>content</th><th>+ bias</th><th>= logit</th><th>α</th></tr>';
        L8.forEach((l, j) => {
          h += `<tr><th>${l}</th><td>${d[j]}</td><td>${cont[j].toFixed(2)}</td><td>${bias[j].toFixed(1)}</td><td>${tot[j].toFixed(2)}</td>` +
            `<td style="background:${color.seq(al[j] / mx)};${al[j] / mx > .6 ? 'color:#fff' : ''}">${al[j].toFixed(2)}</td></tr>`;
        });
        q('#gt-s-tab').innerHTML = h + '</table>';
      }
      draw();
    })();

    // ---------- Figure 5: ensemble patterns ----------
    (function () {
      const stage = q('#gt-e-stage'), eq = q('#gt-e-eq');
      const EQ = {
        gt: String.raw`<div class="formula">$$H^{(0)}=X,\quad H^{(r+1)}=\mathrm{GNN}^{(r)}(H^{(r)},A,E),\quad Z=\mathrm{Transformer}(H^{(R)})$$</div><p>The GNN is a local structural encoder; tokens enter attention already enriched with their neighbourhood. This is <strong>implicit subgraph tokenization</strong>.</p>`,
        tg: String.raw`<div class="formula">$$\tilde H=\mathrm{Transformer}(X),\qquad Z=\mathrm{GNN}(\tilde H,A,E)$$</div><p>Useful when strong token representations exist beforehand (text, protein sequences, tabular data, pretrained encoders). The GNN then imposes the relations on top.</p>`,
        il: String.raw`<div class="formula">$$H^{(\ell+1/2)}=\mathrm{GNN}^{(\ell)}(H^{(\ell)},A,E),\qquad H^{(\ell+1)}=\mathrm{Transformer}^{(\ell)}(H^{(\ell+1/2)})$$</div><p>Local bias and global interaction at every stage of the network (GROVER mixes local message passing and attention in this spirit).</p>`,
        par: String.raw`<div class="formula">$$H_\text{local}=\mathrm{GNN}(X,A,E),\quad H_\text{global}=\mathrm{Transformer}(X,P,B),\quad H=\phi(H_\text{local}\Vert H_\text{global})\ \text{or}\ H_\text{local}+H_\text{global}$$</div><p>$P$ are positional/structural encodings, $B$ attention biases. The fusion learns how much local versus global information to use. GraphGPS does this inside every layer.</p>`
      };
      function box(svg, x, y, w, h, txt, fillTok) {
        el('rect', { x, y, width: w, height: h, rx: 8, style: `fill:var(${fillTok});stroke:var(--line);stroke-width:1.5` }, svg);
        txt.split('\n').forEach((t, i, a) => el('text', { class: 'p-label', x: x + w / 2, y: y + h / 2 + 4 + (i - (a.length - 1) / 2) * 14, 'text-anchor': 'middle', text: t }, svg));
      }
      function arrow(svg, x1, y1, x2, y2) { el('path', { d: `M${x1},${y1} L${x2},${y2}`, style: 'stroke:var(--edge);stroke-width:1.6;fill:none', 'marker-end': 'url(#gt-e-arr)' }, svg); }
      function draw(kind) {
        const svg = el('svg', { viewBox: '0 0 520 170', width: 520, role: 'img', 'aria-label': 'ensemble pattern diagram' });
        const defs = el('defs', {}, svg); const m = el('marker', { id: 'gt-e-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
        el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--edge)' }, m);
        el('text', { class: 'p-label', x: 18, y: 89, text: 'X' }, svg); el('text', { class: 'p-label', x: 496, y: 89, text: 'Z' }, svg);
        if (kind === 'gt' || kind === 'tg') {
          const [a, c] = kind === 'gt' ? [['GNN × R\n(local, A, E)', '--node-soft'], ['Transformer\n(global)', '--mark-soft']] : [['Transformer\n(global)', '--mark-soft'], ['GNN\n(local, A, E)', '--node-soft']];
          arrow(svg, 32, 85, 92, 85); box(svg, 94, 55, 140, 60, a[0], a[1]); arrow(svg, 234, 85, 284, 85); box(svg, 286, 55, 140, 60, c[0], c[1]); arrow(svg, 426, 85, 488, 85);
        } else if (kind === 'il') {
          arrow(svg, 32, 85, 52, 85);
          const xs = [54, 152, 250, 348];
          xs.forEach((x, i) => { box(svg, x, 60, 84, 50, i % 2 ? 'Transf.' : 'GNN', i % 2 ? '--mark-soft' : '--node-soft'); if (i < 3) arrow(svg, x + 84, 85, x + 96, 85); });
          arrow(svg, 432, 85, 488, 85);
          el('text', { class: 'p-tick', x: 240, y: 140, 'text-anchor': 'middle', text: 'layer ℓ: GNN half-step, then Transformer half-step; repeat' }, svg);
        } else {
          el('path', { d: 'M32,85 L60,85 L60,40 L118,40', style: 'stroke:var(--edge);stroke-width:1.6;fill:none', 'marker-end': 'url(#gt-e-arr)' }, svg);
          el('path', { d: 'M60,85 L60,130 L118,130', style: 'stroke:var(--edge);stroke-width:1.6;fill:none', 'marker-end': 'url(#gt-e-arr)' }, svg);
          box(svg, 120, 16, 160, 48, 'MPNN (local)\nedges A, E', '--node-soft');
          box(svg, 120, 106, 160, 48, 'global attention\n+ PE/SE, biases B', '--mark-soft');
          el('path', { d: 'M280,40 L330,40 L330,72', style: 'stroke:var(--edge);stroke-width:1.6;fill:none', 'marker-end': 'url(#gt-e-arr)' }, svg);
          el('path', { d: 'M280,130 L330,130 L330,98', style: 'stroke:var(--edge);stroke-width:1.6;fill:none', 'marker-end': 'url(#gt-e-arr)' }, svg);
          el('circle', { cx: 330, cy: 85, r: 12, style: 'fill:var(--surface);stroke:var(--line);stroke-width:1.5' }, svg);
          el('text', { class: 'p-label', x: 330, y: 89, 'text-anchor': 'middle', text: '+' }, svg);
          arrow(svg, 342, 85, 372, 85); box(svg, 374, 62, 80, 46, 'MLP', '--sunk'); arrow(svg, 454, 85, 488, 85);
        }
        stage.innerHTML = ''; stage.appendChild(svg);
        eq.innerHTML = EQ[kind]; MLG.typeset(eq);
      }
      const bs = Array.from(q('#gt-e-btns').querySelectorAll('button'));
      bs.forEach(bt => bt.addEventListener('click', () => { bs.forEach(x => x.classList.toggle('on', x === bt)); draw(bt.dataset.e); }));
      draw('gt');
    })();
  },
  quiz: [
    { q: String.raw`One query $q=(1,0)$ and three keys $k_1=(1,0)$, $k_2=(0,1)$, $k_3=(-1,0)$. Ignore the $\sqrt{d_h}$ scaling. What are the attention weights?`,
      a: [String.raw`$(1, 0, 0)$`, String.raw`$(0.67, 0.24, 0.09)$`, String.raw`$(0.5, 0.5, 0)$`, String.raw`$(0.33, 0.33, 0.33)$`], correct: 1,
      why: String.raw`Logits are $q^\top k_j=(1,0,-1)$. Softmax: $e^1, e^0, e^{-1}$ = 2.718, 1, 0.368, sum 4.086, giving $(0.665, 0.245, 0.090)$. Softmax never gives exact zeros, so the opposite key still gets a little weight.` },
    { q: 'Two molecules have exactly the same multiset of atom features but different bonds. You feed both to a plain Transformer with node tokens and no positional or structural encodings. What happens?',
      a: ['The outputs differ because attention weights depend on the bonds', 'The outputs are the same multiset of vectors, so any pooled graph prediction is identical', 'The Transformer crashes because the graphs are not sequences', 'The outputs differ because tokens are processed in input order'], correct: 1,
      why: 'Without PE/SE, biases or masks, nothing in the computation looks at the adjacency. Self-attention is permutation equivariant, so the model sees a set of feature vectors. This is exactly why structure must be injected.' },
    { q: String.raw`Which choice turns Transformer self-attention into something essentially equivalent to a GAT layer?`,
      a: [String.raw`Adding Laplacian eigenvector PEs`, String.raw`Using more heads`, String.raw`Masking attention with $M=A+I$ so $\alpha_{ij}=0$ for non-adjacent pairs`, String.raw`Dividing by $\sqrt{d_h}$`], correct: 2,
      why: String.raw`Self-attention is message passing on the complete graph. Restricting the softmax to $\mathcal N(i)\cup\{i\}$ is attention-based message passing on the observed graph, which is what GAT does (GAT just uses a different scoring function).` },
    { q: String.raw`Node $i$ has 2 neighbours and 3 nodes at distance 2, and nothing else. All content scores $q_i^\top k_j/\sqrt{d_h}$ are equal. Graphormer biases are $b_0=0$, $b_1=2$, $b_2=0$. What is the attention weight on each neighbour?`,
      a: ['0.17', '0.25', '0.33', '0.39'], correct: 3,
      why: String.raw`Equal content scores cancel in softmax, so only the biases matter: self $e^0=1$, two neighbours $e^2=7.39$ each, three 2-hop nodes $e^0=1$ each. Total $1+14.78+3=18.78$; each neighbour gets $7.39/18.78\approx0.39$.` },
    { q: String.raw`For any node $v$ of a tree, what is the random-walk structural encoding entry $(P^3)_{vv}$?`,
      a: ['Exactly 0', String.raw`$1/d_v$`, 'It depends on the depth of $v$', String.raw`$1/3$`], correct: 0,
      why: 'A tree is bipartite, so every closed walk has even length and the probability of being back after an odd number of steps is 0. Nonzero odd entries signal odd cycles, e.g. triangles, which is why these encodings help detect rings.' },
    { q: 'You train a Graph Transformer with Laplacian eigenvector PEs computed by numpy. At test time accuracy drops on graphs that are isomorphic to training graphs. What is the most likely cause?',
      a: ['The eigenvalues changed', 'Eigenvectors are only defined up to sign (and up to rotation for repeated eigenvalues), and the solver returned different signs', 'Laplacian eigenvectors are not permutation equivariant', 'The test graphs are bipartite'], correct: 1,
      why: String.raw`If $u$ is an eigenvector so is $-u$. A model that latched onto one sign sees “different” positions for the same graph. Fixes: random sign flipping during training, or sign-invariant architectures like SignNet; or use random-walk encodings, which have no ambiguity.` },
    { q: 'Spot the mistake: “GraphGPS replaces message passing with global attention, which is why it handles long-range dependencies.”',
      a: ['No mistake', 'GraphGPS keeps a local MPNN branch and adds global attention in parallel in every layer, then combines them with an MLP', 'GraphGPS uses only positional encodings, no attention', 'GraphGPS uses attention only in the last layer'], correct: 1,
      why: String.raw`Each GraphGPS layer computes $X_M$ with an MPNN and $X_T$ with global attention, each with residual + norm, then $X^{(\ell+1)}=\mathrm{MLP}(X_M+X_T)$. Local bias and global reach coexist.` },
    { q: 'What does GROVER predict during self-supervised pretraining?',
      a: ['The molecular property labels of the downstream task', 'Masked atom and bond context labels, plus which motifs/functional groups the molecule contains', 'Only the next atom in a SMILES string', 'The 3D coordinates of every atom'], correct: 1,
      why: String.raw`$\mathcal L_\text{pre}=\mathcal L_\text{node}+\mathcal L_\text{edge}+\lambda\mathcal L_\text{graph}$: recover masked atoms and bonds from context, and a multi-label motif prediction at graph level. No downstream labels are used; those come in fine-tuning.` }
  ]
});
