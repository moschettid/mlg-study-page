/* GNN basics: why graphs need new architectures, permutation symmetry, message passing, basic GNN, GCN. */
(function () {
  // ---------- shared data (lecture-notes examples) ----------
  // Hamilton's 6-node example graph used in L9-L10 (target node A)
  const HAM = {
    ids: ['A', 'B', 'C', 'D', 'E', 'F'],
    pos: [[100, 110], [250, 45], [290, 145], [60, 225], [215, 240], [360, 215]],
    E: [[0, 1], [0, 2], [0, 3], [1, 2], [2, 4], [2, 5], [4, 5]]
  };
  // the 5-node example of L9 (naive MLP on [A | X])
  const G5 = {
    ids: ['A', 'B', 'C', 'D', 'E'],
    pos: [[80, 50], [290, 50], [55, 205], [180, 135], [305, 210]],
    E: [[0, 1], [0, 2], [0, 3], [1, 3], [1, 4], [2, 3], [3, 4]],
    X: [[2, 3.1], [0, 2], [1.4, -1], [0.5, 1], [10, -3]]
  };
  const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  const sup = k => String(k).split('').map(c => SUP[+c]).join('');
  function nbrs(n, E) { const N = Array.from({ length: n }, () => []); E.forEach(([s, t]) => { N[s].push(t); N[t].push(s); }); return N; }
  function gdata(G, sc = 1, dx = 0, dy = 0) {
    return { nodes: G.ids.map((id, i) => ({ id: i, label: id, x: G.pos[i][0] * sc + dx, y: G.pos[i][1] * sc + dy })), edges: G.E.map(([s, t]) => ({ s, t })) };
  }
  const num = (x, d = 2) => { if (Math.abs(x) < 1e-9) x = 0; if (Math.abs(x) >= 1e4) return x.toExponential(1); return String(+x.toFixed(d)); };
  const vec = (v, d = 2) => '(' + v.map(x => num(x, d)).join(', ') + ')';

  MLG.page({
    id: 'gnn-basics',
    order: 12,
    part: 'Graph neural networks',
    title: 'Message passing and the GCN',
    short: 'Message passing & GCN',
    lectures: 'L9–L10',
    prereqs: ['random-walks', 'graphlets'],
    blurb: 'Why ordinary neural networks break on graphs, the symmetry a graph model must respect, and how neural message passing builds node embeddings layer by layer, ending with the basic GNN and the GCN.',
    html: String.raw`
<style>.fig mjx-container:not([display="true"]) > svg { display: inline; }</style>
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A graph neural network (GNN) is an ordinary neural network with <strong>one extra step: a multiplication by the adjacency matrix $A$</strong>. That step lets every node collect the vectors of its neighbours and mix them with its own. Repeat it $K$ times, and each node has heard from everything within $K$ hops.</p></div>

<h2>From a fixed rule to a learned rule</h2>
<p><a href="#label-prop">Label propagation</a> passes information along edges, but the rule is fixed: take the average. <a href="#random-walks">DeepWalk and node2vec</a> do learn, but only one free vector per node, and they ignore the node features.</p>
<p>A GNN <strong>learns how to propagate</strong>. The features are the data that each node already has, one row per node in the matrix $X$: for example the age and city of a user.</p>
<p>The <em>encoder</em> $\mathrm{ENC}(u)$, the function that gives node $u$ its vector, is now a stack of small transformations that use both the graph and $X$. What is learned is the function, not a table of vectors. So it can also be applied to a node it never saw.</p>
<p>To demystify it, we start from an ordinary neural network and see what is missing.</p>
<div class="ml box"><div class="lbl">The three words you need</div>
<ul>
<li><strong>Linear layer</strong>: multiply a vector by a matrix $W$ and add a vector $b$ (the <em>bias</em>). Training finds the numbers in $W$ and $b$, the <strong>parameters</strong>.</li>
<li><strong>Activation</strong>, written $\sigma$: a simple non-linear function applied to each number. The usual one is <strong>ReLU</strong>, which replaces negative numbers by 0. Without it, many linear layers in a row would be equal to a single one.</li>
<li><strong>MLP</strong> (multi-layer perceptron): linear layers with activations in between. Its input is a vector of <em>fixed length</em>.</li>
</ul>
<p>More in the <a href="#ml-toolbox">ML toolbox</a>.</p></div>

<h2>Why not use an ordinary network?</h2>
<p class="prio core"><b>Core</b> Know the three problems of the MLP: it grows with $n$ (the number of nodes), it is transductive, it depends on the node order (L10).</p>
<p>The classic networks need a regularity that graphs do not have:</p>
<ul>
<li>A <strong>CNN</strong> slides one small filter over an image. Every pixel has 8 neighbours, each in a known direction. In a graph the degree varies, and there is no “left neighbour”.</li>
<li>An <strong>RNN</strong> reads a sentence word by word. Words have an order. The order of the nodes is an arbitrary choice, made when you stored the graph.</li>
</ul>
<p>Graph data can also be <strong>multimodal</strong>: nodes may carry very different kinds of attributes.</p>
<h3>The naive attempt: an MLP on $[A \,|\, X]$</h3>
<p>Describe each node by its row of $A$, glued to its row of features. The lecture's example has two features, F1 and F2:</p>
<div class="row" style="display:flex;flex-wrap:wrap;gap:16px;align-items:center">
<div class="tbl" style="flex:1 1 320px"><table>
<tr><th></th><th>A</th><th>B</th><th>C</th><th>D</th><th>E</th><th>F1</th><th>F2</th></tr>
<tr><th>A</th><td>0</td><td>1</td><td>1</td><td>1</td><td>0</td><td>2</td><td>3.1</td></tr>
<tr><th><span class="hl">B</span></th><td>1</td><td>0</td><td>0</td><td>1</td><td>1</td><td>0</td><td>2</td></tr>
<tr><th>C</th><td>1</td><td>0</td><td>0</td><td>1</td><td>0</td><td>1.4</td><td>−1</td></tr>
<tr><th>D</th><td>1</td><td>1</td><td>1</td><td>0</td><td>1</td><td><em>0.5</em></td><td><em>1</em></td></tr>
<tr><th>E</th><td>0</td><td>1</td><td>0</td><td>1</td><td>0</td><td>10</td><td>−3</td></tr>
</table></div>
<div class="stage" id="gb-g5" style="flex:0 1 300px"></div>
</div>
<p>Node B becomes the vector $(1,0,0,1,1,0,2)$, which enters an MLP with 7 inputs, a hidden layer and 2 outputs. Three things go wrong:</p>
<ol>
<li><strong>It grows with the graph.</strong> There is one input per node, so the number of parameters is $O(n)$. With a million nodes and a hidden layer of only 16 units, the first matrix alone has 16 million numbers. That is a real problem on ordinary hardware.</li>
<li><strong>It works for one graph size only.</strong> Add a sixth node, or a feature, and the vector no longer fits the input layer. So the model is <em>transductive</em>: it works only for the graph it was trained on.</li>
<li><strong>It depends on the node order.</strong> Swap the names of C and D, and row B becomes $(1,0,1,0,1,0,2)$. Same graph, different input, different output. <span class="hl">The MLP is not permutation invariant.</span></li>
</ol>
<p>Why does order matter to an MLP? Train one with <em>temperature</em> first and <em>humidity</em> second, then swap them. It reads 30 degrees as a humidity, and the trained weights make no sense any more. Renaming the nodes does exactly this to a row of $A$.</p>

<h2>Two rules every graph model must respect</h2>
<p class="prio core"><b>Core</b> The two main ingredients of a GNN. Checking them on simple functions is “know the idea”; $AX$ is the one to remember (L10).</p>
<p>The numbers of the nodes are only name tags. We chose them when we stored the graph, and another choice describes the same graph. So a model must not care how the nodes are numbered. What this means depends on what it returns:</p>
<ul>
<li><strong>One vector per node → equivariant.</strong> If you renumber the nodes, the rows of the output move together with their nodes. Each node keeps its own vector.</li>
<li><strong>One vector for the whole graph → invariant.</strong> This is stronger: the output does not move at all. Two isomorphic graphs must get the same vector.</li>
</ul>
<p>Think of a class where the teacher writes a mark next to each name. If you sort the list in another way, each mark moves with its student: the list of marks is <em>equivariant</em>. The average mark of the class stays the same: it is <em>invariant</em>.</p>
<div class="fig static" id="gb-relab"><div class="figtitle">Same graph, two labellings</div>
  <div class="row"><div class="stage" id="gb-relab1"></div><div class="stage" id="gb-relab2"></div></div>
  <p class="cap">Colour marks the physical node. The orange node is called A on the left and E on the right. An equivariant encoder gives it the same embedding in both cases: row A of $\mathrm{ENC}(A_1,X_1)$ equals row E of $\mathrm{ENC}(A_2,X_2)$ (outlined). Only the position of the row changed.</p>
</div>
<h3>The same rules as formulas</h3>
<p>Renumbering is a multiplication by a <strong>permutation matrix</strong> $P$: a 0/1 matrix with exactly one 1 in each row and column. For example, this one swaps the first two nodes. Each node has one number as its feature:</p>
<div class="formula">$$\begin{bmatrix}0&amp;1&amp;0\\1&amp;0&amp;0\\0&amp;0&amp;1\end{bmatrix}\begin{bmatrix}5\\7\\9\end{bmatrix}=\begin{bmatrix}7\\5\\9\end{bmatrix}$$</div>
<p>So $PX$ reorders the rows of $X$. The adjacency matrix has nodes on both sides, so we must reorder both its rows and its columns: $PAP^\top$. It is the same graph with new labels.</p>
<p>Now call $f(A,X)$ the model. Give it the renumbered graph, $f(PAP^\top,PX)$, and look at the output:</p>
<div class="cols">
<div class="box"><div class="lbl">Node level: equivariant</div><p>$$f(PAP^\top, PX) = P\,f(A,X)\in\mathbb{R}^{n\times d'}$$</p><p>The old output, with its rows reordered in the same way.</p></div>
<div class="box"><div class="lbl">Graph level: invariant</div><p>$$f(PAP^\top, PX) = f(A,X)\in\mathbb{R}^{d'}$$</p><p>Exactly the old output. The $P$ has disappeared.</p></div>
</div>
<p>Here $d'$ is the length of the output vectors. Three simple functions from the notes:</p>
<div class="tbl"><table>
<tr><th>$f(A,X)$</th><th>What it does</th><th>Property</th></tr>
<tr><td>$\mathbf 1^\top X$</td><td>sums all the rows into one. Above: $5+7+9=21$ in any order</td><td>invariant</td></tr>
<tr><td>$X$</td><td>does nothing: each node keeps its features</td><td>equivariant</td></tr>
<tr><td>$AX$</td><td>gives each node the sum of the features of its neighbours</td><td>equivariant</td></tr>
</table></div>
<p>($\mathbf 1$ is a column of ones.) <strong>Remember the last row</strong>: $AX$ will be the heart of the GNN. It is equivariant because your neighbours remain your neighbours, whatever number you have.</p>
<details class="think"><summary><span>The one-line proofs</span></summary><div>
<p>Each proof starts from $f(PAP^\top, PX)$ and uses $P^\top P = I$ (reordering and then undoing it changes nothing) and $P^\top\mathbf{1} = \mathbf{1}$ (reordering equal numbers changes nothing).</p>
<div class="tbl"><table>
<tr><th>$f(A,X)$</th><th>Property</th><th>One-line proof</th></tr>
<tr><td>$\mathbf{1}^\top X$ (sum of all rows)</td><td>invariant</td><td>$\mathbf{1}^\top P X = (P^\top\mathbf{1})^\top X = \mathbf{1}^\top X$</td></tr>
<tr><td>$X$</td><td>equivariant</td><td>$f(PAP^\top,PX) = PX = P f(A,X)$</td></tr>
<tr><td>$AX$ (sum over neighbours)</td><td>equivariant</td><td>$PAP^\top P X = PA(P^\top P)X = P(AX)$</td></tr>
</table></div>
</div></details>
<h3>What the rules are for</h3>
<p>Think of the two properties as a <strong>safe zone</strong>: inside it, the model makes sense on graphs. A GNN is a sequence of functions from this zone:</p>
<ul>
<li>equivariant layers produce the node embeddings $H$, one row per node;</li>
<li>if we need one vector for the whole graph, an invariant <strong>readout</strong>, such as the sum $\mathbf 1^\top H$, comes at the end.</li>
</ul>
<p>What is left is choosing which functions in the safe zone work well.</p>
<div class="fig wide" id="gb-perm"><div class="figtitle">Shuffle the node order</div>
  <div class="controls">
    <button class="btn" id="gb-perm-shuf" type="button">Shuffle node order</button>
    <button class="btn ghost" id="gb-perm-reset" type="button">Back to A…E</button>
    <span class="mono">click a node to follow its row</span>
  </div>
  <div class="row"><div class="stage" id="gb-perm-g"></div><div class="stage" id="gb-perm-m"></div></div>
  <div class="readout" id="gb-perm-read"></div>
  <p class="cap">The 5-node example with its features. Each shuffle draws a new $P$, then recomputes everything from $PAP^\top$ and $PX$. The GNN layer $H=\mathrm{ReLU}(AXW_{neigh}^\top + XW_{self}^\top)$ (fixed weights) just moves rows around, so the followed node keeps its row values. The readout $\mathbf 1^\top H$ never changes. An MLP with fixed weights applied to the flattened $[A\,|\,X]$ gives a different number almost every time.</p>
</div>

<h2>Message passing: ask yourself, then ask your neighbours</h2>
<p class="prio core"><b>Core</b> The centre of L10. Remember: AGGREGATE works on a <em>set</em>.</p>
<p>How do you find out who you are? You ask <strong>yourself</strong>, and you ask your <strong>neighbours</strong> how they see you. Their answer comes filtered: a basketball fan sees the basketball side of you. Then you combine the two answers.</p>
<div class="box"><div class="lbl">Message passing in three lines</div><ol>
<li><strong>Start ($h_u^0$):</strong> the graph, and a vector of features $x_u$ for every node. The first embedding of a node is its features.</li>
<li><strong>One layer:</strong> every node collects the vectors of its neighbours (AGGREGATE), and combines the result with its own vector (UPDATE). All nodes do it at the same time.</li>
<li><strong>Repeat ($z_u$):</strong> after $K$ layers, the last vector of each node is its embedding.</li>
</ol><p>So label propagation passes labels with a fixed rule, while here nodes pass <em>vectors</em>, with a rule that is learned.</p></div>
<p>Every GNN in this course does this. The vector of node $u$ at layer $k$ is called its <strong>hidden embedding</strong> $h_u^k$. “Hidden” only means that it is an intermediate result, between the features and the final output. The features never change: each layer writes a new version of the embedding. One layer has two steps:</p>
<ol>
<li><strong>AGGREGATE</strong> takes the vectors of all the neighbours and turns them into <em>one</em> vector, the <strong>message</strong> $m_u^k$. The simplest choice is to sum them.</li>
<li><strong>UPDATE</strong> takes two vectors, the message and the node's own previous vector, and gives the new one.</li>
</ol>
<div class="formula">$$h_u^{k} = \mathrm{UPDATE}^{k}\Big(h_u^{k-1},\; \underbrace{\mathrm{AGGREGATE}^{k}\big(\{h_v^{k-1} : v\in N(u)\}\big)}_{m_u^{k}\text{, the message from } N(u)}\Big)$$</div>
<p>Read it from the inside out: take the neighbours' old vectors, make one message, and combine it with your own old vector. After $K$ layers the result is the node embedding, $z_u = h_u^K$. Four points matter.</p>
<p><strong>1. AGGREGATE receives a <span class="hl">set</span>.</strong> The neighbours have no order, so the result cannot depend on one. If the neighbours have the values 2, 3 and 4, then “the sum” (9), “the mean” (3) and “the maximum” (4) are allowed. “The first one” is not: which one is first? The number of neighbours can also change from node to node, and a sum works with any number of them.</p>
<p><strong>2. All nodes update at the same moment.</strong> Everybody reads the old vectors, then everybody writes the new ones. “Iteration” and “layer” mean the same thing.</p>
<p><strong>3. All nodes of a layer share the same weights.</strong> There is one rule, and every node applies it to its own neighbourhood. One set of weights per node would mean too many parameters. It would also mean <em>overfitting</em>: the model memorises the training data and fails on new data.</p>
<p><strong>4. Both functions are differentiable.</strong> They are usually small neural networks. “Differentiable” means that we can compute how a small change of each weight changes the error. Gradient descent needs exactly this to train them: it moves each weight a little in the direction that reduces the error.</p>

<details class="think"><summary><span>Watch out: “message” means something else in PyG</span></summary><div><p>In the notes the message $m_u$ is the <em>output</em> of AGGREGATE. In PyTorch Geometric (PyG), <code>message()</code> is what each single neighbour <em>sends</em>, and <code>aggregate()</code> comes after it. Same computation, different use of the word.</p></div></details>
<h3>It respects the rules</h3>
<p class="prio detail"><b>Detail</b> The proof is optional. Know the statement: invariant for one node, equivariant for the whole layer (L10).</p>
<p>A single node reads its neighbours as a set, so its embedding ignores their order: it is permutation <strong>invariant</strong>. The whole layer, with one row per node, is therefore permutation <strong>equivariant</strong>.</p>
<details class="think"><summary><span>The proof, by induction on the layer</span></summary><div>
<p>Let $\pi$ relabel the graph, with matrix $P$: $A^\pi = PAP^\top$, $X^\pi = PX$.</p>
<ol>
<li><strong>Base case $k=0$.</strong> $H^0 = X$, and $f(PAP^\top, PX) = PX = P f(A,X)$.</li>
<li><strong>Hypothesis.</strong> At layer $k-1$ the relabelled node has the old embedding: $h^{k-1}_{\pi(u)} = h^{k-1}_u$.</li>
<li><strong>Neighbourhoods move along.</strong> By definition of isomorphism, $N^{G_\pi}(\pi(u)) = \{\pi(v) : v\in N^G(u)\}$. So $\pi(u)$ receives $ \{h^{k-1}_{\pi(v)}\} = \{h^{k-1}_v : v\in N^G(u)\}$, the same set that $u$ received.</li>
<li><strong>AGGREGATE is invariant</strong>, so $m^k_{\pi(u)} = m^k_u$.</li>
<li><strong>Conclusion.</strong> $h^k_{\pi(u)} = \mathrm{UPDATE}(h^{k-1}_{\pi(u)}, m^k_{\pi(u)}) = \mathrm{UPDATE}(h^{k-1}_u, m^k_u) = h^k_u$. In matrix form, $H^k_\pi = PH^k$.</li>
</ol>
<p><strong>Where does it break if an LSTM reads the neighbours in index order?</strong> At step 4. An LSTM is a network that reads a sequence. If the indices change, the sequence changes, and in general $m^k_{\pi(u)} \neq m^k_u$. Aggregators that depend on order need extra tricks, such as averaging over permutations or random orderings (<a href="#gnn-aggregators">next page</a>).</p>
</div></details>

<h2>The basic GNN: an MLP plus a multiplication by $A$</h2>
<p class="prio core"><b>Core</b> From the formula to a real layer. Bias and constants are details (L10).</p>
<p>AGGREGATE and UPDATE were two empty boxes. Now fill them with the simplest choices. AGGREGATE is a <strong>sum</strong>. UPDATE is a <strong>linear layer followed by an activation</strong>:</p>
<div class="formula">$$m_u^k = \sum_{v\in N(u)} h_v^{k-1}, \qquad h_u^k = \sigma\Big(W_{self}^k\, h_u^{k-1} + W_{neigh}^k\, m_u^k + b^k\Big)$$</div>
<ul>
<li>$W_{self}^k$ says how much, and how, to use <strong>your own</strong> vector.</li>
<li>$W_{neigh}^k$ says the same for the <strong>message of the neighbours</strong>.</li>
<li>$\sigma$ is an activation such as ReLU or tanh, and $b^k$ is the bias.</li>
</ul>
<p>The two matrices are what the training learns. Look at the extreme cases. If $W_{neigh}=0$, the node ignores the graph, and we are back to an MLP on the features. If $W_{self}=0$, the node forgets itself and listens only to the others. Training finds a good balance for the task.</p>
<p><strong>One node by hand.</strong> Let every embedding be a single number. Node $u$ has $h_u=1$, and its three neighbours have $2,3,4$. Take $W_{self}=0.5$, $W_{neigh}=1$, $b=0$. The message is $2+3+4=9$, and the new value is $\mathrm{ReLU}(0.5\cdot1+1\cdot9)=9.5$.</p>
<p>With vectors, the two weights become matrices of size $d_k\times d_{k-1}$, where $d_k$ is the length of the embeddings at layer $k$. They are the same for every node, so <strong>the number of parameters does not depend on $n$</strong>. This solves the first problem of the MLP.</p>
<h3>All nodes at once</h3>
<p>Computing one node at a time is slow. A matrix product does all of them together. Stack the embeddings as the rows of a matrix $H^k\in\mathbb{R}^{n\times d_k}$, one row per node.</p>
<p>Row $u$ of $A$ has a 1 for each neighbour of $u$, and 0 elsewhere. So row $u$ of $AH^{k-1}$ <em>selects the neighbours' rows and sums them</em>. In the example above, with $u$ first and then its three neighbours:</p>
<div class="formula">$$\underbrace{[\,0\;\;1\;\;1\;\;1\,]}_{\text{row } u \text{ of } A}\begin{bmatrix}1\\2\\3\\4\end{bmatrix}=2+3+4=9$$</div>
<p>This is the same message as before. In general, entry $j$ of the message is $m_u[j]=\sum_v A_{uv}h_v[j]$. All the messages together are $AH^{k-1}$, and the whole layer is</p>
<div class="formula">$$H^k = \sigma\big(\underbrace{A H^{k-1} W_{neigh}^\top}_{\text{from the neighbours}} + \underbrace{H^{k-1} W_{self}^\top}_{\text{from yourself}}\big)$$</div>
<p>(The matrices are transposed, and on the right, because the embeddings are now rows. The bias is left out.)</p>
<div class="idea box"><p><strong>Remove $A$ from this formula, and an ordinary MLP is left.</strong> One multiplication by a constant matrix is the whole difference. In code, a GNN layer is a linear layer with a fixed matrix in front of it.</p></div>

<p>$A$ is <strong>sparse</strong> (almost all zeros), so the product is cheap: the zeros cost nothing, and only the edges count. This is why GNNs scale to millions of edges. Not every GNN has such a neat matrix form, but all can be written as message passing.</p>
<div class="fig wide" id="gb-mp"><div class="figtitle">Message passing, one layer at a time</div>
  <div class="controls">
    <label>rule <select id="gb-mp-rule">
      <option value="basic">basic GNN: ReLU(W_self h + W_neigh Σ h_v)</option>
      <option value="sum">sum only: Σ h_v</option>
      <option value="mean">mean over N(u) ∪ {u}</option>
    </select></label>
    <button class="btn" id="gb-mp-next" type="button">Next layer</button>
    <button class="btn ghost" id="gb-mp-reset" type="button">Reset to H⁰ = X</button>
    <output id="gb-mp-k" class="mono">k = 0</output>
  </div>
  <div class="row"><div class="stage" id="gb-mp-g"></div><div class="stage" id="gb-mp-m"></div></div>
  <div class="readout" id="gb-mp-read"></div>
  <p class="cap">Each node starts with a 2-D feature vector (badges). Press <b>Next layer</b>: dots travel along every edge in both directions, then every node updates at once. Click a node to follow it: its row of $A$ selects the outlined rows of $H^{k-1}$, which add up to its message. Basic GNN weights are fixed here: $W_{self} = 0.6\,I$, $W_{neigh} = \begin{bmatrix}0.5 & -0.2\\ 0.1 & 0.5\end{bmatrix}$, $b = 0$. Try "sum only" for a few layers and watch the numbers of the well-connected node C run away.</p>
</div>
<details class="think"><summary><span>The layer in PyTorch</span></summary><div>
<pre><code>import torch

class BasicGNNLayer(torch.nn.Module):
    """h_u = relu(W_self h_u + W_neigh * sum of neighbour h_v + b)"""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_self = torch.nn.Linear(d_in, d_out, bias=True)    # carries b^k
        self.W_neigh = torch.nn.Linear(d_in, d_out, bias=False)

    def forward(self, H, A):            # H: [n, d_in], A: sparse [n, n]
        M = torch.sparse.mm(A, H)       # row u = sum of neighbour rows
        return torch.relu(self.W_self(H) + self.W_neigh(M))</code></pre>
</div></details>

<h2>$K$ layers see $K$ hops</h2>
<p class="prio core"><b>Core</b> With the computation graph (L10).</p>
<p>After one layer, a node knows about its neighbours. At the second layer the neighbours already know about <em>their</em> neighbours, so news from two hops away arrives through them. It is like gossip: every day you talk only to your friends, but after two days you know what happened to the friends of your friends.</p>
<p>The nodes that can influence $u$ after $K$ layers are its $K$-hop neighbourhood, the <strong>receptive field</strong> of $u$. In a CNN it also grows with depth; here its shape follows the graph.</p>
<p>Unroll the recursion for one target node and you get a tree. For node A of the lecture's graph, $h_A^2$ needs $h_B^1, h_C^1, h_D^1$, and each of those needs its own neighbours at layer 0. This tree is the <strong>computation graph</strong> of A. Each node has its own tree, but all trees share the weights of each layer.</p>
<div class="fig wide" id="gb-rf"><div class="figtitle">Receptive field and computation tree</div>
  <div class="controls">
    <label>layers $K$ <input type="range" id="gb-rf-k" min="1" max="3" step="1" value="2"><output id="gb-rf-ko">2</output></label>
    <span class="mono">click a node to make it the target</span>
  </div>
  <div class="row"><div class="stage" id="gb-rf-g"></div><div class="stage" id="gb-rf-t"></div></div>
  <div class="readout" id="gb-rf-read"></div>
  <p class="cap">The lecture's graph (target A). Left: nodes within $K$ hops, badge = hop distance. Right: the unrolled computation tree, root on the left at layer $K$, leaves on the right at layer 0; each grey box is an AGGREGATE+UPDATE network. Compare the tree's size with the number of distinct nodes: the same node shows up many times. As in the lecture figure, the node's own previous embedding (also used by UPDATE) is not drawn.</p>
</div>
<p>At $K=2$ a node also receives <strong>itself</strong> back, as seen by its neighbours: A sends its vector to B at the first layer, and B sends it back, mixed with others, at the second.</p>
<p>So $h_u^K$ contains two kinds of information about these nodes: their <strong>features</strong>, and the <strong>structure</strong>, for example the degrees around $u$. Even if all features are equal, a node in a dense region sums more terms than a node on the periphery.</p>
<p><strong>How many layers?</strong> 1, 2, at most 3 for the basic models. More layers sound better, because each node hears more. But if everybody hears the whole graph, everybody hears the same things and ends up with nearly the same vector. Then the vectors cannot tell the nodes apart. This is <a href="#gnn-depth">oversmoothing</a>.</p>
<details class="think"><summary><span>Two nodes have identical $K$-hop neighbourhoods (same shape, same features). Can a $K$-layer GNN tell them apart?</span></summary><div><p>No. Their computation trees are identical, and the GNN computes a deterministic function of the tree. This is the root of the limits of message passing, closely related to the Weisfeiler–Lehman test from <a href="#graphlets">Isomorphism &amp; graphlets</a>.</p></div></details>

<h2>What if the nodes have no features?</h2>
<p class="prio core"><b>Core</b> Know the options, and which one to try first (L10).</p>
<p>Label propagation and shallow embeddings work without features. A GNN <strong>needs</strong> a starting vector $h_u^0=x_u$, because at the first layer the nodes must have something to send. If the data has none, make one:</p>
<div class="tbl"><table>
<tr><th>Option</th><th>What you get</th><th>Problem</th></tr>
<tr><td>a) Node statistics: degree, clustering coefficient, PageRank…</td><td>structural information (see <a href="#node-features">node features</a>)</td><td>made by hand: you choose what the model can see</td></tr>
<tr><td>b) One-hot vector $x_u = e_u \in \mathbb{R}^n$: all zeros, with a 1 in position $u$</td><td>one free learnable vector per node: the first weight matrix acts as a lookup table</td><td><strong>transductive</strong>: the input size is $n$, and a new node has no column</td></tr>
<tr><td>c) Constant $x_u = 1$</td><td>works on new nodes; with a sum, the model can still count degrees and walks</td><td>all nodes start equal, so only structure can separate them, and some subgraphs stay indistinguishable</td></tr>
<tr><td>d) Random vector in $\mathbb{R}^{d}$</td><td>nodes start different from each other, as if each had a random name tag</td><td>the values have no meaning and change between runs</td></tr>
</table></div>
<p><strong>A good default:</strong> a handful of cheap local statistics, not only the degree; or random vectors if the graph is homophilic (neighbours tend to be similar). Avoid expensive centralities on large graphs, and avoid one-hot vectors.</p>
<p>On a homophilic graph the initial features matter less than you would expect, because the graph already carries much of the same information. A random start reaches similar results; it just needs more epochs (passes over the training data).</p>
<details class="think"><summary><span>Every node starts with 1. What do sum and mean give?</span></summary><div><p><strong>Sum</strong> (no self-loops, $W=1$): after one layer $h_u^1$ is the degree of $u$, because you add a 1 for each neighbour. After two layers it is the number of walks of length 2 from $u$, and so on.</p><p><strong>Mean</strong>: the mean of equal vectors is the same vector. Every node stays at 1 forever, and the structure is invisible. You can see this in the last figure of the page, with “all ones”. (The sum there includes the node itself, so its first layer shows the degree plus 1.)</p></div></details>

<h2>From the basic GNN to the GCN</h2>
<div class="box"><div class="lbl">GCN in three lines</div><ol>
<li><strong>Start:</strong> the basic GNN, with a graph and features for every node.</li>
<li><strong>Add self-loops:</strong> every node becomes a neighbour of itself, so one weight matrix is enough.</li>
<li><strong>Normalise:</strong> divide each message by the square roots of the two degrees, so that hubs do not dominate.</li>
</ol><p>So the GCN is simpler and more stable than the basic GNN, but it cannot treat a node differently from its neighbours.</p></div>
<h3>Change 1: self-loops</h3>
<p class="prio core"><b>Core</b> One matrix instead of two, and what you lose with it: expressive power (L11).</p>
<p>Connect every node to itself. Then the node is one of its own neighbours. Its own vector arrives inside the message, and a separate UPDATE is not needed:</p>
<div class="formula">$$h_u^k = \mathrm{AGGREGATE}\big(\{h_v^{k-1} : v\in N(u)\cup\{u\}\}\big)$$</div>
<p>In matrix form, a self-loop is a 1 on the diagonal of $A$. So replace $A$ by $\tilde A=A+I$:</p>
<div class="formula">$$H^k = \sigma\big(\tilde A H^{k-1} W^k\big),\qquad \tilde A=A+I$$</div>
<p>There is one matrix $W^k$ instead of two, so the model is simpler and has fewer parameters. (From here on $W^k$ is written without the transpose, as in the notes.)</p>
<p>The price is <strong>expressive power</strong>, the ability to give different answers to different situations. The model <span class="hl">cannot treat the node's own information differently from its neighbours'</span>. Compare two nodes, with the same weights as before ($W=1$ for the self-loop version):</p>
<div class="tbl"><table>
<tr><th>Own value</th><th>Neighbours</th><th>Basic GNN: $0.5\cdot\text{own}+1\cdot\text{sum}$</th><th>Self-loops: sum of all</th></tr>
<tr><td>1</td><td>2, 3, 4</td><td>$0.5+9=9.5$</td><td>$1+2+3+4=10$</td></tr>
<tr><td>4</td><td>1, 2, 3</td><td>$2+6=8$</td><td>$4+1+2+3=10$</td></tr>
</table></div>
<p>The basic GNN sees two different nodes. With self-loops they become the same, and no choice of $W$ can separate them. In the same way, the basic GNN could keep its own features and ignore the neighbours. This one cannot.</p>
<h3>Change 2: normalise</h3>
<p class="prio core"><b>Core</b> With a plain sum, hubs dominate. GCN is the first baseline to try (L11).</p>
<p><strong>The problem.</strong> With a sum, the size of a vector depends on the number of neighbours. If all the neighbours send the value 1, a node with 2 neighbours gets 2, and a hub with 200 neighbours gets 200. At the next layer the hub sends its huge value to everyone. Each layer makes it worse, the numbers become unstable, and training is hard.</p>
<p><strong>The fix.</strong> Divide by the degree, in one of two ways. (Here $\deg$ counts the self-loop too. The notes write $k(u)$ for the degree. This page uses $\deg(u)$, because $k$ is already the layer.)</p>
<div class="cols">
<div class="box"><div class="lbl">a) Mean</div><p>$$m_u^k = \frac{1}{\deg(u)}\sum_{v\in N(u)\cup\{u\}} h_v^{k-1}$$</p><p>Each node takes the average. All its neighbours count the same.</p></div>
<div class="box"><div class="lbl">b) Symmetric</div><p>$$m_u^k = \sum_{v\in N(u)\cup\{u\}} \frac{h_v^{k-1}}{\sqrt{\deg(u)\deg(v)}}$$</p><p>The degree of the receiver $u$ <em>and</em> of the sender $v$ both count.</p></div>
</div>
<p>Why look at the sender too? A hub talks to everybody, so its message says little about you in particular. A neighbour with few links is a more specific source. The symmetric version listens less to popular neighbours. It is called symmetric because the weight from $u$ to $v$ is the same as from $v$ to $u$.</p>
<p><strong>Example.</strong> Node $u$ has degree 9. How much does the message of a neighbour $v$ count?</p>
<div class="tbl"><table>
<tr><th>Neighbour $v$</th><th>Sum</th><th>Mean</th><th>Symmetric</th></tr>
<tr><td>degree 4</td><td>1</td><td>1/9</td><td>$1/\sqrt{9\cdot4}=1/6$</td></tr>
<tr><td>degree 100, a hub</td><td>1</td><td>1/9</td><td>$1/\sqrt{9\cdot100}=1/30$</td></tr>
</table></div>
<h3>The GCN formula</h3>
<div class="idea box"><div class="lbl">GCN</div><p><strong>Self-loops + symmetric normalisation = the Graph Convolutional Network</strong> (Kipf &amp; Welling, 2016/17), one of the most popular baselines:</p><p>$$H^k = \sigma\big(\tilde D^{-1/2}\,\tilde A\,\tilde D^{-1/2}\, H^{k-1} W^k\big)$$</p></div>
<p>It looks heavy, but it is the symmetric rule above for all nodes at once. $\tilde D$ is the diagonal matrix of the degrees of $\tilde A$. Read it in pieces:</p>
<ul>
<li>$H^{k-1}W^k$ transforms the vector of every node, as in an MLP.</li>
<li>$\tilde A$ sums over the neighbours and the node itself.</li>
<li>The two $\tilde D^{-1/2}$ divide by the square root of the degree, one for the receiver and one for the sender.</li>
<li>$\sigma$ is the activation.</li>
</ul>
<p>Only $W^k$ is learned. Everything between $\sigma$ and $H^{k-1}$ is a constant matrix, computed once from the graph. It is the normalisation of <a href="#label-spreading">label spreading</a>, with self-loops added.</p>
<p>A <em>baseline</em> is the simple method that you try first and compare with. Start from GCN: if it performs well, you do not need anything more complex.</p>
<details class="think"><summary><span>The mean version in matrix form</span></summary><div><p>$$H^k = \sigma\big(\tilde D^{-1}\tilde A H^{k-1}W^k\big)$$ There is only one factor, $\tilde D^{-1}$ on the left, because only the degree of the receiver counts.</p></div></details>
<p>In the figure, choose “sum” and “all ones”: the hub goes $1\to9\to27\to123\to\dots$ and pulls its neighbours up with it. The other two versions stay in a fixed range.</p>

<div class="fig wide" id="gb-norm"><div class="figtitle">Sum vs mean vs symmetric on a graph with a hub</div>
  <div class="controls">
    <label>aggregation <select id="gb-norm-agg">
      <option value="sum">sum: Ã H</option>
      <option value="mean">mean: D̃⁻¹ Ã H</option>
      <option value="sym">symmetric (GCN): D̃^-½ Ã D̃^-½ H</option>
    </select></label>
    <label>layers <input type="range" id="gb-norm-k" min="0" max="8" step="1" value="2"><output id="gb-norm-ko">2</output></label>
    <label>features <select id="gb-norm-x"><option value="rand">random in [0, 1]</option><option value="ones">all ones</option></select></label>
  </div>
  <div class="row"><div class="stage" id="gb-norm-g"></div><div class="stage" id="gb-norm-p"></div></div>
  <div class="readout" id="gb-norm-read"></div>
  <p class="cap">Pure propagation ($W = I$, no activation) so you see only the effect of the aggregation. Node size and badge show the current value. Right: hub (solid) and leaf 1 (dashed) on a log scale for all three schemes. With sum, the hub jumps by a factor 9 at the first layer (8 neighbours + itself), then grows about 4 times per layer (8 neighbours + itself) and drags its neighbours along. Mean and symmetric stay in a fixed range. Now pick "all ones" with mean: every node stays at exactly 1, so the degree information is gone.</p>
</div>
<details class="think"><summary><span>Why do the mean and the symmetric version stay bounded, while the sum does not?</span></summary><div><p>The rows of $\tilde D^{-1}\tilde A$ sum to 1. Each new value is a weighted average of old ones, so it can never leave the old range. $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ has the same eigenvalues as $\tilde D^{-1}\tilde A$ (they are similar matrices), all in $(-1, 1]$, so repeating it cannot blow up either. The largest eigenvalue of $\tilde A$ is at least the average degree plus one, so $\tilde A^k$ grows exponentially.</p></div></details>
<details class="think"><summary><span>GCN in PyTorch Geometric</span></summary><div>
<pre><code>from torch_geometric.nn import GCNConv
# GCNConv adds self-loops and applies D^-1/2 (A+I) D^-1/2 internally
conv1, conv2 = GCNConv(d_in, 16), GCNConv(16, n_classes)
h = torch.relu(conv1(x, edge_index))
out = conv2(h, edge_index)</code></pre>
</div></details>
<h3>What normalising costs</h3>
<p class="prio core"><b>Core</b> Normalisation hides the degree (L11).</p>
<p>The degree is also information. In a power-law graph most nodes have few links and very few nodes have a huge number, so a very high degree almost identifies a node. After normalisation this clue is gone. For example, let every node start with 1. With the sum, a node of degree 200 stands out from one of degree 2. With the mean, both get exactly 1.</p>
<p>So normalise when <strong>node features matter more than structure</strong>. If the task depends on how connected a node is, a sum may be better.</p>

<h2>The layers side by side</h2>
<div class="tbl"><table>
<tr><th>Layer</th><th>Formula for $H^k$</th><th>Own vector kept separate?</th><th>Hubs</th></tr>
<tr><td>MLP</td><td>$\sigma(HW^\top)$</td><td>it ignores the graph</td><td>no effect</td></tr>
<tr><td>Basic GNN</td><td>$\sigma(AHW_{neigh}^\top+HW_{self}^\top)$</td><td class="yes">yes, two matrices</td><td>dominate</td></tr>
<tr><td>Self-loops only</td><td>$\sigma(\tilde AHW)$</td><td class="no">no</td><td>dominate</td></tr>
<tr><td>GCN</td><td>$\sigma(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW)$</td><td class="no">no</td><td>under control, and hub neighbours count less</td></tr>
</table></div>
<p><strong>What comes next.</strong> Sum, mean and symmetric weights are all fixed in advance. The <a href="#gnn-aggregators">next page</a> asks whether AGGREGATE itself can be learned.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“An MLP on the rows of $A$ grows with the graph, works for one size only, and depends on the node order. A graph model must be equivariant for nodes and invariant for whole graphs. Message passing respects this. At each layer, AGGREGATE turns the set of neighbour vectors into a message, and UPDATE combines it with the node's own vector, with weights shared by all nodes. In matrix form this is an MLP with a multiplication by $A$ in front. After $K$ layers a node sees its $K$-hop neighbourhood. A plain sum lets hubs dominate, so GCN adds self-loops and the symmetric normalisation. The price is that the node's own information is mixed with the rest, and the degree is hidden.”</p></div>

<details class="think"><summary><span>Slips in the handwritten notes on these topics</span></summary><div><ul>
<li><strong>GCN formula.</strong> The notes write $D^{-1/2}\tilde A D^{1/2}$, with a positive exponent on the right. The correct operator is $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$. With $+\tfrac12$ the entry for edge $(u,v)$ would be $\sqrt{\deg(v)/\deg(u)}$: not symmetric, and it would <em>boost</em> high-degree neighbours, the opposite of normalising.</li>
<li><strong>The table of the 5-node example.</strong> The values “1.4, −1” are written once, between rows C and D, so it is unclear which row they belong to. Here they go to C, and D gets the made-up features $(0.5, 1)$ in italics. Nothing on this page depends on that choice.</li>
</ul></div></details>

<h2>Papers from the exam list</h2>
<div class="paper"><b>Neural Message Passing for Quantum Chemistry</b><span class="who">Gilmer, Schoenholz, Riley, Vinyals, Dahl · ICML 2017</span>
<p class="note">Introduces the <strong>MPNN</strong> framework, the general "message function + update function + readout" template that this page follows, and shows that many earlier models (including Duvenaud's fingerprints and GCN-like models) are special cases. Their best model uses edge-conditioned messages (an edge network that turns bond features into a weight matrix), a GRU update and a Set2Set readout to predict quantum-chemical properties of molecules. Implementing it means a graph-level regression on <strong>QM9</strong> (about 130k small molecules, 12 targets, reported as mean absolute error); PyG provides <code>QM9</code>, <code>NNConv</code> and <code>Set2Set</code>.</p></div>
<div class="paper"><b>Convolutional Networks on Graphs for Learning Molecular Fingerprints</b><span class="who">Duvenaud, Maclaurin, Aguilera-Iparraguirre, Gómez-Bombarelli, Hirzel, Aspuru-Guzik, Adams · NeurIPS 2015</span>
<p class="note">Replaces hand-crafted circular (ECFP/Morgan) fingerprints with a differentiable version: each layer sums neighbour features (a basic sum-aggregation GNN with degree-specific weights), and every layer writes into a fingerprint vector through a softmax, summed over all atoms. That readout is an early graph-level, invariant pooling. Implementing it means molecule property prediction (solubility, drug efficacy, photovoltaic efficiency in the paper) and comparing against fixed ECFP fingerprints with RDKit.</p></div>
`,
    init(root) {
      const { el, graph, matrix, plot, color, la } = MLG;
      const q = s => root.querySelector(s);
      const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      // ---------- small 5-node drawing next to the table ----------
      (function () {
        const g = graph(q('#gb-g5'), gdata(G5, 0.82, 5, 5), { width: 290, height: 200, r: 15, drag: false });
        g.nodeStyle(n => ({ ring: n.id === 1 }));
      })();

      // ---------- static relabelling figure ----------
      (function () {
        const piLab = ['E', 'F', 'D', 'C', 'B', 'A'];            // identity -> label in graph 2
        const colIdx = [1, 4, 2, 0, 3, 5];                        // orange, gold, green, blue, purple, grey
        const mk = (container, labels) => {
          const d = gdata(HAM, 0.6, 4, -8); d.nodes.forEach((n, i) => { n.label = labels[i]; });
          const g = graph(container, d, { width: 238, height: 158, r: 13, drag: false });
          g.nodeStyle((n, i) => ({ fill: color.cat(colIdx[i]) }));
          return g;
        };
        const encTable = (container, labels, boxed) => {
          const order = ['A', 'B', 'C', 'D', 'E', 'F'];
          let h = '<table class="mat"><tr><th></th><th>ENC row</th></tr>';
          order.forEach(L => {
            const ident = labels.indexOf(L);
            h += `<tr><th>${L}</th><td style="background:${color.cat(colIdx[ident])};${L === boxed ? 'outline:2.5px solid var(--ink);' : ''}min-width:56px"></td></tr>`;
          });
          container.appendChild(el('div', { html: h + '</table>', style: 'margin-top:6px' }));
        };
        const c1 = q('#gb-relab1'), c2 = q('#gb-relab2');
        c1.appendChild(el('div', { class: 'mono', text: 'G₁: original labels' }));
        mk(c1, HAM.ids); encTable(c1, HAM.ids, 'A');
        c2.appendChild(el('div', { class: 'mono', text: 'G₂: relabelled by π' }));
        mk(c2, piLab); encTable(c2, piLab, 'E');
      })();

      // ---------- permutation demo ----------
      (function () {
        const n = 5, A = la.adj(n, G5.E), X = G5.X;
        const Wn = [[0.5, -0.3], [0.2, 0.4]], Ws = [[0.5, 0.1], [-0.2, 0.5]];
        const Rw = MLG.rng(5);
        const W1 = Array.from({ length: 8 }, () => Array.from({ length: 35 }, () => Rw.normal() * 0.3));
        const b1 = Array.from({ length: 8 }, () => Rw.normal() * 0.1), w2 = Array.from({ length: 8 }, () => Rw.normal() * 0.6);
        const R = MLG.rng(42);
        let order = [0, 1, 2, 3, 4], follow = 2, hist = [];
        const relu = M => M.map(r => r.map(x => Math.max(0, x)));
        const g = graph(q('#gb-perm-g'), gdata(G5, 1, 0, 8), { width: 360, height: 240, r: 16 });
        g.onClick(id => { follow = id; draw(); });
        function compute() {
          const P = la.zeros(n); order.forEach((o, i) => { P[i][o] = 1; });
          const Ap = order.map(i => order.map(j => A[i][j])), Xp = order.map(i => X[i].slice());
          const H = relu(la.add(la.mul(la.mul(Ap, Xp), la.T(Wn)), la.mul(Xp, la.T(Ws))));
          const read = [0, 1].map(j => H.reduce((s, r) => s + r[j], 0));
          const inp = [...Ap.flat(), ...Xp.flat()];
          const hid = W1.map((w, i) => Math.tanh(la.dot(w, inp) + b1[i]));
          const mlp = la.dot(w2, hid);
          return { P, Ap, Xp, H, read, mlp };
        }
        function draw() {
          const r = compute();
          const pos = order.indexOf(follow);
          g.nodeStyle(nd => ({ ring: nd.id === follow, fill: nd.id === follow ? color.token('--mark') : '' }));
          g.badges(nd => '#' + (order.indexOf(nd.id) + 1));
          const rows = order.map((o, i) => (i + 1) + ' ' + G5.ids[o]);
          const box = q('#gb-perm-m'); box.innerHTML = '';
          box.style.display = 'flex'; box.style.flexWrap = 'wrap'; box.style.gap = '10px';
          const part = (title, M, o) => { const d = el('div', {}, box); el('div', { class: 'mono', html: title }, d); const m = el('div', {}, d); matrix(m, M, o); };
          part('P', r.P, { rows: order.map((o, i) => i + 1), cols: order.map((_, j) => j + 1), hot: (i, j) => i === pos && r.P[i][j] === 1 });
          part('PAPᵀ', r.Ap, { rows, cols: order.map(o => G5.ids[o]), hot: i => i === pos });
          part('PX', r.Xp, { rows, cols: ['F1', 'F2'], fmt: x => num(x, 1), on: () => false, hot: i => i === pos });
          part('H (one GNN layer)', r.H, { rows, cols: ['h1', 'h2'], fmt: x => num(x, 2), heat: true, hot: i => i === pos });
          hist.push(r.mlp); if (hist.length > 6) hist.shift();
          q('#gb-perm-read').textContent =
            `row order:            ${order.map(o => G5.ids[o]).join(', ')}\n` +
            `node ${G5.ids[follow]} sits in row ${pos + 1};  its row of H = ${vec(r.H[pos])}     (same values every time: equivariant)\n` +
            `graph readout 1ᵀH  = ${vec(r.read)}     (never changes: invariant)\n` +
            `MLP(flatten[A | X]) = ${num(r.mlp, 3)}     last outputs: ${hist.map(x => num(x, 3)).join(', ')}`;
        }
        q('#gb-perm-shuf').addEventListener('click', () => {
          const old = order.join(); let o;
          do { o = order.slice(); for (let i = n - 1; i > 0; i--) { const j = R.int(i + 1);[o[i], o[j]] = [o[j], o[i]]; } } while (o.join() === old);
          order = o; draw();
        });
        q('#gb-perm-reset').addEventListener('click', () => { order = [0, 1, 2, 3, 4]; draw(); });
        draw();
      })();

      // ---------- receptive field + computation tree ----------
      (function () {
        const n = 6, N = nbrs(n, HAM.E);
        let target = 0;
        const ks = q('#gb-rf-k'), ko = q('#gb-rf-ko');
        const g = graph(q('#gb-rf-g'), gdata(HAM, 0.9, 6, 8), { width: 350, height: 240, r: 16 });
        g.onClick(id => { target = id; draw(); });
        const hop = s => { const d = new Array(n).fill(Infinity); d[s] = 0; const Q = [s]; while (Q.length) { const u = Q.shift(); N[u].forEach(v => { if (d[v] === Infinity) { d[v] = d[u] + 1; Q.push(v); } }); } return d; };
        function build(u, depth) { return { u, depth, kids: depth > 0 ? N[u].map(v => build(v, depth - 1)) : [] }; }
        function draw() {
          const K = +ks.value; ko.textContent = K;
          const d = hop(target);
          g.nodeStyle(nd => ({ ring: nd.id === target, fill: nd.id === target ? color.token('--mark') : d[nd.id] <= K ? '' : '', dim: d[nd.id] > K }));
          g.badges(nd => d[nd.id] <= K ? (d[nd.id] === 0 ? 'target' : d[nd.id] + ' hop' + (d[nd.id] > 1 ? 's' : '')) : '');
          g.edgeStyle(e => ({ hot: d[e.s] < K && d[e.t] <= K || d[e.t] < K && d[e.s] <= K, dim: !(d[e.s] <= K && d[e.t] <= K) }));
          // tree layout: root left, leaves right
          const T = build(target, K);
          let leaves = 0; const count = t => { if (!t.kids.length) { t.y = leaves++; return; } t.kids.forEach(count); t.y = t.kids.reduce((s, c) => s + c.y, 0) / t.kids.length; };
          count(T);
          const step = 15, W = 360, H = Math.max(200, leaves * step + 30), x0 = 22, dx = (W - 44) / K;
          const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'computation tree' });
          const yOf = t => 16 + t.y * step + (H - 30 - (leaves - 1) * step) / 2;
          let total = 0; const seen = new Map();
          const gl = el('g', {}, svg), gn = el('g', {}, svg);
          (function walk(t, lev) {
            total++; seen.set(t.u, (seen.get(t.u) || 0) + 1);
            const x = x0 + lev * dx, y = yOf(t);
            if (t.kids.length) {
              const bx = x + 16, bw = 10;
              const r = el('rect', { x: bx, y: y - 5, width: bw, height: 10, rx: 2 }, gl); r.style.fill = color.token('--muted');
              t.kids.forEach(c => {
                const cx = x0 + (lev + 1) * dx, cy = yOf(c);
                const p = el('path', { d: `M${cx - 8},${cy} C${(cx + bx + bw) / 2},${cy} ${(cx + bx + bw) / 2},${y} ${bx + bw},${y}` }, gl);
                p.style.fill = 'none'; p.style.stroke = color.token('--edge'); p.style.strokeWidth = 1.2; p.style.opacity = .6;
                walk(c, lev + 1);
              });
            }
            const c = el('circle', { cx: x, cy: y, r: t.kids.length || K === 0 ? 8.5 : 6.5 }, gn);
            c.style.fill = t.u === target ? color.token('--mark') : color.token('--node'); c.style.stroke = color.token('--surface'); c.style.strokeWidth = 1.5;
            const tx = el('text', { x, y: y + 3.5, 'text-anchor': 'middle', text: HAM.ids[t.u] }, gn);
            tx.style.fill = '#fff'; tx.style.font = `600 ${t.kids.length ? 10 : 9}px var(--f-display)`;
          })(T, 0);
          for (let k = 0; k <= K; k++) { const t = el('text', { class: 'p-tick', x: x0 + k * dx, y: H - 4, 'text-anchor': 'middle', text: 'k=' + (K - k) }, svg); }
          const st = q('#gb-rf-t'); st.innerHTML = ''; st.appendChild(svg);
          const rf = d.map((x, i) => x <= K ? HAM.ids[i] : null).filter(Boolean);
          const reps = [...seen.entries()].filter(([, c]) => c > 1).map(([u, c]) => HAM.ids[u] + '×' + c).join(', ');
          q('#gb-rf-read').textContent = `target ${HAM.ids[target]}, K = ${K}\nreceptive field (≤ ${K} hops): {${rf.join(', ')}}  →  ${rf.length} distinct nodes\ncomputation tree: ${total} tree nodes${reps ? '  (repeats: ' + reps + ')' : ''}`;
        }
        ks.addEventListener('input', draw); draw();
      })();

      // ---------- message passing stepper ----------
      (function () {
        const n = 6, N = nbrs(n, HAM.E), A = la.adj(n, HAM.E);
        const X0 = [[1, 0], [0, 1], [0, 0], [1, 1], [0.5, 0], [0, 0.5]];
        const Ws = [[0.6, 0], [0, 0.6]], Wn = [[0.5, -0.2], [0.1, 0.5]];
        const rule = q('#gb-mp-rule'), next = q('#gb-mp-next'), reset = q('#gb-mp-reset'), ko = q('#gb-mp-k');
        let hist = [X0.map(r => r.slice())], sel = 2, busy = false;
        const g = graph(q('#gb-mp-g'), gdata(HAM), { width: 400, height: 275, r: 17 });
        g.onClick(id => { sel = id; draw(); });
        function step(H) {
          return H.map((h, u) => {
            const s = [0, 0]; N[u].forEach(v => { s[0] += H[v][0]; s[1] += H[v][1]; });
            if (rule.value === 'sum') return s;
            if (rule.value === 'mean') { const c = N[u].length + 1; return [(s[0] + h[0]) / c, (s[1] + h[1]) / c]; }
            const a = la.mul(Ws, h), b = la.mul(Wn, s); return [Math.max(0, a[0] + b[0]), Math.max(0, a[1] + b[1])];
          });
        }
        function draw() {
          const k = hist.length - 1, H = hist[k], Hp = k ? hist[k - 1] : null;
          ko.textContent = 'k = ' + k;
          const mx = Math.max(1e-9, ...H.map(r => la.norm(r)));
          g.nodeStyle(nd => { const t = 0.2 + 0.8 * la.norm(H[nd.id]) / mx; return { fill: color.seq(t), light: t < 0.5, ring: nd.id === sel }; });
          g.badges(nd => num(H[nd.id][0], 2) + ', ' + num(H[nd.id][1], 2));
          g.edgeStyle(e => ({ hot: e.s === sel || e.t === sel }));
          const box = q('#gb-mp-m'); box.innerHTML = ''; box.style.display = 'flex'; box.style.flexWrap = 'wrap'; box.style.gap = '10px';
          const part = (title, M, o) => { const d = el('div', {}, box); el('div', { class: 'mono', text: title }, d); const m = el('div', {}, d); matrix(m, M, o); };
          part('A  (row ' + HAM.ids[sel] + ')', A, { rows: HAM.ids, cols: HAM.ids, hot: (i, j) => i === sel && A[i][j] === 1 });
          if (Hp) part('H' + sup(k - 1), Hp, { rows: HAM.ids, cols: ['1', '2'], fmt: x => num(x, 2), heat: true, hot: i => A[sel][i] === 1 || (rule.value !== 'sum' && i === sel) });
          part('H' + sup(k), H, { rows: HAM.ids, cols: ['1', '2'], fmt: x => num(x, 2), heat: true, hot: i => !!Hp && i === sel });
          const u = HAM.ids[sel], nb = N[sel].map(v => HAM.ids[v]);
          let txt;
          if (!Hp) txt = `k = 0: H⁰ = X, every node holds its own features.\nnode ${u}: h${sup(0)} = ${vec(H[sel])}, neighbours N(${u}) = {${nb.join(', ')}}\npress "Next layer"`;
          else {
            const s = [0, 0]; N[sel].forEach(v => { s[0] += Hp[v][0]; s[1] += Hp[v][1]; });
            const terms = nb.map(v => 'h' + sup(k - 1) + '_' + v).join(' + ');
            if (rule.value === 'sum') txt = `h${sup(k)}_${u} = ${terms}\n      = ${vec(s)}`;
            else if (rule.value === 'mean') txt = `h${sup(k)}_${u} = (h${sup(k - 1)}_${u} + ${terms}) / ${nb.length + 1}\n      = (${vec(Hp[sel])} + ${vec(s)}) / ${nb.length + 1} = ${vec(H[sel])}`;
            else {
              const a = la.mul(Ws, Hp[sel]), b = la.mul(Wn, s);
              txt = `message m${sup(k)}_${u} = ${terms} = ${vec(s)}\n` +
                `h${sup(k)}_${u} = ReLU( W_self·h${sup(k - 1)}_${u} + W_neigh·m${sup(k)}_${u} ) = ReLU( ${vec(a)} + ${vec(b)} ) = ${vec(H[sel])}`;
            }
            txt += `\nreceptive field so far: nodes within ${k} hop${k > 1 ? 's' : ''} of ${u}`;
          }
          q('#gb-mp-read').textContent = txt;
          next.disabled = busy || k >= 6;
        }
        function animate(done) {
          if (reduce) { done(); return; }
          const gg = el('g', {}, g.svg); const dots = [];
          g.edges.forEach(e => {
            [[e.s, e.t], [e.t, e.s]].forEach(([s, t]) => {
              const a = g.nodes[s], b = g.nodes[t]; const L = Math.hypot(b.x - a.x, b.y - a.y) || 1; const ux = (b.x - a.x) / L, uy = (b.y - a.y) / L;
              const c = el('circle', { r: t === sel ? 5 : 3.5 }, gg);
              c.style.fill = color.token(t === sel ? '--mark' : '--edge'); c.style.opacity = t === sel ? 1 : .7;
              dots.push({ c, x0: a.x + ux * 17, y0: a.y + uy * 17, x1: b.x - ux * 19, y1: b.y - uy * 19 });
            });
          });
          const t0 = performance.now(), D = 750;
          function fr(now) {
            if (!root.contains(g.svg)) return;
            const p = Math.min(1, (now - t0) / D), e = p < .5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
            dots.forEach(d => { d.c.setAttribute('cx', d.x0 + (d.x1 - d.x0) * e); d.c.setAttribute('cy', d.y0 + (d.y1 - d.y0) * e); });
            if (p < 1) requestAnimationFrame(fr); else { gg.remove(); done(); }
          }
          requestAnimationFrame(fr);
        }
        next.addEventListener('click', () => {
          if (busy) return; busy = true; next.disabled = true;
          animate(() => { hist.push(step(hist[hist.length - 1])); busy = false; draw(); });
        });
        reset.addEventListener('click', () => { if (busy) return; hist = [X0.map(r => r.slice())]; draw(); });
        rule.addEventListener('change', () => { if (busy) return; hist = [X0.map(r => r.slice())]; draw(); });
        draw();
      })();

      // ---------- normalisation comparator ----------
      (function () {
        const n = 12;
        const E = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8], [8, 9], [9, 10], [10, 11], [11, 8]];
        const pos = [[170, 160]];
        for (let i = 0; i < 7; i++) { const a = Math.PI * (0.55 + 0.9 * i / 6); pos.push([170 + 120 * Math.cos(a), 160 - 120 * Math.sin(a)]); }
        pos.push([280, 160], [345, 100], [410, 160], [345, 220]);
        const labels = ['hub', '1', '2', '3', '4', '5', '6', '7', 'a', 'b', 'c', 'd'];
        const At = la.add(la.adj(n, E), la.eye(n)), dt = la.degrees(At);
        const M = {
          sum: At,
          mean: At.map((r, i) => r.map(x => x / dt[i])),
          sym: At.map((r, i) => r.map((x, j) => x / Math.sqrt(dt[i] * dt[j])))
        };
        const R = MLG.rng(3); const xr = Array.from({ length: n }, () => 0.15 + 0.85 * R());
        const agg = q('#gb-norm-agg'), ks = q('#gb-norm-k'), ko = q('#gb-norm-ko'), xs = q('#gb-norm-x');
        const g = graph(q('#gb-norm-g'), { nodes: pos.map((p, i) => ({ id: i, label: labels[i], x: p[0], y: p[1] })), edges: E.map(([s, t]) => ({ s, t })) }, { width: 440, height: 320, r: 15 });
        const names = { sum: 'sum', mean: 'mean', sym: 'symmetric' };
        function series(key, x0) { const out = [x0]; for (let k = 1; k <= 8; k++) out.push(la.mul(M[key], out[k - 1])); return out; }
        function draw() {
          const K = +ks.value; ko.textContent = K;
          const x0 = xs.value === 'ones' ? new Array(n).fill(1) : xr.slice();
          const all = { sum: series('sum', x0), mean: series('mean', x0), sym: series('sym', x0) };
          const v = all[agg.value][K]; const mx = Math.max(...v);
          g.nodeStyle((nd, i) => { const t = v[i] / mx; return { r: 9 + 13 * Math.sqrt(Math.max(0, t)), fill: color.seq(0.25 + 0.75 * t), light: t < 0.45, label: i === 0 ? 'hub' : labels[i] }; });
          g.badges((nd, i) => num(v[i], v[i] >= 100 ? 0 : 2));
          const lg = x => Math.log10(Math.max(x, 1e-6));
          let ymin = Infinity, ymax = -Infinity;
          Object.values(all).forEach(s => s.forEach(r => [r[0], r[1]].forEach(z => { ymin = Math.min(ymin, lg(z)); ymax = Math.max(ymax, lg(z)); })));
          ymin = Math.floor(ymin); ymax = Math.ceil(ymax); if (ymax - ymin < 2) ymax = ymin + 2;
          const keys = ['sum', 'mean', 'sym'], lines = [], pts = [];
          keys.forEach((key, c) => {
            const col = color.cat(c);
            lines.push({ pts: all[key].map((r, k) => [k, lg(r[0])]), color: col, width: key === agg.value ? 3 : 1.6 });
            lines.push({ pts: all[key].map((r, k) => [k, lg(r[1])]), color: col, dash: '4 3', width: key === agg.value ? 2.4 : 1.2 });
            pts.push({ x: K, y: lg(all[key][K][0]), color: col, r: key === agg.value ? 6 : 4, label: key === agg.value ? names[key] : '' });
          });
          const pl = plot(q('#gb-norm-p'), { width: 300, height: 260, x: [0, 8], y: [ymin, ymax], xticks: 8, yticks: Math.min(8, ymax - ymin), xlabel: 'layer k', ylabel: 'log₁₀ value', tickFmt: t => Number.isInteger(t) ? t : '', lines, points: pts });
          const lgd = el('div', { class: 'mono', style: 'display:flex;gap:2px 12px;flex-wrap:wrap;font-size:.74rem;max-width:300px' }, q('#gb-norm-p'));
          keys.forEach((key, c) => { el('span', { text: (key === 'sym' ? 'symmetric' : key) + ': — hub, - - leaf 1', style: 'color:' + color.cat(c) }, lgd); });
          const hub = v[0], leaf = v[1], lo = Math.min(...v);
          q('#gb-norm-read').textContent = `${names[agg.value]} aggregation, k = ${K}\nhub = ${num(hub, 3)}   leaf 1 = ${num(leaf, 3)}   ring node b = ${num(v[9], 3)}\nlargest / smallest value = ${num(mx / lo, 2)}`;
        }
        [agg, xs].forEach(c => c.addEventListener('change', draw)); ks.addEventListener('input', draw); draw();
      })();
    },
    quiz: [
      { q: String.raw`Which of these functions of $(A, X)$ is permutation <em>invariant</em>?`, a: [String.raw`$f(A,X) = X$`, String.raw`$f(A,X) = AX$`, String.raw`$f(A,X) = \mathbf 1^\top AX$`, String.raw`$f(A,X) = $ row 1 of $X$`], correct: 2, why: String.raw`$\mathbf 1^\top (PAP^\top)(PX) = \mathbf 1^\top PAX = (P^\top\mathbf 1)^\top AX = \mathbf 1^\top AX$. $X$ and $AX$ are equivariant (their rows move with $P$), and "row 1 of $X$" changes whenever a different node is put first.` },
      { q: 'On the lecture graph (edges A–B, A–C, A–D, B–C, C–E, C–F, E–F), which nodes can influence $h_D^2$, the embedding of D after two layers?', a: ['Only A', '{A, B, C, D}', '{A, B, C, D, E, F}', '{D, E, F}'], correct: 1, why: 'The receptive field after $K=2$ layers is the 2-hop neighbourhood. D touches only A; A touches B, C, D. E and F are 3 hops from D (D–A–C–E), so they need a third layer.' },
      { q: String.raw`In the matrix form $H^k=\sigma(AH^{k-1}W_{neigh}^\top + H^{k-1}W_{self}^\top)$, what is row $u$ of $AH^{k-1}$?`, a: ['The sum of the layer-$(k-1)$ embeddings of the neighbours of $u$', 'The embedding of $u$ at layer $k-1$', 'The mean of all embeddings in the graph', 'The degree of $u$ times $h_u^{k-1}$'], correct: 0, why: String.raw`$(AH)_{u,j} = \sum_v A_{uv} H_{v,j}$. The 1s in row $u$ of $A$ pick out the neighbours, so row $u$ of $AH^{k-1}$ is $\sum_{v\in N(u)} h_v^{k-1}$, the sum-aggregated message.` },
      { q: 'Your graph has no node features, so you give every node a one-hot vector $e_u$. What is the main consequence?', a: ['The model becomes inductive', 'The GNN is no longer permutation equivariant', 'Sum aggregation becomes equivalent to mean aggregation', 'The model becomes transductive: it cannot embed nodes that were not in the training graph'], correct: 3, why: 'A one-hot input has one dimension per node of the training graph, so the first weight matrix stores one learned vector per node, like a shallow embedding. A new node has no dimension, so there is nothing to feed in.' },
      { q: String.raw`A classmate writes the GCN layer as $H^k=\sigma(D^{-1/2}\tilde A D^{1/2}H^{k-1}W^k)$. What is wrong?`, a: ['Nothing, that is the standard form', 'The self-loops are missing', String.raw`The right factor should be $\tilde D^{-1/2}$; with $+\frac12$ the operator is not symmetric and up-weights high-degree neighbours`, 'GCN uses $D^{-1}$, not square roots'], correct: 2, why: String.raw`The GCN operator is $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$, with entries $1/\sqrt{\deg(u)\deg(v)}$. The version with $D^{1/2}$ on the right (which also appears in the notes) gives $\sqrt{\deg(v)/\deg(u)}$, rewarding big neighbours instead of damping them.` },
      { q: String.raw`Why does replacing $W_{self}$ and $W_{neigh}$ by a single $W$ with self-loops ($\sigma(\tilde AHW)$) reduce expressivity?`, a: ['Because the node can no longer separate its own information from what its neighbours sent: both are multiplied by the same matrix', String.raw`Because $\tilde A$ is not symmetric`, 'Because it removes the non-linearity', 'Because it makes the model transductive'], correct: 0, why: String.raw`With self-loops the node's own vector is just one more element of the summed set, transformed by the same $W$. The basic GNN can, for example, keep its own features and suppress the neighbours'; the self-loop version cannot.` },
      { q: 'Every node starts with feature 1. After one layer of plain sum aggregation (no self-loops, $W = 1$), what is $h_u^1$?', a: ['1 for every node', 'The number of triangles at $u$', 'The degree of $u$', '$1/\\deg(u)$'], correct: 2, why: 'Summing a 1 from each neighbour counts the neighbours. One more layer gives the number of walks of length 2 starting at $u$. With mean aggregation instead, every node would stay at 1 and the structure would be invisible.' },
      { q: 'Which is <em>not</em> one of the three problems of feeding rows of $[A\\,|\\,X]$ to an MLP?', a: ['The number of parameters grows with the number of nodes', 'It only works for graphs of one fixed size', 'Its output depends on the node ordering', 'It cannot use node features'], correct: 3, why: 'It uses the features fine: they are the last columns of the input. The problems are $O(n)$ parameters, a fixed graph size, and the lack of permutation invariance.' }
    ]
  });
})();
