/* Tasks, PyG & NetworkX: lecture 3. Tooling (uv, PyG Data / datasets / masks / HeteroData, NetworkX)
   and the taxonomy of ML tasks on graphs (node, link, community, graph level). */
MLG.page({
  id: 'tasks-tools',
  order: 4,
  part: 'Foundations',
  title: 'Tasks on graphs, and the tools to attack them',
  short: 'Tasks, PyG & NetworkX',
  lectures: 'L3',
  prereqs: ['graphs-repr', 'ml-toolbox'],
  blurb: 'How a graph lives inside PyTorch Geometric and NetworkX, and what “learning on a graph” can mean: predicting node labels, missing links, communities or a property of the whole graph. Plus the two traps that make graph ML different: nodes are not independent, and hidden edges must really be hidden.',
  html: String.raw`
<style>
.fig mjx-container > svg { display: inline; }
.tt-ei td { cursor: pointer; }
.tt-ei td.tt-hot { background: var(--mark); color: #fff; }
.tt-ei td.tt-in { background: var(--ok); color: #fff; }
.tt-ei td.tt-bad { background: var(--bad-soft); color: var(--bad); outline: 2px solid var(--bad); }
.tt-mask { font: .8rem/1.5 var(--f-mono); overflow-wrap: anywhere; }
.tt-mask b { color: var(--mark); }
.tt-dict { font: .8rem/1.55 var(--f-mono); background: var(--sunk); border-radius: 8px; padding: 10px 12px; white-space: pre; overflow-x: auto; margin: 0; }
.tt-dict .k { color: var(--node); } .tt-dict .s { color: var(--ok); } .tt-dict .c { color: var(--muted); } .tt-dict .w { color: var(--mark); font-weight: 700; }
.tt-io { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
.tt-io > div { background: var(--sunk); border-radius: 8px; padding: 8px 10px; font-size: .88rem; }
.tt-io b { display: block; font: 600 .7rem var(--f-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-bottom: 2px; }
.tt-rank td, .tt-rank th { padding: 3px 8px; }
</style>

<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">On a graph you can predict something about a node, a link, a group of nodes or the whole graph. Two things differ from ordinary machine learning: nodes are <strong>not independent</strong>, and what you hide for the test must be <strong>really hidden</strong>. The last part shows how a graph is written in the two libraries of the course, PyTorch Geometric and NetworkX.</p></div>

<h2>What can you ask of a graph?</h2>
<p class="prio none"><b>No label</b> This part and the next section come from the written notes; no priority is suggested.</p>
<p>Models are grouped by the task they solve. Classically there are two families. In <strong>supervised</strong> learning you have labelled pairs $(x_j,y_j)$ and predict $y$ for a new $x$. In <strong>unsupervised</strong> learning you look for patterns without any $y$. On graphs the border is less clear, because a graph has several parts (nodes, links, the whole graph), each can be the subject of a task, and the labels are often <em>partial</em>.</p>
<div class="fig" id="tt-fig-task"><div class="figtitle">One graph, four tasks</div>
  <div class="controls" id="tt-t-btns">
    <button class="btn ghost on" type="button" data-t="node">node classification</button>
    <button class="btn ghost" type="button" data-t="link">link prediction</button>
    <button class="btn ghost" type="button" data-t="comm">community detection</button>
    <button class="btn ghost" type="button" data-t="graph">graph classification</button>
  </div>
  <div class="row"><div class="stage" id="tt-t-g"></div><div class="stage" id="tt-t-side"></div></div>
  <div class="tt-io" id="tt-t-io"></div>
  <p class="cap">Same graph each time; what changes is what you are given, what you must predict and what is hidden. In community mode click a node to count its community’s internal and boundary links.</p>
</div>
<ul>
<li><strong>Node classification</strong>: the class of a node. Examples: the function of a protein, the topic of a document, whether an account is a bot.</li>
<li><strong>Link prediction</strong>: which links are missing. Examples: recommender systems, side effects of drugs, new facts in a knowledge graph.</li>
<li><strong>Community detection</strong>: the graph version of clustering. You have no labels, only $G=(V,E)$, and look for groups whose nodes link more inside the group than outside. In the notes’ figure the yellow community has <strong>9</strong> internal links against <strong>3</strong> to the outside.</li>
<li><strong>Graph-level tasks</strong>: classification, regression or clustering of <em>whole graphs</em>. Is this molecule toxic? How soluble is it? Is this program malicious, given its syntax and data-flow graph?</li>
</ul>
<p>Graph-level tasks are the closest to standard supervised learning: each example is a whole graph, and one molecule tells you nothing about the next one. The data set is $D=\{(G_i,y_i)\}_{i=1}^{g}$. To cluster graphs you need a similarity between two graphs. Graph kernels are the classical choice: they are in the course syllabus, but the lecture notes do not develop them.</p>

<h2>Why nodes are not ordinary examples</h2>
<p><strong>The usual assumption.</strong> Standard supervised learning assumes that the examples are <strong>independent and identically distributed</strong> (i.i.d.). Think of rolling the same die many times:</p>
<ul>
<li><strong>independent</strong>: one result tells you nothing about the next;</li>
<li><strong>identically distributed</strong>: it is always the same die.</li>
</ul>
<p>For data, call $P_{XY}(x,y)$ the probability of drawing an example with features $x$ and label $y$. If the examples are i.i.d., the probability of the whole data set is just the product, one factor per example:</p>
<div class="formula">$$P\big((x_1,y_1),\dots,(x_n,y_n)\big)=\prod_{u=1}^{n}P_{XY}(x_u,y_u)$$</div>
<p>A product means that no factor looks at another one. So a model can treat each example alone, as the classifiers of the <a href="#node-features">next page</a> do.</p>
<p><strong>On a graph this is false.</strong> If a paper is about biology, the papers it cites are probably about biology too. So the label $y_u$ depends on the features $x_u$ <em>and</em> on the features and labels of the neighbours of $u$. The product no longer holds. Instead we model $P(Y\mid X,G)$: the probability of <em>all</em> the labels together, given all the features and the graph. The graph $G$ enters through the matrix $A$. The dependence is useful: <span class="hl">we leverage it</span> to predict better.</p>
<p>“Identically distributed” fails too. Nodes have different roles in the structure, and labels can depend on the role. In multilayer networks each layer can have its own distribution, $P^\alpha_{XY}\ne P^\beta_{XY}$.</p>
<p><strong>Two kinds of dependence</strong> can help you:</p>
<div class="tbl"><table>
<tr><th></th><th>Homophily</th><th>Structural equivalence</th></tr>
<tr><td>Idea</td><td>neighbours tend to share attributes</td><td>nodes with a similar local structure behave alike, even when far apart</td></tr>
<tr><td>Example</td><td>linked papers share a research area; nearby sensors read similar values</td><td>two hubs, or two bridges, in different communities</td></tr>
<tr><td>Used by</td><td>label propagation, most GNNs</td><td>structural features, role-based embeddings</td></tr>
</table></div>
<p>The opposite of homophily is <strong>heterophily</strong>: neighbours tend to be different. A simple measure is <strong>edge homophily</strong>, the fraction of links that join two nodes of the same class. In Cora it is about 0.8: 8 links out of 10 stay inside a research area.</p>
<div class="fig" id="tt-fig-homo"><div class="figtitle">Homophily vs structural equivalence</div>
  <div class="controls">
    <label>labels are <select id="tt-h-lab"><option value="comm">communities (homophilous)</option><option value="role">roles: hub / bridge / leaf</option></select></label>
    <button class="btn ghost" type="button" id="tt-h-all">hide 4 random</button>
  </div>
  <div class="stage" id="tt-h-g"></div>
  <div class="readout" id="tt-h-read"></div>
  <p class="cap">Click nodes to hide or reveal their label. Hidden nodes get two predictions (badges): <b>N</b> = majority label of labelled neighbours, <b>S</b> = label of the labelled node with the most similar (degree, clustering coefficient). Switch the labelling and see which predictor wins.</p>
</div>
<details class="think"><summary><span>With such a high homophily, what would you expect from a model that ignores the edges and only uses each paper’s words?</span></summary><div>
<p>It can still work, because words are informative, but it throws away the strongest signal. On Cora a plain <strong>MLP</strong> (a basic neural network that reads one node at a time, see the <a href="#ml-toolbox">ML toolbox</a>) reaches roughly 55–60% test accuracy. A 2-layer <strong>GCN</strong> (a <a href="#gnn-basics">graph neural network</a> that averages the neighbours’ features) gets about 81%. The gap is homophily being exploited.</p>
</div></details>

<h2>Node classification: hide the labels</h2>
<p class="prio core"><b>Core</b> Masks, and why a single split is not enough. The options of <code>RandomNodeSplit</code> are a detail (L3).</p>
<p><strong>The task.</strong> You have a graph $G=(V,E)$, possibly a feature vector $x_u\in\mathbb{R}^{d_n}$ for every node, and labels only for some nodes, $V_{train}\subset V$. Learn $f:V\to S$, where $S$ is a set of classes $\mathcal{C}$ (classification) or $\mathbb{R}$ (regression). $G$ may even be disconnected, with $f$ applied to another component.</p>
<p><strong>Why hide labels?</strong> To know if a model is good, you must ask it questions whose answers it has not seen, as in an exam. If all the labels are known, you hide some of them yourself. This is <strong>masking</strong>.</p>
<p>A <strong>mask</strong> is a yes/no list with one entry per node. There are three masks, one for each role a node can have:</p>
<div class="tbl"><table>
<tr><th>Mask</th><th>What its labels are used for</th><th>In exam terms</th></tr>
<tr><td><code>train_mask</code></td><td>the model learns from them</td><td>exercises with solutions</td></tr>
<tr><td><code>val_mask</code> (validation)</td><td>you choose the settings of the model (its <strong>hyperparameters</strong>, such as the number of layers) and decide when to stop training</td><td>a mock exam</td></tr>
<tr><td><code>test_mask</code></td><td>you measure the final result, once</td><td>the real exam</td></tr>
</table></div>
<p><strong>Example with 5 nodes.</strong> Take <code>train_mask = [1, 0, 1, 0, 0]</code>. The model computes a prediction for all 5 nodes, because they are all in the graph. But <code>out[train_mask]</code> keeps only the rows 0 and 2, and only there the prediction is compared with the true label. The <strong>loss</strong>, the number that says how wrong the model is and that training makes small, is computed on these two nodes only. The labels of nodes 1, 3 and 4 never enter the loss.</p>
<p>The three sets are the usual ones of the <a href="#ml-toolbox">ML toolbox</a>. What is new on a graph is what the model can <em>see</em> during training:</p>
<div class="tbl"><table>
<tr><th>Setting</th><th>During training</th><th>You predict for</th></tr>
<tr><td><strong>Transductive</strong> (this one)</td><td>the test nodes are <em>in the graph</em>: their features and edges are visible, only their labels are hidden</td><td>nodes you have already seen</td></tr>
<tr><td><strong>Inductive</strong></td><td>the test nodes, or test graphs, are absent</td><td>new nodes or new graphs</td></tr>
</table></div>
<div class="fig" id="tt-fig-split"><div class="figtitle"><code>RandomNodeSplit</code> on a small labelled graph</div>
  <div class="controls">
    <label>split <select id="tt-s-mode"><option value="train_rest">train_rest</option><option value="test_rest">test_rest</option><option value="random" selected>random</option></select></label>
    <button class="btn ghost" type="button" id="tt-s-seed">resample</button>
  </div>
  <div class="controls">
    <label>num_train_per_class <input type="range" id="tt-s-tr" min="1" max="6" step="1" value="2"><output id="tt-s-tro">2</output></label>
    <label>num_val <input type="range" id="tt-s-va" min="0" max="10" step="1" value="4"><output id="tt-s-vao">4</output></label>
    <label>num_test <input type="range" id="tt-s-te" min="0" max="14" step="1" value="10"><output id="tt-s-teo">10</output></label>
  </div>
  <div class="stage" id="tt-s-g"></div>
  <div class="readout tt-mask" id="tt-s-read"></div>
  <p class="cap">24 nodes, 3 classes. Filled = training node (label visible), ringed white = validation, grey “?” = test, faded = in no split. Sliders that a mode ignores are greyed: <code>train_rest</code> gives every leftover node to training, <code>test_rest</code> gives it to testing. The last readout line is a sneak peek: just voting with labelled neighbours already classifies many test nodes.</p>
</div>

<h3>The example: Cora</h3>
<p>In Cora a node is a paper, a link is a citation, and the class is the research area. There are 2708 nodes and 7 classes. The features are <strong>bag-of-words</strong> vectors: fix a list of 1433 words, and write 1 if the word is present in the paper and 0 if it is absent. The order of the words in the text is lost. In the public split, the training set has $7\times20=140$ nodes, validation 500 and test 1000. That makes 1640, so many nodes are in <strong>no</strong> mask.</p>
<p><strong>One split is not enough.</strong> The public split makes papers comparable, but a result may depend on it: perhaps the test nodes were easy, or the 140 training nodes were well placed in the graph. Suppose that the same model gets 0.80, 0.74, 0.79, 0.71, 0.76 on five random splits. If you had tried only the first, you would report 0.80. The honest answer is the average, 0.76, with a spread of about 0.03. A rival model with 0.77 on one split is then not clearly better.</p>
<p><span class="hl">Advice for a project: repeat on several random splits</span> if you have time, even just 3 or 5.</p>
<details class="think"><summary><span>Making new splits with <code>RandomNodeSplit</code>, and a trap</span></summary><div>
<p><code>RandomNodeSplit</code> adds masks to a data set, or replaces them. The parameter <code>split</code> says who gets the leftover nodes:</p>
<ul>
<li><code>'train_rest'</code>: you fix validation and test, and all the other nodes go to training.</li>
<li><code>'test_rest'</code>: you fix training (per class) and validation, and the rest goes to test. On Cora with 20 per class and 500 for validation: $2708-140-500=2068$ test nodes.</li>
<li><code>'random'</code>: you fix all three, and some nodes may be in no mask.</li>
</ul>
<p>The other parameters are <code>num_splits</code>, <code>num_train_per_class</code>, <code>num_val</code>, <code>num_test</code> and <code>key</code> (the label field).</p>
<p><strong>The trap.</strong> It is easy to read <code>num_splits=3</code> as train, validation and test. In PyG it is the number of <em>different random splits</em>: each mask becomes a matrix with one column per split. The three masks always exist.</p>
</div></details>

<h2>Link prediction: hide the edges</h2>
<p class="prio core"><b>Core</b> It returns in L13, where the split of the edges is a main topic. See <a href="#gnn-practice">GNNs in practice</a>.</p>
<p><strong>The task.</strong> You know the nodes $V$ and only a part of the edges, $E_{train}\subset E$. Find the missing ones, $e\in E\setminus E_{train}$. It is the most popular task in graph ML, and it is also called graph completion, relational inference or relation prediction. </p>
<p><strong>In practice, it is a ranking.</strong> You give each candidate pair a score, and true links should score higher than non-links. The simplest score is the number of common neighbours: a pair with 4 friends in common is a better candidate than a pair with none. To test the scores you need two kinds of pairs. The <strong>positives</strong> are the real links you have hidden. The <strong>negatives</strong> are pairs with no link. A common measure is the <strong>AUC</strong>: the probability that a random positive gets a higher score than a random negative. It is 1 for a perfect ranking and 0.5 for guessing.</p>
<p>How do you build $E_{train}$? It depends on whether the links have a time:</p>
<ul>
<li><strong>Static network.</strong> Remove some links at random, then try to recover them.</li>
<li><strong>Temporal network.</strong> Train on a slice $G[t_0,t_0']$. Predict the links that are absent from it and appear in a later slice $G[t_1,t_1']$, with $t_1'>t_1\ge t_0'>t_0$. The test starts only when the training window has ended. With an overlap, the links to predict could already be in the training slice. It is also the real use case: forecast tomorrow’s links from today’s graph.</li>
</ul>
<div class="fig" id="tt-fig-lp"><div class="figtitle">Mask edges, sample non-edges, score, rank</div>
  <div class="controls">
    <button class="btn ghost on" type="button" id="tt-l-notes">notes’ mask ($e_1..e_4$, $e_5$)</button>
    <button class="btn ghost" type="button" id="tt-l-rand">random mask</button>
    <label>masked edges <input type="range" id="tt-l-k" min="1" max="5" step="1" value="3"><output id="tt-l-ko">3</output></label>
    <label>score <select id="tt-l-score"><option value="cn">common neighbours</option><option value="jac">Jaccard</option></select></label>
    <label><input type="checkbox" id="tt-l-leak"> compute scores on the full graph (leak!)</label>
  </div>
  <div class="row"><div class="stage" id="tt-l-g"></div><div class="stage" id="tt-l-t"></div></div>
  <div class="readout" id="tt-l-read"></div>
  <p class="cap">Solid: $E_{train}$. Dashed peach: masked true links (positives). Dotted grey: sampled non-links (negatives). The goal from the notes: score($e_1$) … score($e_4$) ≫ score($e_5$). Common neighbours is one of the heuristics on the <a href="#link-heuristics">link-prediction page</a>; AUC is from the <a href="#ml-toolbox">ML toolbox</a>.</p>
</div>
<div class="warn box"><div class="lbl">Watch out: leakage</div><p><strong>Leakage</strong> means that the answers of the test reach the model by accident. The result looks excellent and is worthless.</p><p>An extreme example: you score a pair by its distance in the graph, and you forget to remove the hidden edges. Every hidden link is at distance 1, and every non-link is at distance 2 or more. You get a perfect AUC, and you have predicted nothing. The same happens in a milder form if the hidden edges are still there when you count common neighbours or train a GNN.</p><p>So compute scores, features and embeddings (learned vectors for the nodes) on $E_{train}$ only. Turn on “leak” in the figure and the AUC jumps.</p></div>
<p>The notes’ mask shows a second problem. Removing $n_1n_5$, $n_1n_4$ and $n_5n_8$ isolates $n_1$ and $n_8$, and a method based on neighbours cannot score anything for an isolated node.</p>
<p><strong>The type of graph matters.</strong> It tells you which assumptions to build into the model. These assumptions are called its <strong>inductive bias</strong>: what the model tends to believe before it sees the data. Counting common neighbours, for example, assumes that friends of friends become friends. In social networks, simple rules from social theory work well: homophily, and triadic closure (friends of friends become friends). Biological knowledge graphs need more complex reasoning.</p>

<h2>PyTorch Geometric: a graph as matrices</h2>
<p class="prio core"><b>Core</b> <code>x</code>, <code>edge_index</code>, <code>y</code>, integer ids, and both directions for undirected graphs (L3).</p>
<p><strong>PyG</strong> is built on PyTorch, for deep learning on graphs and other irregular structures. It has tools to load a large graph in small pieces (<strong>mini-batches</strong>) and supports several GPUs. A graph with one type of node is a <code>Data</code> object, <code>g = Data(x=x, edge_index=edge_index, y=y)</code>. Its usual fields are:</p>
<div class="tbl"><table>
<tr><th>Field</th><th>Shape</th><th>Meaning</th></tr>
<tr><td><code>x</code></td><td><code>[n, d_n]</code></td><td>node feature matrix (the $U$ of lecture 1)</td></tr>
<tr><td><code>edge_index</code></td><td><code>[2, ℓ]</code>, <code>torch.long</code></td><td>adjacency in COO: row 0 = sources, row 1 = targets</td></tr>
<tr><td><code>edge_attr</code></td><td><code>[ℓ, d_e]</code></td><td>edge feature matrix, row $k$ ↔ column $k$ of <code>edge_index</code></td></tr>
<tr><td><code>y</code></td><td><code>[n]</code> or <code>[n, …]</code></td><td>target(s), e.g. node labels; <code>y[3]</code> is the label of node 3</td></tr>
<tr><td><code>pos</code></td><td><code>[n, 2]</code></td><td>node coordinates, if the graph lives in space</td></tr>
</table></div>
<p>For node classification you need at least <code>x</code>, <code>edge_index</code> and <code>y</code>. The names are conventions, and you can attach other fields, such as the masks. Three rules to remember:</p>
<ol>
<li><strong>Ids are integers from $0$ to $n-1$.</strong> The id is the row number in <code>x</code> and <code>y</code>, so names such as “A” cannot go in <code>edge_index</code>. Map names to ids first, and check with <code>g.validate(raise_on_error=True)</code>.</li>
<li><strong>Undirected means both directions.</strong> The edge A–B is stored as two columns, A→B and B→A. This is why Cora has 5278 undirected links but <code>g.num_edges</code> returns 10556.</li>
<li><strong>No features? Give every node the constant 1.</strong> Most GNNs work by spreading feature values along the links, and with no features there is nothing to spread. With the constant 1 there is: if every node sums what its neighbours send, after one round it holds its degree. (For better options see <a href="#gnn-basics">Message passing</a>.)</li>
</ol>
<div class="fig" id="tt-fig-ei"><div class="figtitle">The <code>edge_index</code> of the notes’ 9-node digraph</div>
  <div class="controls">
    <label><input type="checkbox" id="tt-e-und"> <code>to_undirected()</code></label>
    <label><input type="checkbox" id="tt-e-names"> use node names</label>
    <label><input type="checkbox" id="tt-e-bad"> add arc I → J (no row 9 in <code>x</code>)</label>
  </div>
  <div class="stage" id="tt-e-g"></div>
  <div class="stage" id="tt-e-t"></div>
  <div class="readout" id="tt-e-read"></div>
  <p class="cap">Click an arc to find its column, or a node to see every column where it is a source (peach) or target (green). Turn on <code>to_undirected()</code>: one-way arcs get their reverse, reciprocal pairs (B↔C, D↔F, G↔H, H↔I) are already there. The other two switches show the two classic errors.</p>
</div>
<details class="think"><summary><span>The code for this graph</span></summary><div>
<pre><code>import torch
from torch_geometric.data import Data

names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']      # node i is called names[i]
edge_index = torch.tensor([[0, 0, 1, 2, 2, 2, 3, 5, 4, 7, 6, 6, 7, 7, 8],
                           [1, 3, 2, 1, 4, 3, 5, 3, 7, 2, 2, 7, 6, 8, 7]], dtype=torch.long)
x = torch.randn(9, 2)                                      # one feature row per node
y = torch.tensor([0, 0, 1, 1, 1, 0, 2, 2, 2])              # one label per node
g = Data(x=x, edge_index=edge_index, y=y)
g.validate(raise_on_error=True)
print(g)              # Data(x=[9, 2], edge_index=[2, 15], y=[9])
print(g.y[3])         # label of node D</code></pre>
</div></details>
<details class="think"><summary><span>The code for Cora: data set, shapes, masks</span></summary><div>
<p>Benchmarks come as <strong>dataset objects</strong>, which are not graphs. A <code>Dataset</code> is a collection of independent graphs loaded on demand; an <code>InMemoryDataset</code> loads all of them into RAM at once. The <strong>Planetoid</strong> collection holds three citation graphs for semi-supervised node classification (Cora, CiteSeer, PubMed). Each is a dataset with a single graph, so you take element 0:</p>
<pre><code>from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import RandomNodeSplit

dataset = Planetoid(root='data/planetoid', name='Cora')
g = dataset[0]                           # the one graph, a Data object
g.num_nodes, g.num_edges                 # 2708 (order), 10556 (size: 5278 undirected edges x 2)
g.x.shape, g.num_node_features           # torch.Size([2708, 1433]), 1433 (bag-of-words)
g.edge_index.shape, g.y.shape            # torch.Size([2, 10556]), torch.Size([2708])
dataset.num_classes, g.y.unique()        # 7, tensor([0, 1, 2, 3, 4, 5, 6])
g.train_mask.dtype                       # torch.bool
g.train_mask.sum().item()                # 140 (20 per class); val 500, test 1000
g.x[g.train_mask].shape                  # torch.Size([140, 1433]): boolean selection

g = RandomNodeSplit(split='train_rest', num_val=500, num_test=1000)(g)   # new masks</code></pre>
</div></details>
<details class="think"><summary><span>Setup: the environment with uv</span></summary><div>
<p>The course’s projects use <strong>uv</strong>, a Python package and project manager written in Rust, 10–100× faster than pip, with a universal lockfile. The released project contains <code>pyproject.toml</code> and <code>uv.lock</code>, so one command rebuilds the exact environment:</p>
<pre><code>curl -LsSf https://astral.sh/uv/install.sh | sh     # macOS / Linux (Windows: PowerShell installer on the uv site)
cd mlg-project                                      # folder with pyproject.toml + uv.lock
uv sync                                             # create .venv with the locked torch, torch_geometric, networkx
uv run jupyter lab                                  # opens Jupyter Lab in the browser
uv add torch_cluster torch_scatter torch_sparse     # optional extras, if a model needs them</code></pre>
</div></details>

<h3>HeteroData: several types of nodes and links</h3>
<p class="prio know"><b>Know the idea</b> Harder than the homogeneous case. Remember the triples and that ids restart from 0 for each node type (L3).</p>
<p>Multilayer and heterogeneous networks (<a href="#beyond-simple">previous page</a>) use a <code>HeteroData</code> object. Think of a big dictionary with two kinds of keys:</p>
<ul>
<li><strong>Node types</strong>, such as <code>'paper'</code> and <code>'author'</code>. Each has its own feature matrix in $\mathbb{R}^{|V_\alpha|\times d_\alpha}$, with its own dimension $d_\alpha$. <strong>Ids restart from 0 for each type</strong>, so paper 2 and author 2 are different nodes.</li>
<li><strong>Relation types</strong>, triples such as <code>('author', 'writes', 'paper')</code>: source type, relation, target type. Each has its own <code>edge_index</code>, with source ids in $[0,n_\alpha-1]$ and target ids in $[0,n_\beta-1]$. It is roughly the block $B_{\alpha,\beta}$ of the previous page.</li>
</ul>
<p>Masks are attached to a node type or a relation type. An undirected relation again needs both directions.</p>
<details class="think"><summary><span>The code for papers and authors</span></summary><div>
<pre><code>from torch_geometric.data import HeteroData
g = HeteroData()
g['paper'].x  = torch.randn(4, 16)          # 4 papers, 16 features
g['author'].x = torch.randn(3, 8)           # 3 authors, 8 features: each type has its own d
g['author', 'writes', 'paper'].edge_index = torch.tensor([[0, 1, 2, 2],     # author ids in [0, 2]
                                                          [0, 0, 1, 3]])    # paper ids in [0, 3]
g['paper', 'cites', 'paper'].edge_index = torch.tensor([[1, 2], [0, 0]])
g.node_types        # ['paper', 'author']
g.edge_types        # [('author', 'writes', 'paper'), ('paper', 'cites', 'paper')]
g.metadata()        # (node_types, edge_types);   also g.x_dict, g.edge_index_dict</code></pre>
</div></details>

<h2>NetworkX: a graph as dictionaries</h2>
<p class="prio none"><b>No label</b> This part comes from the written notes; no priority is suggested.</p>
<p><strong>NetworkX</strong> is the most used Python library for graph <em>analysis</em>. It uses more memory than PyG but is more flexible: any hashable object can be a node, any Python object an attribute. Inside, a graph is a <strong>dictionary of dictionaries of dictionaries</strong>:</p>
<ul>
<li><code>G.nodes</code>: node → its attributes. Features and labels live <em>with</em> the node, not in a separate matrix.</li>
<li><code>G.adj</code>, or <code>G[u]</code>: node → neighbour → attributes of the edge. An undirected graph is stored with both directions.</li>
<li><code>G.graph</code>: information about the whole graph.</li>
</ul>
<p>There are four classes. <code>Graph</code> is undirected. <code>DiGraph</code> is directed, and has <code>G.succ</code> (the same as <code>G.adj</code>) and <code>G.pred</code>, for out- and in-neighbours. <code>MultiGraph</code> and <code>MultiDiGraph</code> allow parallel edges, with one more level: neighbour → <strong>edge key</strong> → attributes.</p>
<div class="fig" id="tt-fig-nx"><div class="figtitle">Same four interactions, four NetworkX classes</div>
  <div class="controls" id="tt-n-btns">
    <button class="btn ghost on" type="button" data-c="Graph">Graph</button>
    <button class="btn ghost" type="button" data-c="DiGraph">DiGraph</button>
    <button class="btn ghost" type="button" data-c="MultiGraph">MultiGraph</button>
    <button class="btn ghost" type="button" data-c="MultiDiGraph">MultiDiGraph</button>
  </div>
  <div class="row"><pre class="tt-dict" id="tt-n-code" style="flex:1 1 300px"></pre><pre class="tt-dict" id="tt-n-adj" style="flex:1 1 300px"></pre></div>
  <div class="readout" id="tt-n-read"></div>
  <p class="cap">The input: A follows B (w=1), B follows A (w=2), A mentions B (w=5), B follows C (w=1). Watch what survives. In a simple <code>Graph</code>, adding an edge that already exists <em>updates</em> its attributes, so two of the four facts silently disappear. Multigraphs keep them apart by key, here the relation type (<code>add_edge(s, t, key=rel)</code>, read back with <code>edges(data=True, keys=True)</code>).</p>
</div>
<details class="think"><summary><span>The code, and how to go from NetworkX to PyG</span></summary><div>
<pre><code>import networkx as nx, numpy as np, torch
from torch_geometric.utils import from_networkx

G = nx.Graph()
G.add_node('A', x=[1.0, 0.0], y=0)               # attributes live with the node
G.add_node('B', x=[0.5, 1.0], y=1)
G.add_edge('A', 'B', w=4.75)
G.edges(data=True)        # EdgeDataView([('A', 'B', {'w': 4.75})])
G['A']                    # AtlasView({'B': {'w': 4.75}}): neighbours of A with edge data

X = torch.tensor(np.stack([G.nodes[v]['x'] for v in G]), dtype=torch.float)   # feature matrix
A = nx.to_scipy_sparse_array(G, nodelist=list(G), format='csr')              # sparse adjacency
data = from_networkx(G, group_node_attrs=['x'], group_edge_attrs=['w'])       # Graph/DiGraph → Data
# names become ids 0..n-1, the undirected edge becomes two columns of edge_index</code></pre>
<p><code>from_networkx</code> handles <code>Graph</code> and <code>DiGraph</code>. For a <code>Multi(Di)Graph</code> with relation types, the course repository has a conversion script, <code>networkx_to_heterodata()</code>, that builds a <code>HeteroData</code> with one <code>edge_index</code> per relation.</p>
</div></details>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“On a graph I can predict node labels, missing links, communities, or a property of the whole graph. Nodes are not i.i.d.: a label depends on the neighbours (homophily) or on the role of the node in the structure, and the model uses this. In node classification I hide labels with masks. In the transductive setting the test nodes stay in the graph, and only their labels are hidden. One split can be lucky, so I repeat on several. In link prediction I hide edges, and every score must be computed without them, otherwise there is leakage. In PyG a graph is a feature matrix <code>x</code>, an <code>edge_index</code> with integer ids, and the labels <code>y</code>. An undirected edge appears in both directions.”</p></div>

<h2>Papers from the exam list</h2>
<p>Whatever paper you pick, your project will start with the code on this page: load a dataset, build masks or edge splits, train, evaluate. The Planetoid graphs (Cora, CiteSeer, PubMed) are the default benchmarks for node classification, and most node-level papers on the list can be run on them even when the original used other data.</p>
<div class="paper"><b>The Link-Prediction Problem for Social Networks</b><span class="who">Liben-Nowell, Kleinberg, 2003/2007</span><div class="tags"><span class="chip">link prediction</span></div>
<p class="note">Defines link prediction with exactly the temporal split above: train on co-authorship networks from one period, predict new collaborations in a later one, and compare proximity scores (common neighbours, Jaccard, Adamic–Adar, Katz…) against random guessing. A project re-implements the scores in NetworkX and evaluates them on arXiv co-authorship data. Details on the <a href="#link-heuristics">link-prediction heuristics</a> page.</p></div>
<div class="paper"><b>Graph Attention Networks</b><span class="who">Veličković et al., 2018</span><div class="tags"><span class="chip">node classification</span></div>
<p class="note">A GNN that learns how much each neighbour matters. Its transductive experiments use the Planetoid splits of Cora, CiteSeer and PubMed with the standard masks shown here; the inductive one uses PPI (several graphs, graph-level split). PyG ships the layer as <code>GATConv</code>.</p></div>
<div class="paper"><b>Learning from Labeled and Unlabeled Data with Label Propagation</b><span class="who">Zhu, Ghahramani, 2002</span><div class="tags"><span class="chip">semi-supervised</span></div>
<p class="note">The cleanest use of homophily: spread the training labels along the edges until they settle. A project implements it in a few lines of NumPy/PyTorch and compares it with a feature-only baseline on Cora using <code>train_mask</code> / <code>test_mask</code>. See <a href="#label-prop">Label propagation</a>.</p></div>
`,
  init(root) {
    const { el, color, la } = MLG;
    const $ = (s) => root.querySelector(s);
    const tok = color.token;
    const addHits = (api, onHit) => Array.from(api.svg.querySelectorAll('path.g-edge')).forEach((p, i) => {
      const hit = el('path', { d: p.getAttribute('d') }); hit.style.stroke = 'transparent'; hit.style.strokeWidth = 13; hit.style.fill = 'none'; hit.style.cursor = 'pointer';
      hit.addEventListener('click', () => onHit(i)); p.parentNode.appendChild(hit);
    });

    // ---------- edge_index builder ----------
    (function () {
      const names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'];
      const pos = [[45, 55], [150, 35], [255, 105], [125, 150], [360, 45], [45, 225], [265, 230], [385, 160], [470, 235]];
      const base = [[0, 1], [0, 3], [1, 2], [2, 1], [2, 4], [2, 3], [3, 5], [5, 3], [4, 7], [7, 2], [6, 2], [6, 7], [7, 6], [7, 8], [8, 7]];
      const y = [0, 0, 1, 1, 1, 0, 2, 2, 2];
      const und = $('#tt-e-und'), nm = $('#tt-e-names'), bad = $('#tt-e-bad');
      let sel = null;
      function arcs() {
        let E = base.slice();
        if (bad.checked) E = E.concat([[8, 9]]);
        if (und.checked) { const s = new Set(E.map(e => e.join('-'))); E.slice().forEach(([a, b]) => { if (!s.has(b + '-' + a)) { E.push([b, a]); s.add(b + '-' + a); } }); E.sort((p, q) => p[0] - q[0] || p[1] - q[1]); }
        return E;
      }
      function draw() {
        const E = arcs(), n = bad.checked ? 10 : 9;
        const nodes = names.map((id, i) => ({ id: i, label: id, x: pos[i][0], y: pos[i][1] }));
        if (bad.checked) nodes.push({ id: 9, label: 'J', x: 470, y: 60 });
        const box = $('#tt-e-g'); box.innerHTML = '';
        const g = MLG.graph(box, { nodes, edges: E.map(([s, t]) => ({ s, t })), directed: true }, { width: 510, height: 270, r: 16, drag: false });
        addHits(g, (i) => { const k = E[i].join('-'); sel = sel === 'e' + k ? null : 'e' + k; draw(); });
        g.onClick(id => { sel = sel === 'n' + id ? null : 'n' + id; draw(); });
        const isE = (s, t) => sel === 'e' + s + '-' + t;
        const nsel = sel && sel[0] === 'n' ? +sel.slice(1) : null;
        g.edgeStyle(e => isE(e.s, e.t) || e.s === nsel ? { hot: true } : e.t === nsel ? { color: tok('--ok'), width: 3 } : sel ? { dim: true } : {});
        g.nodeStyle(nd => ({ ring: nd.id === nsel, fill: nd.id === 9 ? tok('--bad') : '' }));
        const lab = (i) => nm.checked ? (i < 9 ? `'${names[i]}'` : `'J'`) : i;
        let h = '<table class="mat tt-ei"><tr><th>col</th>' + E.map((_, k) => `<th>${k}</th>`).join('') + '</tr>';
        [0, 1].forEach(r => {
          h += `<tr><th>${r === 0 ? 'src' : 'dst'}</th>` + E.map(e => {
            const v = e[r]; let c = '';
            if (v >= 9 || nm.checked) c = 'tt-bad';
            if (isE(e[0], e[1]) || (nsel != null && e[0] === nsel && r === 0)) c = 'tt-hot';
            if (nsel != null && e[1] === nsel && r === 1) c = 'tt-in';
            return `<td class="${c}" data-k="${e.join('-')}">${lab(v)}</td>`;
          }).join('') + '</tr>';
        });
        $('#tt-e-t').innerHTML = h + '</table>';
        root.querySelectorAll('#tt-e-t td').forEach(td => td.addEventListener('click', () => { sel = 'e' + td.dataset.k; draw(); }));
        let txt;
        if (nm.checked) txt = `torch.tensor([['A', 'B', ...], ...])  → TypeError: tensors hold numbers, not strings.\nMap names to ids first: {${names.map((s, i) => s + ':' + i).join(', ')}}`;
        else if (bad.checked) txt = `Data(x=[9, 2], edge_index=[2, ${E.length}], y=[9])\ng.validate(raise_on_error=True)  → fails: edge_index contains index 9, but x has only 9 rows (valid ids 0..8).\nx[9] does not exist, so message passing would read out of bounds.`;
        else txt = `Data(x=[9, 2], edge_index=[2, ${E.length}], y=[9])     g.validate() → OK, all ids in [0, 8]` + (und.checked ? `\nto_undirected(): 15 arcs + ${E.length - 15} reverses = ${E.length} columns (sorted, no duplicates)` : '');
        if (nsel != null && nsel < 9) {
          const out = E.filter(e => e[0] === nsel).map(e => names[e[1]]), inn = E.filter(e => e[1] === nsel).map(e => names[e[0]]);
          txt += `\n\nnode ${names[nsel]} = id ${nsel}:  x[${nsel}] is its feature row, y[${nsel}] = ${y[nsel]}\n  source in columns (edge_index[0] == ${nsel}) → targets {${out.join(', ')}}\n  target in columns (edge_index[1] == ${nsel}) → sources {${inn.join(', ')}}`;
        } else if (sel && sel[0] === 'e') {
          const [s, t] = sel.slice(1).split('-').map(Number), k = E.findIndex(e => e[0] === s && e[1] === t);
          txt += `\n\narc ${names[s] || 'J'} → ${names[t] || 'J'} is column ${k}: edge_index[:, ${k}] = [${s}, ${t}]`;
        }
        $('#tt-e-read').textContent = txt;
      }
      [und, nm, bad].forEach(c => c.addEventListener('change', () => { sel = null; draw(); }));
      draw();
    })();

    // ---------- RandomNodeSplit ----------
    (function () {
      const G = MLG.samples.sbm({ sizes: [8, 8, 8], pin: 0.5, pout: 0.03, seed: 9 });
      G.nodes.forEach(nd => { nd.label = String(nd.id); });
      const n = G.nodes.length, Cn = 3, ys = G.block;
      const mode = $('#tt-s-mode'), tr = $('#tt-s-tr'), va = $('#tt-s-va'), te = $('#tt-s-te');
      let seed = 1;
      const nbrs = Array.from({ length: n }, () => []); G.edges.forEach(e => { nbrs[e.s].push(e.t); nbrs[e.t].push(e.s); });
      function split() {
        const R = MLG.rng(seed * 97 + 3), perm = (arr) => { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = R.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
        const m = mode.value, role = new Array(n).fill('none');
        if (m === 'train_rest') {
          const p = perm([...Array(n).keys()]); const nv = +va.value, nt = Math.min(+te.value, n - nv);
          p.forEach((v, i) => { role[v] = i < nv ? 'val' : i < nv + nt ? 'test' : 'train'; });
        } else {
          for (let c = 0; c < Cn; c++) perm([...Array(n).keys()].filter(v => ys[v] === c)).slice(0, +tr.value).forEach(v => { role[v] = 'train'; });
          const rest = perm([...Array(n).keys()].filter(v => role[v] === 'none'));
          const nv = Math.min(+va.value, rest.length);
          rest.forEach((v, i) => { if (i < nv) role[v] = 'val'; else if (m === 'test_rest' || i < nv + +te.value) role[v] = 'test'; });
        }
        return role;
      }
      function draw() {
        $('#tt-s-tro').textContent = tr.value; $('#tt-s-vao').textContent = va.value; $('#tt-s-teo').textContent = te.value;
        const m = mode.value;
        tr.disabled = m === 'train_rest'; te.disabled = m === 'test_rest';
        tr.parentElement.style.opacity = tr.disabled ? .45 : 1; te.parentElement.style.opacity = te.disabled ? .45 : 1;
        const role = split();
        const box = $('#tt-s-g'); box.innerHTML = '';
        const g = MLG.graph(box, G, { width: 520, height: 340, r: 14, drag: false });
        g.nodeStyle((nd, i) => role[i] === 'train' ? { fill: color.cat(ys[i]) } : role[i] === 'val' ? { fill: tok('--surface'), light: true, ring: false } : role[i] === 'test' ? { fill: tok('--muted'), label: '?' } : { dim: true, fill: tok('--line'), light: true });
        // validation nodes: coloured outline
        g.svg.querySelectorAll('.g-node').forEach((ge, i) => { const c = ge.querySelector('circle.body'); if (role[i] === 'val') { c.style.stroke = color.cat(ys[i]); c.style.strokeWidth = 3.5; } else { c.style.stroke = ''; c.style.strokeWidth = ''; } });
        const mask = (r) => role.map(x => x === r ? '1' : '0').join('');
        const cnt = (r) => role.filter(x => x === r).length;
        const perClass = [0, 1, 2].map(c => role.filter((x, i) => x === 'train' && ys[i] === c).length);
        // neighbour vote on test nodes
        let cov = 0, ok = 0;
        role.forEach((r, v) => { if (r !== 'test') return; const lab = nbrs[v].filter(u => role[u] === 'train').map(u => ys[u]); if (!lab.length) return; cov++; const c = [0, 1, 2].map(k => lab.filter(x => x === k).length); const best = c.indexOf(Math.max(...c)); if (best === ys[v]) ok++; });
        $('#tt-s-read').innerHTML =
          `RandomNodeSplit(split='${m}'${m !== 'train_rest' ? ', num_train_per_class=' + tr.value : ''}, num_val=${va.value}${m !== 'test_rest' ? ', num_test=' + te.value : ''})\n` +
          `train_mask = <b>${mask('train')}</b>  sum = ${cnt('train')}  (per class ${perClass.join(' / ')})\n` +
          `val_mask   = ${mask('val')}  sum = ${cnt('val')}\n` +
          `test_mask  = ${mask('test')}  sum = ${cnt('test')}\n` +
          `in no split: ${cnt('none')}      x[train_mask].shape = torch.Size([${cnt('train')}, d])\n` +
          `peek: ${cov} of ${cnt('test')} test nodes have a training neighbour; majority vote of those neighbours is right for ${ok} of them.`;
      }
      [tr, va, te].forEach(s => s.addEventListener('input', draw)); mode.addEventListener('change', draw);
      $('#tt-s-seed').addEventListener('click', () => { seed++; draw(); });
      draw();
    })();

    // ---------- NetworkX classes ----------
    (function () {
      const I = [['A', 'B', 'follows', 1], ['B', 'A', 'follows', 2], ['A', 'B', 'mentions', 5], ['B', 'C', 'follows', 1]];
      let cls = 'Graph';
      const q = (s) => `<span class="s">'${s}'</span>`;
      function build() {
        const dir = cls.includes('Di'), multi = cls.includes('Multi');
        const adj = {}, pred = {}; const nodes = []; const add = (v) => { if (!adj[v]) { adj[v] = {}; pred[v] = {}; nodes.push(v); } };
        const log = [];
        I.forEach(([s, t, rel, w]) => {
          add(s); add(t);
          const pairs = dir ? [[s, t]] : [[s, t], [t, s]];
          if (multi) {
            const ex = adj[s][t] && adj[s][t][rel];
            pairs.forEach(([a, b]) => { adj[a][b] = adj[a][b] || {}; adj[a][b][rel] = { w }; });
            if (dir) { pred[t][s] = pred[t][s] || {}; pred[t][s][rel] = { w }; }
            log.push(ex ? `${s}–${t} key '${rel}' existed → w updated to ${w}` : `new edge ${s}${dir ? '→' : '–'}${t} key '${rel}'`);
          } else {
            const ex = adj[s][t];
            pairs.forEach(([a, b]) => { adj[a][b] = { rel, w }; });
            if (dir) pred[t][s] = { rel, w };
            log.push(ex ? `${s}${dir ? '→' : '–'}${t} existed → attributes overwritten with rel='${rel}', w=${w}` : `new edge ${s}${dir ? '→' : '–'}${t}`);
          }
        });
        return { adj, pred, nodes, log, dir, multi };
      }
      const fmtD = (d, depth = 1) => {
        const pad = '  '.repeat(depth);
        const ks = Object.keys(d);
        if (!ks.length) return '{}';
        if (ks.every(k => typeof d[k] !== 'object')) return '{' + ks.map(k => `${q(k)}: ${typeof d[k] === 'string' ? q(d[k]) : '<span class="w">' + d[k] + '</span>'}`).join(', ') + '}';
        return '{\n' + ks.map(k => `${pad}${q(k)}: ${fmtD(d[k], depth + 1)}`).join(',\n') + '\n' + '  '.repeat(depth - 1) + '}';
      };
      function draw() {
        root.querySelectorAll('#tt-n-btns .btn').forEach(b => b.classList.toggle('on', b.dataset.c === cls));
        const B = build();
        const call = B.multi ? (s, t, r, w) => `G.add_edge(${q(s)}, ${q(t)}, key=${q(r)}, w=${w})` : (s, t, r, w) => `G.add_edge(${q(s)}, ${q(t)}, rel=${q(r)}, w=${w})`;
        $('#tt-n-code').innerHTML = `<span class="k">G</span> = nx.${cls}()\n` + I.map(r => call(...r)).join('\n') + `\n\n<span class="c"># G.number_of_edges() → ${countE(B)}</span>`;
        let out = `<span class="c"># G.adj${B.dir ? '  (= G.succ)' : ''}</span>\n` + fmtD(B.adj);
        if (B.dir) out += `\n\n<span class="c"># G.pred</span>\n` + fmtD(B.pred);
        $('#tt-n-adj').innerHTML = out;
        const kept = countE(B);
        $('#tt-n-read').textContent = B.log.map((l, i) => `${i + 1}. ${l}`).join('\n') + `\n→ ${kept} of the 4 interactions survive as separate edges` + (B.multi ? '' : '; for a multigraph, read them back with G.edges(data=True, keys=True)');
      }
      function countE(B) {
        let c = 0; Object.entries(B.adj).forEach(([u, nb]) => Object.entries(nb).forEach(([v, d]) => { const k = B.multi ? Object.keys(d).length : 1; if (B.dir || u <= v) c += k; }));
        return c;
      }
      root.querySelectorAll('#tt-n-btns .btn').forEach(b => b.addEventListener('click', () => { cls = b.dataset.c; draw(); }));
      draw();
    })();

    // ---------- task explorer ----------
    (function () {
      const G = MLG.samples.sbm({ sizes: [6, 5, 5], pin: 0.6, pout: 0.07, seed: 12 });
      const n = G.nodes.length, ys = G.block;
      G.nodes.forEach(nd => { nd.label = String(nd.id); nd.x = nd.x * 430 / 520; nd.y = nd.y * 290 / 340; });
      const key = (a, b) => (a < b ? a + '-' + b : b + '-' + a);
      const Eset = new Set(G.edges.map(e => key(e.s, e.t)));
      const hiddenE = G.edges.filter((_, i) => i % 5 === 2).map(e => key(e.s, e.t));
      const R = MLG.rng(5); const negs = []; while (negs.length < 3) { const a = R.int(n), b = R.int(n); if (a !== b && !Eset.has(key(a, b)) && !negs.includes(key(a, b))) negs.push(key(a, b)); }
      const testNodes = new Set([1, 4, 7, 9, 13, 15]);
      let mode = 'node', pick = null;
      function draw() {
        root.querySelectorAll('#tt-t-btns .btn').forEach(b => b.classList.toggle('on', b.dataset.t === mode));
        const box = $('#tt-t-g'), side = $('#tt-t-side'); box.innerHTML = ''; side.innerHTML = '';
        const edges = G.edges.map(e => ({ s: e.s, t: e.t, k: key(e.s, e.t) }));
        if (mode === 'link') negs.forEach(k => { const [a, b] = k.split('-').map(Number); edges.push({ s: a, t: b, k, neg: true }); });
        const g = MLG.graph(box, { nodes: G.nodes, edges }, { width: 430, height: 290, r: 14, drag: false });
        g.svg.style.width = '430px';
        const paths = g.svg.querySelectorAll('path.g-edge');
        let io;
        if (mode === 'node') {
          g.nodeStyle((nd, i) => testNodes.has(i) ? { fill: tok('--muted'), label: '?' } : { fill: color.cat(ys[i]) });
          io = [['Given', 'G = (V, E), features X for all nodes, labels y for V_train (coloured)'], ['Predict', 'labels of the grey “?” nodes: f : V → C'], ['Hidden', 'y of the test nodes, by a mask; their features and edges stay visible'], ['Type', 'semi-supervised, transductive; nodes are NOT independent']];
        } else if (mode === 'link') {
          g.nodeStyle(() => ({}));
          g.edgeStyle(e => e.neg ? { color: tok('--muted'), width: 1.6 } : hiddenE.includes(e.k) ? { color: tok('--mark'), width: 2.6 } : {});
          paths.forEach((p, i) => { p.style.strokeDasharray = edges[i].neg ? '2 4' : hiddenE.includes(edges[i].k) ? '7 5' : ''; });
          io = [['Given', 'V and E_train ⊂ E (solid edges)'], ['Predict', 'a score s(u,v) for candidate pairs; f : V × V → [0, 1]'], ['Labels', `1 for the ${hiddenE.length} masked edges (dashed peach), 0 for sampled non-edges (dotted grey)`], ['Type', 'self-supervised: the labels come from the graph itself']];
        } else if (mode === 'comm') {
          g.nodeStyle((nd, i) => ({ fill: color.cat(ys[i] + 2), ring: pick != null && ys[i] === ys[pick] }));
          let txt = 'click a node';
          if (pick != null) {
            const c = ys[pick]; let inn = 0, bd = 0; G.edges.forEach(e => { const a = ys[e.s] === c, b = ys[e.t] === c; if (a && b) inn++; else if (a || b) bd++; });
            txt = `community of node ${pick}: ${ys.filter(x => x === c).length} nodes, ${inn} internal links ≫ ${bd} boundary links`;
            g.edgeStyle(e => (ys[e.s] === c) !== (ys[e.t] === c) ? { hot: true } : (ys[e.s] === c ? { width: 3 } : { dim: true }));
          }
          io = [['Given', 'only G = (V, E): no labels at all'], ['Find', 'a partition of V into groups dense inside, sparse between'], ['Hidden', 'nothing: there is no ground truth during learning (colours here are the generating blocks)'], ['Check', txt]];
          g.onClick(id => { pick = pick === id ? null : id; draw(); });
        } else {
          g.nodeStyle(() => ({ fill: tok('--c4') }));
          const thumbs = [
            { E: [[0, 1], [1, 2], [2, 0], [2, 3]], y: 'toxic' }, { E: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]], y: 'safe' }, { E: [[0, 1], [0, 2], [0, 3], [0, 4]], y: 'safe' }, { E: [[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]], y: 'toxic' }
          ];
          thumbs.forEach(T => {
            const k = Math.max(...T.E.flat()) + 1, pos = MLG.layout.circle(k, 110, 90, 16);
            const wrap = el('div', { style: 'display:inline-flex;flex-direction:column;align-items:center;margin:2px 4px' }, side);
            const gg = MLG.graph(wrap, { nodes: pos.map((p, i) => ({ id: i, label: '', x: p.x, y: p.y })), edges: T.E }, { width: 110, height: 90, r: 7, drag: false });
            gg.svg.style.width = '100px';
            el('span', { class: 'mono', text: 'y = ' + T.y }, wrap);
          });
          el('p', { class: 'cap', text: 'training graphs (each one is a single labelled example)', style: 'max-width:240px' }, side);
          io = [['Given', 'a dataset D = {(G_i, y_i)} of many small graphs (right)'], ['Predict', 'y for a new whole graph (left, purple): f : 𝒢 → C or ℝ'], ['Hidden', 'only the label of the new graph'], ['Type', 'standard supervised learning: graphs are i.i.d.']];
        }
        $('#tt-t-io').innerHTML = io.map(([a, b]) => `<div><b>${a}</b>${b}</div>`).join('');
      }
      root.querySelectorAll('#tt-t-btns .btn').forEach(b => b.addEventListener('click', () => { mode = b.dataset.t; pick = null; draw(); }));
      draw();
    })();

    // ---------- homophily vs structural equivalence ----------
    (function () {
      const E = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 2], [3, 4], [6, 7], [6, 8], [6, 9], [6, 10], [6, 11], [7, 8], [9, 10], [0, 6], [5, 11]];
      const pos = [[140, 140], [60, 60], [150, 35], [40, 200], [120, 250], [230, 225], [380, 140], [460, 60], [370, 35], [480, 200], [400, 250], [300, 225]];
      const n = 12, nb = Array.from({ length: n }, () => []); E.forEach(([a, b]) => { nb[a].push(b); nb[b].push(a); });
      const deg = nb.map(x => x.length);
      const clus = nb.map(N => { const k = N.length; if (k < 2) return 0; let t = 0; for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) if (nb[N[i]].includes(N[j])) t++; return t / (k * (k - 1) / 2); });
      const labs = { comm: [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], role: [0, 2, 2, 2, 2, 1, 0, 2, 2, 2, 2, 1] };
      const names = { comm: ['left', 'right'], role: ['hub', 'bridge', 'leaf'] };
      let hidden = new Set([2, 5, 6, 9]), seed = 3;
      const labS = $('#tt-h-lab');
      function draw() {
        const L = labs[labS.value], nm = names[labS.value];
        const predN = {}, predS = {};
        hidden.forEach(v => {
          const ls = nb[v].filter(u => !hidden.has(u)).map(u => L[u]);
          if (ls.length) { const c = nm.map((_, k) => ls.filter(x => x === k).length); predN[v] = c.indexOf(Math.max(...c)); } else predN[v] = null;
          let best = null, bd = Infinity;
          for (let u = 0; u < n; u++) { if (hidden.has(u)) continue; const d = Math.hypot((deg[u] - deg[v]) / 6, clus[u] - clus[v]); if (d < bd - 1e-9) { bd = d; best = u; } }
          predS[v] = best == null ? null : L[best];
        });
        const box = $('#tt-h-g'); box.innerHTML = '';
        const g = MLG.graph(box, { nodes: pos.map((p, i) => ({ id: i, label: String(i), x: p[0], y: p[1] })), edges: E }, { width: 520, height: 280, r: 15, drag: false });
        g.nodeStyle((nd, i) => hidden.has(i) ? { fill: tok('--muted'), label: '?', ring: true } : { fill: color.cat(labS.value === 'role' ? [3, 4, 2][L[i]] : L[i]) });
        const short = (k) => (k == null ? '–' : nm[k][0].toUpperCase());
        g.badges((nd, i) => hidden.has(i) ? `N:${short(predN[i])} S:${short(predS[i])}` : '');
        g.edgeStyle(e => L[e.s] === L[e.t] ? { width: 2.6 } : { color: tok('--mark'), width: 1.6 });
        g.onClick(id => { hidden.has(id) ? hidden.delete(id) : hidden.add(id); draw(); });
        const H = [...hidden];
        const accN = H.filter(v => predN[v] === L[v]).length, accS = H.filter(v => predS[v] === L[v]).length;
        const same = E.filter(([a, b]) => L[a] === L[b]).length;
        $('#tt-h-read').textContent =
          `edge homophily = edges joining equal labels / all edges = ${same}/${E.length} = ${(same / E.length).toFixed(2)}   (peach edges join different labels)\n` +
          `hidden: ${H.map(v => `${v} (true ${nm[L[v]]})`).join(', ') || 'none'}\n` +
          `N  neighbour majority:      ${accN}/${H.length} correct\n` +
          `S  most similar structure:  ${accS}/${H.length} correct   (signature = degree, clustering coefficient)\n` +
          (labS.value === 'comm' ? 'Labels follow communities → homophily: neighbours are the best evidence.' : 'Labels follow roles → hubs 0 and 6 are far apart but equivalent; neighbours mislead, structure works.');
      }
      labS.addEventListener('change', draw);
      $('#tt-h-all').addEventListener('click', () => { const R = MLG.rng(++seed); hidden = new Set(); while (hidden.size < 4) hidden.add(R.int(n)); draw(); });
      draw();
    })();

    // ---------- link-prediction split ----------
    (function () {
      const P = { 1: [55, 40], 2: [200, 40], 3: [335, 50], 4: [130, 105], 5: [55, 165], 6: [200, 165], 7: [335, 165], 8: [80, 245] };
      const E = [[1, 5], [1, 4], [4, 6], [2, 4], [4, 5], [2, 6], [2, 3], [5, 6], [6, 7], [5, 8]];
      const key = (a, b) => (a < b ? a + '-' + b : b + '-' + a);
      const Eset = new Set(E.map(([a, b]) => key(a, b)));
      const nonE = []; for (let i = 1; i <= 8; i++) for (let j = i + 1; j <= 8; j++) if (!Eset.has(i + '-' + j)) nonE.push(i + '-' + j);
      let state = { notes: true, pos: ['1-5', '5-8', '1-4', '4-6'], neg: ['3-7'] }, seed = 1;
      const kS = $('#tt-l-k'), scS = $('#tt-l-score'), leak = $('#tt-l-leak');
      function randomMask() {
        const R = MLG.rng(seed++ * 31 + 7), k = +kS.value;
        const sh = (a) => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = R.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
        state = { notes: false, pos: sh(E.map(([a, b]) => key(a, b))).slice(0, k), neg: sh(nonE).slice(0, k) };
      }
      function draw() {
        $('#tt-l-ko').textContent = kS.value;
        $('#tt-l-notes').classList.toggle('on', state.notes); $('#tt-l-rand').classList.toggle('on', !state.notes);
        const train = E.map(([a, b]) => key(a, b)).filter(k => !state.pos.includes(k));
        const scoreG = leak.checked ? E.map(([a, b]) => key(a, b)) : train;
        const N = {}; for (let i = 1; i <= 8; i++) N[i] = new Set();
        scoreG.forEach(k => { const [a, b] = k.split('-').map(Number); N[a].add(b); N[b].add(a); });
        const score = (k) => { const [a, b] = k.split('-').map(Number); const inter = [...N[a]].filter(x => N[b].has(x)).length; if (scS.value === 'cn') return inter; const uni = new Set([...N[a], ...N[b]]).size; return uni ? inter / uni : 0; };
        const cands = state.pos.map((k, i) => ({ k, y: 1, name: state.notes ? 'e' + (i + 1) : '+' })).concat(state.neg.map((k, i) => ({ k, y: 0, name: state.notes ? 'e5' : '−' })));
        cands.forEach(c => { c.s = score(c.k); });
        cands.sort((a, b) => b.s - a.s || a.y - b.y);
        let num = 0, den = 0; cands.filter(c => c.y).forEach(p => cands.filter(c => !c.y).forEach(q => { den++; num += p.s > q.s ? 1 : p.s === q.s ? 0.5 : 0; }));
        const auc = den ? num / den : 0;
        // graph
        const edges = E.map(([a, b]) => ({ s: a, t: b, k: key(a, b) })).concat(state.neg.map(k => { const [a, b] = k.split('-').map(Number); return { s: a, t: b, k, neg: true }; }));
        const box = $('#tt-l-g'); box.innerHTML = '';
        const g = MLG.graph(box, { nodes: Object.keys(P).map(i => ({ id: +i, label: 'n' + i, x: P[i][0], y: P[i][1] })), edges }, { width: 390, height: 280, r: 15, drag: false });
        g.edgeStyle(e => e.neg ? { color: tok('--muted'), width: 1.8 } : state.pos.includes(e.k) ? { color: tok('--mark'), width: 2.6 } : {});
        g.svg.querySelectorAll('path.g-edge').forEach((p, i) => { p.style.strokeDasharray = edges[i].neg ? '2 4' : state.pos.includes(edges[i].k) ? '7 5' : ''; });
        const deg = {}; for (let i = 1; i <= 8; i++) deg[i] = 0; train.forEach(k => { const [a, b] = k.split('-').map(Number); deg[a]++; deg[b]++; });
        const iso = Object.keys(deg).filter(i => deg[i] === 0);
        g.nodeStyle(nd => ({ ring: iso.includes(String(nd.id)), fill: iso.includes(String(nd.id)) ? tok('--muted') : '' }));
        if (state.notes) { const lb = {}; state.pos.forEach((k, i) => { lb[k] = 'e' + (i + 1); }); lb['3-7'] = 'e5'; g.svg.querySelectorAll('path.g-edge').forEach((p, i) => { const L = lb[edges[i].k]; if (!L) return; const bb = p.getPointAtLength(p.getTotalLength() / 2); const t = el('text', { class: 'g-elab', x: bb.x + 9, y: bb.y - 7, text: L }, g.svg); }); }
        // table
        const fs = (v) => scS.value === 'cn' ? v : v.toFixed(2);
        $('#tt-l-t').innerHTML = '<table class="mat tt-rank"><tr><th>rank</th><th>pair</th><th>label</th><th>score</th></tr>' + cands.map((c, i) => { const [a, b] = c.k.split('-'); return `<tr><td>${i + 1}</td><td>${c.name} n${a}n${b}</td><td class="${c.y ? 'on' : ''}">${c.y ? 'edge' : 'non-edge'}</td><td>${fs(c.s)}</td></tr>`; }).join('') + '</table>';
        $('#tt-l-read').textContent = `E_train: ${train.length} edges (scores computed on ${leak.checked ? 'the FULL graph: leakage' : 'E_train only'})\n` +
          `ROC-AUC = P(score(positive) > score(negative)), ties count ½  =  ${auc.toFixed(3)}\n` +
          (iso.length ? `isolated after masking: ${iso.map(i => 'n' + i).join(', ')} → no neighbours, so any pair touching them scores 0` : 'no node became isolated');
      }
      $('#tt-l-notes').addEventListener('click', () => { state = { notes: true, pos: ['1-5', '5-8', '1-4', '4-6'], neg: ['3-7'] }; draw(); });
      $('#tt-l-rand').addEventListener('click', () => { randomMask(); draw(); });
      kS.addEventListener('input', () => { randomMask(); draw(); });
      [scS, leak].forEach(c => c.addEventListener('change', draw));
      draw();
    })();
  },
  quiz: [
    { q: 'A directed graph has 9 nodes and 15 arcs. What is the shape of its PyG <code>edge_index</code>?', a: ['<code>[15, 2]</code>', '<code>[9, 9]</code>', '<code>[2, 15]</code>', '<code>[2, 9]</code>'], correct: 2, why: 'COO with sources in row 0 and targets in row 1: one column per arc, so <code>[2, ℓ]</code> = <code>[2, 15]</code>. The <code>[ℓ, 2]</code> layout is an edge list, not what PyG expects.' },
    { q: 'Cora has 5278 undirected citation links. Why does <code>g.num_edges</code> return 10556?', a: ['PyG stores each undirected edge as two directed columns', 'Cora contains duplicate edges', 'Self-loops are added automatically', 'num_edges counts nodes plus edges'], correct: 0, why: 'An undirected edge A–B is stored as A→B and B→A, doubling the number of columns in <code>edge_index</code>.' },
    { q: 'Why must every entry of <code>edge_index</code> lie in $[0, n-1]$?', a: ['To keep tensors small', 'Because PyTorch cannot store negative numbers', 'Because ids index rows of <code>x</code> (and <code>y</code>): an id $\\ge n$ points to a row that does not exist', 'It is only a convention, nothing breaks'], correct: 2, why: 'Message passing gathers <code>x[edge_index[0]]</code> and scatters into <code>edge_index[1]</code>. An index outside the feature matrix is an out-of-bounds lookup, which is what <code>g.validate()</code> catches.' },
    { q: '<code>RandomNodeSplit(split=\'test_rest\', num_train_per_class=20, num_val=500)</code> on Cora (2708 nodes, 7 classes). How many test nodes?', a: ['1000', '2068', '2208', '140'], correct: 1, why: 'Train = 20 × 7 = 140, val = 500, and test takes the rest: 2708 − 140 − 500 = 2068.' },
    { q: 'Which statement explains why node classification is not a standard i.i.d. supervised task?', a: ['Nodes have no features', 'Links create statistical dependencies: $y_u$ depends on neighbours’ features and labels, so we model $P(Y\\mid X, G)$', 'There are too few labelled nodes', 'Graphs cannot be split into train and test'], correct: 1, why: 'Under i.i.d. the joint distribution factorises over examples. On a graph, edges couple examples (homophily, structural roles), and exploiting that coupling is the point of graph ML.' },
    { q: 'Spot the mistake: “I masked 10% of the edges as positives, then computed common-neighbour scores on the original graph and got AUC 0.97.”', a: ['AUC is the wrong metric', 'Common neighbours cannot be used for link prediction', 'Nothing is wrong', 'The scores were computed with the masked edges still in the graph: leakage, so 0.97 is optimistic'], correct: 3, why: 'Every score, feature or embedding must come from $E_{train}$. With the hidden edges present, neighbourhoods contain the answer, as the “leak” switch in the figure shows.' },
    { q: 'Two hub nodes in different communities, never linked and far apart, both have the label “hub”. Which principle explains why a model could still classify them the same way?', a: ['Homophily', 'Structural equivalence', 'Heterophily', 'Reciprocity'], correct: 1, why: 'Structural equivalence: similar local structure leads to similar behaviour regardless of distance. Homophily would push each hub towards its own neighbours’ labels instead.' },
    { q: 'In the temporal link-prediction setting, which ordering of the windows is required?', a: ['$t_1 < t_0$', '$t_0 < t_1 < t_0\' < t_1\'$', '$t_1\'>t_1\\ge t_0\'>t_0$', 'Any overlap is fine as long as the edges differ'], correct: 2, why: 'Train on $G[t_0,t_0\']$ and predict links appearing in $G[t_1,t_1\']$, which starts no earlier than the training window ends. Overlap would leak future links into training.' }
  ]
});
