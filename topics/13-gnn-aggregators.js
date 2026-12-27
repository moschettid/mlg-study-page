/* GNN aggregators: set functions, set pooling, Janossy pooling, attention (GAT, GATv2), GraphSAGE and neighbour sampling. */
(function () {
  const num = (x, d = 2) => { if (Math.abs(x) < 1e-9) x = 0; return String(+x.toFixed(d)); };
  const vec = (v, d = 2) => '(' + v.map(x => num(x, d)).join(', ') + ')';
  const lrelu = (x, s) => x >= 0 ? x : s * x;

  MLG.page({
    id: 'gnn-aggregators',
    order: 13,
    part: 'Graph neural networks',
    title: 'Aggregators, attention and GraphSAGE',
    short: 'Aggregators, GAT, SAGE',
    lectures: 'L10–L11',
    prereqs: ['gnn-basics'],
    blurb: 'AGGREGATE is a function on sets, and the choice matters. Sum, mean and max see different things; set pooling and Janossy pooling learn the aggregator; attention (GAT, GATv2) weighs neighbours; GraphSAGE samples them so GNNs scale to huge graphs.',
    html: String.raw`
<style>.fig mjx-container:not([display="true"]) > svg { display: inline; } .ga-in { width: 4.6em; font: inherit; font-size: .85rem; padding: 2px 4px; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }</style>
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">How should a node summarise its neighbours? The basic GNN sums them, but the summary can also be learned: <strong>attention</strong> (GAT, GATv2) learns how much each neighbour counts. And when there are too many neighbours, <strong>GraphSAGE</strong> looks only at a random sample of them.</p></div>

<p>Notation as in <a href="#gnn-basics">Message passing &amp; GCN</a>: $h_u^k$ is the embedding of $u$ at layer $k$, $m_u^k$ the message it receives, $K$ the number of layers, $\deg(u) = |N(u)|$.</p>

<h2>What a good summary must respect</h2>
<p class="prio core"><b>Core</b> Two constraints: permutation invariant and differentiable (L11).</p>
<p>In message passing, each node first collects the vectors of its neighbours and turns them into <em>one</em> vector, the message. That step is AGGREGATE. (UPDATE then combines the message with the node's own vector.) You may choose any function for AGGREGATE, with two constraints:</p>
<ul>
<li><strong>Permutation invariant</strong>: the neighbours have no order, so the result cannot depend on one. The input is a set $ \{h_v : v\in N(u)\}$. (Strictly, a <strong>multiset</strong>: two neighbours can carry the same vector.)</li>
<li><strong>Differentiable</strong>: training corrects every weight a little, in the direction that lowers the error. That direction is the <a href="#ml-toolbox">gradient</a>, and it must be computable through every step of the model, this one included. You only choose the function: PyTorch computes the gradients for you.</li>
</ul>
<p>Sum, mean and max are all fine. With vectors, each of them works on one coordinate at a time. But they do not keep the same information. Take the neighbours $\{1,1,2,2\}$ and $\{1,2\}$: the sum gives $6$ and $3$, while the mean ($1.5$) and the max ($2$) cannot see any difference.</p>
<div class="tbl"><table>
<tr><th>Aggregator</th><th>What it keeps</th><th>What it forgets</th></tr>
<tr><td>sum $\sum_v h_v$</td><td>the total, so the <strong>number</strong> of neighbours counts</td><td>how the total is made up; also, hubs can dominate</td></tr>
<tr><td>mean $\frac{1}{\deg(u)}\sum_v h_v$</td><td>the <strong>proportions</strong> (the distribution of the features)</td><td>the number of neighbours</td></tr>
<tr><td>max (element-wise)</td><td>which values <strong>occur</strong>: the underlying <em>set</em></td><td>both numbers and proportions</td></tr>
</table></div>
<div class="fig" id="ga-agg"><div class="figtitle">Can the aggregator tell the two neighbourhoods apart?</div>
  <div class="controls">
    <label>example <select id="ga-agg-pre">
      <option value="1,1,2,2|1,2">{1,1,2,2} vs {1,2}</option>
      <option value="0,4|1,3">{0,4} vs {1,3}</option>
      <option value="1,2,3|2,2,2">{1,2,3} vs {2,2,2}</option>
      <option value="3|1,2">{3} vs {1,2}</option>
      <option value="custom">custom…</option>
    </select></label>
    <label>N(u) <input class="ga-in" style="width:7em" id="ga-agg-a" value="1,1,2,2"></label>
    <label>N(w) <input class="ga-in" style="width:7em" id="ga-agg-b" value="1,2"></label>
    <button class="btn ghost" id="ga-agg-shuf" type="button">Shuffle neighbour order</button>
  </div>
  <div class="stage" id="ga-agg-stage"></div>
  <div class="readout" id="ga-agg-read"></div>
  <p class="cap">Each neighbour carries a scalar feature (type your own comma-separated values). Rows marked ✗ give the same output for both neighbourhoods, so a GNN using that aggregator cannot separate $u$ from $w$ at this layer. Shuffling the order never changes sum, mean or max, but it does change the order-sensitive RNN in the last row ($s_t = \tanh(0.9\,s_{t-1} + x_t)$ read left to right).</p>
</div>
<details class="think"><summary><span>The sum fails on {0,4} vs {1,3}. Is there a fix?</span></summary><div><p>Yes: transform each neighbour <em>before</em> summing, $\sum_v \phi(h_v)$ with a non-linear $\phi$. The next section does this example with $\phi(x)=x^2$.</p><p>If the features come from a countable set (for example one-hot atom types), a sum of suitably transformed vectors is <strong>injective</strong> on multisets: different multisets always give different sums. This is the set-pooling form of the next section, and the idea behind the GIN model, which matches the power of the Weisfeiler–Lehman test.</p></div></details>
<p><strong>A picture to keep.</strong> A GNN is a <strong>diffusion process</strong>, like a virus. Some nodes are infected at time 0, their neighbours at time 1, the nodes at two hops at time 2. Layers are time steps, which is why embeddings are also called <em>states</em>. The learned matrices steer the diffusion: they decide which information is passed on and how it is transformed.</p>

<h2>Learning the summary: two general recipes</h2>
<p>Choosing between sum, mean and max is a guess about what matters in your data. Instead, let training find the function. The difficulty is that a learned function usually depends on the order of its inputs. There are two ways to stay invariant: put a sum in the middle (set pooling), or average over the orders (Janossy pooling).</p>
<h3>Set pooling: transform, sum, transform</h3>
<p class="prio know"><b>Know the idea</b> A learnable stand-in for any set function: small gain, more overfitting (L11).</p>
<div class="box"><div class="lbl">Set pooling in three lines</div><ol>
<li><strong>Start:</strong> the vectors of the neighbours, in no particular order.</li>
<li><strong>Transform and sum:</strong> each vector goes through the same small network, and the results are added.</li>
<li><strong>Transform again:</strong> a second small network turns the sum into the message.</li>
</ol><p>So it is still a sum, but training decides <em>what</em> is summed and how the total is read.</p></div>
<p><strong>Why transform before summing?</strong> Take the neighbours $\{0,4\}$ and $\{1,3\}$. The plain sum gives 4 for both, so the difference is lost. If the first network learns to square its input, the sums are $0+16=16$ and $1+9=10$, and the difference is visible.</p>
<div class="formula">$$m_u = \mathrm{MLP}_\theta\Big(\sum_{v\in N(u)} \mathrm{MLP}_\phi(h_v)\Big)$$</div>
<p>An <strong>MLP</strong> is an ordinary small neural network: a few matrix multiplications with a non-linear function in between. $\phi$ and $\theta$ are the weights of the two networks, and both are learned. The sum in the middle makes the result invariant (min or max also work). The two MLPs make it flexible.</p>
<p>This form is a <strong>universal set function approximator</strong>: for any permutation-invariant function from a set of vectors to one vector, <em>some</em> choice of weights gets as close as you want. That says what the model <em>can</em> express. It does not say how many units you need, or that training will find those weights.</p>
<p>In practice the gain is small, and deeper MLPs bring more <strong>overfitting</strong> (the model learns the training data by heart and does worse on new data). So people use <strong>one hidden layer</strong>.</p>

<h3>Janossy pooling: try many orders, take the average</h3>
<p class="prio know"><b>Know the idea</b> The principle is what matters (L11).</p>
<div class="box"><div class="lbl">Janossy pooling in three lines</div><ol>
<li><strong>Start:</strong> a network that reads a <em>sequence</em>, so its result depends on the order.</li>
<li><strong>Repeat:</strong> give it the same neighbours in many different orders.</li>
<li><strong>Average:</strong> take the mean of the results. That is the message, after one last small network.</li>
</ol><p>So set pooling removes the order with a sum, while Janossy pooling keeps an order-sensitive network and averages the order away.</p></div>
<p><strong>The idea.</strong> To teach a network that a rotated cat is still a cat, you show it many rotated cats. To teach a network that reads sequences that order does not matter, you show it many orders. Making new examples from the old ones in this way is called <strong>data augmentation</strong>.</p>
<p><strong>The network.</strong> An <strong>RNN</strong> (recurrent neural network) reads a list one element at a time and keeps a memory of what it has read. An <strong>LSTM</strong> is a more refined RNN that chooses what to keep and what to forget.</p>
<p><strong>A tiny example.</strong> Let the rule be: new memory = half of the old memory + the new value, starting from 0. The neighbours are 2 and 4.</p>
<ul>
<li>Read 2, then 4: the memory is $2$, then $1+4=5$.</li>
<li>Read 4, then 2: the memory is $4$, then $2+2=4$.</li>
</ul>
<p>Same neighbours, two results. The average over both orders is $4.5$, and it no longer depends on any order.</p>
<div class="formula">$$m_u = \mathrm{MLP}_\theta\Big(\frac{1}{|\Pi|}\sum_{\pi\in\Pi} \rho_\phi\big([h_{v_1},\dots,h_{v_{\deg(u)}}]_{\pi}\big)\Big)$$</div>
<p>$\rho_\phi$ is the order-sensitive network, $[\dots]_\pi$ is the list of neighbours in the order $\pi$, and $\Pi$ is the set of orders. The fraction and the sum are just the average.</p>
<p><strong>The problem.</strong> With all the orders, this is again a universal approximator. But there are $\deg(u)!$ of them: 3.6 million for degree 10, and an influencer has ten million neighbours. This is <strong>generally intractable</strong>, so there are two ways out:</p>
<ul>
<li><strong>Sample</strong> a few random orders and average over those. The result is approximate.</li>
<li>Use a <strong>canonical order</strong>, that is, one fixed rule: sort the neighbours by degree, descending, and break ties at random. Only a few orders remain.</li>
</ul>
<div class="fig" id="ga-jan"><div class="figtitle">Approximating the Janossy average</div>
  <div class="controls">
    <label>sampled permutations <input type="range" id="ga-jan-m" min="1" max="24" step="1" value="3"><output id="ga-jan-mo">3</output></label>
    <button class="btn" id="ga-jan-draw" type="button">Draw a new sample</button>
  </div>
  <div class="stage" id="ga-jan-stage"></div>
  <div class="readout" id="ga-jan-read"></div>
  <p class="cap">A node with 4 neighbours ($v_1..v_4$, features and degrees in the readout) and an order-sensitive $\rho$: the RNN $s_t=\tanh(1.2\,s_{t-1}+x_t)$, output $s_4$. Grey dots: $\rho$ for each of the $4! = 24$ orderings. The dashed line is the exact Janossy average. The peach marker averages only the sampled orderings; drag the slider and redraw to see how far off it can be. The green markers use the canonical degree ordering (two possibilities because two neighbours tie on degree).</p>
</div>
<p>Janossy pooling improved on set pooling in synthetic settings (Murphy et al., 2018). <strong>A project idea:</strong> does the advantage hold on real datasets?</p>

<h2>Attention: a weighted average with learned weights</h2>
<p class="prio core"><b>Core</b> A central topic, together with GATv2 (L11).</p>
<p>The mean gives every neighbour the same weight, $1/\deg(u)$. So it assumes that all neighbours are equally important. But in a citation graph, some cited papers matter much more than others. Question the assumption, and you get attention: <span class="hl">still an average, but a weighted one, and a learned rule computes the weights</span>.</p>
<p><strong>Is this still inductive?</strong> Yes. We do not learn one number for each edge: a new edge would have no weight. We learn <em>one</em> scoring rule, the same for all pairs of nodes. It looks at the vectors of the two nodes and computes the weight. For a new neighbour, just apply the rule.</p>
<div class="box"><div class="lbl">Attention in three lines</div><ol>
<li><strong>Score:</strong> for each neighbour, a small learned function gives a number: how relevant is this neighbour for me?</li>
<li><strong>Normalise:</strong> turn the scores into positive weights that sum to 1.</li>
<li><strong>Average:</strong> add up the neighbours' vectors, each multiplied by its weight.</li>
</ol><p>So a high weight amplifies a neighbour and a low weight filters it out, while the mean listens to everybody equally.</p></div>
<div class="formula">$$m_u = \sum_{v\in N(u)} \alpha_{uv}\, W h_v$$</div>
<p>There are two different jobs here:</p>
<ul>
<li>The matrix $W$ is learned and is the same for all nodes. It mixes the <strong>features</strong>: it turns each vector $h_v$ into a new vector $Wh_v$ that is more useful for the task.</li>
<li>The number $\alpha_{uv}$ decides how much each <strong>neighbour</strong> counts. If $\alpha_{uv}=1/\deg(u)$ for all of them, this is the mean.</li>
</ul>
<h3>From scores to weights</h3>
<ol>
<li><strong>Score.</strong> A function $a:\mathbb{R}^{d}\times\mathbb{R}^{d}\to\mathbb{R}$ takes two vectors and says how important $v$ is for $u$: $e_{uv} = a(Wh_u, Wh_v)$. Both nodes use the same $W$, so that they are compared in the same space.</li>
<li><strong>Mask.</strong> Compute $e_{uv}$ only for $v\in N(u)$. A Transformer compares every word with every other word. Here you may compare only neighbours: <strong>the graph is the mask</strong>.</li>
<li><strong>Normalise.</strong> A score can be any number, even negative. A weight should be positive, and the weights of a node should sum to 1. The <strong>softmax</strong> does this: take the exponential of each score, which is always positive, then divide by the total.</li>
</ol>
<div class="formula">$$\alpha_{uv} = \mathrm{softmax}_v(e_{uv}) = \frac{\exp(e_{uv})}{\sum_{w\in N(u)}\exp(e_{uw})}$$</div>
<p><strong>Example.</strong> Node $u$ has three neighbours, and each carries one number.</p>
<div class="tbl"><table>
<tr><th>Neighbour</th><th>Score $e$</th><th>$\exp(e)$</th><th>Weight $\alpha$</th><th>Value</th><th>Weight × value</th></tr>
<tr><td>$v_1$</td><td>2</td><td>7.39</td><td>0.58</td><td>10</td><td>5.76</td></tr>
<tr><td>$v_2$</td><td>1</td><td>2.72</td><td>0.21</td><td>4</td><td>0.85</td></tr>
<tr><td>$v_3$</td><td>1</td><td>2.72</td><td>0.21</td><td>1</td><td>0.21</td></tr>
<tr><td><strong>Total</strong></td><td></td><td>12.83</td><td>1</td><td></td><td><strong>6.8</strong></td></tr>
</table></div>
<p>The plain mean of the values is $5$. The message is $6.8$: it moves towards the first neighbour. Two extreme cases show what the softmax does:</p>
<ul>
<li><strong>Equal scores:</strong> each weight is $1/3$ and you are back to the mean. So attention is a <strong>generalisation of mean aggregation</strong>.</li>
<li><strong>One score much larger</strong>, for example $6,1,1$: the weights are $0.99, 0.01, 0.01$. The message is almost a copy of one neighbour.</li>
</ul>

<h3>GAT: how the score is computed</h3>
<p class="prio core"><b>Core</b> Know what is learned ($W$ and $a$) and what is computed ($\alpha_{uv}$) (L11).</p>
<p>We still have to choose the function that gives the score. <strong>Graph Attention Networks</strong> (Veličković et al., 2018) use a network with one layer. For a pair $u,v$:</p>
<ol>
<li>Put the two transformed vectors one after the other: $[Wh_u\,\Vert\,Wh_v]$, with $2d$ entries. $\Vert$ means concatenation.</li>
<li>Multiply by a learned vector $a\in\mathbb{R}^{2d}$. The result is one number: a sum of the $2d$ entries, where $a$ says how much each entry counts, and whether it raises or lowers the score.</li>
<li>Apply <strong>LeakyReLU</strong>: positive numbers stay as they are, and negative ones are multiplied by a small slope (0.2 in GAT). Ordinary ReLU would replace them by 0, and all negative scores would become equal.</li>
</ol>
<div class="formula">$$e_{uv}=\mathrm{LeakyReLU}\big(a^\top[Wh_u \,\Vert\, Wh_v]\big)$$</div>
<p>Then the softmax turns the scores into the weights $\alpha_{uv}$, as before.</p>
<p><strong>Example.</strong> One feature per node, $W=1$ and $a=(0.5,\,1)$. Node $u$ has $h_u=2$, and its neighbours have $h_{v_1}=1$ and $h_{v_2}=-2$.</p>
<ul>
<li>For $v_1$: $0.5\cdot2+1\cdot1=2$, and it stays $2$.</li>
<li>For $v_2$: $0.5\cdot2+1\cdot(-2)=-1$, and LeakyReLU makes it $-0.2$.</li>
</ul>
<p>The softmax of $(2,-0.2)$ gives the weights $0.90$ and $0.10$. The message is $0.90\cdot1+0.10\cdot(-2)=0.70$.</p>
<p><strong>What is learned:</strong> $W$ and $a$, shared by all nodes and all edges. <strong>What is computed:</strong> the weights $\alpha_{uv}$, one per edge, from the vectors of the two nodes.</p>
<div class="warn box"><div class="lbl">Watch out: a is not the attention</div><p>This is a classic mistake. The vector $a$ is only a parameter. To see which neighbours matter, compute the $\alpha_{uv}$.</p></div>
<details class="think"><summary><span>Two other ways to compute the score</span></summary><div><ul>
<li><strong>Bilinear:</strong> $e_{uv} = h_u^\top W h_v$. It is an inner product with a learned matrix in the middle. With $W=I$ it is the plain inner product: the score is high when the two vectors point the same way. A learned $W$ can also reward other combinations of features.</li>
<li><strong>MLP:</strong> $e_{uv} = \mathrm{MLP}(h_u, h_v)$, a small network with a single output. It is the most flexible of the three, and has more parameters.</li>
</ul></div></details>

<h3>Several heads</h3>
<p class="prio know"><b>Know the idea</b> Useful in practice, but not the central idea of attention (L11).</p>
<p>One attention function may catch only one kind of relevance. So run $R$ of them in parallel, called <strong>heads</strong>. Each head has its own matrix $W_r$ and computes its own weights $\alpha^r_{uv}$, so each produces its own message.</p>
<p>This is a small <strong>ensemble</strong>: several copies of a model, with different random starts, whose results are combined. The copies make different mistakes, so the combination is less exposed to the mistakes of one of them, and overfits less.</p>
<p>How are the $R$ results combined?</p>
<ul>
<li><strong>In a hidden layer: concatenate.</strong> For example, 8 heads of 16 numbers give a vector of 128. Nothing is lost, and the next layer can use all of it.</li>
<li><strong>In the output layer: average.</strong> Here we need a fixed size, such as one score per class. The activation is applied after the average.</li>
</ul>
<details class="think"><summary><span>The two rules as formulas</span></summary><div>
<div class="cols">
<div class="box"><div class="lbl">Hidden layers: concatenate</div><p>$$h_u^k = \big\Vert_{r=1}^{R}\, \sigma\Big(\sum_{v\in N(u)}\alpha^r_{uv}\, W^k_r h_v^{k-1}\Big) \in\mathbb{R}^{R\,d_k}$$</p></div>
<div class="box"><div class="lbl">Output layer: average</div><p>$$h_u^K = \sigma\Big(\frac{1}{R}\sum_{r=1}^{R}\sum_{v\in N(u)}\alpha^r_{uv}\, W^K_r h_v^{K-1}\Big)$$</p></div>
</div>
<p>$\sigma$ is the activation, $R$ the number of heads, and $d_k$ the number of outputs of one head.</p>
</div></details>

<h2>GAT ranks the neighbours the same way for everyone</h2>
<p class="prio core"><b>Core</b> With the algebra and a numerical example (L11).</p>
<p>Two users have the same books on their shelf. One loves mathematics, the other comedy. They should rank the books differently. GAT gives <strong>both the same ranking</strong>.</p>
<p><strong>Why the same ranking?</strong> The vector $a$ has two halves: $a_1$ multiplies $Wh_u$, and $a_2$ multiplies $Wh_v$. So the number inside LeakyReLU is a sum of two separate pieces:</p>
<div class="formula">$$e_{uv} = \mathrm{LeakyReLU}\big(\underbrace{a_1^\top W h_u}_{c(u)} + \underbrace{a_2^\top W h_v}_{r(v)}\big)$$</div>
<ul>
<li>$c(u)$ depends only on the <strong>query</strong> $u$, the node that asks. While $u$ looks at its neighbours, it is a constant.</li>
<li>$r(v)$ depends only on the neighbour $v$. It is like a fixed grade of $v$, the same for whoever asks.</li>
</ul>
<p><strong>The consequence.</strong> Adding the same constant to all the grades does not change who is first. LeakyReLU does not change it either, because it is increasing: a larger input gives a larger output. So the order depends only on $r(v)$. If $r(v_1) > r(v_2)$, then <em>every</em> node that has both as neighbours prefers $v_1$.</p>
<p><strong>Check it on the example above</strong>, where $a=(0.5,1)$, $h_{v_1}=1$ and $h_{v_2}=-2$:</p>
<div class="tbl"><table>
<tr><th>Query</th><th>$c(u)$</th><th>Score of $v_1$</th><th>Score of $v_2$</th><th>Weights</th><th>Winner</th></tr>
<tr><td>$h_u=2$</td><td>$1$</td><td>$2$</td><td>$-0.2$</td><td>0.90, 0.10</td><td>$v_1$</td></tr>
<tr><td>$h_u=-4$</td><td>$-2$</td><td>$-0.2$</td><td>$-0.8$</td><td>0.65, 0.35</td><td>$v_1$ again</td></tr>
</table></div>
<p>The query changes the scores and the weights, never the order. This is <strong>static attention</strong>: one global popularity ranking of the nodes.</p>
<details class="think"><summary><span>The same statement as a formula</span></summary><div>
<div class="formula">$$\operatorname{sign}(e_{uv_1}-e_{uv_2}) = \operatorname{sign}\big(r(v_1)-r(v_2)\big),\qquad r(v)=a_2^\top Wh_v$$</div>
<p>The sign on the left says who wins. There is no $u$ on the right, so the winner does not depend on $u$.</p></div></details>

<h3>GATv2: let the ranking depend on who asks</h3>
<p>In GAT the two nodes never really meet: each gives its own number, and the numbers are added. GATv2 (Brody, Alon, Yahav, 2022) repairs this by changing the order of the operations. First combine the two <em>vectors</em>, then apply the non-linearity, and only then multiply by $a$ to get one number:</p>
<div class="formula">$$e_{uv} = a^\top\,\mathrm{LeakyReLU}\big(W h_u + W h_v\big)$$</div>
<p>Now LeakyReLU acts on each coordinate of the sum. Where the sum is positive, the coordinate counts in full. Where it is negative, it is shrunk to a fifth. And $u$ helps to decide which coordinates are positive. So <span class="hl">the query decides which features of the neighbour count</span>, and the ranking can flip. This is <strong>dynamic attention</strong>.</p>
<p><strong>The example from the notes.</strong> $W=I$, $a=(1,1)$, slope $0.2$. To make it concrete, read the first coordinate as “mathematics” and the second as “comedy”.</p>
<ul>
<li>Two queries: $h(u_A)=(1,-2)$ likes mathematics, and $h(u_B)=(-2,1)$ likes comedy.</li>
<li>Two neighbours: $h(v_1)=(1,0)$ is a mathematics book, and $h(v_2)=(0,1)$ is a comedy.</li>
</ul>
<div class="tbl"><table>
<tr><th>Query</th><th>Neighbour</th><th>Sum</th><th>After LeakyReLU</th><th>Score</th><th>Winner</th></tr>
<tr><td rowspan="2">$u_A$</td><td>$v_1$</td><td>$(2,-2)$</td><td>$(2,-0.4)$</td><td>$1.6$</td><td rowspan="2">$v_1$, by $0.8$</td></tr>
<tr><td>$v_2$</td><td>$(1,-1)$</td><td>$(1,-0.2)$</td><td>$0.8$</td></tr>
<tr><td rowspan="2">$u_B$</td><td>$v_1$</td><td>$(-1,1)$</td><td>$(-0.2,1)$</td><td>$0.8$</td><td rowspan="2">$v_2$, by $0.8$</td></tr>
<tr><td>$v_2$</td><td>$(-2,2)$</td><td>$(-0.4,2)$</td><td>$1.6$</td></tr>
</table></div>
<p>Look at $u_A$. The book $v_1$ adds 1 to its positive coordinate, and this counts in full. The book $v_2$ adds 1 to its negative coordinate, and this counts only $0.2$. The difference is the $0.8$ of the table. For $u_B$ the roles are exchanged, so each user gets their own ranking.</p>
<div class="fig wide" id="ga-att"><div class="figtitle">GAT vs GATv2 attention calculator</div>
  <div class="controls" id="ga-att-in"></div>
  <div class="row"><div class="stage" id="ga-att-map"></div><div class="stage" id="ga-att-tab"></div></div>
  <div class="readout" id="ga-att-read"></div>
  <p class="cap">$W = I$. The two maps cover every possible query $h(u)$ in $[-3,3]^2$ and colour it by which neighbour gets the higher score: blue = $v_1$, peach = $v_2$. GAT's map is one colour, whatever $a_1$, $a_2$ and the vectors are: static. GATv2's map is split, and $u_A$, $u_B$ (the notes' example) land on opposite sides. Click a map to place a third query $u_C$. Try $a_2 = (1,1)$ for GAT: the two neighbours tie for every query.</p>
</div>
<p><strong>When does it matter?</strong> When the task needs a ranking that depends on the query: dictionary lookup, molecular graphs, recommender systems.</p>
<p>The paper reports that GATv2 beats GAT on many benchmarks. Read this with care, because a paper that proposes a model usually shows it winning, and GATv2 is not always the best choice. Still, prefer it when you can.</p>
<details class="think"><summary><span>With slope 1 (so LeakyReLU does nothing), is GATv2 still dynamic?</span></summary><div><p>No. Then $e_{uv} = a^\top Wh_u + a^\top Wh_v$, which again splits into $c(u) + r(v)$. The non-linearity between the sum and the multiplication by $a$ is what makes attention dynamic. Check it in the calculator by setting the slope to 1.</p></div></details>

<h2>GraphSAGE: a rule that works on new nodes</h2>
<p class="prio core"><b>Core</b> The sampling is what sets it apart from the other models. Of the aggregators, the mean is the one that works in practice (L11).</p>
<p>Methods such as <a href="#random-walks">DeepWalk</a> learn one vector per node, stored in a table. A new node has no row in the table, so you must train again. GraphSAGE (Hamilton, Ying, Leskovec, 2017) introduced the idea of <em>learning an aggregation function</em> instead. The function can then be applied to nodes, and even whole graphs, never seen in training. This is what <strong>inductive</strong> means.</p>
<div class="box"><div class="lbl">GraphSAGE in three lines</div><ol>
<li><strong>Start:</strong> every node has features, $h_u^0 = x_u$.</li>
<li><strong>Sample and aggregate:</strong> at each layer, a node picks a few neighbours at random and summarises them, usually with the mean.</li>
<li><strong>Join:</strong> put the node's own vector next to the summary, multiply by a learned matrix, and scale the result to length 1.</li>
</ol><p>So GAT looks at all the neighbours and learns how much each counts, while GraphSAGE looks at a few of them, to keep the cost small.</p></div>
<p><strong>Step 1: aggregate a sample.</strong> $S^k(u)\subseteq N(u)$ is the set of neighbours that $u$ picks at layer $k$. The next section explains why not all of them.</p>
<div class="formula">$$m_u^k = \mathrm{AGGREGATE}\big(\{h_v^{k-1} : v\in S^k(u)\}\big)$$</div>
<p><strong>Step 2: concatenate and transform.</strong> $W^k$ is the learned matrix of layer $k$, and $\sigma$ is the activation.</p>
<div class="formula">$$h_u^k = \sigma\big(W^k\,[\,h_u^{k-1}\,\Vert\, m_u^k\,]\big)$$</div>
<p>The node's own vector and the message are placed side by side, not added. If you add $2$ and $5$ you get $7$, and you can no longer tell which part was yours. With $(2,5)$ you can. The node keeps a separate channel for itself, which is what self-loop models lose.</p>
<p><strong>Step 3: normalise.</strong> Divide the vector by its length (<strong>L2 normalisation</strong>): $h_u^k \leftarrow h_u^k/\lVert h_u^k\rVert_2$. For example, $(3,4)$ has length 5 and becomes $(0.6,0.8)$. Every embedding then has length 1, so no node dominates only because its numbers are large.</p>
<p><strong>Why is it inductive?</strong> Nothing in the model is tied to the identity of a node. $W^k$ acts on features, and the aggregator acts on whatever neighbours there are. A new node with features and edges just runs through the same layers.</p>
<p><strong>Three aggregators</strong> are proposed in the paper:</p>
<ul>
<li><strong>Mean</strong> of the sampled neighbours. This is the one that works in practice.</li>
<li><strong>Pooling:</strong> each neighbour goes through a small network, then take the max of each coordinate. It is set pooling with a max in the middle.</li>
<li><strong>LSTM:</strong> read the neighbours as a sequence. This is <strong>not</strong> permutation invariant. The paper accepts it and shuffles the neighbours at random each time. It is the Janossy idea with a single order and no average.</li>
</ul>
<details class="think"><summary><span>The three aggregators as formulas</span></summary><div>
<div class="tbl"><table>
<tr><th>Aggregator</th><th>Formula</th><th>Comment</th></tr>
<tr><td>Mean</td><td>$m_u^k = \frac{1}{|S^k(u)|}\sum_{v\in S^k(u)} h_v^{k-1}$</td><td>permutation invariant; close to GCN, but the update concatenates instead of mixing self and neighbours</td></tr>
<tr><td>Pooling</td><td>$m_u^k = \max_{v\in S^k(u)} \sigma\big(W_{pool}^k h_v^{k-1} + b^k\big)$</td><td>each neighbour passes through a one-layer MLP, then element-wise max: set pooling with max</td></tr>
<tr><td>LSTM</td><td>LSTM over the sequence $[h_{v_1}^{k-1}, h_{v_2}^{k-1},\dots]$</td><td><strong>not</strong> permutation invariant; borrows the Janossy idea by feeding a fresh random permutation each time</td></tr>
</table></div>
</div></details>

<h2>Neighbour sampling: keep the computation small</h2>
<p class="prio core"><b>Core</b> Training vs inference is “know the idea” (L11).</p>
<p><strong>The problem.</strong> Networks are trained on small groups of examples at a time, called <strong>mini-batches</strong>, so that each step fits in the memory of the GPU. On a graph this does not help much. To compute one node with $K$ layers you need all the nodes within $K$ hops, about $\bar d^{\,K}$ of them, where $\bar d$ is the average degree.</p>
<p>With $\bar d=100$ and two layers, one target node already needs up to $1+100+10\,000=10\,101$ nodes. In a social network, two hops can cover a large part of the graph. So even a tiny batch may load almost everything.</p>
<p><strong>The fix.</strong> GraphSAGE decides in advance how many neighbours to look at. At layer $k$, each node samples at most $s_k = |S^k(u)|$ of them. This number is the <strong>fanout</strong>.</p>
<p><strong>Example.</strong> Take $K=2$ and $(s_1,s_2)=(25,10)$. The target samples $s_2=10$ neighbours, and each of these samples $s_1=25$. That is at most $1+10+10\cdot25=261$ nodes, however big the graph or its hubs are.</p>
<p><strong>Why does layer 2 choose the <em>nearest</em> nodes?</strong> At every layer, a node looks only at its direct neighbours. But we choose the nodes going backwards, from the target, and compute going forwards, from the features:</p>
<div class="tbl"><table>
<tr><th></th><th>First</th><th>Then</th></tr>
<tr><td><strong>1. Choose</strong> (backwards)</td><td>Layer 2: the target $u$ picks $s_2=10$ neighbours</td><td>Layer 1: each of those 10 picks $s_1=25$ of its own neighbours, at distance 2 from $u$</td></tr>
<tr><td><strong>2. Compute</strong> (forwards)</td><td>Layer 1: the 10 neighbours summarise their 25</td><td>Layer 2: $u$ summarises its 10</td></tr>
</table></div>
<p>So the last layer touches the target, and the first layer touches the nodes farthest away.</p>
<p>In general the cost for one target is about the <em>product</em> of the fanouts:</p>
<div class="formula">$$O\Big(\prod_{k=1}^K s_k\Big)\ \text{ instead of }\ O\big(\bar d^{\,K}\big)$$</div>
<p>The cost still grows with each layer, but <strong>you</strong> choose the numbers, and the graph no longer decides. This is <strong>node-wise neighbourhood sampling</strong>. It makes mini-batch training on huge graphs possible. (The exact count is $1 + s_K + s_K s_{K-1} + \dots + s_K s_{K-1}\cdots s_1$. In $s_k$, the $k$ is an index, not a power.)</p>
<div class="warn box"><div class="lbl">Watch out: which fanout belongs to which hop</div><p><strong>In the paper and the notes</strong>, $s_k$ is indexed by <em>layer</em>, and the last layer $K$ samples the direct neighbours of the target.</p>
<p><strong>Libraries count by <em>hop</em>.</strong> PyG's <code>NeighborLoader(num_neighbors=[25, 10])</code> takes 25 direct neighbours and 10 for each of them, up to $1+25+250 = 276$ nodes. Always say which convention you use. The figure below uses hops.</p></div>
<h3>The price: noise</h3>
<p>If you ask 10 friends instead of all 500, you get a good idea of what they think, but not the exact answer. And tomorrow, with 10 other friends, the answer changes a little.</p>
<p><strong>Example.</strong> Three neighbours carry $1,2,6$, so the true mean is $3$. Sample two of them. Depending on which two, you get $1.5$, $3.5$ or $4$. Each result is wrong, but their average is exactly $3$.</p>
<p>This is an <strong>unbiased estimate</strong>: right on average, but noisy. The size of the noise is the <strong>variance</strong>, and it shrinks as $s_k$ grows. So there is a <strong>trade-off</strong>: a large fanout is precise and expensive, a small one is cheap and noisy.</p>
<div class="fig wide" id="ga-sage"><div class="figtitle">GraphSAGE sampler</div>
  <div class="controls">
    <label>hop-1 fanout <input type="range" id="ga-sage-s1" min="1" max="10" step="1" value="3"><output id="ga-sage-s1o">3</output></label>
    <label>hop-2 fanout <input type="range" id="ga-sage-s2" min="1" max="10" step="1" value="3"><output id="ga-sage-s2o">3</output></label>
    <button class="btn" id="ga-sage-draw" type="button">Resample</button>
    <span class="mono">click a node to make it the target</span>
  </div>
  <div class="row"><div class="stage" id="ga-sage-g"></div><div class="stage" id="ga-sage-side"></div></div>
  <div class="readout" id="ga-sage-read"></div>
  <p class="cap">A 34-node graph with hubs. Peach = target, blue = sampled hop-1 neighbours, green = sampled hop-2 nodes; highlighted edges are the ones messages travel along. Top right: the sampled computation tree. Bottom right: the trade-off. Each point is a fanout setting ($s$ per hop for both hops) placed by its cost (tree size) and the error of the 2-layer mean estimate (standard deviation over 300 resamples). The large peach point is your current setting. Sampling here is without replacement, so a node with fewer neighbours than the fanout simply keeps all of them.</p>
</div>
<p><strong>What the noise means in practice:</strong></p>
<ul>
<li><strong>During training</strong>, the same node gets a slightly different embedding each time, because the sample changes. In symbols, $h_u^K = \mathrm{ENC}_\theta(X, G, \varepsilon)$: the result depends on the features, on the graph, and also on the sampling noise $\varepsilon$. It is like the noise of mini-batch gradient descent: training is less stable, but the noise helps against overfitting.</li>
<li><strong>At inference</strong> (when you use the trained model) you have a choice. Keep sampling: cheap, but the predictions vary from run to run. Or raise the fanouts, or use the full $N(u)$: less variance, more cost.</li>
</ul>
<details class="think"><summary><span>All these layers in PyTorch Geometric</span></summary><div>
<pre><code>from torch_geometric.nn import SAGEConv, GATConv, GATv2Conv
from torch_geometric.loader import NeighborLoader

conv = SAGEConv(d_in, 64, aggr='mean')            # also 'max', 'lstm'
att  = GATConv(d_in, 8, heads=8)                  # hidden layer: 8 heads concatenated -&gt; 64 dims
out  = GATConv(64, n_classes, heads=1, concat=False)
att2 = GATv2Conv(d_in, 8, heads=8)                # dynamic attention

loader = NeighborLoader(data, num_neighbors=[25, 10],   # per hop: 25 direct, 10 second-hop
                        batch_size=512, input_nodes=data.train_mask)
for batch in loader:                              # each batch is a sampled subgraph
    out = model(batch.x, batch.edge_index)[:batch.batch_size]</code></pre>
</div></details>

<h2>The aggregators side by side</h2>
<div class="tbl"><table>
<tr><th>Model</th><th>How the neighbours are summarised</th><th>What to remember</th></tr>
<tr><td><a href="#gnn-basics">GCN</a></td><td>weights fixed by the degrees</td><td>first baseline to try</td></tr>
<tr><td>Set pooling</td><td>MLP, sum, MLP</td><td>universal; small gain, more overfitting</td></tr>
<tr><td>Janossy pooling</td><td>average of an order-sensitive network over orders</td><td>universal with all orders, but $\deg(u)!$ of them</td></tr>
<tr><td>GAT</td><td>weighted average, learned weights</td><td>static: same ranking for every query</td></tr>
<tr><td>GATv2</td><td>weighted average, learned weights</td><td>dynamic: the ranking depends on the query</td></tr>
<tr><td>GraphSAGE</td><td>mean, max-pooling or LSTM on a <em>sample</em></td><td>inductive, fixed cost per node; own vector concatenated</td></tr>
</table></div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“AGGREGATE must be permutation invariant and differentiable. The mean treats all neighbours as equally important. Attention learns the weights instead: score each neighbour, use the graph as a mask, apply a softmax, take the weighted average. In GAT the learned parameters are $W$ and $a$; the attention weights are computed from them. But in GAT the query only adds a constant to the scores, so every node ranks its neighbours in the same order. GATv2 applies the non-linearity before multiplying by $a$, so the ranking depends on the query. GraphSAGE solves another problem: neighbourhoods explode with depth. It samples a fixed number of neighbours per layer, so the cost does not depend on the size of the graph. The price is some variance.”</p></div>

<details class="think"><summary><span>Slips and notation traps in the handwritten notes</span></summary><div><ul>
<li><strong>Softmax.</strong> The output of the softmax is $\alpha_{uv}$, not $a_{uv}$.</li>
<li><strong>Number of heads.</strong> The notes call it $K$. Here it is $R$, because $K$ is the number of layers.</li>
<li><strong>Output layer of GAT.</strong> In the notes' formula $W_k^T h_v^{T-1}$, the $T$ is the <strong>index of the last layer</strong>, not a transpose (the notes even say “not transpose”).</li>
<li><strong>Mean aggregator of GraphSAGE.</strong> The notes write $h_u^{t-1}$ under the sum. It should be the neighbours' embeddings $h_v^{k-1}$.</li>
</ul></div></details>

<h2>Papers from the exam list</h2>
<div class="paper"><b>Graph Attention Networks</b><span class="who">Veličković, Cucurull, Casanova, Romero, Liò, Bengio · ICLR 2018</span>
<p class="note">Proposes the masked self-attention layer described above: LeakyReLU scores on $[Wh_u\Vert Wh_v]$, softmax over the neighbourhood (including the node itself), multi-head attention with concatenation in hidden layers and averaging at the output. It reached state-of-the-art results on the transductive citation benchmarks <strong>Cora, Citeseer, Pubmed</strong> and on the inductive <strong>PPI</strong> protein graphs. Implementing it means a two-layer GAT in PyG (<code>GATConv</code>, typically 8 heads of 8 units, dropout on inputs and on attention weights), comparing against GCN, and inspecting the learned attention weights; GATv2 is a natural extension to test.</p></div>
<div class="paper"><b>Inductive Representation Learning on Large Graphs (GraphSAGE)</b><span class="who">Hamilton, Ying, Leskovec · NeurIPS 2017</span>
<p class="note">Introduces GraphSAGE: concatenation update, L2 normalisation, mean / pooling / LSTM aggregators and fixed-fanout neighbour sampling, trained either supervised or with an unsupervised random-walk co-occurrence loss with negative sampling. The point is <strong>inductive</strong> embedding: generalising to unseen nodes (citation and Reddit graphs) and entirely unseen graphs (PPI). Implementing it means <code>SAGEConv</code> plus <code>NeighborLoader</code> on Reddit or ogbn-products, comparing aggregators and fanouts against a full-batch GCN, and measuring both accuracy and time per epoch.</p></div>
`,
    init(root) {
      const { el, graph, plot, color, la } = MLG;
      const q = s => root.querySelector(s);

      // ---------- aggregator comparison ----------
      (function () {
        const pre = q('#ga-agg-pre'), ia = q('#ga-agg-a'), ib = q('#ga-agg-b');
        let perm = [null, null];
        const R = MLG.rng(9);
        const parse = s => s.split(/[ ,;]+/).map(Number).filter(x => isFinite(x)).slice(0, 8);
        const aggs = [
          ['sum', v => v.reduce((a, b) => a + b, 0)],
          ['mean', v => v.reduce((a, b) => a + b, 0) / v.length],
          ['max', v => Math.max(...v)],
          ['RNN (order-sensitive)', v => v.reduce((s, x) => Math.tanh(0.9 * s + x), 0)]
        ];
        function shuffled(v, which) {
          if (!perm[which] || perm[which].length !== v.length) perm[which] = v.map((_, i) => i);
          return perm[which].map(i => v[i]);
        }
        function star(svg, cx, vals, name) {
          const k = vals.length, cy = 112;
          vals.forEach((x, i) => {
            const ang = Math.PI * (k === 1 ? 0.5 : 0.85 - 0.7 * i / (k - 1));
            const px = cx + 78 * Math.cos(ang), py = cy - 78 * Math.sin(ang) + 0;
            const l = el('line', { x1: cx, y1: cy, x2: px, y2: py }, svg); l.style.stroke = color.token('--edge'); l.style.strokeWidth = 2; l.style.opacity = .7;
            const c = el('circle', { cx: px, cy: py, r: 14 }, svg); c.style.fill = color.token('--node'); c.style.stroke = color.token('--surface'); c.style.strokeWidth = 2;
            const t = el('text', { x: px, y: py + 4, 'text-anchor': 'middle', text: num(x, 2) }, svg); t.style.fill = '#fff'; t.style.font = '600 11px var(--f-mono)';
            const o = el('text', { x: px, y: py - 18, 'text-anchor': 'middle', text: '#' + (i + 1) }, svg); o.style.fill = color.token('--muted'); o.style.font = '10px var(--f-mono)';
          });
          const c = el('circle', { cx, cy, r: 17 }, svg); c.style.fill = color.token('--mark'); c.style.stroke = color.token('--surface'); c.style.strokeWidth = 2;
          const t = el('text', { x: cx, y: cy + 4, 'text-anchor': 'middle', text: name }, svg); t.style.fill = '#fff'; t.style.font = '700 13px var(--f-display)';
        }
        function draw() {
          const A = parse(ia.value), B = parse(ib.value);
          if (!A.length || !B.length) { q('#ga-agg-read').textContent = 'type at least one number for each neighbourhood'; return; }
          const sa = shuffled(A, 0), sb = shuffled(B, 1);
          const svg = el('svg', { viewBox: '0 0 460 140', width: 460, role: 'img', 'aria-label': 'two neighbourhoods' });
          star(svg, 115, sa, 'u'); star(svg, 345, sb, 'w');
          const st = q('#ga-agg-stage'); st.innerHTML = ''; st.appendChild(svg);
          let txt = 'aggregator              N(u)        N(w)       tells them apart?\n';
          aggs.forEach(([nm, f]) => {
            const x = f(sa), y = f(sb), same = Math.abs(x - y) < 1e-9;
            txt += nm.padEnd(24) + num(x, 3).padEnd(12) + num(y, 3).padEnd(11) + (nm.startsWith('RNN') ? '(changes when you shuffle)' : same ? '✗ same output' : '✓') + '\n';
          });
          q('#ga-agg-read').textContent = txt.trimEnd();
        }
        pre.addEventListener('change', () => { if (pre.value !== 'custom') { const [a, b] = pre.value.split('|'); ia.value = a; ib.value = b; } perm = [null, null]; draw(); });
        [ia, ib].forEach(i => i.addEventListener('input', () => { pre.value = 'custom'; perm = [null, null]; draw(); }));
        q('#ga-agg-shuf').addEventListener('click', () => {
          [0, 1].forEach(w => { const p = perm[w]; if (p) for (let i = p.length - 1; i > 0; i--) { const j = R.int(i + 1);[p[i], p[j]] = [p[j], p[i]]; } });
          draw();
        });
        draw();
      })();

      // ---------- Janossy pooling ----------
      (function () {
        const x = [0.9, -0.6, 0.3, -1.4], deg = [3, 5, 1, 3];
        const rho = seq => seq.reduce((s, i) => Math.tanh(1.2 * s + x[i]), 0);
        const perms = []; (function gen(a, rest) { if (!rest.length) { perms.push(a); return; } rest.forEach((r, i) => gen([...a, r], rest.filter((_, j) => j !== i))); })([], [0, 1, 2, 3]);
        const vals = perms.map(rho), exact = vals.reduce((a, b) => a + b, 0) / vals.length;
        const canon = [[1, 0, 3, 2], [1, 3, 0, 2]].map(rho); // degree descending: v2(5), then v1/v4 (3) tie, then v3(1)
        const R = MLG.rng(17);
        const ms = q('#ga-jan-m'), mo = q('#ga-jan-mo');
        let sample = [];
        function drawSample() { const m = +ms.value; const idx = perms.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = R.int(i + 1);[idx[i], idx[j]] = [idx[j], idx[i]]; } sample = idx.slice(0, m); }
        // std of the sample mean over many draws, per m
        const stdOf = m => { let s = 0, s2 = 0; const T = 400; for (let t = 0; t < T; t++) { const idx = perms.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = R.int(i + 1);[idx[i], idx[j]] = [idx[j], idx[i]]; } const e = idx.slice(0, m).reduce((a, i) => a + vals[i], 0) / m; s += e; s2 += e * e; } return Math.sqrt(Math.max(0, s2 / T - (s / T) ** 2)); };
        const stds = Array.from({ length: 24 }, (_, i) => stdOf(i + 1));
        function draw() {
          const m = +ms.value; mo.textContent = m;
          const W = 520, H = 150, x0 = 30, x1 = W - 20, lo = Math.min(...vals) - 0.1, hi = Math.max(...vals) + 0.1;
          const sx = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
          const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'Janossy estimates' });
          const ax = el('line', { x1: x0, x2: x1, y1: 70, y2: 70, class: 'p-axis' }, svg);
          [lo, (lo + hi) / 2, hi].forEach(v => el('text', { class: 'p-tick', x: sx(v), y: 140, 'text-anchor': 'middle', text: num(v, 2) }, svg));
          const sorted = vals.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
          const placed = []; sorted.forEach(([v, i]) => { const X = sx(v); let lev = 0; while (placed.some(p => p[1] === lev && Math.abs(p[0] - X) < 8.8)) lev++; placed.push([X, lev]); const c = el('circle', { cx: X, cy: 70 - 9 * lev - 6, r: 4.2 }, svg); c.style.fill = sample.includes(i) ? color.token('--mark') : color.token('--muted'); c.style.opacity = sample.includes(i) ? 1 : .55; });
          const ex = el('line', { x1: sx(exact), x2: sx(exact), y1: 8, y2: 128 }, svg); ex.style.stroke = color.token('--ink'); ex.style.strokeDasharray = '4 3';
          el('text', { class: 'p-label', x: sx(exact) + 4, y: 16, text: 'exact average' }, svg);
          const est = sample.reduce((a, i) => a + vals[i], 0) / sample.length;
          const tri = (v, y, col, lab) => { const p = el('polygon', { points: `${sx(v)},${y} ${sx(v) - 7},${y + 12} ${sx(v) + 7},${y + 12}` }, svg); p.style.fill = col; if (lab) el('text', { class: 'p-tick', x: sx(v), y: y + 24, 'text-anchor': 'middle', text: lab }, svg); };
          canon.forEach((v, i) => tri(v, 80, color.token('--ok'), i === 0 ? 'canonical' : ''));
          tri(est, 96, color.token('--mark'), 'sampled (' + m + ')');
          const st = q('#ga-jan-stage'); st.innerHTML = ''; st.appendChild(svg);
          q('#ga-jan-read').textContent =
            `neighbours  v1 v2 v3 v4   features x = ${x.join(', ')}   degrees = ${deg.join(', ')}\n` +
            `exact Janossy average over all 24 orderings = ${num(exact, 3)}\n` +
            `average over ${m} sampled ordering${m > 1 ? 's' : ''}      = ${num(est, 3)}   error ${num(est - exact, 3)}  (typical ±${num(stds[m - 1], 3)})\n` +
            `canonical ordering by degree (v2, then v1/v4 tie, then v3): ${num(canon[0], 3)} or ${num(canon[1], 3)}`;
        }
        ms.addEventListener('input', () => { drawSample(); draw(); });
        q('#ga-jan-draw').addEventListener('click', () => { drawSample(); draw(); });
        drawSample(); draw();
      })();

      // ---------- attention calculator ----------
      (function () {
        const st = {
          uA: [1, -2], uB: [-2, 1], v1: [1, 0], v2: [0, 1], a: [1, 1], a1: [1, 1], a2: [1, 0.5], slope: 0.2, uC: null
        };
        const box = q('#ga-att-in');
        const fields = [['uA', 'h(u_A)'], ['uB', 'h(u_B)'], ['v1', 'h(v₁)'], ['v2', 'h(v₂)'], ['a', 'GATv2 a'], ['a1', 'GAT a₁'], ['a2', 'GAT a₂']];
        fields.forEach(([k, lab]) => {
          const L = el('label', { text: lab + ' ' }, box);
          [0, 1].forEach(j => {
            const inp = el('input', { type: 'number', step: '0.1', value: st[k][j], class: 'ga-in', id: `ga-att-${k}${j}`, 'aria-label': lab + ' component ' + (j + 1) }, L);
            inp.addEventListener('input', () => { const v = parseFloat(inp.value); if (isFinite(v)) { st[k][j] = v; draw(); } });
          });
        });
        const Ls = el('label', { text: 'LeakyReLU slope ' }, box);
        const sl = el('input', { type: 'number', step: '0.1', min: 0, max: 1, value: st.slope, class: 'ga-in', id: 'ga-att-slope' }, Ls);
        sl.addEventListener('input', () => { const v = parseFloat(sl.value); if (isFinite(v)) { st.slope = v; draw(); } });
        const gat = (u, v) => lrelu(la.dot(st.a1, u) + la.dot(st.a2, v), st.slope);
        const gat2 = (u, v) => la.dot(st.a, [lrelu(u[0] + v[0], st.slope), lrelu(u[1] + v[1], st.slope)]);
        function map(svg, ox, title, f) {
          const S = 200, n = 50, lo = -3, hi = 3, cs = S / n;
          const tx = v => ox + (v - lo) / (hi - lo) * S, ty = v => 22 + (hi - v) / (hi - lo) * S;
          el('text', { class: 'p-label', x: ox, y: 14, text: title }, svg);
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
            const u = [lo + (i + .5) * (hi - lo) / n, hi - (j + .5) * (hi - lo) / n];
            const d = f(u, st.v1) - f(u, st.v2);
            const r = el('rect', { x: ox + i * cs, y: 22 + j * cs, width: cs + .3, height: cs + .3 }, svg);
            r.style.fill = Math.abs(d) < 1e-9 ? color.token('--sunk') : d > 0 ? color.token('--c1') : color.token('--c2'); r.style.opacity = .55;
          }
          const fr = el('rect', { x: ox, y: 22, width: S, height: S }, svg); fr.style.fill = 'none'; fr.style.stroke = color.token('--line');
          [[0, 'x'], [0, 'y']].forEach(([v, axis]) => { const l = axis === 'x' ? el('line', { x1: tx(v), x2: tx(v), y1: 22, y2: 22 + S }, svg) : el('line', { x1: ox, x2: ox + S, y1: ty(v), y2: ty(v) }, svg); l.style.stroke = color.token('--ink'); l.style.opacity = .25; });
          [['uA', 'u_A'], ['uB', 'u_B'], ['uC', 'u_C']].forEach(([k, lab]) => {
            const p = st[k]; if (!p) return;
            const x = Math.max(ox, Math.min(ox + S, tx(p[0]))), y = Math.max(22, Math.min(22 + S, ty(p[1])));
            const c = el('circle', { cx: x, cy: y, r: 5 }, svg); c.style.fill = color.token('--ink'); c.style.stroke = color.token('--surface'); c.style.strokeWidth = 1.5;
            el('text', { class: 'p-label', x: x + 7, y: y - 5, text: lab }, svg);
          });
          el('text', { class: 'p-tick', x: ox + S / 2, y: 22 + S + 14, 'text-anchor': 'middle', text: 'h(u)₁ from −3 to 3' }, svg);
          const hit = el('rect', { x: ox, y: 22, width: S, height: S }, svg); hit.style.fill = 'transparent'; hit.style.cursor = 'crosshair';
          hit.addEventListener('click', ev => { const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const p = pt.matrixTransform(svg.getScreenCTM().inverse()); st.uC = [+(lo + (p.x - ox) / S * (hi - lo)).toFixed(1), +(hi - (p.y - 22) / S * (hi - lo)).toFixed(1)]; draw(); });
        }
        function draw() {
          const svg = el('svg', { viewBox: '0 0 450 262', width: 450, role: 'img', 'aria-label': 'ranking maps' });
          map(svg, 10, 'GAT (static)', gat); map(svg, 240, 'GATv2 (dynamic)', gat2);
          const lg = el('text', { class: 'p-tick', x: 10, y: 258, text: 'blue: v₁ ranked first    peach: v₂ ranked first    grey: tie' }, svg);
          const m = q('#ga-att-map'); m.innerHTML = ''; m.appendChild(svg);
          const qs = [['u_A', st.uA], ['u_B', st.uB]]; if (st.uC) qs.push(['u_C', st.uC]);
          let h = '<table class="mat"><tr><th>query</th><th>model</th><th>e(v₁)</th><th>e(v₂)</th><th>e₁−e₂</th><th>α(v₁)</th><th>α(v₂)</th><th>first</th></tr>';
          qs.forEach(([nm, u]) => {
            [['GAT', gat], ['GATv2', gat2]].forEach(([mn, f]) => {
              const e1 = f(u, st.v1), e2 = f(u, st.v2), al = la.softmax([e1, e2]), d = e1 - e2;
              const win = Math.abs(d) < 1e-9 ? 'tie' : d > 0 ? 'v₁' : 'v₂';
              h += `<tr><td>${mn === 'GAT' ? nm : ''}</td><td>${mn}</td><td>${num(e1, 2)}</td><td>${num(e2, 2)}</td><td style="font-weight:700">${(d > 0 ? '+' : '') + num(d, 2)}</td><td>${num(al[0], 2)}</td><td>${num(al[1], 2)}</td><td style="background:${win === 'tie' ? 'var(--sunk)' : win === 'v₁' ? 'var(--node-soft)' : 'var(--mark-soft)'}">${win}</td></tr>`;
            });
          });
          q('#ga-att-tab').innerHTML = h + '</table>';
          const u = st.uA, s1 = [u[0] + st.v1[0], u[1] + st.v1[1]], s2 = [u[0] + st.v2[0], u[1] + st.v2[1]];
          const f = v => vec(v.map(z => lrelu(z, st.slope)));
          q('#ga-att-read').textContent =
            `GATv2 for u_A:  h(u_A)+h(v₁) = ${vec(s1)} → LReLU ${f(s1)};   h(u_A)+h(v₂) = ${vec(s2)} → LReLU ${f(s2)}\n` +
            `                e(v₁) − e(v₂) = aᵀ(${f(s1)} − ${f(s2)}) = ${num(gat2(u, st.v1) - gat2(u, st.v2), 3)}\n` +
            `GAT:            e(v₁) − e(v₂) has the sign of a₂ᵀh(v₁) − a₂ᵀh(v₂) = ${num(la.dot(st.a2, st.v1) - la.dot(st.a2, st.v2), 3)} for every query`;
        }
        draw();
      })();

      // ---------- GraphSAGE sampler ----------
      (function () {
        // seeded Barabási–Albert graph (m = 2) so a few hubs appear
        const R = MLG.rng(21), n = 34, E = [[0, 1], [1, 2], [0, 2]], deg = new Array(n).fill(0);
        deg[0] = deg[1] = deg[2] = 2;
        for (let v = 3; v < n; v++) {
          const tg = new Set();
          while (tg.size < 2) { const tot = deg.slice(0, v).reduce((a, b) => a + b, 0); let r = R() * tot, u = 0; while (r > deg[u]) { r -= deg[u]; u++; } tg.add(Math.min(u, v - 1)); }
          tg.forEach(u => { E.push([u, v]); deg[u]++; deg[v]++; });
        }
        const N = Array.from({ length: n }, () => []); E.forEach(([s, t]) => { N[s].push(t); N[t].push(s); });
        const pos = MLG.layout.force(n, E, { w: 460, h: 330, seed: 4, iters: 400, pad: 22 });
        const xs = Array.from({ length: n }, () => R.normal());
        const g = graph(q('#ga-sage-g'), { nodes: pos.map((p, i) => ({ id: i, label: String(i), x: p.x, y: p.y })), edges: E.map(([s, t]) => ({ s, t })) }, { width: 460, height: 330, r: 11 });
        let target = N.map((a, i) => [a.length, i]).sort((a, b) => b[0] - a[0])[3][1];
        const s1 = q('#ga-sage-s1'), s2 = q('#ga-sage-s2'), s1o = q('#ga-sage-s1o'), s2o = q('#ga-sage-s2o');
        const pick = (arr, s, rr) => { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = rr.int(i + 1);[a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, Math.min(s, a.length)); };
        const RS = MLG.rng(5);
        function sampleTree(u, f1, f2, rr) { return pick(N[u], f1, rr).map(v => ({ v, kids: pick(N[v], f2, rr) })); }
        const est = T => T.reduce((s, c) => s + c.kids.reduce((a, w) => a + xs[w], 0) / c.kids.length, 0) / T.length;
        const exact = u => N[u].reduce((s, v) => s + N[v].reduce((a, w) => a + xs[w], 0) / N[v].length, 0) / N[u].length;
        const treeSize = T => 1 + T.length + T.reduce((s, c) => s + c.kids.length, 0);
        function stats(u, f1, f2, T = 300) { const rr = MLG.rng(99); let a = 0, a2 = 0, c = 0; for (let t = 0; t < T; t++) { const tr = sampleTree(u, f1, f2, rr); const e = est(tr); a += e; a2 += e * e; c += treeSize(tr); } return { std: Math.sqrt(Math.max(0, a2 / T - (a / T) ** 2)), cost: c / T }; }
        let tree;
        g.onClick(id => { target = id; tree = sampleTree(target, +s1.value, +s2.value, RS); draw(); });
        function draw() {
          const f1 = +s1.value, f2 = +s2.value; s1o.textContent = f1; s2o.textContent = f2;
          const hop1 = new Set(tree.map(c => c.v)), hop2 = new Set(); tree.forEach(c => c.kids.forEach(w => hop2.add(w)));
          const used = new Set(); tree.forEach(c => { used.add(Math.min(target, c.v) + '-' + Math.max(target, c.v)); c.kids.forEach(w => used.add(Math.min(c.v, w) + '-' + Math.max(c.v, w))); });
          g.nodeStyle(nd => {
            const i = nd.id;
            if (i === target) return { fill: color.token('--mark'), ring: true };
            if (hop1.has(i)) return { fill: color.token('--c1') };
            if (hop2.has(i)) return { fill: color.token('--c3') };
            return { dim: true };
          });
          g.edgeStyle(e => ({ hot: used.has(Math.min(e.s, e.t) + '-' + Math.max(e.s, e.t)), dim: !used.has(Math.min(e.s, e.t) + '-' + Math.max(e.s, e.t)) }));
          // side panel: tree + trade-off plot
          const side = q('#ga-sage-side'); side.innerHTML = '';
          const W = 440, H = 150, svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'sampled computation tree' }, side);
          const leaves = []; tree.forEach((c, ci) => c.kids.forEach(w => leaves.push([ci, w])));
          const lx = i => 14 + (leaves.length > 1 ? i * (W - 28) / (leaves.length - 1) : (W - 28) / 2);
          const midx = tree.map((c, ci) => { const idx = leaves.map((l, i) => l[0] === ci ? i : -1).filter(i => i >= 0); return idx.length ? (lx(idx[0]) + lx(idx[idx.length - 1])) / 2 : W / 2; });
          const line = (x1, y1, x2, y2) => { const l = el('line', { x1, y1, x2, y2 }, svg); l.style.stroke = color.token('--edge'); l.style.strokeWidth = 1; l.style.opacity = .5; };
          tree.forEach((c, ci) => { line(W / 2, 22, midx[ci], 72); });
          leaves.forEach(([ci, w], i) => line(midx[ci], 72, lx(i), 128));
          const dot = (x, y, r, col, lab) => { const c = el('circle', { cx: x, cy: y, r }, svg); c.style.fill = col; c.style.stroke = color.token('--surface'); c.style.strokeWidth = 1; if (lab != null) { const t = el('text', { x, y: y + 3.5, 'text-anchor': 'middle', text: lab }, svg); t.style.fill = '#fff'; t.style.font = '600 9px var(--f-mono)'; } };
          dot(W / 2, 22, 11, color.token('--mark'), target);
          tree.forEach((c, ci) => dot(midx[ci], 72, tree.length > 12 ? 7 : 9, color.token('--c1'), tree.length > 12 ? null : c.v));
          leaves.forEach(([, w], i) => dot(lx(i), 128, leaves.length > 40 ? 2.6 : leaves.length > 20 ? 3.5 : 7, color.token('--c3'), leaves.length > 20 ? null : w));
          el('text', { class: 'p-tick', x: 4, y: 146, text: 'layer 0 (hop 2)' }, svg); el('text', { class: 'p-tick', x: 4, y: 64, text: 'hop 1' }, svg);
          // trade-off
          const pts = []; for (let s = 1; s <= 10; s++) { const r = stats(target, s, s, 150); pts.push([r.cost, r.std, s]); }
          const cur = stats(target, f1, f2, 300);
          const full = 1 + N[target].length + N[target].reduce((a, v) => a + N[v].length, 0);
          const xmax = Math.max(full, ...pts.map(p => p[0])) * 1.05, ymax = Math.max(0.05, ...pts.map(p => p[1])) * 1.15;
          const pd = el('div', {}, side);
          const pl = plot(pd, { width: 440, height: 200, x: [0, xmax], y: [0, ymax], xlabel: 'cost: sampled tree size', ylabel: 'std of estimate', tickFmt: v => v >= 10 || v === 0 ? Math.round(v) : v.toFixed(2),
            lines: [{ pts: pts.map(p => [p[0], p[1]]), color: color.token('--muted') }, { pts: [[full, 0], [full, ymax]], color: color.token('--line'), dash: '4 3' }],
            points: [...pts.map(p => ({ x: p[0], y: p[1], r: 3.5, color: color.token('--muted'), title: 's = ' + p[2] })), { x: cur.cost, y: cur.std, r: 7, color: color.token('--mark'), label: '(' + f1 + ', ' + f2 + ')' }] });
          const ft = el('text', { class: 'p-tick', x: pl.sx(full) - 4, y: pl.sy(ymax) + 10, 'text-anchor': 'end', text: 'full tree: ' + full }, pl.svg);
          const e = est(tree);
          q('#ga-sage-read').textContent =
            `target ${target}: degree ${N[target].length}   fanouts (hop 1, hop 2) = (${f1}, ${f2})\n` +
            `full 2-hop computation tree: 1 + ${N[target].length} + ${N[target].reduce((a, v) => a + N[v].length, 0)} = ${full} nodes      sampled tree: ${treeSize(tree)} nodes (bound 1 + ${f1} + ${f1}·${f2} = ${1 + f1 + f1 * f2})\n` +
            `2-layer mean of a scalar feature:  exact ${num(exact(target), 3)}   this sample ${num(e, 3)}   spread over resamples ±${num(cur.std, 3)}`;
        }
        const re = () => { tree = sampleTree(target, +s1.value, +s2.value, RS); draw(); };
        s1.addEventListener('input', re); s2.addEventListener('input', re);
        q('#ga-sage-draw').addEventListener('click', re);
        re();
      })();
    },
    quiz: [
      { q: 'Node $u$ has neighbour features $\\{1,1,2,2\\}$ and node $w$ has $\\{1,2\\}$. Which aggregator gives them different messages?', a: ['mean', 'max', 'sum', 'none of them'], correct: 2, why: 'Sum gives 6 vs 3. The mean is 1.5 for both and the max is 2 for both: mean sees proportions, max sees which values occur, and both multisets have the same of each. Only sum keeps the count.' },
      { q: String.raw`With $W=I$, $a=(1,1)$ and slope 0.2, what is the GATv2 score $e_{uv}$ for $h(u)=(1,-2)$, $h(v)=(1,0)$?`, a: ['0.8', '1.6', '2.0', '−0.4'], correct: 1, why: String.raw`$h(u)+h(v) = (2,-2)$, LeakyReLU gives $(2,-0.4)$, and $a^\top(2,-0.4) = 1.6$. With $v_2=(0,1)$ the score is $0.8$, which is where the notes' difference $+0.8$ comes from.` },
      { q: String.raw`In GAT, suppose $a_2^\top W h_{v_1} > a_2^\top W h_{v_2}$. What can you conclude?`, a: ['Nothing, it depends on the query node', String.raw`$v_1$ always gets weight exactly 1`, String.raw`$v_2$ is masked out`, String.raw`Every node that has both $v_1$ and $v_2$ as neighbours gives $v_1$ the larger attention weight`], correct: 3, why: String.raw`$e_{uv} = \mathrm{LeakyReLU}(c(u) + r(v))$ and LeakyReLU is monotone, so the order of $e_{uv_1}$ and $e_{uv_2}$ is the order of $r(v_1)$ and $r(v_2)$ for every $u$. That is static attention; GATv2 removes it.` },
      { q: 'A GAT hidden layer has 8 heads with 8 output units each. How large is $h_u$ after this layer, and what happens in the output layer?', a: ['64; heads are concatenated, while the output layer averages its heads and applies the activation after', '8; heads are averaged everywhere', '64 in every layer, including the output', '8; only one head is kept'], correct: 0, why: 'Hidden layers concatenate the heads, giving $R\\,d_k = 64$. The output layer averages the heads so the output has the required size (e.g. one score per class), and delays the non-linearity until after averaging.' },
      { q: 'A 2-layer GraphSAGE model: the target samples 10 neighbours, and each of those samples 25 of its own neighbours. At most how many nodes are in one computation tree?', a: ['35', '250', '261', '276'], correct: 2, why: '$1 + 10 + 10\\cdot 25 = 261$, the notes\' $1 + s_K + s_K s_{K-1}$ with $(s_1,s_2) = (25,10)$. 276 is what you get if the target takes 25 and each neighbour 10, which is what PyG\'s <code>num_neighbors=[25, 10]</code> means. Always check the convention.' },
      { q: 'Spot the mistake: "GraphSAGE\'s LSTM aggregator is permutation invariant, like mean and max."', a: ['It is wrong: an LSTM depends on input order; GraphSAGE feeds it a random permutation each time, borrowing the Janossy idea', 'It is correct', 'It is wrong because LSTMs cannot process sets of different sizes', 'It is wrong because GraphSAGE has no LSTM aggregator'], correct: 0, why: 'An LSTM reads a sequence, so its output changes when neighbours are reordered. GraphSAGE accepts this and shuffles the neighbours randomly, which approximates averaging over permutations.' },
      { q: 'Why is full Janossy pooling generally intractable?', a: ['LSTMs cannot be trained on graphs', 'It must average over all $\\deg(u)!$ orderings of the neighbours', 'It needs one-hot features', 'Its output is not permutation invariant'], correct: 1, why: 'A degree-10 node already has 3,628,800 orderings. The fixes are to sample a few permutations or to impose a canonical ordering (degree descending, random tie-breaking).' },
      { q: 'With a fixed fanout, the GraphSAGE mean over sampled neighbours is…', a: ['a biased estimate whose bias grows with the fanout', 'exact, because sampling is uniform', 'an unbiased estimate of the full mean whose variance shrinks as the fanout grows', 'only defined at inference time'], correct: 2, why: 'Each neighbour is equally likely to be sampled, so the expected sampled mean is the full mean. The randomness adds variance, which is reduced by larger fanouts at a higher cost: the variance–cost trade-off.' }
    ]
  });
})();
