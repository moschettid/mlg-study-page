/* Label spreading (local and global consistency) and manifold regularisation (LapRLS / LapSVM), L6–L7. */
MLG.page({
  id: 'label-spreading',
  order: 9,
  part: 'Semi-supervised',
  title: 'Label spreading and manifold regularisation',
  short: 'Spreading & manifold reg.',
  lectures: 'L6–L7',
  prereqs: ['label-prop'],
  blurb: 'Two upgrades to label propagation. Label spreading lets the given labels move, so a wrong label can be outvoted by its neighbourhood. Manifold regularisation turns the graph smoothness idea into a real function $f(x)$ that can classify points it has never seen.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Label propagation has two weak points: it can never doubt a label, and it can never answer for a new node. <strong>Label spreading</strong> fixes the first by letting labels move a little. <strong>Manifold regularisation</strong> fixes the second by learning a real function instead of a table.</p></div>

<h2>What was wrong with label propagation?</h2>
<p>On the <a href="#label-prop">previous page</a> every labelled node was clamped, and every other node took the average of its neighbours. That leaves two problems:</p>
<div class="tbl"><table>
<tr><th>Problem</th><th>Why it happens</th><th>Fix on this page</th></tr>
<tr><td>A <strong>wrong label</strong> stays wrong forever, and misleads its neighbours</td><td>clamping re-imposes it after every step</td><td>label spreading (L6)</td></tr>
<tr><td>A <strong>new node</strong> gets no answer</td><td>the result is a <em>lookup table</em> with one row per known node</td><td>manifold regularisation (L7)</td></tr>
</table></div>

<h2>Label spreading: let the labels move</h2>
<p class="prio core"><b>Core</b> No clamping, and the role of $\alpha$ (L6).</p>
<div class="box"><div class="lbl">Label spreading in three lines</div><ol>
<li><strong>Start:</strong> the same as before, a graph and a few labelled nodes.</li>
<li><strong>Mix:</strong> every node, labelled or not, mixes what its neighbours say with its own original label. The number $\alpha$ sets the proportions. Repeat until nothing changes.</li>
<li><strong>Read the answer:</strong> each node takes the class with the largest score.</li>
</ol><p>So a given label is a strong opinion, and no longer a fact. The result is still a table, with one row per known node.</p></div>
<p>At every step, <strong>every</strong> node, labelled or not, does the same thing:</p>
<div class="idea box"><p>new scores $=\ \alpha\ \times$ (what my neighbours say) $\ +\ (1-\alpha)\ \times$ (my original label)</p></div>
<p>The original label is no longer a fixed value. It is a constant pull: the node can drift away from it, but is always called back. In matrix form:</p>
<div class="formula">$$F_{t+1}=\alpha\,S\,F_t+(1-\alpha)\,Y,\qquad F_0=Y,\quad 0<\alpha<1$$</div>
<ul>
<li>$Y$ holds the given labels: one row per node, one column per class. A labelled node has a single 1 in its row; an unlabelled node has a row of zeros. $Y$ <strong>never changes</strong>.</li>
<li>$F_t$ holds the current <strong>scores</strong>, real numbers $\ge 0$. This is what moves.</li>
<li>$S$ is the adjacency matrix, rescaled so that hubs do not dominate (next section).</li>
</ul>
<p>Only <strong>at the very end</strong> do scores become a decision: each node takes the class with the largest score in its row, $\hat y_u=\arg\max_c F_{uc}$. The method works with any number of classes from the start. The paper calls it <strong>local and global consistency</strong>.</p>

<p><strong>You have seen this idea before.</strong> In <a href="#link-heuristics">rooted PageRank</a> a walker follows random edges, and every now and then jumps back to its starting node. So it explores, but never forgets where it comes from. Label spreading does the same with labels: with weight $\alpha$ the information travels along the edges, with weight $1-\alpha$ it goes back to where the labels are.</p>

<h3>One step by hand</h3>
<p>The example from the notes: a triangle where node 1 has class 1, node 2 has class 2, and node 3 has no label. Every degree is 2, so $S=\tfrac12A$. Take $\alpha=\tfrac12$:</p>
<div class="formula">$$Y=\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix}\qquad F_1=\tfrac12\cdot\underbrace{\tfrac12\begin{bmatrix}0&1\\1&0\\1&1\end{bmatrix}}_{SY}+\tfrac12\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix}=\begin{bmatrix}0.5&0.25\\0.25&0.5\\0.25&0.25\end{bmatrix}$$</div>
<p><strong>Follow node 1.</strong> Its neighbours are node 2, which says “class 2”, and node 3, which says nothing yet. Each sends half of its row, so the neighbours say $(0,\tfrac12)$. Its own label is $(1,0)$. Mix them half and half: $\tfrac12(0,\tfrac12)+\tfrac12(1,0)=(0.5,\,0.25)$. Node 1 still prefers class 1, but now it also hears class 2.</p>
<p>Node 3 has no label of its own, so it only gets half of what its neighbours say: $(0.25,0.25)$. It sits exactly in the middle, as symmetry demands.</p>
<div class="fig" id="ls-fig-tri"><div class="figtitle">The triangle from the notes, iterated</div>
  <div class="controls">
    <label>α <input type="range" id="ls-t-a" min="0.05" max="0.95" step="0.05" value="0.5"><output id="ls-t-ao">0.50</output></label>
    <button class="btn" type="button" id="ls-t-step">Step</button>
    <button class="btn ghost" type="button" id="ls-t-run">Run 30 steps</button>
    <button class="btn ghost" type="button" id="ls-t-reset">Reset</button>
  </div>
  <div class="row"><div class="stage" id="ls-t-g"></div><div id="ls-t-m"></div></div>
  <div class="readout" id="ls-t-read"></div>
  <p class="cap">Step from F<sub>0</sub> = Y and watch F<sub>t</sub> approach the closed form F* (right). Node colour shows which class the row prefers. Raise α: the labelled nodes drift further from their own label and closer to their neighbours, and convergence gets slower (the error shrinks like α<sup>t</sup>).</p>
</div>

<h3>What $\alpha$ does</h3>
<p>$\alpha$ is the share of the neighbours, $1-\alpha$ the share of the original label. The last column shows the final scores of node 1 in the triangle, for its own class and for the other one:</p>
<div class="tbl"><table>
<tr><th>$\alpha$</th><th>Behaviour</th><th>Node 1 at the end</th></tr>
<tr><td>$0$</td><td>nothing moves; unlabelled nodes stay at zero. Useless</td><td>$(1,\,0)$</td></tr>
<tr><td>small, such as 0.2</td><td>almost clamping, but soft: you trust the labels</td><td>$(0.82,\,0.09)$</td></tr>
<tr><td>0.5</td><td>labels and neighbours count the same</td><td>$(0.60,\,0.20)$</td></tr>
<tr><td>close to $1$, such as 0.9</td><td>you trust the graph; labels are easily outvoted, and convergence is slower</td><td>$(0.38,\,0.31)$</td></tr>
<tr><td>$1$</td><td>only propagation: nothing calls the nodes back to the labels any more</td><td></td></tr>
</table></div>
<p>As $\alpha$ grows, the two scores get closer: the graph mixes everything, and the label of node 1 matters less. On Cora, going from 0.5 to 0.2 changes almost nothing.</p>

<h3>Why the square roots in $S$?</h3>
<p class="prio know"><b>Know the idea</b> The intuition, no derivation (L6).</p>
<p><strong>The problem.</strong> In real networks a few nodes have a huge degree. Without a correction, a hub would push its whole value along each of its edges, and its opinion would cover everybody else's.</p>
<p><strong>The fix.</strong> Picture each node with its edge stubs, the half-edges that leave it: <span class="hl">its value is split among them</span>, and only a share travels along each edge. So an edge counts less when its endpoints have many other edges:</p>
<div class="formula">$$S=D^{-1/2}AD^{-1/2},\qquad S_{uv}=\frac{A_{uv}}{\sqrt{K(u)\,K(v)}}$$</div>
<p>The left form is the same thing for the whole matrix. For example, an edge between two nodes of degree 4 has weight $\frac{1}{\sqrt{4\cdot4}}=\frac14$. An edge between a node of degree 4 and a hub of degree 100 has weight $\frac1{\sqrt{400}}=\frac1{20}$, five times less.</p>
<p><strong>Why a square root?</strong> The correction is divided between the two endpoints, so the formula treats them in the same way and $S$ is symmetric.</p>
<div class="warn box"><div class="lbl">Watch out: S does not take averages</div><p>The rows of $P=D^{-1}A$ (label propagation) sum to 1. The rows of $S$ do not: on the path $a-b-c$ they sum to $0.71,\ 1.41,\ 0.71$. This is easy to get wrong. What $S$ and $P$ share is the <strong>eigenvalues</strong>. They are never larger than 1 in absolute value, so multiplying by $S$ many times cannot make the scores explode. That is all we need for convergence.</p></div>

<h2>It can overrule a wrong label</h2>
<p class="prio know"><b>Know the idea</b> The reason label spreading exists: labelling errors, above all near the border between two classes (L6).</p>
<p>Real labels contain mistakes. Under clamping, a mistake is re-imposed at every step and keeps misleading its neighbours. Here the label only pulls with strength $1-\alpha$, so if the whole neighbourhood disagrees, the neighbourhood can win.</p>
<p><strong>Example.</strong> Five nodes, all linked to each other. Four are labelled B, correctly. The fifth is labelled A by mistake. Its final scores (for A, for B) depend on $\alpha$:</p>
<div class="tbl"><table>
<tr><th>$\alpha$</th><th>Score A</th><th>Score B</th><th>Result</th></tr>
<tr><td>0.2</td><td>0.81</td><td>0.19</td><td>keeps the wrong label</td></tr>
<tr><td>0.5</td><td>0.56</td><td>0.44</td><td>keeps it, but only just</td></tr>
<tr><td>0.8</td><td>0.33</td><td>0.67</td><td><strong>corrected</strong> to B</td></tr>
</table></div>
<p>Label propagation would keep A forever. The figure shows the same effect on a larger graph.</p>
<div class="fig wide" id="ls-fig-noisy"><div class="figtitle">One wrong label: propagation vs spreading</div>
  <div class="controls">
    <label>α (spreading) <input type="range" id="ls-n-a" min="0.05" max="0.99" step="0.01" value="0.5"><output id="ls-n-ao">0.50</output></label>
    <label><input type="checkbox" id="ls-n-noise" checked> node 6 carries a wrong label</label>
  </div>
  <div class="row"><div><div class="mono">label propagation (clamped)</div><div class="stage" id="ls-n-l"></div></div><div><div class="mono">label spreading (soft labels)</div><div class="stage" id="ls-n-r"></div></div></div>
  <div class="readout" id="ls-n-read"></div>
  <p class="cap">Two communities (true classes: left = A, right = B). Ringed nodes are labelled, the badge shows the given label. Node 6 sits in community A but is labelled B. Left: label propagation, clamped, so node 6 stays B regardless and drags its neighbour 3 along. Right: label spreading. Slide α up: around α ≈ 0.8 the neighbourhood overrules the wrong label and every node is classified correctly. Then untick the box and set α = 0.99: class A now has four labels against three, and spreading over-smooths, flipping seven B nodes to A. ✗ marks a misclassified node.</p>
</div>
<details class="think"><summary><span>The code, and a trap with library names</span></summary><div>
<pre><code>S   = D^(-1/2) A D^(-1/2)                  # normalised adjacency
F_0 = Y
repeat
    F_(t+1) = alpha * S F_t + (1 - alpha) * Y      # alpha in (0, 1)
until convergence, or d(F_(t+1), F_t) &lt;= eps
y_u = argmax_c F*_uc</code></pre>
<pre><code>import numpy as np
d = A.sum(1); s = 1 / np.sqrt(d)
S = s[:, None] * A * s[None, :]                       # D^-1/2 A D^-1/2
Y = np.zeros((n, C)); Y[train_idx, y[train_idx]] = 1  # one-hot labels, zero rows elsewhere
F = Y.copy()
for _ in range(50):
    F = alpha * S @ F + (1 - alpha) * Y
# closed form: F = (1 - alpha) * np.linalg.solve(np.eye(n) - alpha * S, Y)
pred = F.argmax(1)

# PyTorch Geometric: its LabelPropagation layer is this update rule (Zhou-style normalisation)
from torch_geometric.nn import LabelPropagation
out = LabelPropagation(num_layers=50, alpha=0.9)(data.y, data.edge_index, mask=data.train_mask)</code></pre>
<p><strong>Libraries mix the names.</strong> PyG's <code>LabelPropagation</code> implements the <em>spreading</em> rule above. scikit-learn has both <code>LabelPropagation</code> (hard clamping) and <code>LabelSpreading</code> (with the same <code>alpha</code>). When you report results, say which update rule you ran.</p>
</div></details>

<h2>Where it stops, and what it minimises</h2>
<p class="prio core"><b>Core</b> The two roads and the reading of the loss. The algebra is “know the idea” (L6).</p>
<p>As with label propagation, two roads lead to the same place. Label propagation went from a loss to an algorithm. Label spreading goes the other way: we have the algorithm, and now ask where it stops and what it was minimising.</p>
<p><strong>Road 1: run it forever.</strong> The scores converge to</p>
<div class="formula">$$\boxed{\;F^*=(1-\alpha)(I-\alpha S)^{-1}Y\;}$$</div>
<p><strong>What it says.</strong> The inverse looks cryptic, but it is the geometric series of the <a href="#label-prop">previous page</a>, $1+x+x^2+\dots=\frac1{1-x}$, written for matrices. Open it up:</p>
<div class="formula">$$F^*=(1-\alpha)\big(\,Y+\alpha\,SY+\alpha^2S^2Y+\alpha^3S^3Y+\dots\big)$$</div>
<p>$Y$ is my own label. $SY$ is what the labels say after one step along the edges, $S^2Y$ after two steps, and so on. Each extra step costs a factor $\alpha$. So <span class="hl">the final score adds up the labels found at every distance, and far ones count less</span>. The factor $1-\alpha$ in front only keeps the scale. In the triangle with $\alpha=\tfrac12$ the final rows are $(\tfrac35,\tfrac15)$, $(\tfrac15,\tfrac35)$ and $(\tfrac15,\tfrac15)$: nodes 1 and 2 keep their label, and node 3 is a tie, which is the honest answer.</p>
<p><strong>Why it converges.</strong> Each step multiplies the past by $\alpha S$, whose eigenvalues are all smaller than 1 in absolute value, so the past fades. It works on <em>every</em> graph. Label propagation needed a label in each component; here $\alpha<1$ is enough. (A component without labels just ends at zero and gets no prediction.)</p>
<details class="think"><summary><span>The proof</span></summary><div>
<p>Unroll the iteration from $F_0=Y$:</p>
<div class="formula">$$F_t=(\alpha S)^tY+(1-\alpha)\sum_{i=0}^{t-1}(\alpha S)^iY$$</div>
<p>$S=D^{1/2}PD^{-1/2}$ is similar to the row-stochastic matrix $P=D^{-1}A$, so they have the same eigenvalues, all in $[-1,1]$. Hence $\rho(\alpha S)\le\alpha<1$. The first term vanishes, and the geometric series of matrices from the <a href="#label-prop">previous page</a> gives $\sum_{i\ge0}(\alpha S)^i=(I-\alpha S)^{-1}$.</p>
</div></details>
<p><strong>Road 2: minimise a loss.</strong> What was the algorithm trying to achieve? Two things at once: agree with the neighbours, and stay close to the given labels. As a loss:</p>
<div class="formula">$$\mathcal{L}(F)=\frac12\Bigg(\underbrace{\sum_{u,v}A_{uv}\Big\lVert\frac{F_u}{\sqrt{K(u)}}-\frac{F_v}{\sqrt{K(v)}}\Big\rVert^2}_{\text{neighbours should agree}}+\mu\underbrace{\sum_{u}\lVert F_u-Y_u\rVert^2}_{\text{stay close to the labels}}\Bigg)\qquad(●1)$$</div>
<p>Its minimum is the same $F^*$. $F_u$ is the row of node $u$, and $\lVert\cdot\rVert^2$ is the squared distance between two rows.</p>
<ul>
<li><strong>First term, a price on disagreement.</strong> It is the energy of the previous page: every edge pays for the difference between its two ends. The only new thing is that each value is first split among the edges of its node. Remove the square roots and you are back to the usual energy.</li>
<li><strong>Second term, a price on leaving your label.</strong> This is the supervised part. In label propagation, changing a label was forbidden. Here it is allowed, and you pay for it. That is exactly what “no clamping” means.</li>
</ul>
<p><strong>The number $\mu$ is the price of leaving the label.</strong> Take the smallest case: one node with label 1, whose neighbours all say 0. If it takes the value $f$, it pays $f^2$ for disagreeing with them and $\mu(f-1)^2$ for leaving its label. The cheapest value is $f=\frac{\mu}{1+\mu}$:</p>
<ul>
<li>with $\mu=1$, $f=0.5$: a compromise;</li>
<li>with $\mu=4$, $f=0.8$: leaving is expensive, so it stays near its label;</li>
<li>with $\mu$ near 0, $f$ is near 0: leaving is free, so it follows the neighbours.</li>
</ul>
<p>So $\mu$ and $\alpha$ are the same knob, turned in opposite directions: $\alpha=\frac{1}{1+\mu}$. Large $\mu$ → small $\alpha$ → trust the labels. Small $\mu$ → $\alpha$ near 1 → trust the graph.</p>
<details class="think"><summary><span>The matrix form, the derivation, and a missing factor of 2</span></summary><div>
<p><strong>Matrix form.</strong> The first term, with its $\frac12$, is $\mathrm{tr}(F^\top(I-S)F)$. The trace adds up the energies of the columns, one per class. The matrix $I-S=D^{-1/2}LD^{-1/2}$ is the <strong>normalised Laplacian</strong>: it plays here the role that $L$ played on the previous page.</p>
<p><strong>Derivation.</strong> Set the derivative to zero:</p>
<div class="formula">$$\frac{\partial\mathcal{L}}{\partial F}=F-SF+\mu(F-Y)=0\ \Longrightarrow\ F-\frac{1}{1+\mu}SF-\frac{\mu}{1+\mu}Y=0$$</div>
<p>Name $\alpha=\frac1{1+\mu}$, so $1-\alpha=\frac{\mu}{1+\mu}$, and you get $(I-\alpha S)F=(1-\alpha)Y$: the same formula as Road 1.</p>
<p>A careful derivative of ●1 gives $2(I-S)F$ for the first term, hence $\alpha=\frac{2}{2+\mu}$. The paper and the notes skip this constant. It only rescales $\mu$: the family of solutions is the same.</p>
</div></details>
<div class="fig wide" id="ls-fig-trade"><div class="figtitle">α trades fit against smoothness</div>
  <div class="controls">
    <label>α <input type="range" id="ls-o-a" min="0.01" max="0.99" step="0.01" value="0.5"><output id="ls-o-ao">0.50</output></label>
  </div>
  <div class="row"><div class="stage" id="ls-o-g"></div><div class="stage" id="ls-o-p"></div></div>
  <div class="readout" id="ls-o-read"></div>
  <p class="cap">Two triangles joined by one edge; node 1 is labelled A, node 6 is labelled B. Badges show each node's share of class B in F*. The plot evaluates the two terms of the loss at the closed-form solution for every α. Small α: F* ≈ Y, the fit term is 0 but the labelling is jagged. α near 1: F* becomes perfectly smooth (proportional to √degree on every node), the fit term is large, and the class contrast fades.</p>
</div>

<h2>Manifolds: the idea behind “close”</h2>
<p class="prio core"><b>Core</b> The intuition, with several examples. The formal definition is less important, so it is folded (L7).</p>
<p>So far the graph was given. Now the data are just points, for example photos, and nobody tells us which ones are linked. We want to say “close points have similar labels”. But <strong>what does “close” mean?</strong> Manifolds are the answer to this question.</p>
<h3>Two ways to measure a distance</h3>
<p>Think of two cities on the Earth. You can measure the distance in two ways: through a straight tunnel in the ground, or along the surface, as you really travel.</p>
<div class="tbl"><table>
<tr><th>The two cities</th><th>Along the surface</th><th>Straight tunnel</th></tr>
<tr><td>near each other</td><td>100 km</td><td>100 km, only about 1 metre less</td></tr>
<tr><td>on opposite sides</td><td>about 20,000 km</td><td>about 12,700 km</td></tr>
</table></div>
<p>For near cities the two distances are almost the same. For far cities the tunnel gives a wrong idea: nobody can travel there. The surface of the Earth is a <strong>manifold</strong>, and this is its key property: <span class="hl">a small enough piece of it looks flat</span>, even if the whole is curved. This is why every city map is flat. So:</p>
<ul>
<li><strong>nearby</strong>, ordinary straight distance can be trusted;</li>
<li><strong>far away</strong>, it cannot: you must travel along the surface.</li>
</ul>
<h3>Why data are like this</h3>
<p>Take photos of a cup, 64×64 pixels each. A photo is a list of 4096 numbers, so it is a point in a space with $d=4096$ dimensions. But suppose you only turn the cup and move the lamp. Two knobs decide everything. The photos cannot be anywhere in the big space: they fill a thin, curved surface with 2 dimensions. A photo made of random pixels is also a point of that space, but it is not on the surface.</p>
<p>That surface is the manifold of the data. Its dimension $m$ is the number of knobs, and it is much smaller than $d$. Your eyes do something similar: they receive a huge amount of signal, yet to recognise a face you use a few features, such as its shape.</p>
<div class="tbl"><table>
<tr><th>Manifold</th><th>Lives in dimension $d$</th><th>Its own dimension $m$</th></tr>
<tr><td>a spiral drawn on paper</td><td>2</td><td>1: forward or backward</td></tr>
<tr><td>the surface of the Earth</td><td>3</td><td>2: latitude and longitude</td></tr>
<tr><td>the photos of the cup</td><td>4096</td><td>2: rotation and lamp</td></tr>
</table></div>
<p>In the figure, the points lie on a spiral. Two points on neighbouring turns are close through the empty space, but far if you walk along the spiral. At the start, A and B are $0.63$ apart in a straight line and $5.93$ along the spiral.</p>
<div class="fig" id="ls-fig-man"><div class="figtitle">Distance along the manifold vs straight through space</div>
  <div class="controls">
    <label>position of B <input type="range" id="ls-m-b" min="1" max="49" step="1" value="31"><output id="ls-m-bo">31</output></label>
    <label>graph: k nearest neighbours <input type="range" id="ls-m-k" min="2" max="8" step="1" value="3"><output id="ls-m-ko">3</output></label>
  </div>
  <div class="stage" id="ls-m-stage"></div>
  <div class="readout" id="ls-m-read"></div>
  <p class="cap">A spiral is a 1-dimensional manifold in the plane. The dashed line is the Euclidean distance from A to B; the highlighted path is the shortest path in the kNN graph. The strip underneath is a chart: it unrolls the spiral onto an interval of ℝ. With small k the graph distance matches the length along the curve. From k = 4 edges start to jump between turns and the graph "short-circuits" the manifold: the graph stops being a good approximation.</p>
</div>
<h3>From the manifold to a graph</h3>
<p>Machine learning adds one belief, the <strong>smoothness assumption</strong>: two points that are close <em>along the manifold</em> should have similar labels.</p>
<p>There is a problem: we never see the manifold, only some points on it. But we know that short straight distances can be trusted. So <strong>join each point only to its nearest neighbours</strong>. Each edge is a short, safe step, and a long trip is a chain of short steps that stays on the surface. <span class="hl">The graph is our stand-in for the unknown manifold</span>, and that is all you need for the next section.</p>
<details class="think"><summary><span>The formal definition (optional)</span></summary><div>
<p>A topological space $\mathcal{M}$ is a <strong>topological manifold of dimension $m$</strong> if it is</p>
<ol>
<li><strong>Hausdorff</strong>: distinct points have disjoint neighbourhoods.</li>
<li><strong>Second-countable</strong>: its topology has a countable base.</li>
<li><strong>Locally Euclidean</strong>: every $p\in\mathcal{M}$ has an open neighbourhood $U$ and a <strong>homeomorphism</strong> $\varphi:U\to V$ (a continuous bijection with continuous inverse) onto an open set $V\subseteq\mathbb{R}^m$. The pair $(U,\varphi)$ is a <strong>coordinate chart</strong>: the city map.</li>
</ol>
<p>Condition 3 is the real content. The first two only exclude strange spaces, such as the “line with two origins” (not Hausdorff) and the “long line” (not second-countable). Every subset of $\mathbb{R}^d$ satisfies them automatically, so for data you can ignore them.</p>
</div></details>

<h2>Manifold regularisation: learn a function</h2>
<p class="prio core"><b>Core</b> The three requests, and the graph standing in for the manifold (L7).</p>
<div class="box"><div class="lbl">Manifold regularisation in three lines</div><ol>
<li><strong>Start:</strong> points with features, a few of them labelled. Join near points into a graph.</li>
<li><strong>Search:</strong> look for a function $f(x)$ that fits the known labels, is simple, and does not change much along the edges of the graph.</li>
<li><strong>Use it:</strong> for any point $x$, old or new, compute $f(x)$. Its sign is the class.</li>
</ol><p>So the smoothness idea is the same as before, but you get a <em>function</em> in place of a table, and new points are no problem.</p></div>
<p><strong>Why a function solves the second problem.</strong> A table has rows only for the nodes it knows. A function is a rule: $f(x)=2x-1$ gives an answer for $x=0.7$ even if nobody has ever seen $0.7$. So we stop asking for a table and look for a rule.</p>

<h3>Three requests</h3>
<p>Which function do we want? We ask for three things. For each one, look at what goes wrong without it. Labels are $+1$ and $-1$.</p>
<p><strong>1. Fit the known labels.</strong> Without this request, $f(x)=0$ everywhere would be perfect. This is the ordinary supervised loss, computed on the $\ell$ labelled points.</p>
<p><strong>2. Be simple.</strong> With only two labelled points, thousands of functions fit both perfectly, and many of them jump up and down wildly in between. Such a function has memorised the labels and will be wrong on new points. This is <strong>overfitting</strong>. To avoid it, we add a price on complexity. For a line $f(x)=wx+b$, complexity is the size of $w$: with $w=1$, moving $x$ by $0.01$ changes the answer by $0.01$; with $w=100$, it changes the answer by $1$. So a small $w$ means a calm function. This is the usual penalty on large weights.</p>
<p><strong>3. Change slowly between close points.</strong> Many calm functions are still left. This request chooses among them, and it is the new one. Every edge of the graph pays the squared difference of $f$ at its two ends:</p>
<div class="tbl"><table>
<tr><th>Where does $f$ change sign?</th><th>$f$ at two linked points</th><th>The edge pays</th></tr>
<tr><td>somewhere else</td><td>$0.9$ and $0.8$</td><td>$(0.9-0.8)^2=0.01$</td></tr>
<tr><td>between them, in the middle of a crowd</td><td>$0.9$ and $-0.8$</td><td>$(0.9+0.8)^2=2.89$</td></tr>
<tr><td>in an empty gap between two crowds</td><td>no edge crosses the gap</td><td>nothing</td></tr>
</table></div>
<p>A change inside a crowd is expensive, and a change in empty space is free. So <span class="hl">the boundary between the classes moves to the empty space between the crowds</span>. This is how unlabelled points help: they have no label, but they show where the crowds are.</p>

<h3>The three requests as one loss</h3>
<p>“Regulariser” is the name for a term that states a preference and does not look at the labels. Requests 2 and 3 are both regularisers:</p>
<div class="formula">$$\min_{f\in\mathcal{H}}\ \underbrace{\frac1\ell\sum_{u=1}^{\ell}\mathcal{L}_S\big(f(x_u),y_u\big)}_{\text{1. fit the labels}}+\underbrace{\gamma_A\lVert f\rVert^2_{\mathcal{H}}}_{\text{2. be simple}}+\underbrace{\frac{\gamma_I}{n^2}\,\mathbf f^\top L\,\mathbf f}_{\text{3. be smooth on the graph}}\qquad(●2)$$</div>
<ul>
<li><strong>Term 1</strong> is the average error on the $\ell$ labelled points. $\mathcal{L}_S$ is the loss you choose, for example the squared error.</li>
<li><strong>Term 2</strong> is the <strong>ambient</strong> regulariser. $\lVert f\rVert^2_{\mathcal{H}}$ is one number that says how complex $f$ is. “Ambient” means in the whole space, also where there are no data.</li>
<li><strong>Term 3</strong> is the <strong>intrinsic</strong> regulariser. “Intrinsic” means along the manifold. $\mathbf f=[f(x_1),\dots,f(x_n)]^\top$ is the list of the values of $f$ on all the $n=\ell+u$ points: $\ell$ labelled and $u$ unlabelled. $\mathbf f^\top L\,\mathbf f$ is the energy you already know. Dividing by $n^2$, the number of pairs, keeps the scale the same when there are more points.</li>
</ul>
<p>In theory, term 3 should be a smoothness $\lVert f\rVert^2_I$ measured on the manifold itself. We do not know the manifold, so the graph and its Laplacian take its place.</p>
<p><strong>The two knobs.</strong> $\gamma_A$ and $\gamma_I$ say how much requests 2 and 3 count.</p>
<div class="tbl"><table>
<tr><th></th><th>At zero</th><th>Very large</th></tr>
<tr><td>$\gamma_A$ (simple)</td><td>$f$ is free to be wild away from the data</td><td>$f$ becomes flat, close to 0 everywhere, and ignores the labels</td></tr>
<tr><td>$\gamma_I$ (smooth)</td><td>the unlabelled points do not count: ordinary supervised learning</td><td>$f$ is almost constant on each connected piece of the graph</td></tr>
</table></div>
<p>$\mathcal{H}$ is the <strong>hypothesis space</strong>: all the functions your model can produce. In logistic regression each choice of weights is one function, and $\mathcal{H}$ is all of them. So “$\min_{f\in\mathcal{H}}$” means: among all those functions, take the one with the lowest total price.</p>
<p>A memory trick: this method (2006) and <a href="#embed-factor">Laplacian Eigenmaps</a> share an author, Belkin, who puts the same smoothness term everywhere.</p>
<details class="think"><summary><span>Isn't the third term enough? Why keep the second?</span></summary><div><p>$\mathbf f^\top L\mathbf f$ only looks at $f$ <em>on the data points</em>. Between them $f$ could do anything. The second term keeps $f$ simple everywhere, which is what makes it safe to evaluate at a new point.</p></div></details>

<h3>What does the function look like?</h3>
<p class="prio know"><b>Know the idea</b> This part is abstract. Keep the two sentences in bold about the kernel and the sum of bumps (L7).</p>
<p>We still have to choose the family $\mathcal{H}$. Straight lines are too simple: they cannot follow a curved gap. The choice here is a family built from a <strong>kernel</strong>.</p>
<p><strong>A kernel is a similarity.</strong> $K(x,x')$ is large when the two points are alike. The usual choice is the Gaussian kernel $e^{-\lVert x-x'\rVert^2/2\sigma^2}$. Seen from $x$, it is a bump: 1 at $x$ itself, and close to 0 far away.</p>
<p><strong>The best $f$ is a weighted sum of bumps</strong>, one on each data point, labelled or not:</p>
<div class="formula">$$f^*(x)=\sum_{i=1}^{n}\alpha_i\,K(x_i,x)$$</div>
<p>This is the <strong>representer theorem</strong>. It turns “search among infinitely many functions” into “find $n$ numbers $\alpha_i$”.</p>
<p><strong>Picture a lamp on every data point.</strong> $K(x_i,x)$ is how much light from lamp $i$ reaches the place $x$. $\alpha_i$ is how strong the lamp is, positive for one class and negative for the other. To classify $x$, stand there and add up the light.</p>
<p><strong>Example</strong> on a line, with $\sigma=1$. There is a lamp of strength $+1$ at position $0$ and one of strength $-1$ at position $2$. Stand at $x=0.5$. The first lamp gives $e^{-0.5^2/2}\approx0.88$, the second gives $-e^{-1.5^2/2}\approx-0.32$. The sum is $f(0.5)\approx0.56$, which is positive, so the class is $+1$.</p>
<p>No data point was at $0.5$. This shows why a new point is no problem: you can stand anywhere. The unlabelled points help twice: they carry lamps, and they are nodes of the graph that keeps $f$ smooth.</p>
<details class="think"><summary><span>The words behind it: Hilbert space, RKHS, positive semi-definite</span></summary><div>
<p>For $\lVert f\rVert_{\mathcal{H}}$ to make sense, functions must live in a space with an inner product $\langle f,g\rangle$: a <strong>Hilbert space</strong> whose elements are functions $f:\mathcal{X}\to\mathbb{R}$. A <strong>reproducing kernel Hilbert space (RKHS)</strong> is one built from a kernel.</p>
<p>A kernel must be symmetric, continuous and <strong>positive semi-definite</strong>: every matrix $K_{ij}=K(x_i,x_j)$ has non-negative eigenvalues. That guarantees it behaves like a dot product $\langle\phi(x),\phi(x')\rangle$ in some feature space, possibly infinite-dimensional. Kernel SVMs and kernel ridge regression rest on the same idea.</p>
<p>With the matrix $K$, the values on the data are $\mathbf f=K\alpha$ and the norm is $\lVert f\rVert^2_{\mathcal{H}}=\alpha^\top K\alpha$. So ●2 becomes a problem in $\alpha$ alone:</p>
<div class="formula">$$\min_\alpha\ \frac1\ell\sum_{u=1}^{\ell}\mathcal{L}_S\big((K\alpha)_u,y_u\big)+\gamma_A\,\alpha^\top K\alpha+\frac{\gamma_I}{n^2}\,\alpha^\top KLK\alpha$$</div>
</div></details>
<div class="warn box"><div class="lbl">Same letter, different meaning</div><p>These $\alpha_i$ are the weights of the bumps. They have nothing to do with the $\alpha$ of label spreading.</p></div>

<h2>LapRLS and LapSVM: the two usable versions</h2>
<p class="prio core"><b>Core</b> That the method is <strong>inductive</strong>, and that the two versions differ only in $\alpha_i$. For the closed form, know what each ingredient is (L7).</p>
<p>The road so far is “specify, specify, specify”: a general loss → a graph instead of the manifold → a kernel. One choice is left, the supervised loss. It gives the two methods their names: regularised least squares (RLS) and support vector machine (SVM), with “Lap” for the Laplacian.</p>
<div class="tbl"><table>
<tr><th></th><th>LapRLS</th><th>LapSVM</th></tr>
<tr><td>Supervised loss $\mathcal{L}_S$</td><td>squared error</td><td>hinge, $\max(0,\,1-y_uf(x_u))$</td></tr>
<tr><td>How you get the $\alpha_i$</td><td>solve one linear system</td><td>an SVM solver, with a modified kernel matrix</td></tr>
<tr><td>Final classifier</td><td colspan="2">the same: $f(x)=\sum_i\alpha_iK(x_i,x)$, and the sign of $f(x)$ is the class</td></tr>
</table></div>
<p><strong>The two losses in words.</strong> The squared error wants $f(x_u)$ to be exactly $+1$ or $-1$, and punishes any distance from it, even a point that is “too correct”. The hinge loss only wants the point on the right side with some margin, $y_uf(x_u)\ge1$; after that it costs nothing. For example, with $y_u=1$ and $f(x_u)=3$ the squared error is $4$ and the hinge loss is $0$.</p>
<p><strong>The solution of LapRLS.</strong> With the squared error, the best strengths of all the lamps come from one linear system:</p>
<div class="formula">$$\alpha^*=\Big(JK+\gamma_A\ell\,I+\frac{\gamma_I\,\ell}{n^2}\,LK\Big)^{-1}y$$</div>
<p>You do not need to derive it. Recognise the three requests, one in each piece of the bracket:</p>
<div class="tbl"><table>
<tr><th>Piece</th><th>Request</th><th>What is inside</th></tr>
<tr><td>$JK$</td><td>1. fit the labels</td><td>$K$ is the matrix of similarities between all the points. $J$ is diagonal, with 1 for a labelled point and 0 for the others, so that only labelled points are checked</td></tr>
<tr><td>$\gamma_A\ell\,I$</td><td>2. be simple</td><td>the usual term of regularised least squares. A larger $\gamma_A$ pulls the $\alpha_i$ towards 0</td></tr>
<tr><td>$\frac{\gamma_I\ell}{n^2}LK$</td><td>3. be smooth on the graph</td><td>$L$ is the graph Laplacian: the only place where the graph enters</td></tr>
</table></div>
<p>$y$ holds the labels: $\pm1$, and 0 where unknown.</p>
<details class="think"><summary><span>Where it comes from, and what happens with $\gamma_I=0$</span></summary><div>
<div class="formula">$$\min_\alpha\ \frac1\ell(y-JK\alpha)^\top(y-JK\alpha)+\gamma_A\,\alpha^\top K\alpha+\frac{\gamma_I}{n^2}\,\alpha^\top KLK\alpha$$</div>
<p>The gradient is zero when $K\big[-\tfrac1\ell(y-JK\alpha)+\gamma_A\alpha+\tfrac{\gamma_I}{n^2}LK\alpha\big]=0$. Drop the leading $K$, multiply by $\ell$, and solve for $\alpha$. (The notes write $Jy$ on the right; $y$ is already zero on the unlabelled rows, so $Jy=y$.)</p>
<p>Set $\gamma_I=0$: an unlabelled row reads $\gamma_A\ell\,\alpha_i=0$, so $\alpha_i=0$. The unlabelled points drop out, and you are left with ordinary regularised least squares. They matter <em>only</em> through the graph.</p>
</div></details>
<p><strong>Why it is inductive.</strong> The $\alpha_i$ are computed once. For a new point $z$ you only compute its similarities $K(x_i,z)$ and sum. The graph is not rebuilt. Try it: click anywhere in the figure.</p>
<div class="fig" id="ls-fig-lap"><div class="figtitle">LapRLS on two moons</div>
  <div class="controls">
    <label>γ<sub>A</sub> <input type="range" id="ls-l-ga" min="-3" max="0" step="0.1" value="-1.5"><output id="ls-l-gao">0.032</output></label>
    <label>γ<sub>I</sub> <input type="range" id="ls-l-gi" min="-2" max="4" step="0.25" value="-2"><output id="ls-l-gio">0</output></label>
    <label><input type="checkbox" id="ls-l-edges"> show graph</label>
  </div>
  <div class="stage" id="ls-l-stage"></div>
  <div class="readout" id="ls-l-read"></div>
  <p class="cap">50 points, 2 labelled (ringed). Background colour is the sign and size of f(x) on a grid; the solid line is the decision boundary f = 0. With γ<sub>I</sub> = 0 (slider at the far left) this is plain RLS: the boundary is the bisector of the two labelled points and cuts the moons. Raise γ<sub>I</sub> to 10<sup>3</sup>–10<sup>4</sup>: the boundary bends into the gap between the moons. Click anywhere to drop a new point: f is evaluated there directly, without rebuilding anything. That is what inductive means.</p>
</div>

<h2>The three methods side by side</h2>
<div class="tbl"><table>
<tr><th></th><th>Label propagation</th><th>Label spreading</th><th>Manifold regularisation</th></tr>
<tr><td>Known labels are…</td><td>clamped</td><td>a soft pull, strength $1-\alpha$</td><td>a loss (squared or hinge)</td></tr>
<tr><td>Can overrule a wrong label</td><td class="no">no</td><td class="yes">yes</td><td class="yes">partly</td></tr>
<tr><td>Smoothness</td><td>$f^\top Lf$</td><td>$\mathrm{tr}(F^\top(I-S)F)$: the same idea, normalised by the degrees</td><td>$\mathbf f^\top L\mathbf f$, plus “not too complex”</td></tr>
<tr><td>Solution</td><td>$(D_{UU}-A_{UU})^{-1}A_{UL}y_L$</td><td>$(1-\alpha)(I-\alpha S)^{-1}Y$</td><td>$\alpha^*$ above</td></tr>
<tr><td>You end up with</td><td>a table</td><td>a table</td><td>a <strong>function</strong></td></tr>
<tr><td>New node?</td><td class="no">no (transductive)</td><td class="no">no (transductive)</td><td class="yes">yes (inductive)</td></tr>
</table></div>
<p><strong>What comes next.</strong> A table cannot handle a new node, but propagating is still a good idea. So instead of a fixed averaging rule, <em>learn how to propagate</em>. The learned rule then applies to any node linked to the graph. That is a <a href="#gnn-basics">graph neural network</a>.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Label propagation clamps the labels, so it cannot correct a wrong one. Label spreading mixes, at every step, the neighbours’ scores with weight $\alpha$ and the original label with weight $1-\alpha$. It uses the symmetric normalisation so that hubs do not dominate. It converges because the eigenvalues of $\alpha S$ are below 1, and its limit minimises a smoothness term plus a term that keeps you near the labels. Both methods give a table, so they are transductive. Manifold regularisation learns a function instead: fit the labels, stay simple, and vary slowly along the data. The manifold is unknown, so a graph and its Laplacian replace it. The solution is a weighted sum of kernels on the data points, so it works on new points.”</p></div>

<details class="think"><summary><span>Slips in the handwritten notes on these topics</span></summary><div><ul>
<li>The notes write $D^{-1/2}=\mathrm{diag}(1/K(1),\dots)$. The entries are $1/\sqrt{K(u)}$.</li>
<li>The first term of the unrolled iteration is written $(\alpha S)^{t-1}Y$. Starting from $F_0=Y$ it is $(\alpha S)^tY$. Both vanish, so the limit is the same.</li>
</ul></div></details>

<h2>Papers from the exam list</h2>
<div class="paper"><b>Learning with Local and Global Consistency</b><div class="who">Dengyong Zhou, Olivier Bousquet, Thomas Navin Lal, Jason Weston, Bernhard Schölkopf · NIPS 2003 (proceedings 2004)</div>
<p class="note">Introduces label spreading: the iteration $F\leftarrow\alpha SF+(1-\alpha)Y$ with the symmetric normalisation, its closed form, and the regularisation framework (smoothness + fitting) that it minimises, exactly as derived above. The paper builds the graph with a Gaussian kernel on feature vectors and evaluates on toy two-moons data, digit recognition and text classification. Implementing it: code the iteration and the closed form, then compare against label propagation on the same graphs (feature-built kNN graphs and citation graphs such as Cora), varying α and the label rate, and add label noise to test the robustness claim.</p></div>
<div class="paper"><b>Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples</b><div class="who">Mikhail Belkin, Partha Niyogi, Vikas Sindhwani · JMLR 2006</div>
<p class="note">Defines the ambient + intrinsic regularisation framework, proves a representer theorem for it, and derives LapRLS and LapSVM. Because the result is a kernel expansion, the classifier is inductive, which is the key difference from the two graph methods above. Experiments include two moons and standard benchmarks such as handwritten digits, spoken letters and text. Implementing it: build the kNN graph Laplacian and Gaussian kernel, solve the LapRLS linear system (and LapSVM with an SVM/QP solver), and study the effect of $\gamma_A$, $\gamma_I$ and the number of labels, including accuracy on held-out points that were never in the graph.</p></div>
`,
  init(root) {
    const { el, color, fmt, la } = MLG;
    const $ = (s) => root.querySelector(s);
    const tok = (n) => color.token(n);
    const clsCol = (c) => tok(c ? '--node' : '--mark');
    const pref = (r) => { const s = r[0] + r[1]; return s > 1e-12 ? (r[1] - r[0]) / s : 0; };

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
    function normAdj(A) { const d = la.degrees(A); return A.map((r, i) => r.map((v, j) => (v ? v / Math.sqrt(d[i] * d[j]) : 0))); }
    function spreadCF(S, Y, a) { const M = S.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) - a * v)); return solve(M, Y.map((r) => r.map((x) => (1 - a) * x))); }
    function harmonic(A, lab) { // clamped GRF closed form, two classes; assumes connected graph
      const n = A.length, d = la.degrees(A), U = [];
      for (let i = 0; i < n; i++) if (!lab.has(i)) U.push(i);
      const M = U.map((i) => U.map((j) => (i === j ? d[i] : 0) - A[i][j]));
      const B = U.map((i) => [0, 1].map((c) => { let s = 0; lab.forEach((cl, l) => { if (cl === c) s += A[i][l]; }); return s; }));
      const X = solve(M, B), F = Array.from({ length: n }, () => [0, 0]);
      U.forEach((u, k) => { F[u] = X[k]; }); lab.forEach((c, l) => { F[l][c] = 1; });
      return F;
    }
    const trSmooth = (S, F) => { let s = 0; for (let i = 0; i < F.length; i++) for (let c = 0; c < 2; c++) { let v = F[i][c]; for (let j = 0; j < F.length; j++) v -= S[i][j] * F[j][c]; s += F[i][c] * v; } return s; };

    // ---------- fig A: the triangle ----------
    (function () {
      const A = [[0, 1, 1], [1, 0, 1], [1, 1, 0]], S = normAdj(A), Y = [[1, 0], [0, 1], [0, 0]];
      const g = MLG.graph($('#ls-t-g'), { nodes: [{ id: 0, label: '1', x: 50, y: 160 }, { id: 1, label: '2', x: 190, y: 160 }, { id: 2, label: '3', x: 120, y: 45 }], edges: [[0, 1], [1, 2], [0, 2]] }, { width: 240, height: 205, r: 18, drag: false, label: 'triangle' });
      const aIn = $('#ls-t-a'), aOut = $('#ls-t-ao'), mats = $('#ls-t-m'), read = $('#ls-t-read');
      let F = Y.map((r) => r.slice()), t = 0, timer = null;
      const wrap = el('div', { class: 'row' }, mats);
      const boxes = ['Y', 'F_t', 'F*'].map((nm) => { const b = el('div', {}, wrap); el('div', { class: 'mono', text: nm }, b); return el('div', {}, b); });
      function draw() {
        const a = +aIn.value; aOut.textContent = a.toFixed(2);
        const Fs = spreadCF(S, Y, a);
        const opt = { rows: ['1', '2', '3'], cols: ['c1', 'c2'], fmt: (x) => x.toFixed(3), heat: true };
        MLG.matrix(boxes[0], Y, { rows: ['1', '2', '3'], cols: ['c1', 'c2'] });
        MLG.matrix(boxes[1], F, opt); MLG.matrix(boxes[2], Fs, opt);
        g.nodeStyle((n, i) => ({ fill: Math.abs(pref(F[i])) < 1e-9 ? tok('--c6') : clsCol(pref(F[i]) > 0 ? 1 : 0), ring: i < 2 }));
        const err = Math.max(...F.map((r, i) => Math.max(Math.abs(r[0] - Fs[i][0]), Math.abs(r[1] - Fs[i][1]))));
        read.textContent = `t = ${t}   α = ${a.toFixed(2)}   max |F_t − F*| = ${err.toExponential(2)}   (bound shrinks like α^t = ${(a ** t).toExponential(1)})\n` +
          `predictions: node 1 → c${F[0][0] >= F[0][1] ? 1 : 2}, node 2 → c${F[1][1] >= F[1][0] ? 2 : 1}, node 3 → ${Math.abs(F[2][0] - F[2][1]) < 1e-12 ? 'tie' : 'c' + (F[2][0] > F[2][1] ? 1 : 2)}`;
      }
      function step() { const a = +aIn.value; const SF = la.mul(S, F); F = SF.map((r, i) => r.map((x, c) => a * x + (1 - a) * Y[i][c])); t++; }
      function stop() { if (timer) { clearInterval(timer); timer = null; } }
      $('#ls-t-step').addEventListener('click', () => { stop(); step(); draw(); });
      $('#ls-t-run').addEventListener('click', () => {
        stop(); let k = 0;
        timer = setInterval(() => { if (!root.contains(read)) { stop(); return; } step(); draw(); if (++k >= 30) stop(); }, 90);
      });
      $('#ls-t-reset').addEventListener('click', () => { stop(); F = Y.map((r) => r.slice()); t = 0; draw(); });
      aIn.addEventListener('input', () => { stop(); F = Y.map((r) => r.slice()); t = 0; draw(); });
      draw();
    })();

    // ---------- fig B: alpha trade-off ----------
    (function () {
      const E = [[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [3, 5], [4, 5]];
      const A = la.adj(6, E), S = normAdj(A), Y = [[1, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1]];
      const pos = [[40, 60], [40, 170], [120, 115], [200, 115], [280, 60], [280, 170]];
      const g = MLG.graph($('#ls-o-g'), { nodes: pos.map((p, i) => ({ id: i, label: String(i + 1), x: p[0], y: p[1] })), edges: E }, { width: 320, height: 220, r: 17, drag: false, label: 'two triangles' });
      const fitT = (F) => F.reduce((s, r, i) => s + (r[0] - Y[i][0]) ** 2 + (r[1] - Y[i][1]) ** 2, 0);
      const curve = []; for (let a = 0.01; a <= 0.9901; a += 0.01) { const F = spreadCF(S, Y, a); curve.push([a, trSmooth(S, F), fitT(F)]); }
      const ymax = Math.ceil(Math.max(...curve.map((c) => Math.max(c[1], c[2]))) * 10) / 10;
      const aIn = $('#ls-o-a'), aOut = $('#ls-o-ao'), read = $('#ls-o-read');
      function draw() {
        const a = +aIn.value; aOut.textContent = a.toFixed(2);
        const F = spreadCF(S, Y, a), sm = trSmooth(S, F), ft = fitT(F);
        g.nodeStyle((n, i) => ({ fill: color.div(pref(F[i])), ring: i === 0 || i === 5, light: Math.abs(pref(F[i])) < 0.5 }));
        g.badges((n, i) => fmt(F[i][1] / (F[i][0] + F[i][1]), 2));
        MLG.plot($('#ls-o-p'), { width: 380, height: 230, x: [0, 1], y: [0, ymax], xlabel: 'α', ylabel: 'loss term at F*', tickFmt: (v) => v.toFixed(1),
          lines: [{ pts: curve.map((c) => [c[0], c[1]]) }, { pts: curve.map((c) => [c[0], c[2]]), color: tok('--mark') }, { pts: [[a, 0], [a, ymax]], color: tok('--line'), dash: '4 4' }],
          points: [{ x: a, y: sm }, { x: a, y: ft, color: tok('--mark') }] });
        const pl = $('#ls-o-p svg');
        const lab1 = el('text', { class: 'p-label', x: 150, y: 26, text: 'smoothness tr(Fᵀ(I−S)F)' }, pl); lab1.style.fill = tok('--node');
        const lab2 = el('text', { class: 'p-label', x: 150, y: 42, text: 'fit ‖F − Y‖²' }, pl); lab2.style.fill = tok('--mark');
        read.textContent = `α = ${a.toFixed(2)}  ⇔  μ = (1−α)/α = ${fmt((1 - a) / a, 2)}\n` +
          `smoothness tr(Fᵀ(I−S)F) = ${fmt(sm, 3)}   fit ‖F − Y‖² = ${fmt(ft, 3)}\n` +
          `F* row of node 1 = (${fmt(F[0][0], 3)}, ${fmt(F[0][1], 3)})   node 6 = (${fmt(F[5][0], 3)}, ${fmt(F[5][1], 3)})`;
      }
      aIn.addEventListener('input', draw); draw();
    })();

    // ---------- fig C: noisy label, propagation vs spreading ----------
    (function () {
      const sb = MLG.samples.sbm({ sizes: [8, 8], pin: 0.45, pout: 0.05, seed: 20 });
      const n = 16, A = la.adj(n, sb.edges.map((e) => [e.s, e.t])), S = normAdj(A), truth = sb.block;
      const nodes = sb.nodes.map((nd) => ({ id: nd.id, label: String(nd.id), x: 15 + nd.x * 410 / 520, y: 10 + nd.y * 280 / 340 }));
      const mk = (id) => MLG.graph($(id), { nodes, edges: sb.edges }, { width: 440, height: 300, r: 14, drag: false, label: 'two communities' });
      const gl = mk('#ls-n-l'), gr = mk('#ls-n-r');
      const aIn = $('#ls-n-a'), aOut = $('#ls-n-ao'), noise = $('#ls-n-noise'), read = $('#ls-n-read');
      const W = 6;
      function paint(g, F, lab) {
        const pred = F.map((r) => (r[1] > r[0] ? 1 : 0));
        g.nodeStyle((nd, i) => ({ fill: clsCol(pred[i]), ring: lab.has(i), label: pred[i] !== truth[i] ? '✗' : String(i) }));
        g.badges((nd, i) => (lab.has(i) ? (lab.get(i) ? 'B' : 'A') + (lab.get(i) !== truth[i] ? '!' : '') : ''));
        g.edgeStyle(() => ({}));
        return pred.filter((p, i) => p !== truth[i]).length;
      }
      function draw() {
        const a = +aIn.value; aOut.textContent = a.toFixed(2);
        const lab = new Map([[0, 0], [1, 0], [2, 0], [W, noise.checked ? 1 : 0], [8, 1], [9, 1], [10, 1]]);
        const Y = Array.from({ length: n }, (_, i) => { const r = [0, 0]; if (lab.has(i)) r[lab.get(i)] = 1; return r; });
        const Fp = harmonic(A, lab), Fs = spreadCF(S, Y, a);
        const ep = paint(gl, Fp, lab), es = paint(gr, Fs, lab);
        read.textContent = `LEFT  label propagation (clamped):  node ${W} → ${Fp[W][1] > Fp[W][0] ? 'B' : 'A'}   misclassified ${ep}/16\n` +
          `RIGHT label spreading, α = ${a.toFixed(2)}:   node ${W} row F* = (${fmt(Fs[W][0], 3)}, ${fmt(Fs[W][1], 3)}) → ${Fs[W][1] > Fs[W][0] ? 'B' : 'A'}   misclassified ${es}/16` +
          (noise.checked && Fs[W][0] > Fs[W][1] ? '   ← the wrong label was corrected' : '');
      }
      aIn.addEventListener('input', draw); noise.addEventListener('input', draw); draw();
    })();

    // ---------- fig D: spiral manifold ----------
    (function () {
      const N = 50, cx = 260, cy = 168, a0 = 15, b0 = 10, th0 = 1.5 * Math.PI, th1 = 4.3 * Math.PI, UNIT = 100;
      const dense = []; let acc = 0, prev = null;
      for (let k = 0; k <= 4000; k++) {
        const th = th0 + (th1 - th0) * k / 4000, r = a0 + b0 * th, p = { x: cx + r * Math.cos(th), y: cy + r * Math.sin(th) };
        if (prev) acc += Math.hypot(p.x - prev.x, p.y - prev.y);
        p.s = acc; dense.push(p); prev = p;
      }
      const total = acc, P = [];
      for (let i = 0, k = 0; i < N; i++) { const target = total * i / (N - 1); while (k < dense.length - 1 && dense[k].s < target) k++; P.push(dense[k]); }
      const D = P.map((p) => P.map((q) => Math.hypot(p.x - q.x, p.y - q.y)));
      const stage = $('#ls-m-stage'), read = $('#ls-m-read'), bIn = $('#ls-m-b'), kIn = $('#ls-m-k');
      const IA = 0;
      function draw() {
        const B = +bIn.value, k = +kIn.value; $('#ls-m-bo').textContent = B; $('#ls-m-ko').textContent = k;
        const nn = D.map((r, i) => r.map((d, j) => [d, j]).filter((x) => x[1] !== i).sort((x, y) => x[0] - y[0]).slice(0, k).map((x) => x[1]));
        const edges = [];
        for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) if (nn[i].includes(j) || nn[j].includes(i)) edges.push([i, j]);
        // Dijkstra from A
        const dist = new Array(N).fill(Infinity), par = new Array(N).fill(-1), done = new Array(N).fill(false); dist[IA] = 0;
        for (let it = 0; it < N; it++) {
          let u = -1; for (let i = 0; i < N; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i;
          done[u] = true;
          edges.forEach(([s, t]) => { const v = s === u ? t : t === u ? s : -1; if (v >= 0 && dist[u] + D[u][v] < dist[v]) { dist[v] = dist[u] + D[u][v]; par[v] = u; } });
        }
        const onPath = new Set(); for (let v = B; par[v] >= 0; v = par[v]) onPath.add(Math.min(v, par[v]) + '-' + Math.max(v, par[v]));
        const shortcuts = edges.filter(([s, t]) => Math.abs(s - t) > 8).length;
        const svg = el('svg', { viewBox: '0 0 520 372', width: 520, role: 'img', 'aria-label': 'spiral manifold' });
        const curve = el('path', { d: dense.filter((_, k2) => k2 % 20 === 0).map((p, k2) => (k2 ? 'L' : 'M') + p.x.toFixed(1) + ',' + p.y.toFixed(1)).join(' ') }, svg);
        curve.style.fill = 'none'; curve.style.stroke = tok('--line'); curve.style.strokeWidth = 7; curve.style.strokeLinecap = 'round';
        edges.forEach(([s, t]) => {
          const hot = onPath.has(s + '-' + t), ln = el('line', { x1: P[s].x, y1: P[s].y, x2: P[t].x, y2: P[t].y }, svg);
          ln.style.stroke = hot ? tok('--mark') : tok('--edge'); ln.style.strokeWidth = hot ? 3.5 : 1.2; ln.style.opacity = hot ? 1 : (Math.abs(s - t) > 8 ? 0.8 : 0.45);
        });
        const eu = el('line', { x1: P[IA].x, y1: P[IA].y, x2: P[B].x, y2: P[B].y, 'stroke-dasharray': '5 5' }, svg);
        eu.style.stroke = tok('--ink'); eu.style.strokeWidth = 1.6;
        P.forEach((p, i) => { const c = el('circle', { cx: p.x, cy: p.y, r: i === IA || i === B ? 7 : 3.5 }, svg); c.style.fill = i === IA ? tok('--mark') : i === B ? tok('--node') : tok('--edge'); c.style.stroke = tok('--surface'); c.style.strokeWidth = 1.5; });
        [[IA, 'A'], [B, 'B']].forEach(([i, t]) => { el('text', { class: 'p-label', x: P[i].x + 9, y: P[i].y - 8, text: t }, svg); });
        // chart strip: arc length coordinate
        const y0 = 334, x0 = 30, x1 = 490, X = (s) => x0 + (x1 - x0) * s / total;
        el('text', { class: 'p-tick', x: x0, y: y0 - 18, text: 'chart φ: spiral → interval of ℝ (arc-length coordinate)' }, svg);
        const ax = el('line', { x1: x0, y1: y0, x2: x1, y2: y0 }, svg); ax.style.stroke = tok('--line'); ax.style.strokeWidth = 7; ax.style.strokeLinecap = 'round';
        const seg = el('line', { x1: X(P[IA].s), y1: y0, x2: X(P[B].s), y2: y0 }, svg); seg.style.stroke = tok('--mark'); seg.style.strokeWidth = 3.5;
        P.forEach((p, i) => { const c = el('circle', { cx: X(p.s), cy: y0, r: i === IA || i === B ? 6 : 2 }, svg); c.style.fill = i === IA ? tok('--mark') : i === B ? tok('--node') : tok('--edge'); });
        el('text', { class: 'p-label', x: X(P[B].s), y: y0 + 22, 'text-anchor': 'middle', text: 'B' }, svg);
        el('text', { class: 'p-label', x: X(P[IA].s), y: y0 + 22, 'text-anchor': 'middle', text: 'A' }, svg);
        stage.innerHTML = ''; stage.appendChild(svg);
        const euc = D[IA][B] / UNIT, geo = dist[B] / UNIT, arc = (P[B].s - P[IA].s) / UNIT;
        read.textContent = `Euclidean |A − B| = ${fmt(euc, 2)}   graph shortest path = ${fmt(geo, 2)}   true length along the spiral = ${fmt(arc, 2)}\n` +
          `kNN graph: ${edges.length} edges, ${shortcuts} jump between turns` + (shortcuts ? '  ← short-circuits: graph distance underestimates the manifold distance' : '  (graph follows the manifold)');
      }
      bIn.addEventListener('input', draw); kIn.addEventListener('input', draw); draw();
    })();

    // ---------- fig E: LapRLS on two moons ----------
    (function () {
      const R = MLG.rng(5), P = [], nh = 25, noise = 0.06;
      for (let i = 0; i < nh; i++) { const t = Math.PI * (i + 0.5) / nh; P.push({ x: Math.cos(t) + R.normal() * noise, y: Math.sin(t) + R.normal() * noise, c: 0 }); }
      for (let i = 0; i < nh; i++) { const t = Math.PI * (i + 0.5) / nh; P.push({ x: 1 - Math.cos(t) + R.normal() * noise, y: 0.5 - Math.sin(t) + R.normal() * noise, c: 1 }); }
      const m = P.length, LAB = [12, 37], l = LAB.length, sK = 0.35;
      const kf = (a, b) => Math.exp(-((a.x - b.x) ** 2 + (a.y - b.y) ** 2) / (2 * sK * sK));
      const K = P.map((a) => P.map((b) => kf(a, b)));
      // 4-NN graph with Gaussian weights (width 0.3)
      const Dd = P.map((a) => P.map((b) => Math.hypot(a.x - b.x, a.y - b.y)));
      const nn = Dd.map((r, i) => r.map((d, j) => [d, j]).filter((x) => x[1] !== i).sort((x, y) => x[0] - y[0]).slice(0, 4).map((x) => x[1]));
      const Wg = la.zeros(m), gEdges = [];
      for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) if (nn[i].includes(j) || nn[j].includes(i)) { Wg[i][j] = Wg[j][i] = Math.exp(-(Dd[i][j] ** 2) / (2 * 0.09)); gEdges.push([i, j]); }
      const dg = la.degrees(Wg), Lap = Wg.map((r, i) => r.map((v, j) => (i === j ? dg[i] : 0) - v)), LK = la.mul(Lap, K);
      const y = P.map((p, i) => (LAB.includes(i) ? (p.c ? 1 : -1) : 0)), J = P.map((_, i) => (LAB.includes(i) ? 1 : 0));
      const SC = 145, WW = 520, HH = 290;
      const sx = (x) => 20 + (x + 1.15) * SC, sy = (yy) => 278 - (yy + 0.6) * SC;
      const ix = (px) => (px - 20) / SC - 1.15, iy = (py) => (278 - py) / SC - 0.6;
      const gaIn = $('#ls-l-ga'), giIn = $('#ls-l-gi'), edIn = $('#ls-l-edges'), stage = $('#ls-l-stage'), read = $('#ls-l-read');
      let probe = null;
      const giVal = () => (+giIn.value <= -2 ? 0 : 10 ** +giIn.value);
      function draw() {
        const gA = 10 ** +gaIn.value, gI = giVal();
        $('#ls-l-gao').textContent = gA < 0.01 ? gA.toFixed(4) : gA.toFixed(3);
        $('#ls-l-gio').textContent = gI === 0 ? '0' : gI >= 100 ? Math.round(gI).toString() : gI.toPrecision(2);
        const M = P.map((_, i) => P.map((_, j) => J[i] * K[i][j] + (i === j ? gA * l : 0) + gI * l / (m * m) * LK[i][j]));
        const alpha = solve(M, y.map((v) => [v])).map((r) => r[0]);
        const f = (z) => { let s = 0; for (let i = 0; i < m; i++) if (alpha[i]) s += alpha[i] * kf(P[i], z); return s; };
        const fx = P.map((p) => f(p)), fs = Math.max(1e-9, ...fx.map(Math.abs));
        const svg = el('svg', { viewBox: `0 0 ${WW} ${HH}`, width: WW, role: 'img', 'aria-label': 'LapRLS decision function' });
        const cs = 10, nx = WW / cs, ny = Math.ceil(HH / cs);
        const G = []; for (let j = 0; j <= ny; j++) { const row = []; for (let i = 0; i <= nx; i++) row.push(f({ x: ix(i * cs), y: iy(j * cs) })); G.push(row); }
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const v = (G[j][i] + G[j][i + 1] + G[j + 1][i] + G[j + 1][i + 1]) / 4;
          const r = el('rect', { x: i * cs, y: j * cs, width: cs + 0.5, height: cs + 0.5 }, svg);
          r.style.fill = color.div(Math.max(-1, Math.min(1, v / fs))); r.style.opacity = 0.75;
        }
        // zero contour (marching squares)
        let d = '';
        const lerp = (a, b) => a / (a - b);
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          const v = [G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i]];
          const pts = [];
          const c = [[i * cs, j * cs], [(i + 1) * cs, j * cs], [(i + 1) * cs, (j + 1) * cs], [i * cs, (j + 1) * cs]];
          for (let e = 0; e < 4; e++) { const a = v[e], b = v[(e + 1) % 4]; if ((a > 0) !== (b > 0)) { const t = lerp(a, b); pts.push([c[e][0] + (c[(e + 1) % 4][0] - c[e][0]) * t, c[e][1] + (c[(e + 1) % 4][1] - c[e][1]) * t]); } }
          for (let q = 0; q + 1 < pts.length; q += 2) d += `M${pts[q][0].toFixed(1)},${pts[q][1].toFixed(1)}L${pts[q + 1][0].toFixed(1)},${pts[q + 1][1].toFixed(1)}`;
        }
        const bd = el('path', { d }, svg); bd.style.stroke = tok('--ink'); bd.style.strokeWidth = 2.2; bd.style.fill = 'none';
        if (edIn.checked) gEdges.forEach(([s, t]) => { const ln = el('line', { x1: sx(P[s].x), y1: sy(P[s].y), x2: sx(P[t].x), y2: sy(P[t].y) }, svg); ln.style.stroke = tok('--edge'); ln.style.strokeWidth = 1; ln.style.opacity = 0.6; });
        P.forEach((p, i) => {
          const lab = LAB.includes(i);
          if (lab) { const rg = el('circle', { cx: sx(p.x), cy: sy(p.y), r: 11 }, svg); rg.style.fill = 'none'; rg.style.stroke = tok('--ink'); rg.style.strokeWidth = 2.2; }
          const c = el('circle', { cx: sx(p.x), cy: sy(p.y), r: lab ? 7 : 4.5 }, svg);
          c.style.fill = lab ? clsCol(p.c) : tok('--surface'); c.style.stroke = lab ? tok('--surface') : clsCol(fx[i] > 0 ? 1 : 0); c.style.strokeWidth = lab ? 1.5 : 2;
        });
        let probeTxt = 'click the plot to classify a new point';
        if (probe) {
          const v = f(probe), X = sx(probe.x), Yp = sy(probe.y);
          const dm = el('polygon', { points: `${X},${Yp - 10} ${X + 10},${Yp} ${X},${Yp + 10} ${X - 10},${Yp}` }, svg);
          dm.style.fill = clsCol(v > 0 ? 1 : 0); dm.style.stroke = tok('--ink'); dm.style.strokeWidth = 1.5;
          probeTxt = `new point z = (${fmt(probe.x, 2)}, ${fmt(probe.y, 2)}):  f(z) = Σ αᵢ K(xᵢ, z) = ${v.toExponential(2)}  →  class ${v > 0 ? 'B' : 'A'}`;
        }
        svg.style.cursor = 'crosshair';
        svg.addEventListener('click', (ev) => { const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const q = pt.matrixTransform(svg.getScreenCTM().inverse()); probe = { x: ix(q.x), y: iy(q.y) }; draw(); });
        stage.innerHTML = ''; stage.appendChild(svg);
        const unl = P.map((_, i) => i).filter((i) => !LAB.includes(i));
        const ok = unl.filter((i) => (fx[i] > 0 ? 1 : 0) === P[i].c).length;
        const nz = alpha.filter((v) => Math.abs(v) > 1e-10).length;
        read.textContent = `γ_A = ${gA.toPrecision(2)}   γ_I = ${gI === 0 ? 0 : gI.toPrecision(2)}   (effective weight γ_I/(ℓ+u)² = ${gI === 0 ? 0 : (gI / (m * m)).toPrecision(2)})\n` +
          `unlabelled points on the correct side: ${ok}/${unl.length}   non-zero αᵢ: ${nz} of ${m}` + (gI === 0 ? '  ← plain RLS: unlabelled points are ignored' : '') + `\n${probeTxt}`;
      }
      [gaIn, giIn, edIn].forEach((c) => c.addEventListener('input', draw));
      draw();
    })();
  },
  quiz: [
    { q: 'In the notes\' triangle example ($Y$ rows $(1,0),(0,1),(0,0)$, all degrees 2), what is node 3\'s row after one spreading step from $F_0=Y$ with $\\alpha=\\tfrac12$?', a: ['$(0,0)$', '$(0.25,0.25)$', '$(0.5,0.5)$', '$(0.5,0.25)$'], correct: 1, why: '$S=\\tfrac12A$ and node 3\'s neighbour sum is $Y_1+Y_2=(1,1)$, so $\\alpha(SY)_3=\\tfrac12\\cdot\\tfrac12(1,1)=(0.25,0.25)$. Its own label row is zero, so the $(1-\\alpha)Y_3$ term adds nothing.' },
    { q: 'An edge joins a node of degree 4 and a node of degree 9. What is the corresponding entry of $S=D^{-1/2}AD^{-1/2}$?', a: ['$1/36$', '$1/13$', '$1/6$', '$1/4$'], correct: 2, why: '$S_{uv}=A_{uv}/\\sqrt{K(u)K(v)}=1/\\sqrt{36}=1/6$. ($1/36$ is what you would get with the notes\' slip, writing $1/K$ instead of $1/\\sqrt K$ on the diagonal of $D^{-1/2}$.)' },
    { q: 'In the label spreading loss you set $\\mu=3$. Which $\\alpha$ does the iteration use?', a: ['$\\alpha=1/4$', '$\\alpha=3/4$', '$\\alpha=1/3$', '$\\alpha=3$'], correct: 0, why: '$\\alpha=\\frac{1}{1+\\mu}=\\frac14$. A large $\\mu$ weights the fitting term heavily, so $\\alpha$ is small and $F^*$ stays close to $Y$.' },
    { q: 'Why can label spreading correct a wrong label while label propagation cannot?', a: ['Spreading uses more iterations', 'Spreading uses the normalised adjacency, which removes noise', 'Propagation clamps $F_L=Y_L$ after every step; spreading only pulls towards $Y$ with weight $1-\\alpha$, so neighbours can outvote a label', 'Propagation is inductive'], correct: 2, why: 'Clamping makes the labels hard constraints. In spreading the label is one term of a soft loss ($\\mu\\lVert F_u-Y_u\\rVert^2$), which the smoothness term can override when the whole neighbourhood disagrees.' },
    { q: 'LapRLS with $\\gamma_I=0$. What happens to the coefficients $\\alpha_i$ of the unlabelled points?', a: ['They become equal to $\\alpha$ of the nearest labelled point', 'They are all 0: the method reduces to plain regularised least squares on the labelled points', 'They become negative', 'They are undefined because the matrix is singular'], correct: 1, why: 'For an unlabelled row, $J$ and the $L$ term vanish and the equation reads $\\gamma_A\\ell\\,\\alpha_i=0$. Only labelled points carry kernel bumps, so the unlabelled data have no influence.' },
    { q: 'Which of the three methods can classify a brand-new point without rebuilding the graph?', a: ['Label propagation', 'Label spreading', 'None of them', 'Manifold regularisation (LapRLS / LapSVM)'], correct: 3, why: 'By the representer theorem the solution is $f(x)=\\sum_i\\alpha_iK(x_i,x)$, a function defined everywhere. For a new $z$ you compute $K(x_i,z)$ and sum. The two graph methods only produce values on the nodes they were given.' },
    { q: 'Which property is part of the definition of a topological manifold of dimension $m$?', a: ['Every point has an open neighbourhood homeomorphic to an open subset of $\\mathbb{R}^m$', 'It is a vector subspace of $\\mathbb{R}^d$', 'It is compact', 'Any two points can be joined by a straight line inside it'], correct: 0, why: 'That is the locally Euclidean condition, together with Hausdorff and second-countable. Manifolds need not be linear, compact, or convex: the sphere is not a subspace and not convex, and $\\mathbb{R}^m$ itself is not compact.' },
    { q: 'Spot the mistake: “Label spreading converges only if every connected component contains a labelled node, because otherwise $(\\alpha S)^t$ does not vanish.”', a: ['Correct as stated', 'Wrong: since the eigenvalues of $S$ lie in $[-1,1]$ and $\\alpha<1$, $\\rho(\\alpha S)<1$ and the iteration always converges', 'Wrong: it never converges, you must stop early', 'Wrong: it converges only for $\\alpha>1$'], correct: 1, why: 'The contraction comes from $\\alpha$, not from the labels. A component without labels just converges to $F=0$. The component condition is what label propagation needs, because there $P_{UU}$ only leaks mass through labelled nodes.' }
  ]
});
