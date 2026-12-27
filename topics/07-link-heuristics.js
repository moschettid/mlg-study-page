/* Link prediction heuristics (L3 task setting, L8 HOPE proximities, plus the two exam papers):
   neighbourhood scores, path-based scores (Katz, rooted PageRank, hitting/commute time, SimRank), evaluation. */
MLG.page({
  id: 'link-heuristics',
  order: 7,
  part: 'Classic graph ML',
  title: 'Link prediction heuristics',
  short: 'Link prediction heuristics',
  lectures: 'L3, L8 + papers',
  prereqs: ['node-features'],
  blurb: 'Before anything is learned, you can already guess which links are missing: score every non-adjacent pair by shared neighbours or by the paths between them, then rank. You will compute the classic scores on a graph, see why Katz needs β < 1/λ_max, and measure how well each heuristic recovers hidden edges.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A link predictor gives a <strong>similarity score</strong> $s(u,v)$ to every pair of nodes, and predicts a link where the score is high. The classic heuristics are fixed formulas built from $A$: some count shared neighbours, others count walks of every length or follow a random walk. Embeddings (one learned vector per node) and graph neural networks (GNNs) later <em>learn</em> such scores instead.</p></div>
<div class="chips"><span class="chip">this page mixes lecture material (L3, L8) with the two exam papers</span><span class="chip">sections marked “beyond the notes” are supplementary</span></div>

<h2>The problem: which links are missing?</h2>
<p class="prio none"><b>No label</b> This part comes from the typed notes of L3; no priority is suggested.</p>
<p>Link prediction is also called graph completion or relation prediction. The notes call it “the most popular task in graph ML”. Examples are recommender systems, drug side effects, and new facts in knowledge graphs. We know the nodes and only some of the links, and we want to find the others:</p>
<div class="formula">$$\text{given } V \text{ and } E_{train}\subset E \text{ (an incomplete set of links)}\quad\longrightarrow\quad\text{infer } e\in E\setminus E_{train}$$</div>
<p>How we build $E_{train}$ depends on whether we know <em>when</em> each link appeared:</p>
<div class="cols">
<div class="box"><div class="lbl">Static network</div><p>Remove links from $E$ at random; the removed links are what you must recover. The notes' example hides four edges $e_1,\dots,e_4$ of a small graph and adds a non-edge $e_5$. We want $\text{score}(e_1),\dots,\text{score}(e_4)\gg\text{score}(e_5)$.</p></div>
<div class="box"><div class="lbl">Temporal network</div><p>Train on the time slice $G[t_0,t_0']$. Predict the links that are not in $E_{train}$ and appear in the later slice $G[t_1,t_1']$, with $t_1'>t_1\ge t_0'>t_0$. Often each pair gets a score, or a probability of appearing in that window.</p></div>
</div>
<p><strong>The temporal version is the one of Liben-Nowell and Kleinberg</strong> (exam paper, beyond the notes). Take a co-authorship network up to some time. List the pairs of authors who have <em>not</em> written together. Predict which of them will collaborate in a later period. Every method is reduced to the same form: it outputs a <strong>ranked list</strong> of non-adjacent pairs, by decreasing $s(u,v)$. Their key question is how much better than random these rankings are.</p>
<div class="warn box"><div class="lbl">Watch out: a needle in a haystack</div><p>A graph with $n$ nodes has $\binom n2$ pairs, but typically only $O(n)$ edges. Among the pairs without an edge, those that will get one are a tiny fraction. A model that always answers “no link” is almost always right, so accuracy is useless here. That is why we evaluate rankings (see below and the <a href="#ml-toolbox">ML toolbox</a>).</p></div>
<p><strong>Which score is right?</strong> The notes stress that it depends on the domain. A score contains an assumption about why links appear, called its <em>inductive bias</em>, and the assumption must fit the data. In social networks, heuristics based on social theories work: friends of friends become friends, a form of homophily. Biological knowledge graphs need more complex reasoning.</p>

<h2>Scores from shared neighbours</h2>
<p class="prio core"><b>Core</b> Common neighbours and Adamic–Adar (L8). Jaccard and the others are extra.</p>
<p>Friends share many friends; strangers share few or none. So if $u$ and $v$ have a friend in common, they are likely to meet. This is <strong>triadic closure</strong>, the oldest idea in social network analysis.</p>
<p><strong>Common neighbours</strong> is the simplest score: just count the shared neighbours. It has two weak points, and other scores correct them.</p>
<p><strong>Weak point 1: nodes with many neighbours share some with almost everybody.</strong> Two people with 1000 contacts each may share 5 by chance. Two people with 6 contacts each who share 5 are almost certainly in the same group. <strong>Jaccard</strong> sees the difference, because it divides by the size of the two neighbourhoods together.</p>
<p><strong>Weak point 2: a shared neighbour that knows everybody says little.</strong> Follow a piece of information from $u$ to $v$ through a middle node. If the middle node has a single exit, the message always arrives. With two exits, it arrives half the time. Through a hub, almost never. So a shared neighbour should count less when its degree is high. <strong>Adamic–Adar</strong> and <strong>resource allocation</strong> do this: they add up one small number per shared neighbour, in place of a full 1.</p>
<p><strong>Preferential attachment</strong> is different: it ignores shared neighbours and only looks at the two degrees. In the table, $N(u)$ is the neighbourhood and $K(u)$ the degree.</p>
<div class="tbl"><table>
<tr><th>Heuristic</th><th>Score $s(u,v)$</th><th>Idea</th></tr>
<tr><td>Common neighbours (CN)</td><td>$|N(u)\cap N(v)| = (A^2)_{uv}$</td><td>number of 2-hop walks from $u$ to $v$</td></tr>
<tr><td>Jaccard</td><td>$\dfrac{|N(u)\cap N(v)|}{|N(u)\cup N(v)|}$</td><td>CN, normalised so hubs do not win by default</td></tr>
<tr><td>Adamic–Adar (AA)</td><td>$\displaystyle\sum_{w\in N(u)\cap N(v)} \frac{1}{\log K(w)}$</td><td>a shared neighbour with few friends says more than a celebrity</td></tr>
<tr><td>Resource allocation (RA)</td><td>$\displaystyle\sum_{w\in N(u)\cap N(v)} \frac{1}{K(w)}$</td><td>stronger discount: $u$ sends one unit spread over $w$'s links</td></tr>
<tr><td>Preferential attachment (PA)</td><td>$K(u)\cdot K(v)$</td><td>rich get richer: hubs attract new links</td></tr>
</table></div>
<p><strong>Example</strong>, on the graph in the figure. E and G share two neighbours: F, with degree 2, and the hub H, with degree 6. D and G share only the hub H. E and D have degree 4, and G has degree 3.</p>
<div class="tbl"><table>
<tr><th>Score</th><th>E–G (share F and H)</th><th>D–G (share only H)</th></tr>
<tr><td>Common neighbours</td><td>$2$</td><td>$1$</td></tr>
<tr><td>Jaccard</td><td>$2/5=0.40$</td><td>$1/6\approx0.17$</td></tr>
<tr><td>Adamic–Adar</td><td>$\frac1{\log2}+\frac1{\log6}\approx1.44+0.56=2.00$</td><td>$\frac1{\log6}\approx0.56$</td></tr>
<tr><td>Resource allocation</td><td>$\frac12+\frac16\approx0.67$</td><td>$\frac16\approx0.17$</td></tr>
<tr><td>Preferential attachment</td><td>$4\cdot3=12$</td><td>$4\cdot3=12$</td></tr>
</table></div>
<p>For common neighbours E–G is twice as strong as D–G. For resource allocation it is four times as strong, because the hub is weak evidence. Preferential attachment sees no difference.</p>
<div class="fig wide" id="lh-fig-pair"><div class="figtitle">Click two nodes, get every score</div>
  <div class="controls"><span>Click a first node, then a second. The pair is shared with the Katz figure below.</span></div>
  <div class="row"><div class="stage" id="lh-pr-stage"></div><div class="stage" id="lh-pr-table"></div></div>
  <div class="readout" id="lh-pr-read"></div>
  <p class="cap">Common neighbours are ringed and their two edges highlighted. The rank column places the pair among all non-adjacent pairs of this graph (1 = best). E and G share F (degree 2) and the hub H (degree 6): CN counts both as 1, Adamic–Adar gives F 1.44 but H only 0.56. Now try D and G, whose only common neighbour is the hub: CN ranks the pair 7th, Adamic–Adar and resource allocation 23rd. Then try two nodes on opposite sides: every neighbourhood score is 0, while the path-based scores (Katz, rooted PageRank, commute time, SimRank) still tell the pairs apart.</p>
</div>
<p><strong>In matrix form</strong> (Lecture 8, inside <a href="#embed-factor">HOPE</a>), common neighbours is $S=A^2$. The reason is in how you multiply matrices:</p>
<div class="formula">$$(A^2)_{uv}=\sum_w A_{uw}\,A_{wv}$$</div>
<p>Each middle node $w$ gives 1 if it is linked to both $u$ and $v$, and 0 otherwise. So the sum counts the shared neighbours, or in other words the two-hop walks from $u$ to $v$. For Adamic–Adar, put the discount of $w$ in the middle: $S=ADA$. Here $D$ is the diagonal matrix with entries $1/k$, not the usual degree matrix.</p>
<div class="warn box"><div class="lbl">Watch out: which Adamic–Adar?</div><p>There are two versions, with the same idea and a different strength of discount:</p><ul>
<li>the <strong>lecture notes</strong> write $AA_{uv}=\sum_w1/k^+(w)$, where $k^+$ is the out-degree. This is $S=ADA$, the form used in the HOPE paper;</li>
<li>the <strong>original index</strong>, used by Liben-Nowell &amp; Kleinberg and by Lü &amp; Zhou, discounts by $1/\log K(w)$.</li>
</ul><p>The logarithm grows slowly, so the original index punishes hubs less. A shared neighbour of degree 100 counts $1/\log100\approx0.22$ in the original index, and only $0.01$ with $1/K(w)$.</p><p>The $1/K(w)$ version is what Lü &amp; Zhou call <strong>resource allocation</strong>. Say which one you use.</p></div>

<h2>Scores from longer walks</h2>
<p class="prio core"><b>Core</b> Katz is core: “all lengths count, short ones more”. Rooted PageRank is “know the idea”. Hitting time and SimRank are extra (L8).</p>
<p>If $u$ and $v$ share no neighbour, every score that counts shared neighbours is 0. To see further, we use the whole graph. There are two ways: count the walks of every length (Katz), or send a random walker (the other scores).</p>

<h3>Katz: all lengths count, short ones more</h3>
<div class="box"><div class="lbl">Katz in three lines</div><ol>
<li><strong>Start:</strong> only the graph is needed.</li>
<li><strong>Count and discount:</strong> count the walks from $u$ to $v$ of every length. Multiply those of length $\ell$ by $\beta^\ell$, with $\beta$ small, so that long walks count less.</li>
<li><strong>Add up:</strong> the sum over all lengths is the score.</li>
</ol><p>So Katz extends common neighbours, which only sees the walks of length 2, to pairs that are far apart.</p></div>
<p><strong>Example.</strong> Take the path $a-b-c$, the pair $(a,c)$ and $\beta=0.3$. Walks may go back and forth, so there is 1 walk of length 2, there are 2 of length 4, 4 of length 6, and so on:</p>
<div class="formula">$$s(a,c)=1\cdot0.3^2+2\cdot0.3^4+4\cdot0.3^6+\dots=0.09+0.0162+0.0029+\dots\approx0.110$$</div>
<p>Most of the score comes from the shortest walk. In general, $(A^\ell)_{uv}$ is the number of walks of length $\ell$ from $u$ to $v$, so for all pairs at once:</p>
<div class="formula">$$S_{\mathrm{Katz}}=\sum_{\ell=1}^{\infty}\beta^\ell A^\ell=(I-\beta A)^{-1}\beta A\qquad\text{if }\beta<\frac1{\rho(A)}$$</div>
<p>The sum in the middle is the definition: all lengths count, short ones more. The form on the right is what you compute. An infinite sum becomes one inverse, for the same reason why $x+x^2+x^3+\dots=\frac{x}{1-x}$ for numbers.</p>
<p><strong>Why the condition on $\beta$?</strong> There is a race. The number of walks <em>grows</em> with the length, and the discount $\beta^\ell$ <em>shrinks</em>. The discount must win, or the sum is infinite. The speed of growth is the largest eigenvalue of $A$, written $\rho(A)$. For the path $a-b-c$ it is $\sqrt2$, so $\beta$ must be below $1/\sqrt2\approx0.71$. With $\beta=0.8$ the terms would be $0.64,\ 0.82,\ 1.05,\dots$: they grow, and there is no finite score.</p>
<details class="think"><summary><span>The condition in detail, and another way to write Katz</span></summary><div>
<p>The number of long walks grows about like $\lambda_{\max}^\ell$, where $\lambda_{\max}=\rho(A)$ is the Perron–Frobenius eigenvalue of the <a href="#node-features">node features page</a>. More precisely, this is a geometric series of matrices. It converges exactly when $\beta\lambda_i$ lies in $(-1,1)$ for every eigenvalue, that is, when $\beta<1/\rho(A)$.</p>
<p>Then $\sum_{\ell\ge0}(\beta A)^\ell=(I-\beta A)^{-1}$. Removing the $\ell=0$ term, which is $I$, gives $S_{\mathrm{Katz}}=(I-\beta A)^{-1}-I$. This is equal to $(I-\beta A)^{-1}\beta A$.</p>
</div></details>
<p><strong>What $\beta$ does.</strong> With a small $\beta$, Katz ranks non-adjacent pairs like common neighbours, because the $\ell=2$ term dominates. With $\beta$ close to $1/\rho(A)$ it becomes global: all lengths contribute almost equally.</p>
<div class="fig wide" id="lh-fig-katz"><div class="figtitle">Katz: contributions by walk length</div>
  <div class="controls">
    <label>β as a fraction of 1/λmax <input type="range" id="lh-kz-beta" min="0.02" max="1.2" step="0.02" value="0.5"><output id="lh-kz-betao">0.50</output></label>
  </div>
  <div class="row"><div class="stage" id="lh-kz-graph"></div><div class="stage" id="lh-kz-bars"></div></div>
  <div class="readout" id="lh-kz-read"></div>
  <p class="cap">Bars show β^ℓ·(A^ℓ)_uv, the contribution of walks of length ℓ for the selected pair; the line is the running sum. Click a bar to highlight on the left every edge that lies on some u–v walk of that length. Below 1/λmax the bars shrink geometrically and the running sum meets the closed form. Push the slider past 1.0: the bars grow, the sum runs away and (I − βA)⁻¹ no longer equals the series.</p>
</div>
<div class="warn box"><div class="lbl">Watch out: walks, not paths</div><p>The notes say that $(A^\ell)_{uv}$ counts “directed paths of length $\ell$”. Strictly, it counts <strong>walks</strong>: sequences that may revisit nodes and edges, for example $u\to w\to u\to v$. Katz is defined on walks, and this is what makes the closed form possible. Counting simple paths has no such formula.</p></div>

<h3>Rooted PageRank: a walker that keeps coming home</h3>
<p>Start a random walk from $u$. At each step it follows a random edge with probability $\alpha$, and jumps back to $u$ with probability $1-\alpha$. In the long run, the fraction of time it spends at $v$ is the <strong>rooted</strong> (or personalised) <strong>PageRank</strong> of $v$ from $u$. The walker rarely gets far from home, so nodes near $u$, with many short connections to it, are visited more.</p>
<p><strong>Example.</strong> On the path $a-b-c-d$, with root $a$ and $\alpha=0.5$:</p>
<div class="tbl"><table>
<tr><th>node</th><th>$a$ (root)</th><th>$b$</th><th>$c$</th><th>$d$</th></tr>
<tr><td>time spent there</td><td>58%</td><td>31%</td><td>9%</td><td>2%</td></tr>
</table></div>
<p>So $a$ is more likely to link to $c$ than to $d$. With $\alpha$ close to 1 the walker rarely comes home, and the result depends less and less on the root. With the transition matrix $P=D^{-1}A$ (here $D$ is the usual degree matrix), the scores of all pairs are:</p>
<div class="formula">$$S_{\mathrm{RPR}}=(1-\alpha)(I-\alpha P)^{-1},\qquad\alpha\in[0,1)$$</div>
<p>The inverse is the same trick as in Katz: it adds up walks of every length, with weight $\alpha^\ell$. The difference is that $P$ holds probabilities, where Katz uses counts. Row $u$ of $S_{\mathrm{RPR}}$ is the visiting distribution of the walk rooted at $u$. The matrix is not symmetric, so for undirected link prediction the score is usually $S_{uv}+S_{vu}$. The same walk with restart reappears in <a href="#label-spreading">label spreading</a>, and it is the core of personalised-PageRank GNNs.</p>
<div class="warn box"><div class="lbl">The exam paper swaps the letter</div><p>Here $\alpha$ is the probability of <em>continuing</em> along an edge. In Liben-Nowell &amp; Kleinberg $\alpha$ is the probability of <em>returning</em> to the root, so their $\alpha$ is our $1-\alpha$.</p></div>

<h3>Hitting time and commute time: how long until we meet?</h3>
<div class="chips"><span class="chip">beyond the notes · from the exam papers</span></div>
<p>The <strong>hitting time</strong> $H(u\to v)$ is the expected number of steps that a random walk from $u$ needs to reach $v$ for the first time. Small means close.</p>
<p>It is not symmetric. On the path $a-b-c$, $H(a\to b)=1$, since $a$ has only one exit. But $H(b\to a)=3$. From $b$, half of the time the walk goes to $a$ and is done in 1 step. The other half it goes to $c$, comes back to $b$ after 2 steps, and starts again.</p>
<p>The <strong>commute time</strong> removes the asymmetry by adding the two directions: $CT(u,v)=H(u\to v)+H(v\to u)$. Here it is $1+3=4$. A small time must give a high score, so the score is $1/CT$. Lü &amp; Zhou call it <strong>average commute time</strong> (ACT).</p>
<details class="think"><summary><span>A formula for the commute time</span></summary><div>
<div class="formula">$$CT(u,v)=2|E|\,(L^+_{uu}+L^+_{vv}-2L^+_{uv})$$</div>
<p>$L^+$ is the pseudo-inverse of the Laplacian $L=D-A$. An ordinary inverse does not exist, because $L$ has the eigenvalue 0; the pseudo-inverse is the closest replacement. So one matrix gives all the commute times.</p>
</div></details>
<p><strong>The problem with hubs.</strong> A random walk lands on a hub often from almost anywhere, because many edges lead into it (the stationary probability of a node is proportional to its degree). So $H(u\to\text{hub})$ is small for every $u$, even if the two have nothing in common. Hitting time alone predicts that everyone links to the hubs, much like preferential attachment. Liben-Nowell &amp; Kleinberg therefore also tried normalised variants, such as weighting by the stationary probability.</p>

<h3>SimRank: similar nodes have similar neighbours</h3>
<div class="chips"><span class="chip">beyond the notes · from the exam papers</span></div>
<p>Common neighbours asks if $u$ and $v$ have the <em>same</em> neighbours. SimRank only asks if their neighbours are <em>similar</em>, and repeats the question on them. Every node is fully similar to itself, $s(u,u)=1$. For two different nodes, take the average similarity over all pairs of their neighbours, and multiply by a constant $C\in(0,1)$:</p>
<div class="formula">$$s(u,v)=\frac{C}{K(u)K(v)}\sum_{a\in N(u)}\sum_{b\in N(v)}s(a,b)$$</div>
<p>The definition is recursive, in the same way as eigenvector centrality, and it is also solved by iteration. On the path $a-b-c$ with $C=0.8$: $a$ and $c$ have only the neighbour $b$, so $s(a,c)=0.8\cdot s(b,b)=0.8$.</p>

<h2>One formula for many scores</h2>
<p class="prio core"><b>Core</b> The common form $S=M_g^{-1}M_\ell$ (L8).</p>
<p>Lecture 8 meets these scores again inside <strong>HOPE</strong>, an embedding method for directed graphs. HOPE wants two short vectors per node, one as source and one as target of a link, whose products give back the scores: $S\approx UT^\top$. For this it would need the matrix $S$ of all the scores, which is huge.</p>
<p>Its key observation is that the common scores have the same form, the inverse of a “global” matrix times a “local” one:</p>
<div class="formula">$$S=M_g^{-1}M_\ell$$</div>
<ul>
<li><strong>$M_\ell$ is the local part</strong>: what you see with at most two steps along the edges. For rooted PageRank it is no step at all, just the root itself.</li>
<li><strong>$M_g^{-1}$ is the global part</strong>: it continues from there over the whole graph, with walks of every length.</li>
</ul>
<p>Take Katz. The local part is $\beta A$, one step with its discount. The global part is $(I-\beta A)^{-1}=I+\beta A+\beta^2A^2+\dots$, which continues the walk for any number of steps. Common neighbours and Adamic–Adar never go beyond two steps, so they have nothing to repeat, and their global part is just $I$.</p>
<div class="tbl"><table>
<tr><th>Proximity</th><th>$M_g$</th><th>$M_\ell$</th></tr>
<tr><td>Katz</td><td>$I-\beta A$</td><td>$\beta A$</td></tr>
<tr><td>Rooted PageRank</td><td>$I-\alpha P$</td><td>$(1-\alpha)I$</td></tr>
<tr><td>Common neighbours</td><td>$I$</td><td>$A^2$</td></tr>
<tr><td>Adamic–Adar</td><td>$I$</td><td>$ADA$</td></tr>
</table></div>
<p><strong>Why this helps.</strong> $S$ is hard to compute, but $M_g$ and $M_\ell$ are easy. For Katz, computing $S$ means inverting $I-\beta A$, which costs $O(n^3)$, and the result is a dense matrix. For Katz, $M_g$ and $M_\ell$ are as sparse as the graph.</p>
<p>An SVD is the standard way to compress a matrix into short vectors. HOPE uses a <strong>generalised SVD</strong>, which gives the short vectors of $S$ working only on $M_g$ and $M_\ell$. So $S$ is never built. The cost is $O(|E|\,d^2L)$, linear in the number of edges. Here $d$ is the embedding size and $L$ the number of iterations. Details on the <a href="#embed-factor">factorisation page</a>.</p>
<p><strong>Why directed graphs?</strong> With $u\to v\to w$, the link $u\to w$ is likely but $w\to u$ is not. On a directed graph these matrices are not symmetric, and $(A^2)_{uw}\ne(A^2)_{wu}$ captures exactly that. This is the point of HOPE.</p>

<h2>How good is a link predictor?</h2>
<p class="prio none"><b>No label</b> The measures below come from the two exam papers.</p>
<p>Hide some edges, score all candidate pairs on the graph that is left, and check whether the hidden edges come out on top. There are three standard measures:</p>
<div class="cols">
<div class="box"><div class="lbl">AUC</div><p>The probability that a random hidden edge scores higher than a random non-edge (a tie counts $\tfrac12$). 0.5 is guessing, 1 is perfect.</p><p>Lü &amp; Zhou estimate it by sampling $n$ pairs (hidden, non-edge): $\mathrm{AUC}=(n'+0.5\,n'')/n$, with $n'$ wins and $n''$ ties.</p></div>
<div class="box"><div class="lbl">Precision@k</div><p>Take the $k$ top-ranked candidates (often $k$ = number of hidden edges) and report the fraction that are real.</p><p>Only the head of the ranking matters, as in recommendation.</p></div>
<div class="box"><div class="lbl">Improvement over random</div><p>Liben-Nowell &amp; Kleinberg's measure: precision@k divided by the precision of a random ranking, which is (#hidden) / (#candidates).</p><p>A factor of 20 means twenty times better than guessing.</p></div>
</div>
<p><strong>AUC by hand.</strong> Two hidden edges score 3 and 1; three non-edges score 0, 1 and 2. Of the $2\cdot3=6$ comparisons, 4 are wins, 1 is a tie and 1 is lost. So $\mathrm{AUC}=(4+0.5)/6=0.75$.</p>
<p><strong>Improvement by hand.</strong> There are 100 candidates and 4 of them are hidden edges. Your top 4 contains 1 of them, so precision@4 is $0.25$. A random ranking gets $4/100=0.04$. The improvement is $0.25/0.04\approx6$ times: the predictor is much better than random, and still wrong three times out of four. The paper finds the same kind of result.</p>
<div class="fig wide" id="lh-fig-exp"><div class="figtitle">Mini experiment: hide edges, rank, measure</div>
  <div class="controls">
    <label>graph <select id="lh-ex-kind"><option value="sbm">3 communities (stochastic block model)</option><option value="er">random (Erdős–Rényi, same density)</option></select></label>
    <label>hidden fraction <input type="range" id="lh-ex-frac" min="0.1" max="0.5" step="0.05" value="0.2"><output id="lh-ex-fraco">20%</output></label>
  </div>
  <div class="controls">
    <button class="btn ghost" id="lh-ex-graph" type="button">new graph</button>
    <button class="btn ghost" id="lh-ex-split" type="button">new split</button>
    <button class="btn" id="lh-ex-avg" type="button">average over 20 splits</button>
  </div>
  <div class="row"><div class="stage" id="lh-ex-stage"></div><div class="stage" id="lh-ex-bars"></div></div>
  <div class="readout" id="lh-ex-read"></div>
  <p class="cap">Dashed peach edges are hidden; heuristics only see the solid ones. Every non-edge of the training graph is a candidate. Bars give AUC per heuristic (dashed line = 0.5, random). One split of about fifteen hidden edges is noisy, so use the averaging button before drawing conclusions. Typically the neighbourhood scores land around 0.75–0.85 and rooted PageRank and SimRank a little higher, because they also reach pairs with no common neighbour. Preferential attachment falls below 0.5: this graph has no hubs, and hiding an edge lowers the training degree of exactly its endpoints. Switch to the Erdős–Rényi graph (same positions, same density): with no communities, every heuristic drops to about 0.5. Heuristics work only because real networks have structure.</p>
</div>
<div class="warn box"><div class="lbl">Two rules that also hold for embeddings and GNNs</div><ul>
<li><strong>Compute everything on the training graph only.</strong> If a hidden edge is still in $A$, it creates walks between other candidate pairs. It leaks into their common-neighbour and Katz scores, and the results look better than they are.</li>
<li><strong>Report ranking metrics, not accuracy.</strong></li>
</ul><p>In the learned setting, hidden edges are called <strong>positives</strong> and sampled non-edges <strong>negatives</strong>. PyG's <code>RandomLinkSplit</code> builds the training graph, the positive pairs and the negative pairs for you.</p></div>
<details class="think"><summary><span>The code</span></summary><div>
<pre><code>import random, networkx as nx
from sklearn.metrics import roc_auc_score

G = nx.karate_club_graph()
hidden = random.sample(list(G.edges()), k=int(0.2 * G.number_of_edges()))
G_train = G.copy(); G_train.remove_edges_from(hidden)
non_edges = list(nx.non_edges(G))                     # true negatives
cand = hidden + non_edges
y = [1] * len(hidden) + [0] * len(non_edges)

for name, f in [('Jaccard', nx.jaccard_coefficient), ('Adamic-Adar', nx.adamic_adar_index),
                ('Res. alloc.', nx.resource_allocation_index), ('Pref. att.', nx.preferential_attachment)]:
    s = [p for _, _, p in f(G_train, cand)]           # scores on the TRAINING graph
    print(name, roc_auc_score(y, s))</code></pre>
</div></details>
<details class="think"><summary><span>On networks with hubs, preferential attachment often has a decent AUC but a poor precision@k. How can both be true?</span></summary><div><p>AUC compares a hidden edge with a <em>random</em> non-edge. Most non-edges involve two low-degree nodes, so “both endpoints have high degree” wins most comparisons. Precision@k looks only at the very top, which preferential attachment fills with hub–hub pairs. Those pairs are often already linked, or simply not the hidden ones. Different metrics reward different parts of the ranking, so report both.</p></div></details>

<h2>All the scores side by side</h2>
<div class="tbl"><table>
<tr><th>Score</th><th>Two nodes are similar if…</th><th>No shared neighbour?</th></tr>
<tr><td>Common neighbours</td><td>they share many neighbours</td><td class="no">always 0</td></tr>
<tr><td>Jaccard</td><td>most of their neighbours are shared</td><td class="no">always 0</td></tr>
<tr><td>Adamic–Adar, resource allocation</td><td>they share neighbours that know few others</td><td class="no">always 0</td></tr>
<tr><td>Preferential attachment</td><td>both have high degree</td><td class="yes">still works</td></tr>
<tr><td>Katz</td><td>many walks join them, above all short ones</td><td class="yes">still works</td></tr>
<tr><td>Rooted PageRank</td><td>a walk that restarts at one often visits the other</td><td class="yes">still works</td></tr>
<tr><td>Hitting / commute time</td><td>a random walk goes quickly from one to the other</td><td class="yes">still works</td></tr>
<tr><td>SimRank</td><td>their neighbours are similar</td><td class="yes">still works</td></tr>
</table></div>

<h2>From fixed scores to learned ones</h2>
<p>Every heuristic here is <strong>fixed</strong>: you choose the formula, and nothing is fitted to data. The rest of the course replaces the formula with something learned:</p>
<ul>
<li><strong>Matrix factorisation</strong> (<a href="#embed-factor">HOPE and friends</a>): pick a heuristic matrix $S$ (Katz, rooted PageRank, CN, AA) and learn low-dimensional vectors with $z_u^\top z_v\approx S_{uv}$. The heuristic becomes the training target.</li>
<li><strong>Random-walk embeddings</strong> (<a href="#random-walks">DeepWalk, node2vec</a>): they count which nodes appear together on short random walks. This is a softened, sampled version of the walk counts that Katz and rooted PageRank add up.</li>
<li><strong>GNN link prediction</strong> (<a href="#gnn-basics">message passing</a>): compute node embeddings, then score a pair with a decoder such as $\sigma(z_u^\top z_v)$. The product is large when the two vectors point the same way, and the sigmoid $\sigma$ turns it into a probability. It is trained with positives and negatives. Beyond the notes: methods such as SEAL learn a score from the subgraph around $u$ and $v$, and can recover CN, AA or Katz as special cases.</li>
</ul>
<p>Heuristics stay useful as <strong>baselines</strong>. If your project implements an embedding or a GNN for link prediction, also report CN, Adamic–Adar and Katz. It is cheap, and a learned model that does not beat them is a red flag.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Link prediction means scoring the pairs that are not linked and ranking them. The simplest score counts common neighbours, because friends of friends become friends. Adamic–Adar does the same, but a shared neighbour with few links counts more than a hub. These scores are zero beyond two hops. Katz sums the walks of every length, and long ones count less. It converges if $\beta$ is below one over the largest eigenvalue, and has a closed form with an inverse. Rooted PageRank uses a random walk that restarts at $u$. Many of these scores have the form $M_g^{-1}M_\ell$, which HOPE uses to factorise them without computing them. To evaluate, hide edges or use a later period, score on the training graph only, and compare the ranking with a random one.”</p></div>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>The Link-Prediction Problem for Social Networks</b><span class="who">D. Liben-Nowell, J. Kleinberg, CIKM 2003 / JASIST 2007</span>
<div class="note">Defines link prediction in the temporal form used on this page: from a co-authorship network observed in a training period, predict the new collaborations of a later test period, restricted to authors active in both. It compares graph distance, common neighbours, Jaccard, Adamic–Adar, preferential attachment, Katz, hitting and commute time, rooted PageRank and SimRank, plus “meta” methods (low-rank approximation, unseen bigrams, clustering), by their improvement over a random predictor. Most methods beat random by a large factor, simple ones like Adamic–Adar are competitive with elaborate ones, yet absolute precision stays low. Implementing it means building time-sliced co-authorship graphs (the paper uses arXiv physics sections), computing each score on the training graph, and reporting precision of the top-$n$ list as a factor over random.</div></div>
<div class="paper"><b>Link Prediction in Complex Networks: A Survey</b><span class="who">L. Lü, T. Zhou, Physica A, 2011</span>
<div class="note">A broad survey from the physics community. It organises similarity indices into local (CN, Salton, Jaccard, Sørensen, hub-promoted/depressed, PA, AA, RA), global (Katz, average commute time, random walk with restart, SimRank, matrix forest) and quasi-local (local path index $A^2+\epsilon A^3$, local random walks), then covers likelihood methods (hierarchical structure, stochastic block models) and probabilistic models. Its evaluation protocol is the one in the experiment above: split $E$ into a training set (typically 90%) and a probe set, report AUC and precision. A project re-implements a selection of indices and compares them on the survey's benchmark networks (for example USAir, NetScience, power grid, yeast PPI, C. elegans), ideally adding a learned embedding as a modern baseline.</div></div>
</div>
`,
  init(root) {
    const { el, graph, color, fmt, la } = MLG;
    const q = (s) => root.querySelector(s);

    // ---------- linear algebra helpers (local) ----------
    function inv(M) {
      const n = M.length, A = M.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => +(i === j))]);
      for (let c = 0; c < n; c++) {
        let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
        if (Math.abs(A[p][c]) < 1e-12) return null;
        [A[c], A[p]] = [A[p], A[c]]; const d = A[c][c]; for (let j = 0; j < 2 * n; j++) A[c][j] /= d;
        for (let r = 0; r < n; r++) if (r !== c && A[r][c]) { const k = A[r][c]; for (let j = 0; j < 2 * n; j++) A[r][j] -= k * A[c][j]; }
      }
      return A.map(r => r.slice(n));
    }
    function components(N) { const c = new Array(N.length).fill(-1); let k = 0; N.forEach((_, s) => { if (c[s] >= 0) return; const st = [s]; c[s] = k; while (st.length) { const v = st.pop(); N[v].forEach(w => { if (c[w] < 0) { c[w] = k; st.push(w); } }); } k++; }); return c; }
    // all heuristic score matrices for adjacency A
    function scores(A, opt = {}) {
      const n = A.length, K = la.degrees(A), N = A.map(r => r.map((x, j) => x ? j : -1).filter(j => j >= 0));
      const ev = la.eigSym(A), lmax = Math.max(ev.values[n - 1], 1e-9);
      const beta = (opt.betaFrac ?? 0.5) / lmax, alpha = opt.alpha ?? 0.85;
      const M = {}; const Z = () => la.zeros(n);
      M.CN = Z(); M.JC = Z(); M.AA = Z(); M.RA = Z(); M.PA = Z();
      for (let u = 0; u < n; u++) for (let v = 0; v < n; v++) {
        if (u === v) continue;
        const cn = N[u].filter(w => A[v][w]);
        M.CN[u][v] = cn.length;
        const uni = new Set([...N[u], ...N[v]]).size; M.JC[u][v] = uni ? cn.length / uni : 0;
        M.AA[u][v] = cn.reduce((s, w) => s + 1 / Math.log(K[w]), 0);
        M.RA[u][v] = cn.reduce((s, w) => s + 1 / K[w], 0);
        M.PA[u][v] = K[u] * K[v];
      }
      const Ik = la.eye(n), Ki = inv(la.add(Ik, la.scale(A, beta), -1));
      M.KZ = la.add(Ki, Ik, -1);
      const P = A.map((r, i) => r.map(x => K[i] ? x / K[i] : 0));
      const R = la.scale(inv(la.add(Ik, la.scale(P, alpha), -1)), 1 - alpha);
      M.RPR = R.map((r, i) => r.map((x, j) => x + R[j][i]));
      // SimRank
      let S = la.eye(n); const C = 0.8;
      for (let it = 0; it < 10; it++) {
        const T = la.eye(n);
        for (let u = 0; u < n; u++) for (let v = u + 1; v < n; v++) {
          if (!K[u] || !K[v]) continue; let s = 0; N[u].forEach(a => N[v].forEach(b => { s += S[a][b]; }));
          T[u][v] = T[v][u] = C * s / (K[u] * K[v]);
        }
        S = T;
      }
      M.SR = S;
      // average commute time via Laplacian pseudo-inverse
      const L = A.map((r, i) => r.map((x, j) => (i === j ? K[i] : 0) - x));
      const le = la.eigSym(L), Lp = Z();
      le.values.forEach((lam, k) => { if (lam > 1e-8) { const v = le.vectors[k]; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Lp[i][j] += v[i] * v[j] / lam; } });
      const comp = components(N), m2 = K.reduce((a, b) => a + b, 0);
      M.CT = Z(); M.ACT = Z();
      for (let u = 0; u < n; u++) for (let v = 0; v < n; v++) {
        if (u === v) continue;
        if (comp[u] !== comp[v]) { M.CT[u][v] = Infinity; M.ACT[u][v] = 0; continue; }
        const ct = m2 * (Lp[u][u] + Lp[v][v] - 2 * Lp[u][v]); M.CT[u][v] = ct; M.ACT[u][v] = ct > 1e-12 ? 1 / ct : 0;
      }
      return { M, lmax, beta, alpha, N, K, comp };
    }
    function hitting(A, N, K, target) { // expected steps to reach target from every node (same component)
      const n = A.length, comp = components(N), idx = [];
      for (let i = 0; i < n; i++) if (i !== target && comp[i] === comp[target]) idx.push(i);
      if (!idx.length) return new Array(n).fill(Infinity);
      const pos = new Map(idx.map((v, k) => [v, k])); const m = idx.length;
      const Mx = la.zeros(m), b = new Array(m).fill(1);
      idx.forEach((v, k) => { Mx[k][k] = 1; N[v].forEach(w => { if (w !== target) Mx[k][pos.get(w)] -= 1 / K[v]; }); });
      const Mi = inv(Mx); const h = la.mul(Mi, b); const out = new Array(n).fill(Infinity); out[target] = 0; idx.forEach((v, k) => { out[v] = h[k]; });
      return out;
    }
    const HEUR = [
      { k: 'CN', name: 'common neighbours', f: x => fmt(x, 0) },
      { k: 'JC', name: 'Jaccard', f: x => fmt(x, 3) },
      { k: 'AA', name: 'Adamic–Adar', f: x => fmt(x, 3) },
      { k: 'RA', name: 'resource allocation', f: x => fmt(x, 3) },
      { k: 'PA', name: 'pref. attachment', f: x => fmt(x, 0) },
      { k: 'KZ', name: 'Katz', f: x => fmt(x, 4) },
      { k: 'RPR', name: 'rooted PageRank', f: x => fmt(x, 4) },
      { k: 'ACT', name: '1 / commute time', f: x => fmt(x, 4) },
      { k: 'SR', name: 'SimRank', f: x => fmt(x, 3) }
    ];

    // ---------- the explorer graph ----------
    const NAMES = 'ABCDEFGHIJKLMN'.split('');
    const EX_E = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4], [2, 4], [4, 7], [6, 7], [5, 6], [5, 4], [7, 8], [7, 9], [7, 10], [7, 3], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [11, 13], [8, 12], [6, 13]];
    const EX_P = [[40, 70], [60, 190], [130, 120], [150, 240], [215, 170], [195, 40], [290, 60], [300, 165], [330, 290], [400, 230], [400, 130], [455, 80], [455, 270], [390, 20]];
    const AX = la.adj(14, EX_E);
    const pairState = { u: 4, v: 6, listeners: [] };
    function setPair(u, v) { pairState.u = u; pairState.v = v; pairState.listeners.forEach(f => f()); }
    function pairClicker(g) {
      let first = null;
      g.onClick(id => {
        if (first === null || first === id) { first = id; g.nodeStyle((n, i) => ({ ring: i === id, fill: i === id ? color.token('--mark') : null })); return; }
        const a = first; first = null; setPair(a, id);
      });
    }

    // ---------- 1. pair explorer ----------
    (function () {
      const stage = q('#lh-pr-stage'), tbl = q('#lh-pr-table'), read = q('#lh-pr-read');
      const g = graph(stage, { nodes: EX_P.map((p, i) => ({ id: i, x: p[0] + 10, y: p[1] + 15, label: NAMES[i] })), edges: EX_E }, { width: 500, height: 330, r: 15 });
      const sc = scores(AX, { betaFrac: 0.5, alpha: 0.85 });
      const nonEdges = []; for (let i = 0; i < 14; i++) for (let j = i + 1; j < 14; j++) if (!AX[i][j]) nonEdges.push([i, j]);
      function draw() {
        const { u, v } = pairState, cn = new Set(sc.N[u].filter(w => AX[v][w]));
        g.nodeStyle((n, i) => ({ fill: (i === u || i === v) ? color.token('--mark') : (cn.has(i) ? color.token('--ok') : null), ring: cn.has(i) }));
        g.edgeStyle(e => { const on = (cn.has(e.s) && (e.t === u || e.t === v)) || (cn.has(e.t) && (e.s === u || e.s === v)); return on ? { hot: true } : {}; });
        const isEdge = !!AX[u][v];
        const pool = isEdge ? [...nonEdges, [u, v]] : nonEdges;
        let h = `<table class="mat"><tr><th style="text-align:left">score</th><th>${NAMES[u]}–${NAMES[v]}</th><th>rank / ${pool.length}</th></tr>`;
        HEUR.forEach(H => {
          const M = sc.M[H.k], s = M[u][v];
          const rank = 1 + pool.filter(([a, b]) => M[a][b] > s + 1e-12).length;
          h += `<tr><th style="text-align:left">${H.name}</th><td>${H.f(s)}</td><td class="${rank <= 3 ? 'on' : ''}">${rank}</td></tr>`;
        });
        tbl.innerHTML = h + '</table>';
        const Huv = hitting(AX, sc.N, sc.K, v)[u], Hvu = hitting(AX, sc.N, sc.K, u)[v];
        const A2 = la.mul(AX, AX), A3 = la.mul(A2, AX);
        read.textContent = `pair (${NAMES[u]}, ${NAMES[v]})` + (isEdge ? '  — already an edge; in a real experiment you would hide it first' : '') + `\n` +
          `common neighbours: {${[...cn].map(i => NAMES[i]).join(', ') || '∅'}}   degrees K(w): ${[...cn].map(i => NAMES[i] + '=' + sc.K[i]).join(' ') || '—'}\n` +
          `walks: length 2: ${A2[u][v]}   length 3: ${A3[u][v]}     hitting time ${NAMES[u]}→${NAMES[v]} = ${fmt(Huv, 2)}, ${NAMES[v]}→${NAMES[u]} = ${fmt(Hvu, 2)}, commute = ${fmt(Huv + Hvu, 2)} (= ${fmt(sc.M.CT[u][v], 2)} from L⁺)\n` +
          `Katz with β = 0.5/λmax = ${fmt(sc.beta, 4)} (λmax = ${fmt(sc.lmax, 3)}); rooted PageRank with α = 0.85, score S_uv + S_vu; SimRank with C = 0.8`;
      }
      pairClicker(g);
      pairState.listeners.push(draw); draw();
    })();

    // ---------- 2. Katz slider ----------
    (function () {
      const sl = q('#lh-kz-beta'), so = q('#lh-kz-betao'), gst = q('#lh-kz-graph'), bars = q('#lh-kz-bars'), read = q('#lh-kz-read');
      const n = 14, lmax = la.eigSym(AX).values[n - 1], LMAX = 10;
      const pw = [la.eye(n)]; for (let l = 1; l <= LMAX; l++) pw.push(la.mul(pw[l - 1], AX));
      const g = graph(gst, { nodes: EX_P.map((p, i) => ({ id: i, x: p[0] * 0.78 + 10, y: p[1] * 0.78 + 14, label: NAMES[i] })), edges: EX_E }, { width: 390, height: 270, r: 12 });
      let ell = 2;
      pairClicker(g);
      function onWalk(e, l, u, v) { // edge lies on some u–v walk of length l
        for (let i = 0; i < l; i++) { const j = l - 1 - i; if ((pw[i][u][e.s] && pw[j][e.t][v]) || (pw[i][u][e.t] && pw[j][e.s][v])) return true; }
        return false;
      }
      function draw() {
        const { u, v } = pairState, frac = +sl.value, beta = frac / lmax; so.textContent = frac.toFixed(2);
        const contrib = Array.from({ length: LMAX }, (_, i) => Math.pow(beta, i + 1) * pw[i + 1][u][v]);
        const partial = []; contrib.reduce((s, c, i) => (partial[i] = s + c), 0);
        g.nodeStyle((nd, i) => ({ fill: (i === u || i === v) ? color.token('--mark') : null }));
        g.edgeStyle(e => onWalk(e, ell, u, v) ? { hot: true } : { dim: true });
        // bars
        const W = 400, H = 250, m = { l: 40, r: 10, t: 14, b: 30 }, top = Math.max(...contrib, ...partial, 1e-9) * 1.1;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'Katz contributions by walk length' });
        const sx = i => m.l + (i + 0.5) * (W - m.l - m.r) / LMAX, sy = y => H - m.b - (Math.min(y, top) / top) * (H - m.t - m.b);
        const ax = el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'p-axis' }, svg);
        [0, 0.5, 1].forEach(t => { const y = sy(t * top); el('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, class: 'p-grid' }, svg); el('text', { x: m.l - 5, y: y + 3, 'text-anchor': 'end', class: 'p-tick', text: (t * top).toPrecision(2) }, svg); });
        contrib.forEach((c, i) => {
          const bw = (W - m.l - m.r) / LMAX * 0.62, x = sx(i) - bw / 2, y = sy(c);
          const r = el('rect', { x, y, width: bw, height: Math.max(H - m.b - y, 0.5), rx: 3 }, svg);
          r.style.fill = i + 1 === ell ? color.token('--mark') : color.token('--node'); r.style.cursor = 'pointer';
          el('title', { text: `ℓ=${i + 1}: β^ℓ·(A^ℓ)_uv = ${c.toPrecision(3)}  (${pw[i + 1][u][v]} walks)` }, r);
          r.addEventListener('click', () => { ell = i + 1; draw(); });
          el('text', { x: sx(i), y: H - m.b + 13, 'text-anchor': 'middle', class: 'p-tick', text: i + 1 }, svg);
        });
        const pl = el('path', { class: 'p-line', d: partial.map((p, i) => (i ? 'L' : 'M') + sx(i) + ',' + sy(p)).join(' ') }, svg); pl.style.stroke = color.token('--ok');
        el('text', { x: (W + m.l) / 2, y: H - 3, 'text-anchor': 'middle', class: 'p-tick', text: 'walk length ℓ (click a bar)' }, svg);
        bars.innerHTML = ''; bars.appendChild(svg);
        let closed = '—';
        if (frac < 1) { const Ki = inv(la.add(la.eye(n), la.scale(AX, beta), -1)); closed = fmt(Ki[u][v] - (u === v ? 1 : 0), 6); }
        read.textContent = `pair (${NAMES[u]}, ${NAMES[v]})   λmax = ${fmt(lmax, 3)}   1/λmax = ${fmt(1 / lmax, 4)}   β = ${fmt(beta, 4)}   β·λmax = ${frac.toFixed(2)}\n` +
          `walk counts (A^ℓ)_uv for ℓ = 1…10: ${pw.slice(1).map(M => M[u][v]).join(', ')}\n` +
          `highlighted: edges on some walk of length ${ell}\n` +
          `partial sum up to ℓ = 10: ${partial[LMAX - 1].toPrecision(6)}    closed form ((I − βA)⁻¹ − I)_uv: ${closed}` +
          (frac >= 1 ? `\nβ ≥ 1/λmax: the series diverges, the closed form is meaningless` : '');
      }
      sl.addEventListener('input', draw);
      pairState.listeners.push(draw); draw();
    })();

    // ---------- 3. experiment ----------
    (function () {
      const kind = q('#lh-ex-kind'), frac = q('#lh-ex-frac'), fraco = q('#lh-ex-fraco');
      const stage = q('#lh-ex-stage'), bars = q('#lh-ex-bars'), read = q('#lh-ex-read');
      let gseed = 7, sseed = 1, data, split, avg = null;
      const LIST = [...HEUR.filter(h => h.k !== 'CT'), { k: 'RND', name: 'random' }];
      const CEN = [[110, 88], [350, 88], [230, 236]];
      const POS = Array.from({ length: 30 }, (_, i) => { const b = Math.floor(i / 10), t = 2 * Math.PI * (i % 10) / 10 - Math.PI / 2; return { x: CEN[b][0] + 66 * Math.cos(t), y: CEN[b][1] + 66 * Math.sin(t), b }; });
      function makeGraph() { // 3-block SBM (or ER with the same expected density); resample until no isolated node
        const n = 30, pin = 0.55, pout = 0.03, pER = (3 * 45 * pin + 300 * pout) / 435;
        for (let tries = 0; ; tries++) {
          const Rr = MLG.rng(gseed * 101 + tries), edges = [], deg = new Array(n).fill(0);
          for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
            const p = kind.value === 'sbm' ? (POS[i].b === POS[j].b ? pin : pout) : pER;
            if (Rr() < p) { edges.push({ s: i, t: j }); deg[i]++; deg[j]++; }
          }
          if (Math.min(...deg) > 0 || tries > 50) return { nodes: POS.map((q2, i) => ({ id: i, x: q2.x, y: q2.y, label: '', group: kind.value === 'sbm' ? q2.b : 3 })), edges };
        }
      }
      function doSplit(seed) {
        const Rr = MLG.rng(seed * 977 + 13), E = data.edges.map(e => [e.s, e.t]);
        const idx = E.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = Rr.int(i + 1); [idx[i], idx[j]] = [idx[j], idx[i]]; }
        const k = Math.max(1, Math.round(+frac.value * E.length)), hid = new Set(idx.slice(0, k));
        return { hidden: E.filter((_, i) => hid.has(i)), train: E.filter((_, i) => !hid.has(i)), hidIdx: hid, Rr };
      }
      function evaluate(sp) {
        const n = data.nodes.length, Afull = la.adj(n, data.edges.map(e => [e.s, e.t])), At = la.adj(n, sp.train);
        const sc = scores(At, { betaFrac: 0.5, alpha: 0.85 });
        const pos = sp.hidden, neg = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (!Afull[i][j]) neg.push([i, j]);
        const tieR = MLG.rng(99);
        const out = {};
        LIST.forEach(H => {
          const sOf = H.k === 'RND' ? (() => { const r = MLG.rng(sp.seedRnd || 5); const cache = new Map(); return (a, b) => { const key = a * 100 + b; if (!cache.has(key)) cache.set(key, r()); return cache.get(key); }; })() : (a, b) => sc.M[H.k][a][b];
          const ps = pos.map(([a, b]) => sOf(Math.min(a, b), Math.max(a, b))), ns = neg.map(([a, b]) => sOf(a, b));
          let w = 0; ps.forEach(p => ns.forEach(x => { w += p > x + 1e-12 ? 1 : (Math.abs(p - x) <= 1e-12 ? 0.5 : 0); }));
          const auc = w / (ps.length * ns.length);
          const all = ps.map(s => [s, 1, tieR()]).concat(ns.map(s => [s, 0, tieR()])).sort((a, b) => b[0] - a[0] || b[2] - a[2]);
          const k = ps.length, hits = all.slice(0, k).filter(x => x[1]).length, prec = hits / k, base = ps.length / all.length;
          out[H.k] = { auc, prec, imp: prec / base, hits, k, cand: all.length };
        });
        return out;
      }
      function drawBars(res, isAvg) {
        const W = 430, rowH = 24, H = LIST.length * rowH + 30, x0 = 132, x1 = W - 50;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'AUC per heuristic' });
        const sx = a => x0 + a * (x1 - x0);
        [0, 0.25, 0.5, 0.75, 1].forEach(t => { el('line', { x1: sx(t), x2: sx(t), y1: 4, y2: H - 22, class: 'p-grid' }, svg); el('text', { x: sx(t), y: H - 8, 'text-anchor': 'middle', class: 'p-tick', text: t }, svg); });
        const half = el('line', { x1: sx(0.5), x2: sx(0.5), y1: 4, y2: H - 22 }, svg); half.style.stroke = color.token('--muted'); half.setAttribute('stroke-dasharray', '4 3');
        LIST.forEach((H2, i) => {
          const r = res[H2.k], a = isAvg ? r.mean : r.auc, y = 6 + i * rowH;
          el('text', { x: x0 - 8, y: y + 13, 'text-anchor': 'end', class: 'p-label', text: H2.name }, svg);
          const rc = el('rect', { x: x0, y, width: Math.max(1, sx(a) - x0), height: rowH - 8, rx: 3 }, svg);
          rc.style.fill = H2.k === 'RND' ? color.token('--line') : (a >= 0.7 ? color.token('--node') : color.token('--c6'));
          if (isAvg) { const e1 = el('line', { x1: sx(Math.max(0, a - r.sd)), x2: sx(Math.min(1, a + r.sd)), y1: y + (rowH - 8) / 2, y2: y + (rowH - 8) / 2 }, svg); e1.style.stroke = color.token('--ink'); e1.style.strokeWidth = 1.5; }
          el('text', { x: sx(a) + 6, y: y + 13, class: 'p-tick', text: a.toFixed(3) }, svg);
        });
        bars.innerHTML = ''; bars.appendChild(svg);
      }
      let g;
      function drawGraph() {
        stage.innerHTML = '';
        g = graph(stage, { nodes: data.nodes.map(n => ({ ...n, label: '' })), edges: data.edges }, { width: 460, height: 320, r: 8, drag: true });
        g.nodeStyle(n => ({ fill: n.group < 3 ? color.cat([0, 2, 3][n.group]) : color.token('--c6') }));
        const paths = g.svg.querySelectorAll('path.g-edge');
        data.edges.forEach((e, i) => { const hid = split.hidIdx.has(i); paths[i].style.strokeDasharray = hid ? '5 4' : ''; });
        g.edgeStyle((e, i) => split.hidIdx.has(i) ? { color: color.token('--mark'), width: 2.4 } : {});
      }
      function run() {
        fraco.textContent = Math.round(+frac.value * 100) + '%';
        split = doSplit(sseed); split.seedRnd = sseed; drawGraph();
        const res = evaluate(split); avg = null; drawBars(res, false);
        const r0 = res[LIST[0].k];
        read.textContent = `${data.edges.length} edges, ${split.hidden.length} hidden, ${r0.cand} candidate pairs (hidden + true non-edges)   random precision = ${(split.hidden.length / r0.cand).toFixed(3)}\n` +
          LIST.map(H => `${H.name.padEnd(20)} AUC ${res[H.k].auc.toFixed(3)}   precision@${r0.k} ${res[H.k].prec.toFixed(2)}   ×${res[H.k].imp.toFixed(1)} over random`).join('\n');
      }
      function runAvg() {
        const acc = {}; LIST.forEach(H => { acc[H.k] = []; });
        const precs = {}; LIST.forEach(H => { precs[H.k] = []; });
        for (let t = 0; t < 20; t++) { const sp = doSplit(1000 + t); sp.seedRnd = 1000 + t; const r = evaluate(sp); LIST.forEach(H => { acc[H.k].push(r[H.k].auc); precs[H.k].push(r[H.k].imp); }); }
        const res = {}; LIST.forEach(H => { const a = acc[H.k], m = a.reduce((x, y) => x + y, 0) / a.length; res[H.k] = { mean: m, sd: Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length), imp: precs[H.k].reduce((x, y) => x + y, 0) / a.length }; });
        drawBars(res, true);
        read.textContent = `average over 20 random splits (${Math.round(+frac.value * 100)}% hidden each), bars show mean AUC ± 1 sd\n` +
          LIST.map(H => `${H.name.padEnd(20)} AUC ${res[H.k].mean.toFixed(3)} ± ${res[H.k].sd.toFixed(3)}   mean improvement over random ×${res[H.k].imp.toFixed(1)}`).join('\n');
      }
      function newGraph() { data = makeGraph(); run(); }
      q('#lh-ex-graph').addEventListener('click', () => { gseed++; newGraph(); });
      q('#lh-ex-split').addEventListener('click', () => { sseed++; run(); });
      q('#lh-ex-avg').addEventListener('click', runAvg);
      kind.addEventListener('change', newGraph);
      frac.addEventListener('input', () => { fraco.textContent = Math.round(+frac.value * 100) + '%'; });
      frac.addEventListener('change', run);
      newGraph();
    })();
  },
  quiz: [
    { q: "In the temporal formulation of link prediction, what is the training graph and what is predicted?", a: ["Train on a random 80% of all edges, predict the other 20%","Train on the slice $G[t_0,t_0']$, predict pairs not linked there that become linked in $G[t_1,t_1']$ with $t_1\\ge t_0'$","Train on $G[t_1,t_1']$, predict links that disappear","Train on node features only"], correct: 1, why: "This is the setting of the notes (Lecture 3) and of Liben-Nowell &amp; Kleinberg: the future window is disjoint from and later than the training window, so there is no leakage from the future." },
    { q: "Nodes $u,v$ share two neighbours: $w_1$ with degree 2 and $w_2$ with degree 100. Which score uses shared neighbours but counts $w_2$ much less than $w_1$?", a: ["Common neighbours","Preferential attachment","Jaccard","Resource allocation $\\sum 1/K(w)$"], correct: 3, why: "CN counts $w_2$ as a full 1. RA adds $1/100$ for $w_2$ against $1/2$ for $w_1$. Adamic–Adar would add $1/\\log 100\\approx0.22$, a milder discount. Jaccard, like CN, counts both the same. PA ignores shared neighbours altogether." },
    { q: "The largest eigenvalue of $A$ is 4. For which $\\beta$ does $\\sum_{\\ell\\ge1}\\beta^\\ell A^\\ell$ converge?", a: ["$\\beta<1/4$","$\\beta<4$","$\\beta<1$","every $\\beta>0$"], correct: 0, why: "The series is geometric in $\\beta A$; it converges iff $\\beta|\\lambda_i|<1$ for all eigenvalues, i.e. $\\beta<1/\\rho(A)=1/4$. Then it equals $(I-\\beta A)^{-1}-I$." },
    { q: "A student says “$(A^3)_{uv}$ is the number of paths of length 3 between $u$ and $v$”. What is the correction?", a: ["It is the number of shortest paths","It counts triangles containing $u$ and $v$","It counts walks, which may revisit nodes, such as $u\\to w\\to u\\to v$","There is no correction"], correct: 2, why: "Powers of $A$ count walks. The Katz index is a sum over walks; that is what gives it the closed form $(I-\\beta A)^{-1}-I$." },
    { q: "On an Erdős–Rényi random graph, what AUC do you expect from common neighbours?", a: ["About 1, since CN is exact","About 0.5: edges are independent, so shared neighbours carry no information about a hidden edge","About 0","It cannot be computed"], correct: 1, why: "In $G(n,p)$ every pair is linked independently with probability $p$, so nothing in the rest of the graph predicts a particular edge. Heuristics work on real networks because of clustering and communities." },
    { q: "You hide 20% of edges but compute Katz scores on the <em>full</em> adjacency matrix. What goes wrong?", a: ["The hidden edges still create walks between other candidate pairs, leaking test information and inflating AUC","Nothing, Katz ignores the edge $(u,v)$ itself","Katz becomes negative","The series no longer converges"], correct: 0, why: "Even if you excluded the term for $(u,v)$ itself, every other hidden edge adds walks that the training graph should not contain. All scores must be computed on $E_{train}$." },
    { q: "Which pair (proximity, HOPE form $S=M_g^{-1}M_\\ell$) is correct?", a: ["Common neighbours: $M_g=I-A$, $M_\\ell=A$","Rooted PageRank: $M_g=I$, $M_\\ell=A^2$","Adamic–Adar: $M_g=I-\\beta A$, $M_\\ell=ADA$","Katz: $M_g=I-\\beta A$, $M_\\ell=\\beta A$"], correct: 3, why: "From the table in Lecture 8: Katz $(I-\\beta A,\\ \\beta A)$, rooted PageRank $(I-\\alpha P,\\ (1-\\alpha)I)$, common neighbours $(I,\\ A^2)$, Adamic–Adar $(I,\\ ADA)$." }
  ]
});
