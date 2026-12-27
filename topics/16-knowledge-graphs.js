/* Knowledge graphs and multi-relational GNNs (L14). */
MLG.page({
  id: 'knowledge-graphs',
  order: 16,
  part: 'Beyond',
  title: 'Knowledge graphs and multi-relational learning',
  short: 'Knowledge graphs',
  lectures: 'L14',
  prereqs: ['gnn-practice', 'embed-factor'],
  blurb: 'When edges carry types, a graph becomes a set of facts (head, relation, tail). You will see how to score a fact (TransE, DistMult, ComplEx, RotatE…), why each scoring function can or cannot express symmetry, inversion and composition, how completion is evaluated with MRR and Hits@K, and how GNNs (R-GCN, CompGCN, GraIL, NBFNet) handle typed edges.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">A knowledge graph is a set of facts, and most of the facts that are missing from it are <em>unknown</em>, not false. Every method here gives each possible fact a score $s(h,r,t)$, and is judged by how high it ranks true facts it never saw. What separates the methods is one question: <strong>which patterns of relations can this score represent?</strong></p></div>

<h2>A graph made of facts</h2>
<p class="prio core"><b>Core</b> Triples and the open-world assumption (0 means unknown). The adjacency tensor is “know the idea”: you will hardly ever use it directly (L14).</p>
<p>Take the fact “Paris is the capital of France”. It has a subject, a verb and an object. We write it as a <strong>triple</strong> $(h,r,t)$: <strong>head</strong>, <strong>relation</strong>, <strong>tail</strong>. Relations are like the verbs of a dictionary.</p>
<p>A <strong>multi-relational graph</strong> is $G=(V,R,E)$, with entities $V$, relation types $R$ and observed triples $E\subseteq V\times R\times V$. It is a <strong>knowledge graph</strong> (KG) when the triples are factual statements, such as $(\text{Ibuprofen},\ \texttt{interacts\_with},\ \text{Warfarin})$. You met typed edges on the <a href="#beyond-simple">beyond simple graphs</a> page; here they are the main object.</p>
<p>With one relation, a graph is a 0/1 matrix. With many, it is a stack of such matrices, one “slice” per relation: the <strong>adjacency tensor</strong> $\mathcal A\in\{0,1\}^{|V|\times|R|\times|V|}$, where $\mathcal A_{h,r,t}=1$ iff $(h,r,t)\in E$. In real KGs almost all its entries are 0.</p>
<div class="fig" id="kg-fig-ten"><div class="figtitle">A small knowledge graph and its tensor slices</div>
  <div class="controls" id="kg-ten-ctrl"></div>
  <div class="stage" id="kg-ten-graph"></div>
  <div class="row"><div class="stage" id="kg-ten-mat"></div><div class="readout" id="kg-ten-read" style="flex:1;min-width:200px"></div></div>
  <p class="cap">Pick a relation: its edges light up and the matrix shows the slice <i>A</i><sub>:, r, :</sub> (rows = head, columns = tail). On the <b>nationality</b> slice the cell (Alice, Italy) is 0, marked “?”: Alice was born in Milan, which is in Italy, so the fact is very likely true. It is simply missing. That is the open-world assumption.</p>
</div>
<p><strong>Open-world assumption.</strong> $\mathcal A_{h,r,t}=0$ usually means <span class="hl">unknown, not false</span>. Many true facts are missing. If the graph does not say where Alice was born, this does not mean that she was never born: nobody wrote it down. (The opposite, the closed world, is a train timetable: if a train is not listed, it does not exist.) This has two consequences that return on the whole page: we have no real negative examples for training, and a “wrong” answer in the evaluation may be true.</p>

<h2>The task: complete the graph by ranking</h2>
<p class="prio core"><b>Core</b> Scoring and ranking, and the three queries. Multi-hop reasoning is “know the idea” (L14).</p>
<p>Think of a <strong>recommender system for facts</strong>: give every candidate a score and show the top. The <strong>plausibility score</strong> $s(h,r,t)\in\mathbb R$ need not be a probability. It only has to put the candidates in order. We can hide any of the three parts:</p>
<div class="tbl"><table>
<tr><th>Query</th><th>What is ranked</th><th>Example</th></tr>
<tr><td>Tail prediction $(h,r,?)$</td><td>$\mathrm{rank}_{t\in V}\ s(h,r,t)$</td><td>$(\text{Paris},\texttt{capitalOf},?)$ should rank France high</td></tr>
<tr><td>Head prediction $(?,r,t)$</td><td>$\mathrm{rank}_{h\in V}\ s(h,r,t)$</td><td>$(?,\texttt{capitalOf},\text{France})$ → Paris</td></tr>
<tr><td>Relation prediction $(h,?,t)$</td><td>$\mathrm{rank}_{r\in R}\ s(h,r,t)$</td><td>$(\text{Paris},?,\text{France})$ → capitalOf (or locatedIn, depending on the schema)</td></tr>
</table></div>
<p>The ranking depends on the query, and you can use the schema to shorten it: for $(\text{Paris},\texttt{capitalOf},?)$ rank only countries. Relation prediction is what makes this richer than plain link prediction, because the model must find the <em>type</em> of the missing edge.</p>
<p>Classical AI writes rules by hand: $(h,\texttt{bornIn},t_1)\wedge(t_1,\texttt{locatedIn},t_2)\Rightarrow(h,\texttt{nationality},t_2)$. Here the model learns such regularities from data. Using a chain of facts is called <strong>multi-hop reasoning</strong>: $\text{Alice}\xrightarrow{\texttt{bornIn}}\text{Milan}\xrightarrow{\texttt{locatedIn}}\text{Italy}$ supports $(\text{Alice},\texttt{nationality},\text{Italy})$.</p>

<h2>Learning the score from true and corrupted facts</h2>
<p class="prio core"><b>Core</b> The score function, which is the decoder, is the central point. Reconstructing the full tensor is “know the idea”: know why it is too expensive (L14).</p>
<p>The template is the one of <a href="#embed-factor">node embeddings</a>, with a relation in the middle:</p>
<ul>
<li>a <strong>shallow encoder</strong> stores one vector $z_h\in\mathbb R^d$ per entity;</li>
<li>a <strong>multi-relational decoder</strong> takes the head vector, the relation and the tail vector, and returns one number, the score: $s(h,r,t)=\mathrm{DEC}(z_h,r,z_t)$.</li>
</ul>
<p>“Shallow” means that the encoder is only a table: to encode Paris, read the row of Paris. At the start the vectors are random, and training moves them. So all the intelligence is in the decoder: its formula decides what the vectors must look like for true facts to get high scores.</p>
<p><strong>First idea: rebuild the whole tensor.</strong> Ask for a score close to 1 where the tensor has a 1, and close to 0 where it has a 0. This is <strong>tensor factorisation</strong>: a huge table explained with a few vectors. It fails for two reasons:</p>
<ul>
<li><strong>Too expensive.</strong> You must visit every cell, and there are $|V|^2|R|$ of them. With 10,000 entities and 100 relations this is already 10 billion.</li>
<li><strong>Wrong message.</strong> It treats every 0 as a confident “false”, against the open-world assumption.</li>
</ul>
<details class="think"><summary><span>Tensor factorisation as a formula</span></summary><div>
<p>With $\Theta$ all the parameters (vectors of entities and relations), minimise the squared error on every cell:</p>
<div class="formula">$$\min_\Theta\ \sum_{h\in V}\sum_{r\in R}\sum_{t\in V}\big(\mathrm{DEC}(z_h,r,z_t)-\mathcal A_{h,r,t}\big)^2$$</div>
<p>One pass costs $O(|V|^2|R|)$.</p></div></details>
<p><strong>What we do instead: corrupt true facts.</strong> Take a true triple and replace its head or its tail with a random entity. $(\text{Paris},\texttt{capitalOf},\text{France})$ becomes $(\text{Milan},\texttt{capitalOf},\text{France})$, $(\text{Paris},\texttt{capitalOf},\text{Germany})$ or $(\text{Paris},\texttt{capitalOf},\text{Apple})$. The usual ratio is 5 or 10 corrupted facts per true one. The true fact must score higher than all of them. With $N(h,r,t)$ the set of its corrupted versions, the <strong>logistic loss</strong> is</p>
<div class="formula">$$\mathcal L = \underbrace{-\log\sigma\big(s(h,r,t)\big)}_{\text{pushes the true fact up}}\; \underbrace{-\sum_{(h',r,t')\in N(h,r,t)}\log\sigma\big(-s(h',r,t')\big)}_{\text{pushes the corrupted facts down}}$$</div>
<p>This is $\mathcal L_\text{link}$ from <a href="#gnn-practice">GNNs in practice</a>, with relations added: a binary classification of observed against corrupted. The sigmoid $\sigma$ turns a score into a probability, and $-\log$ turns the probability of the right answer into a penalty.</p>
<div class="tbl"><table>
<tr><th>Fact</th><th>Score</th><th>Penalty</th><th>What training does</th></tr>
<tr><td>(Paris, capitalOf, France), true</td><td>2</td><td>0.127</td><td>almost nothing, it is already high</td></tr>
<tr><td>(Paris, capitalOf, Germany), corrupted</td><td>1</td><td><strong>1.313</strong></td><td>pushes the score down: it is too high</td></tr>
<tr><td>(Paris, capitalOf, Apple), corrupted</td><td>−3</td><td>0.049</td><td>almost nothing, it is already low</td></tr>
</table></div>
<p>The loss is the sum, 1.489, and most of it comes from Germany.</p>
<div class="warn box"><div class="lbl">False negatives</div><p>A corrupted triple can be true. Corrupt $(\text{Paris},\texttt{locatedIn},\text{France})$ into $(\text{Paris},\texttt{locatedIn},\text{Europe})$, and you teach the model that a true fact is false. Corrupting the relation is risky in the same way. In an open-world KG this cannot be avoided: negative sampling is a <strong>heuristic</strong>, not a source of guaranteed negative labels.</p></div>
<p>When you split the edges into training, validation and test, keep the same proportion of relation types in each part (a stratified split). Otherwise a rare relation could be only in the test, and the model would never have seen it.</p>

<h3>Self-adversarial negatives: spend time on the hard ones</h3>
<p class="prio know"><b>Know the idea</b> Briefly (L14).</p>
<p>$(\text{Paris},\texttt{capitalOf},\text{Banana})$ is easy to reject and teaches almost nothing. $(\text{Paris},\texttt{capitalOf},\text{Germany})$ is a useful mistake. Hard negatives make the boundary harder to learn, but the model more robust on new data.</p>
<p>So the RotatE paper gives each negative a <strong>weight</strong>: the more plausible the current model finds it, the more it counts in the loss. The weights are a softmax of the scores, so they are positive and sum to 1. For example, if Germany has score 2 and Banana has score $-3$, their weights are 0.993 and 0.007: the loss is practically only about Germany. The name says that the model itself picks the negatives that fool it most.</p>
<details class="think"><summary><span>The weights as a formula</span></summary><div>
<p>For the negatives $(h'_j,r,t'_j)$, $j=1,\dots,m$:</p>
<div class="formula">$$p_j=\frac{\exp\big(\alpha\, s(h'_j,r,t'_j)\big)}{\sum_{k=1}^m\exp\big(\alpha\, s(h'_k,r,t'_k)\big)},\qquad \text{negative part of the loss: } -\sum_{j=1}^m p_j\log\sigma\big(-s(h'_j,r,t'_j)\big)$$</div>
<p>The number $\alpha$ sets the sharpness. With $\alpha=0$ all the weights are equal; with a large $\alpha$ only the hardest negative counts. The example uses $\alpha=1$. No gradient flows through $p_j$: the weights are treated as fixed numbers. The paper also adds a margin $\gamma$ inside the sigmoids.</p></div></details>
<div class="fig" id="kg-fig-adv"><div class="figtitle">Self-adversarial weights for (Paris, capitalOf, ?)</div>
  <div class="controls"><label>sharpness α <input type="range" id="kg-adv-a" min="0" max="3" step="0.05" value="1"><output id="kg-adv-ao"></output></label></div>
  <div class="stage" id="kg-adv-stage"></div>
  <div class="readout" id="kg-adv-read"></div>
  <p class="cap">At α = 0 every negative gets weight 1/6 (uniform sampling). Raise α and the weight moves to the plausible mistakes (Germany, Lyon), while Banana and Tuesday stop mattering.</p>
</div>

<h2>The key question: which relation patterns can the score represent?</h2>
<p class="prio core"><b>Core</b> Check it for each model. Inversion and composition are less important (L14).</p>
<p>If Ann is married to Ben, Ben is married to Ann. If Alice is a parent of Bob, Bob is not a parent of Alice. These are <strong>patterns</strong> of relations. If the model can respect a pattern, it can <em>complete</em> facts with it: it has seen that Ann is married to Ben, and it gives a high score to the opposite direction, which nobody wrote.</p>
<p>What does it mean that a score “can represent” a pattern? The formula is fixed, and only the vectors can change. So ask: <strong>are there any vectors that give high scores to the true facts and low scores to the false ones?</strong> If there are none, training for longer or on more data does not help. It is like fitting a straight line to a circle. The patterns to check:</p>
<div class="tbl"><table>
<tr><th>Pattern</th><th>Logical form</th><th>Example</th></tr>
<tr><td>Symmetry</td><td>$r(x,y)\Rightarrow r(y,x)$</td><td>marriedTo, friendOf</td></tr>
<tr><td>Antisymmetry</td><td>$r(x,y)\Rightarrow \neg r(y,x)$</td><td>parentOf, capitalOf</td></tr>
<tr><td>Inversion</td><td>$r_1(x,y)\Leftrightarrow r_2(y,x)$</td><td>hasPart / partOf, directed / directedBy</td></tr>
<tr><td>Composition</td><td>$r_1(x,y)\wedge r_2(y,z)\Rightarrow r_3(x,z)$</td><td>bornIn ∘ locatedIn ⇒ nationality</td></tr>
<tr><td>One-to-many</td><td>one head, many tails</td><td>hasAuthor, hasGenre, Italy hasCity …</td></tr>
</table></div>
<p><strong>A practical rule:</strong> look at which types of relation are frequent in <em>your</em> graph, then choose the decoder. Many antisymmetric relations? Avoid DistMult.</p>
<p>The decoders below share the same three ingredients, and there is no complex idea to remember: an inner product or a distance, negative sampling, and the logistic loss. For each one, ask two questions: how does the relation act on the head? And what happens if you swap head and tail? In the formulas, $r$ also names the vector of the relation.</p>
<p>They form two families. RESCAL, DistMult and ComplEx <strong>multiply</strong>: they measure how well head, relation and tail match. TransE and RotatE <strong>move</strong>: the relation carries the head to a new point, and they measure how far the tail is from it.</p>

<h3>RESCAL: one full matrix per relation</h3>
<div class="box"><div class="lbl">RESCAL in three lines</div><ol>
<li><strong>Start:</strong> one vector per entity, and one full $d\times d$ matrix per relation.</li>
<li><strong>Transform:</strong> the relation picks its matrix, and the matrix transforms the head.</li>
<li><strong>Compare:</strong> a dot product says how well the transformed head matches the tail.</li>
</ol><p>So it is the most flexible of the products, and the most expensive.</p></div>
<div class="formula">$$s(h,r,t)=z_h^\top R_r\, z_t=\sum_{i=1}^d\sum_{j=1}^d z_{h,i}\,(R_r)_{ij}\,z_{t,j}$$</div>
<p>Read each entry of a vector as a property. Then the entry $(i,j)$ of the matrix answers: “if the head has property $i$ and the tail has property $j$, how much does this support the fact?”.</p>
<p><strong>Example.</strong> Property 1 is “is a city” and property 2 is “is a country”. Paris is $z_h=(1,0)$ and France is $z_t=(0,1)$. For capitalOf we want the pair city → country, so $R_r=\begin{bmatrix}0&1\\0&0\end{bmatrix}$. The score of (Paris, capitalOf, France) is 1. After swapping it is 0. So direction is no problem.</p>
<p><strong>The price</strong> is $O(d^2)$ parameters per relation, $O(|R|d^2)$ in total. With $d=200$ this is 40,000 numbers for each relation. A rare relation has perhaps 20 facts to learn them from, so the matrix learns those facts by heart and does not generalise (<strong>overfitting</strong>). This is the bilinear edge head of the previous page, with one matrix per relation.</p>

<h3>DistMult: cheap, but blind to direction</h3>
<div class="box"><div class="lbl">DistMult in three lines</div><ol>
<li><strong>Start:</strong> RESCAL, but keep only the diagonal of each matrix. A relation is now a vector $r$ of $d$ numbers.</li>
<li><strong>Multiply:</strong> for each property, multiply three numbers: head, relation, tail.</li>
<li><strong>Add up</strong> the $d$ products.</li>
</ol><p>So 40,000 numbers per relation become 200, but the model cannot see who is the head and who is the tail.</p></div>
<div class="formula">$$s(h,r,t)=\langle z_h,r,z_t\rangle=\sum_{i=1}^d z_{h,i}\,r_i\,z_{t,i}$$</div>
<p>The number $r_i$ says how much it matters, for this relation, that head and tail <em>share</em> property $i$. A relation costs only $O(d)$.</p>
<p><strong>The problem.</strong> A product does not depend on the order: $2\cdot3\cdot5=5\cdot3\cdot2$. So direction is lost, $\langle z_h,r,z_t\rangle=\langle z_t,r,z_h\rangle$. With $z_h=(1,2)$, $r=(3,1)$ and $z_t=(2,1)$ the score is $1\cdot3\cdot2+2\cdot1\cdot1=8$. Swapped, it is $2\cdot3\cdot1+1\cdot1\cdot2=8$ again.</p>
<p>DistMult is <span class="hl">forced to be symmetric</span>. If $(\text{Alice},\texttt{parentOf},\text{Bob})$ is true, then $(\text{Bob},\texttt{parentOf},\text{Alice})$ gets exactly the same score. This is perfect for marriedTo and wrong for parentOf.</p>

<h3>ComplEx: the same product, with the symmetry broken</h3>
<p class="prio core"><b>Core</b> Among the most used. Know the trick, not the algebra (L14).</p>
<div class="box"><div class="lbl">ComplEx in three lines</div><ol>
<li><strong>Start:</strong> DistMult, but every entry of every vector is a complex number, that is, an arrow in the plane.</li>
<li><strong>Break the symmetry:</strong> before multiplying, mirror the tail (take its conjugate). Now head and tail play different roles.</li>
<li><strong>Get a score:</strong> add up the products and keep only the real part, because a score must be a real number.</li>
</ol><p>So it is as cheap as DistMult, but it can also say “yes in this direction, no in the other”.</p></div>
<p><strong>The little you need about complex numbers.</strong> Here $i^2=-1$. The number $a+ib$ is the point $(a,b)$ of the plane, so it is an arrow with a length and an angle. Multiplying two of them multiplies the lengths and <em>adds the angles</em>. The <strong>conjugate</strong> $\overline{a+ib}=a-ib$ is the mirror image: its angle changes sign.</p>
<div class="formula">$$s(h,r,t)=\mathrm{Re}\Big(\sum_{i=1}^d z_{h,i}\,r_i\,\overline{z_{t,i}}\Big)$$</div>
<p><strong>Why the conjugate helps.</strong> Look at one term of the sum. The angles of head and relation are added, and the angle of the tail is <em>subtracted</em>. So the model sees the angle <em>from the tail to the head</em>, and this angle changes sign when you swap them. The term is largest when the total angle is 0, that is, when the arrow of the head, turned by the angle of the relation, points like the arrow of the tail.</p>
<p><strong>Example</strong> in one dimension. All arrows have length 1: $z_h=1$ (angle 0°), $r=i$ (90°), $z_t=i$ (90°).</p>
<div class="tbl"><table>
<tr><th>Fact</th><th>Total angle</th><th>Score</th></tr>
<tr><td>$(h,r,t)$</td><td>0° + 90° − 90° = 0°</td><td>$\mathrm{Re}(1\cdot i\cdot(-i))=1$</td></tr>
<tr><td>$(t,r,h)$, swapped</td><td>90° + 90° − 0° = 180°</td><td>$\mathrm{Re}(i\cdot i\cdot 1)=-1$</td></tr>
</table></div>
<p><strong>Each relation chooses its behaviour.</strong> The <em>real</em> part of $r$ controls a symmetric term and the <em>imaginary</em> part an antisymmetric one. So marriedTo can learn a real $r$, parentOf an imaginary one, and any mix is possible. The cost is still $O(d)$ (a complex dimension counts as two real ones).</p>
<details class="think"><summary><span>The algebra in one dimension</span></summary><div>
<p>With $h=h_1+ih_2$, $r=r_1+ir_2$, $t=t_1+it_2$:</p>
<div class="formula">$$\mathrm{Re}\big(h\,r\,\bar t\big) = r_1\,\underbrace{(h_1t_1+h_2t_2)}_{\text{symmetric in }h,t} \;+\; r_2\,\underbrace{(h_1t_2-h_2t_1)}_{\text{antisymmetric in }h,t}$$</div>
<p>The second term flips sign when head and tail are swapped. A relation with $r_2=0$ is symmetric, one with $r_1=0$ is antisymmetric, and anything in between is possible.</p>
</div></details>
<div class="fig" id="kg-fig-cx"><div class="figtitle">DistMult vs ComplEx: swap head and tail</div>
  <div class="controls">
    <button class="btn ghost" id="kg-cx-sym" type="button">symmetric relation (r = 1 + 0i)</button>
    <button class="btn ghost" id="kg-cx-anti" type="button">antisymmetric relation (r = 0 + 1i)</button>
    <button class="btn ghost" id="kg-cx-rnd" type="button">random</button>
  </div>
  <div class="controls" id="kg-cx-sl"></div>
  <div class="row"><div class="stage" id="kg-cx-bars"></div><div class="readout" id="kg-cx-read" style="flex:1;min-width:220px"></div></div>
  <p class="cap">The same six numbers are read two ways: as real 2-D vectors for DistMult, and as one complex number each for ComplEx (first slider = real part, second = imaginary part). DistMult's two bars are always equal, whatever you do. ComplEx's bars differ as soon as the relation has an imaginary part; with r = 0 + 1i they are exact opposites.</p>
</div>

<h3>TransE: a relation is a translation</h3>
<p class="prio core"><b>Core</b> The geometric idea and the one-to-many failure (L14).</p>
<div class="box"><div class="lbl">TransE in three lines</div><ol>
<li><strong>Start:</strong> one vector per entity (a point) and one vector per relation (a step to make).</li>
<li><strong>Move:</strong> start at the head and add the relation. You land on a point.</li>
<li><strong>Measure:</strong> the closer the tail is to that point, the higher the score.</li>
</ol><p>So it does not multiply properties: it <em>travels</em>. The same step must work for all the facts of the relation.</p></div>
<p>The idea comes from word2vec: the step from a capital to its country should always be the same, so $z_\text{Paris}+r_\texttt{capitalOf}\approx z_\text{France}$ and $z_\text{Rome}+r_\texttt{capitalOf}\approx z_\text{Italy}$. The score is minus the distance from the landing point, so 0 is the best possible value:</p>
<div class="formula">$$s(h,r,t) = -\Vert z_h + r - z_t\Vert_p,\qquad p\in\{1,2\}$$</div>
<p>($p$ chooses how to measure the distance: 1 sums the absolute differences, 2 is the usual straight line.) It is simple and scalable: finding the tail is like a nearest-neighbour search around $z_h+r$.</p>
<p>The geometry tells you what works:</p>
<ul>
<li><strong>Inversion and composition work.</strong> Go back with $-r$; chain two relations with $r_3=r_1+r_2$.</li>
<li><strong>Symmetry fails.</strong> If the step $r$ takes $a$ to $b$, the same step cannot take $b$ back to $a$, unless the step is zero. In formulas: if $a+r\approx b$ and $b+r\approx a$, adding gives $2r\approx 0$. So $r\approx0$, and then $a\approx b$.</li>
<li><strong>One-to-many fails.</strong> From one head you land on <em>one</em> point, but there are many true tails. They must all sit near that point, so they collapse onto each other. The notes call it <strong>embedding collapse</strong>: hasAuthor, hasGenre and locatedNear are hard.</li>
</ul>
<p><strong>Example of the collapse.</strong> Italy is at $(1,1)$ and hasCity is the step $(2,0)$, so you land on $(3,1)$. If Rome is at $(3,1)$ its score is 0, perfect. If Milan is at $(3,3)$ its score is $-2$, although the fact is just as true. To fix it, training moves Milan to $(3,1)$ too. Now the model cannot tell Rome from Milan in <em>any</em> other question.</p>

<h3>RotatE: a relation is a rotation</h3>
<p class="prio know"><b>Know the idea</b> TransE with a rotation instead of a sum (L14).</p>
<div class="box"><div class="lbl">RotatE in three lines</div><ol>
<li><strong>Start:</strong> each entry of an entity is a point in a plane (a complex number). Each entry of a relation is an <em>angle</em>.</li>
<li><strong>Move:</strong> turn every point of the head by the angle of the relation.</li>
<li><strong>Measure:</strong> the closer the result is to the tail, the higher the score.</li>
</ol><p>So it is TransE with a turn in place of a step. The gain is symmetry: a step repeated twice takes you further away, but half a turn repeated twice brings you back.</p></div>
<div class="formula">$$s(h,r,t) = -\Vert z_h\circ r - z_t\Vert,\qquad r_i=e^{i\theta_i},\quad |r_i|=1$$</div>
<p>Here $\circ$ multiplies entry by entry. The number $e^{i\theta_i}$ is the arrow of length 1 with angle $\theta_i$. Multiplying by it adds $\theta_i$ to the angle and leaves the length as it is: a pure rotation.</p>
<ul>
<li><strong>Symmetry</strong>: rotate by $\pi$, half a turn (or by $0$). From $a=1$ you go to $b=-1$, and the same relation takes you back to $1$. With other angles the relation is antisymmetric.</li>
<li><strong>Inversion</strong>: the inverse relation rotates by $-\theta$.</li>
<li><strong>Composition</strong>: angles add. A turn of 30° and then one of 45° is a turn of 75°, so $r_1\circ r_2\approx r_3$.</li>
<li><strong>One-to-many</strong> still fails: a head lands on a single point.</li>
</ul>
<details class="think"><summary><span>The rotation in formulas</span></summary><div>
<p>By Euler's formula, $e^{i\theta_i}=\cos\theta_i+i\sin\theta_i$. If $z_{h,i}=\rho_ie^{i\phi_i}$, then $z_{h,i}r_i=\rho_ie^{i(\phi_i+\theta_i)}$: the length stays the same and the angle grows by $\theta_i$. Composition is $e^{i\theta_1}e^{i\theta_2}=e^{i(\theta_1+\theta_2)}$.</p></div></details>
<div class="fig wide" id="kg-fig-geo"><div class="figtitle">TransE vs RotatE playground</div>
  <div class="controls">
    <button class="btn ghost on" id="kg-geo-te" type="button">TransE (translate)</button>
    <button class="btn ghost" id="kg-geo-re" type="button">RotatE (rotate)</button>
    <label>relation <select id="kg-geo-rel"><option value="cap">capitalOf (1-to-1)</option><option value="mar">marriedTo (symmetric)</option><option value="has">hasCity (1-to-many)</option></select></label>
    <label>head <select id="kg-geo-head"></select></label>
  </div>
  <div class="controls">
    <label id="kg-geo-lx">r<sub>x</sub> <input type="range" id="kg-geo-rx" min="-3" max="3" step="0.05" value="0"><output id="kg-geo-rxo"></output></label>
    <label id="kg-geo-ly">r<sub>y</sub> <input type="range" id="kg-geo-ry" min="-3" max="3" step="0.05" value="0"><output id="kg-geo-ryo"></output></label>
    <label id="kg-geo-lt">θ <input type="range" id="kg-geo-th" min="-180" max="180" step="1" value="0"><output id="kg-geo-tho"></output></label>
    <button class="btn" id="kg-geo-fit" type="button">fit r to the facts</button>
  </div>
  <div class="row"><div class="stage" id="kg-geo-plane"></div><div style="flex:1;min-width:240px;display:flex;flex-direction:column;gap:10px"><div class="stage" id="kg-geo-rank"></div><div class="readout" id="kg-geo-read"></div></div></div>
  <p class="cap">Each model has its own (hand-placed) embedding table; drag any entity to move it. The arrow shows where the relation sends the chosen head; candidates are ranked by distance to that point. Try <b>marriedTo</b>: TransE's best fit is r = 0 and the error stays at twice the Ann–Ben distance unless you drag Ann onto Ben. RotatE fits it exactly with θ = 180°, because Ann and Ben sit on opposite sides of the origin. Try <b>hasCity</b>: neither model can hit Rome and Milan from one head with one relation.</p>
</div>

<h3>ConvE: a very small CNN as decoder</h3>
<p class="prio know"><b>Know the idea</b> Know the pipeline: it is a very small CNN (L14).</p>
<p>In the models above, entry $i$ of the head meets very few other numbers: in DistMult only entry $i$ of the relation and of the tail. To get richer combinations you would need longer vectors. ConvE mixes the entries with a small neural network instead. It uses a <strong>convolution</strong>, the operation used on images: a small window of weights (a <strong>filter</strong>) slides over a grid of numbers and combines the numbers that are close to each other.</p>
<ol>
<li><strong>Make a picture.</strong> Reshape $z_h$ and $r$, both of length $d$, into two small grids. For example, 200 numbers become a $10\times20$ grid.</li>
<li><strong>Mix.</strong> Put one grid on top of the other and slide the filters over them.</li>
<li><strong>Summarise.</strong> Flatten the result and project it to $d$ numbers. Call this vector $g(h,r)$: it is the model's guess of what the tail looks like.</li>
<li><strong>Compare.</strong> A dot product with every candidate tail: $s(h,r,t)=g(h,r)^\top z_t$.</li>
</ol>
<p>The vector is not an image, so the reshape is a bit of a cheat: it creates a “nearby” that the vector does not have. But it lets the filters mix the dimensions. In the end ConvE is <strong>like RESCAL with a more general transformation of the head</strong>. It is more expressive than a product of three numbers, and it saves parameters because the same filters are used everywhere.</p>
<details class="think"><summary><span>ConvE in formulas, and how it is trained</span></summary><div>
<p>The grids are in $\mathbb R^{d_w\times d_h}$ with $d=d_wd_h$. With filters $\Omega$, a nonlinearity $f$ and a projection matrix $W$: $T=f([z_h;r]*\Omega)$, then $g(h,r)=f(\mathrm{vec}(T)W)$.</p>
<p>It is trained with three standard helpers. <strong>Dropout</strong> switches off random entries, so the model does not learn the data by heart. <strong>Batch norm</strong> keeps the numbers on a common scale. <strong>Label smoothing</strong> replaces the targets 1 and 0 with slightly softer ones, so the model is not pushed to be absolutely sure.</p></div></details>

<h3>The answer, model by model</h3>
<p>✓ means that some choice of vectors respects the pattern, ✗ that no useful choice does.</p>
<div class="tbl"><table>
<tr><th>Model</th><th>Score $s(h,r,t)$</th><th>Params / rel.</th><th>Symmetry</th><th>Antisym.</th><th>Inversion</th><th>Composition</th><th style="white-space:nowrap">1-to-N</th></tr>
<tr><td>RESCAL</td><td>$z_h^\top R_r z_t$</td><td>$O(d^2)$</td><td class="yes">✓ D</td><td class="yes">✓ N</td><td class="yes">✓ D</td><td>n.d.</td><td>n.d.</td></tr>
<tr><td>TransE</td><td>$-\Vert z_h+r-z_t\Vert_p$</td><td>$O(d)$</td><td class="no">✗ R</td><td class="yes">✓ R</td><td class="yes">✓ R</td><td class="yes">✓ R</td><td class="no">✗ N</td></tr>
<tr><td>DistMult</td><td>$\sum_i z_{h,i}r_iz_{t,i}$</td><td>$O(d)$</td><td class="yes">✓ N R</td><td class="no">✗ N R</td><td class="no">✗ R</td><td class="no">✗ R</td><td>n.d.</td></tr>
<tr><td>ComplEx</td><td>$\mathrm{Re}(\sum_i z_{h,i}r_i\overline{z_{t,i}})$</td><td>$O(d)$</td><td class="yes">✓ N R</td><td class="yes">✓ N R</td><td class="yes">✓ R</td><td class="no">✗ R</td><td>n.d.</td></tr>
<tr><td>RotatE</td><td>$-\Vert z_h\circ r-z_t\Vert$</td><td>$O(d)$</td><td class="yes">✓ N R</td><td class="yes">✓ R</td><td class="yes">✓ N R</td><td class="yes">✓ N R</td><td class="no">✗ D</td></tr>
<tr><td>ConvE</td><td>$g(h,r)^\top z_t$</td><td>$O(d)$ + shared filters</td><td>n.d.</td><td>n.d.</td><td>n.d.</td><td>n.d.</td><td>n.d.</td></tr>
</table></div>
<p style="font-size:.9rem;color:var(--muted)">Source of each entry: <b>N</b> = the lecture notes, <b>R</b> = the RotatE paper (Table 2), <b>D</b> = follows directly from the score, n.d. = not discussed in either.</p>
<p>Two lines are worth remembering. DistMult fails on direction. TransE fails on symmetry and on one-to-many.</p>
<details class="think"><summary><span>More on the sources of the table</span></summary><div><p>Table 2 of Sun et al. (2019), <em>RotatE</em>, covers TransE, DistMult, ComplEx and RotatE, not RESCAL or ConvE. The D entries: RESCAL is symmetric when $R_r$ is symmetric, and models an inverse pair with $R_{r_2}=R_{r_1}^\top$. RotatE, like TransE, sends a head to a single point $z_h\circ r$, so several distinct tails cannot all be at distance zero.</p></div></details>
<details class="think"><summary><span>Why can TransE model composition but DistMult cannot?</span></summary><div><p>For TransE, $a+r_1\approx b$ and $b+r_2\approx c$ give $a+(r_1+r_2)\approx c$, so $r_3=r_1+r_2$ works for every chain. For DistMult the score of $(a,r_3,c)$ is a single product $\sum_i a_ir_{3,i}c_i$ that never “passes through” $b$, so there is no algebraic way to force it high whenever both links of the chain are high. RotatE inherits composition from TransE (angles add) while also getting symmetry, which TransE lacks.</p></div></details>

<h2>Evaluation: how high is the true answer?</h2>
<p class="prio core"><b>Core</b> MRR, Hits@K and the filtered setting, with a worked example (L14).</p>
<p>Hide the tail of a test triple, score <em>every</em> entity as a candidate, and look at the rank of the true one. A good model puts it near the top. (Papers usually ask the head query too.)</p>
<p><strong>Example.</strong> The model ranks $t_2,t_3,t_1,t_4$ and the truth is $t_1$. Its rank is 3, so its reciprocal rank is $1/3$. It is not in the top 2, so Hits@2 $=0$. Over a set of queries $Q$, take the averages:</p>
<div class="formula">$$\mathrm{MRR}=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\mathrm{rank}_q}\qquad\qquad \mathrm{Hits@}K=\frac{1}{|Q|}\sum_{q\in Q}\mathbb{1}[\mathrm{rank}_q\le K]$$</div>
<ul>
<li><strong>MRR</strong> (mean reciprocal rank) is between 0 and 1 and rewards the first place strongly: 1, then ½, ⅓, … Going from rank 2 to rank 1 gains 0.5, while going from rank 100 to rank 99 gains almost nothing.</li>
<li><strong>Hits@K</strong> is the fraction of queries whose answer is in the top $K$ (often 1, 3, 10). It is coarser: what happens after position $K$ does not matter.</li>
</ul>
<p><strong>Raw or filtered?</strong> In the example, suppose $(h,r,t_3)$ is a known training fact. Then ranking $t_3$ above $t_1$ is not a mistake: it is another true answer. <strong>Raw</strong> evaluation counts it against the model. <strong>Filtered</strong> evaluation first removes every other known true triple (from train, validation and test). Now $t_1$ has rank 2 and Hits@2 $=1$. Filtered is the standard.</p>
<div class="fig wide" id="kg-fig-rk"><div class="figtitle">Raw vs filtered ranking</div>
  <div class="controls">
    <label>query <select id="kg-rk-q"></select></label>
    <button class="btn ghost" id="kg-rk-f" type="button">filtered: off</button>
  </div>
  <div class="row"><div class="stage" id="kg-rk-list"></div><div class="stage" id="kg-rk-sum" style="flex:1;min-width:240px"></div></div>
  <p class="cap">The test answer is highlighted. Rows marked “known” are true facts from the training set. Turn filtering on: they are removed and the answer moves up. The summary averages over all three queries, so you can watch MRR and Hits@3 change. Query 2 has no other true answers, so filtering does nothing there.</p>
</div>
<p><strong>The numbers in the figure.</strong> In query 1 Florence has raw rank 4, below Rome, Milan and Paris. Rome and Milan are known facts, so the filtered rank is 2. Over the three queries, raw MRR is $(1/4+1/2+1/4)/3=0.333$ and filtered MRR is $(1/2+1/2+1/2)/3=0.5$. Hits@3 jumps from $1/3$ to $1$, while Hits@1 stays 0.</p>
<p><strong>The cost.</strong> MRR needs the score of every entity for every query. That is fast for factorization models and slow for GNNs. So people cut the test queries or the candidates, and the result is no longer the exact MRR.</p>
<details class="think"><summary><span>The code, and a trap in PyG's evaluation</span></summary><div>
<pre><code>import torch
from torch_geometric.datasets import FB15k_237
from torch_geometric.nn import RotatE          # also TransE, DistMult, ComplEx

train = FB15k_237('data/FB15k', split='train')[0]
val   = FB15k_237('data/FB15k', split='val')[0]
model = RotatE(num_nodes=train.num_nodes, num_relations=train.num_edge_types,
               hidden_channels=50, margin=9.0)
loader = model.loader(head_index=train.edge_index[0], rel_type=train.edge_type,
                      tail_index=train.edge_index[1], batch_size=1000, shuffle=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, 501):
    for h, r, t in loader:
        opt.zero_grad()
        loss = model.loss(h, r, t)             # corrupts heads/tails uniformly at random
        loss.backward(); opt.step()

with torch.no_grad():
    mean_rank, mrr, hits10 = model.test(head_index=val.edge_index[0], rel_type=val.edge_type,
                                        tail_index=val.edge_index[1], batch_size=20000, k=10)</code></pre>
<p><strong>Watch out.</strong> PyG's built-in <code>model.test</code> ranks tails only and does <strong>not</strong> filter, so its numbers are raw, and lower than the filtered numbers papers report. Its <code>loss</code> uses uniform negatives, not self-adversarial ones. If you reproduce a paper, write a filtered evaluation (mask every known true tail for the query except the test one, and do the same for heads) and say which protocol you used.</p>
</div></details>

<h2>R-GCN: message passing with typed edges</h2>
<p class="prio none"><b>No label</b> This part comes from the notes of L14; no priority is suggested. It does not mean unimportant.</p>
<p>So far each entity has a vector in a table. This works well for known entities. The notes list three limits:</p>
<ol>
<li>node features and local structure are not used as input;</li>
<li>a new entity has no vector without retraining;</li>
<li>chains of facts count only indirectly, through the score.</li>
</ol>
<p>The fix is a GNN encoder that respects the edge types.</p>
<div class="box"><div class="lbl">R-GCN in three lines</div><ol>
<li><strong>Start:</strong> a GCN, where every node averages the vectors of its neighbours.</li>
<li><strong>Separate by relation:</strong> neighbours of type bornIn, worksAt and partOf say different things, so each type has its own matrix. Average inside each type, then sum over the types.</li>
<li><strong>Add the node itself</strong>, with one more matrix, and apply a nonlinearity.</li>
</ol><p>So the vector of an entity is no longer read from a table: it is <em>computed</em> from its typed neighbourhood.</p></div>
<p>In symbols, $\mathcal N_r(u)=\{v\in V:(v,r,u)\in E\}$ are the neighbours that reach $u$ through relation $r$, and $W_r$ is the matrix of that relation:</p>
<div class="formula">$$h_u^{(k)}=\sigma\Big(\underbrace{\sum_{r\in R}\sum_{v\in\mathcal N_r(u)}\frac{1}{c_{u,r}}W_r^{(k)}h_v^{(k-1)}}_{\text{message } m_u^{(k)}} + \underbrace{W_0^{(k)}h_u^{(k-1)}}_{\text{the node itself}}\Big)$$</div>
<p>$c_{u,r}$ normalises, typically $c_{u,r}=|\mathcal N_r(u)|$, and $\sigma$ is a nonlinearity.</p>
<p><strong>The problem</strong> is the same as in RESCAL: $O(|R|d^2)$ parameters per layer. Many relations are rare, so their matrices overfit. The fix is <strong>basis decomposition</strong>. All relations share a few <em>ingredients</em>, the $B$ basis matrices $V_b$. Each relation owns only its <em>recipe</em>, the $B$ numbers $a_{r,b}$ that say how much of each ingredient to use:</p>
<div class="formula">$$W_r^{(k)}=\sum_{b=1}^B a_{r,b}^{(k)}\,V_b^{(k)}$$</div>
<p>Parameters per layer, self-loop included, drop from $(|R|+1)d^2$ to $Bd^2+|R|B+d^2$. With 100 relations, $d=100$ and $B=10$, they go from 1,010,000 to 111,000. A rare relation now has only 10 numbers of its own to learn, and the ingredients are learned from all the facts together.</p>
<p>For link prediction R-GCN is the encoder and DistMult the decoder: $s(u,r,v)=\langle h_u^{(K)},r,h_v^{(K)}\rangle$.</p>
<div class="fig wide" id="kg-fig-rg"><div class="figtitle">Relational message passing and the parameter budget</div>
  <div class="controls">
    <button class="btn ghost on" id="kg-rg-m0" type="button">R-GCN messages</button>
    <button class="btn ghost" id="kg-rg-m1" type="button">CompGCN messages</button>
    <label><input type="checkbox" id="kg-rg-inv"> add inverse edges</label>
    <label>φ <select id="kg-rg-phi"><option value="sub">subtraction</option><option value="mult">multiplication</option><option value="corr">circular correlation</option></select></label>
  </div>
  <div class="row"><div class="stage" id="kg-rg-graph"></div><div class="readout" id="kg-rg-msg" style="flex:1;min-width:240px"></div></div>
  <div class="controls">
    <label>relations |R| <input type="range" id="kg-rg-R" min="0" max="3" step="0.05" value="2.37"><output id="kg-rg-Ro"></output></label>
    <label>dimension d <input type="range" id="kg-rg-d" min="8" max="512" step="8" value="200"><output id="kg-rg-do"></output></label>
    <label>bases B <input type="range" id="kg-rg-B" min="1" max="100" step="1" value="30"><output id="kg-rg-Bo"></output></label>
  </div>
  <div class="stage" id="kg-rg-bars"></div>
  <p class="cap">Click an entity to see the message it receives. Edge colours are relation types. With “add inverse edges” the node also hears from the edges it is the head of (Inception then hears from SciFi and Action through genre⁻¹), which R-GCN and CompGCN both do in practice. Below, parameters per layer (log scale): R-GCN with full matrices grows like |R|·d², basis decomposition and CompGCN grow like |R|·B and |R|·d.</p>
</div>
<p><strong>Decagon</strong> is a multi-relational GCN for <strong>polypharmacy side effects</strong> (effects of taking two drugs together). Its graph has protein–protein, drug–target and drug–drug edges, and each side effect is its own edge type, so it predicts triples $(\text{drug}_1,\texttt{sideEffectType},\text{drug}_2)$. The method scales to hundreds of relation types.</p>
<details class="think"><summary><span>R-GCN in code</span></summary><div>
<pre><code>from torch_geometric.nn import RGCNConv
conv1 = RGCNConv(in_channels, 64, num_relations, num_bases=30)   # basis decomposition
conv2 = RGCNConv(64, n_out, num_relations, num_bases=30)
h = conv2(F.relu(conv1(x, edge_index, edge_type)), edge_index, edge_type)
# featureless KG: pass x=None and in_channels=num_nodes (one learned input vector per entity)</code></pre>
</div></details>

<h2>Three steps beyond R-GCN</h2>
<p class="prio none"><b>No label</b> As above: from the notes of L14.</p>
<div class="tbl"><table>
<tr><th>Model</th><th>What was missing</th><th>Its idea</th></tr>
<tr><td>CompGCN</td><td>in R-GCN a relation only selects a matrix</td><td>each relation gets its own vector, updated at each layer</td></tr>
<tr><td>GraIL</td><td>new entities have no embedding</td><td>look only at the subgraph around head and tail</td></tr>
<tr><td>NBFNet</td><td>a node has the same vector whatever the question</td><td>represent the <em>pair</em> through the paths that join it, given the query</td></tr>
</table></div>

<h3>CompGCN: relations get their own embeddings</h3>
<div class="box"><div class="lbl">CompGCN in three lines</div><ol>
<li><strong>Start:</strong> a vector $h_v$ per entity <em>and</em> a vector $h_r$ per relation, both of length $d$.</li>
<li><strong>Compose:</strong> before sending a message, combine the vector of the neighbour with the vector of the relation: $\phi(h_u,h_r)$.</li>
<li><strong>Transform and sum</strong> with only three matrices: one for original edges, one for inverse edges, one for the self-loop.</li>
</ol><p>So the vectors $h_r$ say <em>what a relation means</em>, and the three matrices say <em>in which direction it is used</em>. A new relation costs a vector (and one for its inverse), not a matrix.</p></div>
<div class="formula">$$h_v^{(k+1)}=\sigma\Big(\sum_{(u,r)\in\mathcal N(v)}\underbrace{W_{\lambda(r)}^{(k)}\,\phi\big(h_u^{(k)},h_r^{(k)}\big)}_{\text{message from }u\text{ to }v}\Big)$$</div>
<p>Read $\phi(h_u,h_r)$ as “node $u$, seen through relation $r$”. So $(\text{Paris},\texttt{capitalOf},\text{France})$ and $(\text{Paris},\texttt{locatedIn},\text{France})$ send different messages. The symbol $\lambda(r)$ is only the direction of the edge: $W_{\lambda(r)}$ is $W_O$ for an original edge, $W_I$ for an inverse one, $W_S$ for a self-loop.</p>
<p><strong>Why inverse edges?</strong> In $(\text{Paris},\texttt{capitalOf},\text{France})$ the message goes from Paris to France, and Paris would learn nothing. So each edge $(h,r,t)$ gets an inverse $(t,r^{-1},h)$, and each node a self-loop $(h,\top,h)$. The set of relations becomes $R'=R\cup R^{-1}\cup\{\top\}$. Now a node uses outgoing evidence, incoming evidence and its own state.</p>
<p><strong>Example from the notes</strong>: $(\text{Christopher Nolan},\texttt{directed},\text{Inception})$ and $(\text{Inception},\texttt{genre},\text{Science Fiction})$. The message from Nolan to Inception is $W_\texttt{directed}\,h_\text{Nolan}$ in R-GCN and $W_O\,\phi(h_\text{Nolan},h_\texttt{directed})$ in CompGCN. Along the inverse edge $(\text{Inception},\texttt{directed}^{-1},\text{Nolan})$, Nolan receives $W_I\,\phi(h_\text{Inception},h_{\texttt{directed}^{-1}})$. Click Inception and Nolan in the figure above, with “CompGCN messages” on, to see these terms.</p>
<p>Three choices for $\phi$, all without parameters: subtraction (as in TransE), multiplication (as in DistMult) and circular correlation, which is more expressive than multiplication.</p>
<details class="think"><summary><span>The choices of $\phi$, and how the relation vectors are updated</span></summary><div>
<ul>
<li><strong>Subtraction</strong> (TransE-like): $h_u-h_r$ moves the entity in latent space.</li>
<li><strong>Multiplication</strong> (DistMult-like): $h_u\odot h_r$ amplifies or suppresses each dimension, like a gate.</li>
<li><strong>Circular correlation</strong>: $(h_u\star h_r)_i=\sum_{j=0}^{d-1}h_{u,j}\,h_{r,(j+i)\bmod d}$. Every output mixes many input pairs, so it is more expressive than $\odot$.</li>
</ul>
<p>Relation embeddings change at each layer too, $h_r^{(k+1)}=W_\text{rel}^{(k)}h_r^{(k)}$. The final $h_u^{(K)},h_r^{(K)},h_v^{(K)}$ go to any KGE decoder (TransE, DistMult, ConvE). A basis can be used on the relation embeddings, $h_r^{(0)}=\sum_b\alpha_{r,b}v_b$.</p></div></details>

<h3>GraIL: judge a fact by its surroundings</h3>
<p>Is $(\text{Alice},\texttt{livesIn},\text{Milan})$ plausible? You see $\text{Alice}\xrightarrow{\texttt{worksAt}}\text{UniversityOfMilan}\xrightarrow{\texttt{locatedIn}}\text{Milan}$, and that supports it, <em>whoever Alice is</em>. GraIL scores a triple from the <strong>local subgraph around head and tail</strong>, not from entity vectors. So it is <strong>inductive</strong>: it also works on entities it never saw. It learns that worksAt ∘ locatedIn predicts livesIn, which is a rule and not a fact about Alice: <strong>neural rule learning</strong>. It works in four steps:</p>
<ol>
<li><strong>Enclosing subgraph.</strong> Take the $k$-hop neighbourhoods of head and tail and keep the nodes on paths between them, usually $\mathcal N_k(h)\cap\mathcal N_k(t)$: a “local proof context”.</li>
<li><strong>Structural labels.</strong> Each node $i$ gets $\ell(i)=(d(i,h),d(i,t))$, its distances to head and tail; head and tail get the fixed labels $(0,1)$ and $(1,0)$. In the example, UniversityOfMilan is one step from Alice and one from Milan, so its label is $(1,1)$. Any other employer in the same position gets the same label. A label describes the <em>role</em> of a node, not its identity, and this is what makes the method inductive.</li>
<li><strong>Relation-aware GNN.</strong> Run a GNN on the subgraph, where each message has a weight (attention). Its attention depends on the target relation: bornIn ∘ locatedIn should matter for nationality, not for worksAt.</li>
<li><strong>Score.</strong> Pool the subgraph into one vector and turn it into one number with a linear layer.</li>
</ol>
<p><strong>Strengths</strong>: it handles unseen entities, sometimes unseen graphs; it reasons from structure; it is interpretable; it approximates path rules without enumerating them. <strong>Weakness</strong>: one subgraph extraction and one GNN run <em>per candidate triple</em>, which is expensive when you rank all tails of $(u,r,?)$.</p>
<details class="think"><summary><span>GraIL's formulas</span></summary><div>
<p>For the target relation $r_t$, the message to a node $t$ is $a_t^{(k)}=\sum_{r}\sum_{s\in\mathcal N_r(t)}\alpha_{r,r_t,s,t}^{(k)}W_r^{(k)}h_s^{(k-1)}$, with attention weights $\alpha$. After pooling the subgraph to $h_G$, the score of the candidate $(u,r_t,v)$ is $s(u,r_t,v)=W^\top[h_G\oplus h_u\oplus h_v\oplus e_{r_t}]$, where $\oplus$ is concatenation and $e_{r_t}$ the vector of the relation. The path rules it approximates have the form $r_t(X,Y)\leftarrow r_1(X,Z_1)\wedge\dots\wedge r_k(Z_{k-1},Y)$.</p>
</div></details>

<h3>NBFNet: Bellman–Ford with learned operations</h3>
<div class="box"><div class="lbl">NBFNet in three lines</div><ol>
<li><strong>Start:</strong> a query, for example (Alice, nationality, ?). Put a signal on Alice and nothing on the other nodes.</li>
<li><strong>Spread:</strong> at each step, the signal travels along the edges and changes according to their relation. Each node combines what arrives. The rules for changing and combining are learned.</li>
<li><strong>Read:</strong> after $T$ steps, the vector of each node summarises all the paths of length ≤ $T$ from Alice to it, and gives its score.</li>
</ol><p>So one run answers the query for <em>all</em> the candidate tails, while GraIL needs one run per candidate.</p></div>
<p>The idea is that a link is plausible if informative paths connect source and target. For a source $u$, a target $v$ and a query relation $q$, do two things: compose the edges along each path (written $\otimes$), then aggregate over all the paths (written $\oplus$):</p>
<div class="formula">$$h_q(u,v)=\bigoplus_{P\in\mathcal P_{u\to v}}h_q(P),\qquad h_q(P)=w_q(e_1)\otimes w_q(e_2)\otimes\dots\otimes w_q(e_\ell)$$</div>
<p><strong>Example.</strong> From $u$ to $v$ there are two paths, with edge weights $(2,3)$ and $(1,7)$. The two operations decide the meaning of the result:</p>
<div class="tbl"><table>
<tr><th>Along a path</th><th>Over the paths</th><th>Result</th><th>What you computed</th></tr>
<tr><td>sum</td><td>minimum</td><td>$\min(2+3,\ 1+7)=5$</td><td>the length of the shortest path</td></tr>
<tr><td>product</td><td>sum</td><td>$2\cdot3+1\cdot7=13$</td><td>the weighted number of paths</td></tr>
<tr><td>learned</td><td>learned</td><td>a vector</td><td>NBFNet</td></tr>
</table></div>
<p>There are exponentially many paths, but there is no need to list them: <strong>Bellman–Ford</strong> avoids it for shortest paths by dynamic programming. It updates the distance of $v$ from the distances of its neighbours, $d^{(t)}(v)=\min_{(x,v)\in E}\big[d^{(t-1)}(x)+w(x,v)\big]$. NBFNet keeps this recursion and replaces $+$ and $\min$ with neural operations.</p>
<details class="think"><summary><span>The recursion, written out</span></summary><div>
<div class="formula">$$h_v^{(0)}=\mathrm{INDICATOR}(u,v,q),\qquad m_{x\to v}^{(t)}=\mathrm{MESSAGE}^{(t)}\big(h_x^{(t-1)},w_q(x,r,v)\big)$$
$$h_v^{(t)}=\mathrm{AGGREGATE}^{(t)}\Big(\big\{m_{x\to v}^{(t)}:(x,r,v)\in E\big\}\cup\{h_v^{(0)}\}\Big)$$</div>
<p>With the right operators it reduces to classical heuristics: Katz index (weighted path counts), personalised PageRank, shortest-path distance ($\min$, $+$), rule-based path aggregation.</p>
</div></details>
<p><strong>The key difference.</strong> In an ordinary GNN link predictor $h_\text{Italy}$ is the same no matter who asks. In NBFNet the vector represents the <strong>pair</strong> $(u,v)$ given $q$, so Italy looks different for $(\text{Alice},\texttt{nationality},?)$ and for $(\text{Rome},\texttt{locatedIn},?)$.</p>
<p><strong>Why “differentiable” reasoning?</strong> A classical rule (if $u\xrightarrow{r_1}x$ and $x\xrightarrow{r_2}v$, then $u\xrightarrow{q}v$) fires or does not fire: there is nothing to train. In NBFNet the indicator, message, aggregation and scoring functions are neural, so gradients reach the parameters that decide which paths are useful, and the model <em>learns</em> soft rules for each query relation. You can still inspect the important paths afterwards.</p>
<div class="fig" id="kg-fig-nb"><div class="figtitle">Path reasoning step by step: NBFNet and GraIL</div>
  <div class="controls">
    <button class="btn ghost on" id="kg-nb-m0" type="button">NBFNet (query Alice, nationality, ?)</button>
    <button class="btn ghost" id="kg-nb-m1" type="button">GraIL (candidate Alice, nationality, Italy)</button>
  </div>
  <div class="controls">
    <label id="kg-nb-lt">iteration t <input type="range" id="kg-nb-t" min="0" max="3" step="1" value="0"><output id="kg-nb-to"></output></label>
    <label id="kg-nb-lk">hops k <input type="range" id="kg-nb-k" min="1" max="3" step="1" value="1"><output id="kg-nb-ko"></output></label>
  </div>
  <div class="stage" id="kg-nb-graph"></div>
  <div class="readout" id="kg-nb-read"></div>
  <p class="cap">NBFNet mode: the source Alice starts with the indicator signal. Each iteration pushes every node's evidence one edge further and composes the relation onto the path; the badge is the classical Bellman–Ford distance d<sup>(t)</sup>. After two iterations Italy has the path bornIn · locatedIn, the rule for nationality. GraIL mode: the enclosing subgraph for the candidate edge, with every node labelled (distance to Alice, distance to Italy). Paris and France never enter: they carry no evidence.</p>
</div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“A knowledge graph is a set of triples: head, relation, tail. A missing triple is unknown, not false. We learn a score for each triple, with corrupted facts as negatives, and rank the candidates. The choice of score decides which relation patterns we can represent. RESCAL uses a full matrix per relation: expressive but expensive. DistMult keeps the diagonal, so it is always symmetric. ComplEx breaks the symmetry by conjugating the tail. TransE translates the head, but fails on symmetric and one-to-many relations. RotatE rotates it, so symmetry works. We evaluate with MRR and Hits@K, after filtering out the other known true facts. To use features and structure, we replace the table of vectors with a GNN such as R-GCN.”</p></div>

<details class="think"><summary><span>Slips in the typed notes on these topics</span></summary><div><ul>
<li>DistMult: the notes write the symmetry identity with both sides as $\langle z_h,r,z_t\rangle$. The intended statement is $\langle z_h,r,z_t\rangle=\langle z_t,r,z_h\rangle$.</li>
<li>ConvE: the formula in the notes has a $u$ that should be $h$, the head.</li>
</ul></div></details>

<h2>Papers from the exam list</h2>
<p>All six KG papers on the list fit one experimental template: a training set of triples, a scoring function, negative sampling, and filtered MRR / Hits@K on held-out triples. Standard benchmarks are FB15k-237 and WN18RR (PyG has both), plus the older FB15k and WN18, which leak through inverse relations.</p>
<div class="box">
<div class="paper"><b>A Three-Way Model for Collective Learning on Multi-Relational Data (RESCAL)</b><span class="who">Nickel, Tresp, Kriegel · ICML 2011</span><div class="tags"><span class="chip">tensor factorisation</span></div>
<p class="note">Factorises the adjacency tensor slice by slice as $\mathcal A_{:,r,:}\approx Z R_r Z^\top$ with one shared entity matrix $Z$ and a full $R_r$ per relation, fitted with alternating least squares. “Collective” because an entity has one representation across all relations, so information flows between them. To implement: the full-tensor squared loss (“First idea: rebuild the whole tensor”) on small relational datasets (Kinships, Nations, UMLS), then compare with a sampled-loss version.</p></div>
<div class="paper"><b>Translating Embeddings for Modeling Multi-relational Data (TransE)</b><span class="who">Bordes, Usunier, García-Durán, Weston, Yakhnenko · NeurIPS 2013</span><div class="tags"><span class="chip">translation</span></div>
<p class="note">Relations as translations, $z_h+r\approx z_t$, trained with a margin ranking loss against corrupted triples, with entity vectors renormalised to unit length. Introduced the FB15k and WN18 benchmarks and the raw vs filtered protocol. Implementing it is the classic starting point (PyG <code>TransE</code>); analyse its failure on symmetric and 1-to-N relations by splitting results by relation category.</p></div>
<div class="paper"><b>Embedding Entities and Relations for Learning and Inference in Knowledge Bases (DistMult)</b><span class="who">Yang, Yih, He, Gao, Deng · ICLR 2015</span><div class="tags"><span class="chip">bilinear</span></div>
<p class="note">Frames many KGE models as a neural network with a bilinear output and shows that the simplest, a diagonal relation matrix, works remarkably well. It also extracts composition rules (like bornIn ∘ locatedIn) from the learned relation embeddings. A good project angle: show its forced symmetry on an antisymmetric relation and compare with ComplEx.</p></div>
<div class="paper"><b>Complex Embeddings for Simple Link Prediction (ComplEx)</b><span class="who">Trouillon, Welbl, Riedel, Gaussier, Bouchard · ICML 2016</span><div class="tags"><span class="chip">complex</span></div>
<p class="note">DistMult in $\mathbb C^d$ with the conjugated tail, which gives antisymmetry at the same linear cost. The paper includes a synthetic experiment with one symmetric and one antisymmetric relation where DistMult fails and ComplEx succeeds, which is easy to reproduce, then FB15k and WN18. Use the TransE and RotatE figure as your mental model.</p></div>
<div class="paper"><b>RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space</b><span class="who">Sun, Deng, Nie, Tang · ICLR 2019</span><div class="tags"><span class="chip">rotation</span><span class="chip">negatives</span></div>
<p class="note">Relations as element-wise rotations, proving that symmetry, antisymmetry, inversion and composition can all be modelled (its Table 2 is the source of the pattern table above), and introducing self-adversarial negative sampling. Evaluated on FB15k, WN18, FB15k-237, WN18RR and YAGO3-10. A natural project: ablate self-adversarial vs uniform negatives, which PyG's built-in loss does not provide.</p></div>
<div class="paper"><b>Modeling Relational Data with Graph Convolutional Networks (R-GCN)</b><span class="who">Schlichtkrull, Kipf, Bloem, van den Berg, Titov, Welling · ESWC 2018</span><div class="tags"><span class="chip">GNN</span><span class="chip">basis decomposition</span></div>
<p class="note">The relational message passing of section 6 with basis or block-diagonal decomposition, evaluated on entity classification (AIFB, MUTAG, BGS, AM; PyG <code>Entities</code> dataset) and on link prediction as an encoder for a DistMult decoder (FB15k, WN18, FB15k-237). Implement with <code>RGCNConv</code>; vary the number of bases to show the parameter–accuracy trade-off.</p></div>
</div>
`,
  init(root) {
    const { el, graph, color, fmt, la } = MLG;
    const q = s => root.querySelector(s);
    const tok = color.token;

    // ---------- shared Alice KG ----------
    const ENT = ['Alice', 'Bob', 'UniMi', 'Milan', 'Rome', 'Italy', 'Paris', 'France'];
    const POS = [[70, 85], [70, 240], [215, 45], [235, 150], [225, 262], [390, 205], [395, 55], [490, 175]];
    const REL = ['bornIn', 'locatedIn', 'capitalOf', 'worksAt', 'nationality', 'friendOf'];
    const TRI = [[0, 0, 3], [3, 1, 5], [4, 1, 5], [4, 2, 5], [6, 1, 7], [6, 2, 7], [0, 3, 2], [2, 1, 3], [1, 0, 4], [1, 4, 5], [0, 5, 1], [1, 5, 0]];
    const relCol = r => `var(--c${(r % 6) + 1})`;
    const kgData = () => ({
      nodes: ENT.map((n, i) => ({ id: i, label: n, x: POS[i][0], y: POS[i][1], r: 22 })),
      edges: TRI.map(([h, r, t], i) => ({ s: h, t, label: i === 11 ? '' : REL[r], bend: r === 2 ? 26 : (r === 1 && TRI.some(x => x[0] === h && x[2] === t && x[1] === 2)) ? -26 : 0 })), directed: true
    });

    // ---------- tensor slices ----------
    (function () {
      const ctrl = q('#kg-ten-ctrl'); let cur = 4; const btns = [];
      REL.forEach((r, i) => { const b = el('button', { class: 'btn ghost', type: 'button', text: r, id: 'kg-ten-b' + i }, ctrl); b.style.borderColor = relCol(i); b.addEventListener('click', () => { cur = i; draw(); }); btns.push(b); });
      const api = graph(q('#kg-ten-graph'), kgData(), { width: 540, height: 300, edgeLabels: true, label: 'knowledge graph' });
      function draw() {
        btns.forEach((b, i) => b.classList.toggle('on', i === cur));
        api.edgeStyle((e, i) => TRI[i][1] === cur ? { color: relCol(cur), width: 3.4 } : { dim: true, color: relCol(TRI[i][1]) });
        const missing = cur === 4 ? [0, 5] : null;
        api.nodeStyle((n, i) => ({ ring: missing && missing.includes(i) }));
        let h = '<table class="mat"><tr><th></th>' + ENT.map(e => `<th>${e.slice(0, 3)}</th>`).join('') + '</tr>';
        let nnz = 0;
        ENT.forEach((a, i) => {
          h += `<tr><th>${a}</th>` + ENT.map((b, j) => {
            const on = TRI.some(([x, r, y]) => x === i && r === cur && y === j); if (on) nnz++;
            const miss = missing && i === missing[0] && j === missing[1];
            return `<td class="${on ? 'on' : ''}${miss ? ' hot' : ''}"${on ? ` style="background:${relCol(cur)}"` : ''}>${on ? 1 : miss ? '?' : 0}</td>`;
          }).join('') + '</tr>';
        });
        q('#kg-ten-mat').innerHTML = h + '</table>';
        const tot = ENT.length * REL.length * ENT.length;
        q('#kg-ten-read').textContent = `slice A[:, ${REL[cur]}, :]\n${nnz} ones out of ${ENT.length * ENT.length} entries\n\nwhole tensor: ${TRI.length} ones out of\n${ENT.length}×${REL.length}×${ENT.length} = ${tot} entries (${(100 * TRI.length / tot).toFixed(1)}%)` +
          (cur === 4 ? `\n\n(Alice, nationality, Italy) = 0\nbut bornIn ∘ locatedIn says it is\nalmost surely true: unknown ≠ false` : '');
      }
      draw();
    })();

    // ---------- DistMult vs ComplEx ----------
    (function () {
      const v = { h1: 1.2, h2: 0.4, r1: 0.6, r2: 0.8, t1: 0.3, t2: 1.1 };
      const box = q('#kg-cx-sl'), outs = {}, ins = {};
      const names = { h1: 'h₁', h2: 'h₂', r1: 'r₁', r2: 'r₂', t1: 't₁', t2: 't₂' };
      Object.keys(v).forEach(k => {
        const lab = el('label', { html: names[k] + ' ' }, box);
        ins[k] = el('input', { type: 'range', min: -2, max: 2, step: 0.1, value: v[k], id: 'kg-cx-' + k }, lab); outs[k] = el('output', {}, lab);
        ins[k].style.width = '110px';
        ins[k].addEventListener('input', () => { v[k] = +ins[k].value; draw(); });
      });
      const set = o => { Object.assign(v, o); Object.keys(v).forEach(k => { ins[k].value = v[k]; }); draw(); };
      q('#kg-cx-sym').addEventListener('click', () => set({ r1: 1, r2: 0 }));
      q('#kg-cx-anti').addEventListener('click', () => set({ r1: 0, r2: 1 }));
      let seed = 2; q('#kg-cx-rnd').addEventListener('click', () => { const R = MLG.rng(seed++); const o = {}; Object.keys(v).forEach(k => { o[k] = Math.round((R() * 4 - 2) * 10) / 10; }); set(o); });
      function draw() {
        Object.keys(v).forEach(k => { outs[k].textContent = v[k].toFixed(1); });
        const { h1, h2, r1, r2, t1, t2 } = v;
        const dm = (a1, a2, b1, b2) => a1 * r1 * b1 + a2 * r2 * b2;
        const cx = (a1, a2, b1, b2) => r1 * (a1 * b1 + a2 * b2) + r2 * (a1 * b2 - a2 * b1);
        const S = [['DistMult s(h,r,t)', dm(h1, h2, t1, t2), 'c1'], ['DistMult s(t,r,h)', dm(t1, t2, h1, h2), 'c1'], ['ComplEx s(h,r,t)', cx(h1, h2, t1, t2), 'c4'], ['ComplEx s(t,r,h)', cx(t1, t2, h1, h2), 'c4']];
        const W = 300, H = 220, mid = 110, sc = 36;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'scores' });
        el('line', { x1: 10, x2: W - 10, y1: mid, y2: mid, class: 'p-axis' }, svg);
        S.forEach(([lab, val, c], i) => {
          const x = 22 + i * 70 + (i >= 2 ? 10 : 0), hgt = Math.max(-mid + 22, Math.min(mid - 22, val * sc));
          el('rect', { x, y: hgt >= 0 ? mid - hgt : mid, width: 44, height: Math.max(1, Math.abs(hgt)), rx: 4, style: `fill:var(--${c});opacity:${i % 2 ? 0.55 : 1}` }, svg);
          el('text', { class: 'p-tick', x: x + 22, y: hgt >= 0 ? mid - hgt - 5 : mid - hgt + 12, 'text-anchor': 'middle', text: val.toFixed(2) }, svg);
          el('text', { class: 'p-tick', x: x + 22, y: H - 4, 'text-anchor': 'middle', text: i % 2 ? '(t,r,h)' : '(h,r,t)' }, svg);
        });
        el('text', { class: 'p-label', x: 66, y: 14, 'text-anchor': 'middle', text: 'DistMult' }, svg);
        el('text', { class: 'p-label', x: 216, y: 14, 'text-anchor': 'middle', text: 'ComplEx' }, svg);
        const st = q('#kg-cx-bars'); st.innerHTML = ''; st.appendChild(svg);
        const symT = h1 * t1 + h2 * t2, antT = h1 * t2 - h2 * t1;
        q('#kg-cx-read').textContent =
          `DistMult (real 2-D):\n  h₁r₁t₁ + h₂r₂t₂ = ${fmt(S[0][1])}\n  swapped          = ${fmt(S[1][1])}   always equal\n\n` +
          `ComplEx (h = ${h1.toFixed(1)}${h2 < 0 ? '−' : '+'}${Math.abs(h2).toFixed(1)}i, r = ${r1.toFixed(1)}${r2 < 0 ? '−' : '+'}${Math.abs(r2).toFixed(1)}i, …):\n` +
          `  Re(h·r·t̄) = r₁(h₁t₁+h₂t₂) + r₂(h₁t₂−h₂t₁)\n            = ${r1.toFixed(1)}·${fmt(symT)} + ${r2.toFixed(1)}·${fmt(antT)} = ${fmt(S[2][1])}\n` +
          `  swapped   = ${r1.toFixed(1)}·${fmt(symT)} + ${r2.toFixed(1)}·${fmt(-antT)} = ${fmt(S[3][1])}\n\n` +
          (Math.abs(r2) < 1e-9 ? 'r has no imaginary part → ComplEx is symmetric here' : Math.abs(r1) < 1e-9 ? 'r is purely imaginary → s(t,r,h) = −s(h,r,t): antisymmetric' : 'mixed relation: partly symmetric, partly directional');
      }
      draw();
    })();

    // ---------- TransE / RotatE playground ----------
    (function () {
      const NAMES = ['Paris', 'France', 'Rome', 'Italy', 'Berlin', 'Germany', 'Milan', 'Ann', 'Ben'];
      const P = (rho, deg) => [rho * Math.cos(deg * Math.PI / 180), rho * Math.sin(deg * Math.PI / 180)];
      const EMB = {
        te: [[-2.4, 0.6], [-1.0, 1.8], [0.2, -0.6], [1.6, 0.6], [-2.2, -1.6], [-0.8, -0.4], [0.9, -1.5], [1.0, 2.3], [2.4, 1.6]],
        re: [P(2.6, 100), P(2.6, 170), P(1.3, -130), P(1.3, -60), P(2.3, -120), P(2.3, -50), P(1.3, -150), P(2.4, 15), P(2.4, 195)]
      };
      const FACTS = { cap: [[0, 1], [2, 3], [4, 5]], mar: [[7, 8], [8, 7]], has: [[3, 2], [3, 6]] };
      let model = 'te', rel = 'cap', head = 0;
      const par = { te: {}, re: {} };
      const sRel = q('#kg-geo-rel'), sHead = q('#kg-geo-head'), rx = q('#kg-geo-rx'), ry = q('#kg-geo-ry'), th = q('#kg-geo-th');
      const apply = (m, z, p) => m === 'te' ? [z[0] + p.x, z[1] + p.y] : [z[0] * Math.cos(p.t) - z[1] * Math.sin(p.t), z[0] * Math.sin(p.t) + z[1] * Math.cos(p.t)];
      const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      function fit(m, r) {
        const E = EMB[m], F = FACTS[r];
        if (m === 'te') { const x = F.reduce((s, [h, t]) => s + E[t][0] - E[h][0], 0) / F.length, y = F.reduce((s, [h, t]) => s + E[t][1] - E[h][1], 0) / F.length; return { x, y }; }
        let best = 0, bv = Infinity; for (let d = -180; d <= 180; d += 0.5) { const t = d * Math.PI / 180; const v = F.reduce((s, [h, tt]) => s + dist(apply('re', E[h], { t }), E[tt]) ** 2, 0); if (v < bv - 1e-12) { bv = v; best = t; } } return { t: best };
      }
      ['te', 're'].forEach(m => Object.keys(FACTS).forEach(r => { par[m][r] = fit(m, r); }));
      const S = 340, LIM = 3.3, sc = v => S / 2 + v / LIM * (S / 2 - 8), inv = p => (p - S / 2) / (S / 2 - 8) * LIM;
      const svg = el('svg', { viewBox: `0 0 ${S} ${S}`, width: S, role: 'img', 'aria-label': 'embedding plane', style: 'touch-action:none' });
      q('#kg-geo-plane').appendChild(svg);
      const defs = el('defs', {}, svg); const mk = el('marker', { id: 'kg-geo-arr', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto' }, defs); el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--mark)' }, mk);
      const gGrid = el('g', {}, svg), gFacts = el('g', {}, svg), gArrow = el('g', {}, svg), gPts = el('g', {}, svg);
      function grid() {
        gGrid.innerHTML = '';
        for (let g = -3; g <= 3; g++) { el('line', { x1: sc(g), x2: sc(g), y1: 4, y2: S - 4, style: `stroke:var(--line);stroke-width:${g === 0 ? 1.4 : .6}` }, gGrid); el('line', { y1: sc(g), y2: sc(g), x1: 4, x2: S - 4, style: `stroke:var(--line);stroke-width:${g === 0 ? 1.4 : .6}` }, gGrid); }
        if (model === 're') { [1, 2, 3].forEach(rr => el('circle', { cx: sc(0), cy: sc(0), r: sc(rr) - sc(0), style: 'fill:none;stroke:var(--line);stroke-dasharray:3 4' }, gGrid)); el('text', { class: 'p-tick', x: S - 18, y: sc(0) - 4, text: 'Re' }, gGrid); el('text', { class: 'p-tick', x: sc(0) + 4, y: 12, text: 'Im' }, gGrid); }
      }
      let ptEls = [];
      function buildPts() {
        gPts.innerHTML = ''; ptEls = NAMES.map((n, i) => {
          const g = el('g', { style: 'cursor:grab' }, gPts);
          const c = el('circle', { r: 7 }, g); const t = el('text', { class: 'p-label', text: n }, g);
          g.addEventListener('pointerdown', ev => {
            ev.preventDefault(); g.setPointerCapture(ev.pointerId);
            const mv = e => { const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY; const p = pt.matrixTransform(svg.getScreenCTM().inverse()); EMB[model][i] = [Math.max(-LIM, Math.min(LIM, inv(p.x))), Math.max(-LIM, Math.min(LIM, -inv(p.y)))]; draw(); };
            const up = () => { g.removeEventListener('pointermove', mv); g.removeEventListener('pointerup', up); };
            g.addEventListener('pointermove', mv); g.addEventListener('pointerup', up);
          });
          return { c, t };
        });
      }
      function fillHeads() {
        const hs = [...new Set(FACTS[rel].map(f => f[0]))]; sHead.innerHTML = hs.map(h => `<option value="${h}">${NAMES[h]}</option>`).join(''); head = hs[0]; sHead.value = head;
      }
      function syncSliders() {
        const p = par[model][rel];
        q('#kg-geo-lx').style.display = q('#kg-geo-ly').style.display = model === 'te' ? '' : 'none'; q('#kg-geo-lt').style.display = model === 're' ? '' : 'none';
        if (model === 'te') { rx.value = p.x; ry.value = p.y; } else th.value = Math.round(p.t * 180 / Math.PI);
      }
      function draw() {
        q('#kg-geo-te').classList.toggle('on', model === 'te'); q('#kg-geo-re').classList.toggle('on', model === 're');
        const E = EMB[model], p = par[model][rel], F = FACTS[rel];
        q('#kg-geo-rxo').textContent = model === 'te' ? p.x.toFixed(2) : ''; q('#kg-geo-ryo').textContent = model === 'te' ? p.y.toFixed(2) : '';
        q('#kg-geo-tho').textContent = model === 're' ? Math.round(p.t * 180 / Math.PI) + '°' : '';
        // facts
        gFacts.innerHTML = '';
        F.forEach(([h, t]) => el('line', { x1: sc(E[h][0]), y1: sc(-E[h][1]), x2: sc(E[t][0]), y2: sc(-E[t][1]), style: 'stroke:var(--c3);stroke-width:1.2;stroke-dasharray:2 3' }, gFacts));
        // arrow
        gArrow.innerHTML = '';
        const zh = E[head], pr = apply(model, zh, p);
        if (model === 'te') el('line', { x1: sc(zh[0]), y1: sc(-zh[1]), x2: sc(pr[0]), y2: sc(-pr[1]), 'marker-end': 'url(#kg-geo-arr)', style: 'stroke:var(--mark);stroke-width:2.4' }, gArrow);
        else {
          const rho = Math.hypot(zh[0], zh[1]), R = sc(rho) - sc(0), large = Math.abs(p.t) > Math.PI ? 1 : 0, sweep = p.t > 0 ? 0 : 1;
          if (Math.abs(p.t) > 0.01) el('path', { d: `M${sc(zh[0])},${sc(-zh[1])} A${R},${R} 0 ${large} ${sweep} ${sc(pr[0])},${sc(-pr[1])}`, 'marker-end': 'url(#kg-geo-arr)', style: 'fill:none;stroke:var(--mark);stroke-width:2.4' }, gArrow);
          el('line', { x1: sc(0), y1: sc(0), x2: sc(zh[0]), y2: sc(-zh[1]), style: 'stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3' }, gArrow);
          el('line', { x1: sc(0), y1: sc(0), x2: sc(pr[0]), y2: sc(-pr[1]), style: 'stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3' }, gArrow);
        }
        el('circle', { cx: sc(pr[0]), cy: sc(-pr[1]), r: 9, style: 'fill:none;stroke:var(--mark);stroke-width:2;stroke-dasharray:3 2' }, gArrow);
        const trues = F.filter(f => f[0] === head).map(f => f[1]);
        ptEls.forEach((pe, i) => {
          pe.c.setAttribute('cx', sc(E[i][0])); pe.c.setAttribute('cy', sc(-E[i][1]));
          pe.c.style.fill = i === head ? 'var(--mark)' : trues.includes(i) ? 'var(--c3)' : 'var(--node)'; pe.c.style.stroke = 'var(--surface)'; pe.c.style.strokeWidth = 2;
          const right = E[i][0] < 2.0; pe.t.setAttribute('x', sc(E[i][0]) + (right ? 10 : -10)); pe.t.setAttribute('text-anchor', right ? 'start' : 'end'); pe.t.setAttribute('y', sc(-E[i][1]) - 8);
        });
        // ranking
        const cand = NAMES.map((n, i) => ({ i, d: dist(pr, E[i]) })).filter(c => c.i !== head).sort((a, b) => a.d - b.d);
        let h = `<table class="mat" style="font-size:.78rem"><tr><th>rank</th><th>candidate tail</th><th>score −‖·‖</th><th></th></tr>`;
        cand.slice(0, 5).forEach((c, k) => { h += `<tr><td>${k + 1}</td><td style="text-align:left">${NAMES[c.i]}</td><td>${(-c.d).toFixed(2)}</td><td${trues.includes(c.i) ? ' class="on" style="background:var(--c3)"' : ''}>${trues.includes(c.i) ? 'true' : ''}</td></tr>`; });
        q('#kg-geo-rank').innerHTML = h + '</table>';
        const err = F.map(([a, b]) => dist(apply(model, E[a], p), E[b]));
        let txt = `query (${NAMES[head]}, ${sRel.selectedOptions[0].text.split(' ')[0]}, ?)\nfit error on all ${F.length} facts: ` + err.map(x => x.toFixed(2)).join(' + ') + ` = ${err.reduce((a, b) => a + b, 0).toFixed(2)}`;
        if (rel === 'mar') {
          const dAB = dist(E[7], E[8]);
          txt += model === 'te' ? `\nTransE needs r = Ben − Ann AND r = Ann − Ben.\nBest compromise: r = 0, error = 2‖Ann − Ben‖ = ${(2 * dAB).toFixed(2)}.\nOnly Ann = Ben makes both facts hold.`
            : `\nRotatE needs Ben = Ann·e^{iθ} and Ann = Ben·e^{iθ}, so e^{2iθ} = 1: θ = 0 or 180°.\nWith θ = 180° any antipodal pair works (|Ann| = |Ben|, opposite angles).`;
        } else if (rel === 'has') txt += `\none head, two tails: the prediction is one point, so Rome and Milan\ncannot both be at distance 0 (unless they coincide). Same for both models.`;
        else txt += model === 'te' ? `\none translation r serves all three capitals` : `\none rotation angle serves all three capitals (moduli are preserved)`;
        q('#kg-geo-read').textContent = txt;
      }
      q('#kg-geo-te').addEventListener('click', () => { model = 'te'; grid(); syncSliders(); draw(); });
      q('#kg-geo-re').addEventListener('click', () => { model = 're'; grid(); syncSliders(); draw(); });
      sRel.addEventListener('change', () => { rel = sRel.value; fillHeads(); syncSliders(); draw(); });
      sHead.addEventListener('change', () => { head = +sHead.value; draw(); });
      rx.addEventListener('input', () => { par.te[rel].x = +rx.value; draw(); });
      ry.addEventListener('input', () => { par.te[rel].y = +ry.value; draw(); });
      th.addEventListener('input', () => { par.re[rel].t = +th.value * Math.PI / 180; draw(); });
      q('#kg-geo-fit').addEventListener('click', () => { par[model][rel] = fit(model, rel); syncSliders(); draw(); });
      grid(); buildPts(); fillHeads(); syncSliders(); draw();
    })();

    // ---------- self-adversarial weights ----------
    (function () {
      const NEG = [['Germany', -1.2], ['Lyon', -0.8], ['Italy', -1.6], ['Apple', -5.5], ['Banana', -6.0], ['Tuesday', -7.0]];
      const sA = q('#kg-adv-a'); const sig = x => 1 / (1 + Math.exp(-x));
      function draw() {
        const a = +sA.value; q('#kg-adv-ao').textContent = a.toFixed(2);
        const p = la.softmax(NEG.map(n => a * n[1]));
        const W = 460, H = 200, svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'negative weights' });
        NEG.forEach(([n, s], i) => {
          const x = 14 + i * 74, h = p[i] * 140;
          el('rect', { x, y: 160 - h, width: 54, height: Math.max(1, h), rx: 5, style: `fill:${i < 3 ? 'var(--mark)' : 'var(--c6)'}` }, svg);
          el('text', { class: 'p-tick', x: x + 27, y: 154 - h, 'text-anchor': 'middle', text: p[i].toFixed(2) }, svg);
          el('text', { class: 'p-label', x: x + 27, y: 176, 'text-anchor': 'middle', text: n }, svg);
          el('text', { class: 'p-tick', x: x + 27, y: 192, 'text-anchor': 'middle', text: 's = ' + s }, svg);
        });
        const st = q('#kg-adv-stage'); st.innerHTML = ''; st.appendChild(svg);
        const terms = NEG.map(n => -Math.log(sig(-n[1])));
        const uni = terms.reduce((x, y) => x + y, 0) / NEG.length, wtd = terms.reduce((x, y, i) => x + p[i] * y, 0);
        q('#kg-adv-read').textContent = `per-negative loss −log σ(−s): ` + terms.map(t => t.toFixed(3)).join(', ') +
          `\nuniform average: ${uni.toFixed(3)}    self-adversarial (α = ${a.toFixed(2)}): ${wtd.toFixed(3)}\nthe weighted loss is dominated by the hard negatives, so their gradients drive training`;
      }
      sA.addEventListener('input', draw); draw();
    })();

    // ---------- raw vs filtered ranking ----------
    (function () {
      const Q = [
        { name: '1. (Italy, hasCity, ?)', ans: 'Florence', c: [['Rome', 3.1, 'k'], ['Milan', 2.8, 'k'], ['Paris', 2.5], ['Florence', 2.2, 'a'], ['Naples', 1.9, 'k'], ['Lyon', 1.4], ['Madrid', 1.1], ['Berlin', 0.7], ['Banana', -1.0]] },
        { name: '2. (?, capitalOf, France)', ans: 'Paris', c: [['Lyon', 2.6], ['Paris', 2.4, 'a'], ['Marseille', 1.7], ['Berlin', 1.2], ['Rome', 0.9], ['Madrid', 0.5], ['Banana', -2.0]] },
        { name: '3. (Alice, speaks, ?)', ans: 'French', c: [['Italian', 2.9, 'k'], ['English', 2.7, 'k'], ['Spanish', 2.3], ['French', 2.1, 'a'], ['German', 1.0], ['Latin', 0.4], ['Python', -0.5]] }
      ];
      const sel = q('#kg-rk-q'); Q.forEach((x, i) => el('option', { value: i, text: x.name }, sel));
      let filt = false; const fb = q('#kg-rk-f');
      const rankOf = (query, f) => { const a = query.c.find(c => c[2] === 'a'); return 1 + query.c.filter(c => c[1] > a[1] && !(f && c[2] === 'k')).length; };
      function draw() {
        fb.textContent = 'filtered: ' + (filt ? 'on' : 'off'); fb.classList.toggle('on', filt);
        const query = Q[+sel.value]; let r = 0;
        let h = '<table class="mat" style="font-size:.8rem"><tr><th>rank</th><th style="text-align:left">candidate</th><th>score</th><th>status</th></tr>';
        query.c.forEach(c => {
          const removed = filt && c[2] === 'k'; if (!removed) r++;
          const st = c[2] === 'a' ? 'test answer' : c[2] === 'k' ? (removed ? 'known: removed' : 'known true') : '';
          h += `<tr style="${removed ? 'opacity:.4;text-decoration:line-through' : ''}"><td>${removed ? '–' : r}</td><td style="text-align:left${c[2] === 'a' ? ';background:var(--mark-soft);font-weight:700' : ''}">${c[0]}</td><td>${c[1].toFixed(1)}</td><td${c[2] === 'k' ? ' style="background:var(--ok-soft)"' : c[2] === 'a' ? ' style="background:var(--mark-soft)"' : ''}>${st}</td></tr>`;
        });
        q('#kg-rk-list').innerHTML = h + '</table>';
        const met = f => { const rs = Q.map(x => rankOf(x, f)); return { rs, mrr: rs.reduce((a, b) => a + 1 / b, 0) / rs.length, h1: rs.filter(x => x <= 1).length / rs.length, h3: rs.filter(x => x <= 3).length / rs.length }; };
        const R = met(false), F = met(true);
        const cell = (v, on) => `<td style="${on ? 'background:var(--node-soft);font-weight:700' : ''}">${v}</td>`;
        let s = '<table class="mat" style="font-size:.8rem"><tr><th></th><th>raw</th><th>filtered</th></tr>';
        Q.forEach((x, i) => { s += `<tr><th style="text-align:left">rank q${i + 1}</th>${cell(R.rs[i], !filt)}${cell(F.rs[i], filt)}</tr>`; });
        s += `<tr><th style="text-align:left">MRR</th>${cell(R.mrr.toFixed(3), !filt)}${cell(F.mrr.toFixed(3), filt)}</tr>`;
        s += `<tr><th style="text-align:left">Hits@1</th>${cell(R.h1.toFixed(2), !filt)}${cell(F.h1.toFixed(2), filt)}</tr>`;
        s += `<tr><th style="text-align:left">Hits@3</th>${cell(R.h3.toFixed(2), !filt)}${cell(F.h3.toFixed(2), filt)}</tr></table>`;
        const rr = rankOf(query, filt);
        s += `<p class="mono" style="margin-top:10px">this query: rank ${rr}, reciprocal rank 1/${rr} = ${(1 / rr).toFixed(3)}</p>`;
        q('#kg-rk-sum').innerHTML = s;
      }
      sel.addEventListener('change', draw); fb.addEventListener('click', () => { filt = !filt; draw(); }); draw();
    })();

    // ---------- R-GCN / CompGCN message builder + parameter counter ----------
    (function () {
      const N = ['Nolan', 'Inception', 'Dark Knight', 'SciFi', 'Action', 'DiCaprio', 'Bale', 'London'];
      const LB = ['Nolan', 'Incep.', 'DarkK.', 'SciFi', 'Action', 'DiCap.', 'Bale', 'London'];
      const PS = [[110, 150], [290, 80], [290, 215], [470, 45], [470, 160], [130, 35], [330, 285], [70, 270]];
      const RL = ['directed', 'genre', 'actedIn', 'bornIn'];
      const T = [[0, 0, 1], [0, 0, 2], [1, 1, 3], [1, 1, 4], [2, 1, 4], [5, 2, 1], [6, 2, 2], [0, 3, 7], [6, 3, 7]];
      let sel = 1, mode = 0;
      const invBox = q('#kg-rg-inv'), phiSel = q('#kg-rg-phi');
      const api = graph(q('#kg-rg-graph'), { nodes: N.map((n, i) => ({ id: i, label: LB[i], name: n, x: PS[i][0], y: PS[i][1], r: 22 })), edges: T.map(([h, r, t]) => ({ s: h, t, label: RL[r] })), directed: true }, { width: 540, height: 310, edgeLabels: true, drag: false, label: 'movie knowledge graph' });
      api.onClick(id => { sel = id; draw(); });
      const PHI = { sub: (a, b) => `${a} − ${b}`, mult: (a, b) => `${a} ⊙ ${b}`, corr: (a, b) => `${a} ⋆ ${b}` };
      function draw() {
        q('#kg-rg-m0').classList.toggle('on', mode === 0); q('#kg-rg-m1').classList.toggle('on', mode === 1);
        const inv = invBox.checked || mode === 1;
        const incoming = T.map((t, i) => [t, i]).filter(([t]) => t[2] === sel), outgoing = T.map((t, i) => [t, i]).filter(([t]) => t[0] === sel);
        const used = new Set(incoming.map(x => x[1])); if (inv) outgoing.forEach(x => used.add(x[1]));
        api.edgeStyle((e, i) => used.has(i) ? { color: relCol(T[i][1]), width: 3.6 } : { color: relCol(T[i][1]), dim: true });
        api.nodeStyle((n, i) => ({ ring: i === sel, dim: !(i === sel || T.some((t, k) => used.has(k) && (t[0] === i || t[2] === i))) }));
        const hN = i => 'h_' + N[i].replace(' ', '');
        let txt = `update of ${N[sel]}\n`;
        if (mode === 0) {
          const groups = {};
          incoming.forEach(([t]) => { (groups[RL[t[1]]] = groups[RL[t[1]]] || []).push(t[0]); });
          if (inv) outgoing.forEach(([t]) => { (groups[RL[t[1]] + '⁻¹'] = groups[RL[t[1]] + '⁻¹'] || []).push(t[2]); });
          txt += `h' = σ( Σ_r Σ_{v∈N_r} (1/c) W_r h_v\n          + W_0 h )\n\n`;
          const ks = Object.keys(groups);
          ks.forEach(r => { const v = groups[r]; txt += `  + (1/${v.length}) · W_${r} (${v.map(hN).join(' + ')})\n`; });
          txt += `  + W_0 · ${hN(sel)}      (self-loop)\n\n${ks.length + 1} distinct weight matrices touched` + (inv ? '' : '\n(incoming edges only; tick “add inverse edges”\nto hear from outgoing ones too)');
        } else {
          txt += `h' = σ( Σ W_λ(r) φ(h_u, h_r) )\nφ(a, b) = ${PHI[phiSel.value]('a', 'b')}\n\n`;
          incoming.forEach(([t]) => { txt += `  + W_O · (${PHI[phiSel.value](hN(t[0]), 'h_' + RL[t[1]])})\n`; });
          outgoing.forEach(([t]) => { txt += `  + W_I · (${PHI[phiSel.value](hN(t[2]), 'h_' + RL[t[1]] + '⁻¹')})\n`; });
          txt += `  + W_S · (${PHI[phiSel.value](hN(sel), 'h_⊤')})      (self)\n\nonly W_O, W_I, W_S: the relation's meaning\nis in the vector h_r, not in a matrix`;
        }
        q('#kg-rg-msg').textContent = txt;
        // parameter bars
        const R = Math.round(10 ** +q('#kg-rg-R').value), d = +q('#kg-rg-d').value, B = +q('#kg-rg-B').value;
        q('#kg-rg-Ro').textContent = R; q('#kg-rg-do').textContent = d; q('#kg-rg-Bo').textContent = B;
        const rows = [['R-GCN full', (R + 1) * d * d, '(|R|+1)·d²', 'var(--bad)'], ['R-GCN basis', B * d * d + R * B + d * d, 'B·d² + |R|·B + d²', 'var(--node)'], ['CompGCN', 4 * d * d + R * d, '4·d² + |R|·d', 'var(--c3)']];
        const W = 540, H = 130, x0 = 110, x1 = W - 150, lmax = 9, sx = v => x0 + Math.log10(Math.max(1, v)) / lmax * (x1 - x0);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'parameter counts' });
        for (let g = 0; g <= lmax; g++) { el('line', { x1: sx(10 ** g), x2: sx(10 ** g), y1: 6, y2: H - 22, class: 'p-grid' }, svg); if (g % 3 === 0) el('text', { class: 'p-tick', x: sx(10 ** g), y: H - 8, 'text-anchor': 'middle', text: g ? '10^' + g : '1' }, svg); }
        rows.forEach(([lab, v, f, c], i) => {
          const y = 10 + i * 32;
          el('text', { class: 'p-label', x: 4, y: y + 14, text: lab }, svg);
          el('rect', { x: x0, y, width: Math.max(1, sx(v) - x0), height: 20, rx: 4, style: `fill:${c}` }, svg);
          el('text', { class: 'p-tick', x: sx(v) + 6, y: y + 10, text: v.toLocaleString('en') }, svg);
          el('text', { class: 'p-tick', x: sx(v) + 6, y: y + 21, text: f }, svg);
        });
        const st = q('#kg-rg-bars'); st.innerHTML = ''; st.appendChild(svg);
      }
      q('#kg-rg-m0').addEventListener('click', () => { mode = 0; draw(); });
      q('#kg-rg-m1').addEventListener('click', () => { mode = 1; draw(); });
      [invBox, phiSel].forEach(x => x.addEventListener('change', draw));
      ['#kg-rg-R', '#kg-rg-d', '#kg-rg-B'].forEach(s => q(s).addEventListener('input', draw));
      draw();
    })();

    // ---------- NBFNet / GraIL ----------
    (function () {
      let mode = 0;
      const sT = q('#kg-nb-t'), sK = q('#kg-nb-k');
      const api = graph(q('#kg-nb-graph'), kgData(), { width: 540, height: 300, edgeLabels: true, drag: false, label: 'path reasoning' });
      const src = 0, tgt = 5;
      function undirDist(s) { const d = ENT.map(() => Infinity); d[s] = 0; const Qu = [s]; while (Qu.length) { const x = Qu.shift(); TRI.forEach(([a, , b]) => { const y = a === x ? b : b === x ? a : null; if (y != null && d[y] === Infinity) { d[y] = d[x] + 1; Qu.push(y); } }); } return d; }
      function draw() {
        q('#kg-nb-m0').classList.toggle('on', mode === 0); q('#kg-nb-m1').classList.toggle('on', mode === 1);
        q('#kg-nb-lt').style.display = mode === 0 ? '' : 'none'; q('#kg-nb-lk').style.display = mode === 1 ? '' : 'none';
        if (mode === 0) {
          const t = +sT.value; q('#kg-nb-to').textContent = t;
          let paths = ENT.map((_, i) => i === src ? [''] : []), dist = ENT.map((_, i) => i === src ? 0 : Infinity), fresh = new Set();
          for (let k = 1; k <= t; k++) {
            const np = paths.map(p => p.slice()), nd = dist.slice(); fresh = new Set();
            TRI.forEach(([x, r, v], ei) => {
              paths[x].forEach(pth => { const s2 = pth ? pth + ' · ' + REL[r] : REL[r]; if (!np[v].includes(s2)) { np[v].push(s2); fresh.add(ei); } });
              if (dist[x] + 1 < nd[v]) nd[v] = dist[x] + 1;
            });
            paths = np; dist = nd;
          }
          api.nodeStyle((n, i) => ({ fill: i === src ? 'var(--mark)' : paths[i].length ? 'var(--node)' : 'var(--sunk)', light: !paths[i].length && i !== src, ring: i === tgt }));
          api.edgeStyle((e, i) => fresh.has(i) ? { hot: true } : (paths[TRI[i][0]].length ? { color: relCol(TRI[i][1]) } : { dim: true }));
          api.badges((n, i) => dist[i] < Infinity ? 'd=' + dist[i] : '');
          let txt = `iteration t = ${t}: h_v holds the relation paths of length ≤ ${t} from Alice (⊕ = union, ⊗ = append)\n`;
          ENT.forEach((e, i) => { if (i !== src && paths[i].length) txt += `\n${e.padEnd(7)} ${paths[i].join('   |   ')}`; });
          if (t === 0) txt += '\nonly the source has a signal: h_Alice = INDICATOR(Alice, ·, nationality)';
          const it = paths[tgt].filter(p => p === 'bornIn · locatedIn');
          if (it.length) txt += `\n\nItaly now holds bornIn · locatedIn: evidence for (Alice, nationality, Italy).\nA trained NBFNet learns that this path pattern predicts nationality.`;
          if (t >= 1) txt += `\nParis and France stay empty: no path from Alice reaches them.`;
          q('#kg-nb-read').textContent = txt;
        } else {
          const k = +sK.value; q('#kg-nb-ko').textContent = k;
          const dh = undirDist(src), dt = undirDist(tgt);
          const inSub = ENT.map((_, i) => i === src || i === tgt || (dh[i] <= k && dt[i] <= k));
          api.nodeStyle((n, i) => ({ fill: i === src || i === tgt ? 'var(--mark)' : inSub[i] ? 'var(--node)' : 'var(--sunk)', light: !inSub[i], dim: !inSub[i] }));
          api.edgeStyle((e, i) => inSub[TRI[i][0]] && inSub[TRI[i][2]] ? { color: relCol(TRI[i][1]), width: 2.8 } : { dim: true });
          api.badges((n, i) => i === src ? '(0,1)' : i === tgt ? '(1,0)' : inSub[i] ? `(${dh[i]},${dt[i]})` : '');
          const members = ENT.filter((_, i) => inSub[i]);
          q('#kg-nb-read').textContent = `enclosing subgraph, k = ${k}: N_${k}(Alice) ∩ N_${k}(Italy) plus the two targets\nnodes: ${members.join(', ')}\n` +
            `labels ℓ(i) = (d(i, Alice), d(i, Italy)); the targets get the fixed labels (0,1) and (1,0)\n\n` +
            `The labels describe roles, not identities: a new entity in the same position gets the same label.\nThat is why GraIL is inductive. Cost: this extraction + a GNN run for every candidate triple.`;
        }
      }
      q('#kg-nb-m0').addEventListener('click', () => { mode = 0; draw(); });
      q('#kg-nb-m1').addEventListener('click', () => { mode = 1; draw(); });
      sT.addEventListener('input', draw); sK.addEventListener('input', draw);
      draw();
    })();
  },
  quiz: [
    { q: 'DistMult scores $(\\text{Alice},\\texttt{parentOf},\\text{Bob})$ at 4.2. What does it score $(\\text{Bob},\\texttt{parentOf},\\text{Alice})$?', a: ['$-4.2$', 'It depends on the relation vector', '$4.2$', '$0$'], correct: 2, why: 'DistMult computes $\\sum_i z_{h,i}r_iz_{t,i}$, and multiplication commutes, so swapping head and tail gives exactly the same score. That is why DistMult cannot model antisymmetric relations like parentOf.' },
    { q: 'In TransE both $(a,r,b)$ and $(b,r,a)$ are true and fitted perfectly. What follows?', a: ['$r=0$ and $z_a=z_b$', '$r$ is a rotation by $\\pi$', '$r=z_a+z_b$', 'Nothing special'], correct: 0, why: '$z_a+r=z_b$ and $z_b+r=z_a$; adding them gives $2r=0$, so $r=0$ and then $z_a=z_b$. TransE can only fit a symmetric relation by collapsing the entities. RotatE avoids this with a rotation by $\\pi$.' },
    { q: 'In RotatE, relation $r_1$ rotates by 30° and $r_2$ by 45° in every dimension. Which relation $r_3$ makes $r_1\\circ r_2\\approx r_3$ (composition)?', a: ['rotation by 15°', 'rotation by 1350°', 'rotation by 37.5°', 'rotation by 75°'], correct: 3, why: 'Rotations compose by multiplying unit complex numbers, $e^{i\\theta_1}e^{i\\theta_2}=e^{i(\\theta_1+\\theta_2)}$, so the angles add: 30° + 45° = 75°.' },
    { q: 'For the query $(\\text{Italy},\\texttt{hasCity},?)$ with test answer Florence, the model ranks Rome, Milan, Paris, Florence, … in that order. Rome and Milan are training facts. What are the raw and filtered ranks?', a: ['raw 4, filtered 4', 'raw 4, filtered 2', 'raw 2, filtered 4', 'raw 3, filtered 1'], correct: 1, why: 'Raw counts every candidate above Florence (3), so rank 4. Filtered removes the other known true tails Rome and Milan first; only Paris remains above, so rank 2.' },
    { q: 'Three test queries have ranks 1, 2 and 4. What are MRR and Hits@3?', a: ['MRR = 0.583, Hits@3 = 0.667', 'MRR = 2.33, Hits@3 = 0.667', 'MRR = 0.583, Hits@3 = 1', 'MRR = 0.429, Hits@3 = 0.333'], correct: 0, why: 'MRR $=(1+1/2+1/4)/3=1.75/3\\approx0.583$. Two of the three ranks are $\\le 3$, so Hits@3 $=2/3\\approx0.667$. (2.33 is the mean rank, a different metric.)' },
    { q: 'R-GCN with $|R|=100$ relations, $d=100$, ignoring the self-loop. How many parameters does one layer need with full matrices, and with $B=10$ bases?', a: ['$10^4$ vs $10^3$', '$10^6$ vs $1.01\\cdot10^5$', '$10^6$ vs $10^6$', '$10^8$ vs $10^5$'], correct: 1, why: 'Full: $|R|d^2=100\\cdot10^4=10^6$. Basis: $Bd^2+|R|B=10\\cdot10^4+100\\cdot10=101{,}000$. The shared bases carry most parameters; each relation only owns 10 coefficients.' },
    { q: 'Spot the mistake: “In our KG, $\\mathcal A_{h,r,t}=0$, so $(h,r,t)$ is false and we can safely use every zero as a negative label.”', a: ['Correct, that is the definition of the adjacency tensor', 'Wrong only for symmetric relations', 'Correct if the KG is large', 'Under the open-world assumption a 0 means unknown, so some sampled negatives are unobserved true facts (false negatives)'], correct: 3, why: 'KGs are incomplete. A missing triple may be true but unrecorded. Negative sampling is therefore a heuristic, and evaluation uses filtered ranking so that other true facts are not counted as errors.' },
    { q: 'What makes GraIL inductive, unlike TransE or R-GCN with one-hot entity inputs?', a: ['It uses larger embeddings', 'It scores a candidate from its enclosing subgraph, with nodes labelled by distances to head and tail instead of by identity', 'It uses a ConvE decoder', 'It trains on the test entities'], correct: 1, why: 'Labels $(d(i,h),d(i,t))$ describe a node\'s role relative to the candidate edge. A never-seen entity in the same structural position gets the same label, so no entity-specific parameter is needed.' }
  ]
});
