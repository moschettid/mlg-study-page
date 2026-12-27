/* Isomorphism & graphlets (end of Lecture 4, first half of Lecture 5): permutation matrices, graph isomorphism,
   automorphisms and orbits, Pržulj's graphlets, the graphlet degree vector and ORCA. */
MLG.page({
  id: 'graphlets',
  order: 6,
  part: 'Classic graph ML',
  title: 'Isomorphism, orbits and graphlets',
  short: 'Isomorphism & graphlets',
  lectures: 'L4–L5',
  prereqs: ['node-features'],
  blurb: 'Relabelling nodes is multiplying by a permutation matrix, and two graphs are “the same” when such a matrix maps one onto the other. The same idea, applied inside tiny subgraphs, gives orbits and the graphlet degree vector: a 73-number fingerprint of every node’s neighbourhood.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Node names are arbitrary, so a good description of a node or a graph must not depend on them. <strong>Permutation matrices</strong> make “renaming the nodes” precise, and two graphs are <strong>isomorphic</strong> when renaming turns one into the other. The same idea, applied inside tiny subgraphs, gives <strong>orbits</strong>: all the structural roles a node can play. Counting them gives each node a fingerprint of 73 numbers.</p></div>

<h2>Renaming nodes: permutation matrices</h2>
<p class="prio core"><b>Core</b> It returns many times, up to the expressivity of GNNs (L4).</p>
<p>Is this molecule toxic? If you number its atoms in another way, it is still the same molecule, so <strong>the answer must not change</strong>. But the adjacency matrix does change, because its rows and columns follow the numbering. To reason about this, we need to write “renaming” as an operation on matrices.</p>
<p>The tool is the <strong>permutation matrix</strong> $P$: the identity matrix with its rows reordered. Each row and each column has exactly one 1. The notes' example uses the renaming $\pi:1\to3,\ 2\to2,\ 3\to1$:</p>
<div class="formula">$$P=\begin{pmatrix}0&0&1\\0&1&0\\1&0&0\end{pmatrix},\qquad PA=\begin{pmatrix}a_{31}&a_{32}&a_{33}\\a_{21}&a_{22}&a_{23}\\a_{11}&a_{12}&a_{13}\end{pmatrix},\qquad AP^\top=\begin{pmatrix}a_{13}&a_{12}&a_{11}\\a_{23}&a_{22}&a_{21}\\a_{33}&a_{32}&a_{31}\end{pmatrix}$$</div>
<ul>
<li>$PA$ <strong>permutes the rows</strong> of $A$: row 1 of $P$ “picks” row 3 of $A$, and so on.</li>
<li>$AP^\top$ <strong>permutes the columns</strong> of $A$ in the same way.</li>
<li><span class="hl">$PAP^\top$ permutes rows <em>and</em> columns</span>. This is exactly renaming the nodes, since node $u$ is both a row and a column of $A$.</li>
</ul>
<p><strong>With numbers.</strong> Take three nodes and the single edge $\{1,2\}$. After the renaming, node 1 is called 3, so the edge must become $\{3,2\}$. The matrices do exactly this:</p>
<div class="formula">$$A=\begin{pmatrix}0&1&0\\1&0&0\\0&0&0\end{pmatrix}\quad\longrightarrow\quad PAP^\top=\begin{pmatrix}0&0&0\\0&0&1\\0&1&0\end{pmatrix}$$</div>
<p>The ones have moved, but the graph is the same: one edge and one isolated node.</p>
<p>Two facts you will use often: $P^\top P=PP^\top=I$ (so $P^{-1}=P^\top$), and $Px$ reorders the entries of a vector $x$ in the same way.</p>

<h2>Graph isomorphism: the same graph with other names</h2>
<p class="prio core"><b>Core</b> Definition, matrix form and the brute-force test (L4).</p>
<p>Two graphs $G$ and $H$ are <strong>isomorphic</strong> if you can rename the nodes of $G$ and obtain $H$. Formally, they have the same number of nodes and edges, and there is a bijection $\varphi:V_G\to V_H$ that preserves adjacency. In matrix form, some permutation matrix turns one adjacency matrix into the other:</p>
<div class="formula">$$\begin{gathered}(u,v)\in E_G\iff(\varphi(u),\varphi(v))\in E_H\\[4pt] G\cong H\iff\exists\ P\text{ permutation with }A_H=PA_GP^\top\end{gathered}$$</div>
<p>The two forms say the same thing: $P$ is just $\varphi$ written as a matrix, with $P_{\varphi(u),u}=1$.</p>
<details class="think"><summary><span>Why the two forms are equivalent</span></summary><div><p>With $P_{\varphi(u),u}=1$ we have $Pe_u=e_{\varphi(u)}$, where $e_u$ is the vector with a single 1 in position $u$. Then $(PA_GP^\top)_{\varphi(u),\varphi(v)}=e_{\varphi(u)}^\top PA_GP^\top e_{\varphi(v)}=e_u^\top A_Ge_v=(A_G)_{uv}$. Preserving adjacency means that this equals $(A_H)_{\varphi(u),\varphi(v)}$. Since $\varphi$ reaches every node of $H$, the two matrices are equal everywhere.</p></div></details>
<p><strong>Example from the notes.</strong> $G$ is the <strong>triangular prism</strong> on nodes 1–6: triangles 1-2-3 and 4-5-6, joined by 1–4, 2–5, 3–6. $H$, on nodes a–f, looks different. But $\varphi(1)=c,\ \varphi(2)=a,\ \varphi(3)=e,\ \varphi(4)=d,\ \varphi(5)=b,\ \varphi(6)=f$ sends each of the nine edges of $G$ onto an edge of $H$.</p>
<div class="fig wide" id="gl-fig-perm"><div class="figtitle">Permutation playground: relabel G until it becomes H</div>
  <div class="controls">
    <button class="btn" id="gl-pm-notes" type="button">apply the notes' φ</button>
    <button class="btn ghost" id="gl-pm-id" type="button">identity (1→a, 2→b, …)</button>
    <button class="btn ghost" id="gl-pm-rand" type="button">random relabelling</button>
  </div>
  <div class="row"><div class="stage" id="gl-pm-g"></div><div class="stage" id="gl-pm-h"></div></div>
  <div class="row"><div class="stage" id="gl-pm-p"></div><div class="stage" id="gl-pm-pap"></div><div class="stage" id="gl-pm-ah"></div></div>
  <div class="readout" id="gl-pm-read"></div>
  <p class="cap">Left: the prism G, each node showing its current name in H's alphabet. Click two nodes of G to swap their names; drag nodes to move them. The middle matrix is P·A_G·Pᵀ written in the order a…f; cells that disagree with A_H are outlined, and edges of G that land on a non-edge of H turn red. Dragging never changes any matrix. Renaming changes the matrix but never the graph: edge count, sorted degrees and triangle count stay put.</p>
</div>
<h3>How to test it</h3>
<ol>
<li><strong>Compare the cheap things first</strong>: number of nodes, number of links, degree distribution. Any difference means “not isomorphic”, and you are done.</li>
<li><strong>If they all agree, you still do not know.</strong> A 6-cycle and two separate triangles both have 6 nodes, 6 edges and all degrees equal to 2, but only one of them is connected. Equal invariants never prove isomorphism.</li>
<li><strong>Brute force</strong>: try every permutation matrix $P$ and check whether $PA_GP^\top=A_H$. There are $n!$ of them: 720 for $n=6$, but about $2.4\times10^{18}$ for $n=20$. This is hopeless for large graphs.</li>
</ol>
<p>Other cheap quantities to compare are triangle counts and the spectrum. No polynomial-time algorithm is known for general graphs. This difficulty comes back when we ask which graphs a GNN can tell apart. That question is called the <strong>expressivity</strong> of GNNs.</p>

<h2>Permutation invariance: the answer must not depend on the names</h2>
<p class="prio core"><b>Core</b> The reason matters, not just the definition (L4).</p>
<p>A model whose answer can change when the atoms are renamed is wrong by design. What we ask depends on the kind of output:</p>
<div class="cols">
<div class="box"><div class="lbl">Invariant: one output for the graph</div><p>Rename the nodes and the output does not change: $$f(PAP^\top)=f(A)$$ Examples: the number of edges, the sorted degree sequence, the eigenvalues of $A$, the number of triangles $\tfrac16\operatorname{tr}(A^3)$.</p></div>
<div class="box"><div class="lbl">Equivariant: one output per node</div><p>Rename the nodes and the output is renamed in the same way: $$f(PAP^\top)=P\,f(A)$$ Example: the degree vector, $(PAP^\top)\mathbb{1}=PA\mathbb{1}$, because $P^\top\mathbb{1}=\mathbb{1}$. Every node feature on the <a href="#node-features">previous page</a> is equivariant.</p></div>
</div>
<p>In words: an <strong>invariant</strong> function ignores the names. An <strong>equivariant</strong> one lets the answers travel with the nodes: if Anna moves from row 1 to row 3, her score moves from position 1 to position 3, but it is still her score.</p>
<p><strong>A model that fails.</strong> Write the rows of $A$ one after the other in a long vector and give it to an <strong>MLP</strong>, a basic neural network (<a href="#ml-toolbox">ML toolbox</a>). An MLP has a separate weight for each input position. The 3-node graph above gives $0\,1\,0\,1\,0\,0\,0\,0\,0$ before the renaming and $0\,0\,0\,0\,0\,1\,0\,1\,0$ after it. The ones now meet other weights, so the output can change although the graph is the same. The model would have to learn separately all the $n!$ ways to write each graph.</p>
<p>This is the main reason why the course moves to <a href="#gnn-basics">message passing</a>, which is built from equivariant pieces such as $AX$: $(PAP^\top)(PX)=P(AX)$.</p>
<p>The formal definitions arrive in Lecture 9, where the notes describe a GNN as a sequence of permutation invariant or equivariant functions. With node features $X$, equivariance reads $Pf(A,X)=f(PAP^\top,PX)$. It is the same $PAP^\top$ as here.</p>

<h2>Graphlets: count small shapes around a node</h2>
<p class="prio core"><b>Core</b> Know the definition word by word, above all <em>induced</em> (L5).</p>
<p>Now back to node features. Degree and clustering coefficient miss a lot. In the notes' example, node $u$ sits in the middle of a dense square and is in many triangles, while node $v$ bridges a triangle, a 4-clique and a short path. Yet $K(u)=K(v)=4$. The clustering coefficient sees only the 1-hop neighbourhood and only one shape, the triangle. So we ask a bigger question:</p>
<div class="idea box"><p>How many times does node $u$ take part in each possible small shape, <strong>and in which role</strong>?</p></div>
<p>The small shapes are called <strong>graphlets</strong>. A graphlet is a subgraph that is:</p>
<ul>
<li><strong>small</strong>: 2 to 5 nodes;</li>
<li><strong>connected</strong>;</li>
<li><strong>non-isomorphic</strong> to the others: each shape appears once in the list, whatever the names of its nodes;</li>
<li><strong>induced</strong>: it keeps <em>all</em> the edges of $G$ between the chosen nodes. If three nodes form a triangle, they count as a triangle and never as an open path •–•–•. In this way every set of nodes is counted as exactly one shape.</li>
</ul>
<p>To speak about a node inside a shape, mark it. A <strong>rooted graphlet</strong> $(H,r)$ is a graphlet $H$ with one node $r$ chosen as the root. The root tells us which <em>position</em> our node has in the shape.</p>

<h2>Orbits: the roles inside a shape</h2>
<p class="prio core"><b>Core</b> Remember orbit = class = <em>role</em>. The numbering of the 30 graphlets and 73 orbits is a detail (L5).</p>
<p>Draw the path of three nodes without names, then drop your node on it. You can put it on an end (a “peripheral” position) or in the middle (a “bridge”). It is one shape with <strong>two roles</strong>, so there are two different things to count. The two ends are the same role, because the path looks the same from both.</p>
<p>What does “look the same” mean exactly? Think of a mirror: two positions have the same role if a symmetry of the shape exchanges them. Such a symmetry is called an <strong>automorphism</strong>: an isomorphism from the graph to itself. It is a bijection $\pi:V\to V$ with $(u,v)\in E\iff(\pi(u),\pi(v))\in E$, or in matrix form $PAP^\top=A$. The <strong>orbit</strong> of $u$ is the set of all places where an automorphism can send it:</p>
<div class="formula">$$\mathrm{Orb}_G(u)=\{\pi(u):\pi\in\mathrm{Aut}(G)\}$$</div>
<p>$\mathrm{Aut}(G)$ is the set of all automorphisms of $G$. Two nodes in the same orbit cannot be distinguished by the structure of the graphlet. The three examples from the notes:</p>
<div class="tbl"><table>
<tr><th>Graphlet</th><th>Automorphisms</th><th>Orbits</th></tr>
<tr><td>edge $u$–$v$ ($G_0$)</td><td>identity; $u\leftrightarrow v$</td><td>one orbit $\{u,v\}$</td></tr>
<tr><td>path $u$–$v$–$w$ ($G_1$)</td><td>identity; $u\leftrightarrow w$</td><td>$\{u,w\}$ (ends) and $\{v\}$ (middle)</td></tr>
<tr><td>diamond ($G_7$): $uv, uz, vw, zw$ + diagonal $uw$</td><td>identity; $v\leftrightarrow z$; $u\leftrightarrow w$; both swaps</td><td>$\{u,w\}$ (degree 3) and $\{v,z\}$ (degree 2)</td></tr>
</table></div>
<p>The diamond is a square $u$–$v$–$w$–$z$ with one diagonal $u$–$w$. Put a mirror on the diagonal: $v$ and $z$ exchange places and nothing else changes, so they have the same role, “outer corner”. The other mirror exchanges $u$ and $w$, the two ends of the diagonal. No symmetry sends $v$ to $u$, because $v$ has 2 links and $u$ has 3. So the diamond has two roles.</p>
<p>To find the automorphisms by brute force, try all permutations of the nodes. You can skip many of them, since an automorphism never sends a node to one with a different degree.</p>
<div class="fig wide" id="gl-fig-orbit"><div class="figtitle">Orbit explorer</div>
  <div class="controls">
    <button class="btn ghost" id="gl-ob-enum" type="button">enumerate every graphlet with 2–5 nodes</button>
  </div>
  <div class="stage" id="gl-ob-atlas"></div>
  <div class="stage" id="gl-ob-atlas5"></div>
  <div class="row"><div class="stage" id="gl-ob-big"></div><div class="readout" id="gl-ob-read" style="flex:1;min-width:240px"></div></div>
  <p class="cap">Top: graphlets G₀–G₈ (up to 4 nodes), each node coloured by its orbit and tagged with Pržulj's orbit number. All orbits are recomputed here by brute force over every permutation. Click a graphlet to enlarge it, then click a node: its orbit lights up and the list shows which automorphisms move it where. The button enumerates all connected graphs on 2–5 nodes up to isomorphism and counts their orbits: you should get 30 and 73.</p>
</div>
<p>Pržulj's atlas gives every shape and every role a number. With 2 to 5 nodes there are <span class="hl"><strong>30 graphlets</strong> $G_0,\dots,G_{29}$ and <strong>73 orbits</strong> $O_0,\dots,O_{72}$</span>. Up to 4 nodes there are 9 graphlets and 15 orbits, $O_0$ to $O_{14}$. The numbers are only names: look them up when you need them.</p>
<details class="think"><summary><span>Which orbit has which number, up to 4 nodes</span></summary><div>
<div class="tbl"><table>
<tr><th>Graphlet</th><th>Orbits</th></tr>
<tr><td>$G_0$ edge</td><td>$O_0$</td></tr>
<tr><td>$G_1$ path on 3 nodes</td><td>$O_1$ end, $O_2$ middle</td></tr>
<tr><td>$G_2$ triangle</td><td>$O_3$</td></tr>
<tr><td>$G_3$ path on 4 nodes</td><td>$O_4$ end, $O_5$ inner</td></tr>
<tr><td>$G_4$ 3-star</td><td>$O_6$ leaf, $O_7$ centre</td></tr>
<tr><td>$G_5$ 4-cycle</td><td>$O_8$</td></tr>
<tr><td>$G_6$ paw (triangle + pendant)</td><td>$O_9$ pendant end, $O_{10}$ triangle nodes of degree 2, $O_{11}$ the node joining them</td></tr>
<tr><td>$G_7$ diamond</td><td>$O_{12}$ degree-2 nodes, $O_{13}$ degree-3 nodes</td></tr>
<tr><td>$G_8$ 4-clique</td><td>$O_{14}$</td></tr>
</table></div>
</div></details>

<h2>The graphlet degree vector (GDV)</h2>
<p class="prio core"><b>Core</b> The goal of the graphlet part. ORCA and the relation between $O_2$ and $O_3$ are “know the idea” (L5).</p>
<p>The degree counts how many edges touch $u$. Now do the same for every role.</p>
<div class="box"><div class="lbl">GDV in three lines</div><ol>
<li><strong>Start:</strong> a node $u$ and the list of the 73 roles.</li>
<li><strong>Count:</strong> look at every connected induced subgraph with 2 to 5 nodes that contains $u$. See which role $u$ plays in it, and add 1 to that role.</li>
<li><strong>Result:</strong> a list of 73 counts, one per role.</li>
</ol><p>So the degree is only the first of the 73 numbers, and the others describe what surrounds the edges.</p></div>
<p>In symbols, the <strong>graphlet degree vector</strong> is</p>
<div class="formula">$$GDV(u)=\big(d_{O_0}(u),\dots,d_{O_{72}}(u)\big)\in\mathbb{R}^{73}$$</div>
<p>where $d_{O_i}(u)$ is the number of induced graphlets in which $u$ sits in orbit $O_i$. Every entry has a meaning you can say in words. Some are old friends:</p>
<ul>
<li>$d_{O_0}(u)=K(u)$. A single edge has only one role, so counting it gives the degree.</li>
<li>$d_{O_3}(u)$ is the number of triangles through $u$, the numerator of $cc(u)$.</li>
<li>$d_{O_2}(u)$ is the number of pairs of neighbours that are <em>not</em> adjacent: $u$ is in the middle of an induced path.</li>
</ul>
<p><strong>Example.</strong> Node $u$ is joined to 1, 2, 3, 5, 6. The other edges are 1–6, 3–4, 4–5. The notes' counts for $u$:</p>
<div class="tbl"><table>
<tr><th>orbit</th><td>$O_0$</td><td>$O_1$</td><td>$O_2$</td><td>$O_3$</td><td>$O_4$</td><td>$O_5$</td><td>$O_6$</td><td>$O_7$</td><td>$O_8$</td><td>$O_9$</td><td>$O_{10}$</td><td>$O_{11}$</td><td>$O_{12}$</td><td>$O_{13}$</td><td>$O_{14}$</td></tr>
<tr><th>$u$</th><td>5</td><td>2</td><td>9</td><td>1</td><td>0</td><td>6</td><td>0</td><td>7</td><td>1</td><td>0</td><td>0</td><td>3</td><td>0</td><td>0</td><td>0</td></tr>
</table></div>
<p>How three of these numbers arise:</p>
<ul>
<li>$d_{O_1}(u)=2$: $u$ is the end of the two paths $u$–3–4 and $u$–5–4.</li>
<li>$d_{O_7}(u)=7$: $u$ is the centre of a star with three leaves in 7 ways.</li>
<li>$d_{O_8}(u)=1$: there is one 4-cycle, $u$–3–4–5.</li>
</ul>
<p><strong>What the vector says about $u$.</strong> The counts for “middle of a path” ($O_2$, 9) and “centre of a star” ($O_7$, 7) are high. The counts for “end of a path” ($O_1$, 2) and “triangle” ($O_3$, 1) are low. So $u$ is a centre whose neighbours mostly do not know each other. The degree alone, 5, could not tell you this: in a clique of 6 nodes every node also has degree 5, but there $O_2$ is 0 and $O_3$ is 10.</p>
<div class="fig wide" id="gl-fig-gdv"><div class="figtitle">Live GDV counter (orbits 0–14)</div>
  <div class="controls">
    <label><input type="checkbox" id="gl-gd-edit"> edit mode: click two nodes to add or remove an edge</label>
    <button class="btn ghost" id="gl-gd-reset" type="button">restore the notes' graph</button>
  </div>
  <div class="row"><div class="stage" id="gl-gd-stage"></div><div class="stage" id="gl-gd-bars"></div></div>
  <div class="controls">
    <label>show instances of orbit <select id="gl-gd-orbit"></select></label>
    <button class="btn ghost" id="gl-gd-prev" type="button">◀</button>
    <button class="btn ghost" id="gl-gd-next" type="button">▶</button>
  </div>
  <div class="readout" id="gl-gd-read"></div>
  <div class="stage" id="gl-gd-mat"></div>
  <p class="cap">Click a node to count its orbits (all 4-node-or-smaller induced subgraphs containing it are enumerated). Pick an orbit and step through its instances with the arrows; the instance is highlighted on the graph. Check u against the table above, then turn on edit mode, add the edge 2–3 and watch O₂ drop by one while O₃ rises by one. The matrix at the bottom is the GDV of every node: a ready-made feature table.</p>
</div>
<details class="think"><summary><span>Why is $d_{O_6}(u)=0$ but $d_{O_7}(u)=7$?</span></summary><div><p>$O_7$ is the <em>centre</em> of a 3-star: pick three neighbours of $u$ that are pairwise non-adjacent. Of the $\binom53=10$ triples, the three that contain both 1 and 6 fail, which leaves 7.</p><p>$O_6$ is a <em>leaf</em> of a 3-star: $u$ would need a neighbour with two other neighbours, not adjacent to each other or to $u$. Nodes 1, 3, 5, 6 have only one neighbour besides $u$, and node 2 has none, so there is no such star.</p></div></details>

<h3>ORCA: solve equations instead of listing subgraphs</h3>
<p>Listing every small subgraph is slow. But the counts are not independent. Take any pair of neighbours of $u$: either they are adjacent, and make a triangle (orbit 3), or they are not, and make an open path (orbit 2). So</p>
<div class="formula">$$d_{O_2}(u)+d_{O_3}(u)=\binom{K(u)}2$$</div>
<p>In the example, $9+1=10=\binom52$. If you know the degree and the triangles, you get $d_{O_2}$ by a subtraction, without looking for any path. The <em>shape</em> of this relation matters more than the relation itself: it is a <strong>linear equation between orbit counts</strong>.</p>
<p><strong>ORCA</strong> (ORbit Counting Algorithm) builds a whole system of such equations. The unknowns are the orbit counts. The known side is made of cheap quantities, such as degrees and the overlap of two neighbourhoods. It solves the system instead of enumerating every graphlet. The notes describe it as a C program; the course uses its Python binding <code>orbit-count</code> (notebook <code>getting_started_orbit_count.ipynb</code>). It needs an undirected graph with no self-loops.</p>

<h3>From one node to a whole network: the GDD</h3>
<div class="chips"><span class="chip">beyond the notes · from the exam paper by Pržulj</span></div>
<p>The GDV describes one node. To compare two <em>networks</em>, generalise the degree distribution in the same way. The degree distribution says how many nodes have degree $k$, that is, how many nodes touch orbit $O_0$ exactly $k$ times. The <strong>graphlet degree distribution</strong> (GDD) asks this for every orbit $j$: how many nodes touch orbit $O_j$ exactly $k$ times? This gives 73 distributions, and the first one is the ordinary degree distribution.</p>
<p>In the 7-node example, take orbit $O_3$. The only triangle is $u$–1–6, so three nodes touch $O_3$ once and four nodes touch it zero times. Comparing the 73 distributions of two networks gives one similarity score, the <strong>GDD agreement</strong>. Its use is described in the paper box at the end of the page.</p>

<h2>GDV as node features, and the ablation study</h2>
<p class="prio core"><b>Core</b> The ablation study (L5).</p>
<p>The GDV goes straight into the pipeline of the previous page: one row per node, 73 columns. Because each column is a role, the features are readable. Many classifiers can report the <strong>importance</strong> of each column, that is, how much their decisions rely on it, so you learn which role matters. The course extends the Cora example in two ways: it adds (a) the full GDV and (b) the node's own text features, that is, the words of the paper, reduced with <strong>PCA</strong> (explained below).</p>
<p><strong>The question.</strong> Now the table has several blocks of columns: basic structure, GDV, text. The accuracy of the full model does not tell you which block did the work. An <strong>ablation study</strong> answers this: remove one ingredient at a time (no GDV, no text features, only the first 15 orbits…), train again, and compare. The word comes from <strong>neurosurgery</strong>: switch a brain region off for a moment and see which function disappears.</p>
<p>How to read the result, with invented numbers:</p>
<div class="tbl"><table>
<tr><th>Model</th><th>Accuracy</th><th>What you conclude</th></tr>
<tr><td>everything on</td><td>0.80</td><td>the reference</td></tr>
<tr><td>without text</td><td>0.55</td><td>a big drop: the model needs the text</td></tr>
<tr><td>without GDV</td><td>0.80</td><td>no change: given the rest, the GDV was not needed</td></tr>
<tr><td>without basic structure</td><td>0.82</td><td>it gets better: this block was adding noise</td></tr>
</table></div>
<p>“Not needed” means not needed <em>next to the other blocks</em>. If two blocks carry the same information, you can remove either one and see no change. Small differences can also come from the choice of the split.</p>
<div class="ml box"><div class="lbl">PCA and scaling</div><p><strong>PCA</strong> (principal component analysis) replaces many columns with a few new ones. Think of points in space that lie almost on a line: one number, the position along the line, describes each point nearly as well as its three coordinates. PCA finds the directions along which the data varies most, and keeps only the positions along them. Each new column is a weighted sum of the old ones.</p><p>It works well when the columns are <strong>correlated</strong>, that is, when they rise and fall together and so repeat information. GDV columns are strongly correlated (the relation between $O_2$ and $O_3$ is one reason), so PCA or standardisation is usually applied before a classifier. Fit it on the training nodes only, then apply it to the test nodes.</p><p>Also, counts grow very fast with the degree, so people often use $\log(1+d)$, or compare nodes with a similarity that gives less weight to orbits implied by others. Pržulj's group uses such a weighted distance to compare GDVs.</p></div>
<p><strong>What the runs on Cora in the lecture showed.</strong> A split is a choice of which nodes are for training and which for testing. Planetoid is the fixed public split, with only 20 training nodes per class. Stacking is the “committee” of classifiers from the <a href="#node-features">previous page</a>.</p>
<ul>
<li>On a random split, with everything on, stacking reached about 0.73. The structural features of the previous lecture alone had reached about 0.5 at best.</li>
<li>On the standard Planetoid split, structural features alone reached only about 0.29 with logistic regression. Adding the GDV changed little.</li>
<li>Text alone did better than text + graph features: here the graph features acted as noise.</li>
</ul>
<p><strong>How can more information hurt?</strong> With few training nodes, some useless column will match their classes by pure chance. The classifier gives weight to that column, and the match disappears on the test nodes. This is a form of <strong>overfitting</strong>: learning accidents of the training set instead of real patterns.</p>
<p>Orbit counts come from biology (protein networks). They are often less useful in social networks, which are noisier. But the lesson is about method: <span class="hl">one split is one case, so repeat it many times</span>.</p>
<details class="think"><summary><span>The code, and two practical warnings</span></summary><div>
<pre><code>import networkx as nx
from itertools import combinations

def gdv_up_to_3(G, u):
    """Orbits 0-3 by hand: degree, path end, path middle, triangle."""
    N = set(G[u])
    o0 = len(N)
    o3 = sum(1 for a, b in combinations(N, 2) if G.has_edge(a, b))
    o2 = o0 * (o0 - 1) // 2 - o3                       # d_O2 + d_O3 = C(K,2)
    o1 = sum(1 for v in N for w in G[v] if w != u and w not in N)
    return [o0, o1, o2, o3]

G = nx.Graph([('u',1),('u',2),('u',3),('u',5),('u',6),(1,6),(3,4),(4,5)])
print(gdv_up_to_3(G, 'u'))    # [5, 2, 9, 1]
# all 73 orbits: use ORCA (C) or its Python binding, as in the course notebook</code></pre>
<p>Keep one fixed node order for all the feature blocks, or the rows get mixed up. Orbits can also be defined for directed graphs, but it becomes messy, and the course keeps to undirected ones.</p>
</div></details>

<h2>The Weisfeiler–Lehman test: a fast, incomplete isomorphism test</h2>
<p class="prio know"><b>Know the idea</b> An approximate isomorphism test, linked to what GNNs can distinguish. The details below are extra (L4).</p>
<div class="chips"><span class="chip">beyond the notes</span></div>
<p>The <strong>Weisfeiler–Lehman test</strong> is fast, but sometimes it cannot decide. The GNN pages of this site refer to it. It is also called <strong>1-WL</strong> or <strong>colour refinement</strong>, because nodes carry colours:</p>
<ol>
<li>Give every node the same colour (or a colour for its label or features, if it has any).</li>
<li>In each round, give every node a new colour that depends on its own colour and on the colours of its neighbours, counted with repetitions. (A set with repetitions is a <strong>multiset</strong>: “two red, one blue” is different from “one red, one blue”.) Two nodes get the same new colour only if both parts agree.</li>
<li>Stop when the groups of nodes with equal colour no longer change (at most $n$ rounds).</li>
</ol>
<details class="think"><summary><span>One round as a formula</span></summary><div>
<div class="formula">$$c^{t+1}(u)=\mathrm{HASH}\Big(c^t(u),\ \{\!\!\{\,c^t(v):v\in N(u)\,\}\!\!\}\Big)\qquad\text{with HASH injective}$$</div>
<p>$c^t(u)$ is the colour of $u$ after $t$ rounds, and the double braces are a multiset. HASH is the rule that names the new colours; <em>injective</em> means that different inputs get different colours.</p>
</div></details>
<p>To compare two graphs, run the test on both with the same rule for naming the colours. If the colour counts ever differ, the graphs are <strong>not isomorphic</strong>. If they never differ, the test is <strong>inconclusive</strong>.</p>
<p><strong>Example.</strong> Take the path $a-b-c-d$. Round 1 separates the nodes by degree: ends $\{a,d\}$ and inner nodes $\{b,c\}$. Round 2 changes nothing: each end sees one inner node, and each inner node sees one end and one inner node. The final classes are exactly the orbits of the path. In general WL classes can be coarser than orbits, never finer.</p>
<div class="fig static"><div class="figtitle">Where it fails: C₆ and two triangles</div><div class="stage"><svg viewBox="0 0 340 130" width="340" style="max-width:100%;height:auto" role="img" aria-label="A 6-cycle next to two disjoint triangles, all nodes in the same colour"><g style="stroke:var(--muted);stroke-width:2"><line x1="102" y1="60" x2="81" y2="96"/><line x1="81" y1="96" x2="39" y2="96"/><line x1="39" y1="96" x2="18" y2="60"/><line x1="18" y1="60" x2="39" y2="24"/><line x1="39" y1="24" x2="81" y2="24"/><line x1="81" y1="24" x2="102" y2="60"/><line x1="190" y1="25" x2="160" y2="85"/><line x1="160" y1="85" x2="220" y2="85"/><line x1="220" y1="85" x2="190" y2="25"/><line x1="285" y1="25" x2="255" y2="85"/><line x1="255" y1="85" x2="315" y2="85"/><line x1="315" y1="85" x2="285" y2="25"/></g><g style="fill:var(--mark)"><circle cx="102" cy="60" r="7"/><circle cx="81" cy="96" r="7"/><circle cx="39" cy="96" r="7"/><circle cx="18" cy="60" r="7"/><circle cx="39" cy="24" r="7"/><circle cx="81" cy="24" r="7"/><circle cx="190" cy="25" r="7"/><circle cx="160" cy="85" r="7"/><circle cx="220" cy="85" r="7"/><circle cx="285" cy="25" r="7"/><circle cx="255" cy="85" r="7"/><circle cx="315" cy="85" r="7"/></g><g style="fill:currentColor;font-size:13px" text-anchor="middle"><text x="60" y="124">C₆</text><text x="237" y="124">two triangles</text></g></svg></div><p class="cap">Every node has degree 2 and sees two neighbours of its own colour, so all twelve nodes keep one colour forever. WL cannot tell these graphs apart, although one is connected and the other is not. The same happens for any two $d$-regular graphs with the same number of nodes.</p></div>
<p><strong>Why GNNs care.</strong> In a <a href="#gnn-basics">message-passing</a> GNN each node $u$ has a vector $h_u$ in place of a colour. A layer has the same shape as a WL round: it updates $h_u$ from its old value and the multiset of the neighbours' vectors. If two nodes always have the same colour, the GNN gives them the same vector. So a message-passing GNN can <strong>never separate two graphs that 1-WL cannot</strong>.</p>
<p>It reaches that limit when its aggregation is injective on multisets, that is, when different multisets give different results. The mean is not: “one red, one blue” and “two red, two blue” have the same mean. This is the idea behind GIN (Xu et al., 2019), which uses a sum.</p>
<p>Counting triangles or graphlets as input features goes beyond the limit: a triangle count separates the two graphs in the figure at once.</p>

<h2>Three descriptions of a node, side by side</h2>
<div class="tbl"><table>
<tr><th></th><th>Degree</th><th>Clustering coefficient</th><th>GDV</th></tr>
<tr><td>Shapes it counts</td><td>the edge</td><td>the triangle</td><td>all 30 graphlets</td></tr>
<tr><td>Does it separate roles?</td><td>an edge has only one</td><td>a triangle has only one</td><td class="yes">yes, 73 orbits</td></tr>
<tr><td>How far it looks</td><td>1 hop</td><td>1 hop</td><td>up to 4 hops (the end of a 5-node path)</td></tr>
<tr><td>Numbers per node</td><td>1</td><td>1, a fraction</td><td>73 counts</td></tr>
</table></div>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Node names are arbitrary. Renaming the nodes turns $A$ into $PAP^\top$, and two graphs are isomorphic if some $P$ maps one matrix onto the other. A prediction for a graph must be invariant to this, and node features must be equivariant. Graphlets are small, connected, induced subgraphs with 2 to 5 nodes. A node can play different roles in the same shape: in a path, the end or the middle. These roles are the orbits, defined by the symmetries of the graphlet. There are 30 graphlets and 73 orbits. The graphlet degree vector counts how often a node appears in each orbit, so it generalises the degree and the triangle count. ORCA computes it by solving linear equations. To know if it helps a model, do an ablation study, on several splits.”</p></div>

<details class="think"><summary><span>Slips in the handwritten notes on these topics</span></summary><div><ul>
<li><strong>Automorphisms of the diamond.</strong> The fourth one is written $(u\to w,\ v\to z,\ w\to u,\ z\to\ \_)$ with the last entry blank. It must be $z\to v$: a bijection that sends $v$ to $z$ has to send something to $v$, and $z$ is the only node left.</li>
<li><strong>The nine $O_2$ pairs</strong> of the 7-node example. In the list, “23” is written twice; the second one is <strong>25</strong>. The pairs are 12, 13, 15, 23, 25, 26, 35, 36, 56: all ten pairs of neighbours except 16, which is an edge.</li>
</ul></div></details>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>Biological Network Comparison Using Graphlet Degree Distribution</b><span class="who">N. Pržulj, Bioinformatics, 2007</span>
<div class="note">The paper introduces the 73 automorphism orbits of the 2–5-node graphlets (the atlas in the notes comes from it) and the <strong>graphlet degree distribution</strong>: for each orbit $j$, how many nodes touch orbit $j$ exactly $k$ times. Comparing these 73 distributions between two networks gives the <strong>GDD agreement</strong>, a much finer similarity than the degree distribution alone. Pržulj uses it to test which random-graph model (Erdős–Rényi, scale-free, geometric) best fits protein–protein interaction networks. Implementing it means counting orbits (ORCA), building the scaled and normalised distributions, computing the agreement, and repeating on real networks (for example yeast or human PPI networks) versus model graphs of the same size generated with NetworkX.</div></div>
</div>
`,
  init(root) {
    const { el, graph, color, la } = MLG;
    const q = (s) => root.querySelector(s);
    const R = MLG.rng(5);

    // ---------- helpers ----------
    function perms(n) { const out = []; const a = [...Array(n).keys()]; (function rec(k) { if (k === n) { out.push(a.slice()); return; } for (let i = k; i < n; i++) { [a[k], a[i]] = [a[i], a[k]]; rec(k + 1); [a[k], a[i]] = [a[i], a[k]]; } })(0); return out; }
    const PERMS = [2, 3, 4, 5].reduce((o, n) => { o[n] = perms(n); return o; }, {});
    function automorphisms(n, E) {
      const A = la.adj(n, E);
      return PERMS[n].filter(p => E.every(([a, b]) => A[p[a]][p[b]]));
    }
    function orbitsOf(n, E) { // returns orbit id per node (0..), in order of first appearance
      const aut = automorphisms(n, E); const id = new Array(n).fill(-1); let k = 0;
      for (let v = 0; v < n; v++) if (id[v] < 0) { aut.forEach(p => { id[p[v]] = k; }); k++; }
      return { id, count: k, aut };
    }

    // ---------- 1. permutation playground ----------
    (function () {
      const EG = [[0, 3], [0, 2], [0, 1], [1, 2], [2, 5], [3, 5], [3, 4], [4, 5], [1, 4]]; // notes' edge order (1)…(9), 0-based
      const L = 'abcdef';
      const EH = [['c', 'd'], ['c', 'e'], ['a', 'c'], ['a', 'e'], ['e', 'f'], ['d', 'f'], ['b', 'd'], ['b', 'f'], ['a', 'b']].map(([x, y]) => [L.indexOf(x), L.indexOf(y)]);
      const AG = la.adj(6, EG), AH = la.adj(6, EH);
      const NOTES = [2, 0, 4, 3, 1, 5];
      let phi = [0, 1, 2, 3, 4, 5], sel = null;
      const posG = [[90, 40], [40, 190], [140, 115], [250, 40], [200, 190], [300, 115]];
      const gG = graph(q('#gl-pm-g'), { nodes: posG.map((p, i) => ({ id: i, x: p[0] + 10, y: p[1] + 10, label: String(i + 1) })), edges: EG.map(([s, t], k) => ({ s, t, label: String(k + 1) })) }, { width: 360, height: 240, r: 17, edgeLabels: true });
      const posH = MLG.layout.circle(6, 260, 240, 36);
      const gH = graph(q('#gl-pm-h'), { nodes: posH.map((p, i) => ({ id: i, x: p.x, y: p.y, label: L[i] })), edges: EH }, { width: 260, height: 240, r: 15, drag: false });
      const cell = (x) => x ? '1' : '·';
      function draw() {
        const P = la.zeros(6); phi.forEach((a, u) => { P[a][u] = 1; });
        const PAP = la.mul(la.mul(P, AG), la.T(P));
        let mism = 0; PAP.forEach((r, i) => r.forEach((x, j) => { if (x !== AH[i][j]) mism++; }));
        gG.nodeStyle((n, i) => ({ label: L[phi[i]], ring: sel === i, fill: sel === i ? color.token('--mark') : null }));
        gG.badges((n, i) => 'node ' + (i + 1));
        const imgOk = EG.map(([u, v]) => AH[phi[u]][phi[v]] === 1);
        gG.edgeStyle((e, k) => imgOk[k] ? {} : { color: color.token('--bad'), width: 3 });
        const hit = new Set(EG.map(([u, v]) => Math.min(phi[u], phi[v]) + '-' + Math.max(phi[u], phi[v])));
        gH.edgeStyle(e => hit.has(Math.min(e.s, e.t) + '-' + Math.max(e.s, e.t)) ? { hot: true } : { dim: true });
        const lbl = (title, M, opts) => { const d = q(opts.id); d.innerHTML = ''; const h = el('div', { class: 'mono', text: title }, d); h.style.marginBottom = '4px'; const box = el('div', {}, d); MLG.matrix(box, M, opts); };
        lbl('P  (row φ(u), column u)', P, { id: '#gl-pm-p', rows: L.split(''), cols: [1, 2, 3, 4, 5, 6], fmt: cell });
        lbl('P · A_G · Pᵀ', PAP, { id: '#gl-pm-pap', rows: L.split(''), cols: L.split(''), fmt: cell, hot: (i, j) => PAP[i][j] !== AH[i][j] });
        lbl('A_H', AH, { id: '#gl-pm-ah', rows: L.split(''), cols: L.split(''), fmt: cell });
        const deg = la.degrees(AG), degP = la.degrees(PAP);
        const tri = M => { let t = 0; for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) for (let k = j + 1; k < 6; k++) t += M[i][j] * M[j][k] * M[i][k]; return t; };
        read.textContent = `φ: ${phi.map((a, u) => (u + 1) + '→' + L[a]).join('  ')}\n` +
          `cells of P·A_G·Pᵀ that differ from A_H: ${mism}` + (mism === 0 ? '   ⇒ A_H = P A_G Pᵀ: φ is an isomorphism, all 9 edges map onto edges' : `   (${imgOk.filter(x => !x).length} of G's edges land on non-edges of H)`) + '\n' +
          `invariants of the relabelled graph: |E| = ${degP.reduce((a, b) => a + b, 0) / 2}, sorted degrees = [${degP.slice().sort().join(',')}], triangles = ${tri(PAP)}  (always the same)\n` +
          `degree vector in order a…f = [${degP.join(',')}] = P·[${deg.join(',')}]  (equivariant)`;
        read.style.outline = mism === 0 ? '2px solid var(--ok)' : '';
      }
      const read = q('#gl-pm-read');
      gG.onClick(id => {
        if (sel === null) sel = id;
        else if (sel === id) sel = null;
        else { [phi[sel], phi[id]] = [phi[id], phi[sel]]; sel = null; }
        draw();
      });
      q('#gl-pm-notes').addEventListener('click', () => { phi = NOTES.slice(); sel = null; draw(); });
      q('#gl-pm-id').addEventListener('click', () => { phi = [0, 1, 2, 3, 4, 5]; sel = null; draw(); });
      q('#gl-pm-rand').addEventListener('click', () => { for (let i = 5; i > 0; i--) { const j = R.int(i + 1); [phi[i], phi[j]] = [phi[j], phi[i]]; } sel = null; draw(); });
      draw();
    })();

    // ---------- 2. orbit explorer ----------
    (function () {
      // graphlets G0..G8 with Pržulj's orbit numbers per node, node names and mini/big positions (unit box 0..1)
      const GL = [
        { name: 'G₀', names: ['u', 'v'], E: [[0, 1]], orb: [0, 0], P: [[.5, .1], [.5, .9]] },
        { name: 'G₁', names: ['u', 'v', 'w'], E: [[0, 1], [1, 2]], orb: [1, 2, 1], P: [[.5, .05], [.5, .5], [.5, .95]] },
        { name: 'G₂', names: ['a', 'b', 'c'], E: [[0, 1], [1, 2], [0, 2]], orb: [3, 3, 3], P: [[.5, .1], [.1, .85], [.9, .85]] },
        { name: 'G₃', names: ['a', 'b', 'c', 'd'], E: [[0, 1], [1, 2], [2, 3]], orb: [4, 5, 5, 4], P: [[.5, .02], [.5, .34], [.5, .66], [.5, .98]] },
        { name: 'G₄', names: ['c', 'a', 'b', 'd'], E: [[0, 1], [0, 2], [0, 3]], orb: [7, 6, 6, 6], P: [[.5, .5], [.5, .05], [.1, .85], [.9, .85]] },
        { name: 'G₅', names: ['a', 'b', 'c', 'd'], E: [[0, 1], [1, 2], [2, 3], [3, 0]], orb: [8, 8, 8, 8], P: [[.1, .1], [.9, .1], [.9, .9], [.1, .9]] },
        { name: 'G₆', names: ['a', 'b', 'c', 'd'], E: [[0, 1], [0, 2], [1, 2], [2, 3]], orb: [10, 10, 11, 9], P: [[.1, .05], [.9, .05], [.5, .45], [.5, .82]] },
        { name: 'G₇', names: ['u', 'v', 'w', 'z'], E: [[0, 1], [0, 3], [1, 2], [3, 2], [0, 2]], orb: [13, 12, 13, 12], P: [[.1, .1], [.9, .1], [.9, .9], [.1, .9]] },
        { name: 'G₈', names: ['a', 'b', 'c', 'd'], E: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], orb: [14, 14, 14, 14], P: [[.5, .05], [.1, .85], [.9, .85], [.5, .55]] }
      ];
      GL.forEach(g => { g.n = g.names.length; g.o = orbitsOf(g.n, g.E); });
      const atlas = q('#gl-ob-atlas'), atlas5 = q('#gl-ob-atlas5'), big = q('#gl-ob-big'), read = q('#gl-ob-read');
      let cur = GL[7], curNode = 0;
      function mini(svg, g, x0, y0, w, h, label, onPick, orbitLabel) {
        const grp = el('g', { class: 'mapnode', tabindex: 0, role: 'button', 'aria-label': 'graphlet ' + label }, svg);
        const bg = el('rect', { x: x0 + 2, y: y0 + 2, width: w - 4, height: h - 4, rx: 8 }, grp);
        bg.style.fill = g === cur ? color.token('--node-soft') : color.token('--surface'); bg.style.stroke = color.token('--line');
        const px = p => x0 + 16 + p[0] * (w - 32), py = p => y0 + 14 + p[1] * (h - 46);
        g.E.forEach(([a, b]) => { const l = el('line', { x1: px(g.P[a]), y1: py(g.P[a]), x2: px(g.P[b]), y2: py(g.P[b]) }, grp); l.style.stroke = color.token('--edge'); l.style.strokeWidth = 1.6; });
        g.P.forEach((p, i) => {
          const c = el('circle', { cx: px(p), cy: py(p), r: 5.5 }, grp); c.style.fill = color.cat(g.o.id[i]); c.style.stroke = color.token('--surface'); c.style.strokeWidth = 1.2;
          if (orbitLabel) { const cx = g.P.reduce((a, q) => a + q[0], 0) / g.n, cy = g.P.reduce((a, q) => a + q[1], 0) / g.n; let dx = p[0] - cx, dy = p[1] - cy; const dl = Math.hypot(dx, dy); if (dl < 0.08 || g.P.every(q => q[0] === g.P[0][0])) { dx = 1; dy = 0; } else { dx /= dl; dy /= dl; } const t = el('text', { x: px(p) + dx * 11, y: py(p) + dy * 11 + 3, 'text-anchor': 'middle', text: orbitLabel(i) }, grp); t.style.fill = color.token('--muted'); t.style.font = '600 9px var(--f-mono)'; }
        });
        const t = el('text', { x: x0 + w / 2, y: y0 + h - 9, 'text-anchor': 'middle', text: label }, grp); t.style.fill = color.token('--ink'); t.style.font = '600 11px var(--f-display)';
        grp.addEventListener('click', onPick); grp.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onPick(); } });
      }
      function drawAtlas() {
        atlas.innerHTML = '';
        const W = 9 * 92, svg = el('svg', { viewBox: `0 0 ${W} 120`, width: W, role: 'img', 'aria-label': 'graphlets G0 to G8' }, atlas);
        GL.forEach((g, k) => mini(svg, g, k * 92, 0, 92, 120, g.name, () => { cur = g; curNode = 0; drawAtlas(); if (five) drawFive(); drawBig(); }, i => g.orb[i]));
      }
      let five = null;
      function enumerate() {
        const res = {};
        for (let n = 2; n <= 5; n++) {
          const pairs = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([i, j]);
          const seen = new Set(), list = [];
          for (let mask = 1; mask < (1 << pairs.length); mask++) {
            const E = pairs.filter((_, k) => mask >> k & 1);
            const N = Array.from({ length: n }, () => []); E.forEach(([a, b]) => { N[a].push(b); N[b].push(a); });
            const vis = new Set([0]), st = [0]; while (st.length) { const v = st.pop(); N[v].forEach(w => { if (!vis.has(w)) { vis.add(w); st.push(w); } }); }
            if (vis.size < n) continue;
            const A = la.adj(n, E);
            let canon = null; PERMS[n].forEach(p => { let s = ''; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) s += A[p[i]][p[j]]; if (canon === null || s < canon) canon = s; });
            if (seen.has(canon)) continue; seen.add(canon);
            list.push({ n, E, names: 'abcde'.slice(0, n).split('') });
          }
          list.forEach(g => { g.o = orbitsOf(n, g.E); const deg = la.degrees(la.adj(n, g.E)); g.key = g.E.length * 100 + Math.max(...deg); });
          list.sort((a, b) => a.key - b.key);
          res[n] = list;
        }
        return res;
      }
      function drawFive() {
        atlas5.innerHTML = '';
        const list = five[5], cols = 7, w = 84, h = 96;
        const svg = el('svg', { viewBox: `0 0 ${cols * w} ${Math.ceil(list.length / cols) * h}`, width: cols * w, role: 'img', 'aria-label': 'five-node graphlets' }, atlas5);
        list.forEach((g, k) => {
          if (!g.P) g.P = MLG.layout.circle(5, 1, 1, 0).map(p => [0.5 + (p.x - 0.5) * 1, 0.5 + (p.y - 0.5) * 1]);
          mini(svg, g, (k % cols) * w, Math.floor(k / cols) * h, w, h, g.E.length + ' edges · ' + g.o.count + ' orb', () => { cur = g; curNode = 0; drawAtlas(); drawFive(); drawBig(); });
        });
      }
      function drawBig() {
        big.innerHTML = '';
        const W = 280, H = 240;
        const nodes = cur.P.map((p, i) => ({ id: i, x: 40 + p[0] * (W - 80), y: 30 + p[1] * (H - 60), label: cur.names[i] }));
        const g = graph(big, { nodes, edges: cur.E }, { width: W, height: H, r: 17, drag: false });
        const oid = cur.o.id[curNode];
        g.nodeStyle((n, i) => ({ fill: color.cat(cur.o.id[i]), ring: cur.o.id[i] === oid, dim: cur.o.id[i] !== oid }));
        if (cur.orb) g.badges((n, i) => 'O' + cur.orb[i]);
        g.onClick(id => { curNode = id; drawBig(); });
        const nm = cur.names, x = curNode;
        const mates = nm.filter((_, i) => cur.o.id[i] === oid);
        let s = `${cur.name || (cur.n + '-node graphlet')}: |Aut| = ${cur.o.aut.length} automorphisms, ${cur.o.count} orbit${cur.o.count > 1 ? 's' : ''}\n`;
        s += `Orb(${nm[x]}) = {${mates.join(', ')}}` + (cur.orb ? `  = orbit O${cur.orb[x]}` : '  (one of orbits 15–72)') + '\n\n';
        cur.o.aut.slice(0, 12).forEach(p => { s += '  ' + p.map((t, i) => nm[i] + '→' + nm[t]).join(' ') + (p[x] !== x ? `    moves ${nm[x]} to ${nm[p[x]]}` : '') + '\n'; });
        if (cur.o.aut.length > 12) s += `  … ${cur.o.aut.length - 12} more\n`;
        if (five) {
          const tot = [2, 3, 4, 5].map(n => [n, five[n].length, five[n].reduce((a, g) => a + g.o.count, 0)]);
          s += '\nenumerated live:\n' + tot.map(([n, gc, oc]) => `  ${n} nodes: ${gc} graphlets, ${oc} orbits`).join('\n') +
            `\n  total: ${tot.reduce((a, t) => a + t[1], 0)} graphlets, ${tot.reduce((a, t) => a + t[2], 0)} orbits`;
        }
        read.textContent = s;
      }
      q('#gl-ob-enum').addEventListener('click', () => { if (!five) five = enumerate(); drawFive(); drawBig(); });
      drawAtlas(); drawBig();
    })();

    // ---------- 3. GDV counter ----------
    (function () {
      const names = ['u', '1', '2', '3', '4', '5', '6'];
      const POS = [[240, 150], [30, 162], [135, 240], [351, 249], [455, 150], [351, 69], [135, 60]];
      const BASE = [[0, 1], [0, 2], [0, 3], [0, 5], [0, 6], [1, 6], [3, 4], [4, 5]];
      let E = BASE.map(e => e.slice()), cur = 0, orbit = 7, inst = 0, pick = null;
      const stage = q('#gl-gd-stage'), bars = q('#gl-gd-bars'), read = q('#gl-gd-read'), sel = q('#gl-gd-orbit'), edit = q('#gl-gd-edit');
      const ODESC = ['edge', 'end of 3-path', 'middle of 3-path', 'triangle', 'end of 4-path', 'inner of 4-path', 'leaf of 3-star', 'centre of 3-star', '4-cycle', 'pendant of paw', 'deg-2 node of paw', 'deg-3 node of paw', 'deg-2 node of diamond', 'deg-3 node of diamond', '4-clique'];
      ODESC.forEach((d, i) => { const o = el('option', { value: i, text: `O${i}: ${d}` }, sel); if (i === orbit) o.selected = true; });
      function count() {
        const n = 7, A = la.adj(n, E);
        const res = Array.from({ length: n }, () => Array.from({ length: 15 }, () => []));
        for (let mask = 1; mask < (1 << n); mask++) {
          const S = []; for (let i = 0; i < n; i++) if (mask >> i & 1) S.push(i);
          if (S.length < 2 || S.length > 4) continue;
          const deg = S.map(a => S.reduce((s, b) => s + A[a][b], 0)), m = deg.reduce((a, b) => a + b, 0) / 2;
          const vis = new Set([S[0]]), st = [S[0]]; while (st.length) { const v = st.pop(); S.forEach(w => { if (A[v][w] && !vis.has(w)) { vis.add(w); st.push(w); } }); }
          if (vis.size < S.length) continue;
          S.forEach((v, k) => {
            const d = deg[k]; let o;
            if (S.length === 2) o = 0;
            else if (S.length === 3) o = m === 3 ? 3 : (d === 1 ? 1 : 2);
            else if (m === 3) o = Math.max(...deg) === 3 ? (d === 3 ? 7 : 6) : (d === 1 ? 4 : 5);
            else if (m === 4) o = Math.max(...deg) === 2 ? 8 : (d === 1 ? 9 : d === 2 ? 10 : 11);
            else if (m === 5) o = d === 2 ? 12 : 13;
            else o = 14;
            res[v][o].push(S);
          });
        }
        return res;
      }
      let g;
      function build() {
        stage.innerHTML = '';
        g = graph(stage, { nodes: POS.map((p, i) => ({ id: i, x: p[0], y: p[1], label: names[i] })), edges: E }, { width: 490, height: 300, r: 17 });
        g.onClick(id => {
          if (edit.checked) {
            if (pick === null) { pick = id; draw(); return; }
            if (pick !== id) { const k = E.findIndex(([a, b]) => (a === pick && b === id) || (a === id && b === pick)); if (k >= 0) E.splice(k, 1); else E.push([pick, id]); }
            pick = null; inst = 0; build(); return;
          }
          cur = id; inst = 0; draw();
        });
        draw();
      }
      function draw() {
        const C = count(), row = C[cur].map(x => x.length), list = C[cur][orbit];
        if (inst >= list.length) inst = 0;
        const S = list.length ? new Set(list[inst]) : new Set();
        g.nodeStyle((n, i) => ({ fill: i === cur ? color.token('--mark') : (S.has(i) ? color.token('--node') : null), dim: S.size > 0 && !S.has(i), ring: pick === i }));
        g.edgeStyle(e => (S.has(e.s) && S.has(e.t)) ? { hot: true } : (S.size ? { dim: true } : {}));
        // bar chart of the 15 counts
        const W = 300, H = 300, mx = Math.max(1, ...row);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'orbit counts' });
        row.forEach((c, o) => {
          const y = 8 + o * 19, w = (W - 90) * c / mx;
          const t = el('text', { x: 26, y: y + 11, 'text-anchor': 'end', text: 'O' + o }, svg); t.style.fill = color.token('--muted'); t.style.font = '10px var(--f-mono)';
          const r = el('rect', { x: 32, y, width: Math.max(w, 1), height: 14, rx: 3 }, svg); r.style.fill = o === orbit ? color.token('--mark') : color.token('--node'); r.style.cursor = 'pointer';
          r.addEventListener('click', () => { orbit = o; sel.value = o; inst = 0; draw(); });
          const v = el('text', { x: 38 + w, y: y + 11, text: c }, svg); v.style.fill = color.token('--ink'); v.style.font = '600 10px var(--f-mono)';
        });
        bars.innerHTML = ''; bars.appendChild(svg);
        const K = row[0];
        read.textContent = `node ${names[cur]}: GDV(0–14) = [${row.join(', ')}]\n` +
          `check: d_O2 + d_O3 = ${row[2]} + ${row[3]} = ${row[2] + row[3]} = C(${K},2) = ${K * (K - 1) / 2}\n` +
          `O${orbit} (${ODESC[orbit]}): ${list.length} instance${list.length === 1 ? '' : 's'}` +
          (list.length ? `; showing ${inst + 1}/${list.length}: {${list[inst].map(i => names[i]).join(', ')}}` : '') +
          (list.length > 1 ? `\nall: ${list.map(S => S.filter(i => i !== cur).map(i => names[i]).join('')).join(' ')}` : '') +
          (edit.checked ? `\nedit mode: ${pick === null ? 'click a first node' : 'now click a second node (' + names[pick] + ' selected)'}` : '');
        const M = C.map(r => r.map(x => x.length));
        MLG.matrix(q('#gl-gd-mat'), M, { rows: names, cols: Array.from({ length: 15 }, (_, i) => 'O' + i), heat: true, hot: (i, j) => i === cur && j === orbit });
      }
      sel.addEventListener('change', () => { orbit = +sel.value; inst = 0; draw(); });
      q('#gl-gd-prev').addEventListener('click', () => { const n = count()[cur][orbit].length; if (n) { inst = (inst - 1 + n) % n; draw(); } });
      q('#gl-gd-next').addEventListener('click', () => { const n = count()[cur][orbit].length; if (n) { inst = (inst + 1) % n; draw(); } });
      q('#gl-gd-reset').addEventListener('click', () => { E = BASE.map(e => e.slice()); pick = null; inst = 0; build(); });
      edit.addEventListener('change', () => { pick = null; draw(); });
      build();
    })();
  },
  quiz: [
    { q: "With $P=\\begin{pmatrix}0&0&1\\\\0&1&0\\\\1&0&0\\end{pmatrix}$, what is the first row of $PA$?", a: ["the first row of $A$","the third row of $A$","the third column of $A$","the first column of $A$"], correct: 1, why: "Row 1 of $P$ has its 1 in column 3, so it picks row 3 of $A$. Left-multiplying by $P$ permutes rows; right-multiplying by $P^\\top$ permutes columns." },
    { q: "Two graphs have the same number of nodes, the same number of edges and the same sorted degree sequence. Are they isomorphic?", a: ["Yes, always","Only if both are connected","Only if their adjacency matrices are equal","Not necessarily: equal invariants can rule isomorphism out but never prove it"], correct: 3, why: "Example: a 6-cycle and two disjoint triangles both have 6 nodes, 6 edges and all degrees 2. One is connected, the other is not. Isomorphism needs an actual $P$ with $A_H=PA_GP^\\top$." },
    { q: "Which function of $A$ is permutation <em>invariant</em>?", a: ["$A\\mathbb{1}$ (degree vector)","The first row of $A$","The number of triangles, $\\tfrac16\\operatorname{tr}(A^3)$","$A$ itself"], correct: 2, why: "$\\operatorname{tr}(PA^3P^\\top)=\\operatorname{tr}(A^3P^\\top P)=\\operatorname{tr}(A^3)$. The degree vector is equivariant (it gets reordered), the first row depends on which node is called 1, and $A$ itself changes to $PAP^\\top$." },
    { q: "How many orbits does the 4-cycle $G_5$ have, and why?", a: ["1: rotations map any node to any other","4, one per node","2, opposite corners pair up","0"], correct: 0, why: "The rotations of the square are automorphisms, so every node can be sent to every other one. All four nodes share orbit $O_8$." },
    { q: "A node has degree 6 and lies in 4 triangles. What is $d_{O_2}$?", a: ["2","11","15","4"], correct: 1, why: "$d_{O_2}+d_{O_3}=\\binom{K}{2}=\\binom62=15$, and $d_{O_3}=4$, so $d_{O_2}=11$." },
    { q: "Why must graphlets be <em>induced</em> subgraphs?", a: ["To make counting faster","Because orbits only exist for induced subgraphs","To include disconnected patterns","So that every set of nodes is counted as exactly one shape: three mutually adjacent nodes are a triangle, never also an open path"], correct: 3, why: "With non-induced subgraphs a triangle would also contain three 2-paths, and counts of different shapes would overlap. Induced subgraphs give each node subset one well-defined graphlet type." },
    { q: "In the notes' 7-node example, which statement about node $u$ is wrong?", a: ["$d_{O_0}(u)=5$","$d_{O_8}(u)=1$ because of the cycle u–5–4–3","$d_{O_6}(u)=7$, the number of 3-stars centred at $u$","$d_{O_{11}}(u)=3$"], correct: 2, why: "Stars <em>centred</em> at $u$ are orbit $O_7$ (centre), and there are 7 of them. $O_6$ is the leaf position and $d_{O_6}(u)=0$." }
  ]
});
