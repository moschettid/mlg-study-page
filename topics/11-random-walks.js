/* Node embeddings II: random-walk embeddings (DeepWalk, word2vec / skip-gram, negative sampling,
   node2vec, LINE, NetMF). Lectures 8–9. */
MLG.page({
  id: 'random-walks',
  order: 11,
  part: 'Node embeddings',
  title: 'Random-walk embeddings: DeepWalk and node2vec',
  short: 'Random-walk embeddings',
  lectures: 'L8–L9',
  prereqs: ['embed-factor'],
  blurb: 'Treat random walks as sentences and nodes as words, then borrow word2vec to learn the vectors. You will see where the training pairs come from, why the softmax is too expensive, how negative sampling fixes it, and how node2vec’s p and q decide between communities and structural roles.',
  html: String.raw`
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">Two nodes are similar if they often appear <strong>close together on short random walks</strong>. So write many walks, treat them as sentences, and let word2vec learn one vector per node. Real pairs get a high dot product and random pairs a low one.</p></div>

<h2>Walks are sentences</h2>
<p class="prio core"><b>Core</b> The introduction to everything else (L8, L9).</p>
<p>Think of a drunk walker who starts at $u$ and takes every turn at random. After a few steps they are probably still in the same part of the graph. <strong>Two nodes are similar if their walkers wander around the same places.</strong></p>
<p>On the <a href="#embed-factor">previous page</a> the similarity $S$ was a fixed matrix ($A$, $P^K$, Katz…). Here it is a <em>probability</em>, $P^T_R(v\mid u)$: how likely a random walk $R$ of length $T$ from $u$ is to visit $v$. We want the dot product $\mathbf{z}_u^\top\mathbf{z}_v$ to be large when this probability is large. (A dot product is large when two vectors point in the same direction, and even larger when they are long.)</p>
<p>Nobody computes the matrix of these probabilities. We <strong>sample</strong> walks and learn from the samples: what happens often in the walks is what is probable.</p>
<p>A walk is a sequence of node IDs. On the graph of the figure, some walks from $u$ are $(u,1,3,5)$, $(u,2,6,1)$, $(u,2,u,1)$ and $(u,1,3,4)$. Now change the words: <strong>each walk is a sentence, each node is a word</strong>, and the set of nodes $V$ is the vocabulary. The graph has become a text, in a language spoken by walks instead of people. So we can use the tools made for language.</p>
<p>A language model learns from words that appear near each other. To define “near”, take one position of the walk at a time and call its node the <em>centre</em>. Its <em>context</em> is made of the $K$ nodes before it and the $K$ nodes after it. So there are at most $2K$ context nodes (fewer near the ends of the walk), and the centre is not one of them. Then move the centre one step forward and repeat. This is called a sliding <strong>window</strong> “of size $K$”, but be careful with the name: $K$ counts the nodes on <em>each side</em>, not the whole window. Each (centre, context) combination is one training pair.</p>
<div class="fig wide" id="rw-a"><div class="figtitle">From random walks to training pairs</div>
  <div class="controls">
    <label>walk length ℓ <input type="range" id="rw-a-len" min="2" max="8" step="1" value="4"><output id="rw-a-leno">4</output></label>
    <label>window K <input type="range" id="rw-a-win" min="1" max="3" step="1" value="2"><output id="rw-a-wino">2</output></label>
    <button class="btn" id="rw-a-walk" type="button">Walk (animated)</button>
    <button class="btn ghost" id="rw-a-many" type="button">+50 walks</button>
    <button class="btn ghost" id="rw-a-reset" type="button">Reset counts</button>
  </div>
  <div class="row">
    <div class="stage" id="rw-a-g"></div>
    <div style="display:flex;flex-direction:column;gap:10px;flex:1;min-width:260px">
      <div id="rw-a-sent" style="min-height:34px"></div>
      <div id="rw-a-pairs" class="mono" style="min-height:48px;line-height:1.9"></div>
      <div class="stage" id="rw-a-bars"></div>
    </div>
  </div>
  <div class="readout" id="rw-a-read"></div>
  <p class="cap">Press <b>Walk</b>: the walk grows one step at a time, then the window slides along it. The blue token is the centre, peach tokens are its context, and each pair is written below. The bar chart counts, over all walks so far, which nodes appeared in the context of the start node: an estimate of P(v | start). Click a node to start walks there instead. Add 50 walks a few times and watch the estimate settle.</p>
</div>
<details class="think"><summary><span>With window $K=2$, how many training pairs does the walk (u, 1, 3, 5) produce?</span></summary><div><p>The two end nodes have two context nodes each, the two middle nodes have three. $2+3+3+2 = 10$ pairs: (u,1), (u,3), (1,u), (1,3), (1,5), (3,u), (3,1), (3,5), (5,1), (5,3). Check it with the figure.</p></div></details>
<p>Notice the pair (u,3): the two nodes are not linked, but they are close on a walk. So walks see beyond direct edges, without computing any power of a matrix.</p>
<p>Walks can be uniform, biased (node2vec) or with restart (sometimes the walker jumps back to the start). This mixes local and global information. <span class="hl">Change the walk strategy and you change the sentences</span>, and so what “context” means.</p>

<h2>The objective, and its two design choices</h2>
<p class="prio core"><b>Core</b> DeepWalk and node2vec are organised around two choices: how to get $N_R(u)$, and how to avoid the softmax sum (L9).</p>
<p><strong>The game.</strong> Look only at the vector of $u$, and guess which nodes appear near $u$ on the walks. If the vectors are good, the guesses are good. So we look for the vectors that make the best guesses.</p>
<p>Call $N_R(u)$ the nodes that appeared near $u$ <strong>in the walks</strong>, that is, inside its window. This is its <em>observed neighbourhood</em>. It comes only from the walks, before any vector exists, and it can contain nodes that are not linked to $u$. It is the answer key: it stays fixed, and the vectors must learn to match it. The method is a function $f$ that gives each node its vector, $f(u)=\mathbf{z}_u\in\mathbb{R}^d$. We choose the vectors that give the highest probability to what we observed. This is called <em>maximum likelihood</em>:</p>
<div class="formula">$$\max_f \sum_{u\in V}\log p\big(N_R(u)\mid f(u)\big)$$</div>
<p>In words: for every node $u$, take the probability that the model gives to the real neighbourhood of $u$, and make it as large as possible. The logarithm does not change which vectors are best. It turns products into sums, which are easier to handle. A log-probability is at most 0, and 0 would be a perfect guess.</p>
<p>But how do two vectors become a probability? We need two assumptions, the same that word2vec makes for words.</p>
<h3>Assumption 1: guess the neighbours one at a time</h3>
<p>The probability of a whole <em>set</em> of nodes is hard to describe. So assume <strong>conditional independence</strong>: once you know $f(u)$, each context node is guessed separately, and the probabilities multiply.</p>
<div class="formula">$$p(N_R(u)\mid f(u))=\prod_{v\in N_R(u)}p(v\mid f(u))$$</div>
<p>For example, if the model gives probability $0.5$ to node 1 and $0.2$ to node 3, the set $\lbrace1,3\rbrace$ gets $0.5\times0.2=0.1$. It is a simplification: in a real graph, seeing node 1 makes its neighbours more likely.</p>
<h3>Assumption 2: a softmax turns scores into probabilities</h3>
<p>The score of a candidate $v$ is its dot product with $u$. A score can be any number, also negative, so it is not a probability. The <strong>softmax</strong> fixes this in two moves: the exponential makes every score positive, and dividing by the total makes them sum to 1.</p>
<div class="formula">$$p(v\mid f(u))=\frac{\exp(\mathbf{z}_v^\top\mathbf{z}_u)}{SM_u},\qquad SM_u=\sum_{w\in V}\exp(\mathbf{z}_w^\top\mathbf{z}_u)$$</div>
<p>$SM_u$ is just that total: the sum over all the candidates $w$. A graph with only three candidates:</p>
<div class="tbl"><table>
<tr><th>Candidate</th><th>Score $\mathbf{z}_v^\top\mathbf{z}_u$</th><th>$\exp(\text{score})$</th><th>Probability</th></tr>
<tr><td>$a$</td><td>2</td><td>7.39</td><td>7.39 / 11.11 = 0.67</td></tr>
<tr><td>$b$</td><td>1</td><td>2.72</td><td>2.72 / 11.11 = 0.24</td></tr>
<tr><td>$c$</td><td>0</td><td>1.00</td><td>1.00 / 11.11 = 0.09</td></tr>
<tr><td></td><td></td><td>$SM_u=11.11$</td><td>1</td></tr>
</table></div>
<p>The candidates <strong>compete</strong>. If the scores were 12, 11 and 10, the probabilities would be exactly the same. So making <em>all</em> the scores large is useless: the real neighbours must score higher than the <em>others</em>.</p>
<h3>Put together: one reward, one brake</h3>
<div class="formula">$$\max_f\ \sum_{u\in V}\Big(\underbrace{\sum_{v\in N_R(u)}\mathbf{z}_v^\top\mathbf{z}_u}_{\text{reward}}\;\underbrace{-\,|N_R(u)|\log SM_u}_{\text{brake}}\Big)$$</div>
<ul>
<li><strong>Reward.</strong> It grows when $u$ has large dot products with its real context nodes. It pulls them together.</li>
<li><strong>Brake.</strong> $SM_u$ contains the scores of <em>all</em> nodes, so it grows when $u$ is close to everybody. With the minus sign, this costs. Without the brake, the best answer would be to make every dot product huge, and the vectors would say nothing.</li>
</ul>
<details class="think"><summary><span>The passages, and the link with cross-entropy</span></summary><div>
<p>The logarithm of the product is a sum over the context nodes. For each one, $\log\dfrac{\exp(\mathbf{z}_v^\top\mathbf{z}_u)}{SM_u}=\mathbf{z}_v^\top\mathbf{z}_u-\log SM_u$. Each context node brings its own copy of $\log SM_u$, hence the factor $|N_R(u)|$. The notes write just $-\log SM_u$.</p>
<p>You can also see each pair as a small classification problem with $|V|$ classes: “which node is the context?”. Maximising the log-likelihood is the same as minimising the cross-entropy loss of this problem (see the <a href="#ml-toolbox">ML toolbox</a>).</p>
</div></details>
<h3>Two questions stay open</h3>
<p>The formula does not say how to build $N_R(u)$. And its brake is very expensive: $SM_u$ runs over <em>all</em> nodes. It costs <span class="hl">$O(|V|)$ for every centre node</span>, so $O(|V|^2)$ for all of them. With a million nodes, that is $10^{12}$ terms for one pass over the graph. Each method is an answer to these two questions:</p>
<div class="tbl"><table>
<tr><th>Question</th><th>DeepWalk</th><th>node2vec</th></tr>
<tr><td>How do I choose the neighbourhood $N_R(u)$?</td><td>uniform walks</td><td>biased walks</td></tr>
<tr><td>How do I avoid the sum $SM_u$?</td><td>hierarchical softmax</td><td>negative sampling</td></tr>
</table></div>
<p>The two choices are independent, so you can also mix them. For example, you can feed node2vec walks to plain skip-gram.</p>

<h2>word2vec: train on an excuse, keep the table</h2>
<p class="prio core"><b>Core</b> CBOW vs skip-gram and “the embedding is the first weight matrix” are core. Hierarchical softmax is “know the idea” (L9).</p>
<div class="box"><div class="lbl">word2vec in three lines</div><ol>
<li><strong>Start:</strong> a long text, with no labels. Give every word a random short vector.</li>
<li><strong>Play a guessing game:</strong> hide some words of a window and guess them from the others. After each guess, correct the vectors a little.</li>
<li><strong>Keep the vectors:</strong> after training, throw the guesses away. The vectors are the result.</li>
</ol><p>So nobody has to label anything: the text itself says which guess was right. Graph methods do the same with walks instead of text.</p></div>
<p><strong>Why should this capture meaning?</strong> “Eagle” and “squirrel” often appear in the same texts, because one hunts the other, so their vectors end up close. Closeness in meaning is measured by how often things occur together.</p>
<p>Even differences between vectors carry meaning. Take the vector of “king”, remove “man” and add “woman”: you land near “queen”.</p>
<div class="formula">$$h(\text{king})-h(\text{man})+h(\text{woman})\approx h(\text{queen})$$</div>
<p>Here $h(w)$ is the vector of word $w$.</p>
<details class="think"><summary><span>The toy vectors in the notes, and a wrong distance</span></summary><div>
<p>$h(\text{king})=[-2.1, 4.1, 0.6]$, $h(\text{queen})=[-1.9, 2.6, 1.5]$, $h(\text{man})=[3,-1.1,1.2]$, $h(\text{woman})=[2.8,-2.6,-1.1]$. King is much closer to queen than to woman: the distances are $1.76$ and $8.47$.</p>
<p><strong>Slip.</strong> The notes give $\lVert h(\text{king})-h(\text{queen})\rVert = 4.37$. With these vectors it is $\sqrt{0.2^2+1.5^2+0.9^2}=\sqrt{3.10}\approx 1.76$. The $8.47$ is correct, and so is the point of the example.</p>
<p>The vectors are made up: king − man + woman $=[-2.3, 2.6, -1.7]$ is at distance $3.22$ from queen and $2.75$ from king. Analogy tests always exclude the three query words, and then queen is the answer.</p>
</div></details>
<h3>Two guessing games: CBOW and skip-gram</h3>
<p>Take the sentence “He pointed his finger in friendly jest and”, with window 2 and “finger” in the middle:</p>
<div class="tbl"><table>
<tr><th></th><th>You see (input)</th><th>You guess (target)</th></tr>
<tr><td><strong>CBOW</strong> (continuous bag of words)</td><td>pointed, his, in, friendly</td><td>finger</td></tr>
<tr><td><strong>Skip-gram</strong></td><td>finger</td><td>pointed, his, in, friendly</td></tr>
</table></div>
<ul>
<li><strong>CBOW</strong> guesses the middle word from its context. It sums the vectors of the surrounding words, for example 4 on each side, and makes one guess. A sum has no order: this is the “bag”.</li>
<li><strong>Skip-gram</strong> does the opposite: it guesses the context from the middle word. <strong>This is the one used for graphs.</strong> The order in the window does not matter here either: it guesses which words belong to a <em>set</em>, not a sequence.</li>
</ul>
<p>Skip-gram makes a separate guess for each context word, so each guess is one training pair. The first pairs of the sentence:</p>
<div class="tbl"><table>
<tr><th>Target</th><th>Training pairs</th></tr>
<tr><td>He</td><td>(He, pointed), (He, his)</td></tr>
<tr><td>pointed</td><td>(pointed, He), (pointed, his), (pointed, finger)</td></tr>
<tr><td>his</td><td>(his, He), (his, pointed), (his, finger), (his, in)</td></tr>
<tr><td>finger</td><td>(finger, pointed), (finger, his), (finger, in), (finger, friendly)</td></tr>
</table></div>
<p>For the window the notes say “larger is better”: more pairs, more context.</p>
<details class="think"><summary><span>The skip-gram objective written for words</span></summary><div>
<p>Over a text of $N$ words $w_1,\dots,w_N$ with vocabulary $W$, skip-gram maximises the average log-probability of the context words:</p>
<div class="formula">$$\frac1N\sum_{m=1}^N\ \sum_{\substack{-K\le j\le K\\ j\neq 0}}\ln p(w_{m+j}\mid w_m),\qquad p(w_c\mid w_t)=\frac{\exp\big(h(w_c)^\top h(w_t)\big)}{\sum_{i=1}^{|W|}\exp\big(h(w_i)^\top h(w_t)\big)}$$</div>
<p>Position $m$ moves along the text, $j$ moves inside the window, and the fraction is the softmax. Replace “word” by “node” and “sentence” by “walk”, and this is the objective of the previous section.</p>
</div></details>
<h3>Where the vectors come from: a lookup table</h3>
<p>Skip-gram is a very small neural network, with one hidden layer. Follow one word through it:</p>
<ol>
<li><strong>Input.</strong> The word is a <em>one-hot</em> vector: all zeros, with a single 1 at the position of the word.</li>
<li><strong>First matrix, $W_{\text{EMBED}}$.</strong> It has one row per word. Multiplying it by a one-hot vector just picks one row. That row is the vector of the word.</li>
<li><strong>Second matrix, $W_{\text{OUT}}$.</strong> It compares that row with every word of the vocabulary and gives one score each. The softmax turns the scores into probabilities.</li>
</ol>
<p>For example, with 3 words and $d=2$, the second word picks the second row:</p>
<div class="formula">$$[\,0\;\;1\;\;0\,]\begin{bmatrix}0.2&amp;0.9\\ \mathbf{0.7}&amp;\mathbf{0.1}\\ 0.4&amp;0.5\end{bmatrix}=[\,0.7\;\;0.1\,]$$</div>
<div class="fig static"><div class="figtitle">Skip-gram as a network with one hidden layer</div>
  <div class="stage"><svg viewBox="0 0 520 262" width="520" role="img" aria-label="skip-gram network: one-hot input, hidden embedding layer, softmax output">
    <g id="rw-net"></g>
  </svg></div>
  <p class="cap">Input: the one-hot vector x of the centre word (here word 4). (A) The projection layer has weights W_EMBED (|W| × d). Multiplying by a one-hot vector just selects one row, so it is a lookup table, and that row is the embedding h(w_t) = W_EMBEDᵀx. (B) A fully connected layer W_OUT (d × |W|) gives one score per word, and the softmax turns the scores into p(w_i | w_t). The output is compared with the one-hot vectors of the true context words by cross-entropy.</p>
</div>
<p>The guessing task is only an excuse. We never use the guesses. What you keep is the <span class="hl">first weight matrix, used as a lookup table</span>: row $t$ is the vector of word $t$.</p>
<p><strong>Why are the rows good vectors?</strong> Everything the network knows about a word must pass through its row. If two words have the same neighbours, the network must make the same guesses for both. The easiest way is to give them similar rows.</p>
<p>So each word (or node) really has <strong>two vectors</strong>: a row of $W_{\text{EMBED}}$, for when it is the centre, and a column of $W_{\text{OUT}}$, for when it is the context. The formulas in the notes use one $\mathbf{z}$ for both, to keep things light. Implementations keep them separate and return $W_{\text{EMBED}}$.</p>
<p>A table has no row for a word it never saw. The same holds for nodes: a new node has no vector until you train again. The method is <strong>transductive</strong>.</p>
<h3>Hierarchical softmax: twenty questions</h3>
<p>This is the first way to avoid the long sum, that is, the denominator $SM_u$ of the softmax, which runs over all the nodes. In the game “twenty questions” you do not check every object in the world. Each yes/no answer removes a large part of the possibilities. Hierarchical softmax does the same with words.</p>
<p>Put the $|W|$ words at the leaves of a binary tree. To find the probability of a word, walk down from the root to its leaf. At each node of the tree there is a decision, left or right, and the model gives a probability to it. The probability of the word is the <strong>product of the decisions</strong> on its path. With three decisions of probability $0.9$, $0.8$ and $0.7$, the word gets $0.9\times0.8\times0.7=0.504$.</p>
<p><strong>What you gain.</strong> A balanced tree with a million leaves has only about 20 levels. So one probability costs $O(\log|W|)$ instead of $O(|W|)$: about 20 decisions instead of a million scores. The probabilities of all the words still sum to 1, because at each node left and right sum to 1.</p>
<details class="think"><summary><span>How a decision is computed, and which tree</span></summary><div><p>Each node inside the tree has its own learned vector. The probability of a decision is the sigmoid of the dot product between that vector and the vector of the centre word. The sigmoid turns any number into a value between 0 and 1. word2vec uses a Huffman tree, where frequent words sit near the root, so the most common words need the fewest decisions.</p></div></details>

<h2>DeepWalk: uniform walks + skip-gram</h2>
<p class="prio core"><b>Core</b> Walks, sentences, skip-gram, and the two hyperparameters: walk length and walks per node (L9).</p>
<p>DeepWalk (Perozzi, Al-Rfou, Skiena, 2014) is recycling. Random walks existed and skip-gram existed. The only new work is writing the sentences.</p>
<div class="box"><div class="lbl">DeepWalk in three lines</div><ol>
<li><strong>Start (walks):</strong> only the graph is needed. From every node $v$, generate a set $\mathcal{Y}_v$ of random walks of length $t$. Each step picks a neighbour uniformly at random.</li>
<li><strong>Rename (sentences):</strong> treat every walk as a sentence and every node as a word.</li>
<li><strong>Train (skip-gram):</strong> run skip-gram with window $K$ and hierarchical softmax on all the walks. The rows of $W_{\text{EMBED}}$ are the node embeddings.</li>
</ol><p>So the graph is used only to write the text. After that, the training never looks at the edges again.</p></div>
<p><strong>The two hyperparameters</strong> (numbers that you choose, not learned) decide how much text you write:</p>
<ul>
<li><strong>Walks per node.</strong> A walk is random, so one walk from $u$ may be a strange one. With many walks, the pairs seen often are the ones that are really probable. More walks give a more reliable picture of each node, and cost more time.</li>
<li><strong>Walk length $t$.</strong> A longer walk gives more pairs and reaches further from its start. But two nodes become a pair only if they are inside the same window. So the <em>window</em> $K$, not the length, limits how far apart a pair can be.</li>
</ul>
<p>For example, take a graph with 34 nodes, 10 walks per node, length 40 and window 5. This gives 340 sentences. Each has 370 training pairs, so there are $340\times370=125\,800$ pairs in total.</p>
<p><strong>What does it capture?</strong> A group with many edges inside and few edges out is a <em>trap</em>: a walker who enters it takes a long time to find an exit. So the nodes of the group appear together again and again, and get close vectors. DeepWalk embeddings reflect <strong>communities</strong>, that is, homophily (linked nodes are alike). But the steps are free, so nothing guarantees that the immediate neighbourhood of a node is preserved.</p>
<p><strong>What do you do with the vectors?</strong> They are ordinary feature vectors. You can plot them in 2D, cluster them, give them to a classifier of nodes, or join the vectors of two nodes to predict a link. DeepWalk and node2vec are used in practice much more than the factorization methods of the previous page.</p>
<details class="think"><summary><span>A complete DeepWalk in Python</span></summary><div>
<p>Generate the walks yourself and hand them to an off-the-shelf word2vec. The numbers are those of the example above:</p>
<pre><code>import random, networkx as nx
from gensim.models import Word2Vec

G = nx.karate_club_graph()
def walk(G, start, length):
    w = [start]
    while len(w) &lt; length:
        w.append(random.choice(list(G.neighbors(w[-1]))))
    return [str(x) for x in w]                     # word2vec wants string tokens

walks = [walk(G, v, 40) for _ in range(10) for v in G.nodes()]   # 10 walks per node
model = Word2Vec(walks, vector_size=64, window=5, min_count=0,
                 sg=1, hs=1, negative=0)           # skip-gram + hierarchical softmax
z0 = model.wv['0']                                 # embedding of node 0</code></pre>
</div></details>

<h2>Negative sampling: pull real pairs, push random ones</h2>
<p class="prio core"><b>Core</b> It returns for GNNs and knowledge graphs (L9).</p>
<p><strong>The problem again.</strong> The softmax asks: “which of the $|V|$ nodes is the context of $u$?”. To answer, it must score all of them.</p>
<p><strong>The trick is to ask an easier question.</strong> Show the model one pair and ask: <span class="hl">“is this a real pair from a walk, or a random pair I made up?”</span>. A yes/no question needs only the score of that pair, so the long sum disappears. This is the second way to avoid it, used by node2vec and by most word2vec runs.</p>
<div class="box"><div class="lbl">Negative sampling in three lines</div><ol>
<li><strong>Take a real pair</strong> $(u,v)$ from the walks. This is the <em>positive</em> example.</li>
<li><strong>Make up a few false ones:</strong> keep $u$ and draw $b$ random nodes $n_1,\dots,n_b$. These are the <em>negative samples</em>.</li>
<li><strong>Move the vectors a little:</strong> pull $u$ and $v$ together, push $u$ and each $n_j$ apart. Repeat for all the pairs.</li>
</ol><p>So the softmax compares $v$ with everybody, while negative sampling compares it with a handful of random nodes.</p></div>
<h3>From a score to a yes/no answer</h3>
<p>The score of a pair is the dot product $s=\mathbf{z}_u^\top\mathbf{z}_v$. The <strong>sigmoid</strong> $\sigma(s)=1/(1+e^{-s})$ turns it into the probability of “yes, a real pair”. A very negative score gives almost 0, a score of 0 gives $0.5$ (no idea), and a large score gives almost 1. The probability of “no” is $1-\sigma(s)$, and this is the same number as $\sigma(-s)$. That is where the minus sign in the formula comes from.</p>
<p>The penalty for each answer is $-\log$ of the probability given to the <em>correct</em> answer:</p>
<div class="tbl"><table>
<tr><th>Score $s$</th><th>$\sigma(s)$, “real”</th><th>Penalty if the pair is real</th><th>Penalty if it is made up</th></tr>
<tr><td>2</td><td>0.88</td><td>0.13 (right)</td><td>2.13 (wrong)</td></tr>
<tr><td>0</td><td>0.50</td><td>0.69</td><td>0.69</td></tr>
<tr><td>−2</td><td>0.12</td><td>2.13 (wrong)</td><td>0.13 (right)</td></tr>
</table></div>
<p>So a real pair wants a high score, and a made-up pair wants a low one. Add the penalties of all the pairs, and make the total small:</p>
<div class="formula">$$\min_f\ -\sum_{(u,v)\in\mathcal{D}}\Big[\underbrace{\log\sigma(\mathbf{z}_v^\top\mathbf{z}_u)}_{\text{pull}}+\underbrace{\sum_{j=1}^{b}\log\sigma(-\mathbf{z}_{n_j}^\top\mathbf{z}_u)}_{\text{push}}\Big]$$</div>
<ul>
<li>$\mathcal{D}=\lbrace (u,v): v\in N_R(u)\rbrace$ is the set of real pairs, and $n_1,\dots,n_b$ are the random nodes drawn for that pair.</li>
<li><strong>Pull</strong>: this term is close to $0$, its best value, only when the dot product of the real pair is large.</li>
<li><strong>Push</strong>: this term is close to $0$ only when the dot product with the random node is very negative.</li>
</ul>
<p><strong>Why do we need both forces?</strong> With only the pull, there is a lazy solution: all the vectors point the same way, every real pair gets a high score, and the vectors say nothing. The push is the brake, the job that $SM_u$ did in the softmax. Try $b=0$ in the figure.</p>
<div class="fig wide" id="rw-c"><div class="figtitle">Skip-gram with negative sampling, trained live</div>
  <div class="controls">
    <button class="btn" id="rw-c-play" type="button">Play</button>
    <button class="btn ghost" id="rw-c-reset" type="button">Reset</button>
    <label>negatives per pair b <input type="range" id="rw-c-k" min="0" max="6" step="1" value="3"><output id="rw-c-ko">3</output></label>
    <label>learning rate <input type="range" id="rw-c-lr" min="0.01" max="0.2" step="0.01" value="0.05"><output id="rw-c-lro">0.05</output></label>
  </div>
  <div class="row"><div class="stage" id="rw-c-g"></div><div class="stage" id="rw-c-sc"></div><div class="stage" id="rw-c-loss"></div></div>
  <div class="readout" id="rw-c-read"></div>
  <p class="cap">A 20-node graph with two communities. Ten uniform walks of length 10 per node, window 2, give the training pairs (DeepWalk-style walks). Each frame runs 300 SGD updates on random pairs; the scatter shows the 2-D centre vectors coloured by community. With b ≥ 1 the communities pull apart into two directions. Set b = 0 and press Reset: only the attractive term is left, the loss goes to zero, and every vector points the same way (the same collapse as Graph Factorization on edges only). Hover a node to find it.</p>
</div>
<p><strong>How the vectors are corrected.</strong> The loss is minimised with SGD (stochastic gradient descent): look at a few pairs, move their vectors a little, and go on. The size of a move depends on how wrong the answer was. A real pair with score 2 is moved with strength $1-0.88=0.12$. A real pair with score $-2$ is moved with strength $1-0.12=0.88$. What is already right is almost left alone.</p>
<p><strong>What you gain.</strong> The cost per pair drops from $O(|V|)$ to $O(b)$, with $b$ around 5. (The notes call the number of negatives $K$; we write $b$, because $K$ is the window.)</p>
<details class="think"><summary><span>If you know logistic regression: this is it</span></summary><div><p>Real pairs have label 1, random pairs have label 0, the score is $s=\mathbf{z}_u^\top\mathbf{z}_v$, and the prediction is $\sigma(s)$. The binary cross-entropy is $-\log\sigma(s)$ for a positive and $-\log(1-\sigma(s))=-\log\sigma(-s)$ for a negative. Add them up and you get exactly the loss above. Term B of GraRep on the previous page is the same idea in expectation.</p></div></details>
<h3>Which negatives?</h3>
<p><strong>How they are drawn.</strong> A node with more links should appear as a negative more often, but not too much more. The usual choice is a probability proportional to $\deg(v)^{3/4}$, the graph version of word2vec's word-frequency rule. The power $3/4$ softens the differences: a node with degree 16 is drawn $16^{3/4}=8$ times as often as a node with degree 1, not 16 times.</p>
<p><strong>Theory vs practice.</strong> A negative should be a node that is <em>not</em> near $u$. In theory you should check <em>all</em> the walks from $u$, so $n_j\notin N_R(u)$. In practice you only check the <em>current</em> walk, which is much cheaper. For example, in the first figure of this page, while you process the walk $(u,1,3,5)$ you may draw node 2 as a negative for $u$. But 2 is a neighbour of $u$, and another walk will use $(u,2)$ as a real pair. So a “negative” may be false. The notes warn too that the constraint sometimes does not hold.</p>
<p><strong>Hard negatives.</strong> A random node far from $u$ is an easy “no”, and teaches little. A hard negative is one that looks almost like a real pair. It gives a more robust model. But the measured score usually goes down, because the task is harder.</p>

<h2>node2vec: choose how the walk explores</h2>
<p class="prio core"><b>Core</b> Know the counterintuitive link: DFS ↔ communities, BFS ↔ structural roles (L9).</p>
<div class="box"><div class="lbl">node2vec in three lines</div><ol>
<li><strong>Start:</strong> only the graph is needed, plus two numbers, $p$ and $q$, that you choose.</li>
<li><strong>Walk with a preference:</strong> $p$ decides how easily the walk goes back, $q$ decides how easily it goes far away.</li>
<li><strong>Train (skip-gram):</strong> use the walks as sentences, as in DeepWalk, but with negative sampling.</li>
</ol><p>So DeepWalk has one fixed idea of “neighbourhood”, while in node2vec (Grover and Leskovec, 2016) you choose it.</p></div>
<h3>Two ways to explore: BFS and DFS</h3>
<p>Why prefer some steps to others? Because there are two extreme ways to explore a graph, and they see different things. Suppose you may visit only $k=3$ nodes around $u$. The graph is the one of the figure below: two clusters joined through node 5.</p>
<div class="tbl"><table>
<tr><th></th><th>Breadth-first (BFS)</th><th>Depth-first (DFS)</th></tr>
<tr><td>Sample</td><td>$N_{BFS}(u)=\lbrace 1,2,3\rbrace$</td><td>$N_{DFS}(u)=\lbrace 4,5,6\rbrace$</td></tr>
<tr><td>How it moves</td><td>like an onion, layer by layer: immediate neighbours first</td><td>leaves home and moves further away at every step</td></tr>
<tr><td>What it sees</td><td>a small part of the graph, precisely</td><td>a larger part of the graph, a macro view</td></tr>
<tr><td>What it captures</td><td><strong>structural roles</strong></td><td><strong>communities</strong></td></tr>
</table></div>
<p>The last row names two different ideas of “similar nodes”:</p>
<ul>
<li><strong>Communities (homophily).</strong> Two nodes are similar if they live in the same dense region. Think of two students of the same class: they know each other's friends.</li>
<li><strong>Structural roles (structural equivalence).</strong> Two nodes are similar if they do the same job in the graph, for example both are hubs or both are bridges. They may be very far apart. Think of two teachers in different schools: they never met, but each one is at the centre of a class.</li>
</ul>
<p><strong>The link between the last two rows sounds backwards</strong>. One would expect the short trips of BFS to find communities. The reason for the opposite:</p>
<ul>
<li>To know where your community <em>ends</em>, you must also see what lies outside it. So you have to travel far: <strong>DFS</strong>.</li>
<li>To know your <em>role</em>, you only need a precise picture of your immediate surroundings: am I in the centre of a star, or between two groups? So you stay close: <strong>BFS</strong>.</li>
</ul>

<h3>A walk that remembers one step</h3>
<p class="prio core"><b>Core</b> What each of the three weights does, and which value pushes which way. The normalising constant $Z$ is a detail (L9).</p>
<p>We want a random walk that can behave more like BFS or more like DFS. A plain walk cannot: it only knows where it is now, so it does not know if a step goes back or goes further. node2vec also remembers the <strong>previous</strong> node. That is all that the grand name “second-order walk” means.</p>
<p>Say the walk just went $t\to v$. (Here $t$ is a node, not the walk length. The notes call it $u$.) Now it must choose the next node $x$ among the neighbours of $v$. Each neighbour gets a weight $\pi_{vx}$, which depends on how far it is from the previous node $t$:</p>
<div class="tbl"><table>
<tr><th>Move to $x$</th><th>Hops from $t$</th><th>Weight $\pi_{vx}$</th></tr>
<tr><td><strong>Go back</strong> to $t$</td><td>$d(t,x)=0$</td><td>$1/p$</td></tr>
<tr><td><strong>Stay around</strong>: $x$ is also a neighbour of $t$</td><td>$d(t,x)=1$</td><td>$1$</td></tr>
<tr><td><strong>Push outwards</strong>, away from $t$</td><td>$d(t,x)=2$</td><td>$1/q$</td></tr>
</table></div>
<p>There is no other case, because $x$ is one step from $v$ and $v$ is one step from $t$.</p>
<p>“Stay around” has weight 1 and is the reference. The other two are compared with it. Going back has weight $1/p$ and going far has weight $1/q$. The parameters are in the <em>denominator</em>, so they work in reverse: <span class="hl">a small $p$ gives a large weight to going back, and a small $q$ gives a large weight to going far</span>. For example, $p=\tfrac14$ gives going back the weight 4, so it is chosen often. $p=4$ gives it the weight $\tfrac14$, so it is chosen rarely.</p>
<p><strong>Example.</strong> In the figure below, the walk went $u\to2$. The neighbours of 2 are $u$ (go back), 1 and 4 (also neighbours of $u$, so stay around) and 5 (outwards). With $p=1$ and $q=\tfrac14$ the weights are $1,1,1,4$. They are not probabilities yet: divide them by their sum, 7. So the walk crosses to 5 with probability $4/7\approx0.57$, against $1/4$ for a uniform walk. The same step with other values:</p>
<div class="tbl"><table>
<tr><th>Parameters</th><th>Back to $u$</th><th>Stay (1 or 4)</th><th>Outwards to 5</th><th>Behaviour</th></tr>
<tr><td>$p=1,\ q=1$</td><td>0.25</td><td>0.50</td><td>0.25</td><td>uniform, as in DeepWalk</td></tr>
<tr><td>$p=1,\ q=\tfrac14$</td><td>0.14</td><td>0.29</td><td><strong>0.57</strong></td><td>goes far: DFS-like</td></tr>
<tr><td>$p=1,\ q=2$</td><td>0.29</td><td>0.57</td><td><strong>0.14</strong></td><td>stays close: BFS-like</td></tr>
<tr><td>$p=\tfrac14,\ q=1$</td><td><strong>0.57</strong></td><td>0.29</td><td>0.14</td><td>often goes back</td></tr>
<tr><td>$p=4,\ q=1$</td><td><strong>0.08</strong></td><td>0.62</td><td>0.31</td><td>rarely goes back</td></tr>
</table></div>
<ul>
<li><strong>Return parameter $p$.</strong> If $p$ is small, going back is the heaviest of the three moves, and the walk stays near its start. If $p$ is large, going back is the lightest, and the walk explores new nodes. (Precisely: small means $p\lt\min(q,1)$, large means $p\gt\max(q,1)$.)</li>
<li><strong>In-out parameter $q$.</strong> With $q\gt1$ the walk prefers nodes close to $t$, so it is <strong>BFS-like</strong>. With $q\lt1$ it prefers to move outwards, so it is <strong>DFS-like</strong>.</li>
<li><strong>$p=q=1$.</strong> All weights are 1, and you have DeepWalk's uniform walk back.</li>
</ul>
<details class="think"><summary><span>The same rule as a formula, with the constant $Z$</span></summary><div>
<p>Call $c_i$ the node at step $i$. A plain walk looks only at the current node: $P(c_i=x\mid c_{i-1}=v)=\pi_{vx}/Z$ if $(v,x)\in E$, else $0$. The second-order walk also looks at the previous one:</p>
<div class="formula">$$P(c_{i+1}=x\mid c_i=v,\,c_{i-1}=t)=\frac{A_{vx}\,\pi_{vx}}{Z}$$</div>
<p>$A_{vx}$ is 0 when $x$ is not a neighbour of $v$, so only neighbours can be chosen. $Z$ is the sum of the weights of all the neighbours of $v$ (7 in the example), so that the probabilities sum to 1.</p>
</div></details>
<div class="fig wide" id="rw-b"><div class="figtitle">node2vec walk explorer</div>
  <div class="controls">
    <label>return p <input type="range" id="rw-b-p" min="-2" max="2" step="0.25" value="0"><output id="rw-b-po">1.00</output></label>
    <label>in-out q <input type="range" id="rw-b-q" min="-2" max="2" step="0.25" value="0"><output id="rw-b-qo">1.00</output></label>
    <button class="btn ghost" id="rw-b-bfs" type="button">BFS-like (p=1, q=4)</button>
    <button class="btn ghost" id="rw-b-dfs" type="button">DFS-like (p=1, q=0.25)</button>
  </div>
  <div class="controls">
    <button class="btn" id="rw-b-step" type="button">Step</button>
    <button class="btn ghost" id="rw-b-restart" type="button">Back to u → 2</button>
    <button class="btn" id="rw-b-sample" type="button">Sample 400 walks from u</button>
  </div>
  <div class="stage" id="rw-b-g"></div>
  <div class="readout" id="rw-b-read"></div>
  <p class="cap">The walk has just moved from the previous node (ringed) to the current node (peach). Its edges are coloured by type: <span style="color:var(--c2);font-weight:700">return 1/p</span>, <span style="color:var(--c3);font-weight:700">stay at distance 1 (weight 1)</span>, <span style="color:var(--c4);font-weight:700">move away 1/q</span>, with the normalised probability on each edge. Click a neighbour of the current node (or press Step) to move. <b>Sample</b> runs 400 walks of length 8 from u: badges show how often each node is visited. BFS-like settings keep the walks in the left cluster; DFS-like settings send them across the bridge.</p>
</div>

<h3>The picture that convinces: Les Misérables</h3>
<p class="prio core"><b>Core</b> The picture convinces more than the words (L9).</p>
<p>The node2vec paper embeds the network of characters who appear together in <em>Les Misérables</em>, and colours the nodes by cluster:</p>
<ul>
<li>$p=1,\ q=0.5$ (DFS-like): the colours form contiguous groups of characters. The embeddings found <strong>communities</strong>.</li>
<li>$p=1,\ q=2$ (BFS-like): the colours are scattered over the graph, but consistent by role. Blue nodes are bridges between groups, yellow nodes sit on the periphery. The embeddings found <strong>structural roles</strong>.</li>
</ul>
<p>The important detail is where the colours come from. They come from <em>k-means</em>, an algorithm that puts nearby vectors in the same group, and it sees the <strong>vectors only</strong>. At that stage nobody looks at the graph any more, and still the groups make sense on it. So the information about the graph really is inside the vectors.</p>
<details class="think"><summary><span>Fraud detection: suspicious accounts play the same role (e.g. many weak links to unrelated groups) in different parts of the graph. Low or high $q$?</span></summary><div><p>High $q$ (BFS-like). You care about the shape of each node's immediate neighbourhood, not about the region it lives in. Low $q$ would place a suspicious account next to its innocent neighbours. In practice you treat $p$ and $q$ as hyperparameters: try several values, and keep the ones that work best on data not used for training (a validation set). The paper searches $p,q\in\lbrace 0.25,0.5,1,2,4\rbrace$.</p></div></details>
<details class="think"><summary><span>node2vec in PyTorch Geometric</span></summary><div>
<p>It needs <code>torch-cluster</code> or <code>pyg-lib</code> for the biased walks:</p>
<pre><code>import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import Node2Vec

data = Planetoid('data', 'Cora')[0]
model = Node2Vec(data.edge_index, embedding_dim=128, walk_length=20, context_size=10,
                 walks_per_node=10, num_negative_samples=1, p=1.0, q=0.5, sparse=True)
loader = model.loader(batch_size=128, shuffle=True)
opt = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
for epoch in range(50):
    for pos_rw, neg_rw in loader:                  # positive walks and random "negative walks"
        opt.zero_grad(); loss = model.loss(pos_rw, neg_rw); loss.backward(); opt.step()

z = model()                                        # [num_nodes, 128]: the lookup table Z
acc = model.test(z[data.train_mask], data.y[data.train_mask],
                 z[data.test_mask], data.y[data.test_mask])   # logistic regression on Z</code></pre>
</div></details>

<h2>Walks are matrix factorization in disguise</h2>
<p>The previous page factorizes a matrix. This page trains on walks and never writes a matrix down. They look like two families, but they meet here.</p>
<p><strong>Counting walks gives a matrix we know.</strong> Take many long walks, and look at everything that falls in the window of $u$. Which fraction of it is $v$? Write $\#(u,v)$ for the number of pairs $(u,v)$, and $\#(u,\cdot)$ for all the pairs with centre $u$. As the number of walks grows:</p>
<div class="formula">$$\frac{\#(u,v)}{\#(u,\cdot)}\ \longrightarrow\ \frac1K\sum_{r=1}^{K}\big(P^r\big)_{uv},\qquad P=D^{-1}A$$</div>
<p>Why this shape? A node at distance $r$ in the window is a node reached in $r$ steps, and $P^r$ holds exactly those probabilities. The window contains the distances $1,\dots,K$ equally often, so you get their average.</p>
<p>These are GraRep's matrices $P^1,\dots,P^K$. GraRep computes them and keeps them separate. The walks estimate them by sampling, and mix them in one average. So <span class="hl">DeepWalk is a sampled version of a GraRep-like factorization</span>.</p>
<div class="fig wide" id="rw-d"><div class="figtitle">Co-occurrence from walks vs the closed form</div>
  <div class="controls">
    <label>window K <input type="range" id="rw-d-k" min="1" max="5" step="1" value="2"><output id="rw-d-ko">2</output></label>
    <button class="btn" id="rw-d-add" type="button">+300 walks</button>
    <button class="btn ghost" id="rw-d-reset" type="button">Reset</button>
    <label>right panel <select id="rw-d-right"><option value="exp" selected>expected (1/K) Σ Pʳ</option><option value="netmf">NetMF matrix, log max(·, 1), b = 1</option></select></label>
  </div>
  <div class="row"><div><div class="mono" id="rw-d-lt" style="margin-bottom:4px">empirical</div><div class="stage" id="rw-d-emp"></div></div><div><div class="mono" id="rw-d-rt" style="margin-bottom:4px">expected</div><div class="stage" id="rw-d-exp"></div></div></div>
  <div class="readout" id="rw-d-read"></div>
  <p class="cap">The lecture-8 graph again. Left: row-normalised co-occurrence counts from walks of length 30 (row = centre, column = context). Right: the closed-form limit. Add walks and the two matrices become the same. Raise K: each row spreads over more nodes, the same densification you saw for GraRep's Pᴷ. The NetMF panel is the matrix DeepWalk with negative sampling factorizes without ever writing it down.</p>
</div>
<h3>NetMF: write the hidden matrix down</h3>
<div class="box"><div class="lbl">NetMF in three lines</div><ol>
<li><strong>Start:</strong> ask which matrix skip-gram with negative sampling is secretly factorizing, and find its formula.</li>
<li><strong>Build it:</strong> compute that matrix directly from the graph, with no walks.</li>
<li><strong>Factorize:</strong> cut the small values, and compress the matrix into short vectors with an SVD.</li>
</ol><p>So it replaces sampling and SGD with one exact computation. This is often more accurate on small and medium graphs, but the matrix becomes large and dense.</p></div>
<p>The hidden matrix (Qiu et al.) has the same meaning as in GraRep: how often $u$ reaches $v$, compared with how popular $v$ is. One entry is</p>
<div class="formula">$$M_{uv}=\log\Big(\frac{\text{how often } v \text{ is in the window of } u}{\text{popularity of } v}\cdot\frac1b\Big)$$</div>
<p>The first number is the average of powers above. The popularity of $v$ is its share of all the degrees, $d_v/\sum_w d_w$, which is how often a long walk visits $v$. The number of negatives $b$ makes the test stricter: more push, lower values.</p>
<p>For example, if $v$ fills $0.20$ of the window of $u$ and its popularity is $0.05$, the ratio is 4. With $b=1$ the entry is $\log4\approx1.39$. With $b=5$ it is $\log0.8\approx-0.22$, and NetMF cuts it to 0.</p>
<details class="think"><summary><span>The same matrix in compact form</span></summary><div>
<div class="formula">$$\log\Big(\frac{\operatorname{vol}(G)}{b\,K}\Big(\sum_{r=1}^{K}P^r\Big)D^{-1}\Big),\qquad \operatorname{vol}(G)=\sum_u d_u$$</div>
<p>Here $d_u$ is the degree of $u$ and $K$ the window (the paper calls it $T$). Multiplying by $\operatorname{vol}(G)\,D^{-1}$ is the division by popularity. (The formula assumes that negatives are drawn in proportion to the degree, without the power $3/4$.) NetMF computes this matrix, takes $\log\max(\cdot,1)$ entry by entry, so that nothing is negative, and factorizes it with SVD. (An SVD keeps the few directions that explain most of the matrix, as on the previous page.)</p>
</div></details>
<h3>LINE: no walks, only edges</h3>
<div class="box"><div class="lbl">LINE in three lines</div><ol>
<li><strong>Start:</strong> only the list of edges is needed. Edges may have weights.</li>
<li><strong>Learn two vectors per node, separately:</strong> one says “linked nodes are similar” (first-order), the other says “nodes with the same neighbours are similar” (second-order).</li>
<li><strong>Join:</strong> put the two vectors one after the other.</li>
</ol><p>So LINE (Tang et al., 2015) trains only on direct edges, while the walks also make pairs of nodes that are several steps apart.</p></div>
<ul>
<li><strong>First-order proximity.</strong> You and I are friends, so we are similar. The probability of the link is $p_1(u,v)=\sigma(\mathbf{z}_u^\top\mathbf{z}_v)$, and training makes it high on the edges.</li>
<li><strong>Second-order proximity.</strong> We do not know each other, but we have the same twenty friends, so we are similar too. Here the vector of $u$ must guess the neighbours of $u$, with a softmax over all nodes. This is <strong>skip-gram with window $K=1$</strong>. So it is the $K=1$ case of the NetMF formula.</li>
</ul>
<p>Both are trained with negative sampling, plus edge sampling for weighted graphs: heavy edges are drawn more often, instead of making larger steps.</p>
<details class="think"><summary><span>The two LINE objectives as formulas</span></summary><div>
<p><strong>First-order</strong>: the loss is $-\sum_{(u,v)\in E}w_{uv}\log p_1(u,v)$, where $w_{uv}$ is the weight of the edge.</p>
<p><strong>Second-order</strong>: each node also gets a context vector $\mathbf{z}'_v$, and $p_2(v\mid u)=\exp(\mathbf{z}'^\top_v\mathbf{z}_u)/\sum_w\exp(\mathbf{z}'^\top_w\mathbf{z}_u)$ is fitted to the edge weights.</p>
</div></details>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“Two nodes are similar if they meet on short random walks. I treat walks as sentences and nodes as words, and train skip-gram to predict the context of each node. The prediction is an excuse: I keep the first weight matrix as a lookup table, so the method is transductive. There are two design choices. The first is how to avoid the softmax sum over all nodes: DeepWalk uses hierarchical softmax, node2vec uses negative sampling, which pulls real pairs together and pushes random pairs apart. The second is how to walk: DeepWalk walks uniformly, node2vec uses $p$ for going back and $q$ for going outwards. Small $q$ is like DFS and finds communities. Large $q$ is like BFS and finds structural roles.”</p></div>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>DeepWalk: Online Learning of Social Representations</b><span class="who">Perozzi, Al-Rfou, Skiena · KDD 2014</span><p class="note">Uniform walks as sentences, skip-gram with hierarchical softmax. The baseline every later method compares against. A project implements walks plus gensim word2vec (above), then trains a one-vs-rest logistic regression on the embeddings for multi-label node classification on BlogCatalog, Flickr or YouTube, reporting Micro/Macro-F1 as the fraction of labelled nodes varies. Good things to analyse: number of walks, walk length, window size, dimension.</p></div>
<div class="paper"><b>LINE: Large-scale Information Network Embedding</b><span class="who">Tang, Qu, Wang, Zhang, Yan, Mei · WWW 2015</span><p class="note">First- and second-order proximity trained on edges with negative sampling and edge sampling, designed for very large (also weighted and directed) networks. A project would implement both objectives in PyTorch, compare first, second and concatenated embeddings, and compare with DeepWalk on node classification and link prediction (the paper uses a language co-occurrence network, Flickr, YouTube and DBLP).</p></div>
<div class="paper"><b>node2vec: Scalable Feature Learning for Networks</b><span class="who">Grover, Leskovec · KDD 2016</span><p class="note">Second-order biased walks with return parameter $p$ and in-out parameter $q$, trained with skip-gram and negative sampling. PyG's <code>Node2Vec</code> makes the implementation short, so the analysis is where the work is: a grid over $p,q$, node classification on BlogCatalog, PPI and Wikipedia, and link prediction on Facebook, PPI and arXiv with edge features such as the Hadamard product $\mathbf{z}_u\odot\mathbf{z}_v$.</p></div>
<div class="paper"><b>Network Embedding as Matrix Factorization: Unifying DeepWalk, LINE, PTE, and node2vec (NetMF)</b><span class="who">Qiu, Dong, Ma, Li, Wang, Tang · WSDM 2018</span><p class="note">Proves the closed forms shown above (LINE is the $K=1$ case) and proposes NetMF: build the matrix, take $\log\max(\cdot,1)$, factorize with SVD, with a low-rank approximation of $\sum_r P^r$ for large windows. A natural project: implement NetMF next to DeepWalk and check that they agree, then compare accuracy and runtime on BlogCatalog, PPI, Wikipedia and Flickr. It connects to <a href="#embed-factor">GraRep and HOPE</a> on the factorization page.</p></div>
</div>
`,
  init(root) {
    const { el, plot, color, fmt, la, graph, matrix } = MLG;
    const q = (s) => root.querySelector(s);
    const tok = color.token;
    const hoverCircles = (svg, fn) => svg.querySelectorAll('circle').forEach((c, i) => {
      c.style.cursor = 'pointer';
      c.addEventListener('pointerenter', () => fn(i)); c.addEventListener('pointerleave', () => fn(null));
    });
    const chip = (txt, kind) => {
      const base = 'display:inline-block;padding:1px 9px;margin:2px 3px 2px 0;border-radius:6px;font-family:var(--f-mono);font-size:.85rem;border:1px solid var(--line);';
      const st = kind === 'c' ? 'background:var(--node);border-color:var(--node);color:#fff' : kind === 'x' ? 'background:var(--mark-soft);border-color:var(--mark);color:var(--ink)' : kind === 'new' ? 'background:var(--mark-soft);border-color:var(--mark);color:var(--ink)' : 'background:var(--sunk);color:var(--ink)';
      return `<span style="${base}${st}">${txt}</span>`;
    };

    // the lecture-8 example graph (u, 1..7)
    const L8 = {
      labs: ['u', '1', '2', '3', '4', '5', '6', '7'],
      pos: [[34, 128], [118, 56], [118, 200], [212, 118], [246, 34], [300, 182], [200, 202], [234, 252]],
      E: [[0, 1], [0, 2], [1, 3], [1, 6], [2, 3], [2, 6], [3, 6], [3, 4], [3, 5], [6, 7]]
    };
    L8.nb = L8.labs.map(() => []); L8.E.forEach(([a, b]) => { L8.nb[a].push(b); L8.nb[b].push(a); });
    const l8nodes = () => L8.labs.map((l, i) => ({ id: i, label: l, x: L8.pos[i][0], y: L8.pos[i][1] }));

    // ---------- static skip-gram network drawing ----------
    (function () {
      const g = q('#rw-net'); if (!g) return;
      const nIn = 7, nH = 3, act = 3;
      const yIn = i => 26 + i * 28, yH = i => 74 + i * 40, yOut = i => 26 + i * 28;
      for (let i = 0; i < nIn; i++) for (let h = 0; h < nH; h++) {
        const l = el('line', { x1: 66, y1: yIn(i) + 11, x2: 230, y2: yH(h) }, g);
        l.style.stroke = i === act ? tok('--mark') : tok('--line'); l.style.strokeWidth = i === act ? 2 : 1;
      }
      for (let h = 0; h < nH; h++) for (let o = 0; o < nIn; o++) { const l = el('line', { x1: 242, y1: yH(h), x2: 404, y2: yOut(o) + 11 }, g); l.style.stroke = tok('--line'); l.style.strokeWidth = 1; }
      for (let i = 0; i < nIn; i++) {
        const r = el('rect', { x: 44, y: yIn(i), width: 22, height: 22, rx: 4 }, g); r.style.fill = i === act ? tok('--node') : tok('--sunk'); r.style.stroke = tok('--line');
        const t = el('text', { x: 55, y: yIn(i) + 15, 'text-anchor': 'middle', text: i === act ? '1' : '0', class: 'p-tick' }, g); if (i === act) t.style.fill = '#fff';
      }
      for (let h = 0; h < nH; h++) { const c = el('circle', { cx: 236, cy: yH(h), r: 12 }, g); c.style.fill = tok('--c3'); c.style.stroke = tok('--surface'); c.style.strokeWidth = 2; }
      for (let o = 0; o < nIn; o++) {
        const c = el('circle', { cx: 416, cy: yOut(o) + 11, r: 10 }, g); c.style.fill = tok('--node-soft'); c.style.stroke = tok('--node'); c.style.strokeWidth = 1.5;
        el('text', { x: 432, y: yOut(o) + 15, class: 'p-tick', text: `p(w${o + 1} | wₜ)` }, g);
      }
      const lab = (x, y, t, cls = 'p-label', anchor = 'middle') => el('text', { x, y, 'text-anchor': anchor, class: cls, text: t }, g);
      lab(55, 230, 'x (one-hot)'); lab(55, 244, '|W| × 1', 'p-tick');
      lab(236, 210, 'hidden layer'); lab(236, 224, 'h(wₜ) = W_EMBEDᵀ x ∈ ℝᵈ', 'p-tick');
      lab(440, 230, 'softmax output'); lab(440, 244, 'one unit per word', 'p-tick');
      const badge = (x, ch, t) => { const c = el('circle', { cx: x, cy: 9, r: 8 }, g); c.style.fill = tok('--mark'); el('text', { x, y: 13, 'text-anchor': 'middle', text: ch, style: 'fill:#fff;font:700 10px var(--f-display)' }, g); lab(x + 13, 13, t, 'p-tick', 'start'); };
      badge(104, 'A', 'W_EMBED (|W|×d)'); badge(290, 'B', 'W_OUT (d×|W|)');
    })();

    // ---------- (a) walk → training pairs ----------
    (function () {
      const g = graph(q('#rw-a-g'), { nodes: l8nodes(), edges: L8.E }, { width: 330, height: 275, r: 14, drag: false });
      const lenIn = q('#rw-a-len'), winIn = q('#rw-a-win'), sent = q('#rw-a-sent'), pairsEl = q('#rw-a-pairs'), bars = q('#rw-a-bars'), read = q('#rw-a-read');
      const R = MLG.rng(2);
      const n = 8;
      let start = 0, C = la.zeros(n), walks = 0, total = 0, timer = null, cur = null; // cur = {w, shown, centre, pairs}
      const makeWalk = (s, len) => { const w = [s]; while (w.length < len) w.push(R.pick(L8.nb[w[w.length - 1]])); return w; };
      const pairsAt = (w, i, K) => { const out = []; for (let j = Math.max(0, i - K); j <= Math.min(w.length - 1, i + K); j++) if (j !== i) out.push([w[i], w[j]]); return out; };
      const allPairs = (w, K) => w.flatMap((_, i) => pairsAt(w, i, K));
      function count(ps) { ps.forEach(([a, b]) => { C[a][b]++; total++; }); }
      function draw() {
        const K = +winIn.value, L = L8.labs;
        let inWalk = new Set(), hotE = new Set(), centre = null, ctx = new Set();
        if (cur) {
          const w = cur.w.slice(0, cur.shown);
          w.forEach(v => inWalk.add(v));
          for (let i = 1; i < w.length; i++) hotE.add(Math.min(w[i - 1], w[i]) + '-' + Math.max(w[i - 1], w[i]));
          if (cur.centre != null) { centre = cur.centre; for (let j = Math.max(0, centre - K); j <= Math.min(cur.w.length - 1, centre + K); j++) if (j !== centre) ctx.add(j); }
          sent.innerHTML = '<span class="mono" style="color:var(--muted)">walk: </span>' + w.map((v, i) => chip(L[v], i === centre ? 'c' : ctx.has(i) ? 'x' : '')).join('');
          pairsEl.innerHTML = cur.pairs.length ? cur.pairs.map((p, i) => chip('(' + L[p[0]] + ', ' + L[p[1]] + ')', i >= cur.lastNew ? 'new' : '')).join('') : '<span style="color:var(--muted)">pairs appear here as the window slides</span>';
        } else {
          sent.innerHTML = '<span style="color:var(--muted)">press Walk to generate a walk from ' + L[start] + '</span>'; pairsEl.innerHTML = '';
        }
        const cNode = centre != null ? cur.w[centre] : null, ctxNodes = new Set([...ctx].map(j => cur.w[j]));
        g.nodeStyle((nd, i) => ({ fill: i === cNode ? tok('--node') : ctxNodes.has(i) ? tok('--mark') : inWalk.has(i) ? tok('--c3') : tok('--c6'), ring: i === start }));
        g.edgeStyle(e => ({ hot: hotE.has(Math.min(e.s, e.t) + '-' + Math.max(e.s, e.t)) }));
        // bar chart: context distribution of the start node
        const row = C[start], rs = row.reduce((a, b) => a + b, 0), W = 300, H = 150;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'context distribution' });
        el('text', { x: 4, y: 12, class: 'p-label', text: `P̂(v | ${L[start]}) from ${rs} pairs with centre ${L[start]}` }, svg);
        const mx = Math.max(0.01, ...row.map(x => rs ? x / rs : 0));
        row.forEach((x, i) => {
          const f = rs ? x / rs : 0, h = 92 * f / mx, bx = 14 + i * 35;
          const r = el('rect', { x: bx, y: 122 - h, width: 24, height: h, rx: 3 }, svg); r.style.fill = i === start ? tok('--line') : tok('--node');
          el('text', { x: bx + 12, y: 138, 'text-anchor': 'middle', class: 'p-tick', text: L[i] }, svg);
          if (rs && x) el('text', { x: bx + 12, y: 118 - h, 'text-anchor': 'middle', class: 'p-tick', text: f.toFixed(2).replace(/^0\./, '.') }, svg);
        });
        bars.innerHTML = ''; bars.appendChild(svg);
        const len = +lenIn.value, per = Array.from({ length: len }, (_, i) => Math.min(K, i) + Math.min(K, len - 1 - i)).reduce((a, b) => a + b, 0);
        read.textContent = `walks so far: ${walks}   training pairs so far: ${total}\nevery walk of length ℓ = ${len} with window K = ${K} gives ${per} pairs (centres near the ends have fewer context nodes)\nstart node: ${L[start]} (click a node to change it)`;
      }
      function stopAnim() { if (timer) clearInterval(timer); timer = null; }
      function animate() {
        stopAnim();
        const len = +lenIn.value, K = +winIn.value;
        cur = { w: makeWalk(start, len), shown: 1, centre: null, pairs: [], lastNew: 0 };
        walks++; draw();
        timer = setInterval(() => {
          if (!root.contains(sent)) return stopAnim();
          if (cur.shown < cur.w.length) { cur.shown++; }
          else {
            cur.centre = cur.centre == null ? 0 : cur.centre + 1;
            if (cur.centre >= cur.w.length) { cur.centre = null; stopAnim(); draw(); return; }
            const ps = pairsAt(cur.w, cur.centre, K); cur.lastNew = cur.pairs.length; cur.pairs.push(...ps); count(ps);
          }
          draw();
        }, 420);
      }
      q('#rw-a-walk').addEventListener('click', animate);
      q('#rw-a-many').addEventListener('click', () => {
        stopAnim(); const len = +lenIn.value, K = +winIn.value; let w;
        for (let i = 0; i < 50; i++) { w = makeWalk(start, len); count(allPairs(w, K)); walks++; }
        cur = { w, shown: w.length, centre: null, pairs: allPairs(w, K), lastNew: 1e9 }; draw();
      });
      const resetCounts = () => { stopAnim(); C = la.zeros(n); walks = 0; total = 0; cur = null; draw(); };
      q('#rw-a-reset').addEventListener('click', resetCounts);
      lenIn.addEventListener('input', () => { q('#rw-a-leno').textContent = lenIn.value; resetCounts(); });
      winIn.addEventListener('input', () => { q('#rw-a-wino').textContent = winIn.value; resetCounts(); });
      g.onClick(id => { start = id; if (!timer) cur = null; draw(); });
      // start with the first walk from the notes, (u, 1, 3, 5)
      cur = { w: [0, 1, 3, 5], shown: 4, centre: null, pairs: allPairs([0, 1, 3, 5], 2), lastNew: 1e9 }; count(cur.pairs); walks = 1;
      draw();
    })();

    // ---------- (c) skip-gram with negative sampling ----------
    (function () {
      const sb = MLG.samples.sbm({ sizes: [10, 10], pin: 0.4, pout: 0.04, seed: 7 });
      const n = 20, nb = Array.from({ length: n }, () => []);
      sb.edges.forEach(e => { nb[e.s].push(e.t); nb[e.t].push(e.s); });
      const GW = 250, GH = 220;
      const nodes = sb.nodes.map(nd => ({ ...nd, x: 14 + (nd.x - 30) / 460 * (GW - 28), y: 14 + (nd.y - 30) / 280 * (GH - 28) }));
      const g = graph(q('#rw-c-g'), { nodes, edges: sb.edges }, { width: GW, height: GH, r: 10, drag: false });
      const play = q('#rw-c-play'), kIn = q('#rw-c-k'), lrIn = q('#rw-c-lr');
      const sig = x => 1 / (1 + Math.exp(-x));
      const R0 = MLG.rng(3), pairs = [];
      for (let r = 0; r < 10; r++) for (let s = 0; s < n; s++) {
        const w = [s]; for (let t = 1; t < 10; t++) w.push(R0.pick(nb[w[t - 1]]));
        w.forEach((c, i) => { for (let j = Math.max(0, i - 2); j <= Math.min(w.length - 1, i + 2); j++) if (j !== i) pairs.push([c, w[j]]); });
      }
      const dw = nb.map(a => Math.pow(a.length, 0.75)), dTot = dw.reduce((a, b) => a + b, 0);
      let Z, C, R, seen, hist, timer = null, hl = null, seed = 11;
      function reset() {
        R = MLG.rng(seed++);
        Z = Array.from({ length: n }, () => [R.normal() * 0.1, R.normal() * 0.1]);
        C = Array.from({ length: n }, () => [R.normal() * 0.1, R.normal() * 0.1]);
        seen = 0; hist = [];
      }
      const negSample = () => { let x = R() * dTot; for (let i = 0; i < n; i++) { x -= dw[i]; if (x <= 0) return i; } return n - 1; };
      function train(steps) {
        const b = +kIn.value, lr = +lrIn.value; let L = 0;
        for (let s = 0; s < steps; s++) {
          const [u, v] = pairs[R.int(pairs.length)], zu = Z[u], gu = [0, 0];
          const upd = (c, label) => {
            const zc = C[c], sc = sig(zu[0] * zc[0] + zu[1] * zc[1]), gr = sc - label;
            L += label ? -Math.log(sc + 1e-12) : -Math.log(1 - sc + 1e-12);
            gu[0] += gr * zc[0]; gu[1] += gr * zc[1]; zc[0] -= lr * gr * zu[0]; zc[1] -= lr * gr * zu[1];
          };
          upd(v, 1); for (let j = 0; j < b; j++) upd(negSample(), 0);
          zu[0] -= lr * gu[0]; zu[1] -= lr * gu[1];
        }
        seen += steps; hist.push([seen / pairs.length, L / steps]); if (hist.length > 300) hist.shift();
      }
      function draw() {
        const pts = Z.map((z, i) => ({ x: z[0], y: z[1], color: color.cat(sb.block[i]), r: hl === i ? 8 : 5.5, title: 'node ' + i, label: hl === i ? String(i) : null }));
        let m = 0.5; Z.forEach(z => { m = Math.max(m, Math.abs(z[0]), Math.abs(z[1])); }); m = Math.ceil(m * 1.15 * 2) / 2;
        const pl = plot(q('#rw-c-sc'), { width: 250, height: 230, x: [-m, m], y: [-m, m], xticks: 4, yticks: 4, xlabel: 'z[0]', ylabel: 'z[1]', tickFmt: v => String(+v.toFixed(2)), points: pts,
          lines: [{ pts: [[-m, 0], [m, 0]], color: tok('--line'), width: 1 }, { pts: [[0, -m], [0, m]], color: tok('--line'), width: 1 }] });
        hoverCircles(pl.svg, i => { hl = i; draw(); });
        const x0 = hist.length ? hist[0][0] : 0, x1 = Math.max(x0 + 1, hist.length ? hist[hist.length - 1][0] : 1);
        const y1 = Math.max(0.5, ...hist.map(h => h[1])) * 1.05;
        plot(q('#rw-c-loss'), { width: 250, height: 230, x: [x0, x1], y: [0, y1], xticks: 4, xlabel: 'epochs (passes over the pairs)', ylabel: 'loss per pair', tickFmt: v => v >= 10 ? Math.round(v) : v.toFixed(1), lines: [{ pts: hist.length ? hist : [[0, 0]] }] });
        g.nodeStyle((nd, i) => ({ fill: color.cat(sb.block[i]), ring: hl === i }));
        g.edgeStyle(e => ({ hot: hl != null && (e.s === hl || e.t === hl) }));
        let wi = 0, ni = 0, wa = 0, na = 0;
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const c = la.cos(Z[i], Z[j]); if (sb.block[i] === sb.block[j]) { wi += c; ni++; } else { wa += c; na++; } }
        q('#rw-c-read').textContent = `${pairs.length} training pairs from ${n * 10} walks · epochs ${fmt(seen / pairs.length, 1)} · loss per pair ${hist.length ? fmt(hist[hist.length - 1][1], 3) : '–'}\n` +
          `mean cosine similarity: same community ${fmt(wi / ni)}, different communities ${fmt(wa / na)}` + (+kIn.value === 0 ? '   (b = 0: nothing pushes vectors apart)' : '') +
          (hl != null ? `\nnode ${hl}: z = (${fmt(Z[hl][0])}, ${fmt(Z[hl][1])}), degree ${nb[hl].length}` : '');
      }
      function stop() { if (timer) clearInterval(timer); timer = null; play.textContent = 'Play'; }
      play.addEventListener('click', () => {
        if (timer) return stop();
        play.textContent = 'Pause';
        timer = setInterval(() => { if (!root.contains(play)) return stop(); train(300); draw(); if (seen / pairs.length > 400) stop(); }, 50);
      });
      q('#rw-c-reset').addEventListener('click', () => { reset(); draw(); });
      kIn.addEventListener('input', () => { q('#rw-c-ko').textContent = kIn.value; });
      lrIn.addEventListener('input', () => { q('#rw-c-lro').textContent = (+lrIn.value).toFixed(2); });
      g.onHover(id => { hl = id; draw(); });
      reset(); draw();
    })();

    // ---------- (b) node2vec walk explorer ----------
    (function () {
      const labs = ['u', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
      const pos = [[100, 128], [40, 42], [168, 42], [40, 214], [168, 214], [282, 196], [372, 152], [340, 56], [446, 92], [446, 214]];
      const E = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [3, 4], [2, 4], [2, 5], [4, 5], [5, 6], [5, 7], [6, 7], [7, 8], [6, 8], [6, 9], [8, 9]];
      const n = 10, A = la.adj(n, E), nb = labs.map((_, i) => labs.map((_, j) => j).filter(j => A[i][j]));
      const dist = [0, 1, 1, 1, 1, 2, 3, 3, 4, 4]; // hop distance from u
      const g = graph(q('#rw-b-g'), { nodes: labs.map((l, i) => ({ id: i, label: l, x: pos[i][0], y: pos[i][1] })), edges: E.map(([s, t]) => ({ s, t, label: '' })) }, { width: 480, height: 250, r: 14, drag: false, edgeLabels: true });
      const pIn = q('#rw-b-p'), qIn = q('#rw-b-q'), read = q('#rw-b-read');
      const R = MLG.rng(9);
      let prev = 0, cur = 2, visits = null, stats = null;
      const pv = () => Math.pow(2, +pIn.value), qv = () => Math.pow(2, +qIn.value);
      function probs(t, v) {
        const p = pv(), qq = qv();
        const w = nb[v].map(x => x === t ? 1 / p : A[t][x] ? 1 : 1 / qq), Z = w.reduce((a, b) => a + b, 0);
        return nb[v].map((x, i) => ({ x, p: w[i] / Z, type: x === t ? 'ret' : A[t][x] ? 'same' : 'away' }));
      }
      const pick = (pr) => { let r = R(); for (const o of pr) { r -= o.p; if (r <= 0) return o.x; } return pr[pr.length - 1].x; };
      function draw() {
        pIn.nextElementSibling.textContent = pv().toFixed(2); qIn.nextElementSibling.textContent = qv().toFixed(2);
        const pr = probs(prev, cur), byX = Object.fromEntries(pr.map(o => [o.x, o]));
        const typeCol = { ret: tok('--c2'), same: tok('--c3'), away: tok('--c4') };
        g.edgeStyle(e => {
          const other = e.s === cur ? e.t : e.t === cur ? e.s : null;
          if (other != null) { const o = byX[other]; return { color: typeCol[o.type], width: 2 + 5 * o.p, label: o.p.toFixed(2) }; }
          return { dim: true, label: '' };
        });
        const mx = visits ? Math.max(...visits) : 0;
        g.nodeStyle((nd, i) => ({ fill: i === cur ? tok('--mark') : visits && mx ? color.seq(0.15 + 0.85 * visits[i] / mx) : tok('--node'), ring: i === prev, light: visits && mx && i !== cur && visits[i] / mx < 0.45 }));
        g.badges((nd, i) => visits ? (100 * visits[i] / visits.reduce((a, b) => a + b, 0)).toFixed(0) + '%' : '');
        const sorted = pr.slice().sort((a, b) => b.p - a.p);
        read.textContent = `previous ${labs[prev]} → current ${labs[cur]}.  p = ${pv().toFixed(2)}, q = ${qv().toFixed(2)}\n` +
          `next step: ${sorted.map(o => `${labs[o.x]} ${o.p.toFixed(2)} (${o.type === 'ret' ? 'return, 1/p' : o.type === 'same' ? 'distance 1, weight 1' : 'away, 1/q'})`).join(' · ')}` +
          (stats ? `\n400 walks of length 8 from u: ${stats.right}% of visits in the right cluster (5–9), mean hop distance from u ${stats.d}, ${stats.uniq} distinct nodes per walk on average` : '\npress Sample to see where whole walks go');
      }
      function step(to) { const nx = to ?? pick(probs(prev, cur)); prev = cur; cur = nx; draw(); }
      function sample() {
        visits = new Array(n).fill(0); let right = 0, tot = 0, dsum = 0, uniq = 0;
        for (let k = 0; k < 400; k++) {
          const w = [0, R.pick(nb[0])];
          while (w.length < 8) w.push(pick(probs(w[w.length - 2], w[w.length - 1])));
          w.slice(1).forEach(v => { visits[v]++; tot++; if (v >= 5) right++; dsum += dist[v]; });
          uniq += new Set(w).size;
        }
        stats = { right: Math.round(100 * right / tot), d: (dsum / tot).toFixed(2), uniq: (uniq / 400).toFixed(1) };
        draw();
      }
      const resample = () => { if (visits) sample(); else draw(); };
      g.onClick(id => { if (nb[cur].includes(id)) step(id); });
      q('#rw-b-step').addEventListener('click', () => step());
      q('#rw-b-restart').addEventListener('click', () => { prev = 0; cur = 2; draw(); });
      q('#rw-b-sample').addEventListener('click', sample);
      q('#rw-b-bfs').addEventListener('click', () => { pIn.value = 0; qIn.value = 2; prev = 0; cur = 2; resample(); });
      q('#rw-b-dfs').addEventListener('click', () => { pIn.value = 0; qIn.value = -2; prev = 0; cur = 2; resample(); });
      pIn.addEventListener('input', resample); qIn.addEventListener('input', resample);
      draw();
    })();

    // ---------- (d) co-occurrence matrix vs closed form ----------
    (function () {
      const n = 8, A = la.adj(n, L8.E), d = la.degrees(A), vol = d.reduce((a, b) => a + b, 0), P = A.map((r, i) => r.map(x => x / d[i]));
      const kIn = q('#rw-d-k'), right = q('#rw-d-right'), R = MLG.rng(5), LEN = 30;
      let C = la.zeros(n), walks = 0;
      const startNode = () => { let x = R() * vol; for (let i = 0; i < n; i++) { x -= d[i]; if (x <= 0) return i; } return n - 1; };
      function add(k) {
        const K = +kIn.value;
        for (let s = 0; s < k; s++) {
          const w = [startNode()]; while (w.length < LEN) w.push(R.pick(L8.nb[w[w.length - 1]]));
          for (let i = K; i < LEN - K; i++) for (let r = 1; r <= K; r++) { C[w[i]][w[i + r]]++; C[w[i]][w[i - r]]++; }
          walks++;
        }
      }
      function draw() {
        const K = +kIn.value;
        let S = la.zeros(n), Pr = la.eye(n);
        for (let r = 1; r <= K; r++) { Pr = la.mul(Pr, P); S = la.add(S, Pr); }
        const Exp = la.scale(S, 1 / K);
        const Emp = C.map(r => { const s = r.reduce((a, b) => a + b, 0); return r.map(x => s ? x / s : 0); });
        const f2 = x => Math.abs(x) < 5e-3 ? '·' : x.toFixed(2).replace(/^0\./, '.');
        matrix(q('#rw-d-emp'), Emp, { rows: L8.labs, cols: L8.labs, heat: true, fmt: f2, on: () => false });
        let Rm, title;
        if (right.value === 'exp') { Rm = Exp; title = `expected (1/K) Σ Pʳ, r = 1…${K}`; }
        else { Rm = S.map((r, i) => r.map((x, j) => Math.log(Math.max(vol / K * x / d[j], 1)))); title = 'NetMF: log max(vol(G)/(bK) · Σ Pʳ D⁻¹, 1)'; }
        matrix(q('#rw-d-exp'), Rm, { rows: L8.labs, cols: L8.labs, heat: true, fmt: f2, on: () => false });
        q('#rw-d-lt').textContent = `empirical, ${walks} walks`; q('#rw-d-rt').textContent = title;
        let md = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) md = Math.max(md, Math.abs(Emp[i][j] - Exp[i][j]));
        const pairs = C.flat().reduce((a, b) => a + b, 0);
        q('#rw-d-read').textContent = `window K = ${K}: ${pairs} (centre, context) pairs counted.  max |empirical − expected| = ${walks ? fmt(md, 3) : '–'}\n` +
          `walk starts are drawn ∝ degree (the stationary distribution), and only centres with a full window are used, so the limit is exact.`;
      }
      q('#rw-d-add').addEventListener('click', () => { add(300); draw(); });
      q('#rw-d-reset').addEventListener('click', () => { C = la.zeros(n); walks = 0; draw(); });
      kIn.addEventListener('input', () => { q('#rw-d-ko').textContent = kIn.value; C = la.zeros(n); walks = 0; add(300); draw(); });
      right.addEventListener('change', draw);
      add(300); draw();
    })();
  },
  quiz: [
    { q: 'Why is the full softmax $p(v\\mid u)=\\exp(\\mathbf{z}_v^\\top\\mathbf{z}_u)/SM_u$ a problem for large graphs?', a: ['It is not differentiable', 'Computing $SM_u=\\sum_{w\\in V}\\exp(\\mathbf{z}_w^\\top\\mathbf{z}_u)$ costs $O(|V|)$ for every centre node', 'It only works for directed graphs', 'It needs node features'], correct: 1, why: 'The normaliser sums over the whole vocabulary of nodes. Per training pair that is $O(|V|)$, so a pass over all nodes is roughly $O(|V|^2)$. Hierarchical softmax reduces it to $O(\\log|V|)$ and negative sampling to $O(b)$.' },
    { q: 'With window $K=2$, how many (centre, context) pairs does the walk (u, 1, 3, 5) produce?', a: ['6', '8', '12', '10'], correct: 3, why: 'End nodes have 2 context nodes each, the two middle nodes have 3 each: $2+3+3+2=10$.' },
    { q: 'node2vec on the notes’ BFS/DFS graph: the walk went $u \\to 2$. Node 2 has neighbours $u$, 1, 4, 5, and 1 and 4 are also neighbours of $u$. With $p=1$, $q=4$, what is the probability of stepping to 5?', a: ['$0.25$', '$0.077$', '$0.20$', '$0.5$'], correct: 1, why: 'Weights: $u$ (return) $1/p=1$; 1 and 4 (distance 1 from $u$) weight 1 each; 5 (distance 2) $1/q=0.25$. Total $3.25$, so $P(5)=0.25/3.25\\approx0.077$. A large $q$ keeps the walk near where it came from.' },
    { q: 'You want embeddings where nodes from the same densely connected community are close. Which node2vec setting fits best?', a: ['$q \\lt 1$ (DFS-like)', '$q \\gt 1$ (BFS-like)', '$p \\lt \\min(q,1)$ with $q \\gt 1$', 'It makes no difference'], correct: 0, why: 'A small $q$ favours moving outward, so walks roam through the region around the start and co-occurrence reflects communities (homophily). In the Les Misérables example, $p=1,q=0.5$ gave contiguous community colours.' },
    { q: 'In the negative-sampling loss, what does the term $\\sum_j \\log\\sigma(-\\mathbf{z}_{n_j}^\\top\\mathbf{z}_u)$ do?', a: ['It pulls $u$ towards its walk neighbours', 'It normalises the softmax exactly', 'It pushes $u$ away from a few randomly drawn nodes, so not everything collapses together', 'It regularises the norm of $\\mathbf{z}_u$'], correct: 2, why: '$\\log\\sigma(-s)$ is close to $0$ only if $s=\\mathbf{z}_{n_j}^\\top\\mathbf{z}_u$ is very negative. Without it (b = 0 in the trainer) the cheapest solution is to make all dot products large, and every vector points the same way.' },
    { q: 'Spot the mistake. The notes give $h(\\text{king})=[-2.1,4.1,0.6]$, $h(\\text{queen})=[-1.9,2.6,1.5]$ and state $\\lVert h(\\text{king})-h(\\text{queen})\\rVert = 4.37$. What is the correct value?', a: ['About 1.76', 'About 4.37', 'About 3.10', 'About 8.47'], correct: 0, why: 'The difference is $[-0.2, 1.5, -0.9]$, so the norm is $\\sqrt{0.04+2.25+0.81}=\\sqrt{3.10}\\approx1.76$. (3.10 is the squared distance; 8.47 is the king–woman distance.)' },
    { q: 'Which statement about DeepWalk and node2vec is correct?', a: ['DeepWalk uses biased walks and negative sampling', 'node2vec with $p=q=1$ samples the same walks as DeepWalk; DeepWalk trains skip-gram with hierarchical softmax, node2vec with negative sampling', 'Both are inductive and can embed unseen nodes', 'node2vec does not use skip-gram'], correct: 1, why: 'With $p=q=1$ every neighbour gets weight 1, which is the uniform walk. The two papers differ in how they approximate the softmax. Both learn a lookup table, so both are transductive.' },
    { q: 'How does LINE’s second-order proximity relate to DeepWalk?', a: ['It is unrelated: LINE never uses a softmax', 'It is skip-gram with context vectors applied to edges, i.e. a window of size 1', 'It is the same as first-order proximity', 'It uses walks of length 2 with hierarchical softmax'], correct: 1, why: 'Second-order LINE models $p_2(v\\mid u)$ with a softmax over context vectors and fits it to the edges. NetMF shows this is the $K=1$ special case of DeepWalk’s implicit matrix.' }
  ]
});
