/* Temporal graph learning (L16, with L2 link streams): no-leakage, DTDG vs CTDG, EvolveGCN, TGN, evaluation. */
MLG.page({
  id: 'temporal',
  order: 18,
  part: 'Beyond',
  title: 'Temporal graph learning',
  short: 'Temporal graphs',
  lectures: 'L16',
  prereqs: ['gnn-practice', 'beyond-simple'],
  blurb: 'How to learn on graphs that change: snapshots versus event streams, EvolveGCN (evolve the weights) and TGN (give every node a memory), and the one rule that decides whether your results mean anything: never use the future.',
  html: String.raw`
<style>[id^="tp-fig"] mjx-container:not([display="true"]) > svg { display: inline; }</style>
<div class="idea box"><div class="lbl">The page in three sentences</div>
<p class="lead">When a graph changes over time, the vector of a node must change too: we want $z_u(t)$ instead of $z_u$. You can cut time into snapshots and let the <em>model</em> evolve (<strong>EvolveGCN</strong>), or follow the events one by one and give each <em>node</em> a memory (<strong>TGN</strong>). In both cases one rule decides whether your results mean anything: to predict what happens at time $t$, use only what happened before $t$.</p></div>

<h2>Time changes the meaning</h2>
<p class="prio none"><b>No labels here</b> This page follows the typed notes of L16 and has no priority labels.</p>
<p>Real graphs move. Friendships form and fade, payments arrive every second, users join and leave, the features of a node change. In lecture 2 (see <a href="#beyond-simple">beyond simple graphs</a>) you saw why the order matters. Take the edges $a\to b$, $a\to c$, $c\to b$. Node $c$ can pass something from $a$ to $b$ only if $a\to c$ happened before $c\to b$. The static graph hides this.</p>
<p>So two things change:</p>
<ul>
<li>instead of one embedding $z_u$ per node (its vector of learned numbers), we want one that depends on time, $z_u(t)$;</li>
<li>instead of asking “is $(u,v)$ an edge?”, we ask “will $u$ and $v$ interact at time $t$?”.</li>
</ul>

<h3>The rule: never use the future</h3>
<div class="idea box"><div class="lbl">The most important sentence of the page</div><p><strong>A prediction at time $t$ must depend only on information available before $t$.</strong></p></div>
<p>Suppose Anna and Bob write to each other on Monday and again on Friday. You train the model on the Friday message, and then you test whether it can “predict” the Monday one. It does well, but only because it has already seen that they know each other. In real use, on Monday, that information does not exist.</p>
<p>This is <strong>temporal leakage</strong>: information from the future enters the training or the evaluation. The results look better than they are. It is one of the main risks in this field, above all in temporal link prediction.</p>

<h3>Why an ordinary GNN is not enough</h3>
<p>The simplest attempt is to run a GCN on the graph as it is at time $t$:</p>
<div class="formula">$$H_t^{(\ell+1)}=\sigma\big(\hat A_t\,H_t^{(\ell)}\,W^{(\ell)}\big)$$</div>
<p>This is the usual GCN layer: each node averages its neighbours ($\hat A_t$, the normalised adjacency at time $t$), then a learned matrix $W^{(\ell)}$ and a non-linear function $\sigma$ transform the result. Only $A_t$ and $H_t$ have an index $t$. The weights $W^{(\ell)}$ are the same at all times, and nothing connects one time to the next. So the model <strong>has no memory</strong>: it knows about the past only what is still visible in the current graph.</p>
<p>There are two strategies to add the past, and they organise the rest of the page:</p>
<ol>
<li><strong>Keep the snapshots and add a model of time</strong> on top (EvolveGCN).</li>
<li><strong>Drop the snapshots</strong> and read a continuous stream of events (TGN).</li>
</ol>
<details class="think"><summary><span>The starting point: static message passing in general form</span></summary><div><div class="formula">$$h_u^{(\ell+1)}=\mathrm{UPDATE}^{(\ell)}\big(h_u^{(\ell)},\mathrm{AGG}^{(\ell)}\{h_v^{(\ell)}:v\in\mathcal N(u)\}\big)$$</div><p>The neighbourhood $\mathcal N(u)$ is fixed here. In a temporal graph it depends on $t$.</p></div></details>

<h2>Snapshots or a stream of events</h2>
<p>Snapshots are like photos taken once a day. A stream is like the full list of what happened, with the exact time of each event.</p>
<div class="tbl"><table>
<tr><th></th><th>Discrete time (DTDG)</th><th>Continuous time (CTDG)</th></tr>
<tr><td>The data</td><td>a sequence of graphs $G_1,\dots,G_T$</td><td>a list of events $e_1,\dots,e_M$, sorted by time</td></tr>
<tr><td>One element</td><td>$G_t=(V_t,E_t,X_t,E_t^x)$: nodes, edges, node features, edge features at step $t$</td><td>$e_i=(u_i,v_i,t_i,x_i)$: who, with whom, when, and features of the event</td></tr>
<tr><td>What an edge means</td><td>at least one interaction in the window, or how many</td><td>one interaction at one precise time</td></tr>
<tr><td>Good</td><td>simple: use a static GNN on each graph</td><td>keeps the exact order and the time gaps</td></tr>
<tr><td>Bad</td><td>the order inside a window is lost</td><td>more expensive: node states change after every event, and it is hard to process many events in parallel</td></tr>
<tr><td>Typical data</td><td>data collected periodically</td><td>messages, purchases, recommendations, transactions</td></tr>
</table></div>
<p><strong>The price of a snapshot.</strong> Snapshots are usually built by grouping the events of a fixed window, such as a day or a week. This makes an assumption: <span class="hl">events inside a window are treated as simultaneous</span>.</p>
<p><strong>How large should the window be?</strong> It is a modelling decision, and no answer is right for every problem. A large window gives dense, stable graphs, but loses the fine timing. A small window keeps the timing, but gives sparse and noisy graphs. It depends on how fast the phenomenon is, and on the task.</p>
<p><strong>The rule, written as notation.</strong> The history available before time $t$ is</p>
<div class="formula">$$\mathcal H(t^-)=\{e_i:t_i\lt t\}$$</div>
<p>Read $t^-$ as “just before $t$”. The inequality is strict, and this matters: to predict an event at time $t$ you may use neither that event nor any other event with the same time $t$.</p>
<p>The figure uses the link stream of lecture 2: six nodes a–f and fifteen interactions $(s,d,t,\Delta t)$ (the two nodes, the start and the duration) over $[0,24]$.</p>
<div class="fig wide" id="tp-fig1"><div class="figtitle">Event stream, cursor and snapshot windows</div>
  <div class="controls">
    <label>now (cursor) <input type="range" id="tp-cur" min="0" max="24" step="1" value="11"><output id="tp-curo">11</output></label>
    <label>window size <input type="range" id="tp-win" min="0" max="7" step="1" value="4"><output id="tp-wino">6</output></label>
    <label><input type="checkbox" id="tp-dur"> count durations Δt (lecture-2 convention)</label>
  </div>
  <div class="stage" id="tp-tl"></div>
  <div class="row">
    <div><div class="mono" id="tp-g1t"></div><div class="stage" id="tp-g1"></div></div>
    <div><div class="mono" id="tp-g2t"></div><div class="stage" id="tp-g2"></div></div>
    <div><div class="mono">distinct edges per snapshot</div><div class="stage" id="tp-dens"></div></div>
  </div>
  <div class="readout" id="tp-read1"></div>
  <p class="cap">Each vertical bar is one interaction between two node timelines. Events right of the cursor are the future and are greyed out. Left graph: everything observed so far, with edge labels listing the times (the CTDG view). Middle: the snapshot whose window contains the cursor, with edge width = number of interactions and no times (the DTDG view). Try window 24 (one static graph, all order gone) and window 1 (many nearly empty graphs). With durations on, a link counts in every window its activity interval overlaps; window 6 then reproduces the four snapshots drawn in the lecture-2 notes.</p>
</div>
<details class="think"><summary><span>With window size 6, the snapshot from 6 to 12 contains d–e (t = 6) and c–e (t = 8). What can a snapshot model no longer tell?</span></summary><div><p>Whether information could go from d to c through e. In the stream, d–e at 6 comes before e–c at 8, so something that d told e could reach c: this is a <strong>time-respecting path</strong>. In the other direction, from c through e to d, the times are in the wrong order. In the snapshot the two directions look identical, so any model built on it must treat them the same.</p></div></details>

<h2>What can you predict?</h2>
<p>The tasks are the usual ones (node, edge, graph) with a time attached. You also choose the horizon: the current time, the next step, or a window in the future. $f_\theta$ is the model with its learned parameters $\theta$.</p>
<div class="tbl"><table>
<tr><th>Task</th><th>What you compute</th><th>Examples</th></tr>
<tr><td><strong>Node classification</strong></td><td>the label of $u$ at time $t$: $\hat y_u(t)=f_\theta(u,\mathcal H(t^-))$</td><td>a user about to leave, an account becoming suspicious, a region becoming congested</td></tr>
<tr><td><strong>Link prediction</strong></td><td>the probability that $u$ and $v$ interact at $t$: $p_{uv}(t)=P\big((u,v,t)\in\mathcal E\mid\mathcal H(t^-)\big)$</td><td>who will message whom, what a user will click next</td></tr>
<tr><td><strong>Edge classification</strong></td><td>the event has been observed, predict its label: $\hat y_{uv}(t)=f_\theta(z_u(t),z_v(t),x_{uv}(t))$</td><td>is this transaction a fraud? the topic of a message, the type of a biological interaction</td></tr>
<tr><td><strong>Whole graph</strong></td><td>one answer for the system: $\hat y(t)=f_\theta(\mathcal H(t^-))$</td><td>traffic, epidemics, financial risk of a whole system, brain networks over time</td></tr>
</table></div>
<p>The same node can have different labels at different times, so one fixed embedding is not enough. With snapshots, replace $\mathcal H(t^-)$ by the snapshots up to now, $G_1,\dots,G_t$.</p>
<p>For links, the probability usually comes from the two embeddings: $p_{uv}(t)=\sigma\big(g_\theta(z_u(t),z_v(t),x_{uv}(t))\big)$. The function $g_\theta$ gives a score, and here $\sigma$ is the sigmoid, which turns any number into a value between 0 and 1.</p>
<div class="warn box"><div class="lbl">Absence is not falsehood</div><p>To train a link predictor you also need <strong>negatives</strong>, examples of pairs that are not linked. In a static graph a sampled non-edge counts as “false”. Here, two people who do not talk today may talk tomorrow. So a negative is a <strong>non-event at time $t$</strong>, not an edge that is false forever.</p></div>

<h2>Snapshot models: where do you keep the memory?</h2>
<p>We have one graph per day and want the model to remember the previous days. The obvious solution has two steps: run a GNN on each snapshot, then let a <strong>recurrent network</strong> read the embeddings of each node day after day.</p>
<div class="ml box"><div class="lbl">Recurrent networks (RNN, GRU, LSTM)</div><p>A recurrent network reads a sequence one step at a time and carries a <strong>hidden state</strong>, its summary of what it has read so far: $h_t=f_\theta(x_t,h_{t-1})$. The parameters are the same at every step.</p>
<p>A <strong>GRU</strong> adds <strong>gates</strong>, numbers between 0 and 1, computed from the input and the old state, that decide how much to change. With old state 10 and proposed new value 20, a gate of 0.1 gives $0.9\cdot10+0.1\cdot20=11$: almost nothing changes. A gate of 0.9 gives 19: the old state is almost replaced. This lets the network remember over long sequences.</p>
<p>An <strong>LSTM</strong> is the same idea with one more state (the cell state) and three gates.</p></div>
<details class="think"><summary><span>The equations of a GRU</span></summary><div><p>Update gate $z=\sigma(W_zx_t+U_zh_{t-1})$. Reset gate $r$, with the same form and its own matrices. Candidate $\tilde h=\tanh(W_hx_t+U_h(r\odot h_{t-1}))$. New state $h_t=(1-z)\odot h_{t-1}+z\odot\tilde h$. The symbol $\odot$ multiplies entry by entry.</p></div></details>
<div class="formula">$$\tilde H_t=\mathrm{GNN}(G_t,X_t),\qquad S_t=\mathrm{RNN}(\tilde H_t,S_{t-1})$$</div>
<p>$\tilde H_t$ has the embeddings of day $t$, and $S_t$ is the memory, with <strong>one row per node</strong>.</p>
<p><strong>The weakness.</strong> This assumes that the nodes stay. A node that appears today has no row in yesterday's memory. You can start it from some default value, but it has no history. On online platforms and in transaction networks, nodes come and go all the time.</p>

<h2>EvolveGCN: evolve the model, not the nodes</h2>
<div class="box"><div class="lbl">EvolveGCN in three lines</div><ol>
<li><strong>Start:</strong> a sequence of snapshots $G_1,\dots,G_T$ and an ordinary GCN.</li>
<li><strong>At each step, update the weights:</strong> a recurrent network turns yesterday's GCN weights into today's.</li>
<li><strong>Then use them:</strong> run the GCN with the new weights on today's snapshot, and get the embeddings.</li>
</ol><p>So the memory is in the weights of the model and not in the nodes. A new node is no problem.</p></div>
<div class="formula">$$W_t^{(\ell)}=\mathrm{RNN}^{(\ell)}\big(W_{t-1}^{(\ell)},\ \text{information from time }t\big),\qquad H_t^{(\ell+1)}=\sigma\big(\hat A_t\,H_t^{(\ell)}\,W_t^{(\ell)}\big)$$</div>
<p>Compare the second formula with the simplest attempt at the top of the page. The only difference is the index $t$ on $W$.</p>
<p><strong>What does it mean to evolve the weights?</strong> The matrix $W$ decides which features count and how they are combined. In a payment network, the signs of a fraud change with time, because fraudsters change their habits. A fixed $W$ would keep looking for the old signs. The question is therefore “how should the convolution adapt?” instead of “how does each node change?”.</p>
<p><strong>Why new nodes are no problem.</strong> Suppose each node has 4 features and we want 2 numbers as output. Then $W_t$ is a $4\times2$ matrix, with 100 nodes or with 1000. No row of $W_t$ belongs to a particular node. A new node is computed like all the others, from its features, its neighbours and the current weights.</p>
<details class="think"><summary><span>The GCN part in detail</span></summary><div><p>It is a standard GCN on the current snapshot, with $\hat A_t=\tilde D_t^{-1/2}\tilde A_t\tilde D_t^{-1/2}$ and $H_t^{(0)}=X_t$. Here $A_t\in\mathbb{R}^{|V_t|\times|V_t|}$ is the adjacency matrix of the snapshot. The tilde means that self-loops have been added. All the modelling of time is in the sequence of matrices $W_t^{(\ell)}$.</p></div></details>

<h3>Two versions: H and O</h3>
<p>They differ in one thing: does the recurrent network look at today's graph when it updates the weights?</p>
<div class="cols">
  <div class="box"><div class="lbl">EvolveGCN-H: yes</div>
  <p>$$W_t^{(\ell)}=\mathrm{GRU}\big(S_t^{(\ell)},W_{t-1}^{(\ell)}\big)$$ $$S_t^{(\ell)}=\mathrm{Summarize}(H_t^{(\ell)})$$</p><p>The weights are the <strong>H</strong>idden state of a GRU. Its input $S_t$ is a summary of today's node embeddings. So the current graph tells the model how to change its own filters: it is <strong>graph-state-conditioned</strong>.</p></div>
  <div class="box"><div class="lbl">EvolveGCN-O: no</div>
  <p>$$W_t^{(\ell)}=\mathrm{LSTM}\big(W_{t-1}^{(\ell)}\big)$$</p><p>The weights are the <strong>O</strong>utput of an LSTM, and yesterday's weights are its input. The weights follow their own path, an <strong>autonomous trajectory</strong>: the sequence of matrices is treated as a signal in time. It depends less directly on the current graph.</p></div>
</div>
<p><strong>Why does H need a summary?</strong> The table of embeddings $H_t$ has one row per node, so its size changes from day to day. The GRU needs an input of fixed size, that matches $W$. The summary makes the two fit.</p>
<details class="think"><summary><span>The sizes, and how the paper builds the summary</span></summary><div><p>$H_t^{(\ell)}\in\mathbb{R}^{|V_t|\times d_\ell}$ depends on the number of nodes, while $W_t^{(\ell)}\in\mathbb{R}^{d_\ell\times d_{\ell+1}}$ does not. The paper gives each node a score and keeps the $d_{\ell+1}$ nodes with the highest scores. In the example with 4 features and 2 outputs it keeps 2 nodes with 4 numbers each, which (transposed) is a $4\times2$ matrix, like $W$.</p></div></details>
<p><strong>The complete computation.</strong> Start from initial weights $W_0^{(\ell)}$. For each time $t$, and for each layer $\ell$: first update the weights, $W_{t-1}^{(\ell)}\to W_t^{(\ell)}$, then apply the layer, $H_t^{(\ell)}\to H_t^{(\ell+1)}$. The output of the last layer, $Z_t=H_t^{(L)}$, goes to the prediction.</p>
<div class="fig" id="tp-fig2"><div class="figtitle">EvolveGCN unrolled over time</div>
  <div class="controls">
    <span id="tp-eg-btns" style="display:flex;gap:6px"><button class="btn ghost on" type="button" data-v="H">EvolveGCN-H</button><button class="btn ghost" type="button" data-v="O">EvolveGCN-O</button></span>
    <label><input type="checkbox" id="tp-eg-new"> a new node joins at time 3</label>
  </div>
  <div class="stage" id="tp-eg-stage"></div>
  <div class="readout" id="tp-eg-read"></div>
  <p class="cap">Each column is one time step: snapshot at the bottom, a two-layer GCN in the middle, embeddings on top. Horizontal arrows carry each layer's weights to the next time step through its own RNN. In the H variant the dashed arrows feed a summary of the current layer input into the GRU. Tick the box to add a node at time 3 and see why parameter evolution copes with node churn.</p>
</div>
<div class="tbl"><table>
<tr><th>Strengths</th><th>Limitations</th></tr>
<tr><td>Natural for data that already comes in snapshots (periodic collection, expert-defined windows).</td><td>Operates on snapshots, so it loses intra-window order and time gaps.</td></tr>
<tr><td>Handles changing node sets and churn: the state is not a node-embedding table.</td><td>Depends on the windowing strategy.</td></tr>
<tr><td>Clean separation: spatial (GCN over $G_t$) vs temporal (RNN over $W_t$).</td><td>No explicit per-node memory, so it is weak when individual histories matter (a user's detailed interaction sequence in a recommender).</td></tr>
</table></div>

<h2>TGN: give every node a memory</h2>
<p>Now the second strategy: no snapshots, only a stream of events. Think of a shop that watches single clicks. It has four questions:</p>
<ol>
<li>What is the vector of user $u$ <em>right now</em>?</li>
<li>How should it change after a click?</li>
<li>What if $u$ has been silent for a month?</li>
<li>How do we use the past neighbours of $u$ without touching the future?</li>
</ol>
<div class="box"><div class="lbl">TGN in three lines</div><ol>
<li><strong>Start:</strong> a stream of events. Every node has a memory, a vector that summarises its past.</li>
<li><strong>Before an event, predict:</strong> compute the embeddings of the two nodes from their memories (and possibly from their past neighbours), and score the event.</li>
<li><strong>After the event, update:</strong> the event sends a message to each of the two nodes, and each one updates its memory.</li>
</ol><p>So the state belongs to the single node, while in EvolveGCN it belongs to the model. TGN means Temporal Graph Networks.</p></div>
<p>Imagine that each person carries a small notebook. After each meeting they write what happened, whom they met, and how long it had been since the last time. The notebook has a fixed number of pages, so to write something new they must shorten something old. TGN has six modules, and most of them are part of this picture:</p>
<div class="tbl"><table>
<tr><th>Module</th><th>What it does</th><th>In the picture</th></tr>
<tr><td>1. <strong>Memory</strong> $s_u(t)$</td><td>a vector that summarises the past of $u$</td><td>the notebook</td></tr>
<tr><td>2. <strong>Message function</strong> MSG</td><td>what an event says to each of its two nodes</td><td>the note about one meeting</td></tr>
<tr><td>3. <strong>Message aggregator</strong> AGG</td><td>combines several messages that are waiting</td><td>many meetings on the same day</td></tr>
<tr><td>4. <strong>Memory updater</strong>, usually a GRU</td><td>merges the message into the memory</td><td>rewriting the notebook</td></tr>
<tr><td>5. <strong>Embedding module</strong> EMB</td><td>computes $z_u(t)$ for the prediction</td><td>what you say when someone asks about you today</td></tr>
<tr><td>6. <strong>Decoder</strong></td><td>turns embeddings into a prediction</td><td>“will these two meet?”</td></tr>
</table></div>

<h3>Memory</h3>
<p>$s_u(t)$ is a list of $d_m$ numbers. It changes <em>only</em> when $u$ takes part in an event. A node that does nothing keeps its memory as it is. A new node starts from zero, $s_u(0)=0$, or from a learned starting vector.</p>
<p>Two distinctions are important:</p>
<ul>
<li><strong>$s_u(t^-)$ and $s_u(t)$:</strong> the memory before and after the events at time $t$. Predictions at $t$ use the one <em>before</em>.</li>
<li><strong>Memory and embedding:</strong> the memory is what is <em>stored</em>. The embedding $z_u(t)$ is what is <em>computed</em> from it when you need a prediction. For a silent node the memory stays the same, but the embedding can still change, because it can take into account how much time has passed.</li>
</ul>

<h3>Messages</h3>
<p>An event between $u$ and $v$ at time $t$, with features $x_{uv}(t)$, produces one message for each of them. For $u$:</p>
<div class="formula">$$m_u(t)=\mathrm{MLP}\big(\underbrace{s_u(t^-)}_{\text{who I was}}\,\Vert\,\underbrace{s_v(t^-)}_{\text{whom I met}}\,\Vert\,\underbrace{x_{uv}(t)}_{\text{what happened}}\,\Vert\,\underbrace{\phi(t-t_u^\text{last})}_{\text{how long since last time}}\big)$$</div>
<p>The symbol $\Vert$ puts vectors side by side, and the MLP, a small neural network, mixes them into one vector. $t_u^\text{last}$ is the last time the memory of $u$ was updated. The message for $v$ is the same with $u$ and $v$ exchanged.</p>

<h3>Time encoding: a clock with several hands</h3>
<p>What is $\phi$? Temporal graphs do not only have an order, they have <em>distances</em> in time. The chain $u\to v\to w$ within seconds may be a conversation. The same chain over months may mean nothing. So the network must know the gap $\Delta t$.</p>
<p>Why not give it the number directly? Because its size varies too much: one second or one year are $1$ or about $31.5$ million, and neural networks work badly with inputs of such different sizes. TGN turns the gap into several numbers, all between $-1$ and $1$:</p>
<div class="formula">$$\phi_k(\Delta t)=\cos(\omega_k\,\Delta t+b_k),\qquad k=1,\dots,d_t$$</div>
<p>Think of a clock. The second hand tells 5 seconds from 10, but it is back at the same place after each minute. The hour hand moves too slowly for seconds, but tells morning from afternoon. Together they give the time. Each $\phi_k$ is one hand: $\omega_k$ is its speed and $b_k$ its starting position. Both are learned, so the model chooses which time scales matter.</p>
<p><strong>Example.</strong> Take one fast feature that repeats every 4 hours and a slow one that repeats every 40 (with $b_k=0$):</p>
<div class="tbl"><table>
<tr><th>Gap</th><th>Fast, period 4</th><th>Slow, period 40</th></tr>
<tr><td>1 hour</td><td>0</td><td>0.99</td></tr>
<tr><td>5 hours</td><td>0</td><td>0.71</td></tr>
</table></div>
<p>The fast one alone cannot tell 1 hour from 5. With the slow one the two gaps are different.</p>
<div class="fig wide" id="tp-fig3"><div class="figtitle">Time encoding as learnable Fourier features</div>
  <div class="controls">
    <label>gap Δt <input type="range" id="tp-te-dt" min="0" max="60" step="0.5" value="12"><output id="tp-te-dto">12.0</output></label>
    <label>number of frequencies d_t <input type="range" id="tp-te-d" min="1" max="6" step="1" value="4"><output id="tp-te-do">4</output></label>
  </div>
  <div class="row"><div class="stage" id="tp-te-plot"></div><div class="stage" id="tp-te-bars"></div></div>
  <div class="stage" id="tp-te-sim"></div>
  <div class="readout" id="tp-te-read"></div>
  <p class="cap">Top left: each coloured curve is one feature $\cos(\omega_k\Delta t+b_k)$, from fast (period 4) to slow (period 390); the dots are the encoding of the chosen gap, also shown as bars. Fast features resolve small gaps, slow ones tell “a day” from “a month”. Bottom: how different $\phi(x)$ is from $\phi(\text{chosen }\Delta t)$ for every other gap $x$ (root-mean-square difference, 0 = identical encoding). With one frequency the curve touches 0 again and again, so very different gaps get the same code; with several frequencies only nearby gaps look alike. In TGN the $\omega_k,b_k$ are learned, so the model chooses which time scales matter.</p>
</div>

<h3>Aggregation: several messages at once</h3>
<p>If several events involve $u$ before its memory is updated, their messages must become one, $\bar m_u(t)$. The options are:</p>
<ul>
<li><strong>last message:</strong> keep only the most recent one;</li>
<li><strong>mean:</strong> take the average;</li>
<li><strong>attention:</strong> a weighted average, with learned weights that depend on content and recency.</li>
</ul>
<p>The last message is the simplest, and it is often as good as the others, because recent interactions usually count the most.</p>
<details class="think"><summary><span>In symbols</span></summary><div><p>$\bar m_u(t)=\mathrm{AGG}(\{m_u(t_i):t_i\le t\})$ over the set $\mathcal M_u(t)$ of waiting messages. Last message: $\bar m_u(t)=m_u(t_\text{max})$. Mean: $\frac{1}{|\mathcal M_u(t)|}\sum_{m\in\mathcal M_u(t)}m$.</p></div></details>

<h3>Memory update</h3>
<div class="formula">$$s_u(t)=\mathrm{GRU}\big(\bar m_u(t),\,s_u(t^-)\big)$$</div>
<p>The message is the input and the old memory is the hidden state. The gates decide how much of the old to keep and how much of the new to let in. An ordinary event changes the memory a little, a surprising one can change it a lot.</p>
<p><strong>Information travels along paths in time.</strong> The message of $u$ contains the memory of $v$, and that memory contains what $v$ heard before. In the stream of lecture 2, a meets c at 2, and c meets e at 8. After time 8, the memory of e can contain something about a, although they never met. In the other direction it does not work: at time 2, c knew nothing about e yet, so a learned nothing about e.</p>
<p>A <strong>temporal path</strong> is a sequence of events whose times never decrease, such as $(u_1,u_2,t_1),(u_2,u_3,t_2),(u_3,u_4,t_3)$ with $t_1\le t_2\le t_3$. The memory of TGN is a neural way to send information along the time-respecting paths of lecture 2.</p>

<h2>From memory to a prediction</h2>
<h3>The embedding module</h3>
<p>The simplest choice is to use the memory as it is: $z_u(t)=s_u(t)$. It is cheap, but the memory of a silent node is <strong>stale</strong>, which means out of date. If $u$ was active in January and you ask in March, you get the vector of January.</p>
<p>The better choice looks again at the past interactions of $u$ at the moment of the question, and asks <span class="hl">which of them matter <em>now</em></span>. This is <strong>temporal graph attention</strong>, attention as in GAT over past events:</p>
<ol>
<li><strong>Describe each past interaction</strong> of $u$ with three things: the memory of the neighbour, the features of the event, and how long ago it was.
$$r_{uv}(t)=s_v(t_{uv})\,\Vert\,x_{uv}\,\Vert\,\phi(t-t_{uv})$$</li>
<li><strong>Weigh them.</strong> A learned function compares $s_u(t)$ with each $r_{uv}(t)$, and softmax turns the scores into weights $\alpha_{uv}(t)$: positive numbers that sum to 1.</li>
<li><strong>Combine.</strong> Take the weighted sum $n_u(t)$ of the descriptions, and mix it with the memory of $u$:
$$z_u(t)=\mathrm{MLP}\big(s_u(t)\,\Vert\,n_u(t)\big)$$</li>
</ol>
<p>This helps against staleness. As time passes, $\phi(t-t_{uv})$ changes, so the weights and the embedding change too, even if $u$ does nothing.</p>
<details class="think"><summary><span>All the formulas of temporal attention</span></summary><div>
<p>In general $z_u(t)=\mathrm{EMB}(u,t,s_u(t),G(t))$. The temporal neighbourhood is $\mathcal N_u(t)=\{(v,t_{uv},x_{uv}):(u,v,t_{uv},x_{uv})\in\mathcal H(t^-)\}$: only events before $t$. Then</p>
<div class="formula">$$e_{uv}(t)=a_\theta\big(s_u(t),r_{uv}(t)\big),\qquad \alpha_{uv}(t)=\frac{\exp(e_{uv}(t))}{\sum_{(w,t_{uw})\in\mathcal N_u(t)}\exp(e_{uw}(t))},\qquad n_u(t)=\sum_{(v,t_{uv})\in\mathcal N_u(t)}\alpha_{uv}(t)\,r_{uv}(t)$$</div>
</div></details>
<div class="warn box"><div class="lbl">Which memory of the neighbour?</div><p>The notes use $s_v(t_{uv})$, the memory of the neighbour <em>at the time of the interaction</em>. The TGN paper uses $s_v(t)$, its memory <em>now</em>. With the version of the paper, the embedding also reflects what the neighbours have done since then, and this is its main argument against staleness.</p></div>
<details class="think"><summary><span>A node was very active in January and silent since. In March, what does its embedding look like, with memory only and with temporal attention?</span></summary><div><p>With $z_u=s_u$ the embedding is frozen at its January value, because the memory changes only when messages arrive. Temporal attention computes $z_u(t)$ again at the moment of the question, from the memories of the neighbours and from $\phi(t-t_{uv})$, so the model can see that the interactions are old. If it reads the current memories $s_v(t)$, as in the paper, it also sees what has happened to the neighbours since. With $s_v(t_{uv})$, as in the notes, it does not.</p></div></details>

<h3>The decoder and the loss</h3>
<p>To ask “will $u$ and $v$ interact at $t$?”, take the two embeddings computed from the history before $t$, give them a score, and turn it into a probability:</p>
<div class="formula">$$p_{uv}(t)=\sigma\big(\mathrm{DEC}(z_u(t^-),z_v(t^-),x_{uv}(t))\big)$$</div>
<p>DEC can be a dot product, $z_u(t^-)^\top z_v(t^-)$, or an MLP on $z_u(t^-)\Vert z_v(t^-)\Vert x_{uv}(t)$. For training, compare the true destination $v$ with some sampled destinations $v^-$ that $u$ did <em>not</em> contact at $t$, the set $\mathcal N_u^-(t)$:</p>
<div class="formula">$$\mathcal L_t=\underbrace{-\log p_{uv}(t)}_{\text{the true event should be likely}}\;\underbrace{-\sum_{v^-\in\mathcal N_u^-(t)}\log\big(1-p_{uv^-}(t)\big)}_{\text{the sampled ones should be unlikely}}$$</div>
<p>If the true event gets $0.8$ and one negative gets $0.3$, the loss is $-\log0.8-\log0.7\approx0.22+0.36=0.58$. A perfect model would have loss 0. This is binary cross-entropy (see the <a href="#ml-toolbox">ML toolbox</a>).</p>

<h3>The order of operations</h3>
<div class="idea box"><div class="lbl">Predict first, then update the memory</div><ol>
<li>Read the candidate event at time $t$.</li>
<li>Compute the embeddings from the history before $t$.</li>
<li>Compute the prediction and the loss.</li>
<li>Create the messages from the observed event.</li>
<li>Update the memories of the nodes.</li>
</ol></div>
<p><strong>Why this order?</strong> If you update first, the memories of $u$ and $v$ already contain their meeting, and then you ask the model whether they will meet. It is like showing the answer before the exam. The first event in the figure shows the effect: the score of e–f is $0.39$ in the right order, and about $0.6$ if the memory is updated first.</p>
<p>Events with the same time stamp are treated together, as one <strong>batch</strong>: all of them are predicted with the memory from before, and then all the updates are done. This is the strict inequality of $\mathcal H(t^-)$ in practice.</p>
<div class="fig wide" id="tp-fig4"><div class="figtitle">TGN step by step</div>
  <div class="controls">
    <button class="btn" type="button" id="tp-tg-step">Next step</button>
    <button class="btn ghost" type="button" id="tp-tg-batch">Finish batch</button>
    <button class="btn ghost" type="button" id="tp-tg-reset">Reset</button>
    <label>aggregator <select id="tp-tg-agg"><option value="last">last message</option><option value="mean">mean</option></select></label>
  </div>
  <div class="row"><div class="stage" id="tp-tg-graph"></div><div class="stage" id="tp-tg-mem"></div></div>
  <div class="readout" id="tp-tg-read"></div>
  <div class="stage" id="tp-tg-tab" style="max-height:300px;overflow-y:auto"></div>
  <p class="cap">The lecture-2 stream again, processed in batches of events with the same timestamp, following the numbered steps of the TGN pipeline: ① embed + ② decode + ③ loss with memory from before the batch, then ④ messages, ⑤ aggregation, ⑥ memory update. Bars are the 4-dimensional memories (blue positive, peach negative); hollow outlines show the value before the last update. The last table column is what the score would have been if memory had been updated first. It is always higher, because the memory already contains the event it is supposed to predict. Watch t = 4 and t = 20: one node is in two events at once and the aggregator decides what it remembers. Weights are small hand-set numbers (untrained), embedding = memory, decoder $\sigma(3\,s_u^\top s_v-0.5)$; every number is computed live.</p>
</div>
<div class="warn box"><div class="lbl">How the real implementation does it</div><p>There is a technical problem. Training changes the parameters that had an influence on the loss. If the memory is updated only <em>after</em> the loss, then MSG and the GRU had no influence on it, and they never learn.</p><p>So the TGN paper and PyG keep the raw messages of each batch, and use them to update the memory at the start of the <em>next</em> batch, before its embeddings are computed. For the new batch those events are in the past, so there is still no leakage. The principle is the same, only the bookkeeping changes.</p></div>

<h2>Evaluating without cheating</h2>
<h3>Split by time</h3>
<p>In static link prediction you can split the edges at random. With times this is usually <strong>wrong</strong>: future edges end up in training and past edges in the test, as with Anna and Bob. Choose two dates instead. Everything before the first is training, between the two is validation, after the second is test:</p>
<div class="formula">$$\mathcal E_\text{train}=\{e_i:t_i\le t_\text{train}\},\quad \mathcal E_\text{val}=\{e_i:t_\text{train}\lt t_i\le t_\text{val}\},\quad \mathcal E_\text{test}=\{e_i:t_i\gt t_\text{val}\}$$</div>
<p>With snapshots, do the same with the steps: the first ones are for training, the next for validation, the last for test. It is the same idea as in lecture 3, where you train on the graph of one period and predict the links that appear in a later one.</p>
<details class="think"><summary><span>In symbols</span></summary><div><p>Snapshots: $\{G_1,\dots,G_{T_\text{train}}\}$, $\{G_{T_\text{train}+1},\dots,G_{T_\text{val}}\}$, $\{G_{T_\text{val}+1},\dots,G_T\}$. Lecture 3: train on $G[t_0,t_0']$ and predict the links that appear in $G[t_1,t_1']$, with $t_1\ge t_0'$.</p></div></details>
<div class="fig wide" id="tp-fig5"><div class="figtitle">Chronological vs random split</div>
  <div class="controls">
    <span id="tp-sp-btns" style="display:flex;gap:6px"><button class="btn ghost on" type="button" data-s="chrono">chronological</button><button class="btn ghost" type="button" data-s="random">random</button></span>
    <label>train share <input type="range" id="tp-sp-tr" min="50" max="80" step="5" value="70"><output id="tp-sp-tro">70%</output></label>
    <button class="btn ghost" type="button" id="tp-sp-shuf">Reshuffle random split</button>
  </div>
  <div class="stage" id="tp-sp-stage"></div>
  <div class="readout" id="tp-sp-read"></div>
  <p class="cap">40 interactions between 12 recurring pairs, one row per pair, time to the right. Blue = train, yellow = validation, peach = test. In the random split, ringed test events have a red link to a <em>later</em> training event of the same pair: during training the model already saw that pair interact after the moment it is tested on. The chronological split has none, by construction.</p>
</div>

<h3>Choose the negatives by time</h3>
<p>A negative is a non-event at time $t$, even if the pair interacts later. If you keep only pairs that <em>never</em> interact in the whole dataset, you make two mistakes: you use the future to choose them, and you make the task too easy.</p>
<p>Benchmarks often distinguish two kinds. <strong>Random</strong> negatives are arbitrary pairs, usually easy to reject. <strong>Historical</strong> negatives are pairs that interacted before but do not interact now. They are much harder, because remembering who knows whom is not enough: the model must also know <em>when</em>.</p>

<h3>What happens to the memory during the test</h3>
<p>For models with memory, during validation and test <span class="hl">the memory is updated as events arrive, the parameters are not</span>. This is how the model would work in real use: it observes events, updates its state and predicts the next ones, without being trained again.</p>

<h3>What a protocol must say</h3>
<ol>
<li>Is the task transductive (only nodes known from training) or inductive (also new nodes)?</li>
<li>Do new nodes appear in validation or in test?</li>
<li>How are the negatives generated?</li>
<li>Do you predict single events or whole windows?</li>
<li>Does the model use only past information?</li>
<li>Is the memory reset between the splits, or carried over?</li>
</ol>
<details class="think"><summary><span>TGN in PyG</span></summary><div>
<p>Look at two things: the split is chronological, and inside the loop <code>update_state</code> comes after the prediction. The code is a sketch: the scores, the loss <code>bce</code> and the optimizer are not defined here.</p>
<pre><code>import torch
from torch_geometric.datasets import JODIEDataset
from torch_geometric.loader import TemporalDataLoader
from torch_geometric.nn import TGNMemory
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator

data = JODIEDataset('data', name='wikipedia')[0]          # TemporalData: src, dst, t, msg (event features)
train, val, test = data.train_val_test_split(val_ratio=0.15, test_ratio=0.15)   # chronological
memory = TGNMemory(data.num_nodes, data.msg.size(-1), memory_dim=100, time_dim=100,
                   message_module=IdentityMessage(data.msg.size(-1), 100, 100),
                   aggregator_module=LastAggregator())

memory.reset_state()
for batch in TemporalDataLoader(train, batch_size=200):
    neg_dst = torch.randint(min_dst, max_dst + 1, (batch.num_events,))      # temporal negatives
    n_id = torch.cat([batch.src, batch.dst, neg_dst]).unique()
    z, last_update = memory(n_id)               # memory from BEFORE this batch
    # (optional) z = gnn(z, last_update, ...)   # temporal graph attention embedding
    loss = bce(pos_scores, 1) + bce(neg_scores, 0)
    memory.update_state(batch.src, batch.dst, batch.t, batch.msg)   # only AFTER predicting
    loss.backward(); optimizer.step(); memory.detach()</code></pre>
</div></details>

<h2>The models side by side</h2>
<div class="tbl"><table>
<tr><th></th><th>GNN + RNN on the nodes</th><th>EvolveGCN</th><th>TGN</th></tr>
<tr><td>Data</td><td>snapshots</td><td>snapshots</td><td>stream of events</td></tr>
<tr><td>Where the past is stored</td><td>one state per node</td><td>the weights of the GCN</td><td>one memory per node</td></tr>
<tr><td>When it changes</td><td>at every snapshot</td><td>at every snapshot</td><td>when the node takes part in an event</td></tr>
<tr><td>Order and time gaps</td><td class="no">lost inside a window</td><td class="no">lost inside a window</td><td class="yes">kept</td></tr>
<tr><td>A new node</td><td class="no">has no state</td><td class="yes">computed like the others</td><td class="yes">starts from an initial memory, updated from its first event</td></tr>
<tr><td>History of the single node</td><td class="yes">yes</td><td class="no">no</td><td class="yes">yes</td></tr>
</table></div>
<p><strong>How to choose.</strong> If the data already come as snapshots, or nodes change all the time, EvolveGCN is natural. If the exact sequence of what each user did matters, as in a recommender system, you need a memory per node.</p>

<div class="idea box"><div class="lbl">Say it in one minute</div><p>“In a temporal graph the embedding of a node depends on time, and a prediction at time $t$ may use only what happened before $t$. There are two representations. Snapshots are simple but lose the order inside a window. Event streams keep everything. EvolveGCN works on snapshots: a recurrent network evolves the weights of the GCN, not the node states, so new nodes are no problem. TGN works on events: each node has a memory, each event creates messages, and a GRU updates the memory. The embedding is computed from the memory, often with attention over past interactions. The order is essential: predict first, then update. For the same reason the split must be chronological, and a negative is a non-event at time $t$.”</p></div>

<h2>Papers from the exam list</h2>
<div class="box">
<div class="paper"><b>Continuous-Time Dynamic Network Embeddings (CTDNE)</b><span class="who">Nguyen, Lee, Rossi, Ahmed, Koh, Kim · WWW Companion 2018</span><p class="note">DeepWalk/node2vec with time: random walks must follow edges in non-decreasing time order (temporal walks), with the start edge and next steps sampled uniformly or biased towards recent events. The walks feed skip-gram as usual. It is the <a href="#random-walks">random-walk page</a> meeting the time-respecting paths of this page. Implementation: a temporal walk sampler + gensim Word2Vec; evaluated by temporal link prediction (AUC) on interaction networks such as contact, email and forum datasets from Network Repository.</p></div>
<div class="paper"><b>Dynamic Network Embedding by Modeling Triadic Closure Process (DynamicTriad)</b><span class="who">Zhou, Yang, Ren, Wu, Zhuang · AAAI 2018</span><p class="note">Works on snapshots. It models the probability that an open triad (u–w–v without u–v) closes in the next snapshot as a function of the embeddings, combined with homophily and temporal smoothness between consecutive embeddings. A structural mechanism (triadic closure, as in <a href="#link-heuristics">link heuristics</a>) turned into a learning signal. Tasks: node classification, link reconstruction, link prediction and changed-link prediction; datasets include mobile-call, loan and academic co-authorship networks.</p></div>
<div class="paper"><b>DyRep: Learning Representations over Dynamic Graphs</b><span class="who">Trivedi, Farajtabar, Biswal, Zha · ICLR 2019</span><p class="note">Models events with a temporal point process that has two time scales: association events (lasting topology changes) and communication events (transient interactions). After each event, the endpoints' embeddings are updated from their previous embedding, the elapsed time, and an attention-weighted aggregation of neighbours: a memory-style update. The TGN paper shows DyRep as a special case of its framework. Evaluated by dynamic link prediction and event-time prediction on Social Evolution and GitHub data.</p></div>
<div class="paper"><b>EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs</b><span class="who">Pareja, Domeniconi, Chen, Ma, Suzumura, Kanezashi, Kaler, Schardl, Leiserson · AAAI 2020</span><p class="note">The model of this page's snapshot section: a GCN per snapshot whose weights are evolved by a GRU (-H) or LSTM (-O). An implementation needs a snapshot builder, a GCN layer and a matrix-shaped recurrent update; PyTorch Geometric Temporal has both variants. Benchmarks: a stochastic block model, Bitcoin-OTC/Alpha, UCI messages, Autonomous Systems, Reddit hyperlinks and Elliptic, for link prediction (MAP, MRR), edge and node classification.</p></div>
<div class="paper"><b>Inductive Representation Learning on Temporal Graphs (TGAT)</b><span class="who">Xu, Ruan, Korpeoglu, Kumar, Achan · ICLR 2020</span><p class="note">Temporal graph attention without memory: each node attends over its sampled past neighbours, with a functional time encoding of cosines and sines derived from Bochner's theorem (the time-encoding figure above). Inductive by design, since everything is computed from features and history. TGN = TGAT's embedding module + memory. Datasets: Wikipedia and Reddit (JODIE data) plus an industrial dataset, transductive and inductive link prediction, node classification.</p></div>
<div class="paper"><b>Temporal Graph Networks for Deep Learning on Dynamic Graphs (TGN)</b><span class="who">Rossi, Chamberlain, Frasca, Eynard, Monti, Bronstein · 2020</span><p class="note">The six-module framework described above, with ablations on memory, embedding module and aggregator, showing that JODIE, DyRep and TGAT are special cases. A natural exam project: PyG's <code>TGNMemory</code> example on Wikipedia/Reddit (JODIEDataset), then ablate memory vs no memory, last vs mean aggregator, random vs historical negatives. Original datasets: Wikipedia, Reddit, Twitter.</p></div>
</div>
`,
  init(root) {
    const { el, la, color, fmt } = MLG;
    const q = (s) => root.querySelector(s);
    const tok = (n) => color.token(n);

    // ---------- shared: lecture-2 link stream ----------
    const NAMES = ['a', 'b', 'c', 'd', 'e', 'f'];
    const ix = Object.fromEntries(NAMES.map((n, i) => [n, i]));
    const EV = [['e', 'f', 0, 4], ['a', 'c', 2, 4], ['a', 'b', 4, 4], ['b', 'c', 4, 2], ['d', 'e', 6, 2], ['c', 'e', 8, 2], ['c', 'd', 10, 2], ['e', 'f', 10, 2],
      ['a', 'b', 12, 4], ['c', 'e', 12, 2], ['d', 'f', 12, 10], ['a', 'c', 18, 2], ['d', 'e', 20, 2], ['e', 'f', 20, 4], ['c', 'd', 22, 2]]
      .map(([s, d, t, dt]) => ({ s: ix[s], d: ix[d], t, dt }));
    const PAIRS = []; const pairId = {};
    EV.forEach(e => { const k = Math.min(e.s, e.d) + '-' + Math.max(e.s, e.d); if (!(k in pairId)) { pairId[k] = PAIRS.length; PAIRS.push([Math.min(e.s, e.d), Math.max(e.s, e.d)]); } e.p = pairId[k]; });
    const POS = [[40, 40], [40, 160], [125, 100], [215, 160], [215, 40], [295, 100]];
    const mkNodes = () => NAMES.map((n, i) => ({ id: i, label: n, x: POS[i][0], y: POS[i][1] }));
    const mkEdges = () => PAIRS.map(([s, t]) => ({ s, t, label: '' }));

    // ---------- Figure 1: event stream ----------
    (function () {
      const WS = [1, 2, 3, 4, 6, 8, 12, 24];
      const cur = q('#tp-cur'), curo = q('#tp-curo'), win = q('#tp-win'), wino = q('#tp-wino'), dur = q('#tp-dur');
      const g1 = MLG.graph(q('#tp-g1'), { nodes: mkNodes(), edges: mkEdges() }, { width: 315, height: 200, r: 14, drag: false, edgeLabels: true });
      const g2 = MLG.graph(q('#tp-g2'), { nodes: mkNodes(), edges: mkEdges() }, { width: 315, height: 200, r: 14, drag: false, edgeLabels: true });
      const W = 920, H = 210, x0 = 34, x1 = W - 14, rowY = i => 22 + i * 30;
      const X = t => x0 + t / 24 * (x1 - x0);
      // offsets for events sharing a timestamp
      const seen = {}; EV.forEach(e => { seen[e.t] = (seen[e.t] || 0) + 1; e.off = (seen[e.t] - 1) * 5; });
      function inWin(e, lo, hi, last) {
        if (dur.checked) return e.t < hi + (last ? 1e-9 : 0) && e.t + e.dt > lo;
        return e.t >= lo && (e.t < hi || (last && e.t <= hi));
      }
      function draw() {
        const c = +cur.value, w = WS[+win.value], nW = 24 / w;
        curo.textContent = c; wino.textContent = w;
        const k = Math.min(Math.floor(c / w), nW - 1), lo = k * w, hi = (k + 1) * w, last = k === nW - 1;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'event timeline', style: 'min-width:640px' });
        el('rect', { x: X(lo), y: 6, width: X(hi) - X(lo), height: rowY(5) + 10, rx: 4, style: 'fill:var(--sunk)' }, svg);
        NAMES.forEach((n, i) => { el('line', { x1: x0, x2: x1, y1: rowY(i), y2: rowY(i), class: 'p-grid' }, svg); el('text', { class: 'p-label', x: 12, y: rowY(i) + 4, text: n }, svg); });
        for (let b = 0; b <= nW; b++) el('line', { x1: X(b * w), x2: X(b * w), y1: 6, y2: rowY(5) + 16, style: 'stroke:var(--muted);stroke-dasharray:3 3;stroke-width:1' }, svg);
        for (let t = 0; t <= 24; t += 2) el('text', { class: 'p-tick', x: X(t), y: H - 6, 'text-anchor': 'middle', text: t }, svg);
        EV.forEach(e => {
          const fut = e.t > c, xx = X(e.t) + e.off, inw = inWin(e, lo, hi, last);
          const col = fut ? tok('--line') : inw ? tok('--mark') : tok('--node');
          if (dur.checked) [e.s, e.d].forEach(r => el('rect', { x: xx, y: rowY(r) - 3, width: X(e.t + e.dt) - X(e.t), height: 6, rx: 3, style: `fill:${col};opacity:.35` }, svg));
          el('line', { x1: xx, x2: xx, y1: rowY(e.s), y2: rowY(e.d), style: `stroke:${col};stroke-width:2.5` }, svg);
          [e.s, e.d].forEach(r => el('circle', { cx: xx, cy: rowY(r), r: 4, style: `fill:${col}` }, svg));
        });
        el('line', { x1: X(c), x2: X(c), y1: 2, y2: rowY(5) + 18, style: 'stroke:var(--mark);stroke-width:2' }, svg);
        el('text', { class: 'p-label', x: X(c) + 4, y: rowY(5) + 18, text: 'now' }, svg);
        q('#tp-tl').innerHTML = ''; q('#tp-tl').appendChild(svg);
        // observed graph
        const obs = PAIRS.map((_, p) => EV.filter(e => e.p === p && e.t <= c).map(e => e.t));
        g1.edgeStyle((ed, i) => obs[i].length ? { label: obs[i].join(',') } : { dim: true, label: '' });
        g1.nodeStyle(() => ({}));
        q('#tp-g1t').textContent = `observed up to now (t ≤ ${c}): ${EV.filter(e => e.t <= c).length} events`;
        // snapshot graph
        const inS = EV.filter(e => inWin(e, lo, hi, last));
        const cnt = PAIRS.map((_, p) => inS.filter(e => e.p === p).length);
        g2.edgeStyle((ed, i) => cnt[i] ? { label: String(cnt[i]), width: 1.5 + 2 * cnt[i], color: tok('--mark') } : { dim: true, label: '' });
        q('#tp-g2t').textContent = `snapshot G_${k + 1} = [${lo}, ${hi}${last ? ']' : ')'}: ${cnt.filter(x => x).length} edges`;
        // density bars
        const dens = Array.from({ length: nW }, (_, b) => new Set(EV.filter(e => inWin(e, b * w, (b + 1) * w, b === nW - 1)).map(e => e.p)).size);
        const DW = 240, DH = 200, bw = (DW - 40) / nW;
        const ds = el('svg', { viewBox: `0 0 ${DW} ${DH}`, width: DW, role: 'img', 'aria-label': 'edges per snapshot' });
        el('line', { class: 'p-axis', x1: 30, x2: DW - 6, y1: 170, y2: 170 }, ds);
        [0, 4, 8].forEach(v => el('text', { class: 'p-tick', x: 25, y: 173 - v * 18, 'text-anchor': 'end', text: v }, ds));
        dens.forEach((v, b) => { const r = el('rect', { x: 32 + b * bw + bw * 0.1, y: 170 - v * 18, width: bw * 0.8, height: Math.max(v * 18, 0.5), rx: 2 }, ds); r.style.fill = b === k ? tok('--mark') : tok('--node'); });
        el('text', { class: 'p-tick', x: (DW + 30) / 2, y: 190, 'text-anchor': 'middle', text: `${nW} snapshot${nW > 1 ? 's' : ''} of width ${w}` }, ds);
        q('#tp-dens').innerHTML = ''; q('#tp-dens').appendChild(ds);
        // readout
        const ts = new Set(inS.map(e => e.t));
        let lost = '';
        outer: for (const e1 of inS) for (const e2 of inS) {
          if (e1.t >= e2.t) continue;
          const sh = [e1.s, e1.d].find(x => x === e2.s || x === e2.d); if (sh == null) continue;
          const a = e1.s === sh ? e1.d : e1.s, z = e2.s === sh ? e2.d : e2.s; if (a === z) continue;
          lost = `order lost: ${NAMES[a]}→${NAMES[sh]} at ${e1.t} then ${NAMES[sh]}→${NAMES[z]} at ${e2.t} is a time-respecting path ${NAMES[a]}→${NAMES[sh]}→${NAMES[z]}; ${NAMES[z]}→${NAMES[sh]}→${NAMES[a]} is not. The snapshot cannot tell them apart.`;
          break outer;
        }
        if (!lost) lost = ts.size > 1 ? `${inS.length} events at ${ts.size} different times are merged; no two of them chain into a path here.` : inS.length ? 'all events in this window happen at the same time: nothing lost inside it.' : 'empty window: a sparse, noisy snapshot.';
        const hist = EV.filter(e => e.t < c).length;
        q('#tp-read1').textContent = `window [${lo}, ${hi}${last ? ']' : ')'}: ${inS.length} interactions → ${cnt.filter(x => x).length} distinct edges   (${inS.map(e => NAMES[e.s] + '–' + NAMES[e.d] + '@' + e.t + (dur.checked ? '+' + e.dt : '')).join(', ') || 'none'})\n` +
          lost + `\nH(t⁻) at t = ${c}: ${hist} events strictly before now (the event at t itself is not allowed when predicting it).`;
      }
      [cur, win].forEach(x => x.addEventListener('input', draw)); dur.addEventListener('change', draw);
      draw();
    })();

    // ---------- Figure 2: EvolveGCN diagram ----------
    (function () {
      let v = 'H';
      const nw = q('#tp-eg-new');
      const SNAP = [[[0, 1], [1, 2], [2, 3]], [[0, 1], [1, 3], [2, 3], [0, 2]], [[0, 2], [2, 3], [1, 3]]];
      const sp = [[-30, -12], [-10, 14], [12, -14], [32, 10]];
      function draw() {
        const W = 520, H = 342, cols = [90, 260, 430];
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'EvolveGCN unrolled' });
        const defs = el('defs', {}, svg); const m = el('marker', { id: 'tp-eg-arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
        el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--edge)' }, m);
        const m2 = el('marker', { id: 'tp-eg-arr2', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
        el('path', { d: 'M0,1 L10,5 L0,9 z', style: 'fill:var(--mark)' }, m2);
        const arr = (d, hot, dash) => el('path', { d, style: `stroke:var(${hot ? '--mark' : '--edge'});stroke-width:1.7;fill:none${dash ? ';stroke-dasharray:4 3' : ''}`, 'marker-end': `url(#${hot ? 'tp-eg-arr2' : 'tp-eg-arr'})` }, svg);
        const layerY = [205, 140];
        cols.forEach((cx, t) => {
          el('text', { class: 'p-label', x: cx, y: 16, 'text-anchor': 'middle', text: `Time ${t + 1}` }, svg);
          // snapshot
          const sy = 285, newN = nw.checked && t === 2;
          el('rect', { x: cx - 52, y: sy - 32, width: 104, height: 62, rx: 8, style: 'fill:var(--sunk);stroke:var(--line)' }, svg);
          SNAP[t].forEach(([a, b]) => el('line', { x1: cx + sp[a][0], y1: sy + sp[a][1], x2: cx + sp[b][0], y2: sy + sp[b][1], style: 'stroke:var(--edge);stroke-width:1.5' }, svg));
          if (newN) [1, 2].forEach(b => el('line', { x1: cx + 2, y1: sy + 22, x2: cx + sp[b][0], y2: sy + sp[b][1], style: 'stroke:var(--mark);stroke-width:1.8' }, svg));
          sp.forEach(([dx, dy]) => el('circle', { cx: cx + dx, cy: sy + dy, r: 6, style: 'fill:var(--node)' }, svg));
          if (newN) el('circle', { cx: cx + 2, cy: sy + 22, r: 6.5, style: 'fill:var(--mark)' }, svg);
          el('text', { class: 'p-tick', x: cx + 56, y: sy + 26, text: `G${t + 1}` }, svg);
          // GCN layers
          arr(`M${cx},${sy - 33} L${cx},${layerY[0] + 18}`);
          layerY.forEach((ly, l) => {
            el('rect', { x: cx - 55, y: ly - 17, width: 110, height: 34, rx: 7, style: `fill:var(${l ? '--node-soft' : '--node-soft'});stroke:var(--line);stroke-width:1.5` }, svg);
            el('text', { class: 'p-label', x: cx, y: ly + 4, 'text-anchor': 'middle', text: `layer ${l + 1} weights` }, svg);
          });
          arr(`M${cx},${layerY[0] - 18} L${cx},${layerY[1] + 18}`);
          arr(`M${cx},${layerY[1] - 18} L${cx},62`);
          // embeddings
          const nz = 4 + (nw.checked && t === 2 ? 1 : 0);
          for (let i = 0; i < nz; i++) el('rect', { x: cx - nz * 9 + i * 18, y: 36, width: 14, height: 22, rx: 3, style: `fill:var(${i === 4 ? '--mark' : '--node'})` }, svg);
          el('text', { class: 'p-tick', x: cx + 50, y: 52, text: `Z${t + 1}` }, svg);
          // RNN arrows to next column
          if (t < 2) layerY.forEach((ly, l) => {
            arr(`M${cx + 56},${ly} L${cols[t + 1] - 57},${ly}`);
            el('text', { class: 'p-tick', x: (cx + cols[t + 1]) / 2, y: ly - 6, 'text-anchor': 'middle', text: `${v === 'H' ? 'GRU' : 'LSTM'} ${l + 1}` }, svg);
          });
          // H: summary of layer input feeds the GRU producing W_t
          if (v === 'H' && t > 0) layerY.forEach((ly, l) => {
            const yin = ly + 26, mid = (cols[t - 1] + cx) / 2;
            arr(`M${cx - 8},${yin} L${mid + 4},${yin} L${mid + 4},${ly + 3}`, true, true);
          });
        });
        if (v === 'H') el('text', { class: 'p-tick', x: 6, y: 336, text: 'dashed: Summarize(H_t) → GRU' }, svg);
        q('#tp-eg-stage').innerHTML = ''; q('#tp-eg-stage').appendChild(svg);
        q('#tp-eg-read').textContent = (v === 'H'
          ? 'EvolveGCN-H: W_t = GRU(Summarize(H_t), W_{t-1}). The weights are the GRU hidden state; the current graph steers how they change.'
          : 'EvolveGCN-O: W_t = LSTM(W_{t-1}). The weights are the LSTM output, fed back as next input; an autonomous trajectory in parameter space.') +
          '\nIn both: per time step, first update the weights of each layer, then run the GCN on G_t with them.' +
          (nw.checked ? '\nNew node at time 3 (peach): it has no history, but its embedding is just its row of σ(Â₃ H₃ W₃), computed with the evolved W₃ from its features and neighbours.\nA GNN + RNN-on-node-states model would need s_new(2), which does not exist.' : '');
      }
      const bs = Array.from(q('#tp-eg-btns').querySelectorAll('button'));
      bs.forEach(b => b.addEventListener('click', () => { v = b.dataset.v; bs.forEach(x => x.classList.toggle('on', x === b)); draw(); }));
      nw.addEventListener('change', draw);
      draw();
    })();

    // ---------- Figure 3: time encoding ----------
    (function () {
      const PER = [4, 10, 25, 62.5, 156, 390], OM = PER.map(p => 2 * Math.PI / p), B = PER.map((_, k) => 0.4 * k);
      const dtS = q('#tp-te-dt'), dtO = q('#tp-te-dto'), dS = q('#tp-te-d'), dO = q('#tp-te-do');
      const enc = (x, d) => OM.slice(0, d).map((w, k) => Math.cos(w * x + B[k]));
      function draw() {
        const dt = +dtS.value, d = +dS.value; dtO.textContent = dt.toFixed(1); dO.textContent = d;
        const xs = []; for (let x = 0; x <= 60.001; x += 0.25) xs.push(x);
        const ph = enc(dt, d);
        MLG.plot(q('#tp-te-plot'), { width: 520, height: 230, x: [0, 60], y: [-1.1, 1.1], xticks: 6, xlabel: 'Δt', ylabel: 'φ_k(Δt)',
          lines: [...Array.from({ length: d }, (_, k) => ({ pts: xs.map(x => [x, Math.cos(OM[k] * x + B[k])]), color: color.cat(k), width: 1.8 })), { pts: [[dt, -1.1], [dt, 1.1]], color: tok('--mark'), dash: '3 3', width: 1.2 }],
          points: ph.map((v, k) => ({ x: dt, y: v, color: color.cat(k), r: 4.5 })), tickFmt: v => Math.abs(v) < 1e-9 ? 0 : Number.isInteger(v) ? v : v.toFixed(1) });
        const BW = 240, BH = 230, bs = el('svg', { viewBox: `0 0 ${BW} ${BH}`, width: BW, role: 'img', 'aria-label': 'encoding vector' });
        el('text', { class: 'p-label', x: 8, y: 16, text: `φ(${dt.toFixed(1)}) ∈ ℝ^${d}` }, bs);
        el('line', { class: 'p-axis', x1: 10, x2: BW - 10, y1: 115, y2: 115 }, bs);
        ph.forEach((v, k) => { const x = 20 + k * 35; const r = el('rect', { x, y: v >= 0 ? 115 - v * 80 : 115, width: 24, height: Math.max(Math.abs(v) * 80, 0.5), rx: 3 }, bs); r.style.fill = color.cat(k);
          el('text', { class: 'p-tick', x: x + 12, y: 212, 'text-anchor': 'middle', text: 'T=' + PER[k] }, bs); el('text', { class: 'p-tick', x: x + 12, y: 226, 'text-anchor': 'middle', text: v.toFixed(2) }, bs); });
        q('#tp-te-bars').innerHTML = ''; q('#tp-te-bars').appendChild(bs);
        const sim = xs.map(x => { const e = enc(x, d); return [x, Math.sqrt(ph.reduce((a, v, k) => a + (v - e[k]) ** 2, 0) / d)]; });
        MLG.plot(q('#tp-te-sim'), { width: 780, height: 170, x: [0, 60], y: [0, 2], xticks: 12, yticks: 2, xlabel: 'other gap x', ylabel: 'difference',
          lines: [{ pts: sim }, { pts: [[dt, 0], [dt, 2]], color: tok('--mark'), dash: '3 3', width: 1.2 }], points: [{ x: dt, y: 0, color: tok('--mark'), r: 4 }], tickFmt: v => Math.abs(v) < 1e-9 ? 0 : Number.isInteger(v) ? v : v.toFixed(1) });
        const alias = sim.filter(([x, s]) => Math.abs(x - dt) > 2 && s < 0.05).map(([x]) => x);
        q('#tp-te-read').textContent = `φ(${dt.toFixed(1)}) = (${ph.map(v => v.toFixed(2)).join(', ')})   frequencies ω_k = 2π/T_k, phases b_k = 0.4k\n` +
          (alias.length ? `gaps that look almost identical (difference < 0.05) but are more than 2 apart: ${alias.slice(0, 4).map(x => x.toFixed(1)).join(', ')}${alias.length > 4 ? ', …' : ''}  ← aliasing; add frequencies` : 'no far-away gap looks like this one: the multi-frequency code is unambiguous on [0, 60]');
      }
      dtS.addEventListener('input', draw); dS.addEventListener('input', draw); draw();
    })();

    // ---------- Figure 4: TGN step-through ----------
    (function () {
      const DM = 4, OM = [1.2, 0.5, 0.2, 0.08];
      const sig = x => 1 / (1 + Math.exp(-x)), th = Math.tanh;
      const phi = dt => OM.map(w => Math.cos(w * dt));
      const msgF = (su, sv, p) => su.map((_, k) => th(0.9 * sv[k] - 0.3 * su[k] + 0.25 * p[k]));
      const gru = (m, s) => { const z = m.map(x => sig(x - 0.8)), r = m.map((x, k) => sig(x + s[k])), h = m.map((x, k) => th(1.2 * x + 0.6 * r[k] * s[k])); return s.map((x, k) => (1 - z[k]) * x + z[k] * h[k]); };
      const dec = (a, b) => sig(3 * la.dot(a, b) - 0.5);
      const batches = []; EV.forEach((e, i) => { let b = batches.find(x => x.t === e.t); if (!b) batches.push(b = { t: e.t, ev: [] }); b.ev.push(i); });
      const R0 = MLG.rng(5); const S0 = NAMES.map(() => Array.from({ length: DM }, () => (R0() - 0.5) * 1.2));
      const NEG = EV.map(e => { const c = NAMES.map((_, i) => i).filter(i => i !== e.s && i !== e.d); return c[Math.floor(R0() * c.length)]; });
      const STEPS = ['① embed + ② decode + ③ loss', '④ messages', '⑤ aggregate', '⑥ update memory'];
      let S, TL, prevS, bi, ph, rec, pend, agg, done;
      const aggSel = q('#tp-tg-agg');
      const g = MLG.graph(q('#tp-tg-graph'), { nodes: mkNodes(), edges: mkEdges() }, { width: 330, height: 200, r: 14, drag: false });
      function reset() { S = S0.map(r => r.slice()); TL = NAMES.map(() => 0); prevS = null; bi = 0; ph = -1; rec = EV.map(() => null); pend = null; agg = null; done = new Set(); draw(); }
      function messagesFor(b, Sx, TLx) {
        const P = NAMES.map(() => []);
        b.ev.forEach(i => { const e = EV[i]; P[e.s].push(msgF(Sx[e.s], Sx[e.d], phi(b.t - TLx[e.s]))); P[e.d].push(msgF(Sx[e.d], Sx[e.s], phi(b.t - TLx[e.d]))); });
        return P;
      }
      function aggregate(P) { return P.map(L => !L.length ? null : aggSel.value === 'last' ? L[L.length - 1] : L[0].map((_, k) => L.reduce((s, m) => s + m[k], 0) / L.length)); }
      function step() {
        if (bi >= batches.length) return;
        const b = batches[bi]; ph++;
        if (ph === 0) {
          const Pl = aggregate(messagesFor(b, S, TL)); const Sl = S.map((s, u) => Pl[u] ? gru(Pl[u], s) : s);
          b.ev.forEach(i => { const e = EV[i]; const p = dec(S[e.s], S[e.d]), pn = dec(S[e.s], S[NEG[i]]); rec[i] = { p, pn, pl: dec(Sl[e.s], Sl[e.d]), loss: -Math.log(p) - Math.log(1 - pn) }; });
        } else if (ph === 1) pend = messagesFor(b, S, TL);
        else if (ph === 2) agg = aggregate(pend);
        else if (ph === 3) { prevS = S.map(r => r.slice()); S = S.map((s, u) => agg[u] ? gru(agg[u], s) : s); agg.forEach((m, u) => { if (m) TL[u] = b.t; }); b.ev.forEach(i => done.add(i)); }
        else { ph = -1; pend = agg = null; prevS = null; bi++; if (bi < batches.length) step(); else draw(); return; }
        draw();
      }
      function draw() {
        const b = batches[Math.min(bi, batches.length - 1)], active = bi < batches.length && ph >= 0;
        const inB = new Set(active ? b.ev.map(i => EV[i].p) : []);
        const seenP = new Set([...done].map(i => EV[i].p));
        const involved = new Set(active ? b.ev.flatMap(i => [EV[i].s, EV[i].d]) : []);
        g.edgeStyle((ed, i) => inB.has(i) ? { hot: true } : seenP.has(i) ? {} : { dim: true });
        g.nodeStyle((n, i) => ({ ring: involved.has(i) }));
        g.badges((n, i) => 't_last=' + TL[i]);
        // memory bars
        const W = 470, H = 300, rh = 44, bw = 18;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'node memories' });
        el('text', { class: 'p-label', x: 40, y: 12, text: 'memory s_u' }, svg);
        el('text', { class: 'p-label', x: 175, y: 12, text: ph === 2 || ph === 3 ? 'aggregated m̄_u' : ph === 1 ? 'messages m_u' : '' }, svg);
        const barSet = (vals, x, yc, fillFn, ghost) => vals.forEach((v, k) => {
          const h = Math.min(1, Math.abs(v)) * 20; const r = el('rect', { x: x + k * (bw + 3), y: v >= 0 ? yc - h : yc, width: bw, height: Math.max(h, 0.6), rx: 2 }, svg);
          if (ghost) { r.style.fill = 'none'; r.style.stroke = tok('--ink'); r.style.strokeWidth = 1; r.style.strokeDasharray = '2 2'; } else r.style.fill = fillFn(v);
        });
        NAMES.forEach((n, u) => {
          const yc = 44 + u * rh;
          el('text', { class: 'p-label', x: 10, y: yc + 4, text: n, style: involved.has(u) ? 'fill:var(--mark)' : '' }, svg);
          el('line', { class: 'p-grid', x1: 36, x2: 125, y1: yc, y2: yc }, svg);
          barSet(S[u], 40, yc, v => v >= 0 ? tok('--node') : tok('--mark'));
          if (prevS && ph === 3 && involved.has(u)) barSet(prevS[u], 40, yc, null, true);
          if (ph === 1 && pend && pend[u].length) pend[u].forEach((m, j) => { barSet(m, 175 + j * 96, yc, () => tok('--c3')); });
          if ((ph === 2 || ph === 3) && agg && agg[u]) barSet(agg[u], 175, yc, () => tok('--c4'));
        });
        el('text', { class: 'p-tick', x: 175, y: H - 4, text: 'peach label = node in the current batch' }, svg);
        q('#tp-tg-mem').innerHTML = ''; q('#tp-tg-mem').appendChild(svg);
        // readout
        let txt;
        if (bi >= batches.length) txt = 'Stream finished. Every prediction used only memory from strictly earlier batches.';
        else if (ph < 0) txt = `Next batch: t = ${b.t}, events ${b.ev.map(i => NAMES[EV[i].s] + '–' + NAMES[EV[i].d]).join(', ')}. Press “Next step”.`;
        else {
          const evs = b.ev.map(i => EV[i]);
          txt = `t = ${b.t}   step ${STEPS[ph]}\n`;
          if (ph === 0) txt += b.ev.map(i => { const e = EV[i], r = rec[i]; return `p(${NAMES[e.s]},${NAMES[e.d]}) = σ(3·s_${NAMES[e.s]}(t⁻)·s_${NAMES[e.d]}(t⁻) − 0.5) = ${r.p.toFixed(2)}   negative v⁻=${NAMES[NEG[i]]}: ${r.pn.toFixed(2)}   loss ${r.loss.toFixed(2)}   [if memory updated first: ${r.pl.toFixed(2)} ← leakage]`; }).join('\n');
          if (ph === 1) txt += evs.map(e => `m_${NAMES[e.s]} = MLP(s_${NAMES[e.s]} ‖ s_${NAMES[e.d]} ‖ φ(${b.t}−${TL[e.s]}))   m_${NAMES[e.d]} = MLP(s_${NAMES[e.d]} ‖ s_${NAMES[e.s]} ‖ φ(${b.t}−${TL[e.d]}))`).join('\n') + '\n(green bars; the event itself is now used, after its prediction)';
          if (ph === 2) { const multi = pend.map((L, u) => [L.length, u]).filter(([l]) => l > 1); txt += multi.length ? multi.map(([l, u]) => `node ${NAMES[u]} has ${l} messages → ${aggSel.value === 'last' ? 'keep the last one' : 'average them'}`).join('\n') : 'every node has one message: aggregation does nothing here'; }
          if (ph === 3) txt += `s_u ← GRU(m̄_u, s_u(t⁻)) for ${[...involved].map(u => NAMES[u]).join(', ')}; dashed outlines = old memory. Other memories unchanged. t_last updated.`;
        }
        q('#tp-tg-read').textContent = txt;
        // table
        let h = '<table class="mat"><tr><th>#</th><th>event</th><th>t</th><th>p(u,v) honest</th><th>v⁻</th><th>p(u,v⁻)</th><th>p if updated first</th></tr>';
        EV.forEach((e, i) => {
          const r = rec[i]; const cur = active && b.ev.includes(i);
          h += `<tr><th>${i + 1}</th><td class="${cur ? 'hot' : ''}">${NAMES[e.s]}–${NAMES[e.d]}</td><td>${e.t}</td><td>${r ? r.p.toFixed(2) : ''}</td><td>${r ? NAMES[NEG[i]] : ''}</td><td>${r ? r.pn.toFixed(2) : ''}</td><td style="${r ? 'color:var(--bad)' : ''}">${r ? r.pl.toFixed(2) : ''}</td></tr>`;
        });
        q('#tp-tg-tab').innerHTML = h + '</table>';
      }
      q('#tp-tg-step').addEventListener('click', step);
      q('#tp-tg-batch').addEventListener('click', () => { if (ph < 0 || ph >= 3) step(); while (bi < batches.length && ph < 3) step(); });
      q('#tp-tg-reset').addEventListener('click', reset);
      aggSel.addEventListener('change', reset);
      reset();
    })();

    // ---------- Figure 5: splits ----------
    (function () {
      const R = MLG.rng(23), NP = 12, N = 40;
      const pairs = [[0, 4], [1, 7], [2, 8], [3, 4], [4, 6], [5, 9], [2, 6], [5, 7], [8, 9], [1, 9], [0, 3], [2, 5]];
      const evs = Array.from({ length: N }, () => ({ t: R() * 100, p: Math.min(NP - 1, Math.floor(Math.pow(R(), 1.3) * NP)) })).sort((a, b) => a.t - b.t);
      let mode = 'chrono', seed = 1;
      const tr = q('#tp-sp-tr'), tro = q('#tp-sp-tro');
      function split() {
        const nTr = Math.round(N * tr.value / 100), nVa = Math.round((N - nTr) / 2);
        let order = evs.map((_, i) => i);
        if (mode === 'random') { const r = MLG.rng(100 + seed); for (let i = N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } }
        const lab = new Array(N); order.forEach((e, k) => { lab[e] = k < nTr ? 0 : k < nTr + nVa ? 1 : 2; });
        return lab;
      }
      function draw() {
        tro.textContent = tr.value + '%';
        const lab = split();
        const W = 780, H = 250, x0 = 50, x1 = W - 14, X = t => x0 + t / 100 * (x1 - x0), Y = p => 16 + p * 16;
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': 'split timeline', style: 'min-width:600px' });
        pairs.forEach((pr, p) => { el('line', { class: 'p-grid', x1: x0, x2: x1, y1: Y(p), y2: Y(p) }, svg); el('text', { class: 'p-tick', x: x0 - 6, y: Y(p) + 3, 'text-anchor': 'end', text: pr[0] + '–' + pr[1] }, svg); });
        el('line', { class: 'p-axis', x1: x0, x2: x1, y1: Y(NP) - 4, y2: Y(NP) - 4 }, svg);
        for (let t = 0; t <= 100; t += 20) el('text', { class: 'p-tick', x: X(t), y: Y(NP) + 10, 'text-anchor': 'middle', text: t }, svg);
        el('text', { class: 'p-tick', x: (x0 + x1) / 2, y: H - 4, 'text-anchor': 'middle', text: 'time' }, svg);
        const cols = ['--node', '--c5', '--mark'];
        const maxTrain = Math.max(...evs.filter((_, i) => lab[i] === 0).map(e => e.t));
        let earlier = 0, pairLeak = 0, nTest = 0;
        const links = [];
        evs.forEach((e, i) => {
          if (lab[i] !== 2) return; nTest++;
          if (e.t < maxTrain) earlier++;
          const later = evs.map((f, j) => [f, j]).filter(([f, j]) => lab[j] === 0 && f.p === e.p && f.t > e.t);
          if (later.length) { pairLeak++; links.push([e, later[0][0]]); }
        });
        if (mode === 'chrono') {
          const tTr = Math.max(...evs.filter((_, i) => lab[i] === 0).map(e => e.t)), tVa = Math.max(...evs.filter((_, i) => lab[i] <= 1).map(e => e.t));
          [[tTr, 't_train'], [tVa, 't_val']].forEach(([t, l]) => { el('line', { x1: X(t) + 2, x2: X(t) + 2, y1: 6, y2: Y(NP) - 4, style: 'stroke:var(--muted);stroke-dasharray:4 3' }, svg); el('text', { class: 'p-tick', x: X(t) + 5, y: Y(NP) - 8, text: l }, svg); });
        }
        links.forEach(([a, b2]) => el('path', { d: `M${X(a.t)},${Y(a.p)} Q${(X(a.t) + X(b2.t)) / 2},${Y(a.p) - 14} ${X(b2.t)},${Y(b2.p)}`, style: 'stroke:var(--bad);stroke-width:1.5;fill:none' }, svg));
        evs.forEach((e, i) => {
          const leak = links.some(([a]) => a === e);
          if (leak) el('circle', { cx: X(e.t), cy: Y(e.p), r: 8, style: 'fill:none;stroke:var(--bad);stroke-width:1.5' }, svg);
          el('circle', { cx: X(e.t), cy: Y(e.p), r: 5, style: `fill:var(${cols[lab[i]]});stroke:var(--surface);stroke-width:1` }, svg);
        });
        q('#tp-sp-stage').innerHTML = ''; q('#tp-sp-stage').appendChild(svg);
        q('#tp-sp-read').textContent = `${mode === 'chrono' ? 'chronological' : 'random'} split: ${lab.filter(x => x === 0).length} train / ${lab.filter(x => x === 1).length} val / ${nTest} test events\n` +
          `test events that happen before the last training event: ${earlier} of ${nTest}${earlier ? '   (the model has trained on their future)' : ''}\n` +
          `test events whose pair also interacts later in training: ${pairLeak} of ${nTest}` + (mode === 'chrono' ? '   ✓ no leakage' : '   ✗ temporal leakage: scores will look better than in deployment');
      }
      const bs = Array.from(q('#tp-sp-btns').querySelectorAll('button'));
      bs.forEach(b => b.addEventListener('click', () => { mode = b.dataset.s; bs.forEach(x => x.classList.toggle('on', x === b)); draw(); }));
      tr.addEventListener('input', draw);
      q('#tp-sp-shuf').addEventListener('click', () => { seed++; if (mode !== 'random') { mode = 'random'; bs.forEach(x => x.classList.toggle('on', x.dataset.s === 'random')); } draw(); });
      draw();
    })();
  },
  quiz: [
    { q: String.raw`Using the lecture-2 stream (e–f at 0, a–c at 2, a–b at 4, b–c at 4, d–e at 6, …), you want to predict the event b–c at $t=4$. Which events form $\mathcal H(4^-)$?`,
      a: ['e–f@0, a–c@2, a–b@4', 'e–f@0, a–c@2', 'e–f@0, a–c@2, a–b@4, b–c@4', 'all fifteen events'], correct: 1,
      why: String.raw`$\mathcal H(t^-)=\{e_i:t_i\lt t\}$ uses a strict inequality. a–b at $t=4$ is simultaneous with the target and may not be used, and b–c itself certainly not. This is why TGN processes same-timestamp events as one batch: all predicted with memory from before $t$.` },
    { q: 'In TGN, which order of operations for a batch avoids temporal leakage?',
      a: ['Update memory with the batch, compute embeddings, predict, compute loss', 'Compute messages, predict, update memory, compute loss', 'Compute embeddings from memory before the batch, predict and compute loss, then create messages and update memory', 'Predict using the memory after the whole training set has been processed'], correct: 2,
      why: 'Predict first, then update. If memory already absorbed the event, the model scores an interaction it has effectively seen, and the score is inflated (the last column of the step-through figure).' },
    { q: 'Why does EvolveGCN cope better with nodes that appear for the first time at test time than a “GNN per snapshot + RNN over each node’s embedding” model?',
      a: ['It stores a larger hidden state per node', 'Its recurrent state is the GCN weight matrix, which is not indexed by nodes, so a new node’s embedding is computed from its features and neighbours with the current weights', 'It ignores new nodes', 'It uses continuous time'], correct: 1,
      why: String.raw`The node-state model needs $s_u(t-1)$, which does not exist for a new node. EvolveGCN computes $\sigma(\hat A_t H_t W_t)$ for every node present at $t$, new or old.` },
    { q: 'What distinguishes EvolveGCN-H from EvolveGCN-O?',
      a: ['H uses LSTMs, O uses GRUs', 'H treats the weights as the GRU hidden state and feeds a summary of the current node embeddings as input; O feeds the previous weights into an LSTM and uses its output as the new weights', 'H works on continuous time, O on snapshots', 'O has no recurrent component'], correct: 1,
      why: String.raw`-H: $W_t=\mathrm{GRU}(\mathrm{Summarize}(H_t),W_{t-1})$, graph-state-conditioned. -O: $W_t=\mathrm{LSTM}(W_{t-1})$, autonomous evolution of the weights.` },
    { q: 'Window size 24 on the lecture-2 stream (one window covering everything). Which statement is true?',
      a: ['You get one static graph with 8 edges; all timing and order information is gone', 'You get 24 snapshots', 'You keep the order of events but lose their durations', 'This is the CTDG representation'], correct: 0,
      why: 'Fifteen interactions over eight distinct pairs collapse into one weighted graph: the temporal projected graph, the lossiest representation from lecture 2. Small windows keep resolution but give sparse snapshots.' },
    { q: String.raw`A time encoding uses a single feature $\phi(\Delta t)=\cos(\omega\Delta t)$ with $\omega=2\pi/10$. What is the problem?`,
      a: [String.raw`$\phi$ is not differentiable`, String.raw`Gaps of 3 and 13 (or 0 and 10) get the same encoding, so the model cannot tell them apart`, String.raw`$\phi$ grows without bound for large gaps`, 'There is no problem'], correct: 1,
      why: String.raw`Cosine is periodic: $\cos(\omega(\Delta t+10))=\cos(\omega\Delta t)$. Using many learnable frequencies, from fast to slow, makes the encoding distinguish gaps across scales, like Fourier features.` },
    { q: 'Spot the mistake: “For temporal link prediction we split events uniformly at random into 70/15/15, and sample negatives as pairs that never interact anywhere in the dataset.”',
      a: ['No mistake', 'The split should be chronological, and negatives should be non-events at the prediction time (a pair can be a valid negative at t even if it interacts later)', 'The split ratios must be 80/10/10', 'Negatives are not needed in link prediction'], correct: 1,
      why: 'A random split trains on the future of test events. And restricting negatives to “never interacting” pairs both uses future information and makes the task artificially easy; the temporal notion of a negative is a non-event at time t.' },
    { q: 'During the test phase of a memory-based model like TGN, what happens?',
      a: ['Parameters keep training on test events', 'Memory is reset to zero before each test event', 'Memory is updated chronologically as test events arrive, while parameters stay frozen', 'Neither memory nor parameters change'], correct: 2,
      why: 'That mimics deployment: observe events, update node states, predict the next ones. Learning on test labels would be leakage; freezing memory would throw away legitimately observed past events.' }
  ]
});
