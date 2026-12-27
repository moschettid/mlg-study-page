/* Exam papers: the instructor's list, linked to topic pages, with a personal shortlist. */
(function () {
  // [title, authors, venue/year, topic id, what it does, typical benchmarks, effort, PyG support]
  const GROUPS = [
    ['Tabular features, link prediction, graph statistics', [
      ['The Link-Prediction Problem for Social Networks', 'Liben-Nowell, Kleinberg', 'CIKM 2003 / JASIST 2007', 'link-heuristics', 'Frames link prediction as: given the network up to time t, predict the edges that appear later. Compares many proximity scores (common neighbours, Adamic–Adar, Katz, hitting time, rooted PageRank…) on co-authorship networks.', 'arXiv co-authorship networks (astro-ph, cond-mat, gr-qc, hep-ph, hep-th)', 'light', 'NetworkX has most heuristics'],
      ['Link Prediction in Complex Networks: A Survey', 'Lü, Zhou', 'Physica A 2011', 'link-heuristics', 'A survey of similarity-based, maximum-likelihood and probabilistic link predictors from the physics viewpoint. A project would re-implement a family of local and quasi-local indices and compare them.', 'USAir, NetScience, Power Grid, Yeast PPI, C. elegans, political blogs', 'light', 'NetworkX + NumPy'],
      ['Biological Network Comparison Using Graphlet Degree Distribution', 'Pržulj', 'Bioinformatics 2007', 'graphlets', 'Counts, for every node, how often it touches each orbit of the 2–5 node graphlets (the graphlet degree vector) and compares whole networks through these distributions (GDD agreement).', 'Protein–protein interaction networks vs random models (ER, scale-free, geometric)', 'medium', 'orbit counting by hand or via ORCA']
    ]],
    ['Graph-based semi-supervised learning', [
      ['Learning from Labeled and Unlabeled Data with Label Propagation', 'Zhu, Ghahramani', 'CMU tech report 2002', 'label-prop', 'Labels flow from labelled to unlabelled nodes along weighted edges, with labelled nodes clamped. The fixed point is the harmonic solution.', 'Synthetic (3 bands, springs), handwritten digits; today usually Cora / CiteSeer', 'light', 'easy in NumPy/PyTorch'],
      ['Learning with Local and Global Consistency', 'Zhou, Bousquet, Lal, Weston, Schölkopf', 'NeurIPS 2003', 'label-spreading', 'Label spreading: iterate F ← αSF + (1−α)Y with the normalised adjacency S. Labels are not clamped, so noisy seeds can be corrected.', 'Two moons, USPS digits, 20 Newsgroups; Cora / CiteSeer', 'light', 'torch_geometric.nn.LabelPropagation'],
      ['Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples', 'Belkin, Niyogi, Sindhwani', 'JMLR 2006', 'label-spreading', 'Adds a graph-Laplacian smoothness term to kernel methods, giving LapRLS and LapSVM. Unlike label propagation it learns a function that applies to new points.', 'Two moons, USPS, Isolet, WebKB, text', 'medium', 'scikit-learn kernels + NumPy'],
      ['Laplacian Eigenmaps for Dimensionality Reduction and Data Representation', 'Belkin, Niyogi', 'Neural Computation 2003', 'embed-factor', 'Embeds points with the bottom generalised eigenvectors of the graph Laplacian, so that neighbours stay close.', 'Swiss roll, words, speech; for graphs: node classification on Cora, BlogCatalog', 'light', 'SciPy eigensolvers']
    ]],
    ['Node embeddings and shallow representation learning', [
      ['DeepWalk: Online Learning of Social Representations', 'Perozzi, Al-Rfou, Skiena', 'KDD 2014', 'random-walks', 'Uniform random walks treated as sentences, fed to word2vec skip-gram. The first “language model” approach to graphs.', 'BlogCatalog, Flickr, YouTube (multi-label node classification)', 'light', 'torch_geometric.nn.Node2Vec with p=q=1'],
      ['LINE: Large-scale Information Network Embedding', 'Tang, Qu, Wang, Zhang, Yan, Mei', 'WWW 2015', 'random-walks', 'Optimises first-order (edge) and second-order (shared neighbours) proximity directly with edge sampling and negative sampling, without walks.', 'Language co-occurrence network, Flickr, YouTube, DBLP', 'medium', 'write from scratch in PyTorch'],
      ['node2vec: Scalable Feature Learning for Networks', 'Grover, Leskovec', 'KDD 2016', 'random-walks', 'Biased second-order walks with return parameter p and in-out parameter q interpolate between BFS-like (structural roles) and DFS-like (communities) neighbourhoods.', 'BlogCatalog, PPI, Wikipedia (classification); Facebook, PPI, arXiv (link prediction)', 'light', 'torch_geometric.nn.Node2Vec'],
      ['GraRep: Learning Graph Representations with Global Structural Information', 'Cao, Lu, Xu', 'CIKM 2015', 'embed-factor', 'Factorises k-step log transition matrices with SVD for k = 1..K and concatenates the results.', '20 Newsgroups, BlogCatalog, DBLP co-authorship', 'medium', 'NumPy / SciPy SVD'],
      ['Asymmetric Transitivity Preserving Graph Embedding (HOPE)', 'Ou, Cui, Pei, Zhang, Zhu', 'KDD 2016', 'embed-factor', 'For directed graphs: source and target embeddings from a generalised SVD of a high-order proximity matrix such as Katz.', 'Synthetic, Cora (directed), Twitter, Tencent Weibo', 'medium', 'NumPy / SciPy'],
      ['Network Embedding as Matrix Factorization: Unifying DeepWalk, LINE, PTE, and node2vec', 'Qiu, Dong, Ma, Li, Wang, Tang', 'WSDM 2018', 'embed-factor', 'Shows that skip-gram with negative sampling on walks implicitly factorises a closed-form matrix, and computes it directly (NetMF).', 'BlogCatalog, PPI, Wikipedia, Flickr', 'medium', 'NumPy / SciPy']
    ]],
    ['Knowledge graph embeddings and completion', [
      ['A Three-Way Model for Collective Learning on Multi-Relational Data (RESCAL)', 'Nickel, Tresp, Kriegel', 'ICML 2011', 'knowledge-graphs', 'Bilinear tensor factorisation: score(h,r,t) = hᵀ W_r t with a full matrix per relation.', 'Kinships, Nations, UMLS; FB15k-237 / WN18RR today', 'medium', 'easy in PyTorch'],
      ['Translating Embeddings for Modeling Multi-relational Data (TransE)', 'Bordes, Usunier, García-Durán, Weston, Yakhnenko', 'NeurIPS 2013', 'knowledge-graphs', 'A relation is a translation: h + r ≈ t. Simple and fast, but cannot represent symmetric relations.', 'FB15k, WN18 (FB15k-237, WN18RR today)', 'light', 'torch_geometric.nn.kge.TransE'],
      ['Embedding Entities and Relations for Learning and Inference in Knowledge Bases (DistMult)', 'Yang, Yih, He, Gao, Deng', 'ICLR 2015', 'knowledge-graphs', 'RESCAL with diagonal relation matrices: a three-way dot product. Every relation it models is symmetric.', 'FB15k, WN18', 'light', 'torch_geometric.nn.kge.DistMult'],
      ['Complex Embeddings for Simple Link Prediction (ComplEx)', 'Trouillon, Welbl, Riedel, Gaussier, Bouchard', 'ICML 2016', 'knowledge-graphs', 'DistMult in complex space, taking the real part of ⟨h, r, conj(t)⟩, which handles antisymmetric relations.', 'FB15k, WN18', 'light', 'torch_geometric.nn.kge.ComplEx'],
      ['RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space', 'Sun, Deng, Nie, Tang', 'ICLR 2019', 'knowledge-graphs', 'Each relation is an element-wise rotation in the complex plane, which covers symmetry, antisymmetry, inversion and composition. Introduces self-adversarial negative sampling.', 'FB15k, WN18, FB15k-237, WN18RR', 'medium', 'torch_geometric.nn.kge.RotatE']
    ]],
    ['Graph neural networks: architecture and message passing', [
      ['Convolutional Networks on Graphs for Learning Molecular Fingerprints', 'Duvenaud et al.', 'NeurIPS 2015', 'gnn-basics', 'A differentiable version of circular (Morgan) fingerprints: sum neighbour features, apply degree-specific weights, and read out with softmax. One of the first neural message-passing models.', 'Solubility, drug efficacy, photovoltaic efficiency, toxicity', 'medium', 'custom MessagePassing layer'],
      ['Neural Message Passing for Quantum Chemistry', 'Gilmer, Schoenholz, Riley, Vinyals, Dahl', 'ICML 2017', 'gnn-basics', 'Unifies earlier models as message, update and readout functions (MPNN). Uses edge networks and a set2set readout.', 'QM9', 'heavy', 'NNConv, Set2Set in PyG'],
      ['Inductive Representation Learning on Large Graphs (GraphSAGE)', 'Hamilton, Ying, Leskovec', 'NeurIPS 2017', 'gnn-aggregators', 'Learns aggregator functions (mean, pool, LSTM) over sampled neighbourhoods, so it can embed unseen nodes.', 'Reddit, PPI, citation graphs', 'medium', 'SAGEConv, NeighborLoader'],
      ['Graph Attention Networks', 'Veličković et al.', 'ICLR 2018', 'gnn-aggregators', 'Neighbour weights come from learned attention coefficients, with multi-head attention.', 'Cora, CiteSeer, PubMed, PPI', 'light', 'GATConv / GATv2Conv'],
      ['Modeling Relational Data with Graph Convolutional Networks (R-GCN)', 'Schlichtkrull et al.', 'ESWC 2018', 'knowledge-graphs', 'Message passing with one weight matrix per relation, using basis or block decomposition. Used for entity classification and as an encoder for KG link prediction.', 'AIFB, MUTAG, BGS, AM; FB15k-237, WN18', 'medium', 'RGCNConv'],
      ['Relational Inductive Biases, Deep Learning, and Graph Networks', 'Battaglia et al.', 'arXiv 2018', 'gnn-depth', 'A position paper defining the general Graph Network block with edge, node and global updates. A project needs a concrete task, for example a physics simulation or shortest paths.', 'No fixed benchmark (paper is conceptual)', 'heavy', 'MetaLayer in PyG']
    ]],
    ['Scalability, applications and recommender systems', [
      ['Graph Convolutional Neural Networks for Web-Scale Recommender Systems (PinSage)', 'Ying et al.', 'KDD 2018', 'gnn-practice', 'GraphSAGE-style convolutions with random-walk-based importance sampling and max-margin ranking loss, at Pinterest scale.', 'Pinterest (private). Use MovieLens or Amazon for a project', 'heavy', 'build on SAGEConv'],
      ['Graph Neural Networks for Social Recommendation (GraphRec)', 'Fan et al.', 'WWW 2019', 'gnn-practice', 'Combines the user–item interaction graph and the user–user social graph with attention to predict ratings.', 'Ciao, Epinions', 'heavy', 'custom model in PyTorch']
    ]],
    ['Temporal graph learning', [
      ['Continuous-Time Dynamic Network Embeddings (CTDNE)', 'Nguyen et al.', 'WWW Companion 2018', 'temporal', 'Random walks that must respect time ordering (temporal walks), then skip-gram.', 'Various temporal networks (Network Repository)', 'light', 'custom walks + Word2Vec'],
      ['Dynamic Network Embedding by Modeling Triadic Closure Process (DynamicTriad)', 'Zhou, Yang, Ren, Wu, Zhuang', 'AAAI 2018', 'temporal', 'Models how open triads close over time to learn embeddings for each snapshot.', 'Mobile, Loan, Academic (co-author) networks', 'heavy', 'custom'],
      ['DyRep: Learning Representations over Dynamic Graphs', 'Trivedi, Farajtabar, Biswal, Zha', 'ICLR 2019', 'temporal', 'Temporal point process for two kinds of events (association, communication) with attention-based embedding updates.', 'Social Evolution, GitHub', 'heavy', 'custom'],
      ['EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs', 'Pareja et al.', 'AAAI 2020', 'temporal', 'An RNN evolves the GCN weight matrices from snapshot to snapshot (variants -H and -O).', 'SBM, Bitcoin-OTC/Alpha, UCI, AS, Reddit, Elliptic', 'medium', 'torch_geometric_temporal'],
      ['Inductive Representation Learning on Temporal Graphs (TGAT)', 'Xu, Ruan, Korpeoglu, Kumar, Achan', 'ICLR 2020', 'temporal', 'Temporal graph attention with a functional (Fourier) time encoding, inductive to new nodes.', 'Wikipedia, Reddit (JODIE datasets)', 'medium', 'TGN code / custom'],
      ['Temporal Graph Networks for Deep Learning on Dynamic Graphs', 'Rossi et al.', 'ICML GRL+ workshop 2020', 'temporal', 'Per-node memory updated by GRUs from event messages, plus a temporal-attention embedding module. Generalises JODIE, DyRep and TGAT.', 'Wikipedia, Reddit, Twitter', 'medium', 'TGNMemory, TemporalData in PyG']
    ]],
    ['Graph Transformers', [
      ['Graph Transformer Networks', 'Yun, Jeong, Kim, Kang, Kim', 'NeurIPS 2019', 'graph-transformers', 'Learns soft selections of edge types and composes them into meta-paths on heterogeneous graphs. Despite the name, it is not an attention-over-nodes transformer.', 'DBLP, ACM, IMDB (heterogeneous)', 'medium', 'custom'],
      ['Do Transformers Really Perform Badly for Graph Representation? (Graphormer)', 'Ying et al.', 'NeurIPS 2021', 'graph-transformers', 'Full attention plus centrality encoding, spatial encoding (shortest-path distance bias) and edge encoding.', 'PCQM4M (OGB-LSC), ZINC, ogbg-molhiv, ogbg-molpcba', 'heavy', 'custom (attention bias)'],
      ['Structure-Aware Transformer for Graph Representation Learning (SAT)', 'Chen, O’Bray, Borgwardt', 'ICML 2022', 'graph-transformers', 'Computes queries and keys from GNN-extracted subgraph representations, so attention compares local structures.', 'ZINC, CLUSTER, PATTERN, ogbg-ppa, ogbg-code2', 'medium', 'custom on top of PyG'],
      ['Recipe for a General, Powerful, Scalable Graph Transformer (GraphGPS)', 'Rampášek et al.', 'NeurIPS 2022', 'graph-transformers', 'Each layer adds a local MPNN and global attention in parallel, with positional and structural encodings. A modular framework.', 'ZINC, PATTERN, CLUSTER, MNIST, CIFAR10, ogbg-molhiv, LRGB', 'medium', 'GPSConv, AddLaplacianEigenvectorPE, AddRandomWalkPE'],
      ['Pure Transformers are Powerful Graph Learners (TokenGT)', 'Kim et al.', 'NeurIPS 2022', 'graph-transformers', 'A plain Transformer over node and edge tokens with orthonormal node identifiers and type identifiers, with no graph-specific attention changes.', 'PCQM4Mv2', 'heavy', 'custom']
    ]]
  ];
  const EFFORT = { light: 'Lighter to implement', medium: 'Medium effort', heavy: 'Heavier project' };

  MLG.page({
    id: 'papers', order: 99, part: 'Exam', title: 'Exam papers', short: 'Exam papers',
    blurb: 'Every paper on the instructor’s list, grouped as in the list, linked to the topic page that explains its background. Star the ones you like to build a shortlist.',
    html: () => String.raw`
<div class="idea box"><div class="lbl">How the exam works</div><p>You choose one paper from the list and discuss it with the professor in an individual oral. The official description asks you to implement and analyse the method, and to test the code on benchmark datasets that the community uses. The grade looks at knowledge of the topics, applying it in practice, solving problems independently, and presenting clearly.</p><p><strong>Before you start, ask the professor</strong> what is expected this year: your own implementation, or a commentary on the authors’ code. Ask also about the dates. This page describes 2025/26, and the rules and the list can change.</p></div>
<div class="box"><div class="lbl">Practical advice</div>
<ul>
<li><strong>Show two things:</strong> that you understand the paper, and that you understand its code.</li>
<li><strong>Compare the code with the paper</strong>, line by line. If they really differ, you have something good to discuss, but check it with a small example first.</li>
<li><strong>Which paper?</strong> One of average difficulty, on a topic you like. A purely theoretical paper needs very strong theory.</li>
<li><strong>Experiments:</strong> repeat them on several random splits, not only on the public one.</li>
</ul></div>
<div class="fig plain"><div class="figtitle">Filter</div>
  <div class="controls">
    <label>topic <select id="pp-topic"><option value="">all topics</option></select></label>
    <label>effort <select id="pp-effort"><option value="">any</option><option value="light">lighter</option><option value="medium">medium</option><option value="heavy">heavier</option></select></label>
    <button class="btn ghost" id="pp-star" type="button">★ Only my shortlist</button>
  </div>
  <p class="cap" id="pp-count"></p>
</div>
<div id="pp-list" style="display:flex;flex-direction:column;gap:22px"></div>
<div class="warn box"><div class="lbl">About the effort labels</div><p>The effort label is a rough guide: how much code you need beyond what PyTorch Geometric (or NetworkX) already provides, and how heavy the datasets are. A “lighter” paper still makes a strong project if you add a careful analysis: ablations, several datasets, comparison with simple baselines. Venues and datasets listed are the ones used in the original papers. Check the paper itself before you commit.</p></div>
`,
    init(root) {
      const sel = root.querySelector('#pp-topic'), eff = root.querySelector('#pp-effort'), starBtn = root.querySelector('#pp-star');
      const list = root.querySelector('#pp-list'), count = root.querySelector('#pp-count');
      const stars = new Set(MLG.store.get('stars', []));
      let onlyStars = false;
      const topicIds = [...new Set(GROUPS.flatMap(g => g[1].map(p => p[3])))];
      topicIds.forEach(id => { const o = document.createElement('option'); o.value = id; o.textContent = MLG.byId[id] ? (MLG.byId[id].short || MLG.byId[id].title) : id; sel.appendChild(o); });
      function draw() {
        let n = 0, h = '';
        GROUPS.forEach(([gname, papers]) => {
          const ps = papers.filter(p => (!sel.value || p[3] === sel.value) && (!eff.value || p[6] === eff.value) && (!onlyStars || stars.has(p[0])));
          if (!ps.length) return;
          n += ps.length;
          h += `<section class="fig plain" style="gap:0"><div class="figtitle" style="margin-bottom:6px">${gname}</div>` + ps.map(p => {
            const t = MLG.byId[p[3]];
            return `<div class="paper">
              <b>${p[0]}</b>
              <div class="tags">
                <button class="btn ghost${stars.has(p[0]) ? ' on' : ''}" type="button" data-star="${encodeURIComponent(p[0])}" aria-pressed="${stars.has(p[0])}">${stars.has(p[0]) ? '★ shortlisted' : '☆ shortlist'}</button>
                <span class="chip">${EFFORT[p[6]]}</span>
              </div>
              <div class="who">${p[1]} · ${p[2]}</div>
              <div class="note">${p[4]}</div>
              <div class="note" style="font-size:.86rem;color:var(--muted)"><strong>Benchmarks:</strong> ${p[5]}. <strong>Tooling:</strong> ${p[7]}. ${t ? `<strong>Background:</strong> <a href="#${p[3]}">${t.short || t.title}</a>` : ''}</div>
            </div>`;
          }).join('') + '</section>';
        });
        list.innerHTML = h || '<p>No paper matches. Clear the filters or star some papers first.</p>';
        const total = GROUPS.reduce((s, g) => s + g[1].length, 0);
        count.textContent = `${n} of ${total} papers shown · ${stars.size} on your shortlist`;
        list.querySelectorAll('[data-star]').forEach(b => b.addEventListener('click', () => {
          const k = decodeURIComponent(b.dataset.star); stars.has(k) ? stars.delete(k) : stars.add(k); MLG.store.set('stars', [...stars]); draw();
        }));
      }
      sel.addEventListener('change', draw); eff.addEventListener('change', draw);
      starBtn.addEventListener('click', () => { onlyStars = !onlyStars; starBtn.classList.toggle('on', onlyStars); draw(); });
      draw();
    }
  });
})();
