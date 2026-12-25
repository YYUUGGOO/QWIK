# SPDX-License-Identifier: GPL-3.0-or-later
#
# Derived from KH Coder (Koichi Higuchi), plotR/network.pm
#
# The community, centrality and layout steps reimplement the behaviour of
# igraph 0.7.0 (GPL-2+), the version KH Coder ships.
"""Co-occurrence network construction, a Python port of KH Coder's network code.

Only the numerical behaviour of KH Coder's R pipeline (p1.R, p2.R, p3.R)
is reproduced, using NumPy and the Python standard library only.

Status against KH Coder's recorded output (see the compare script):
- build_network, threshold, edge order, weights and MST: match on all cases.
- centrality cnt-b, cnt-d, twomode_c: match on all cases (igraph 0.7 ports).
  cnt-e: matches except one degenerate case (c146, disconnected graph with a
  repeated top eigenvalue; ARPACK's start vector is unseeded in KH Coder).
- communities com-b, com-g, com-r: match on all cases (igraph 0.7 ports).
- initial_layout: exact on 227 cases, exact up to axis mirroring on 12; 54 differ
  on degenerate spectra (LAPACK eigenvector basis, not reproduced) and 6 on
  non-degenerate spectra (4 disconnected networks), not explained.
- layout: Fruchterman-Reingold with KH's pow table (exact for k = 3..150) is exact
  on 174 cases from KH's own start, plus one NaN-equal case; 90 cases differ and
  are not yet explained (see the report). Kamada-Kawai for connected two-mode
  networks is exact on all 34 such cases from KH's start.
- rnorm/runif: R's Mersenne-Twister and inversion rnorm; one normal draw of the
  check differs by one ulp (not explained).
- r_runif(seed, n): R's Mersenne-Twister runif, bit-identical to R.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


class NoEdgesError(ValueError):
    """Raised where KH Coder stops with 'No edges to draw!'."""


_METHODS = ("binary", "Dice", "Simpson", "pearson", "euclid")


@dataclass
class KhNetwork:
    names: list
    nodes: list                 # 0-based matrix row per vertex, igraph vertex order
    edges: list                 # [(row_i, row_j, weight)] igraph get.edgelist order/orientation
    vertex_edges: list          # [(vi, vj, weight)] vertex indices, same order as edges
    threshold: float
    total_nodes: int
    total_edges: int
    frequencies: list
    density: float
    n_variables: int = 0
    mst_only: bool = False
    # internal, used by the other steps
    _n_words: int = 0
    _mst_flags: Optional[list] = field(default=None, repr=False)
    _chkm: Optional[np.ndarray] = field(default=None, repr=False)
    _full_ed: Optional[list] = field(default=None, repr=False)   # edges before the MST step
    _n_vertices: int = 0


# ---------------------------------------------------------------- distances

def _amap_binary(x: np.ndarray) -> np.ndarray:
    """amap::Dist(method='binary'): xor count / or count on non-zero entries."""
    b = (x != 0).astype(np.float64)
    n = b.shape[0]
    d = np.zeros((n, n))
    for i in range(n):
        xor = np.abs(b[i][None, :] - b).sum(axis=1)
        orr = np.maximum(b[i][None, :], b).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            d[i] = xor / orr
    return d


def _amap_pearson(x: np.ndarray) -> np.ndarray:
    """Uncentred cosine distance (amap 'pearson').  The products are summed one
    column at a time from 0.0 (as amap's C loop does, no BLAS), and the cosine
    uses one square root of the product of the two norms."""
    n = x.shape[0]
    num = np.zeros((n, n))
    for k in range(x.shape[1]):
        col = x[:, k]
        num = num + col[:, None] * col[None, :]
    s = np.diag(num).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = num / np.sqrt(s[:, None] * s[None, :])
    d = 1.0 - cos
    np.fill_diagonal(d, 0.0)
    return d


def _amap_euclid(x: np.ndarray) -> np.ndarray:
    # amap's C loop adds the squared differences one column at a time
    # (numpy's sum over an axis would use pairwise summation and round differently)
    acc = np.zeros((x.shape[0], x.shape[0]))
    for k in range(x.shape[1]):
        diff = x[:, k][:, None] - x[:, k][None, :]
        acc = acc + diff * diff
    return np.sqrt(acc)


def _proxy_similarity(x: np.ndarray, method: str) -> np.ndarray:
    """proxy::dist(method='Dice'|'Simpson') as a full similarity matrix.

    proxy treats the two rows as presence/absence vectors:
    a = both present, b = only row i, c = only row j.
    Dice = 2a / (2a + b + c); Simpson = a / min(a + b, a + c).
    """
    p = (x != 0).astype(np.float64)
    a = p @ p.T
    rs = p.sum(axis=1)
    b = rs[:, None] - a
    c = rs[None, :] - a
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "Dice":
            return 2.0 * a / (2.0 * a + b + c)
        return a / np.minimum(a + b, a + c)


# R accumulates sum() and colMeans() in x87 long double (64-bit significand).
# Exact integer arithmetic reproduces it: a value is N * 2**E with N an integer;
# after every addition the running sum is rounded to 64 significant bits
# (round half to even), exactly as R's long double does.

def _ld_round(M, E, sticky=False):
    """Round (M + sticky) * 2**E (M >= 0) to a 64-bit significand. Returns (q, E2)."""
    if M == 0:
        return 0, 0
    b = M.bit_length()
    if b <= 64 and not sticky:
        return M, E
    sh = b - 64
    q = M >> sh
    r = M & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if r > half or (r == half and (sticky or (q & 1))):
        q += 1
    if q == 1 << 64:
        q >>= 1
        sh += 1
    return q, E + sh


def _ld_from_double(a: float):
    num, den = a.as_integer_ratio()           # den is a power of two
    return num, -(den.bit_length() - 1)


def _ld_sum(values) -> tuple:
    """R's long double sum(): sequential, rounded to 64 bits after each addition.
    Returns (N, E) with value N * 2**E (N signed)."""
    SN, SE = 0, 0
    for a in values:
        aN, aE = _ld_from_double(a)
        if aN == 0:
            continue
        if SN == 0:
            SN, SE = aN, aE
            continue
        E = min(SE, aE)
        N = (SN << (SE - E)) + (aN << (aE - E))
        q, E2 = _ld_round(abs(N), E)
        SN, SE = (q if N > 0 else -q), E2
    return SN, SE


def _ld_div_to_double(N: int, E: int, n: int) -> float:
    """double(round64(N * 2**E / n)): R's long double quotient, then cast to double."""
    if N == 0:
        return 0.0
    M = abs(N)
    s = max(0, 66 + n.bit_length() - M.bit_length() + 1)
    Q, R = divmod(M << s, n)
    q, E2 = _ld_round(Q, E - s, sticky=R != 0)
    v = math.ldexp(float(q), E2)
    return -v if N < 0 else v


def _ld_to_double(N: int, E: int) -> float:
    return math.ldexp(float(N), E) if N else 0.0


def _r_scale_rows(x: np.ndarray) -> np.ndarray:
    """t(scale(t(x))): centre each row by its long double mean and divide by its
    sd (long double sum of squares, n - 1), as R's scale() does."""
    n = x.shape[1]
    mean = np.empty(x.shape[0])
    sd = np.empty(x.shape[0])
    for i, r in enumerate(x.tolist()):
        N, E = _ld_sum(r)
        m = _ld_div_to_double(N, E, n)
        mean[i] = m
    c = x - mean[:, None]
    for i, r in enumerate(c.tolist()):
        N, E = _ld_sum([a * a for a in r])
        sd[i] = math.sqrt(_ld_to_double(N, E) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return c / sd[:, None]


# ---------------------------------------------------------------- quantile

def _quantile7(values: Sequence[float], prob: float) -> float:
    """R quantile(type = 7) as in quantile.default."""
    x = sorted(values)
    n = len(x)
    index = 1.0 + max(n - 1, 0) * prob
    lo = math.floor(index)
    hi = math.ceil(index)
    qs = x[lo - 1]
    if index > lo and x[hi - 1] != qs:
        h = index - lo
        qs = (1 - h) * qs + h * x[hi - 1]
    return qs


# ---------------------------------------------------------------- build

def build_network(matrix, names, doc_lengths=None, method="binary", edges=60,
                  threshold=None, mst_only=False, n_variables=0, standardize=True) -> KhNetwork:
    """Port of p1.R: co-occurrence matrix -> thresholded igraph-like network."""
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {_METHODS}")
    d = np.array(matrix, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError("matrix must be two-dimensional (words x documents)")
    nrow_all = d.shape[0]
    if len(names) != nrow_all:
        raise ValueError("names must have one entry per matrix row")
    if not (0 <= n_variables <= nrow_all):
        raise ValueError("n_variables out of range")
    n_words = nrow_all - n_variables
    if n_words < 0:
        raise ValueError("bad n_variables")
    if nrow_all < 2:
        raise NoEdgesError("No edges to draw!")

    freq = d.sum(axis=1)

    # doc length normalisation (x1000) for pearson / euclid only
    if doc_lengths is not None and method not in ("binary", "Dice", "Simpson"):
        leng = np.asarray(doc_lengths, dtype=np.float64).copy()
        leng[leng == 0] = 1.0
        d = (d / leng[None, :]) * 1000.0

    if method == "euclid":
        d = _r_scale_rows(d)

    if method == "binary":
        dist = _amap_binary(d)
        d = 1.0 - dist
    elif method in ("Dice", "Simpson"):
        sim = _proxy_similarity(d, method)
        dist = 1.0 - sim
        d = 1.0 - dist
    elif method == "pearson":
        d = 1.0 - _amap_pearson(d)
    else:  # euclid
        dist = _amap_euclid(d)
        with np.errstate(invalid="ignore"):
            d = np.nanmax(dist) - dist
            d = d / np.nanmax(d)

    twomode = n_variables > 0
    chkm = None
    if twomode:
        d = d.copy()
        d[:n_words, :] = 0.0
        if standardize:
            std = d[n_words:, :n_words].copy()
            chkm = std.copy()
            # scale(t(std), center=TRUE, scale=FALSE) -> centre each variable's column
            # colMeans of t(std) in long double: one mean per variable (row of std)
            nw = std.shape[1]
            cm = np.empty(std.shape[0])
            for v, row in enumerate(std.tolist()):
                N, E = _ld_sum(row)
                cm[v] = _ld_div_to_double(N, E, nw)
            std = std - cm[:, None]
            nz = chkm[chkm != 0]
            std_range = chkm.max() - nz.min()
            std = std - std.min()
            std = std / std.max()
            std = std * std_range
            std = std + nz.min()
            std[chkm == 0] = 0.0
            d[n_words:, :n_words] = std

    # graph.adjacency(mode = "lower", weighted = TRUE, diag = FALSE)
    nv = d.shape[0]
    el = []   # (row_a, row_b, weight, weight_backup) with row_a < row_b
    for i in range(nv):
        for j in range(i):
            w = d[i, j]
            if w != 0 and not math.isnan(w):
                wb = w
                if chkm is not None and i >= n_words and j < n_words:
                    wb = chkm[i - n_words, j]
                el.append((j, i, float(w), float(wb)))
    total_edges = len(el)
    if total_edges == 0:
        raise NoEdgesError("No edges to draw!")

    if threshold is None:
        if edges > total_edges:
            edges = total_edges
        th = _quantile7([e[2] for e in el], 1 - edges / total_edges)
    else:
        th = float(threshold)

    el2 = [e for e in el if e[2] >= th]
    if not el2:
        raise NoEdgesError("No edges to draw!")

    # graph.edgelist: vertex ids by first appearance in t(el)
    vid = {}
    nodes = []
    for a, b, _, _ in el2:
        for r in (a, b):
            if r not in vid:
                vid[r] = len(nodes)
                nodes.append(r)
    if len(nodes) < 2:
        raise NoEdgesError("No edges to draw!")

    # igraph stores undirected edges with the smaller vertex index first
    ed = []
    for a, b, _, wb in el2:
        va, vb = vid[a], vid[b]
        if va > vb:
            va, vb = vb, va
        ed.append((va, vb, wb))

    net = KhNetwork(
        names=list(names),
        nodes=nodes,
        edges=[(nodes[a], nodes[b], w) for a, b, w in ed],
        vertex_edges=ed,
        threshold=th,
        total_nodes=nrow_all,
        total_edges=total_edges,
        frequencies=[float(x) for x in freq],
        density=total_edges / (nrow_all * (nrow_all - 1) / 2) if nrow_all > 1 else 0.0,
        n_variables=n_variables,
        mst_only=bool(mst_only),
        _n_words=n_words,
        _chkm=chkm,
        _full_ed=list(ed),
        _n_vertices=len(nodes),
    )
    if mst_only:
        mst_idx = _prim_mst(len(nodes), ed)
        mst_idx = sorted(mst_idx)  # igraph keeps the original edge order
        net.vertex_edges = [ed[i] for i in mst_idx]
        net.edges = [(nodes[a], nodes[b], w) for a, b, w in net.vertex_edges]
    return net


class _IndHeap:
    """igraph's d_indheap (max-heap on values, ties swap on shift-up)."""

    def __init__(self):
        self.v = []   # values
        self.i = []   # payload (edge id)

    def push(self, val, idx):
        self.v.append(val)
        self.i.append(idx)
        self._shift_up(len(self.v) - 1)

    def _swap(self, a, b):
        self.v[a], self.v[b] = self.v[b], self.v[a]
        self.i[a], self.i[b] = self.i[b], self.i[a]

    def _shift_up(self, e):
        while e != 0:
            par = (e + 1) // 2 - 1
            if self.v[e] < self.v[par]:
                break
            self._swap(e, par)
            e = par

    def _sink(self, head):
        size = len(self.v)
        while True:
            left = (head + 1) * 2 - 1
            right = (head + 1) * 2
            if left >= size:
                return
            if right == size or self.v[left] >= self.v[right]:
                if self.v[head] < self.v[left]:
                    self._swap(head, left)
                    head = left
                    continue
                return
            if self.v[head] < self.v[right]:
                self._swap(head, right)
                head = right
                continue
            return

    def pop(self):
        top = self.i[0]
        last = len(self.v) - 1
        self.v[0] = self.v[last]
        self.i[0] = self.i[last]
        self.v.pop()
        self.i.pop()
        if self.v:
            self._sink(0)
        return top

    def empty(self):
        return not self.v


def _prim_mst(nv, ed, weights=None):
    """Prim's algorithm as in igraph 0.7 (igraph_minimum_spanning_tree_prim).

    ed: [(va, vb, w)] with vertex indices; the cost is 1 - w.
    Returns the chosen edge ids in the order they were added.
    """
    if weights is None:
        weights = [1.0 - w for _, _, w in ed]
    inc = [[] for _ in range(nv)]
    for eid, (a, b, _) in enumerate(ed):
        inc[a].append((b, eid))
        inc[b].append((a, eid))
    for lst in inc:
        lst.sort()
    added = [False] * nv
    done = [False] * nv
    chosen = []
    heap = _IndHeap()
    for start in range(nv):
        if done[start]:
            continue
        done[start] = True
        for other, eid in inc[start]:
            if not done[other]:
                heap.push(-weights[eid], eid)
        # note: candidate edges carry their start vertex through the eid
        while not heap.empty():
            eid = heap.pop()
            a, b, _ = ed[eid]
            # the vertex that is not yet in the tree
            if done[a] and done[b]:
                continue
            to = b if done[a] else a
            if done[to]:
                continue
            done[to] = True
            chosen.append(eid)
            for other, e2 in inc[to]:
                if not done[other]:
                    heap.push(-weights[e2], e2)
    return chosen


def mst_flags(net: KhNetwork):
    """One flag per edge of net: whether it belongs to the minimum spanning tree."""
    if net.mst_only:
        return [True] * len(net.vertex_edges)
    chosen = set(_prim_mst(net._n_vertices, net._full_ed))
    return [i in chosen for i in range(len(net._full_ed))]


# ---------------------------------------------------------------- centrality

def _adjacency_lists(net: KhNetwork):
    n = len(net.nodes)
    adj = [[] for _ in range(n)]
    for eid, (a, b, w) in enumerate(net.vertex_edges):
        adj[a].append((b, w, eid))
        adj[b].append((a, w, eid))
    return n, adj


def _betweenness_brandes(n, adj):
    """Plain Brandes' algorithm (kept for reference; superseded by _betweenness_weighted)."""
    import heapq
    eps = 1e-10
    cb = [0.0] * n
    for s in range(n):
        stack = []
        pred = [[] for _ in range(n)]
        sigma = [0.0] * n
        sigma[s] = 1.0
        dist = [None] * n
        seen = [False] * n
        dist[s] = 0.0
        heap = [(0.0, s)]
        while heap:
            d, v = heapq.heappop(heap)
            if seen[v]:
                continue
            seen[v] = True
            stack.append(v)
            for u, w, _ in adj[v]:
                if seen[u]:
                    continue
                nd = d + w
                if dist[u] is None or nd < dist[u] and abs(nd - dist[u]) > eps * max(abs(nd), abs(dist[u])):
                    dist[u] = nd
                    sigma[u] = sigma[v]
                    pred[u] = [v]
                    heapq.heappush(heap, (nd, u))
                elif abs(nd - dist[u]) <= eps * max(abs(nd), abs(dist[u])):
                    sigma[u] += sigma[v]
                    pred[u].append(v)
        delta = [0.0] * n
        while stack:
            w_ = stack.pop()
            for v in pred[w_]:
                delta[v] += sigma[v] / sigma[w_] * (1.0 + delta[w_])
            if w_ != s:
                cb[w_] += delta[w_]
    return [x / 2.0 for x in cb]


def centrality(net: KhNetwork, measure: str):
    """Vertex centrality per vertex, in igraph vertex order."""
    if measure not in ("cnt-b", "cnt-d", "cnt-e", "twomode_c"):
        raise ValueError(f"unknown centrality measure {measure!r}")
    n, adj = _adjacency_lists(net)
    if measure == "cnt-b":
        return _betweenness_weighted(n, adj)
    if measure in ("cnt-d", "twomode_c"):
        return [len(adj[v]) for v in range(n)]
    # eigenvector centrality on the weighted adjacency, scaled so max = 1
    A = np.zeros((n, n))
    for a, b, w in net.vertex_edges:
        A[a, b] = w
        A[b, a] = w
    vals, vecs = np.linalg.eigh(A)
    v = vecs[:, int(np.argmax(vals))]
    if v.sum() < 0:
        v = -v
    v = v / np.abs(v).max()
    return [float(x) for x in v]
class _TwoWayHeap:
    """Port of igraph 0.7 heap.c igraph_2wheap_t (max-heap with index map)."""

    def __init__(self, n):
        self.data = []
        self.index = []
        self.index2 = [0] * n  # 0 absent, 1 deactivated, pos + 2 present

    def _switch(self, e1, e2):
        if e1 != e2:
            d, ix = self.data, self.index
            d[e1], d[e2] = d[e2], d[e1]
            t1, t2 = ix[e1], ix[e2]
            self.index2[t1] = e2 + 2
            self.index2[t2] = e1 + 2
            ix[e1], ix[e2] = t2, t1

    def _shift_up(self, elem):
        d = self.data
        while True:
            if elem == 0 or d[elem] < d[(elem - 1) // 2]:
                return
            parent = (elem - 1) // 2
            self._switch(elem, parent)
            elem = parent

    def _sink(self, head):
        d = self.data
        size = len(d)
        while True:
            left = 2 * head + 1
            if left >= size:
                return
            right = left + 1
            if right == size or d[left] >= d[right]:
                if d[head] < d[left]:
                    self._switch(head, left)
                    head = left
                    continue
                return
            if d[head] < d[right]:
                self._switch(head, right)
                head = right
                continue
            return

    def push_with_index(self, idx, elem):
        size = len(self.data)
        self.data.append(elem)
        self.index.append(idx)
        self.index2[idx] = size + 2
        self._shift_up(size)

    def max_index(self):
        return self.index[0]

    def delete_max(self):
        tmp = self.data[0]
        tmpidx = self.index[0]
        self._switch(0, len(self.data) - 1)
        self.data.pop()
        self.index.pop()
        self.index2[tmpidx] = 0
        self._sink(0)
        return tmp

    def modify(self, idx, elem):
        pos = self.index2[idx] - 2
        self.data[pos] = elem
        self._sink(pos)
        self._shift_up(pos)


def _betweenness_weighted(n, adj):
    """Weighted betweenness exactly as igraph 0.7 centrality.c
    (igraph_i_betweenness_estimate_weighted): distances carry a +1.0 offset,
    ties are tested in doubles as altdist == curdist-1, and the pop order is
    that of igraph's 2-way heap. Output is halved (undirected)."""
    res = [0.0] * n
    # igraph's incidence list is ordered by neighbour id (ties by edge id)
    adj = [sorted(a, key=lambda t: (t[0], t[2])) for a in adj]
    for source in range(n):
        Q = _TwoWayHeap(n)
        dist = [0.0] * n
        nrgeo = [0.0] * n
        tmpscore = [0.0] * n
        fathers = [[] for _ in range(n)]
        stack = []
        Q.push_with_index(source, 0.0)
        dist[source] = 1.0
        nrgeo[source] = 1.0
        while Q.data:
            minnei = Q.max_index()
            mindist = -Q.delete_max()
            stack.append(minnei)
            for to, w, _ in adj[minnei]:
                altdist = mindist + w
                curdist = dist[to]
                if curdist == 0:
                    fathers[to] = [minnei]
                    nrgeo[to] = nrgeo[minnei]
                    dist[to] = altdist + 1.0
                    Q.push_with_index(to, -altdist)
                elif altdist < curdist - 1:
                    fathers[to] = [minnei]
                    nrgeo[to] = nrgeo[minnei]
                    dist[to] = altdist + 1.0
                    Q.modify(to, -altdist)
                elif altdist == curdist - 1:
                    fathers[to].append(minnei)
                    nrgeo[to] += nrgeo[minnei]
        while stack:
            w = stack.pop()
            for f in fathers[w]:
                tmpscore[f] += nrgeo[f] / nrgeo[w] * (1 + tmpscore[w])
            if w != source:
                res[w] += tmpscore[w]
            tmpscore[w] = 0.0
            dist[w] = 0.0
            nrgeo[w] = 0.0
            fathers[w] = []
    return [x / 2.0 for x in res]


def _eb_scores(n, edges, inc_t):
    """Weighted edge betweenness of the edges still in the incidence lists `inc`,
    as igraph 0.7 community.c igraph_community_edge_betweenness (weighted branch).
    The two-way heap of igraph (heap.c) is inlined here: same sift rules, same
    swaps, so the visiting order and every floating-point sum are unchanged."""
    m = len(edges)
    eb = [0.0] * m
    for source in range(n):
        hd = []          # heap data
        hi = []          # heap index (vertex per slot)
        i2 = [0] * n     # vertex -> slot + 2 (0 absent)
        dist = [0.0] * n
        nrgeo = [0.0] * n
        tmpscore = [0.0] * n
        fathers = [[] for _ in range(n)]
        stack = []
        # push source with key 0.0
        hd.append(0.0); hi.append(source); i2[source] = 2
        dist[source] = 1.0
        nrgeo[source] = 1.0
        while hd:
            minnei = hi[0]
            # ---- delete_max (heap.c: switch(0, last), pop, sink(0))
            mindist = -hd[0]
            last = len(hd) - 1
            if last:
                # switch(0, last)
                hd[0], hd[last] = hd[last], hd[0]
                t1, t2 = hi[0], hi[last]
                i2[t1] = last + 2
                i2[t2] = 2
                hi[0], hi[last] = t2, t1
            hd.pop(); hi.pop()
            i2[minnei] = 0
            size = last
            head = 0
            while True:
                left = 2 * head + 1
                if left >= size:
                    break
                right = left + 1
                if right == size or hd[left] >= hd[right]:
                    if hd[head] < hd[left]:
                        e1, e2 = head, left
                        hd[e1], hd[e2] = hd[e2], hd[e1]
                        t1, t2 = hi[e1], hi[e2]
                        i2[t1] = e2 + 2
                        i2[t2] = e1 + 2
                        hi[e1], hi[e2] = t2, t1
                        head = left
                        continue
                    break
                if hd[head] < hd[right]:
                    e1, e2 = head, right
                    hd[e1], hd[e2] = hd[e2], hd[e1]
                    t1, t2 = hi[e1], hi[e2]
                    i2[t1] = e2 + 2
                    i2[t2] = e1 + 2
                    hi[e1], hi[e2] = t2, t1
                    head = right
                    continue
                break
            stack.append(minnei)
            for edge, to, w in inc_t[minnei]:
                altdist = mindist + w
                curdist = dist[to]
                if curdist == 0:
                    fathers[to] = [edge]
                    nrgeo[to] = nrgeo[minnei]
                    dist[to] = altdist + 1.0
                    # push_with_index(to, -altdist)
                    size = len(hd)
                    hd.append(-altdist); hi.append(to); i2[to] = size + 2
                    elem = size
                    pos = size
                    kind = 1                       # shift_up from pos
                elif altdist < curdist - 1:
                    fathers[to] = [edge]
                    nrgeo[to] = nrgeo[minnei]
                    dist[to] = altdist + 1.0
                    # modify(to, -altdist): set, sink, shift_up at original slot
                    pos = i2[to] - 2
                    hd[pos] = -altdist
                    head = pos
                    size = len(hd)
                    while True:
                        left = 2 * head + 1
                        if left >= size:
                            break
                        right = left + 1
                        if right == size or hd[left] >= hd[right]:
                            if hd[head] < hd[left]:
                                e1, e2 = head, left
                                hd[e1], hd[e2] = hd[e2], hd[e1]
                                t1, t2 = hi[e1], hi[e2]
                                i2[t1] = e2 + 2
                                i2[t2] = e1 + 2
                                hi[e1], hi[e2] = t2, t1
                                head = left
                                continue
                            break
                        if hd[head] < hd[right]:
                            e1, e2 = head, right
                            hd[e1], hd[e2] = hd[e2], hd[e1]
                            t1, t2 = hi[e1], hi[e2]
                            i2[t1] = e2 + 2
                            i2[t2] = e1 + 2
                            hi[e1], hi[e2] = t2, t1
                            head = right
                            continue
                        break
                    elem = pos
                    kind = 1
                elif altdist == curdist - 1:
                    fathers[to].append(edge)
                    nrgeo[to] += nrgeo[minnei]
                    continue
                else:
                    continue
                # shift_up(elem) (heap.c): move up while greater than parent
                while elem:
                    parent = (elem - 1) // 2
                    if hd[elem] < hd[parent]:
                        break
                    e1, e2 = elem, parent
                    hd[e1], hd[e2] = hd[e2], hd[e1]
                    t1, t2 = hi[e1], hi[e2]
                    i2[t1] = e2 + 2
                    i2[t2] = e1 + 2
                    hi[e1], hi[e2] = t2, t1
                    elem = parent
        while stack:
            w_ = stack.pop()
            for fedge in fathers[w_]:
                a, b, _ = edges[fedge]
                nb = b if a == w_ else a
                val = (tmpscore[w_] + 1) * nrgeo[nb] / nrgeo[w_]
                tmpscore[nb] += val
                eb[fedge] += val
            tmpscore[w_] = 0.0
            dist[w_] = 0.0
            nrgeo[w_] = 0.0
            fathers[w_] = []
    return eb


def _eb_removal_order(n, edges):
    """Edge removal order of igraph_community_edge_betweenness. The incidence
    lists start sorted by neighbour id, and each removal moves the last entry
    into the removed slot (igraph_vector_search / pop_back), which changes the
    exploration order of later iterations. Ties go to the first maximum."""
    m = len(edges)
    inc = [[] for _ in range(n)]
    for eid, (a, b, _) in enumerate(edges):
        inc[a].append(eid)
        inc[b].append(eid)
    for v in range(n):
        inc[v].sort(key=lambda e: (edges[e][0] + edges[e][1] - v, e))
    # (edge, neighbour, weight) per incidence entry, kept in step with inc
    inc_t = [[(e, (edges[e][1] if edges[e][0] == v else edges[e][0]), edges[e][2])
              for e in inc[v]] for v in range(n)]
    passive = [False] * m
    removed = []
    for _ in range(m):
        eb = _eb_scores(n, edges, inc_t)
        which = 0
        while passive[which]:
            which += 1
        best = eb[which]
        for i in range(which + 1, m):
            if not passive[i] and eb[i] > best:
                best = eb[i]
                which = i
        removed.append(which)
        passive[which] = True
        a, b, _ = edges[which]
        for v in (b, a):
            lst = inc[v]
            tl = inc_t[v]
            pos = lst.index(which)
            lst[pos] = lst[-1]
            lst.pop()
            tl[pos] = tl[-1]
            tl.pop()
    return removed


class _FGPair:
    """igraph_i_fastgreedy_commpair: a directed half of an edge between two communities."""
    __slots__ = ("first", "second", "dq", "opp")

    def __init__(self, first, second, dq):
        self.first = first
        self.second = second
        self.dq = dq      # one-element list shared with the opposite half
        self.opp = None


class _FGComm:
    __slots__ = ("id", "size", "neis", "maxdq")

    def __init__(self, cid):
        self.id = cid
        self.size = 1
        self.neis = []
        self.maxdq = None


class _FastGreedy:
    """Port of igraph 0.7 fast_community.c (fastgreedy). The heap keeps stale
    slots exactly like the C code (sift_up can touch the slot just past the end)."""

    def __init__(self, n):
        self.n = n
        self.comms = [_FGComm(i) for i in range(n)]
        self.H = [0] * n          # heap of community indices
        self.HI = [-1] * n        # heap position per community (-1 = not in heap)
        self.nc = 0               # live heap size

    def dq(self, c):
        return self.comms[c].maxdq.dq[0]

    def _swap_heap(self, p, q):
        H, HI = self.H, self.HI
        c1, c2 = H[q], H[p]
        H[p], H[q] = H[q], H[p]
        HI[c1], HI[c2] = HI[c2], HI[c1]

    def sift_up(self, root):
        while root > 0:
            parent = (root - 1) // 2
            if self.dq(self.H[parent]) < self.dq(self.H[root]):
                self._swap_heap(parent, root)
                root = parent
            else:
                break

    def sift_down(self, root):
        H = self.H
        while root * 2 + 1 < self.nc:
            child = root * 2 + 1
            if child + 1 < self.nc and self.dq(H[child]) < self.dq(H[child + 1]):
                child += 1
            if self.dq(H[root]) < self.dq(H[child]):
                self._swap_heap(root, child)
                root = child
            else:
                break

    def build_heap(self):
        for i in range(self.nc // 2 - 1, -1, -1):
            self.sift_down(i)

    def rescan_max(self, c):
        comm = self.comms[c]
        if not comm.neis:
            comm.maxdq = None
            return
        best = comm.neis[0]
        for p in comm.neis[1:]:
            if p.dq[0] > best.dq[0]:
                best = p
        comm.maxdq = best

    def list_remove(self, idx):
        H, HI = self.H, self.HI
        last = H[self.nc - 1]
        HI[last] = idx
        cur = H[idx]
        HI[cur] = -1
        old = self.dq(cur)
        H[idx] = H[self.nc - 1]
        self.nc -= 1
        if old > self.dq(H[idx]):
            self.sift_down(idx)
        else:
            self.sift_up(idx)

    def list_remove2(self, idx, comm):
        H, HI = self.H, self.HI
        if idx == self.nc - 1:
            HI[comm] = -1
            self.nc -= 1
            return
        HI[H[self.nc - 1]] = idx
        HI[comm] = -1
        H[idx] = H[self.nc - 1]
        self.nc -= 1
        for i in range(self.nc // 2 - 1, -1, -1):
            self.sift_down(i)

    def remove_nei(self, c, k):
        comm = self.comms[c]
        found = None
        for i, p in enumerate(comm.neis):
            if p.second == k:
                found = i
                break
        if found is None:
            return
        rescan = comm.maxdq is comm.neis[found]
        olddq = comm.maxdq.dq[0]
        comm.neis.pop(found)
        if rescan:
            self.rescan_max(c)
            i = self.HI[c]
            if comm.maxdq is not None:
                if comm.maxdq.dq[0] > olddq:
                    self.sift_up(i)
                else:
                    self.sift_down(i)
            else:
                self.list_remove2(i, c)

    def update_dq(self, p, newdq):
        to, frm = p.first, p.second
        comm_to, comm_from = self.comms[to], self.comms[frm]
        if comm_to.maxdq is p and newdq >= p.dq[0]:
            p.dq[0] = newdq
            self.sift_up(self.HI[to])
            if comm_from.maxdq is not p.opp:
                if comm_from.maxdq.dq[0] < newdq:
                    comm_from.maxdq = p.opp
                    self.sift_up(self.HI[frm])
            else:
                self.sift_up(self.HI[frm])
            return
        if comm_to.maxdq is not p and newdq <= comm_to.maxdq.dq[0]:
            olddq = p.dq[0]
            p.dq[0] = newdq
            if comm_from.maxdq is p.opp:
                if olddq > newdq:
                    self.rescan_max(frm)
                    self.sift_down(self.HI[frm])
                else:
                    self.sift_up(self.HI[frm])
            return
        # case 1 (maximum decreased) or case 2 (non-maximum increased past the maximum)
        p.dq[0] = newdq
        if comm_to.maxdq is not p:
            comm_to.maxdq = p
            self.sift_up(self.HI[to])
            if comm_from.maxdq is not p.opp:
                if comm_from.maxdq.dq[0] < newdq:
                    comm_from.maxdq = p.opp
                    self.sift_up(self.HI[frm])
            else:
                self.sift_up(self.HI[frm])
        else:
            self.rescan_max(to)
            self.sift_down(self.HI[to])
            if comm_from.maxdq is p.opp:
                self.rescan_max(frm)
                self.sift_down(self.HI[frm])


def _fastgreedy_merges(n, ed):
    """CNM greedy modularity, port of igraph 0.7 igraph_community_fastgreedy with
    weights. Returns merges as (id, id) pairs, igraph numbering."""
    fg = _FastGreedy(n)
    comms = fg.comms
    deg = [0.0] * n
    ws = 0.0
    for a, b, w in ed:                 # igraph: sequential sums in edge order
        deg[a] += w
        deg[b] += w
        ws += w
    loop_sum = 0.0
    pairs_of = [[] for _ in range(n)]
    for a, b, w in ed:
        frm, to = (a, b) if a < b else (b, a)
        if frm == to:
            loop_sum += 2 * w
            continue
        val = 2 * (w / (ws * 2.0) - deg[frm] * deg[to] / (4.0 * ws * ws))
        box = [val]
        p1 = _FGPair(frm, to, box)
        p2 = _FGPair(to, frm, box)
        p1.opp, p2.opp = p2, p1
        comms[frm].neis.append(p1)
        comms[to].neis.append(p2)
        if comms[frm].maxdq is None or comms[frm].maxdq.dq[0] < p1.dq[0]:
            comms[frm].maxdq = p1
        if comms[to].maxdq is None or comms[to].maxdq.dq[0] < p2.dq[0]:
            comms[to].maxdq = p2
    j = 0
    for i in range(n):
        comms[i].neis.sort(key=lambda p: p.second)
        if comms[i].maxdq is not None:
            fg.H[j] = i
            fg.HI[i] = j
            j += 1
        else:
            fg.HI[i] = -1
    fg.nc = j
    q = 2.0 * ws
    if q != 0:
        factor = 1.0 / q
        for i in range(n):
            deg[i] = deg[i] * factor
        q = loop_sum / q
        for i in range(n):
            q -= deg[i] * deg[i]
    fg.build_heap()

    merges = []
    total = n - 1
    joins = 0
    while joins < total:
        if fg.nc == 0:
            break
        top = fg.H[0]
        if comms[top].maxdq is None:
            break
        to = comms[top].maxdq.second
        frm = comms[top].maxdq.first
        q += comms[top].maxdq.dq[0]
        nto = len(comms[to].neis)
        mfrom = len(comms[frm].neis)
        i = jj = 0
        while i < nto and jj < mfrom:
            p1 = comms[to].neis[i]
            p2 = comms[frm].neis[jj]
            if p1.second < p2.second:
                if p1.second != frm:
                    fg.update_dq(p1, p1.dq[0] - 2 * deg[frm] * deg[p1.second])
                i += 1
            elif p1.second == p2.second:
                fg.update_dq(p1, p1.dq[0] + p2.dq[0])
                fg.remove_nei(p1.second, frm)
                i += 1
                jj += 1
            else:
                if p2.second != to:
                    p2.opp.second = to
                    comms[p2.second].neis.sort(key=lambda p: p.second)
                    p2.first = to
                    comms[to].neis.insert(i, p2)
                    nto += 1
                    i += 1
                    if p2.dq[0] > comms[to].maxdq.dq[0]:
                        comms[to].maxdq = p2
                        fg.sift_up(fg.HI[to])
                    fg.update_dq(p2, p2.dq[0] - 2 * deg[to] * deg[p2.second])
                jj += 1
        while i < nto:
            p1 = comms[to].neis[i]
            if p1.second != frm:
                fg.update_dq(p1, p1.dq[0] - 2 * deg[frm] * deg[p1.second])
            i += 1
        while jj < mfrom:
            p2 = comms[frm].neis[jj]
            if to == p2.second:
                jj += 1
                continue
            p2.opp.second = to
            comms[p2.second].neis.sort(key=lambda p: p.second)
            p2.first = to
            comms[to].neis.append(p2)
            if p2.dq[0] > comms[to].maxdq.dq[0]:
                comms[to].maxdq = p2
                fg.sift_up(fg.HI[to])
            fg.update_dq(p2, p2.dq[0] - 2 * deg[to] * deg[p2.second])
            jj += 1
        if fg.nc > 2:
            fg.remove_nei(to, frm)
            fg.list_remove(fg.HI[frm])
        comms[frm].maxdq = None
        comms[to].size += comms[frm].size
        comms[frm].size = 0
        merges.append((comms[to].id, comms[frm].id))
        comms[to].id = n + joins
        deg[to] += deg[frm]
        deg[frm] = 0.0
        comms[frm].neis = []
        joins += 1
    return merges




# ---------------------------------------------------------------- communities

def _community_to_membership(n, merges, steps):
    """igraph community_to_membership: 1-based membership after `steps` merges."""
    own = [0] * len(merges)
    member = [0] * n
    found = 0
    for i in range(steps - 1, -1, -1):
        c1, c2 = merges[i]
        if own[i] == 0:
            found += 1
            own[i] = found
        cid = own[i]
        for c in (c1, c2):
            if c < n:
                member[c] = cid
            else:
                own[c - n] = cid
    for v in range(n):
        if member[v] == 0:
            found += 1
            member[v] = found
    return member


def _merge_step(n, merges):
    """KH Coder's merge_step(): the number of merges to keep."""
    rows = len(merges)
    for i in range(1, rows + 1):
        sizes = Counter(_community_to_membership(n, merges, i))
        num_max = max(sizes.values())
        num_alone = sum(v for v in sizes.values() if v == 1)
        num_cls = sum(1 for v in sizes.values() if v > 1)
        if num_max / n >= 0.225 and num_max > num_alone and num_cls < 12:
            return i
        if num_max / n >= 0.4:
            return i - 1
    return rows


def _fastgreedy_membership(n, ed):
    merges = _fastgreedy_merges(n, ed)
    steps = _merge_step(n, merges)
    return _community_to_membership(n, merges, steps)


def _eb_merges(n, edges, removed):
    """igraph community_eb_get_merges: replay removals backwards, joining components."""
    parent = list(range(n))
    cid = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = []
    for eid in reversed(removed):
        a, b, _ = edges[eid]
        ra, rb = find(a), find(b)
        if ra != rb:
            merges.append((cid[ra], cid[rb]))
            parent[rb] = ra
            cid[ra] = n + len(merges) - 1
    return merges


def communities(net: KhNetwork, method: str):
    """Community membership (1-based, KH Coder numbering) for com-b, com-g, com-r."""
    if method not in ("com-b", "com-g", "com-r"):
        raise ValueError(f"unknown community method {method!r}")
    n = len(net.nodes)
    if method == "com-g":
        return _fastgreedy_membership(n, net.vertex_edges)
    if method == "com-r":
        return _walktrap_membership(n, net.vertex_edges)
    if method == "com-b":
        removed = _eb_removal_order(n, net.vertex_edges)
        merges = _eb_merges(n, net.vertex_edges, removed)
        return _community_to_membership(n, merges, _merge_step(n, merges))
    raise NotImplementedError(method)
# ---------------------------------------------------------------- walktrap

def _f32(x):
    """Round a double to the nearest float32 (C++ `float` storage)."""
    return float(np.float32(x))


class _WNeighbour:
    """walktrap Neighbor: a pair of communities with its delta sigma."""
    __slots__ = ("c1", "c2", "ds", "w", "exact", "hi")

    def __init__(self, c1, c2, ds, w, exact):
        self.c1, self.c2, self.ds, self.w, self.exact = c1, c2, ds, w, exact
        self.hi = -1

    def other(self, c):
        return self.c2 if self.c1 == c else self.c1


class _WHeap:
    """walktrap Neighbor_heap (heap.cpp): 0-based array, children 2i and 2i+1."""

    def __init__(self):
        self.H = []
        self.size = 0

    def _swap(self, a, b):
        H = self.H
        na, nb_ = H[a], H[b]
        H[a], H[b] = nb_, na
        nb_.hi = a
        na.hi = b

    def move_up(self, index):
        H = self.H
        while H[index // 2].ds > H[index].ds:
            self._swap(index, index // 2)
            index = index // 2

    def move_down(self, index):
        H = self.H
        while True:
            mn = index
            if 2 * index < self.size and H[2 * index].ds < H[mn].ds:
                mn = 2 * index
            if 2 * index + 1 < self.size and H[2 * index + 1].ds < H[mn].ds:
                mn = 2 * index + 1
            if mn != index:
                self._swap(index, mn)
                index = mn
            else:
                break

    def add(self, N):
        if self.size >= 10 ** 9:
            return
        N.hi = self.size
        if self.size < len(self.H):
            self.H[self.size] = N
        else:
            self.H.append(N)
        self.size += 1
        self.move_up(N.hi)

    def remove(self, N):
        if N.hi == -1 or self.size == 0:
            return
        self.size -= 1
        last = self.H[self.size]
        self.H[N.hi] = last
        last.hi = N.hi
        self.move_up(last.hi)
        self.move_down(last.hi)
        N.hi = -1

    def update(self, N):
        if N.hi == -1:
            return
        self.move_up(N.hi)
        self.move_down(N.hi)

    def first(self):
        return self.H[0] if self.size else None


def _walktrap_merges(n, ed, steps=4):
    """walktrap as in igraph 0.7 (walktrap.cpp, walktrap_communities.cpp, walktrap_graph.cpp),
    with float32 storage and float32 arithmetic where the C++ uses float.
    Returns (merges, modularity): merges as (community, community) with
    community ids n+k for the k-th merge; modularity[k] after k merges, length n."""
    F = _f32
    # ---- graph conversion (walktrap_graph.cpp convert_from_igraph)
    el = []
    for a, b, w in ed:
        v1, v2 = (a, b) if a >= b else (b, a)   # igraph stores the larger id as "from"
        el.append((v1, v2, F(w)))
    tot = [0.0] * n
    deg = [0] * n
    Gt = 0.0
    for v1, v2, w in el:
        deg[v1] += 1
        deg[v2] += 1
        tot[v1] = F(tot[v1] + w)
        tot[v2] = F(tot[v2] + w)
        Gt = F(Gt + w)
    adj = [[] for _ in range(n)]
    for i in range(n):
        d = deg[i]
        wl = 1.0 if d == 0 else tot[i] / d          # double
        adj[i].append((i, F(wl)))
        tot[i] = F(tot[i] + wl)
    for v1, v2, w in el:
        adj[v1].append((v2, w))
        adj[v2].append((v1, w))
    nbrs = []
    for i in range(n):
        lst = sorted(adj[i], key=lambda t: t[0])
        merged = []
        for nb, w in lst:
            if merged and merged[-1][0] == nb:
                merged[-1] = (nb, F(merged[-1][1] + w))
            else:
                merged.append((nb, w))
        nbrs.append(merged)
    vdeg = [len(x) for x in nbrs]
    tot_arr = np.array(tot, dtype=np.float32)

    # ---- communities
    N2 = 2 * n + 2
    size = [1] * N2
    first = list(range(n)) + [0] * (N2 - n)
    last = list(range(n)) + [0] * (N2 - n)
    members = [-1] * n
    cw = [0.0] * N2           # total_weight (float)
    iw = [0.0] * N2           # internal_weight (float)
    subof = [0] * N2
    P = [None] * N2           # dense float32 probability vectors
    nl = [[] for _ in range(N2)]   # neighbour lists per community (insertion order)
    H = _WHeap()
    for i in range(n):
        cw[i] = tot[i] * 0.0      # placeholder, reset below
        cw[i] = 0.0
    for i in range(n):
        for nb, w in nbrs[i]:
            if i < nb:
                cw[i] = F(cw[i] + w / 2.0)
                cw[nb] = F(cw[nb] + w / 2.0)
                N = _WNeighbour(i, nb, F(-1.0 / min(vdeg[i], vdeg[nb])), w, False)
                nl[i].append(N)
                nl[nb].append(N)
                H.add(N)
    ncomm = n

    def delta_sigma(c1, c2):
        if P[c1] is None:
            P[c1] = _prob_init(c1)
        if P[c2] is None:
            P[c2] = _prob_init(c2)
        r = _distance(P[c1], P[c2])
        return r * float(size[c1]) * float(size[c2]) / float(size[c1] + size[c2])

    def _prob_init(c):
        init = F(1.0 / float(size[c]))
        tmp1 = [0.0] * n
        tmp2 = [0.0] * n
        vert1 = []
        lastm = members[last[c]]
        m = first[c]
        while m != lastm:
            tmp1[m] = init
            vert1.append(m)
            m = members[m]
        nb1 = len(vert1)
        seen_vertices = []
        half = n // 2
        for _ in range(steps):
            if nb1 > half:
                nb2 = n
                tmp2 = [0.0] * n
                src = range(n) if nb1 == n else vert1
                for i in src:
                    proba = F(tmp1[i] / tot[i])
                    for nbr, w in nbrs[i]:
                        tmp2[nbr] = F(tmp2[nbr] + F(proba * w))
                vert2 = []
            else:
                nb2 = 0
                vert2 = []
                seen = set()
                for i in vert1:
                    proba = F(tmp1[i] / tot[i])
                    for v2, w in nbrs[i]:
                        if v2 in seen:
                            tmp2[v2] = F(tmp2[v2] + F(proba * w))
                        else:
                            tmp2[v2] = F(proba * w)
                            seen.add(v2)
                            vert2.append(v2)
                nb2 = len(vert2)
            tmp1, tmp2 = tmp2, tmp1
            vert1, vert2 = vert2, vert1
            nb1 = nb2
            seen_vertices = vert1
        out = np.zeros(n, dtype=np.float32)
        if nb1 > half:
            idx = range(n) if nb1 == n else vert1
        else:
            idx = sorted(vert1)
        for i in idx:
            out[i] = F(tmp1[i] / math.sqrt(tot[i]))
        return out

    def _prob_merge(c1, c2):
        s1, s2 = size[c1], size[c2]
        w1 = np.float32(float(s1) / float(s1 + s2))
        w2 = np.float32(float(s2) / float(s1 + s2))
        return (P[c1] * w1 + P[c2] * w2).astype(np.float32)

    def _distance(a, b):
        d = (a - b).astype(np.float32)
        sq = (d * d).astype(np.float32).astype(np.float64)
        return float(np.add.accumulate(sq)[-1]) if n else 0.0

    def add_neighbor(N):
        nl[N.c1].append(N)
        nl[N.c2].append(N)
        H.add(N)

    def remove_neighbor(N):
        nl[N.c1].remove(N)
        nl[N.c2].remove(N)
        H.remove(N)

    def update_neighbor(N, value):
        N.ds = F(value)
        H.update(N)

    # initial exact pass
    N0 = H.first()
    while N0 is not None and not N0.exact:
        update_neighbor(N0, delta_sigma(N0.c1, N0.c2))
        N0.exact = True
        N0 = H.first()

    merges = []
    modularity = [0.0] * n
    mergeidx = 0
    while H.size > 0:
        N = H.first()
        while not N.exact:
            update_neighbor(N, delta_sigma(N.c1, N.c2))
            N.exact = True
            N = H.first()
        remove_neighbor(N)
        # ---- merge_communities(N)
        c1, c2 = N.c1, N.c2
        nb = ncomm
        first[nb] = first[c1]
        last[nb] = last[c2]
        members[last[c1]] = first[c2]
        size[nb] = size[c1] + size[c2]
        subof[nb] = 0
        cw[nb] = F(cw[c1] + cw[c2])
        iw[nb] = F(F(iw[c1] + iw[c2]) + N.w)
        subof[c1] = nb
        subof[c2] = nb
        if P[c1] is not None and P[c2] is not None:
            P[nb] = _prob_merge(c1, c2)
        if P[c1] is not None:
            P[c1] = None
        if P[c2] is not None:
            P[c2] = None
        L1 = list(nl[c1])
        L2 = list(nl[c2])
        i1 = i2 = 0
        s1, s2 = size[c1], size[c2]
        while i1 < len(L1) and i2 < len(L2):
            N1, N2 = L1[i1], L2[i2]
            nc1 = N1.other(c1)
            nc2 = N2.other(c2)
            if nc1 < nc2:
                i1 += 1
                remove_neighbor(N1)
                sn = size[nc1]
                ds = (float(s1 + sn) * N1.ds + float(s2) * N.ds) / float(s1 + s2 + sn)
                add_neighbor(_WNeighbour(nc1, nb, F(ds), N1.w, False))
            if nc2 < nc1:
                i2 += 1
                remove_neighbor(N2)
                sn = size[nc2]
                ds = (float(s1) * N.ds + float(s2 + sn) * N2.ds) / float(s1 + s2 + sn)
                add_neighbor(_WNeighbour(nc2, nb, F(ds), N2.w, False))
            if nc1 == nc2:
                i1 += 1
                i2 += 1
                exact = N1.exact and N2.exact
                remove_neighbor(N1)
                remove_neighbor(N2)
                sn = size[nc1]
                ds = (float(s1 + sn) * N1.ds + float(s2 + sn) * N2.ds - float(sn) * N.ds) / float(s1 + s2 + sn)
                add_neighbor(_WNeighbour(nc1, nb, F(ds), F(N1.w + N2.w), exact))
        if i2 < len(L2):
            while i2 < len(L2):
                N2 = L2[i2]
                i2 += 1
                nc = N2.other(c2)
                remove_neighbor(N2)
                sn = size[nc]
                ds = (float(s1) * N.ds + float(s2 + sn) * N2.ds) / float(s1 + s2 + sn)
                add_neighbor(_WNeighbour(nc, nb, F(ds), N2.w, False))
        elif i1 < len(L1):
            while i1 < len(L1):
                N1 = L1[i1]
                i1 += 1
                nc = N1.other(c1)
                remove_neighbor(N1)
                sn = size[nc]
                ds = (float(s1 + sn) * N1.ds + float(s2) * N.ds) / float(s1 + s2 + sn)
                add_neighbor(_WNeighbour(nc, nb, F(ds), N1.w, False))
        merges.append((c1, c2))
        ncomm += 1
        mergeidx += 1
        # ---- modularity (float arithmetic, active communities only)
        Q = 0.0
        for i in range(ncomm):
            if subof[i] == 0:
                a = F(cw[i] * cw[i])
                b = F(a / Gt)
                c = F(iw[i] - b)
                d = F(c / Gt)
                Q = F(Q + d)
        modularity[mergeidx] = Q
    return merges, modularity


def _walktrap_membership(n, ed):
    """igraph walktrap.community(): membership at the step with the highest
    modularity (first maximum), as community_to_membership(merges, steps)."""
    merges, mod = _walktrap_merges(n, ed)
    best = 0
    for i, q in enumerate(mod):
        if q > mod[best]:
            best = i
    return _community_to_membership(n, merges, best)


# ---------------------------------------------------------------- R's random numbers

class _RMersenne:
    """R's default RNG: Mersenne-Twister with R's set.seed() scrambling and
    unif_rand() fix-up (R's RNG.c)."""

    _N, _M = 624, 397

    def __init__(self, seed):
        s = seed & 0xFFFFFFFF
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        dummy = []
        for _ in range(625):
            s = (69069 * s + 1) & 0xFFFFFFFF
            dummy.append(s)
        self.mti = self._N          # dummy[0] = 624 after FixupSeeds
        self.mt = dummy[1:]

    def _genrand(self):
        mt = self.mt
        if self.mti >= self._N:
            for kk in range(self._N):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % self._N] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + self._M) % self._N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.mti = 0
        y = mt[self.mti]
        self.mti += 1
        y ^= (y >> 11)
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= (y >> 18)
        return y * 2.3283064365386963e-10   # MT_genrand: [0,1)

    def unif_rand(self):
        i2_32m1 = 2.328306437080797e-10     # 1/(2^32 - 1)
        v = self._genrand()
        if v <= 0.0:
            return 0.5 * i2_32m1
        if 1.0 - v <= 0.0:
            return 1.0 - 0.5 * i2_32m1
        return v


def r_runif(seed, n):
    """R's runif(n) right after set.seed(seed) (Mersenne-Twister, default kind)."""
    g = _RMersenne(int(seed))
    return np.array([g.unif_rand() for _ in range(int(n))], dtype=np.float64)




# ---------------------------------------------------------------- q**1.5 table (R's pow)
#
# KH Coder computes pow(i/niter, 1.5) with the x87 long double path of its R
# build, which is not correctly rounded.  The table below reproduces the values
# exactly for niter = 512*k, k = 3..150 (verified against KH Coder's recorded
# values).  Values that are far from a rounding midpoint are exactly rounded;
# near-midpoint values are computed by an x87 emulation; a short list of
# exceptions (keyed by k, value = step index i) takes the other neighbouring
# double.  For more than 150 vertices there are no recorded exceptions, so the
# emulation is used alone (not verified there).

from decimal import Decimal as _D, localcontext as _lctx
from functools import lru_cache as _lru_cache
from fractions import Fraction as _Fraction  # noqa: F401  (documentation only)

_POW_EXCEPTIONS = {
    11: (2169,), 13: (3357,), 19: (710, 4204), 20: (6549,), 21: (5819,), 22: (4338, 5003, 7025),
    23: (2761,), 24: (7361,), 25: (1191, 4133, 5259), 26: (167, 3197, 6714),
    27: (257, 1028, 2045, 4112, 5597, 6907), 28: (157,), 29: (955,), 31: (1561,),
    33: (6507, 10024), 34: (6657,), 35: (3988, 6702), 36: (6043, 6623),
    38: (1420, 7449, 8408, 10991), 39: (5654, 10071), 40: (13098,), 41: (2651,),
    42: (5507, 11638), 43: (1644, 12330), 44: (8676, 10006, 12833, 14050), 45: (6707,),
    46: (5522, 14047), 47: (1225, 2292, 6372, 6777, 9168), 48: (14722,), 49: (6348, 7977, 15289),
    50: (2382, 5687, 8266, 10291, 10518), 51: (15205,), 52: (334, 6394, 10159, 13428),
    53: (4806, 8179), 54: (514, 2056, 4090, 8224, 11194, 12263, 13814),
    55: (7309, 8692, 9452, 10845), 56: (314, 6437, 8543, 16703), 57: (2130, 7583, 11179, 12612),
    58: (1910,), 59: (1597, 4107, 8082, 10261, 12065, 13209, 13972, 15029),
    60: (2047, 2627, 8993, 19647), 61: (1739,), 62: (3122, 18387),
    63: (2704, 6694, 11759, 12125, 17457), 64: (4889, 11871, 16863),
    65: (2603, 7497, 9692, 14063, 16785), 66: (3257, 8885, 13014, 15009, 20048, 21075),
    67: (4602, 15570, 16578, 20434), 68: (13314,), 69: (7132, 7970, 8093, 8283, 9943),
    70: (7976, 13404, 20329, 28337), 71: (3370, 4936, 8988, 20109),
    72: (2479, 8035, 12086, 13246, 22083), 73: (685, 2740, 9075, 15255), 74: (919,),
    75: (301, 3573, 12399, 15777, 19264), 76: (2840, 4537, 13861, 14898, 16816, 21982),
    77: (4666, 15183, 17344, 23766, 24224), 78: (501, 1075, 9591, 11308, 20142),
    79: (2178, 5541, 8712, 8899, 11241, 14842, 19152), 80: (5813, 20151, 26196),
    81: (771, 880, 3084, 6135, 12336, 15386, 16791, 20721, 20753), 82: (5302, 7579, 10969),
    83: (14625, 17124, 18375), 84: (471, 11014, 15697, 23276), 85: (2642, 16824),
    86: (1195, 3288, 18493, 18811, 23235, 24660), 87: (2865, 6265, 16000, 26759, 28006),
    88: (17352, 20012, 25666, 28100), 89: (12243, 12337, 13147, 14457, 14713), 90: (13414, 17861),
    91: (2501, 23499), 92: (2761, 3219, 11044, 19945, 28094, 29779),
    93: (4683, 6722, 7022, 18692), 94: (2450, 4584, 12744, 13554, 18336, 28019),
    95: (3550, 4853, 16436, 21020), 96: (18703, 26809, 28147, 29444),
    97: (12342, 15131, 15174, 16731, 22750, 29820), 98: (12696, 15954, 27651, 30578),
    99: (13648, 16229, 19521, 19565, 30072),
    100: (4764, 11374, 16223, 16532, 18559, 20582, 21036, 32745),
    101: (749, 3021, 7448, 13590, 14863, 20315, 33714), 102: (1043, 19971, 30410),
    103: (630, 2642, 5282, 6784, 13551, 14598, 20813, 23593, 32332),
    104: (167, 668, 12788, 20318, 22187, 26856), 105: (11964, 15149, 16063, 20106, 21082, 29095),
    106: (9612, 12305, 16358, 17325, 32353), 107: (7586, 12235, 14588, 31789),
    108: (257, 1028, 2629, 4112, 8180, 16448, 17351, 18129, 19869, 20927, 22388, 24526, 27383, 27628, 35789),
    109: (191, 764, 5726, 7545, 8488, 18679, 20249, 26538, 33712),
    110: (14618, 17384, 18904, 21690, 25015, 34999, 35125), 111: (3934, 4172, 8060, 13675),
    112: (628, 5987, 12874, 14543, 17086, 18197, 25671, 33406),
    113: (1250, 13153, 13591, 19162, 22840, 22852, 24966, 30395, 39874),
    114: (4260, 6115, 12869, 15166, 20161, 22347, 22358, 25224, 32973),
    115: (13805, 20794, 31179, 31512, 36904), 116: (3820, 12985, 20599),
    117: (1510, 9047, 15473, 16962, 18380, 25111, 29275, 30213, 46925),
    118: (2845, 3194, 4041, 8214, 16164, 20522, 22135, 23579, 24130, 26418, 27944, 30058, 37689, 38147),
    119: (8984, 13667, 14470, 17335, 30187), 120: (4094, 5254, 17986, 36805, 39294),
    121: (136, 14866, 14969, 15859, 18253, 23859, 24591, 30479), 122: (3478, 9733, 26867, 37181),
    123: (40, 7160, 7953, 14398, 23848, 28183, 30736, 30989, 32209, 44309),
    124: (3607, 6244, 18391, 18571, 19785, 25281, 36774),
    125: (2563, 5955, 10252, 14833, 16291, 20665, 24304, 26295, 27527, 38608, 39438, 41008, 41987),
    126: (5408, 13388, 14719, 16521, 23518, 24250, 34649, 34914),
    127: (1422, 12891, 15743, 16724, 18304, 21491, 25560, 31620, 31819, 36216),
    128: (9778, 16717, 22331, 23742, 24713, 27109, 33726, 37689),
    129: (4932, 13246, 22901, 26348, 27274, 30115, 36990, 40295, 42119),
    130: (835, 5206, 14994, 15959, 15985, 19384, 28126, 31877, 33570),
    131: (723, 1068, 2115, 2892, 9507, 15057, 18849, 24327, 32806, 35463, 37702, 39441, 40598, 43413),
    132: (6514, 6961, 9935, 12137, 12623, 17770, 22877, 26028, 27097, 29549, 30018, 38399, 38499, 40096, 42150),
    133: (4970, 11320, 12997, 15810, 17055, 18170, 18302, 19872, 22374, 29428, 29865, 32423),
    134: (9204, 9759, 17229, 31140, 33156, 34259, 34969, 40509, 40868, 43075),
    135: (1285, 5140, 10225, 20121, 20560, 27985, 34535, 35767, 43154, 45113),
    136: (6657, 21997, 26628),
    137: (5526, 17595, 18630, 19005, 22847, 23345, 25094, 32252, 33295, 33648, 36366, 39270, 40425, 43422, 47763),
    138: (10757, 14264, 15940, 16186, 16566, 19886, 42141),
    139: (1633, 10495, 19129, 28403, 29409, 35280, 44670),
    140: (785, 7201, 15952, 22699, 26808, 40658, 44393, 45843, 56674),
    141: (1732, 3675, 6876, 19116, 20331, 23963, 27504, 45329),
    142: (3969, 6565, 6740, 7475, 9872, 10249, 11033, 17976, 29995, 40218, 41103),
    143: (4144, 5219, 5781, 7643, 12294, 16576, 19219, 20511, 28197, 28395, 30572, 36927),
    144: (1597, 4958, 13873, 16070, 24025, 24172, 26492, 40897, 44166),
    145: (4775, 5642, 6386, 20196, 22491, 23656, 41606, 46962),
    146: (1370, 5480, 9329, 18150, 18545, 30510, 36507, 40257, 45685),
    147: (19044, 23931, 40733, 45867), 148: (1838, 23343, 29561, 31039, 35999),
    149: (3549, 7274, 10921, 17498, 19212, 26850, 26891, 34038),
    150: (602, 7146, 10919, 17061, 17257, 24798, 30873, 31554, 37867, 38528, 43627, 44669),
}


def _pow_split(i, n):
    """Return (lo, hi, frac, nearest): the doubles on either side of
    (i/n)**1.5 and the fraction of the way from lo to hi, computed in integers."""
    q = i / n
    m, e = math.frexp(q)
    m = int(m * 2 ** 53)
    e -= 53                                   # q = m * 2**e exactly
    a = m ** 3
    s = 3 * e
    if s & 1:
        a <<= 1
        s -= 1
    a <<= 200
    s -= 200
    r = math.isqrt(a)                         # floor(sqrt(q**3) * 2**(-s/2) * 2**200)
    s //= 2
    b = r.bit_length() - 53
    hi = r >> b
    rem = r & ((1 << b) - 1)
    half = 1 << (b - 1)
    lo_d = math.ldexp(hi, s + b)
    hi_d = math.ldexp(hi + 1, s + b)
    frac = rem / (1 << b)
    nearest = hi + (1 if rem > half else 0)
    return lo_d, hi_d, frac, math.ldexp(nearest, s + b)


def _pow_bits(x, bits):
    """Round Decimal x to the given number of significant bits, ties to even."""
    if x == 0:
        return x
    sgn = -1 if x < 0 else 1
    a = abs(x)
    _, ex = math.frexp(float(a))
    sc = bits - ex
    v = a * (_D(2) ** sc)
    if v >= _D(2) ** bits:
        sc -= 1
        v = a * (_D(2) ** sc)
    if v < _D(2) ** (bits - 1):
        sc += 1
        v = a * (_D(2) ** sc)
    return sgn * v.to_integral_value(rounding='ROUND_HALF_EVEN') / (_D(2) ** sc)


def _pow_x87(q):
    """Emulation of exp2l(1.5 * log2l(q)) on x87 (64-bit mantissa) arithmetic."""
    with _lctx() as ctx:
        ctx.prec = 45
        ln2 = _D(2).ln()
        d = _D(q)
        big = _pow_bits
        lg = big(d.ln() / ln2, 64)
        p = big(_D('1.5') * lg, 64)
        n = p.to_integral_value(rounding='ROUND_DOWN')
        f = big(p - n, 64)
        m = big((f * ln2).exp() - 1, 64)
        r = big(m + 1, 64)
        return float(big(r * (_D(2) ** n), 53))


@_lru_cache(maxsize=8)
def _pow15_table(niter):
    """pow(i/niter, 1.5) for i = 1..niter as a float64 array (KH Coder's values)."""
    niter = int(niter)
    k = niter // 512 if niter % 512 == 0 else None
    exc = set(_POW_EXCEPTIONS.get(k, ())) if k is not None else set()
    out = np.empty(niter, dtype=np.float64)
    for i in range(1, niter + 1):
        lo, hi, frac, nearest = _pow_split(i, niter)
        dist = abs(frac - 0.5)
        if dist < 6e-3:
            pick = _pow_x87(i / niter)
        else:
            pick = nearest
        if i in exc:
            pick = hi if pick == lo else lo
        out[i - 1] = pick
    return out
# ---------------------------------------------------------------- R normal deviates and Kamada-Kawai

def _qnorm_as241(p):
    """R's qnorm5(p, 0, 1, lower=TRUE, log=FALSE): Wichura's AS241, double arithmetic."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r
                          + 67265.770927008700853) * r + 45921.953931549871457) * r
                        + 13731.693765509461125) * r + 1971.5909503065514427) * r
                      + 133.14166789178437745) * r + 3.387132872796366608) / \
            (((((((r * 5226.495278852545925 + 28729.085735721942674) * r
                  + 39307.89580009271061) * r + 21213.794301586595867) * r
                + 5394.1960214247511077) * r + 687.1870074920579083) * r
              + 42.313330701600911252) * r + 1.0)
    r = p if q < 0 else 1 - p
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r -= 1.6
        val = (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r
                    + 0.24178072517745061177) * r + 1.27045825245236838258) * r
                  + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                + 4.6303378461565452959) * r + 1.42343711074968357734) / \
            (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r
                  + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
                + 0.68976733498510000455) * r + 1.6763848301838038494) * r
              + 2.05319162663775882187) * r + 1.0)
    else:
        r -= 5.0
        val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r
                    + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
                  + 0.29656057182850489123) * r + 1.7848265399172913358) * r
                + 5.4637849111641143699) * r + 6.6579046435011037772) / \
            (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r
                  + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
                + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
              + 0.59983220655588793769) * r + 1.0)
    return -val if q < 0 else val


def _norm_rand(rng):
    """R's norm_rand() with the default INVERSION method (BIG = 2**27)."""
    big = 134217728.0
    u = rng.unif_rand()
    u = int(big * u) + rng.unif_rand()
    return _qnorm_as241(u / big)


def _rnorm(rng, mu, sigma):
    """R's rnorm(mu, sigma)."""
    if sigma == 0.0:
        return mu
    return mu + sigma * _norm_rand(rng)


def _hop_distances(n, ed):
    """Unweighted shortest path lengths (igraph_shortest_paths, IGRAPH_ALL); inf if unreachable."""
    adj = [[] for _ in range(n)]
    for a, b, *_ in ed:
        adj[a].append(b)
        adj[b].append(a)
    D = np.full((n, n), np.inf)
    for s in range(n):
        D[s, s] = 0.0
        frontier = [s]
        d = 0.0
        while frontier:
            d += 1.0
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if D[s, v] == np.inf:
                        D[s, v] = d
                        nxt.append(v)
            frontier = nxt
    return D


def _is_connected(n, ed):
    if n <= 1:
        return True
    return bool(np.all(np.isfinite(_hop_distances(n, ed)[0])))


def _kamada_kawai(start, n, ed, niter=1000, initemp=10.0, coolexp=0.99,
                  kkconst=None, sigma=None, seed=100):
    """igraph 0.7 layout_kamada_kawai (layout.c) with R's defaults as KH Coder passes them
    (niter 1000, initemp 10, coolexp 0.99, kkconst n^2, sigma n/4).
    start=None uses igraph's random start (RNG_NORMAL(0, n/4) for x then y per vertex).
    The R random stream is seeded with set.seed(seed) first, as KH Coder does."""
    rng = _RMersenne(seed)
    if kkconst is None:
        kkconst = float(n) * float(n)
    if sigma is None:
        sigma = n / 4.0
    if start is None:
        res = np.zeros((n, 2))
        for i in range(n):
            res[i, 0] = _rnorm(rng, 0.0, n / 4.0)
            res[i, 1] = _rnorm(rng, 0.0, n / 4.0)
    else:
        res = np.array(start, dtype=np.float64).copy()
    elen = _hop_distances(n, ed)
    top = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(elen[i, j]) and elen[i, j] > top:
                top = elen[i, j]
    elen = np.where(elen > top, top, elen)
    temp = initemp
    for _ in range(niter):
        for j in range(n):
            s = sigma * temp / initemp
            candx = _rnorm(rng, res[j, 0], s)
            candy = _rnorm(rng, res[j, 1], s)
            dx = res[j, 0] - res[:, 0]
            dy = res[j, 1] - res[:, 1]
            odis = np.sqrt(dx * dx + dy * dy)
            ndx = candx - res[:, 0]
            ndy = candy - res[:, 1]
            ndis = np.sqrt(ndx * ndx + ndy * ndy)
            E = elen[j]
            osqd = (odis - E) * (odis - E)
            nsqd = (ndis - E) * (ndis - E)
            with np.errstate(divide='ignore', invalid='ignore'):
                term = kkconst * (osqd - nsqd) / (E * E)
            term[j] = 0.0
            dpot = float(np.cumsum(term)[-1]) if n > 0 else 0.0   # sequential, as in C
            if math.log(rng.unif_rand()) < dpot / temp:
                res[j, 0] = candx
                res[j, 1] = candy
        temp *= coolexp
    return res


# ---------------------------------------------------------------- layout

def _hop_or_weighted_distances(n, ed):
    """p3.R: shortest.paths on n2 (weights, unless min < 1 then hop counts); Inf -> vertex count."""
    import heapq

    def dijkstra_all(lengths):
        adj = [[] for _ in range(n)]
        for (a, b, _), L in zip(ed, lengths):
            adj[a].append((b, L))
            adj[b].append((a, L))
        D = np.full((n, n), np.inf)
        for s in range(n):
            d = [math.inf] * n
            d[s] = 0.0
            h = [(0.0, s)]
            while h:
                x, v = heapq.heappop(h)
                if x > d[v]:
                    continue
                for u, L in adj[v]:
                    if x + L < d[u]:
                        d[u] = x + L
                        heapq.heappush(h, (d[u], u))
            D[s] = d
        return D

    D = dijkstra_all([w for _, _, w in ed])
    off = D[~np.eye(n, dtype=bool)]
    if off.min() < 1:
        D = dijkstra_all([1.0] * len(ed))
    D = D.copy()
    D[np.isinf(D)] = float(n)
    return D


def _cmdscale2(D):
    """R cmdscale(d, k = 2): classical MDS with LAPACK-compatible eigenvector signs."""
    n = D.shape[0]
    X = D * D
    X = X - X.mean(axis=1, keepdims=True)
    X = X - X.mean(axis=0, keepdims=True)
    B = -X / 2.0
    B = (B + B.T) / 2.0
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:2]
    vecs = np.column_stack([_lapack_sign(B, vecs[:, k]) for k in order])
    ev = vals[order]
    return vecs * np.sqrt(ev)[None, :]


def _householder_lower(A):
    """dsytd2 (uplo = 'L'): returns the tridiagonal diagonal, off-diagonal and Q (A = Q T Q')."""
    n = A.shape[0]
    A = A.copy()
    Q = np.eye(n)
    for i in range(n - 2):
        alpha = A[i + 1, i]
        x = A[i + 2:, i].copy()
        xnorm = math.sqrt(float(np.dot(x, x)))
        if xnorm == 0.0:
            continue
        beta = -math.copysign(math.hypot(alpha, xnorm), alpha)
        tau = (beta - alpha) / beta
        v = np.zeros(n)
        v[i + 1] = 1.0
        v[i + 2:] = x / (alpha - beta)
        H = np.eye(n) - tau * np.outer(v, v)
        A = H @ A @ H
        Q = Q @ H
    return A, Q


def _lapack_sign(B, v):
    """Pick the sign of an eigenvector of symmetric B the way dsyevr (uplo 'L') does.

    The tridiagonal eigenvector is normalised so that its twist component (the largest
    |z_i|) is positive; the Householder back-transform then gives the vector.
    """
    T, Q = _householder_lower(B)
    n = B.shape[0]
    # rebuild the tridiagonal eigenvector for this eigenvalue
    w, Z = np.linalg.eigh(T)
    lam = float(np.dot(v, B @ v))
    k = int(np.argmin(np.abs(w - lam)))
    z = Z[:, k]
    r = int(np.argmax(np.abs(z)))
    if z[r] < 0:
        z = -z
    return Q @ z


def initial_layout(net: KhNetwork):
    """p3.R 'lay': cmdscale start, rounded to 5 digits, with the duplicate-point salt loop."""
    n = len(net.nodes)
    if n < 3:
        return None
    D = _hop_or_weighted_distances(n, net.vertex_edges)
    X = _cmdscale2(D)
    X = np.round(X, 5)
    # salt: while any two points coincide, move the first of the first such pair
    while True:
        found = None
        for i in range(n):
            same = np.nonzero((X[i + 1:, 0] == X[i, 0]) & (X[i + 1:, 1] == X[i, 1]))[0]
            if same.size:
                found = i
                break
        if found is None:
            break
        X[found, 0] = X[found, 0] + 0.001
    return X


def _pow15_correct(q):
    """q**1.5 correctly rounded to double (KH Coder's pow; libm pow is off in rare cases)."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 60
        dq = Decimal(q)
        r = dq * dq.sqrt()
        return float(r)


def _fr_step_igraph(x, y, n, ed, frk, rr, t, rng):
    """One FR step exactly as igraph 0.7 (fruchterman_reingold.c), used only when a
    pair or edge has zero length: then igraph draws RNG_NORMAL(0, 0.1) values, in
    loop order, which the vectorised step cannot reproduce."""
    dxdy = [[0.0, 0.0] for _ in range(n)]
    frk2 = frk * frk
    for j in range(n):
        for k in range(j + 1, n):
            xd = x[j] - x[k]
            yd = y[j] - y[k]
            ded = math.sqrt(xd * xd + yd * yd)
            if ded != 0:
                xd /= ded
                yd /= ded
                rf = frk2 * (1.0 / ded - ded * ded / rr)
            else:
                xd = _rnorm(rng, 0.0, 0.1)
                yd = _rnorm(rng, 0.0, 0.1)
                rf = _rnorm(rng, 0.0, 0.1)
            dxdy[j][0] += xd * rf
            dxdy[k][0] -= xd * rf
            dxdy[j][1] += yd * rf
            dxdy[k][1] -= yd * rf
    for a, b, w in ed:
        j, k = a, b
        xd = x[j] - x[k]
        yd = y[j] - y[k]
        ded = math.sqrt(xd * xd + yd * yd)
        if ded != 0:
            xd /= ded
            yd /= ded
            af = ded * ded / frk * w
        else:
            xd = _rnorm(rng, 0.0, 0.1)
            yd = _rnorm(rng, 0.0, 0.1)
            af = _rnorm(rng, 0.0, 0.1)
        dxdy[j][0] -= xd * af
        dxdy[k][0] += xd * af
        dxdy[j][1] -= yd * af
        dxdy[k][1] += yd * af
    nx = [0.0] * n
    ny = [0.0] * n
    for j in range(n):
        dx, dy = dxdy[j]
        ded = math.sqrt(dx * dx + dy * dy)
        if ded > t:
            ded = t / ded
            dx *= ded
            dy *= ded
        nx[j] = x[j] + dx
        ny[j] = y[j] + dy
    return np.array(nx), np.array(ny)


def _fr_exact(start, n, ed, niter):
    """igraph 0.7 layout_fruchterman_reingold from a given start, weighted, maxdelta = n.
    Same arithmetic and summation order as the scalar reference (steps.py): for each
    vertex, repulsion terms are added in partner order, then edge terms in edge order."""
    rng = None
    if start is None:
        # igraph_layout_random: RNG_UNIF(-1, 1) for x then y per vertex (set.seed(100) first)
        rng = _RMersenne(100)
        pts = np.zeros((n, 2))
        for i in range(n):
            pts[i, 0] = -1.0 + 2.0 * rng.unif_rand()
            pts[i, 1] = -1.0 + 2.0 * rng.unif_rand()
        start = pts
    x = np.array(start[:, 0], dtype=np.float64)
    y = np.array(start[:, 1], dtype=np.float64)
    area = float(n) * float(n)
    frk = math.sqrt(area / n)
    rr = area * n
    m = len(ed)
    ea = np.array([a for a, _, _ in ed], dtype=np.int64)
    eb = np.array([b for _, b, _ in ed], dtype=np.int64)
    ew = np.array([w for _, _, w in ed], dtype=np.float64)
    # per-vertex incidence list in edge order: contribution sign -1 at the first endpoint, +1 at the second
    inc = [[] for _ in range(n)]
    for e in range(m):
        inc[ea[e]].append((e, -1.0))
        inc[eb[e]].append((e, 1.0))
    dmax = max((len(v) for v in inc), default=0)
    IDX = np.full((n, dmax), m, dtype=np.int64)
    SGN = np.zeros((n, dmax))
    for v in range(n):
        for r, (e, s) in enumerate(inc[v]):
            IDX[v, r] = e
            SGN[v, r] = s
    frk2 = frk * frk
    table = _pow15_table(niter)
    A = np.empty((n, n)); B = np.empty((n, n)); D = np.empty((n, n))
    S1 = np.empty((n, n)); S2 = np.empty((n, n)); R1 = np.empty((n, n)); R2 = np.empty((n, n))
    edge_list = [(int(a), int(b), float(w)) for a, b, w in ed]
    Ex = np.zeros(m + 1)               # padded edge terms; index m is the zero pad
    Ey = np.zeros(m + 1)
    Mx = np.zeros((n, dmax + 1))       # [repulsion total | edge terms in incidence order]
    My = np.zeros((n, dmax + 1))
    for i in range(niter, 0, -1):
        t = n * float(table[i - 1])
        # same element-wise operations as before, written into preallocated buffers
        np.subtract(x[:, None], x[None, :], out=A)
        np.subtract(y[:, None], y[None, :], out=B)
        np.multiply(A, A, out=S1)
        np.multiply(B, B, out=S2)
        np.add(S1, S2, out=D)
        np.sqrt(D, out=D)
        np.fill_diagonal(D, 1.0)
        np.divide(1.0, D, out=R1)
        np.multiply(D, D, out=R2)
        np.divide(R2, rr, out=R2)
        np.subtract(R1, R2, out=R1)
        np.multiply(R1, frk2, out=R1)            # rf
        np.divide(A, D, out=A)
        np.multiply(A, R1, out=A)                 # Cx
        np.divide(B, D, out=B)
        np.multiply(B, R1, out=B)                 # Cy
        np.fill_diagonal(A, 0.0)
        np.fill_diagonal(B, 0.0)
        np.cumsum(A, axis=1, out=A)
        np.cumsum(B, axis=1, out=B)
        dx = A[:, -1].copy() if n else np.zeros(0)
        dy = B[:, -1].copy() if n else np.zeros(0)
        if m:
            ea_ = x[ea] - x[eb]
            eb_ = y[ea] - y[eb]
            dl = np.sqrt(ea_ * ea_ + eb_ * eb_)
            af = dl * dl / frk * ew
            Ex[:m] = (ea_ / dl) * af
            Ey[:m] = (eb_ / dl) * af
            Mx[:, 0] = dx
            My[:, 0] = dy
            np.multiply(SGN, Ex[IDX], out=Mx[:, 1:])
            np.multiply(SGN, Ey[IDX], out=My[:, 1:])
            dx = np.cumsum(Mx, axis=1)[:, -1]
            dy = np.cumsum(My, axis=1)[:, -1]
        if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
            # zero-length pair or edge: igraph's RNG branch (see _fr_step_igraph)
            if rng is None:
                rng = _RMersenne(100)
            x, y = _fr_step_igraph(x.tolist(), y.tolist(), n, edge_list, frk, rr, t, rng)
            continue
        disp = np.sqrt(dx * dx + dy * dy)
        big = disp > t
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = np.where(big, t / disp, 1.0)
        dx = np.where(big, dx * sc, dx)
        dy = np.where(big, dy * sc, dy)
        x = x + dx
        y = y + dy
    return np.column_stack([x, y])


def _final_scale(L):
    """p3.R: scale(center=T, scale=F), then each column to [0,1] and (v - 0.5) * 1.96."""
    n = L.shape[0]
    # R's colMeans accumulates in long double; math.fsum is the closest stand-in
    means = [math.fsum(L[:, i].tolist()) / n for i in range(2)]
    L = L - np.array(means)[None, :]
    for i in range(2):
        L[:, i] = L[:, i] - L[:, i].min()
        # a constant column gives 0/0 = NaN here, as in R's lay_f / max(lay_f) (KH Coder)
        with np.errstate(divide="ignore", invalid="ignore"):
            L[:, i] = L[:, i] / L[:, i].max()
        L[:, i] = (L[:, i] - 0.5) * 1.96
    return L


def layout(net: KhNetwork):
    """Final 2-d layout (lay_f), as KH Coder draws it (p3.R)."""
    n = len(net.nodes)
    start = initial_layout(net)
    # KH Coder (p3.R): two-mode networks that are connected use Kamada-Kawai,
    # everything else Fruchterman-Reingold.  The two-mode flag is taken from the
    # network (n_variables > 0), which is how compare.py selects two-mode cases.
    if net.n_variables > 0 and _is_connected(n, net.vertex_edges):
        X = _kamada_kawai(start, n, net.vertex_edges)
        return _final_scale(X)
    X = _fr_exact(start, n, net.vertex_edges, niter=n * 512)
    return _final_scale(X)
