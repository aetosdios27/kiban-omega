//! Cellular Sheaf Laplacian & Frustrated-Cycle Contradiction Detector.
//!
//! Models an entity/fact graph as a **cellular sheaf** `F` over an undirected graph `G = (V, E)`:
//! - Each vertex `v in V` carries a stalk vector `x_v in R^d` (`stalk_dim`).
//! - Each edge `e = (u, v) in E` carries a pair of linear restriction maps `(F_{u->e}, F_{v->e})`
//!   specifying how `x_u` and `x_v` must agree on `e`, plus a positive weight `w_e > 0`.
//!
//! The **coboundary residual** on edge `e = (u, v)` is:
//! `delta_e(x) = F_{u->e} x_u - F_{v->e} x_v`
//!
//! The **Sheaf Dirichlet Energy** is:
//! `E(x) = x^T L_F x = sum_e w_e ||delta_e(x)||_2^2`
//!
//! - `E(x) == 0` iff `x` is a **global section (`H^0`)** — 100% globally consistent.
//! - **Frustrated cycles** (non-trivial parallel-transport holonomy `H != I`, such as
//!   `A == B`, `B == C`, `C == -A` or unbalanced rotations) shrink `H^0` so no non-trivial
//!   global section exists; unit-normalized sheaf diffusion retains strictly positive energy
//!   on frustrated components.

use std::collections::VecDeque;

/// Linear restriction map `F_{v->e}: R^d -> R^d` attached to one endpoint of a sheaf edge.
#[derive(Debug, Clone, PartialEq)]
pub enum RestrictionMap {
    /// Identity map `F x = x` (agreement / equivalence).
    Identity,
    /// Negation map `F x = -x` (contradiction / opposition).
    Negation,
    /// Uniform scalar map `F x = s * x`.
    Scale(f32),
    /// General `d x d` row-major linear restriction matrix (e.g., orthogonal transport `O(d)`).
    Dense(Vec<f32>),
}

impl RestrictionMap {
    /// Convenience constructor for a 2D orthogonal rotation matrix `R(angle_rad) in SO(2)`.
    pub fn rotation_2d(angle_rad: f32) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self::Dense(vec![c, -s, s, c])
    }

    /// Computes `out = F x`.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        let d = x.len();
        debug_assert_eq!(out.len(), d);
        match self {
            Self::Identity => out.copy_from_slice(x),
            Self::Negation => {
                for (o, &xi) in out.iter_mut().zip(x.iter()) {
                    *o = -xi;
                }
            }
            Self::Scale(s) => {
                let s = *s;
                for (o, &xi) in out.iter_mut().zip(x.iter()) {
                    *o = s * xi;
                }
            }
            Self::Dense(m) => {
                debug_assert_eq!(m.len(), d * d);
                for (row, o) in out.iter_mut().enumerate() {
                    let row_slice = &m[row * d..(row + 1) * d];
                    let mut sum = 0.0f32;
                    for (&a, &xi) in row_slice.iter().zip(x.iter()) {
                        sum += a * xi;
                    }
                    *o = sum;
                }
            }
        }
    }

    /// Accumulates `out += scale * F^T y` (exact adjoint for the Sheaf Laplacian `L_F = delta^T W delta`).
    pub fn apply_transpose_add(&self, y: &[f32], scale: f32, out: &mut [f32]) {
        let d = y.len();
        debug_assert_eq!(out.len(), d);
        match self {
            Self::Identity => {
                for (o, &yi) in out.iter_mut().zip(y.iter()) {
                    *o += scale * yi;
                }
            }
            Self::Negation => {
                for (o, &yi) in out.iter_mut().zip(y.iter()) {
                    *o -= scale * yi;
                }
            }
            Self::Scale(s) => {
                let coeff = scale * (*s);
                for (o, &yi) in out.iter_mut().zip(y.iter()) {
                    *o += coeff * yi;
                }
            }
            Self::Dense(m) => {
                debug_assert_eq!(m.len(), d * d);
                for (row, &yi) in y.iter().enumerate() {
                    let coeff = scale * yi;
                    let row_slice = &m[row * d..(row + 1) * d];
                    for (o, &a) in out.iter_mut().zip(row_slice.iter()) {
                        *o += coeff * a;
                    }
                }
            }
        }
    }

    /// Materializes this restriction map as a `d x d` row-major dense matrix.
    pub fn to_dense(&self, d: usize) -> Vec<f32> {
        match self {
            Self::Identity => eye(d),
            Self::Negation => {
                let mut m = vec![0.0f32; d * d];
                for i in 0..d {
                    m[i * d + i] = -1.0;
                }
                m
            }
            Self::Scale(s) => {
                let mut m = vec![0.0f32; d * d];
                for i in 0..d {
                    m[i * d + i] = *s;
                }
                m
            }
            Self::Dense(m) => {
                debug_assert_eq!(m.len(), d * d);
                m.clone()
            }
        }
    }

    /// Computes the inverse `F^{-1}` as a `d x d` row-major dense matrix, if invertible.
    pub fn inverse_dense(&self, d: usize) -> Option<Vec<f32>> {
        if d == 0 {
            return Some(Vec::new());
        }
        match self {
            Self::Identity => Some(eye(d)),
            Self::Negation => Some(self.to_dense(d)),
            Self::Scale(s) => {
                if s.abs() <= 1e-12 || !s.is_finite() {
                    None
                } else {
                    let inv = 1.0 / *s;
                    let mut m = vec![0.0f32; d * d];
                    for i in 0..d {
                        m[i * d + i] = inv;
                    }
                    Some(m)
                }
            }
            Self::Dense(m) => {
                if m.len() != d * d {
                    return None;
                }
                invert_matrix(m, d)
            }
        }
    }
}

/// An undirected relation edge `e = (u, v)` with restriction maps `(F_{u->e}, F_{v->e})`.
#[derive(Debug, Clone)]
pub struct SheafEdge {
    pub u: usize,
    pub v: usize,
    pub map_u: RestrictionMap,
    pub map_v: RestrictionMap,
    pub weight: f32,
    pub edge_id: Option<u64>,
}

/// Per-edge disagreement entry reported by [`CellularSheaf::detect_contradictions`].
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeConflict {
    pub edge_index: usize,
    pub edge_id: Option<u64>,
    pub u: usize,
    pub v: usize,
    /// Weighted squared coboundary residual `w_e * ||F_u x_u - F_v x_v||_2^2`.
    pub disagreement: f32,
    /// Unweighted Euclidean residual norm `||F_u x_u - F_v x_v||_2`.
    pub residual_norm: f32,
}

/// A fundamental cycle with non-trivial parallel-transport holonomy (`H != I`), witnessing `H^1 != 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct FrustratedCycle {
    /// Ordered vertex indices around the cycle.
    pub nodes: Vec<usize>,
    /// Edge indices traversed around the cycle.
    pub edge_indices: Vec<usize>,
    /// Frobenius distance `||H - I||_F` between the cycle holonomy and identity.
    pub holonomy_deviation: f32,
    /// Trace of the cycle holonomy matrix `tr(H)` (equals `stalk_dim` for consistent transport).
    pub holonomy_trace: f32,
}

/// Summary report returned by [`CellularSheaf::detect_contradictions`].
#[derive(Debug, Clone)]
pub struct ContradictionReport {
    /// Total Dirichlet / Sheaf Energy `E(x) = x^T L_F x`.
    pub total_energy: f32,
    /// Scale-invariant Rayleigh energy `E(x) / sum_v ||x_v||_2^2` (`0.0` if all stalks are zero).
    pub normalized_energy: f32,
    /// True iff at least one fundamental cycle has non-trivial holonomy (`H^1 != 0`).
    pub has_h1_obstruction: bool,
    /// Edges sorted descending by weighted disagreement energy.
    pub top_conflicting_edges: Vec<EdgeConflict>,
    /// Detected frustrated cycles sorted descending by `holonomy_deviation`.
    pub frustrated_cycles: Vec<FrustratedCycle>,
}

/// Cellular sheaf over an entity/fact graph with stalk dimension `d`.
#[derive(Debug, Clone)]
pub struct CellularSheaf {
    stalk_dim: usize,
    stalks: Vec<Vec<f32>>,
    edges: Vec<SheafEdge>,
}

impl CellularSheaf {
    /// Creates a new cellular sheaf with `num_nodes` zero-initialized stalks of dimension `stalk_dim`.
    pub fn new(num_nodes: usize, stalk_dim: usize) -> Self {
        Self {
            stalk_dim,
            stalks: vec![vec![0.0f32; stalk_dim]; num_nodes],
            edges: Vec::new(),
        }
    }

    /// Creates a cellular sheaf from an existing list of vertex stalk vectors.
    ///
    /// # Panics
    /// Panics if stalks do not all share the same dimension.
    pub fn from_stalks(stalks: Vec<Vec<f32>>) -> Self {
        let stalk_dim = stalks.first().map_or(0, Vec::len);
        for s in &stalks {
            assert_eq!(
                s.len(),
                stalk_dim,
                "all stalks must have dimension {stalk_dim}"
            );
        }
        Self {
            stalk_dim,
            stalks,
            edges: Vec::new(),
        }
    }

    /// Returns the number of vertices `V`.
    pub fn num_nodes(&self) -> usize {
        self.stalks.len()
    }

    /// Returns the number of edges `E`.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Returns the stalk dimension `d`.
    pub fn stalk_dim(&self) -> usize {
        self.stalk_dim
    }

    /// Appends a new vertex with the given stalk vector and returns its vertex index.
    ///
    /// # Panics
    /// Panics if `stalk.len() != self.stalk_dim`.
    pub fn add_node(&mut self, stalk: Vec<f32>) -> usize {
        assert_eq!(
            stalk.len(),
            self.stalk_dim,
            "stalk length {} does not match stalk_dim {}",
            stalk.len(),
            self.stalk_dim
        );
        let id = self.stalks.len();
        self.stalks.push(stalk);
        id
    }

    /// Updates the stalk vector for vertex `node`.
    ///
    /// # Panics
    /// Panics if `node >= self.num_nodes()` or `stalk.len() != self.stalk_dim`.
    pub fn set_stalk(&mut self, node: usize, stalk: Vec<f32>) {
        assert!(node < self.stalks.len(), "node index {node} out of bounds");
        assert_eq!(
            stalk.len(),
            self.stalk_dim,
            "stalk length {} does not match stalk_dim {}",
            stalk.len(),
            self.stalk_dim
        );
        self.stalks[node] = stalk;
    }

    /// Returns the stalk vector for `node`, if in bounds.
    pub fn stalk(&self, node: usize) -> Option<&[f32]> {
        self.stalks.get(node).map(Vec::as_slice)
    }

    /// Returns a slice of all edges in the sheaf.
    pub fn edges(&self) -> &[SheafEdge] {
        &self.edges
    }

    /// Adds an undirected relation edge `e = (u, v)` with restriction maps `(map_u, map_v)` and `weight > 0`.
    ///
    /// # Panics
    /// Panics if `u` or `v` is out of bounds, `weight <= 0.0` or non-finite, or a `Dense` map does not have `d * d` entries.
    pub fn add_edge(
        &mut self,
        u: usize,
        v: usize,
        map_u: RestrictionMap,
        map_v: RestrictionMap,
        weight: f32,
    ) -> usize {
        self.add_edge_inner(u, v, map_u, map_v, weight, None)
    }

    /// Adds an undirected relation edge with an explicit external `edge_id`.
    pub fn add_edge_with_id(
        &mut self,
        u: usize,
        v: usize,
        map_u: RestrictionMap,
        map_v: RestrictionMap,
        weight: f32,
        edge_id: u64,
    ) -> usize {
        self.add_edge_inner(u, v, map_u, map_v, weight, Some(edge_id))
    }

    /// Convenience helper for an agreement / equivalence edge (`x_u == x_v`).
    pub fn add_agreement_edge(&mut self, u: usize, v: usize, weight: f32) -> usize {
        self.add_edge(u, v, RestrictionMap::Identity, RestrictionMap::Identity, weight)
    }

    /// Convenience helper for a contradiction / opposition edge (`x_u == -x_v`).
    pub fn add_contradiction_edge(&mut self, u: usize, v: usize, weight: f32) -> usize {
        self.add_edge(u, v, RestrictionMap::Identity, RestrictionMap::Negation, weight)
    }

    /// Convenience helper for a transport edge (`map_u_to_v * x_u == x_v`).
    pub fn add_transport_edge(
        &mut self,
        u: usize,
        v: usize,
        map_u_to_v: RestrictionMap,
        weight: f32,
    ) -> usize {
        self.add_edge(u, v, map_u_to_v, RestrictionMap::Identity, weight)
    }

    fn add_edge_inner(
        &mut self,
        u: usize,
        v: usize,
        map_u: RestrictionMap,
        map_v: RestrictionMap,
        weight: f32,
        edge_id: Option<u64>,
    ) -> usize {
        assert!(u < self.stalks.len(), "node u={u} out of bounds");
        assert!(v < self.stalks.len(), "node v={v} out of bounds");
        assert!(
            weight > 0.0 && weight.is_finite(),
            "edge weight must be finite and > 0, got {weight}"
        );
        let expected_dense = self.stalk_dim * self.stalk_dim;
        if let RestrictionMap::Dense(ref m) = map_u {
            assert_eq!(
                m.len(),
                expected_dense,
                "map_u Dense matrix must have {} elements",
                expected_dense
            );
        }
        if let RestrictionMap::Dense(ref m) = map_v {
            assert_eq!(
                m.len(),
                expected_dense,
                "map_v Dense matrix must have {} elements",
                expected_dense
            );
        }
        let idx = self.edges.len();
        self.edges.push(SheafEdge {
            u,
            v,
            map_u,
            map_v,
            weight,
            edge_id,
        });
        idx
    }

    /// Computes the coboundary residual `delta_e(x) = F_{u->e} x_u - F_{v->e} x_v` for `edge_idx`.
    pub fn edge_residual(&self, edge_idx: usize) -> Vec<f32> {
        let edge = &self.edges[edge_idx];
        let d = self.stalk_dim;
        let mut fu = vec![0.0f32; d];
        let mut fv = vec![0.0f32; d];
        edge.map_u.apply(&self.stalks[edge.u], &mut fu);
        edge.map_v.apply(&self.stalks[edge.v], &mut fv);
        for (a, b) in fu.iter_mut().zip(fv.iter()) {
            *a -= *b;
        }
        fu
    }

    /// Computes per-edge disagreement energy `w_e * ||F_{u->e} x_u - F_{v->e} x_v||_2^2`.
    pub fn edge_disagreement(&self, edge_idx: usize) -> f32 {
        let residual = self.edge_residual(edge_idx);
        let norm_sq: f32 = residual.iter().map(|&r| r * r).sum();
        self.edges[edge_idx].weight * norm_sq
    }

    /// Computes the global Dirichlet / Sheaf Energy `E(x) = x^T L_F x = sum_e w_e ||delta_e(x)||_2^2`.
    pub fn sheaf_energy(&self) -> f32 {
        let d = self.stalk_dim;
        if d == 0 || self.edges.is_empty() {
            return 0.0;
        }
        let mut fu = vec![0.0f32; d];
        let mut fv = vec![0.0f32; d];
        let mut total = 0.0f32;
        for edge in &self.edges {
            edge.map_u.apply(&self.stalks[edge.u], &mut fu);
            edge.map_v.apply(&self.stalks[edge.v], &mut fv);
            let mut norm_sq = 0.0f32;
            for (&a, &b) in fu.iter().zip(fv.iter()) {
                let diff = a - b;
                norm_sq += diff * diff;
            }
            total += edge.weight * norm_sq;
        }
        total
    }

    /// Computes the scale-invariant normalized Sheaf Energy `E(x) / sum_v ||x_v||_2^2`.
    /// Returns `0.0` if all stalk vectors are zero or empty.
    pub fn normalized_sheaf_energy(&self) -> f32 {
        let norm_sq: f32 = self
            .stalks
            .iter()
            .flat_map(|s| s.iter())
            .map(|&x| x * x)
            .sum();
        if norm_sq <= 1e-12 {
            return 0.0;
        }
        self.sheaf_energy() / norm_sq
    }

    /// Applies the Sheaf Laplacian `L_F x = delta^T W delta x` to the current stalks.
    pub fn apply_laplacian(&self) -> Vec<Vec<f32>> {
        let n = self.stalks.len();
        let d = self.stalk_dim;
        let mut out = vec![vec![0.0f32; d]; n];
        if d == 0 || self.edges.is_empty() {
            return out;
        }
        let mut fu = vec![0.0f32; d];
        let mut fv = vec![0.0f32; d];
        let mut delta = vec![0.0f32; d];
        for edge in &self.edges {
            edge.map_u.apply(&self.stalks[edge.u], &mut fu);
            edge.map_v.apply(&self.stalks[edge.v], &mut fv);
            for i in 0..d {
                delta[i] = fu[i] - fv[i];
            }
            edge.map_u
                .apply_transpose_add(&delta, edge.weight, &mut out[edge.u]);
            edge.map_v
                .apply_transpose_add(&delta, -edge.weight, &mut out[edge.v]);
        }
        out
    }

    /// Runs standard Sheaf Diffusion (gradient flow `x_{t+1} = x_t - step_size * L_F x_t`)
    /// for `steps` iterations and returns the final [`sheaf_energy`](Self::sheaf_energy).
    pub fn diffuse(&mut self, steps: usize, step_size: f32) -> f32 {
        self.diffuse_with_options(steps, step_size, false, &[])
    }

    /// Runs Sheaf Diffusion with optional per-node L2 normalization and fixed anchor nodes.
    ///
    /// - When `normalize_stalks` is `true`, each non-anchor vertex with `||x_v||_2 > 1e-12`
    ///   is projected back onto the unit sphere after each step. This prevents frustrated
    ///   (`H^1 != 0`) components from collapsing trivially to `x = 0`, keeping `E(x) > 0`.
    /// - Vertices listed in `anchors` remain fixed throughout diffusion.
    pub fn diffuse_with_options(
        &mut self,
        steps: usize,
        step_size: f32,
        normalize_stalks: bool,
        anchors: &[usize],
    ) -> f32 {
        let n = self.stalks.len();
        let d = self.stalk_dim;
        if n == 0 || d == 0 || self.edges.is_empty() || steps == 0 {
            return self.sheaf_energy();
        }

        let mut is_anchor = vec![false; n];
        for &a in anchors {
            if a < n {
                is_anchor[a] = true;
            }
        }

        for _ in 0..steps {
            let lx = self.apply_laplacian();
            for v in 0..n {
                if is_anchor[v] {
                    continue;
                }
                let stalk = &mut self.stalks[v];
                let grad = &lx[v];
                for (x, &g) in stalk.iter_mut().zip(grad.iter()) {
                    *x -= step_size * g;
                }
                if normalize_stalks {
                    let norm_sq: f32 = stalk.iter().map(|&x| x * x).sum();
                    if norm_sq > 1e-12 {
                        let inv_norm = norm_sq.sqrt().recip();
                        for x in stalk.iter_mut() {
                            *x *= inv_norm;
                        }
                    }
                }
            }
        }

        self.sheaf_energy()
    }

    /// Runs per-edge disagreement analysis and fundamental-cycle holonomy cohomology detection (`H^1 != 0`).
    ///
    /// Uses a default holonomy tolerance of `1e-3` on `||H - I||_F`.
    pub fn detect_contradictions(&self) -> ContradictionReport {
        self.detect_contradictions_with_tol(1e-3)
    }

    /// Same as [`detect_contradictions`](Self::detect_contradictions) with a custom holonomy tolerance.
    pub fn detect_contradictions_with_tol(&self, holonomy_tol: f32) -> ContradictionReport {
        let total_energy = self.sheaf_energy();
        let normalized_energy = self.normalized_sheaf_energy();

        let mut top_conflicting_edges = Vec::with_capacity(self.edges.len());
        for (idx, edge) in self.edges.iter().enumerate() {
            let residual = self.edge_residual(idx);
            let norm_sq: f32 = residual.iter().map(|&r| r * r).sum();
            let disagreement = edge.weight * norm_sq;
            top_conflicting_edges.push(EdgeConflict {
                edge_index: idx,
                edge_id: edge.edge_id,
                u: edge.u,
                v: edge.v,
                disagreement,
                residual_norm: norm_sq.sqrt(),
            });
        }
        top_conflicting_edges.sort_by(|a, b| b.disagreement.total_cmp(&a.disagreement));

        let frustrated_cycles = self.detect_frustrated_cycles(holonomy_tol);
        let has_h1_obstruction = !frustrated_cycles.is_empty();

        ContradictionReport {
            total_energy,
            normalized_energy,
            has_h1_obstruction,
            top_conflicting_edges,
            frustrated_cycles,
        }
    }

    /// Finds a BFS fundamental cycle basis across all connected components and checks
    /// the parallel-transport holonomy `H` around each fundamental cycle.
    fn detect_frustrated_cycles(&self, holonomy_tol: f32) -> Vec<FrustratedCycle> {
        let n = self.stalks.len();
        let d = self.stalk_dim;
        if n == 0 || d == 0 || self.edges.is_empty() {
            return Vec::new();
        }

        // Build adjacency list: node -> Vec<(neighbor, edge_idx)>.
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (edge_idx, e) in self.edges.iter().enumerate() {
            adj[e.u].push((e.v, edge_idx));
            if e.u != e.v {
                adj[e.v].push((e.u, edge_idx));
            }
        }

        let mut visited = vec![false; n];
        let mut parent = vec![usize::MAX; n];
        let mut parent_edge = vec![usize::MAX; n];
        let mut depth = vec![0usize; n];
        let mut is_tree_edge = vec![false; self.edges.len()];

        // BFS spanning forest across all connected components.
        let mut queue = VecDeque::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            parent[start] = start;
            depth[start] = 0;
            queue.push_back(start);

            while let Some(curr) = queue.pop_front() {
                for &(next, edge_idx) in &adj[curr] {
                    if !visited[next] {
                        visited[next] = true;
                        parent[next] = curr;
                        parent_edge[next] = edge_idx;
                        depth[next] = depth[curr] + 1;
                        is_tree_edge[edge_idx] = true;
                        queue.push_back(next);
                    }
                }
            }
        }

        // Every non-tree (chord) edge defines a unique fundamental cycle.
        let mut frustrated = Vec::new();
        for (edge_idx, edge) in self.edges.iter().enumerate() {
            if is_tree_edge[edge_idx] {
                continue;
            }

            let steps = build_fundamental_cycle_steps(
                edge.u,
                edge.v,
                edge_idx,
                &parent,
                &parent_edge,
                &depth,
            );

            let (holonomy_deviation, holonomy_trace) = self.cycle_holonomy(&steps);
            if holonomy_deviation > holonomy_tol {
                let nodes = steps.iter().map(|&(from, _, _)| from).collect();
                let edge_indices = steps.iter().map(|&(_, _, e_idx)| e_idx).collect();
                frustrated.push(FrustratedCycle {
                    nodes,
                    edge_indices,
                    holonomy_deviation,
                    holonomy_trace,
                });
            }
        }

        frustrated.sort_by(|a, b| b.holonomy_deviation.total_cmp(&a.holonomy_deviation));
        frustrated
    }

    /// Computes `(||H - I||_F, tr(H))` for the parallel-transport holonomy around a directed cycle.
    ///
    /// Uses an `O(cycle_len)` scalar fast path whenever every edge in the cycle uses
    /// scalar/signed restriction maps (`Identity`, `Negation`, `Scale`), avoiding `O(d^3)`
    /// dense matrix multiplications completely.
    fn cycle_holonomy(&self, steps: &[(usize, usize, usize)]) -> (f32, f32) {
        let d = self.stalk_dim;

        // Fast path: all scalar/signed maps (`Identity`, `Negation`, `Scale`) -> O(cycle_len)!
        let mut scalar_prod = 1.0f32;
        let mut all_scalar = true;
        for &(from, to, edge_idx) in steps {
            let edge = &self.edges[edge_idx];
            let (map_src, map_dst) = if from == edge.u && to == edge.v {
                (&edge.map_u, &edge.map_v)
            } else {
                (&edge.map_v, &edge.map_u)
            };
            let s_src = match map_src {
                RestrictionMap::Identity => Some(1.0f32),
                RestrictionMap::Negation => Some(-1.0f32),
                RestrictionMap::Scale(s) => Some(*s),
                RestrictionMap::Dense(_) => None,
            };
            let s_dst = match map_dst {
                RestrictionMap::Identity => Some(1.0f32),
                RestrictionMap::Negation => Some(-1.0f32),
                RestrictionMap::Scale(s) => Some(*s),
                RestrictionMap::Dense(_) => None,
            };
            match (s_src, s_dst) {
                (Some(a), Some(b)) => {
                    if b.abs() < 1e-12 {
                        return (f32::INFINITY, 0.0);
                    }
                    scalar_prod *= a / b;
                }
                _ => {
                    all_scalar = false;
                    break;
                }
            }
        }
        if all_scalar {
            let df = d as f32;
            let dev = (scalar_prod - 1.0).abs() * df.sqrt();
            let trace = scalar_prod * df;
            return (dev, trace);
        }

        let mut holonomy = eye(d);

        for &(from, to, edge_idx) in steps {
            let edge = &self.edges[edge_idx];
            let (map_src, map_dst) = if from == edge.u && to == edge.v {
                (&edge.map_u, &edge.map_v)
            } else {
                (&edge.map_v, &edge.map_u)
            };

            // Consistency on edge: F_src x_src == F_dst x_dst => x_dst = F_dst^{-1} F_src x_src.
            let Some(inv_dst) = map_dst.inverse_dense(d) else {
                return (f32::INFINITY, 0.0);
            };
            let src_dense = map_src.to_dense(d);
            let transport = mat_mul(&inv_dst, &src_dense, d);
            holonomy = mat_mul(&transport, &holonomy, d);
        }

        let mut dev_sq = 0.0f32;
        let mut trace = 0.0f32;
        for i in 0..d {
            for j in 0..d {
                let val = holonomy[i * d + j];
                if i == j {
                    trace += val;
                    let diff = val - 1.0;
                    dev_sq += diff * diff;
                } else {
                    dev_sq += val * val;
                }
            }
        }

        (dev_sq.sqrt(), trace)
    }
}

/// Builds the ordered directed cycle steps `(from, to, edge_idx)` for chord edge `(u, v, chord_idx)`.
fn build_fundamental_cycle_steps(
    u: usize,
    v: usize,
    chord_idx: usize,
    parent: &[usize],
    parent_edge: &[usize],
    depth: &[usize],
) -> Vec<(usize, usize, usize)> {
    // Find LCA of u and v in the BFS tree.
    let mut a = u;
    let mut b = v;
    while depth[a] > depth[b] {
        a = parent[a];
    }
    while depth[b] > depth[a] {
        b = parent[b];
    }
    while a != b {
        a = parent[a];
        b = parent[b];
    }
    let lca = a;

    // Path from lca down to u.
    let mut up_u = Vec::new();
    let mut cur = u;
    while cur != lca {
        let p = parent[cur];
        let e = parent_edge[cur];
        up_u.push((p, cur, e));
        cur = p;
    }
    up_u.reverse();

    // Chord step u -> v.
    up_u.push((u, v, chord_idx));

    // Path from v up to lca.
    cur = v;
    while cur != lca {
        let p = parent[cur];
        let e = parent_edge[cur];
        up_u.push((cur, p, e));
        cur = p;
    }

    up_u
}

/// Returns the `d x d` identity matrix in row-major order.
fn eye(d: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; d * d];
    for i in 0..d {
        m[i * d + i] = 1.0;
    }
    m
}

/// Multiplies two `d x d` row-major matrices `A * B`.
fn mat_mul(a: &[f32], b: &[f32], d: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; d * d];
    for i in 0..d {
        for k in 0..d {
            let aik = a[i * d + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..d {
                c[i * d + j] += aik * b[k * d + j];
            }
        }
    }
    c
}

/// Inverts a `d x d` row-major matrix using Gauss-Jordan elimination with partial pivoting.
fn invert_matrix(a: &[f32], d: usize) -> Option<Vec<f32>> {
    if d == 0 {
        return Some(Vec::new());
    }
    let mut aug = vec![0.0f64; d * 2 * d];
    for i in 0..d {
        for j in 0..d {
            let val = a[i * d + j] as f64;
            if !val.is_finite() {
                return None;
            }
            aug[i * 2 * d + j] = val;
        }
        aug[i * 2 * d + d + i] = 1.0;
    }

    for col in 0..d {
        // Partial pivoting.
        let mut pivot_row = col;
        let mut max_val = aug[col * 2 * d + col].abs();
        for row in (col + 1)..d {
            let v = aug[row * 2 * d + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val <= 1e-12 {
            return None;
        }
        if pivot_row != col {
            for j in 0..(2 * d) {
                aug.swap(col * 2 * d + j, pivot_row * 2 * d + j);
            }
        }

        let pivot = aug[col * 2 * d + col];
        for j in col..(2 * d) {
            aug[col * 2 * d + j] /= pivot;
        }

        for row in 0..d {
            if row == col {
                continue;
            }
            let factor = aug[row * 2 * d + col];
            if factor == 0.0 {
                continue;
            }
            for j in col..(2 * d) {
                aug[row * 2 * d + j] -= factor * aug[col * 2 * d + j];
            }
        }
    }

    let mut inv = vec![0.0f32; d * d];
    for i in 0..d {
        for j in 0..d {
            inv[i * d + j] = aug[i * 2 * d + d + j] as f32;
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn consistent_triangle_has_no_obstruction_and_diffuses_to_zero() {
        // A == B, B == C, C == A with noisy initial stalks in R^3.
        let mut sheaf = CellularSheaf::from_stalks(vec![
            vec![1.0, 0.2, -0.5],
            vec![0.4, -0.8, 0.3],
            vec![-0.2, 0.6, 1.1],
        ]);
        sheaf.add_agreement_edge(0, 1, 1.0);
        sheaf.add_agreement_edge(1, 2, 1.0);
        sheaf.add_agreement_edge(2, 0, 1.0);

        let initial_energy = sheaf.sheaf_energy();
        assert!(initial_energy > 1.0, "expected noisy initial energy > 1.0");

        let report = sheaf.detect_contradictions();
        assert!(!report.has_h1_obstruction);
        assert!(report.frustrated_cycles.is_empty());
        assert_eq!(report.top_conflicting_edges.len(), 3);

        // Gradient flow on L_F drives repairable noise to E ≈ 0 (global section H^0).
        let final_energy = sheaf.diffuse(200, 0.15);
        assert!(
            final_energy < 1e-4,
            "expected consistent triangle energy < 1e-4, got {final_energy}"
        );

        // All three stalks should converge to the exact same mean vector.
        let s0 = sheaf.stalk(0).unwrap();
        let s1 = sheaf.stalk(1).unwrap();
        let s2 = sheaf.stalk(2).unwrap();
        for i in 0..3 {
            assert!((s0[i] - s1[i]).abs() < 1e-3);
            assert!((s1[i] - s2[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn frustrated_triangle_kyoka_suigetsu_detects_h1_obstruction() {
        // A == B, B == C, C == -A: locally consistent on every edge, globally impossible!
        let mut sheaf = CellularSheaf::from_stalks(vec![
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
        ]);
        sheaf.add_edge_with_id(
            0,
            1,
            RestrictionMap::Identity,
            RestrictionMap::Identity,
            1.0,
            101,
        );
        sheaf.add_edge_with_id(
            1,
            2,
            RestrictionMap::Identity,
            RestrictionMap::Identity,
            1.0,
            102,
        );
        sheaf.add_edge_with_id(
            2,
            0,
            RestrictionMap::Identity,
            RestrictionMap::Negation,
            1.0,
            103,
        );

        let report = sheaf.detect_contradictions();
        assert!(report.has_h1_obstruction);
        assert_eq!(report.frustrated_cycles.len(), 1);

        let mut cycle_nodes = report.frustrated_cycles[0].nodes.clone();
        cycle_nodes.sort_unstable();
        assert_eq!(cycle_nodes, vec![0, 1, 2]);
        assert!(report.frustrated_cycles[0].holonomy_deviation > 1.0);

        // The conflicting edge (2, 0) initially carries all the disagreement.
        assert_eq!(report.top_conflicting_edges[0].edge_id, Some(103));
        assert!(report.top_conflicting_edges[0].disagreement > 3.5);

        // Under unit-norm-preserving diffusion (preventing trivial collapse to 0),
        // energy CANNOT vanish because H^1 != 0!
        let diffused_energy = sheaf.diffuse_with_options(300, 0.1, true, &[]);
        assert!(
            diffused_energy > 0.5,
            "frustrated triangle energy must remain strictly positive for unit stalks, got {diffused_energy}"
        );
        assert!(sheaf.normalized_sheaf_energy() > 0.1);
    }

    #[test]
    fn dense_orthogonal_rotation_holonomy_consistent_vs_frustrated() {
        // Case 1: 3 edges each rotating by 120 deg (2*pi/3) -> total 360 deg == Identity (H^1 == 0).
        let rot_120 = RestrictionMap::rotation_2d(2.0 * PI / 3.0);
        let mut consistent = CellularSheaf::from_stalks(vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![-1.0, 0.0],
        ]);
        consistent.add_transport_edge(0, 1, rot_120.clone(), 1.0);
        consistent.add_transport_edge(1, 2, rot_120.clone(), 1.0);
        consistent.add_transport_edge(2, 0, rot_120, 1.0);

        let report_ok = consistent.detect_contradictions();
        assert!(
            !report_ok.has_h1_obstruction,
            "3 x 120 deg rotation should have trivial holonomy, got {:?}",
            report_ok.frustrated_cycles
        );
        let energy_ok = consistent.diffuse(300, 0.15);
        assert!(
            energy_ok < 1e-4,
            "consistent 120 deg rotation triangle should diffuse to < 1e-4, got {energy_ok}"
        );

        // Case 2: 3 edges each rotating by 90 deg (pi/2) -> total 270 deg != Identity (H^1 != 0).
        let rot_90 = RestrictionMap::rotation_2d(PI / 2.0);
        let mut frustrated = CellularSheaf::from_stalks(vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![-1.0, 0.0],
        ]);
        frustrated.add_transport_edge(0, 1, rot_90.clone(), 1.0);
        frustrated.add_transport_edge(1, 2, rot_90.clone(), 1.0);
        frustrated.add_transport_edge(2, 0, rot_90, 1.0);

        let report_bad = frustrated.detect_contradictions();
        assert!(report_bad.has_h1_obstruction);
        assert_eq!(report_bad.frustrated_cycles.len(), 1);
        assert_eq!(report_bad.frustrated_cycles[0].nodes.len(), 3);
        // ||R(270 deg) - I||_F = sqrt((-1)^2 + 1^2 + (-1)^2 + (-1)^2) = 2.0
        assert!(
            (report_bad.frustrated_cycles[0].holonomy_deviation - 2.0).abs() < 1e-3,
            "expected holonomy deviation ~2.0, got {}",
            report_bad.frustrated_cycles[0].holonomy_deviation
        );

        let energy_bad = frustrated.diffuse_with_options(300, 0.1, true, &[]);
        assert!(
            energy_bad > 0.5,
            "frustrated 90 deg rotation triangle must retain positive energy, got {energy_bad}"
        );
    }

    #[test]
    fn disconnected_components_and_empty_graph_edge_cases() {
        // 1. Completely empty graph.
        let mut empty = CellularSheaf::new(0, 0);
        assert_eq!(empty.sheaf_energy(), 0.0);
        assert_eq!(empty.normalized_sheaf_energy(), 0.0);
        assert_eq!(empty.diffuse(10, 0.1), 0.0);
        let empty_report = empty.detect_contradictions();
        assert!(!empty_report.has_h1_obstruction);
        assert!(empty_report.top_conflicting_edges.is_empty());
        assert!(empty_report.frustrated_cycles.is_empty());
        assert!(!empty_report.total_energy.is_nan());
        assert!(!empty_report.normalized_energy.is_nan());

        // 2. Nodes with zero edges and zero stalks.
        let isolated = CellularSheaf::new(4, 3);
        let iso_report = isolated.detect_contradictions();
        assert!(!iso_report.has_h1_obstruction);
        assert_eq!(iso_report.total_energy, 0.0);
        assert_eq!(iso_report.normalized_energy, 0.0);

        // 3. Disconnected graph:
        //    Component A (nodes 0, 1, 2): consistent triangle.
        //    Component B (node 3): isolated node.
        //    Component C (nodes 4, 5, 6): frustrated triangle.
        let mut disc = CellularSheaf::from_stalks(vec![
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 0.0],
        ]);
        disc.add_agreement_edge(0, 1, 1.0);
        disc.add_agreement_edge(1, 2, 1.0);
        disc.add_agreement_edge(2, 0, 1.0);

        disc.add_agreement_edge(4, 5, 1.0);
        disc.add_agreement_edge(5, 6, 1.0);
        disc.add_contradiction_edge(6, 4, 1.0);

        let report = disc.detect_contradictions();
        assert!(report.has_h1_obstruction);
        assert_eq!(report.frustrated_cycles.len(), 1);
        let mut cycle_nodes = report.frustrated_cycles[0].nodes.clone();
        cycle_nodes.sort_unstable();
        assert_eq!(cycle_nodes, vec![4, 5, 6]);
        assert!(!report.total_energy.is_nan());
        assert!(!report.normalized_energy.is_nan());
    }

    #[test]
    fn scale_restriction_and_anchored_diffusion() {
        // Consistent scale cycle: x_1 = 2 * x_0, x_2 = 0.5 * x_1, x_0 = x_2 => holonomy = 1.0.
        let mut sheaf = CellularSheaf::from_stalks(vec![vec![1.0], vec![0.0], vec![0.0]]);
        sheaf.add_transport_edge(0, 1, RestrictionMap::Scale(2.0), 1.0);
        sheaf.add_transport_edge(1, 2, RestrictionMap::Scale(0.5), 1.0);
        sheaf.add_agreement_edge(2, 0, 1.0);

        let report = sheaf.detect_contradictions();
        assert!(!report.has_h1_obstruction);

        // Hold node 0 anchored at [1.0]; node 1 should converge to [2.0] and node 2 to [1.0].
        let energy = sheaf.diffuse_with_options(400, 0.1, false, &[0]);
        assert!(energy < 1e-4, "expected anchored energy < 1e-4, got {energy}");
        assert!((sheaf.stalk(0).unwrap()[0] - 1.0).abs() < 1e-6);
        assert!((sheaf.stalk(1).unwrap()[0] - 2.0).abs() < 1e-2);
        assert!((sheaf.stalk(2).unwrap()[0] - 1.0).abs() < 1e-2);
    }

    #[test]
    fn parallel_conflicting_edges_detect_two_node_frustrated_cycle() {
        let mut sheaf = CellularSheaf::from_stalks(vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
        sheaf.add_agreement_edge(0, 1, 1.0);
        sheaf.add_contradiction_edge(0, 1, 1.0);

        let report = sheaf.detect_contradictions();
        assert!(report.has_h1_obstruction);
        assert_eq!(report.frustrated_cycles.len(), 1);
        let mut nodes = report.frustrated_cycles[0].nodes.clone();
        nodes.sort_unstable();
        assert_eq!(nodes, vec![0, 1]);
    }
}
