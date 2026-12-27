//! A [`MobiusConeIndex`] that looks after itself, for points that come and go all the time.
//!
//! On its own that index compares new points one by one until somebody calls `build`, and keeps the
//! cones it once made. [`LiveCones`] sorts new points in after every few hundred that wait, and makes
//! all cones anew whenever as many points have come in as there were the last time. So a point is
//! sorted a few times at most, however many there are.
//!
//! It keeps the tangent vectors as they came. Cones are always made from those: local coordinates in
//! `f16` would lose a little each time, and a lot in the wide cones that the first few points get.
//! They also give the exact distances of the best hits.

use std::sync::Arc;

use crate::vector::hyperbolic::HyperbolicHit;
use crate::vector::mobius::{MAX_TANGENT_RADIUS, MobiusConeIndex, MobiusConfig, square_distance, tangent_factor};

/// So many points may wait, which every search compares one by one.
const MOST_WAITING: usize = 256;
/// Candidates to compare by local coordinates, at least. It costs next to nothing to look at a few
/// more, and without clusters in the data 64 are too few.
const LEAST_RERANK: usize = 128;
const RADIUS_BUCKETS: usize = 1024;
/// A band of radii with at most so many points, or one in so many of all, is searched by comparing
/// each of them exactly.
const FEW: usize = 512;
const FEW_OF: usize = 64;

#[derive(Debug)]
struct Point {
    tangent: Box<[f32]>,
    radius: Option<f32>,
    /// The spatial coordinates are the tangent vector times this.
    times: f64,
    x0: f64,
    /// How far from the origin that is.
    distance: f32,
}

impl Point {
    fn new(tangent: &[f32], radius: Option<f32>) -> Self {
        let times = tangent_factor(tangent, radius, 1.0);
        let square: f64 = tangent.iter().map(|&x| (f64::from(x) * times).powi(2)).sum();
        let distance = match radius {
            Some(r) if square > 0.0 => r.min(MAX_TANGENT_RADIUS as f32),
            _ => square.sqrt().asinh() as f32,
        };
        Self { tangent: tangent.into(), radius, times, x0: (1.0 + square).sqrt(), distance }
    }

    /// Never less for a larger distance.
    fn bucket(distance: f32) -> usize {
        let part = distance / MAX_TANGENT_RADIUS as f32;
        ((part * RADIUS_BUCKETS as f32) as usize).min(RADIUS_BUCKETS - 1)
    }

    /// `cosh` of the distance to a point, given by its coordinates.
    fn cosh(&self, q0: f64, qs: &[f64]) -> f64 {
        // The same as `q0 * x0 - <q, x>`, but far out that is a small difference of two large
        // numbers, and for close points this is not.
        let square = square_distance(&self.tangent, self.times, qs);
        1.0 + 0.5 * (square - (q0 - self.x0).powi(2)).max(0.0)
    }
}

/// Hyperbolic index with curvature 1 over tangent vectors at the origin. Ids are positions, so they
/// should be small.
pub(crate) struct LiveCones {
    index: MobiusConeIndex,
    points: Vec<Option<Arc<Point>>>,
    /// The points with their distance from the origin and by it, in no order within a bucket, and
    /// where in its bucket each of them is.
    by_radius: Vec<Vec<(f32, u32)>>,
    bucket_pos: Vec<u32>,
    /// Points that have come in since all cones were made, and how many there were then.
    came: usize,
    sorted: usize,
}

/// All cones made anew, or what it takes to do that without a hold on the index.
pub(crate) struct Regroup {
    index: MobiusConeIndex,
    points: Vec<Option<Arc<Point>>>,
}

impl Regroup {
    /// Takes about as long as it took to insert all of the points.
    pub(crate) fn build(&mut self) {
        for (id, point) in self.points.iter().enumerate() {
            if let Some(point) = point {
                self.index.insert_tangent(id as u64, &point.tangent, point.radius);
            }
        }
        self.index.build();
    }
}

impl LiveCones {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            index: MobiusConeIndex::new(MobiusConfig::new(dim)),
            points: Vec::new(),
            by_radius: vec![Vec::new(); RADIUS_BUCKETS],
            bucket_pos: Vec::new(),
            came: 0,
            sorted: 0,
        }
    }

    pub(crate) fn dim(&self) -> usize {
        self.index.config().dim
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Inserts or updates a point. A `radius` replaces the length of the vector. One that is not
    /// finite is never found.
    pub(crate) fn insert(&mut self, id: usize, tangent: &[f32], radius: Option<f32>) {
        self.delete(id);
        let point = Point::new(tangent, radius);
        if !point.x0.is_finite() {
            return;
        }
        if id >= self.points.len() {
            self.points.resize_with(id + 1, || None);
            self.bucket_pos.resize(id + 1, 0);
        }
        let bucket = &mut self.by_radius[Point::bucket(point.distance)];
        self.bucket_pos[id] = bucket.len() as u32;
        bucket.push((point.distance, id as u32));
        self.points[id] = Some(Arc::new(point));
        self.index.insert_tangent(id as u64, tangent, radius);
        self.came += 1;
    }

    pub(crate) fn delete(&mut self, id: usize) {
        let Some(point) = self.points.get_mut(id).and_then(Option::take) else {
            return;
        };
        let (bucket, at) = (&mut self.by_radius[Point::bucket(point.distance)], self.bucket_pos[id]);
        bucket.swap_remove(at as usize);
        if let Some(&(_, moved)) = bucket.get(at as usize) {
            self.bucket_pos[moved as usize] = at;
        }
        self.index.delete(id as u64);
    }

    /// To be called after points came in. Sorts them in if enough of them wait. Every now and then it
    /// instead returns something to [`build`](Regroup::build) and hand to [`adopt`](Self::adopt).
    /// Until then, and also if that never happens, the index works, only not as fast.
    pub(crate) fn sort_in(&mut self) -> Option<Regroup> {
        if self.came >= self.sorted.max(MOST_WAITING) {
            (self.came, self.sorted) = (0, self.index.len());
            let index = MobiusConeIndex::new(self.index.config());
            return Some(Regroup { index, points: self.points.clone() });
        }
        if self.index.pending_len() >= MOST_WAITING {
            self.index.build();
        }
        None
    }

    /// The same after a first load of any number of points, all at once. They wait already, so this
    /// takes no second copy of them.
    pub(crate) fn sort_first(&mut self) {
        debug_assert_eq!(self.index.num_cones(), 0);
        if self.index.pending_len() >= MOST_WAITING {
            self.index.build();
            (self.came, self.sorted) = (0, self.index.len());
        }
    }

    /// Takes over cones that were made meanwhile, and catches up on what has changed since.
    pub(crate) fn adopt(&mut self, made: Regroup) {
        let Regroup { mut index, points } = made;
        if index.config().dim != self.dim() {
            return;
        }
        for id in 0..points.len().max(self.points.len()) {
            let [then, now] = [&points, &self.points].map(|p| p.get(id).and_then(Option::as_ref));
            match (then, now) {
                (Some(then), Some(now)) if Arc::ptr_eq(then, now) => {}
                (_, Some(now)) => index.insert_tangent(id as u64, &now.tangent, now.radius),
                (Some(_), None) => _ = index.delete(id as u64),
                (None, None) => {}
            }
        }
        self.index = index;
    }

    /// The points in a band of radii, or `None` if that takes a look at more than a few.
    fn few_in_band(&self, (min, max): (f32, f32)) -> Option<Vec<u32>> {
        if min > max {
            return Some(Vec::new());
        }
        let most = FEW.max(self.index.len() / FEW_OF);
        // Like everywhere else a limit that is NaN is none.
        let first = Point::bucket(min);
        let last = if max.is_nan() { RADIUS_BUCKETS - 1 } else { Point::bucket(max) };
        // Only the outer two buckets can have points outside of the band.
        let inner = self.by_radius.get(first + 1..last).unwrap_or_default();
        if inner.iter().map(Vec::len).sum::<usize>() > most {
            return None;
        }
        let mut few = Vec::new();
        for &(distance, id) in self.by_radius[first..=last].iter().flatten() {
            if distance < min || distance > max {
                continue;
            }
            if few.len() == most {
                return None;
            }
            few.push(id);
        }
        Some(few)
    }

    /// The `k` closest points to a tangent vector, closest first, of those with a radius within the
    /// limits if there are any.
    pub(crate) fn search(
        &self,
        query: &[f32],
        radius: Option<f32>,
        band: Option<(f32, f32)>,
        k: usize,
        rerank_candidates: usize,
    ) -> Vec<HyperbolicHit> {
        let candidates = band.and_then(|band| self.few_in_band(band)).unwrap_or_else(|| {
            // The order by local coordinates is all but right, so a few more are enough to find the
            // best.
            let some = k.saturating_add(k.clamp(8, 64));
            let rerank = rerank_candidates.max(LEAST_RERANK).max(k.saturating_mul(4));
            let hits = self.index.search_tangent_in_band(query, radius, band, some, rerank);
            hits.iter().map(|hit| hit.id as u32).collect()
        });
        let times = tangent_factor(query, radius, 1.0);
        let query: Vec<f64> = query.iter().map(|&x| f64::from(x) * times).collect();
        let q0 = (1.0 + query.iter().map(|x| x * x).sum::<f64>()).sqrt();
        if !q0.is_finite() {
            return Vec::new();
        }
        let mut hits: Vec<(f64, u32, f32)> = (candidates.into_iter())
            .filter_map(|id| {
                let point = self.points[id as usize].as_deref()?;
                let out = band.is_some_and(|(min, max)| point.distance < min || point.distance > max);
                (!out).then(|| (point.cosh(q0, &query), id, point.distance))
            })
            .collect();
        let order = |a: &(f64, u32, f32), b: &(f64, u32, f32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if k < hits.len() {
            hits.select_nth_unstable_by(k, order);
            hits.truncate(k);
        }
        hits.sort_unstable_by(order);
        (hits.into_iter())
            .map(|(cosh, id, radius)| HyperbolicHit {
                id: id.into(),
                distance: cosh.acosh() as f32,
                score: cosh as f32,
                radius,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(i: usize) -> Vec<f32> {
        (0..8).map(|j| ((i * 7 + j * 13) as f32).sin()).collect()
    }

    #[test]
    fn cones_made_meanwhile_catch_up_with_what_changed() {
        let mut cones = LiveCones::new(8);
        for i in 0..MOST_WAITING - 1 {
            cones.insert(i, &point(i), Some(9.0));
            assert!(cones.sort_in().is_none());
        }
        cones.insert(400, &point(400), None);
        let mut made = cones.sort_in().expect("enough of them");
        // Meanwhile: one goes, one moves, one comes, and one comes back.
        cones.delete(3);
        cones.insert(4, &point(1_004), Some(5.0));
        cones.insert(500, &point(500), Some(2.0));
        cones.delete(5);
        cones.insert(5, &point(5), Some(9.0));
        assert!(cones.sort_in().is_none(), "a second time so soon");
        made.build();
        cones.adopt(made);
        assert!(cones.index.num_cones() > 0);
        let all = cones.search(&point(1), Some(9.0), None, usize::MAX, 0);
        let mut ids: Vec<_> = all.iter().map(|hit| hit.id).collect();
        ids.sort_unstable();
        let want: Vec<_> = (0..MOST_WAITING as u64 - 1).filter(|&id| id != 3).chain([400, 500]).collect();
        assert_eq!(ids, want);
        for (id, x, radius) in [(4, 1_004, 5.0), (5, 5, 9.0), (500, 500, 2.0)] {
            let hit = cones.search(&point(x), Some(radius), None, 1, 0)[0];
            assert_eq!((hit.id, hit.radius), (id, radius));
            assert!(hit.distance < 1e-3);
        }

        // Cones for vectors of another length are of no use.
        let made = Regroup { index: MobiusConeIndex::new(MobiusConfig::new(4)), points: Vec::new() };
        cones.adopt(made);
        assert_eq!((cones.dim(), cones.index.len()), (8, want.len()));
    }

    #[test]
    fn no_more_than_a_few_ever_wait() {
        let mut cones = LiveCones::new(8);
        for i in 0..5_000 {
            // Always farther out, so that no cone there is reaches the new ones.
            cones.insert(i, &point(i), Some(i as f32 / 400.0));
            if let Some(mut made) = cones.sort_in() {
                made.build();
                cones.adopt(made);
            }
            assert!(cones.index.pending_len() < MOST_WAITING);
        }
        assert_eq!(cones.index.len(), 5_000);
    }
}
