//! Phase V1 — Online Zero-Training Vector Quantization (`FWHT` + `TurboQuant` + `QJL` + Extended `RaBitQ`).

pub mod fwht;
pub mod hyperbolic;
pub(crate) mod live_cones;
pub mod mobius;
pub mod turboquant;

pub use fwht::{RandomHadamardRotation, fwht_in_place};
pub use hyperbolic::{
    ConeSearchStats, HyperbolicConeIndex, HyperbolicConfig, HyperbolicHit, HyperbolicIndex,
    exp_map_origin, hyperbolic_radius, lorentz_distance, lorentz_inner, lorentz_to_poincare,
    poincare_distance, poincare_to_lorentz,
};
pub use mobius::{
    MobiusConeIndex, MobiusConfig, haversine_distance_f32, haversine_distance_f64,
    lorentz_boost_from_origin, lorentz_boost_to_origin, lorentz_distance_f64,
    polar_boost_from_origin,
};
pub use turboquant::{PreparedQuery, TurboQuantConfig, TurboQuantIndex, VectorHit};
