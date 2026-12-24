//! # The IVC key and the state hash
//!
//! `stateHash` (`LaneIVC.stateHash`) is one sponge pass under DR-018's domain: absorb
//! `ivc/state`, `pp ‖ i ‖ z0 ‖ zi ‖ digest(U)`, then squeeze `ivc/digest`, `w` elements. `pp` is
//! the key's four words and `digest(U)` the lane accumulator digest the step absorbs. At v1 the
//! state is 4 elements, so the pass absorbs 17. At `i = 0` and `i = 1`, `U` is
//! `u_⊥ = laneInitAcc`: the base case's `h_in` and `x` (`transition_base`), which
//! `vectors/lane_package/fprime_v1.json` holds. The input slot's order is `laneInSlot`'s, with the
//! lane accumulator in `laneAccSlot`'s order, `laneAccBytes`'s, and the verifier's reasons are
//! Lean's `StackIVC.IVCReject`, which `LaneIVC.verify` returns ([`IvcReject`](crate::IvcReject)).

use alloc::vec::Vec;

use pgl_arith::Fq;
use pgl_hash::pattern::tag;
use pgl_hash::{Hash, Record, Role};

use crate::circuit::fprime::assembly::LaneAssembly;
use crate::folding::{LaneAccumulator, LaneKey, LaneProtocol, LaneSetup};

/// DR-018's domain of the state hash.
pub(crate) const IVC_DOMAIN: &str = "ProtogaLattice/v1/ivc/poseidon2";
const COMPACT_STATE_DOMAIN: &str = "ProtogaLattice/v2/state-c0/poseidon2";

/// `F'`'s input slot before `z0` (`laneInSlot`), for public states of `w`: `h_in` and `x`, `w`
/// each, the key (`pp`'s 4 words) and `i`. `z0`, `z_i` and `z_{i+1}` follow, then `U_i`, `u_i` and
/// the proof.
pub(crate) fn slot_head(w: usize) -> usize {
    2 * w + 4 + 1
}

/// **The state hash's schedule** (`statePattern`): absorb `ivc/state`, squeeze `w` under
/// `ivc/digest`. Run under `Record` for the tag and under `Hash` for the digest.
fn state_schedule<R: Role>(r: &mut R, elems: &[Fq], w: usize) -> Vec<Fq> {
    r.absorb::<Fq>("ivc/state", elems.len(), &[elems]);
    r.squeeze::<Fq>("ivc/digest", w)
}

/// `stateHash ⟨key, i, z0, zi, U⟩` under `key`, the key being its `pp`, with `digest` the 4
/// elements of `U`'s accumulator digest (`LaneIVC.stateHash`: one sponge pass over
/// `pp ‖ i ‖ z0 ‖ zi ‖ digest(U)` under the step's parameter words).
pub(crate) fn state_hash(key: &LaneKey, i: u32, z0: &[Fq], zi: &[Fq], digest: &[Fq; 4]) -> Vec<Fq> {
    let shape = key.shape();
    let mut elems = Vec::with_capacity(4 + 1 + z0.len() + zi.len() + 4);
    elems.extend(key.pp().words());
    elems.push(Fq::reduce(i.into()));
    elems.extend_from_slice(z0);
    elems.extend_from_slice(zi);
    elems.extend(digest);
    let w = shape.state_width();
    let mut rec = Record::new();
    let _ = state_schedule(&mut rec, &elems, w);
    let domain = match key.protocol() {
        LaneProtocol::V1 => IVC_DOMAIN,
        LaneProtocol::CompactV2 => COMPACT_STATE_DOMAIN,
    };
    state_schedule(&mut Hash::new(tag(domain, &shape.param_words(), rec.pattern())), &elems, w)
}

/// The IVC verifier's key on the lane cube: the seeded setup of an application's [`LaneAssembly`]
/// under its package's profile, whose step key is the lane step's. Public. Only
/// [`LaneIvcKey::new`] builds one, and it takes a `LaneAssembly`, so [`verify_lane_ivc`](crate::verify_lane_ivc) and
/// [`LaneFinalProof::from_bytes`](crate::LaneFinalProof::from_bytes) take no key on `F'` alone, a complete CCS in which `z_{i+1}` is
/// free, and no key on any other CCS or layout. It takes no profile argument: `F'` checks folds of
/// the profile Lean emitted it for (carried by the assembly's package), so a key under another cap
/// of folds or another κ cannot accept proofs that no theorem covers.
///
/// A lane step's key is not an IVC key, so `verify_lane_ivc` refuses it at compile time.
///
/// ```compile_fail,E0308
/// # use protogalattice::{Fq, LaneAssembly, LaneIvcKey, LaneKey, verify_lane_ivc};
/// # fn check(step_key: LaneKey, assembly: LaneAssembly, seed: [u8; 32], z0: &[Fq], zn: &[Fq], proof: &[u8]) {
/// let key = LaneIvcKey::new(assembly, seed);
/// let _ = verify_lane_ivc(&step_key, 1, z0, zn, Some(proof));
/// # }
/// ```
///
/// With `&key` the same lines compile.
///
/// ```
/// # use protogalattice::{Fq, LaneAssembly, LaneIvcKey, LaneKey, verify_lane_ivc};
/// # fn check(step_key: LaneKey, assembly: LaneAssembly, seed: [u8; 32], z0: &[Fq], zn: &[Fq], proof: &[u8]) {
/// let key = LaneIvcKey::new(assembly, seed);
/// let _ = verify_lane_ivc(&key, 1, z0, zn, Some(proof));
/// # }
/// ```
///
/// ```compile_fail,E0061
/// # use protogalattice::{LaneAssembly, LaneIvcKey, Profile};
/// # fn check(assembly: LaneAssembly, seed: [u8; 32]) {
/// let _ = LaneIvcKey::new(assembly, Profile::V1.with_max_folds(65), seed);
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct LaneIvcKey {
    pub(super) setup: LaneSetup,
}

impl LaneIvcKey {
    /// The key of `assembly` on its layout under its package's profile, with the commitment key
    /// of `seed`: one sponge pass over the assembled CCS's words, for `pgl/pp`
    /// (`pp_laneFprimeIVC`). It consumes the assembly, so a verifier that builds its key before it
    /// reads the proof does not hold the two together.
    pub fn new(assembly: LaneAssembly, seed: [u8; 32]) -> LaneIvcKey {
        LaneIvcKey { setup: LaneSetup::from_assembly(assembly, seed) }
    }

    /// The lane step verifier's key, derived from this one.
    pub fn lane_key(&self) -> &LaneKey {
        self.setup.verifier_key()
    }

    /// The assembly's setup: its private matrices, its layout and its commitment key, which the
    /// compression reads (`crate::compress`).
    #[cfg(feature = "compress")]
    pub(crate) fn setup(&self) -> &LaneSetup {
        &self.setup
    }

    /// The prover's setup of the same assembly and seed, a copy of this key's. A prover that also
    /// holds the key takes its setup from it, so the assembled CCS is hashed once for `pgl/pp`, not
    /// twice.
    #[cfg(feature = "prover")]
    pub fn prover_setup(&self) -> LaneSetup {
        self.setup.clone()
    }

    #[cfg(test)]
    pub(crate) fn from_setup(setup: LaneSetup) -> LaneIvcKey {
        LaneIvcKey { setup }
    }

    /// `stateHash ⟨key, i, z0, zi, running⟩` (`LaneIVC.stateHash`): the output state a final proof
    /// of `i` steps from `z0` to `zi` must carry, with `running` its `U_i`.
    pub fn state_hash(&self, i: u32, z0: &[Fq], zi: &[Fq], running: &LaneAccumulator) -> Vec<Fq> {
        state_hash(self.lane_key(), i, z0, zi, running.digest())
    }
}
