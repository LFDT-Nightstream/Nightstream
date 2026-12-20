import W24OpeningResolution

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

variable {B A : Type} (hash : Hash)
private theorem recorded {A : Type} {alg : Digest.Run (Point Id) B Input DigestValue A} {fs : Point Id → B}
    (clean : Clean alg fs hash) (point : Point Id) (record : List (Input × DigestValue))
    (honest : ∀ e ∈ record, e.2 = hash e.1 ∧ Sum.inr e.1 ∈ alg.trace fs hash)
    (logged : ∀ m, Sum.inr m ∈ alg.trace fs hash → hash m ∈ positions (.inl point) →
      (m, hash m) ∈ record)
    (m : Input) (d : DigestValue) (asked : Sum.inr m ∈ alg.trace fs hash)
    (eq : d = hash m) (visible : d ∈ positions (.inl point)) : Unique record m d := by
  subst d
  refine ⟨logged m asked visible, fun y member => ?_⟩
  have other := honest (y, hash m) member
  exact (Digest.Run.preimage fs positions clean.1 clean.2 asked).1 y other.2 other.1.symm

namespace Job

theorem lookup (x : Job Id) (digest : ByteArray → ByteArray) (y : Coupling.Y) (e t : DigestValue)
    (ok : verifyProof (x.publicFor (replies e t) y) x.proof = .verdict .accept)
    (queried : e = hash (.inl (x.blocks digest y).1) ∧ t = hash (.inr (x.blocks digest y).2))
    (k : ℕ) (hk : k < 568) (alg : Digest.Run (Point Id) B Input DigestValue A)
    (table : Key Id → B) (aux : Point Id → B) :
    let fs := oracle resolve select table aux hash alg []
    let addr := request (x.restored (replies e t) y) k
    let key := masked addr e t
    Clean alg fs hash →
    Sum.inr (.inl (x.blocks digest y).1) ∈ alg.trace fs hash →
    Sum.inr (.inr (x.blocks digest y).2) ∈ alg.trace fs hash →
    Sum.inl key ∈ alg.trace fs hash → fs key = table addr := by
  intro fs addr key clean askedE askedT asked
  refine oracle_lookup resolve select table aux hash alg positions key addr asked clean.2 ?_
  intro record honest logged
  apply x.resolved digest y e t ok hash queried k hk record
  · intro late
    refine recorded hash clean key record honest logged _ _ askedE queried.1 ?_
    simp only [positions, key, masked, addr, rank _ hk.le]
    exact List.mem_append_left _ (by simp [late])
  · intro late
    refine recorded hash clean key record honest logged _ _ askedT queried.2 ?_
    simp only [positions, key, masked, addr, rank _ hk.le]
    exact List.mem_append_right _ (by simp [late])

end Job

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.lookup
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
