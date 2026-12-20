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
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

namespace Result
variable (v : Result cfg)

def address (k : ℕ) := masked (request v.submission k) v.e v.t

theorem header_key (i : Fin 75) (u : PrefixLaw.Y)
    (prior : ∀ j : Fin 75, j.val < i.val → u j = v.reading.fields j) :
    header v.reading.packet i u = v.address i.val := by
  have eq : request (v.packet.initialPages u) i.val = request v.submission i.val := by
    apply Raw.request_eq
    intro j hj
    apply v.packet.initial_eq _ _ _ _ (by omega)
    intro k hk
    rw [Reading.draws, PrefixLaw.expected_decode]
    exact prior k (hk.trans_le hj)
  have same : v.reading.packet.initialPages u = v.packet.initialPages u := by
    simp only [Raw.Input.initialPages, Raw.Input.early, packet, mode]
  rw [header, Raw.Input.firstKey, same, eq, address]
  have lt : i.val < 474 := by omega
  simp only [masked, rank v.submission (show i.val ≤ 568 by omega),
    ite_eq_right (show ¬567 ≤ i.val by omega), ite_eq_right (not_le.mpr lt)]

theorem tags (k : ℕ) (hk : k < 568) :
    (567 ≤ k → v.e ∈ positions (.inl (v.address k))) ∧
    (474 ≤ k → v.t ∈ positions (.inl (v.address k))) := by
  simp only [positions, address, masked, rank v.submission hk.le]
  constructor
  · intro visible
    exact List.mem_append_left _ (by simp [visible])
  · intro visible
    exact List.mem_append_right _ (by simp [visible])

theorem blocks_eq {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ} {b : Last} {n : ℕ}
    (h : let pub := (v.packet.publicFor v.reading.draws v.reading.opening).sealed
         Materialized K pub v.packet.proof ms full z b n
           (completion pub (before pub v.packet.proof ms) full)) :
    v.reading.blocks = (b.e, fun i : Fin terminal.innerRank => b.t i) :=
  (job v.reading.packet v.reading.draws).blocks_eq cfg.digest v.reading.opening v.e v.t h

theorem resolved (ok : v.Accepted) (hash : Hash) (queried : v.queried hash)
    (k : ℕ) (hk : k < 568) (record : List (Input × DigestValue))
    (hasE : 567 ≤ k → Unique record (.inl v.reading.blocks.1) v.e)
    (hasT : 474 ≤ k → Unique record (.inr v.reading.blocks.2) v.t) :
    resolve record (v.address k) = some (request v.submission k) :=
  (job v.reading.packet v.reading.draws).resolved cfg.digest v.reading.opening v.e v.t
    ok.2.2 hash queried k hk record hasE hasT

end Result

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Result.header_key
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Result.tags
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Result.blocks_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Result.resolved
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
