import W24CreateSubmitted
import W24CreateLoss
import W24CreateReplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 650000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile play)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

private theorem measured_session {l : Ledger} (r : Registration l) (h : r.toPrograms.Measured) :
    (Native.bindSession r).toPrograms.Measured := by
  cases r
  exact h

theorem measured_bound {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l) (measured : base.toPrograms.Measured) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Primitive.Fees) (pin : Factored.Small.Sealed.Pinned s) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Small.missedOpening (fun _ => l.tx) r.protocol typed s
    falseAcceptance r a s ≤ miss ∧
      miss ≤ 1 / 2 ^ 200 + (22 / 2 ^ 18 +
        (Starstream.AtSetup.familySuccess r.protocol.registry p (extended stream) fees s +
          (Primitive.pairSuccess r post p (extended stream) s +
            Primitive.segmentSuccess r post p (extended stream) s))) := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro typed p miss
  have profile := measured_session base measured
  have charged := Primitive.decomposition r post p (extended stream) s fees profile
    ((Short.meter r.protocol typed).limited s)
  have sealed := (Factored.Small.Sealed.recovery_le_execution r.protocol.registry
    (compiled (Short.meter r.protocol typed)) s).trans charged
  have bound := (Short.miss_le_sealed r.protocol typed s pin).trans (add_le_add_right sealed _)
  obtain ⟨cover, subset⟩ := Small.extraction (fun _ => l.tx) r.protocol s (adapt r a)
  rw [probability_eq]
  exact ⟨cover, subset.trans bound⟩

/-- DR-034, Akita Theorem 10.45 and Lemma 10.47. The Small registration uses
the replayed session. The prover and verifier share ideal challenge and digest
tables. The two Poseidon2 bounds concern outputs of the stopped reduction. -/
theorem measured_ten {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l) (measured : base.toPrograms.Measured) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Primitive.Fees) (pin : Factored.Small.Sealed.Pinned s) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Small.missedOpening (fun _ => l.tx) r.protocol typed s
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess reg p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash,
      Small.BadCreate (fun _ => l.tx) r.protocol ((play Short.encoding a (verify r) s seed).eval fs hash) ↔
        Forgery r ((a.run s seed).eval fs hash) fs hash) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    falseAcceptance r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧
    falseAcceptance r a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter reg p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro reg typed p miss msis collision sparse
  have profile := measured_session base measured
  obtain ⟨cover, bound⟩ := measured_bound base measured a s stream fees post pin
  have paid := Primitive.allowance r post p (extended stream) s fees msis collision sparse
  have risk := bound.trans (add_le_add le_rfl
    ((add_le_add (le_refl ((22 : ℝ) / 2 ^ 18)) paid).trans
      (show (22 : ℝ) / 2 ^ 18 + 103 / 2 ^ 18 ≤ 125 / 2 ^ 18 by norm_num)))
  have ten := lt_of_le_of_lt risk (show (1 : ℝ) / 2 ^ 200 + 125 / 2 ^ 18 < 1 / 2 ^ 10 by norm_num)
  refine ⟨event_iff r a s, ?_, (extendedCap stream).1, cover, risk, ten,
    lt_of_le_of_lt cover ten, ?_, ?_, ?_, ?_⟩
  · intro seed fs hash
    rw [← play_eq]
    exact Short.byte_counts r.protocol (adapt r a) s seed fs hash
  · rw [← extended_time]
    exact Starstream.reporter_cost reg p (extended stream) s
  · intro coins
    rw [← extended_time]
    exact (Primitive.findPair_within r post p (extended stream) s coins profile).2
  · intro coins
    rw [← extended_time]
    exact (Primitive.findSegments_within r post p (extended stream) s coins).2
  · rw [← extended_time]
    exact Starstream.solver_cost reg p (extended stream) fees

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.measured_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.measured_ten
