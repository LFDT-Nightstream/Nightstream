import W24CreateSubmitted
import W24CreateTargets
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

/-- DR-034, Akita Theorem 10.45 and Lemma 10.47. The Small registration uses
the replayed session. The prover and verifier share ideal challenge and digest
tables. The two Poseidon2 bounds concern outputs of the stopped reduction. -/
theorem measured_ten {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l) (measured : base.toPrograms.Measured) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned s) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Small.missedOpening (fun _ => l.tx) r.protocol typed s
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess reg p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Primitive.success (Primitive.collision r p (extended stream) s)
      Compact.Collision.Pair.Wins ≤ 1 / 2 ^ 13 →
    Primitive.success (Primitive.segments r p (extended stream) s) Primitive.Hit ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash,
      Small.BadCreate (fun _ => l.tx) r.protocol ((play Short.encoding a (verify r) s seed).eval fs hash) ↔
        Forgery r ((a.run s seed).eval fs hash) fs hash) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 1594) ∧
    W24.Priced.cap (extended stream).queries = 3292802590368551094321152 ∧
    falseAcceptance r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧
    falseAcceptance r a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter reg p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro reg typed p miss msis collision sparse
  apply submitted_ten r a s stream fees pin msis
  · exact (Primitive.collision_le r p (extended stream) s (Compact.lane reg)
      (fun _ h => Or.inl h)).trans collision
  · exact (Primitive.collision_le r p (extended stream) s (Compact.state reg)
      (fun _ h => Or.inr (Or.inl h))).trans collision
  · exact (Primitive.collision_le r p (extended stream) s (Compact.chain reg)
      (fun _ h => Or.inr (Or.inr h))).trans collision
  · exact (Primitive.eta_le r p (extended stream) s (measured_session base measured)).trans sparse

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.measured_ten
