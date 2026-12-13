import W24MediumSubmitted
import W24MediumPrices
import W24MediumReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 640000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile play)
open Starstream.AtSetup (familySuccess)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]

theorem forgery_bound (base : Registration l) (measured : base.Measured)
    (a : Producer l Seed) (s : W24.SetupVector) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Primitive.Fees) (pin : Factored.Small.Sealed.Pinned s) :
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let typed := compile Short.encoding (adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    let miss := Transaction.Linked.missedOpening (fun _ => l.tx) r.protocol typed s
    let kernels := familySuccess r.protocol.registry p (extended stream) fees s
    let pair := Primitive.pairSuccess r post p (extended stream) s
    let target := Primitive.segmentSuccess r post p (extended stream) s
    forgeryProbability r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + (22 / 2 ^ 18 + (kernels + (pair + target))) ∧
    (kernels ≤ 39 / 2 ^ 18 → pair ≤ 1 / 2 ^ 13 → target ≤ 1 / 2 ^ 13 →
      miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧ forgeryProbability r a s < 1 / 2 ^ 10) ∧
    ∀ stream' fees' post',
      kernels = familySuccess r.protocol.registry p (extended stream') fees' s ∧
      pair = Primitive.pairSuccess r post' p (extended stream') s ∧
      target = Primitive.segmentSuccess r post' p (extended stream') s := by
  intro r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro typed p miss kernels pair target
  have profile : r.Measured := by
    simpa only [Registration.Measured, Registration.plan, r, Native.bindSession] using measured
  have charged := Primitive.decomposition r post p (extended stream) s fees profile
    (Pieces.V2.Linked.Verifier.limited r.protocol typed s)
  have sealed := Pieces.V2.Linked.Verifier.miss_le_execution r.protocol typed s pin
  obtain ⟨cover, subset⟩ := Transaction.Linked.extraction (fun _ => l.tx) r.protocol s (adapt r a)
  have direct : forgeryProbability r a s ≤ miss := by
    rw [forgeryProbability_eq, probability_eq]
    exact cover
  have bound := subset.trans (sealed.trans (add_le_add_right charged _))
  refine ⟨direct, bound, ?_, ?_⟩
  · intro km hp ht
    have limit : miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 := by
      refine bound.trans (add_le_add le_rfl ?_)
      refine (add_le_add (le_refl ((22 : ℝ) / 2 ^ 18))
        (add_le_add km (add_le_add hp ht))).trans ?_
      norm_num
    exact ⟨limit, lt_of_le_of_lt (direct.trans limit) (by norm_num)⟩
  · intro stream' fees' post'
    refine ⟨?_, Primitive.pairSuccess_prices r p s stream stream' post post' profile,
      Primitive.segmentSuccess_prices r p s stream stream' post post'⟩
    unfold kernels
    rw [Starstream.AtSetup.familySuccess_eq, Starstream.AtSetup.familySuccess_eq]
    exact Finset.sum_congr rfl fun i _ =>
      Primitive.kernelSuccess_prices r p s stream stream' fees fees' i

def SoundAt (s : W24.SetupVector) : Prop :=
  ∀ {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (base : Registration l), base.Measured →
    ∀ (a : Producer l Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
      (post : Primitive.Fees),
    let r := Native.bindSession base
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    let miss := Transaction.Linked.missedOpening (fun _ => l.tx) r.protocol typed s
    familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    forgeryProbability r a s < 1 / 2 ^ 10 ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((a.run s seed).trace fs hash).length + c.onlineOther < 65536) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem sound {s : W24.SetupVector} (pin : Factored.Small.Sealed.Pinned s) : SoundAt s := by
  intro l Seed _ _ base measured a stream fees post r
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro reg typed p miss msis pair target
  obtain ⟨direct, _, ten, _⟩ := forgery_bound base measured a s stream fees post pin
  obtain ⟨risk, strict⟩ := ten msis pair target
  have profile : r.Measured := by
    simpa only [Registration.Measured, Registration.plan, r, Native.bindSession] using measured
  refine ⟨direct, risk, strict, a.charged s, ?_, (extendedCap stream).1, ?_, ?_, ?_⟩
  · intro seed fs hash
    rw [← play_eq]
    exact Pieces.V2.Linked.Verifier.byte_counts r.protocol (adapt r a) s seed fs hash
  · intro coins
    rw [← extended_time]
    exact (Primitive.findPair_within r post p (extended stream) s coins profile).2
  · intro coins
    rw [← extended_time]
    exact (Primitive.findSegments_within r post p (extended stream) s coins).2
  · rw [← extended_time]
    exact Starstream.solver_cost reg p (extended stream) fees

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.forgery_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.sound
