import ProtogaLattice.Proofs.Folding.TwoSlot.Comparison
import ProtogaLattice.Proofs.Folding.TwoSlot.Predecessor
import ProtogaLattice.Proofs.Folding.TwoSlot.Reference

/-! # Reverse walk: read cost, loss, stage comparison and predecessor openings -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.TwoSlot.LocalWalk ProtogaLattice.Protocols.TwoSlot.ReverseStages
open scoped BigOperators ENNReal

/-- If each of the `n` reads reached by the walk reports a cost of at most `c`, the walk reports
a total cost of at most `n c`. -/
theorem time {V A View : Type} (back : V → A → V) (read : View → V → A × ℕ) (view : View)
    (n c : ℕ) (v : V)
    (priced : ∀ i < n, (read view (atStep back read view v i)).2 ≤ c) :
    (scan back read view n v).2 ≤ n * c :=
  LocalWalk.time back read view n c v priced

/-- If, outside a global exception, every bad answer list of length `n` has a collision or a
failed stage, and stage `i` faults with probability at most `budget i` outside the exception, the
walk returns a bad list with probability at most the exception's plus the sum of the budgets. -/
theorem loss {V A X Tape View : Type} (back : V → A → V) (read : View → V → A × ℕ)
    (attempt : V → Option X) (works : X → Prop) (ok : X → A → Prop)
    (collision : V → Prop) (bad : V → List A → Prop)
    (n : ℕ) (law : PMF Tape) (start : Tape → V) (view : Tape → View)
    (global : Set Tape) (budget : Fin n → ℝ≥0∞)
    (cover : ∀ t ∈ law.support, t ∉ global → ∀ xs : List A, xs.length = n →
      bad (start t) xs → ∃ j < xs.length,
      collision (visitAfter back (start t) (xs.take j)) ∨
      StageFails attempt back works ok (start t) xs j)
    (localBound : ∀ i : Fin n, law.toOuterMeasure {t | t ∉ global ∧
      fault read attempt works ok collision (view t)
        (atStep back read (view t) (start t) i)} ≤ budget i) :
    law.toOuterMeasure {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
      law.toOuterMeasure global + ∑ i, budget i :=
  LocalWalk.loss back read attempt works ok collision bad n law start view global budget cover
    localBound

/-- Under the same coverage condition, if valid answers open and each stage has a reference law
whose tape marginal is the original law, the walk returns a bad list with probability at most the
exception's plus, per stage, the probabilities of a collision, a missing local opening, a failed
reference and two disagreeing openings. -/
theorem closure_by_comparison {V A X Tape View : Type} (back : V → A → V)
    (read : View → V → A × ℕ) (attempt : V → Option X) (works : X → Prop) (ok : X → A → Prop)
    (collision : V → Prop) (bad : V → List A → Prop)
    (n : ℕ) (law : PMF Tape) (start : Tape → V)
    (view : Tape → View) (global : Set Tape) (opens : X → A → Prop)
    (valid : ∀ x a, ok x a → opens x a)
    (ref : Fin n → PMF (Tape × A)) (same : ∀ i, (ref i).map Prod.fst = law)
    (cover : ∀ t ∈ law.support, t ∉ global → ∀ xs : List A, xs.length = n →
      bad (start t) xs → ∃ j < xs.length,
      collision (visitAfter back (start t) (xs.take j)) ∨
      StageFails attempt back works ok (start t) xs j) :
    law.toOuterMeasure {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
      law.toOuterMeasure global + ∑ i : Fin n, compareStage read attempt works ok collision
        law (fun t => atStep back read (view t) (start t) i) view global opens (ref i) :=
  LocalWalk.closure_by_comparison back read attempt works ok collision bad n law start view
    global opens valid ref same cover

/-- Under HyperNova Assumption 1 with error `ε`, if the one-fold adversary projected from a
uniform finite tape is admitted, it has an efficient extractor whose reference law keeps the
uniform tape marginal and fails on accepted fold claims outside any exception with probability at
most `ε`. Admission and efficiency are the assumption's own predicates. -/
theorem reference_from_a1 {T : Types} {V Tape : Type} [Fintype Tape] [Nonempty Tape]
    (attempt : V → Option (FoldClaim T)) (v : Tape → V) (S : Scheme T) (R : Relations T)
    {Admitted : NifsAdversary T → Prop}
    {Efficient : (a : NifsAdversary T) → NifsExtractor a → Prop} {ε : ℝ}
    (a1 : Assumption1 S R Admitted Efficient ε)
    (projectedOK : Admitted (projected attempt v)) (global : Set Tape) :
    ∃ ext : NifsExtractor (projected attempt v),
      Efficient _ ext ∧ (reference attempt v ext).map Prod.fst = uniform Tape ∧
      ((reference attempt v ext).toOuterMeasure
        {p | ∃ x, (p.1 ∉ global ∧ attempt (v p.1) = some x ∧ x.Accepted S R) ∧
          ¬ x.Extracted R p.2}).toReal ≤ ε :=
  LocalWalk.reference_from_a1 attempt v S R a1 projectedOK global

/-- For a linear commitment, if the output opens `parent + a • freshCm` and the fresh vector opens
`freshCm`, then `out - a • fresh` opens `parent` and recombines to the output. The conclusion is a
commitment opening only. It gives no norm bound for the predecessor. -/
theorem light_predecessor {R W Y : Type} [Ring R] [AddCommGroup W] [Module R W]
    [AddCommGroup Y] [Module R Y] (cm : W →ₗ[R] Y) (a : R) (out fresh : W) (parent freshCm : Y)
    (hout : cm out = parent + a • freshCm) (hf : cm fresh = freshCm) :
    cm (out - a • fresh) = parent ∧ out = (out - a • fresh) + a • fresh :=
  LocalWalk.light_predecessor cm a out fresh parent freshCm hout hf

/-- For a linear commitment and any number of digits, if each child opens its commitment and the
weighted child commitments sum to the parent, the weighted sum of the children opens the parent.
At ten digits with radix weights this is the recomposition of this library's balanced ternary
reset, which has no SuperNeo source. The conclusion is a commitment opening only. It gives no norm
bound for the parent. -/
theorem weighted_predecessor {R W Y : Type} [Ring R] [AddCommGroup W] [Module R W]
    [AddCommGroup Y] [Module R Y] {digits : ℕ} (cm : W →ₗ[R] Y) (weights : Fin digits → R)
    (child : Fin digits → W) (childCm : Fin digits → Y) (parent : Y)
    (h : ∀ i, cm (child i) = childCm i)
    (recompose : ∑ i, weights i • childCm i = parent) :
    cm (∑ i, weights i • child i) = parent :=
  LocalWalk.weighted_predecessor cm weights child childCm parent h recompose

/-- The instance of `weighted_predecessor` at 14 digits, the binary digit count of SuperNeo's
refresh at `96fddfbc`. The two-slot reader of this library does not use it: its reset splits into
ten balanced ternary digits. The conclusion is a commitment opening only, with no norm bound. -/
theorem refresh_predecessor {R W Y : Type} [Ring R] [AddCommGroup W] [Module R W]
    [AddCommGroup Y] [Module R Y] (cm : W →ₗ[R] Y) (weights : Fin 14 → R)
    (child : Fin 14 → W) (childCm : Fin 14 → Y) (parent : Y)
    (h : ∀ i, cm (child i) = childCm i)
    (recompose : ∑ i, weights i • childCm i = parent) :
    cm (∑ i, weights i • child i) = parent :=
  LocalWalk.refresh_predecessor cm weights child childCm parent h recompose

end ProtogaLattice.Claims.TwoAccumulator
