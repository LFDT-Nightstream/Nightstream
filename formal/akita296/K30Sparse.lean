import K30Line
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.CheckpointBudget

set_option autoImplicit false
set_option maxRecDepth 3000

namespace ProtogaLattice.Akita.K30.Line

open Exec Exec.IVC Exec.IVC.InteractiveGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset Fintype
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "C" => Params.nega64ChallengeSet.C
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable {A B : Type*} {S : Finset A} {T : Finset B}

def Bounded (S : Finset A) (r : ℚ) (p : A → Prop) : Prop :=
  ((S.filter p).card : ℚ) ≤ S.card * r

theorem Bounded.product {r t : ℚ} {p : A → Prop} {q : A → B → Prop}
    (first : Bounded S r p) (next : ∀ a, Bounded T t (q a)) :
    Bounded (S ×ˢ T) (r + t) (fun y => p y.1 ∨ q y.1 y.2) := by
  unfold Bounded at *
  let L := S.filter p ×ˢ T
  let U := (S ×ˢ T).filter fun y => q y.1 y.2
  refine (Nat.cast_le.mpr ((card_le_card (t := L ∪ U) ?_).trans (card_union_le _ _))).trans ?_
  · intro y h
    simp only [mem_filter] at h
    obtain ⟨m,hp | hq⟩ := h
    · exact mem_union_left _ (mem_product.mpr
        ⟨mem_filter.mpr ⟨(mem_product.mp m).1,hp⟩,(mem_product.mp m).2⟩)
    · exact mem_union_right _ (mem_filter.mpr ⟨m,hq⟩)
  dsimp only [L,U]
  rw [Nat.cast_add, card_filter_product, Nat.cast_sum, card_product, card_product,
    Nat.cast_mul, Nat.cast_mul]
  refine (add_le_add (mul_le_mul_of_nonneg_right first (Nat.cast_nonneg _))
    (sum_le_sum fun a _ => next a)).trans ?_
  rw [sum_const, nsmul_eq_mul]
  exact le_of_eq (by ring)

#audit_axioms ProtogaLattice.Akita.K30.Line.Bounded.product

theorem Bounded.single {U : Finset A} {n : ℕ} (pos : 0 < S.card) (bound : U.card ≤ n) :
    Bounded S (n / (S.card : ℚ)) (fun a => a ∈ U) := by
  unfold Bounded
  rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr pos.ne')]
  refine Nat.cast_le.mpr ((card_le_card ?_).trans bound)
  intro a h
  simp only [mem_filter] at h
  exact h.2

#audit_axioms ProtogaLattice.Akita.K30.Line.Bounded.single

theorem Bounded.vector {n : ℕ} {U : Finset (Fin n → A)} (pos : 0 < S.card)
    (bound : U.card ≤ n * S.card ^ (n - 1)) :
    Bounded (piFinset fun _ : Fin n => S) (n / (S.card : ℚ)) (fun a => a ∈ U) := by
  unfold Bounded
  rw [card_piFinset, prod_const, card_univ, Fintype.card_fin, ← mul_div_assoc,
    le_div_iff₀ (by positivity), mul_comm _ (n : ℚ)]
  norm_cast
  refine mul_le_mul_pow_of_le_pred ((card_le_card ?_).trans bound)
  intro a h
  simp only [mem_filter] at h
  exact h.2

#audit_axioms ProtogaLattice.Akita.K30.Line.Bounded.vector

theorem Bounded.congr {r t : ℚ} {p q : A → Prop} (h : Bounded S r p)
    (rate : r = t) (same : ∀ a, p a ↔ q a) : Bounded S t q := by
  rwa [← rate, ← funext (fun a => propext (same a))]

#audit_axioms ProtogaLattice.Akita.K30.Line.Bounded.congr

theorem Bounded.fibers {t : ℚ} {q : A → B → Prop}
    (next : ∀ a, Bounded T t (q a)) :
    Bounded (S ×ˢ T) t (fun y => q y.1 y.2) := by
  have empty : Bounded S 0 (fun _ => False) := by simp [Bounded]
  exact (empty.product next).congr (zero_add _) (fun _ => by simp)

#audit_axioms ProtogaLattice.Akita.K30.Line.Bounded.fibers

theorem field_positive : 0 < fieldChallenges.card := by
  rw [card_fieldChallenges]
  exact pow_pos (by decide : 0 < Q) _

#audit_axioms ProtogaLattice.Akita.K30.Line.field_positive

local notation "F" => fieldChallenges
local notation "N" => (fieldChallenges.card : ℚ)

theorem sumcheck_hits {n : ℕ} (q : MvPolynomial (Fin n) E) (c : E) (pr : SumcheckProver E n)
    (bound : Checkpoint.RoundBounds q) :
    Bounded (piFinset fun _ : Fin n => F) (n * 8 / N)
      (SumcheckSegment.hit F (fun _ => 8) q c pr) := by
  induction n generalizing c with
  | zero => simp [Bounded, SumcheckSegment.hit]
  | succ n ih =>
    rw [Checkpoint.RoundBounds] at bound
    have part := Bounded.product (Bounded.single field_positive (bound.1 c (pr.msgs 0 0)))
      (fun a => ih (fixFirst q a) ((pr.msgs 0 0).eval a) (pr.tail a) (bound.2 a))
    unfold Bounded at part ⊢
    rw [card_filter_product,card_product] at part
    rw [card_filter_piFinset_succ]
    simp only [card_piFinset,prod_const,card_univ,Fintype.card_fin] at part ⊢
    rw [pow_succ',Nat.cast_add,Nat.cast_one,show ((n : ℚ) + 1) * 8 / N = (8 : ℕ) / N +
      n * 8 / N by push_cast; ring]
    simp only [SumcheckSegment.hit,Fin.cons_zero,Fin.tail_cons]
    exact part

#audit_axioms ProtogaLattice.Akita.K30.Line.sumcheck_hits

variable (seed : List UInt8) (s : InteractiveGame.Statement seed) (pr : Strategy)
  (o : Checkpoint.Openings)

theorem field_hits :
    Bounded (stackPaths F 6 25 3) (236 / N) (fun π => Checkpoint.fieldHit seed s pr π o) := by
  let X := s.1.lane seed
  let cr := negaCoeffRep Q 64
  let rt := negaRingTwist Q 64
  let ctw := negaCtTwist E 64
  let pos := binEquiv 19
  let lay := X.lay.span.toLayout Q
  let cs := X.dk.cs.toSpec
  let P := X.dk.cs.pubSet
  let x := X.dk.cs.pubVals s.2.fresh.2
  let inst := toLaneAcc X.idx X.bits s.2.running
  let L := inst.toLin Fq2.basis rt
  let f := fun y => algebraMap (ZMod Q) E (freshNC cr X.idx pos 2 (o 1) y)
  let g := fun y => algebraMap (ZMod Q) E (laneCCS cr lay cs P x (o 1) y)
  let h : Table E 6 := coeffs cr X.idx (laneAccZ Fq2.basis rt pos lay (cs.priv P) L.r L.ω L.c0 L.u (o 0))
  let front := pr.rp 0
  have rounds := fun α β γ => sumcheck_hits _ (γ^2 * vAccL cr ctw X.idx β L.c0)
    (front.sc α β γ) (Checkpoint.sumcheck_bounds seed s o α β γ).2
  have merged := Bounded.product (Bounded.vector field_positive (hide_bound F f g)) fun α =>
    Bounded.product (Bounded.vector field_positive (hide_bound F h 0)) fun β =>
    Bounded.product (Bounded.single field_positive
      (batch_bound F ![check f α,check g α,check h β])) (rounds α β)
  have all := Bounded.product merged fun y =>
    let α := y.1
    let β := y.2.1
    let γ := y.2.2.1
    let r := y.2.2.2
    let reads := laneReads cr ctw X.idx Fq2.basis rt pos lay cs P L β r
    Bounded.vector field_positive (read_bound X.bits F
      (front.v1 α β γ r) (reads 1 (o 1))
      (front.v0 α β γ r) (reads inst.u (o 0)))
  refine all.congr (by push_cast; ring) ?_
  rintro ⟨⟨α,β,γ,r⟩,lam⟩
  simp only [Checkpoint.fieldHit, or_assoc, (Checkpoint.sumcheck_bounds seed s o α β γ).1]
  rfl

#audit_axioms ProtogaLattice.Akita.K30.Line.field_hits

theorem hit_rate :
    ((paths.filter fun y => Hit seed s pr y o).card : ℚ) / paths.card ≤
      236 / (Q : ℚ)^2 + 3 / 5^64 := by
  have count : (C).card = 5^64 := by
    rw [Params.nega64ChallengeSet_C, Params.card_nega64Challenges]
  have pos : 0 < (C).card := by rw [count]; positivity
  have first := (field_hits seed s pr o).product fun π =>
    let v := Checkpoint.rows seed s pr π o
    Bounded.single pos (sigma_bound v.1 v.2 1 C Checkpoint.separated le_rfl)
  have all := first.product fun y =>
    Bounded.fibers (S := C) fun δ =>
    let v := Checkpoint.rows seed s pr y.1 o
    Bounded.product (Bounded.single pos (alpha_bound v.1 v.2 1 C Checkpoint.separated
      y.2 δ ((pr.fold fun _ => y).F δ))) fun α =>
    Bounded.single pos (last_bound seed s pr (y,δ,α) o)
  rw [div_le_iff₀ (Nat.cast_pos.mpr (card_pos.mpr paths_nonempty)), mul_comm, path_set]
  refine all.congr ?_ ?_
  · rw [count, card_fieldChallenges]
    push_cast
    ring
  · intro y
    exact or_assoc

#audit_axioms ProtogaLattice.Akita.K30.Line.hit_rate

end ProtogaLattice.Akita.K30.Line
