import tests.Whiteout.Completion

/-! # Cubic interpolation and replay of completion checks -/

namespace Whiteout.Completion

open ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
attribute [local instance] fact_nonSquare_v1
noncomputable section

def cubicPoly (claim : E) (t : Chunk 3) : E[X] :=
  C (t 0) + C (claim - t 0 - t 0 - t 1 - t 2) * X + C (t 1) * X^2 + C (t 2) * X^3

theorem cubic_degree (claim : E) (t : Chunk 3) : (cubicPoly claim t).natDegree ≤ 3 := by
  apply (natDegree_add_le ..).trans
  apply max_le
  · apply (natDegree_add_le ..).trans
    apply max_le
    · apply (natDegree_add_le ..).trans
      exact max_le (by simp) ((natDegree_C_mul_le ..).trans (by simp))
    · exact (natDegree_C_mul_le ..).trans (by simp)
  · exact (natDegree_C_mul_le ..).trans (by simp)

theorem cubic_recover (q : E[X]) (degree : q.natDegree ≤ 3) :
    ∃ t : Chunk 3, cubicPoly (q.eval 0 + q.eval 1) t = q := by
  refine ⟨![q.coeff 0, q.coeff 2, q.coeff 3], ?_⟩
  have h := coeffPoly_coeff q degree
  simp [coeffPoly, Fin.sum_univ_succ] at h
  have hs := congrArg (fun p : E[X] => p.eval 0 + p.eval 1) h
  simp at hs
  rw [← hs]
  conv => rhs; rw [← h]
  simp [cubicPoly]
  ring

structure Scheme (d : Nat) where
  step : E → Chunk d → E → E
  poly : E → Chunk d → E[X]
  valid : ∀ r t, (Round.mk (fun c => poly c t) (fun c => step c t r) r).Valid d
  recover : ∀ q : E[X], q.natDegree ≤ d → ∃ t, poly (q.eval 0 + q.eval 1) t = q

def productScheme : Scheme 2 where
  step := quadratic
  poly := mainPoly
  valid r t c := by
    refine ⟨main_deg c t, main_sum c t, ?_⟩
    change quadratic c t r = (mainPoly c t).eval r
    simp [mainPoly, quadratic]
    ring
  recover := main_recover

def fusedScheme : Scheme 3 where
  step := cubic
  poly := cubicPoly
  valid r t c := by
    refine ⟨cubic_degree c t, ?_, ?_⟩
    · change (cubicPoly c t).eval 0 + (cubicPoly c t).eval 1 = c
      simp [cubicPoly]
      ring
    · change cubic c t r = (cubicPoly c t).eval r
      simp [cubicPoly, cubic]
      ring
  recover := cubic_recover

variable {d n : Nat}

def Scheme.round (s : Scheme d) (r : E) (t : Chunk d) : Round E :=
  ⟨fun c => s.poly c t, fun c => s.step c t r, r⟩

def Scheme.rounds (s : Scheme d) (wire : Fin n → Chunk d) (r : Chunk n) :=
  List.ofFn fun i => s.round (r i) (wire i)

theorem Scheme.replay (s : Scheme d) (wire : Fin n → Chunk d) (r : Chunk n) (start finish : E) :
    Whiteout.replay d (s.rounds wire r) start finish ↔ reduce s.step wire r start = finish := by
  rw [replay_iff (by
    intro m hm
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hm
    exact s.valid _ _)]
  rw [runRows, Scheme.rounds, List.ofFn_eq_map, List.foldl_map]
  rfl

theorem Scheme.honest (s : Scheme d) (r : Chunk n)
    {truth : List E → E} {poly : List E → E[X]} (tr : RoundTruth d n truth poly) :
    ∃ wire : Fin n → Chunk d, reduce s.step wire r (truth []) = truth (List.ofFn r) := by
  have generated := make_rounds r (fun i => s.round (r i)) (fun _ _ => s.valid _ _)
    (fun _ _ => rfl) tr
  have recover : ∀ i : Fin n, ∃ t, (s.round (r i) t).message
      (truth ((List.ofFn r).take i.val)) = poly ((List.ofFn r).take i.val) := by
    intro i
    have small : ((List.ofFn r).take i.val).length < n :=
      (List.length_take_le _ _).trans_lt i.isLt
    rw [← tr.halves _ small]
    exact s.recover _ (tr.degree _ small)
  obtain ⟨wire, accepted⟩ := generated recover
  exact ⟨wire, (s.replay ..).mp accepted⟩

theorem Scheme.transfer (s : Scheme d) (wire : Fin n → Chunk d) (r : Chunk n)
    {truth : List E → E} {poly : List E → E[X]} (tr : RoundTruth d n truth poly)
    {start : E} (verified : reduce s.step wire r start = truth (List.ofFn r))
    (good : Outside poly (s.rounds wire r) [] start) : start = truth [] := by
  have reached := follow _ [] ((s.replay ..).mpr verified) good
  have length : (s.rounds wire r).length = n := List.length_ofFn
  have point : (s.rounds wire r).map Round.challenge = List.ofFn r := by
    rw [Scheme.rounds, List.map_ofFn]
    rfl
  rw [length, point, List.nil_append] at reached
  have safe := Game.sumcheck_avoids d n truth poly tr n [] start (by simp)
  by_contra different
  exact reached _ safe _ _ rfl different rfl

def fusedPoly (c : Challenges) : MvPolynomial (Fin 6) E :=
  fusedCombination (MvPolynomial.C c.gamma) (MvPolynomial.C c.zeta) MvPolynomial.X

open MvPolynomial in
theorem fused_degree (c : Challenges) : (fusedPoly c).totalDegree ≤ 3 := by
  have x (i : Fin 6) : (MvPolynomial.X i : MvPolynomial (Fin 6) E).totalDegree ≤ 1 :=
    (totalDegree_X _).le
  have pair (i j : Fin 6) :
      (MvPolynomial.X i * MvPolynomial.X j : MvPolynomial (Fin 6) E).totalDegree ≤ 2 :=
    (totalDegree_mul ..).trans (Nat.add_le_add (x i) (x j))
  have scalar (e : E) : (MvPolynomial.C e : MvPolynomial (Fin 6) E).totalDegree ≤ 0 :=
    (totalDegree_C _).le
  unfold fusedPoly fusedCombination
  apply (totalDegree_add ..).trans
  apply max_le
  · apply le_trans _ (show 2 ≤ 3 by decide)
    apply (totalDegree_add ..).trans
    apply max_le
    · exact (totalDegree_mul ..).trans <| Nat.add_le_add (x 0)
        ((totalDegree_add ..).trans (max_le (x 0) (x 2)))
    · exact (totalDegree_mul ..).trans <| Nat.add_le_add (scalar _)
        ((totalDegree_add ..).trans (max_le (pair 3 0) (pair 4 1)))
  · exact (totalDegree_mul ..).trans <| Nat.add_le_add
      ((totalDegree_mul ..).trans (Nat.add_le_add
        ((totalDegree_mul ..).trans (Nat.add_le_add (scalar _) (x 5))) (x 1)))
      ((totalDegree_add ..).trans (max_le (x 1) (by simp)))

theorem fused_eval (c : Challenges) (v : Chunk 6) :
    MvPolynomial.eval v (fusedPoly c) = fusedCombination c.gamma c.zeta v := by
  simp [fusedPoly, fusedCombination]

structure Tables where
  product : Fin 2 → Nat → E
  fused : Fin 6 → Nat → E

structure Aligned (p : Opening.Payload) (c : Challenges) (t : Tables) : Prop where
  product : ∀ i, mle (List.ofFn c.product) (t.product i) = p.completion.product.terminal i
  fused : ∀ i, mle (List.ofFn c.fused) (t.fused i) = fusedPoint p c i

def Claims (p : Opening.Payload) (c : Challenges) (t : Tables) : Prop :=
  p.completion.claim = cubeSum 5 (fun j => t.product 0 j * t.product 1 j) ∧
    fusedInput p c = cubeSum 21 (fun j => fusedCombination c.gamma c.zeta (fun i => t.fused i j))

structure Good (p : Opening.Payload) (c : Challenges) (t : Tables) : Prop where
  product : Outside (combRound 5 t.product productComb)
    (productScheme.rounds p.completion.product.rounds c.product) [] p.completion.claim
  fused : Outside (combRound 21 t.fused (fusedPoly c))
    (fusedScheme.rounds p.completion.fused.rounds c.fused) [] (fusedInput p c)

variable {p : Opening.Payload} {c : Challenges} {t : Tables}

theorem Aligned.product_final (h : Aligned p c t) :
    combTruth 5 t.product productComb (List.ofFn c.product) =
      p.completion.product.terminal 0 * p.completion.product.terminal 1 := by
  have e := product_truth_final (List.ofFn c.product) t.product
  rw [List.length_ofFn, h.product, h.product] at e
  exact e

theorem Aligned.fused_final (h : Aligned p c t) :
    combTruth 21 t.fused (fusedPoly c) (List.ofFn c.fused) =
      fusedCombination c.gamma c.zeta (fusedPoint p c) := by
  have e := combTruth_final t.fused (fusedPoly c) (List.ofFn c.fused)
  rw [List.length_ofFn, funext h.fused, fused_eval] at e
  exact e

theorem claims_iff :
    Claims p c t ↔ p.completion.claim = combTruth 5 t.product productComb [] ∧
      fusedInput p c = combTruth 21 t.fused (fusedPoly c) [] := by
  rw [Claims, product_truth_nil, combTruth_nil]
  simp only [fused_eval]

theorem transfer (checked : check p c = true) (aligned : Aligned p c t) (good : Good p c t) :
    Claims p c t := by
  obtain ⟨product, fused⟩ := of_decide_eq_true checked
  rw [← aligned.product_final] at product
  rw [← aligned.fused_final] at fused
  exact claims_iff.mpr ⟨productScheme.transfer _ _
      (combRound_truth 5 2 t.product productComb productComb_degree) product good.product,
    fusedScheme.transfer _ _
      (combRound_truth 21 3 t.fused (fusedPoly c) (fused_degree c)) fused good.fused⟩

def withRounds (p : Opening.Payload) (a : Fin 5 → Chunk 2) (b : Fin 21 → Chunk 3) :
    Opening.Payload :=
  {p with completion := {p.completion with
    product := {p.completion.product with rounds := a}
    fused := {p.completion.fused with rounds := b}}}

theorem honest (correct : Claims p c t) (aligned : Aligned p c t) :
    ∃ a b, check (withRounds p a b) c = true := by
  obtain ⟨product, fused⟩ := claims_iff.mp correct
  obtain ⟨a, ha⟩ := productScheme.honest c.product
    (combRound_truth 5 2 t.product productComb productComb_degree)
  obtain ⟨b, hb⟩ := fusedScheme.honest c.fused
    (combRound_truth 21 3 t.fused (fusedPoly c) (fused_degree c))
  rw [← product, aligned.product_final] at ha
  rw [← fused, aligned.fused_final] at hb
  exact ⟨a, b, decide_eq_true ⟨ha, hb⟩⟩

end
end Whiteout.Completion
