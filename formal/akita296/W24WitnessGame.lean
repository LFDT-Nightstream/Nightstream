import W24WitnessWalk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
open W24Link (Coord Reply Send drive Moves)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local notation "PG" => ProtogaLattice.Compression.Game
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

theorem walkSum (d n : ℕ) (width : d + 1 ≤ 33) (round : List E → E[X])
    (z : E) (point : List E) :
    Walk (ProtogaLattice.Compression.Game.sumcheck d round n point 0) n 0 0 (some (point ++ List.replicate n z, 0)) := by
  induction n generalizing point with
  | zero => rw [List.replicate_zero, List.append_nil]; exact .done _ _
  | succ n ih =>
    rw [ProtogaLattice.Compression.Game.sumcheck]
    refine .recv (0 : Fin (d + 1) → E) (by decide)
      (W24Link.sends.vector _ _ width) ?_
    have poly : coeffPoly (0 : Fin (d + 1) → E) = 0 := by simp [coeffPoly]
    simp only [poly, eval_zero, add_zero, ite_true]
    refine .draw z exists_fair_field ?_
    simpa only [List.append_assoc, List.singleton_append, List.replicate_succ] using ih (point ++ [z])

def zeroResult (n : ℕ) : BatchedFreshOut E n :=
  (0, 0, 0, List.replicate n 1, 0)

theorem walkBatch (n d m : ℕ) (width : d + 1 ≤ 33) (room : n ≤ 128)
    (H F : Fin m → ℕ → E) (round : (Fin n → E) → E → E → List E → E[X]) :
    Walk (batchedFreshGame n d m H F round) (n + 3) 0 0 (some (zeroResult n)) := by
  unfold batchedFreshGame
  refine .draw (0 : Fin n → E) (exists_fair_fields (by rw [Fintype.card_fin]; exact room))
    (.draw (0 : E) exists_fair_field (.draw (0 : E) exists_fair_field ?_))
  exact Walk.bind (m := 0) (walkSum d n width (round 0 0 0) 1 []) (.done _ _)

theorem terminalZero {k e : ℕ} (b : DirectBatch E k e) (pos : 0 < b.n) (v : Fin k → Fin e → E) :
    IVC.DirectFresh.terminal b (zeroResult b.n) v = 0 := by
  have eq (n : ℕ) (h : 0 < n) :
      eqEval (List.ofFn (0 : Fin n → E)) (List.replicate n 1) = 0 := by
    cases n with
    | zero => contradiction
    | succ n => simp [List.ofFn_succ, List.replicate_succ, eqEval]
  unfold IVC.DirectFresh.terminal DirectBatch.combination
  rw [map_mul, MvPolynomial.eval_X]
  exact mul_eq_zero_of_left (eq b.n pos) _

theorem namedFits : Send E (Fin 3 → Fin 5 → E) 0 := by
  let ix : Fin 3 × Fin 5 ↪ Fin 33 :=
    finProdFinEquiv.toEmbedding.trans (Fin.castLEEmb (by decide))
  refine Cell.sendable_of_onto ⟨fun v i j => v (ix (i, j)), fun v => ?_⟩ _
  exact ⟨Function.extend ix (fun p => v p.1 p.2) 0,
    funext fun i => funext fun j => ix.injective.extend_apply _ _ _⟩

open ProtogaLattice.Math

theorem weightAtZero (r : Early.ApplicationRows) (c : Fin 3) (e : Fin 5) (row : ℕ) :
    weights r.frame r.profile small512 c e row 0 = 0 := by
  classical
  unfold weights
  apply Finset.sum_eq_zero
  intro col _
  apply mul_eq_zero_of_right
  apply ite_eq_right
  rintro ⟨⟨nonzero, _⟩, addr⟩
  change 0 = r.profile.chunkOffset c * 2 ^ r.profile.chunkVars + (binEquiv _ col).val at addr
  exact nonzero ((binEquiv_eq_zero_iff _ col).mp (Nat.eq_zero_of_add_eq_zero_left addr.symm))

theorem combinedZero (r : Early.ApplicationRows) (out : BatchResults r.batches) :
    combinedG (scalarWeights r.batches small512.group (weights r.frame r.profile small512) out)
      0 0 0 = 0 := by
  have empty (c : Fin 3) (e : Fin 5) :
      scalarWeights r.batches small512.group (weights r.frame r.profile small512) out c e 0 = 0 := by
    unfold scalarWeights
    simp only [weightAtZero, mle_const]
  simp [combinedG, empty]

theorem walkScalar {k e : ℕ} (w : ℕ) (G : Fin k → Fin e → ℕ → E)
    (v : E) (empty : combinedG G 0 0 0 = 0) :
    Walk (Early.scalarClaim w G 0 (List.replicate w 0) v) (w + 2) 1 0
      (some (0, 0, List.replicate w 0, 0)) := by
  unfold Early.scalarClaim
  refine .draw (0 : E) exists_fair_field (.draw (0 : E) exists_fair_field ?_)
  have claim : combinedClaim (0 : Fin k → Fin e → E) 0 0 = 0 := by simp [combinedClaim]
  rw [claim]
  refine Walk.bind (m := 0) (walkSum 2 w (by decide) _ 0 []) ?_
  have eval : mle (List.replicate w 0) (combinedG G 0 0) = 0 := by
    rw [← List.nil_append (List.replicate w (0 : E)), mle_append_zeros]
    exact empty
  simp only [List.nil_append, eval, mul_zero, and_self, ite_true]
  exact .done _ _

theorem walkCollect {A : Fin 2 → Type} (f : ∀ g, PG (Option (A g))) (out : ∀ g, A g)
    (left : Walk (f 0) 25 0 0 (some (out 0))) (right : Walk (f 1) 24 0 0 (some (out 1))) :
    Walk (collect 2 f) 49 0 0 (some out) := by
  rw [collect]
  refine Walk.bind (m := 24) left ?_
  dsimp only
  refine Walk.bind (m := 0) (a := some (fun i : Fin 1 => out i.succ)) (j := 0) ?_ ?_
  · rw [collect]
    refine Walk.bind (m := 0) right ?_
    have eq : (fun i : Fin 0 => out i.succ.succ) = fun i => i.elim0 := funext fun i => i.elim0
    dsimp only
    rw [collect]
    refine Walk.bind (n := 0) (m := 0) (j := 0) (.done _ _) ?_
    dsimp only [Option.map_some]
    rw [← eq]
    change Walk (.pure (some (Fin.cons ((Fin.tail out) 0) (Fin.tail (Fin.tail out))))) 0 0 0 _
    rw [Fin.cons_self_tail]
    exact .done _ _
  · change Walk (.pure (some (Fin.cons (out 0) (Fin.tail out)))) 0 0 0 _
    rw [Fin.cons_self_tail]
    exact .done _ _

theorem walkPublicValue (r : Early.ApplicationRows) (v : E) :
    Walk (Early.publicGame r (List.replicate 24 0) v) 75 0 0 true := by
  let out : BatchResults r.batches := fun g => zeroResult (r.batches g).n
  have zero : ∀ g, (out g).2.2.2.2 = IVC.DirectFresh.terminal (r.batches g) (out g) 0 :=
    fun g => (terminalZero _ (by change 0 < small512.n g; fin_cases g <;> decide) _).symm
  unfold Early.publicGame
  dsimp only
  refine Walk.bind (n := 49) (m := 26) (j := 0) (a := some out) (walkCollect _ out ?_ ?_) ?_
  · exact walkBatch 22 8 _ (by decide) (by decide) _ _ _
  · exact walkBatch 21 8 _ (by decide) (by decide) _ _ _
  · refine .recv (0 : Fin 3 → Fin 5 → E) (by decide) namedFits ?_
    rw [ite_eq_left zero, r.width]
    exact Walk.bind (m := 0) (walkScalar 24 _ v (combinedZero r out)) (.done _ _)


theorem walkPublic (r : Early.ApplicationRows) :
    Walk (Early.publicGame r (List.replicate 24 0) 0) 75 0 0 true :=
  walkPublicValue r 0

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.walkPublicValue
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.walkPublic
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.walkBatch
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.terminalZero
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.walkScalar
end
end ProtogaLattice.Akita.Fresh24.Starstream
