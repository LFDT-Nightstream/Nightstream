import W24Link
import NightstreamFPrime.Spec.Compression.Akita.Extract.OffComplete

/-! Accepted draw counts for Akita Figure 4, adapted from Extract.Offload and
Extract.TraceLink in SuperNeo #296, 68b0b0d (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game Polynomial
open NightstreamFPrime.Spec.Compression (Game)
attribute [local instance low] Classical.propDecidable

variable {Slot : Type} [Fintype Slot] {X : Type}

def closed (out : Option X) (costs : List ℝ) : Prop := out = none ∨ costs = []

def Strict (Slot : Type) [Fintype Slot] (game : Game (Option X)) (costs : List ℝ) :=
  StagedTo (Coord → Slot) game costs closed

section
variable {Wire : Type} (read : Reader Wire)

private theorem strict_settle {g : Game (Option X)} {costs : List ℝ}
    (h : Strict Slot g costs) (w : Wire) (i : ℕ) :
    Strict Slot (settle read w g i) costs := by
  induction g generalizing i with
  | pure | draw => exact h
  | recv _ _ ih => exact ih _ (h _) _

theorem drive_complete {g : Game (Option X)} {costs : List ℝ} {x : X} {w : Wire}
    {moves : List (Reply Slot × Wire)} (h : Strict Slot g costs)
    (length : moves.length = costs.length)
    (ran : position read g w (moves.map fun m => (view m.1, m.2)) = .pure (some x)) :
    drive read moves (settle read w g 0) = some (some x) := by
  induction moves generalizing g costs w with
  | nil =>
    change settle read w g 0 = .pure (some x) at ran
    rw [ran]; rfl
  | cons m ms ih =>
    obtain ⟨reply, nextWire⟩ := m
    have settled := settle_settled read w g 0
    have countdown := strict_settle read h w 0
    unfold position at ran
    generalize settle read w g 0 = after at settled countdown ran ⊢
    cases after with
    | recv => exact settled.elim
    | pure r =>
      have unchanged (l : List ((Coord → Slot) × Wire)) :
          l.foldl (fun game m => settle read m.2 (advance m.1 game) 0)
              (Game.pure r) = .pure r := by
        induction l with
        | nil => rfl
        | cons _ _ step => exact step
      rw [unchanged] at ran
      cases ran
      rcases (show closed (some x) costs from countdown) with impossible | rfl
      · contradiction
      · cases length
    | draw C bad next =>
      simp only [drive]
      apply ih (countdown.2 _)
      · simp only [List.length_cons] at length
        rw [List.length_tail, ← length, Nat.add_sub_cancel]
      · exact ran
end

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
  [Nonempty Slot] [FieldSlot Slot E]

theorem setup_exact (ν : ℕ) (flat : Table) (weight : ℕ → E) (σ : E) :
    Strict (Slot := Slot) (setupCheck ν flat weight σ) (setupCosts E ν) := by
  have rounds := sumcheck_staged (Reply := Coord → Slot) exists_fair_field 2 ν _
    (combRound_truth ν 2 ![lifted E flat, weight] productComb productComb_degree).degree []
    (fun result rest => StagedTo (Coord → Slot) (match result with
      | none => Game.pure none
      | some (ρ, final) => Game.recv E fun s =>
          if final = s * mle ρ weight then Game.pure (some (ρ, s)) else Game.pure none) rest
        closed)
    (fun _ => Or.inl rfl)
    (fun final s => by
      dsimp only
      split <;> first | exact Or.inl rfl | exact Or.inr rfl) ν [] σ (by simp)
  rw [List.append_nil] at rounds
  exact (stagedTo_bind _ _ _ _).mpr rounds


theorem offload_exact (R : Reduction E) (base : ℕ) (support : ℕ → Prop)
    [DecidablePred support] (bin : Bool) (w : Table) (ν : ℕ) (flat : Table) (scan : SetupScan R ν
      flat)
    (varsFit : R.vars ≤ Fintype.card Coord) (batchFit : R.batch ≤ Fintype.card Coord) :
    Strict (Slot := Slot) (offloadCheck R base support bin w ν flat scan)
      (foldCosts E R.badBound R.vars R.batch base bin ++ setupCosts E ν) := by
  have field : ∃ decode : (Coord → Slot) → E, Fair decode := exists_fair_field
  unfold offloadCheck foldCosts Strict
  simp only [List.cons_append, List.append_assoc]
  refine stagedTo_draw field (density_le (C := E) (R.bad w) _ (R.bad_card w)) fun α => ?_
  refine stagedTo_draw (exists_fair_fields varsFit) (density_rangeBad_le (E := E) R.low base R.vars w)
    fun τ0 => ?_
  refine stagedTo_draw (exists_fair_fields batchFit)
    ((R.rows α).density_batchBad_le R.vars (R.fits α) w) fun τ1 => ?_
  refine (stagedTo_bind _ _ _ _).mpr (rangeCheck_stagedTo base R.vars support w _ _ _ ?_ ?_)
  · exact fun _ => Or.inl rfl
  rintro ⟨r, sClaim⟩
  refine drawBin_stagedTo bin (zeros_card_le_of_natDegree_le (linePoly_natDegree _ _)) fun ζ =>
      stagedTo_draw field (density_le _ 1
        (zeros_card_le_of_natDegree_le (linePoly_natDegree _ _))) fun γ => ?_
  refine (stagedTo_bind _ _ _ _).mpr (sumcheck_staged (Reply := Coord → Slot) field 3 R.vars _
    (fused_roundTruth R.vars w _ (virtWeight support r γ ζ)).degree (setupCosts E ν) _ ?_ ?_
    R.vars [] _ (by simp))
  · exact fun _ => Or.inl rfl
  · intro final v σ
    dsimp only
    split
    · exact (stagedTo_bind _ _ _ _).mpr ((setup_exact ν flat _ σ).mono fun result _ chk => by
        rcases result with _ | claim
        · exact Or.inl rfl
        · exact Or.inr (chk.resolve_left (by simp)))
    · exact Or.inl rfl


variable [Degree2 E]
theorem tensor_exact
    (ν : ℕ) (w : Table) (r : List E) (v : E) :
    Strict (Slot := Slot) (tensorCheck ν w r v) (tensorCosts E ν) := by
  have field : ∃ decode : (Coord → Slot) → E, Fair decode := exists_fair_field
  rcases r with _ | ⟨head, tail⟩
  · exact Or.inl rfl
  change StagedTo _ (ite (tail.length = ν) _ _) _ _
  split
  swap
  · exact Or.inl rfl
  intro columns
  dsimp only
  split
  swap
  · exact Or.inl rfl
  refine stagedTo_draw field (density_le _ 1
    (zeros_card_le_of_natDegree_le (linePoly_natDegree _ _))) fun η => ?_
  have rounds := sumcheck_staged (Reply := Coord → Slot) field 2 ν _
    (combRound_truth ν 2 (tensorTables w tail η) productComb productComb_degree).degree []
    (fun result rest => StagedTo (Coord → Slot) (match result with
      | none => Game.pure none
      | some (ρ, final) => Game.recv E fun product =>
          if final = product then Game.pure (some (ρ, mle ρ (tensorWeight tail η), product))
          else Game.pure none) rest
        closed)
    (fun _ => Or.inl rfl) (fun _ _ => by dsimp only; split <;> first | exact Or.inl rfl | exact Or.inr rfl) ν []
    ((1 - η) * tensorRow columns false + η * tensorRow columns true) (by simp)
  rw [List.append_nil] at rounds
  exact (stagedTo_bind _ _ _ _).mpr rounds


theorem tensor_stage {game : Game (Option (List E × E))} {costs : List ℝ}
    (w : Table) (ν : ℕ)
    (staged : ∀ rest tail, (∀ costs, tail none costs) →
      (∀ result, tail (some result) rest) → StagedTo (Coord → Slot) game (costs ++ rest) tail) :
    Strict Slot (game.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν w r2 v) (costs ++ tensorCosts E ν) := by
  refine (stagedTo_bind _ _ _ _).mpr (staged _ _ (fun _ => Or.inl rfl) ?_)
  rintro ⟨r2, v⟩
  exact tensor_exact ν w r2 v

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.drive_complete
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.offload_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.tensor_stage
end
end ProtogaLattice.Akita.Fresh24.W24Link
