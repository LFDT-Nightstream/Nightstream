import ProtogaLattice.Proofs.Compression.Batch.Link
import ProtogaLattice.Proofs.Compression.Batch.Running

/-! # A single set of equations for all augmented steps and all carried openings -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit Exec.IVC.Lane
set_option maxRecDepth 4096
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus
local notation "F" => ZMod Q
local notation "R" => NegaQ Q 64

noncomputable section

variable {e l r κ p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ 6 l e 4 p t) (h8 : 4 + 4 < 2^e)
  (H : Trace (laneFprimeIVC X h8 6 v1_hk).types)

local notation "Y" => laneFprimeIVC X h8 6 v1_hk
local notation "S" => LaneIVC.scheme Y
local notation "Rel" => LaneIVC.relations Y v1LaneGamma 1 Params.v1.chainMSIS (laneFprimeLayout X h8 6 v1_hk)

abbrev LaneIndex := Fin 64 × ((FreshIndex κ 6 l ⊕ Slot X h8) ⊕ RunningIndex κ 64)

def packed {J : Type} (W : J → Fin (2^l) → R) (i : J) (j : Fin (2^l)) := RqC.ofRq (W i j)

variable (W : Fin 64 → Fin (2^l) → R)

def paddingIndex (a : LaneIndex X h8) : Option (Fin (2^l) × Fin 64) :=
  match a.2 with
  | .inl (.inl (.inl (.inr pos))) => some pos
  | _ => none

def padding (row : Fin (2^l) → R) : Option (Fin (2^l) × Fin 64) → F
  | some (j,k) => Nega.cf F 64 (row j) k
  | none => 0

theorem padding_zero (p : Option (Fin (2^l) × Fin 64)) : padding 0 p = 0 := by
  cases p <;> simp [padding]

def laneEq (a : LaneIndex X h8) : F :=
  if a.1 ≤ H.last then
    match a.2 with
    | .inl (.inl j) => freshEq (n := 6) (l := l) Y (H.after a.1).fresh (W a.1) j
    | .inl (.inr c) => linkEq X h8 H a.1 (W a.1) c
    | .inr j => runningEq Y (H.after a.1).running (accumulate (weight Y H) W a.1.val) j
  else padding (W a.1) (paddingIndex X h8 a)

theorem lane_degree (small : (Y).dk.cs.toSpec.degree ≤ 7) : Along (laneEq X h8 H) := by
  intro u v a
  unfold laneEq
  by_cases active : a.1 ≤ H.last
  · simp only [ite_eq_left active]
    rcases a with ⟨i,(j|j)|j⟩
    · exact fresh_degree (n := 6) (l := l) Y (H.after i).fresh (u i) (v i) small j
    · exact link_degree _ _ _ _ _ _ j
    · simp only [accumulate_affine]
      exact running_degree _ _ _ _ j
  · simp only [ite_eq_right active]
    rcases paddingIndex X h8 a with _|⟨j,k⟩
    · exact .const _
    · exact (coefficient_degree (u a.1 j) (v a.1 j) k).mono (by decide)

theorem inactive (zero : ∀ a, laneEq X h8 H W a = 0) (i : Fin 64) (off : ¬i ≤ H.last) :
    W i = 0 := by
  funext j
  apply (Nega.cf F 64).injective
  funext k
  have z := zero (i,.inl (.inl (.inl (.inr (j,k)))))
  simpa only [laneEq,ite_eq_right off,paddingIndex,padding,Pi.zero_apply,map_zero] using z

def AllOpen : Prop :=
  H.OpensTrace S (Rel) (packed W) ∧ ∀ i ≤ H.last,
    laneDecide (Y).lay (Y).idx (Y).bits (Y).dk.cs (Y).key (i.val*128) (H.after i).running
      (fun j => RqC.ofRq (accumulate (weight Y H) W i.val j)) = true

theorem fresh_of_lane (base : (Y).b = 2) (zero : ∀ a, laneEq X h8 H W a = 0)
    (i : Fin 64) (hi : i ≤ H.last) : FreshOK (ℓ₀ := 6) (ℓ₁ := l) Y (H.after i).fresh (packed W i) := by
  apply (fresh_iff (n := 6) (l := l) Y (H.after i).fresh (W i) base).mp
  intro j
  simpa only [laneEq,ite_eq_left hi] using zero (i,.inl (.inl j))

theorem all_open (base : (Y).b = 2) (sound : (S).CircuitSound (Rel))
    (checks : H.Checked S) (zero : ∀ a, laneEq X h8 H W a = 0) : AllOpen X h8 H W := by
  have fresh := fresh_of_lane X h8 H W base zero
  constructor
  · apply H.joined _ _ sound checks
    intro i hi
    have f := fresh i hi
    unfold FreshOK at f
    rw [base] at f
    apply link_read X h8 H i (W i) f
    intro c
    simpa only [laneEq,ite_eq_left hi] using zero (i,.inl (.inr c))
  · intro i hi
    apply (running_iff Y _ _ _).mp
    constructor
    · intro j
      simpa only [laneEq,ite_eq_left hi] using zero (i,.inr j)
    · apply accumulate_short
      · exact fun j _ => weight_bound Y H (by decide) j
      · intro j hj
        have lt : Fin.ofNat 64 j ≤ H.last := by
          change j % 64 ≤ H.last.val
          exact (Nat.mod_le _ _).trans (le_trans hj.le hi)
        have norm := (freshOK_spec (ℓ₀ := 6) (ℓ₁ := l) (fresh _ lt)).2.1
        simp only [base,packed,RqC.toRq_ofRq] at norm
        exact norm

end

end ProtogaLattice.RoK.Batch
