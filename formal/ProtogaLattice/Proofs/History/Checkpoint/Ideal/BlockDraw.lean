import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Relative

/-! # Uniform unused outputs from bounded packets of independent bits -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable (codec : Fin M ≃ S) (h : Hist S)

abbrev Word (w : ℕ) := Fin w → Bool
abbrev Packet (w k : ℕ) := Retry.Tape (Word w) k

def propose (bits : Word w) : Option (Unused h) :=
  let i := bitIndex w bits
  if fit : i.val < M then
    let y := codec ⟨i.val,fit⟩
    if free : y ∉ h.map Prod.snd then some ⟨y,free⟩ else none
  else none

def encode (fit : M ≤ 2^w) (y : Unused h) : Word w :=
  (bitIndex w).symm (Fin.castLE fit (codec.symm y.val))

theorem proposed (fit : M ≤ 2^w) (y : Unused h) :
    propose codec h (encode codec h fit y) = some y := by
  simp [propose,encode,y.property]

theorem unique (fit : M ≤ 2^w) (bits : Word w) (y : Unused h)
    (ok : propose codec h bits = some y) : encode codec h fit y = bits := by
  unfold propose at ok
  dsimp only at ok
  split at ok
  next small =>
    split at ok
    next free =>
      cases Option.some.inj ok
      apply (bitIndex w).injective
      simp [encode]
    next => contradiction
  next => contradiction

def sample : (k : ℕ) → Packet w k → Option (Unused h)
  | 0,_ => none
  | k+1,(bits,rest) =>
    match propose codec h bits with
    | some y => some y
    | none => sample k rest

def score {T : Type} (g : T → ℝ) (a : Option T) : ℝ := (a.map g).getD 0

variable [Fintype S]

theorem word_mean (fit : M ≤ 2^w) (g : Unused h → ℝ) :
    (𝔼 bits : Word w, score g (propose codec h bits)) =
      (Fintype.card (Unused h) / (2:ℝ)^w) * 𝔼 y, g y := by
  classical
  have inj : Function.Injective (encode codec h fit) :=
    fun y z eq => Option.some.inj (by rw [← proposed codec h fit y,eq,proposed])
  have total : (∑ bits : Word w, score g (propose codec h bits)) = ∑ y, g y := by
    rw [← sum_subset (s₁ := univ.image (encode codec h fit)) (subset_univ _)
      (f := fun bits => score g (propose codec h bits)) (fun bits _ out => ?_), sum_image inj.injOn]
    · simp only [proposed,score,Option.map_some,Option.getD_some]
    · cases ok : propose codec h bits with
      | none => rfl
      | some y => exact (out (mem_image.mpr ⟨y,mem_univ _,unique codec h fit bits y ok⟩)).elim
  rw [Fintype.expect_eq_sum_div_card,total]
  simp only [Word,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat]
  rw [div_mul_eq_mul_div,← nsmul_eq_mul,Fintype.card_smul_expect]

noncomputable def reject (h : Hist S) (w : ℕ) : ℝ :=
  1 - Fintype.card (Unused h) / (2:ℝ)^w

theorem packet_mean (fit : M ≤ 2^w) (k : ℕ) (g : Unused h → ℝ) :
    (𝔼 t : Packet w k, score g (sample codec h k t)) =
      (1 - reject h w ^ k) * 𝔼 y, g y := by
  induction k with
  | zero => simp [sample,score]
  | succ k ih =>
    rw [Retry.mean_step]
    let tail := 𝔼 t : Packet w k, score g (sample codec h k t)
    have step (bits : Word w) :
        (𝔼 t : Packet w k, score g (sample codec h (k+1) (bits,t))) =
        tail + score (fun y => g y - tail) (propose codec h bits) := by
      rw [show (fun t : Packet w k => score g (sample codec h (k+1) (bits,t))) =
        fun t => score g (match propose codec h bits with
          | some y => some y
          | none => sample codec h k t) from rfl]
      cases propose codec h bits with
      | none => simp only [tail,score,Option.map_none,Option.getD_none,add_zero]
      | some y => simp [score]
    simp_rw [step]
    rw [expect_add_distrib,Fintype.expect_const,word_mean codec h fit]
    by_cases live : Nonempty (Unused h)
    · rw [expect_sub_distrib,Fintype.expect_const]
      unfold tail
      rw [ih,pow_succ]
      unfold reject
      ring
    · let : IsEmpty (Unused h) := not_nonempty_iff.mp live
      unfold tail
      rw [ih]
      simp

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
