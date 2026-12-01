import Mathlib.Tactic

/-! The signed permutation of the coefficients that moves each of the 10 rays of the degree 128
to one of the 3 phases. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.PhaseIndex

def rem (r : Fin 10) : ℤ := ((r.val : ℤ)*128) % 5
def reflected (r : Fin 10) : Bool := decide (2 < rem r)
def phase (r : Fin 10) : Fin 3 :=
  ⟨(if reflected r then 5-rem r else rem r).toNat, by
    fin_cases r <;> decide⟩

def shift (r : Fin 10) : ℤ :=
  ((r.val : ℤ)*128) / 5 + if reflected r then 1 else 0

def pos (r : Fin 10) (j : Fin 128) : ℤ :=
  if reflected r then shift r - j.val else j.val - shift r

def index (r : Fin 10) (j : Fin 128) : Fin 128 :=
  ⟨127-((pos r j) % 128).toNat, Nat.lt_succ_of_le (Nat.sub_le _ _)⟩

def sign (r : Fin 10) (j : Fin 128) : Bool := decide (((pos r j)/128)%2=1)

theorem index_injective (r : Fin 10) : Function.Injective (index r) := by
  intro a b eq
  have ha := Int.emod_lt_of_pos (pos r a) (by decide : (0:ℤ)<128)
  have hb := Int.emod_lt_of_pos (pos r b) (by decide : (0:ℤ)<128)
  have hc := Int.emod_nonneg (pos r a) (by decide : (128:ℤ)≠0)
  have hd := Int.emod_nonneg (pos r b) (by decide : (128:ℤ)≠0)
  have same := congrArg Fin.val eq
  change 127-((pos r a)%128).toNat = 127-((pos r b)%128).toNat at same
  have modular : (pos r a)%128 = (pos r b)%128 := by omega
  apply Fin.ext
  have xa := Int.emod_add_mul_ediv (pos r a) 128
  have xb := Int.emod_add_mul_ediv (pos r b) 128
  have bounds := a.isLt
  have bounds' := b.isLt
  unfold pos at *
  cases hf : reflected r <;> simp only [hf, Bool.false_eq_true, ite_false, ite_true] at * <;> omega

noncomputable def perm (r : Fin 10) : Equiv.Perm (Fin 128) :=
  Equiv.ofBijective (index r) ⟨index_injective r, Finite.injective_iff_surjective.mp (index_injective r)⟩

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.PhaseIndex
