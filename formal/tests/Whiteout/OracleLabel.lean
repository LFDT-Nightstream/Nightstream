import tests.Whiteout.Verification

/-! # Work bit, residue label and signed lift decoding -/

namespace Whiteout.OracleLabel

open ProtogaLattice.Compression.Lib

abbrev Label := Fin 16 → Fin 256
abbrev Ignored := Fin 128 × (Fin 7 → Fin 256)
abbrev Raw := Bool × Ignored × Label
abbrev ChallengeBytes := Fin 24 → Fin 256

def passing (x : Raw) (l : Label) : Prop := x.1 = false ∧ x.2.2 = l

instance (x : Raw) (l : Label) : Decidable (passing x l) := by unfold passing; infer_instance

theorem ignored_card : Fintype.card Ignored = 2 ^ 63 := by
  norm_num [Ignored, Fintype.card_prod, Fintype.card_fun]

theorem label_card : Fintype.card Label = 2 ^ 128 := by
  norm_num [Label, Fintype.card_fun]

theorem raw_card : Fintype.card Raw = 2 ^ 192 := by
  rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_bool, ignored_card, label_card]
  norm_num

private theorem fiber_card {X Y : Type} [Fintype X] [Fintype Y]
    (p : Bool × X × Y → Prop) [DecidablePred p] (y : Y)
    (hp : ∀ x, p x ↔ x.1 = false ∧ x.2.2 = y) :
    (Finset.univ.filter p).card = Fintype.card X := by
  rw [← Finset.card_univ]
  symm
  refine Finset.card_bij (fun i _ => (false, i, y)) ?_ ?_ ?_
  · exact fun i _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, (hp _).mpr ⟨rfl, rfl⟩⟩
  · exact fun i _ j _ h => congrArg (fun x : Bool × X × Y => x.2.1) h
  · rintro ⟨b, i, a⟩ hx
    have eq : b = false ∧ a = y := (hp _).mp (Finset.mem_filter.mp hx).2
    exact ⟨i, Finset.mem_univ _, by rw [eq.1, eq.2]⟩

theorem passing_card (l : Label) :
    (Finset.univ.filter fun x => passing x l).card = 2 ^ 63 :=
  (fiber_card (fun x => passing x l) l (fun _ => Iff.rfl)).trans ignored_card

theorem passing_density (l : Label) :
    density (Finset.univ.filter fun x => passing x l) = 1 / 2 ^ 129 := by
  rw [density, passing_card, raw_card]
  norm_num

-- akita-zk-common/src/sigma/challenge_lift.rs, SigmaChallenge::from_challenge.
def fromBytes (xs : ChallengeBytes) : Raw :=
  (decide ((xs 0).val % 2 ≠ 0),
    (⟨(xs 0).val / 2, by omega⟩, fun i => xs ⟨i.val + 1, by omega⟩),
    fun i => xs ⟨i.val + 8, by omega⟩)

private theorem fromBytes_injective : Function.Injective fromBytes := by
  intro xs ys h
  simp only [fromBytes, Prod.mk.injEq, Fin.mk.injEq, decide_eq_decide] at h
  funext i
  by_cases h₀ : i.val = 0
  · have : i = 0 := Fin.ext h₀
    rw [this]
    apply Fin.ext
    omega
  by_cases h₈ : i.val < 8
  · have eq := congrFun h.2.1.2 ⟨i.val - 1, by omega⟩
    have e : (⟨i.val - 1 + 1, by omega⟩ : Fin 24) = i := Fin.ext (by simp; omega)
    simpa only [e] using eq
  · have eq := congrFun h.2.2 ⟨i.val - 8, by omega⟩
    have e : (⟨i.val - 8 + 8, by omega⟩ : Fin 24) = i := Fin.ext (by simp; omega)
    simpa only [e] using eq

theorem fromBytes_bijective : Function.Bijective fromBytes := by
  rw [Fintype.bijective_iff_injective_and_card, raw_card]
  exact ⟨fromBytes_injective, by norm_num [ChallengeBytes, Fintype.card_fun]⟩

theorem bytes_density (l : Label) :
    density (Finset.univ.filter fun xs => passing (fromBytes xs) l) = 1 / 2 ^ 129 := by
  rw [← passing_density l]
  exact density_congr (Equiv.ofBijective fromBytes fromBytes_bijective) _ _ fun _ => by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Equiv.ofBijective_apply]

private theorem mask_one (n : ℕ) : n &&& 1 = n % 2 :=
  Nat.and_two_pow_sub_one_eq_mod n 1

private theorem mask_three (n : ℕ) : n &&& 3 = n % 4 :=
  Nat.and_two_pow_sub_one_eq_mod n 2

private theorem mask_fifteen (n : ℕ) : n &&& 15 = n % 16 :=
  Nat.and_two_pow_sub_one_eq_mod n 4

def ofOctets (xs : Opening.Octets 24) : ChallengeBytes :=
  fun i => (xs.get i).toFin

theorem native_passing (xs : Opening.Octets 24) (l : Label) :
    passing (fromBytes (ofOctets xs)) l ↔
      ((xs.get (0 : Fin 24)).toNat &&& 1) = 0 ∧
      ∀ i : Fin 16, (xs.get ⟨i.val + 8, by change i.val + 8 < 24; omega⟩).toNat = (l i).val := by
  rw [mask_one, passing, fromBytes]
  simp only [decide_eq_false_iff_not, not_not, funext_iff, Fin.ext_iff]
  rfl

theorem ofOctets_bijective : Function.Bijective ofOctets := by
  apply Function.bijective_iff_has_inverse.mpr
  refine ⟨fun xs => List.Vector.ofFn fun i => UInt8.ofFin (xs i), ?_, ?_⟩
  · intro xs
    apply List.Vector.ext
    intro i
    rw [List.Vector.get_ofFn]
    exact UInt8.ofFin_toFin _
  · intro xs
    funext i
    exact (congrArg UInt8.toFin (List.Vector.get_ofFn (fun j => UInt8.ofFin (xs j)) i)).trans
      (UInt8.toFin_ofFin _)

theorem octets_density (l : Label) :
    density (Finset.univ.filter fun xs => passing (fromBytes (ofOctets xs)) l) = 1 / 2 ^ 129 := by
  rw [← bytes_density l]
  exact density_congr (Equiv.ofBijective ofOctets ofOctets_bijective) _ _ fun _ => by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Equiv.ofBijective_apply]

-- akita-zk-common/src/sigma/challenge_lift.rs, Label::residue and ChallengeLift::decode.
def residue (l : Label) (j : Fin 64) : Fin 4 :=
  ⟨(l ⟨j.val / 4, by omega⟩).val / 2 ^ (2 * (j.val % 4)) % 4, by omega⟩

private theorem residue_at (l : Label) (i : Fin 16) (k : Fin 4) :
    (residue l ⟨4 * i.val + k.val, by omega⟩).val = (l i).val / 2 ^ (2 * k.val) % 4 := by
  have ih : (⟨(4 * i.val + k.val) / 4, by omega⟩ : Fin 16) = i :=
    Fin.ext (by simp; omega)
  have kh : (4 * i.val + k.val) % 4 = k.val := by omega
  unfold residue
  simp only [ih, kh]

theorem residue_injective : Function.Injective residue := by
  intro a b h
  funext i
  have eq (k : Fin 4) : (a i).val / 2 ^ (2 * k.val) % 4 = (b i).val / 2 ^ (2 * k.val) % 4 := by
    rw [← residue_at, ← residue_at, h]
  have h₀ : (a i).val % 4 = (b i).val % 4 := by simpa using eq 0
  have h₁ : (a i).val / 4 % 4 = (b i).val / 4 % 4 := eq 1
  have h₂ : (a i).val / 16 % 4 = (b i).val / 16 % 4 := eq 2
  have h₃ : (a i).val / 64 % 4 = (b i).val / 64 % 4 := eq 3
  apply Fin.ext
  omega

def digit (bytes : Opening.Octets 32) (j : Fin 64) : Fin 16 :=
  ⟨(bytes.get ⟨j.val / 2, by change j.val / 2 < 32; omega⟩).toNat /
    2 ^ (4 * (j.val % 2)) % 16, by omega⟩

def lifted (l : Label) (bytes : Opening.Octets 32) (j : Fin 64) : ℤ :=
  (residue l j).val + 4 * ((digit bytes j).val - 8 : ℤ)

theorem lifted_mod (l : Label) (bytes : Opening.Octets 32) (j : Fin 64) :
    lifted l bytes j % 4 = (residue l j).val := by
  unfold lifted
  omega

theorem lifted_ne {a b : Label} (h : a ≠ b) (s t : Opening.Octets 32) :
    lifted a s ≠ lifted b t := by
  intro eq
  apply h
  apply residue_injective
  funext j
  apply Fin.ext
  have same := lifted_mod a s j
  rw [eq, lifted_mod] at same
  omega

theorem lifted_range (l : Label) (bytes : Opening.Octets 32) (j : Fin 64) :
    -32 ≤ lifted l bytes j ∧ lifted l bytes j < 32 := by
  unfold lifted
  omega

local notation "Q" => ProtogaLattice.Params.v1Modulus

def embedded (l : Label) (bytes : Opening.Octets 32) (j : Fin 64) : ZMod Q :=
  (lifted l bytes j : ZMod Q)

theorem embedded_ne {a b : Label} (h : a ≠ b) (s t : Opening.Octets 32) :
    embedded a s ≠ embedded b t := by
  intro eq
  apply lifted_ne h s t
  funext j
  have h₁ := lifted_range a s j
  have h₂ := lifted_range b t j
  have shift (z : ℤ) (hz : -32 ≤ z) : ((z + 32).toNat : ZMod Q) = (z : ZMod Q) + 32 := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg (by omega)]
    norm_num
  have congruence : (lifted a s j + 32).toNat ≡ (lifted b t j + 32).toNat [MOD Q] := by
    apply (ZMod.natCast_eq_natCast_iff ..).mp
    rw [shift _ h₁.1, shift _ h₂.1]
    exact congrArg (· + 32) (congrFun eq j)
  have bound : 64 < Q := by decide
  have same := congruence.eq_of_lt_of_lt (by omega) (by omega)
  omega

theorem native_residue (l : Label) (j : Fin 64) :
    (residue l j).val =
      ((l ⟨j.val >>> 2, by rw [Nat.shiftRight_eq_div_pow]; norm_num; omega⟩).val >>>
        ((j.val &&& 3) * 2)) &&& 3 := by
  simp only [mask_three, Nat.shiftRight_eq_div_pow, Nat.mul_comm _ 2]
  rfl

theorem native_digit (bytes : Opening.Octets 32) (j : Fin 64) :
    (digit bytes j).val =
      ((bytes.get ⟨j.val >>> 1, by change _ < 32; rw [Nat.shiftRight_eq_div_pow]; norm_num; omega⟩).toNat >>>
        (4 * (j.val &&& 1))) &&& 15 := by
  simp only [mask_fifteen, mask_one, Nat.shiftRight_eq_div_pow]
  rfl

end Whiteout.OracleLabel
