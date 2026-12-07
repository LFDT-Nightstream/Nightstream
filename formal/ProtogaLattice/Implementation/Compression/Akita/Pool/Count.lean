import ProtogaLattice.Implementation.Compression.Akita.Root.Sponge
import ProtogaLattice.Implementation.Compression.Akita.Packing.CoefficientPacking
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# Counting the fibres of Akita's three-coefficient challenge codec

Jolt 25d87ba `jolt-transcript/src/challenge.rs::decode_pool` consumes the first six
canonical limbs among eight little-endian u64 candidates.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPoolCount

open CompressedArgument Compression.Lib Finset
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Limb := Fin Params.v1Modulus
abbrev Word := Fin (Params.v1Modulus + 59)
abbrev Tape := Fin 8 → Word
abbrev Weights := Fin 3 → E

def keep (v : ℕ) : Option Limb := if h : v < Params.v1Modulus then some ⟨v,h⟩ else none

def accepted {n : ℕ} (t : Fin n → Word) : List Limb := (List.ofFn t).filterMap fun w => keep w.val

def bytes (t : Tape) : Bytes := (List.ofFn t).flatMap fun w => wordBytes 8 w.val

def coordinates (γ : Weights) : List Limb :=
  [(γ 0).re,(γ 0).im,(γ 1).re,(γ 1).im,(γ 2).re,(γ 2).im]

def triple : List Limb → Option Weights
  | ar :: ai :: br :: bi :: cr :: ci :: _ => some ![⟨ar,ai⟩, ⟨br,bi⟩, ⟨cr,ci⟩]
  | _ => none

theorem pool_bytes (t : Tape) : AkitaRootSponge.pool (bytes t) = triple (accepted t) := by
  have size : (bytes t).length = 64 := by
    simp [bytes,length_wordBytes]
  have words : (List.range 8).map (fun i => wordValue (((bytes t).drop (8*i)).take 8)) =
      (List.ofFn t).map Fin.val := by
    apply List.ext_getElem
    · simp
    · intro i _ hi
      have bound : i < (List.ofFn t).length := by simpa using hi
      simp only [List.getElem_map,List.getElem_range,bytes,take_drop_flatMap_wordBytes _ _ bound,wordValue_wordBytes]
      exact Nat.mod_eq_of_lt (by have := ((List.ofFn t)[i]).isLt; exact this)
  have same := congrArg (List.filterMap keep) words
  simp only [List.filterMap_map,Function.comp_def] at same
  unfold AkitaRootSponge.pool
  simp only [size,guard,ite_true,Option.pure_def]
  unfold keep at same
  rw [same]
  rfl

theorem triple_iff (xs : List Limb) (γ : Weights) :
    triple xs = some γ ↔ coordinates γ <+: xs := by
  constructor
  · intro ok
    unfold triple at ok
    split at ok
    next ar ai br bi cr ci rest =>
      cases ok
      simp [coordinates]
    next => contradiction
  · rintro ⟨tail,rfl⟩
    apply congrArg some
    funext i
    fin_cases i <;> rfl

def ways : ℕ → ℕ → ℕ
  | n, 0 => (2^64)^n
  | 0, _+1 => 0
  | n+1, k+1 => ways n k + 59 * ways n (k+1)

theorem prefix_count (n : ℕ) (target : List Limb) :
    (univ.filter fun t : Fin n → Word => target <+: accepted t).card = ways n target.length := by
  classical
  induction n generalizing target with
  | zero =>
    cases target <;> simp [accepted,ways]
  | succ n ih =>
    cases target with
    | nil => simp [ways,Fintype.card_pi,Params.v1Modulus]
    | cons a rest =>
      let count (v : Word) := (univ.filter fun t : Fin n → Word =>
        a :: rest <+: accepted (Fin.cons v t)).card
      have split : (univ.filter fun t : Fin (n+1) → Word => a :: rest <+: accepted t).card = ∑ v, count v := by
        simpa only [Fintype.piFinset_univ,count] using RoK.card_filter_piFinset_succ
          (n := n) (univ : Finset Word) (fun t => a :: rest <+: accepted t)
      rw [split,Fin.sum_univ_add]
      have good (w : Limb) : count (Fin.castAdd 59 w) = if a = w then ways n rest.length else 0 := by
        have head (t : Fin n → Word) :
            accepted (Fin.cons (Fin.castAdd 59 w) t) = w :: accepted t := by
          simp only [accepted,List.ofFn_cons,List.filterMap_cons,keep,Fin.val_castAdd,dite_eq_left w.isLt]
        by_cases eq : a = w
        · rw [ite_eq_left eq, ← ih rest]
          apply congrArg Finset.card
          ext t
          simp only [mem_filter,mem_univ,true_and,head,List.cons_prefix_cons,eq]
        · simp [count,head,eq]
      have rejected (j : Fin 59) : count (Fin.natAdd Params.v1Modulus j) = ways n (a::rest).length := by
        have out : ¬ Params.v1Modulus + j.val < Params.v1Modulus := by omega
        have head (t : Fin n → Word) : accepted (Fin.cons (Fin.natAdd Params.v1Modulus j) t) = accepted t := by
          simp only [accepted,List.ofFn_cons,List.filterMap_cons,keep,Fin.val_natAdd,dite_eq_right out]
        rw [← ih (a::rest)]
        apply congrArg Finset.card
        ext t
        simp only [mem_filter,mem_univ,true_and,head]
      simp only [good,rejected,Finset.sum_ite_eq,Finset.mem_univ,ite_true,Finset.sum_const,Finset.card_univ,
        Fintype.card_fin,nsmul_eq_mul,List.length_cons]
      rfl

def multiplicity : ℕ := (2^64)^2 + 6*59*2^64 + 21*59^2

theorem fibre (γ : Weights) :
    (univ.filter fun t : Tape => AkitaRootSponge.pool (bytes t) = some γ).card = multiplicity := by
  simp only [pool_bytes,triple_iff]
  rw [prefix_count]
  change ways 8 6 = multiplicity
  norm_num [ways,multiplicity]

noncomputable def preimage {α β : Type} [Fintype α] (f : α → Option β) (s : Finset β) : Finset α := by
  classical exact univ.filter fun t => ∃ γ ∈ s, f t = some γ

theorem preimage_card {α β : Type} [Fintype α] [DecidableEq β] (f : α → Option β) (s : Finset β)
    (m : ℕ) (equal : ∀ γ, (univ.filter fun t => f t = some γ).card = m) :
    (preimage f s).card = s.card * m := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [preimage]
  | insert γ s fresh ih =>
    let fiber := univ.filter fun t : α => f t = some γ
    have split : preimage f (insert γ s) = fiber ∪ preimage f s := by
      ext t
      simp [preimage,fiber,exists_or,or_and_right]
    have disjoint : Disjoint fiber (preimage f s) := by
      refine Finset.disjoint_left.mpr fun t ht hs => ?_
      simp only [preimage,mem_filter,mem_univ,true_and] at hs
      simp only [fiber,mem_filter,mem_univ,true_and] at ht
      obtain ⟨w,inside,same⟩ := hs
      have eq := Option.some.inj (ht.symm.trans same)
      exact fresh (eq ▸ inside)
    rw [split,Finset.card_union_of_disjoint disjoint,ih,Finset.card_insert_of_notMem fresh]
    change (univ.filter fun t : α => f t = some γ).card + _ = _
    rw [equal]
    ring

noncomputable def received (s : Finset Weights) : Finset Tape :=
  preimage (fun t => AkitaRootSponge.pool (bytes t)) s

theorem received_card (s : Finset Weights) : (received s).card = s.card * multiplicity :=
  preimage_card _ s _ fibre

theorem conditional_law (s : Finset Weights) :
    ((received s).card : ℝ) / (received univ).card = density s := by
  classical
  rw [received_card,received_card,card_univ]
  simp only [Nat.cast_mul,density]
  have positive : (0 : ℝ) < multiplicity := by exact_mod_cast (show 0 < multiplicity by decide)
  field_simp

theorem failure_count :
    (univ.filter fun t : Tape => (AkitaRootSponge.pool (bytes t)).isNone).card =
      (2^64)^8 - (Params.v1Modulus^6 * multiplicity) := by
  classical
  have compl : (univ.filter fun t : Tape => (AkitaRootSponge.pool (bytes t)).isNone) =
      (received univ)ᶜ := by
    ext t
    cases h : AkitaRootSponge.pool (bytes t) <;> simp [received,preimage,h]
  rw [compl,card_compl,received_card,card_univ]
  simp only [Tape,Word,Weights,E,Fintype.card_pi,Finset.prod_const,Finset.card_univ,
    Fintype.card_fin,Fq2.card]
  congr 1

noncomputable def rejectionRate : ℝ :=
  density (univ.filter fun t : Tape => (AkitaRootSponge.pool (bytes t)).isNone)

theorem rejection_density : rejectionRate < 1 / ((2^168 : ℕ) : ℝ) := by
  unfold rejectionRate density
  rw [failure_count]
  norm_num [Tape,Word,Fintype.card_pi,multiplicity,Params.v1Modulus]

/-- Fixed nonzero discrepancies under eight independent uniform u64 words. Failed
decodes are excluded from the bad event. -/
theorem false_density_le (diff : Fin 3 → E) (nonzero : ∃ i, diff i ≠ 0) :
    density (univ.filter fun t : Tape => ∃ γ, AkitaRootSponge.pool (bytes t) = some γ ∧
      AkitaCoefficientPacking.batch γ diff = 0) ≤ 1 / (Params.v1Modulus : ℝ)^2 := by
  classical
  let bad := univ.filter fun γ : Weights => AkitaCoefficientPacking.batch γ diff = 0
  have eqn : (univ.filter fun t : Tape => ∃ γ, AkitaRootSponge.pool (bytes t) = some γ ∧
      AkitaCoefficientPacking.batch γ diff = 0) = received bad := by
    ext t; simp [received,preimage,bad,and_comm]
  rw [eqn]
  have contained : ((received univ).card : ℝ) ≤ Fintype.card Tape := by exact_mod_cast card_le_univ _
  calc
    density (received bad) ≤ ((received bad).card : ℝ) / (received univ).card :=
      div_le_div_of_nonneg_left (by positivity) (by
        rw [received_card,card_univ,Nat.cast_mul]
        have : (0 : ℝ) < multiplicity := by exact_mod_cast (show 0 < multiplicity by decide)
        positivity) contained
    _ = density bad := conditional_law bad
    _ ≤ _ := by
      have bound := density_linear_le 3 diff 0 nonzero
      simpa only [bad,AkitaCoefficientPacking.batch,E,Fq2.card,Nat.cast_pow] using bound

end ProtogaLattice.Exec.IVC.Lane.AkitaPoolCount
