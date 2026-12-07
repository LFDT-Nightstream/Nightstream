import ProtogaLattice.Proofs.History.Checkpoint.Final.Block
import ProtogaLattice.Proofs.History.Extraction.Block.Search

/-! # Retrying an accepting continuation at one fresh permutation input -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockFamily
open CheckpointFinalBlock CheckpointPermutation Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

def available (b : Block) (h : List (Block × Block)) : Finset Words :=
  univ.filter fun y => withFinal b y ∉ h.map Prod.snd

theorem mem_available (b : Block) (h : List (Block × Block)) (y : Words) :
    y ∈ available b h ↔ withFinal b y ∉ h.map Prod.snd := by
  unfold available
  rw [mem_filter]
  simp only [mem_univ, true_and]

theorem available_size (b : Block) (h : List (Block × Block)) :
    Q^5 - h.length ≤ (available b h).card := by
  have sum := Finset.card_filter_add_card_filter_not (s := (univ : Finset Words))
    (fun y => withFinal b y ∈ h.map Prod.snd)
  simp only [Finset.card_univ,Fintype.card_fun,Fintype.card_fin] at sum
  have bound := blocked_words b h
  unfold available
  omega

theorem restricted_atom {T D : Type} [Fintype T] [DecidableEq D] (s : Finset T) (d : T → D)
    (x : D) (r : ℝ) (atom : (𝔼 y, if d y = x then (1:ℝ) else 0) ≤ r) (pos : 0 < s.card) :
    (𝔼 y : ↥s, if d y.val = x then (1:ℝ) else 0) ≤ r * (Fintype.card T / (s.card : ℝ)) := by
  classical
  have count : (univ.filter (fun y : ↥s => d y.val = x)).card ≤ (univ.filter (fun y : T => d y = x)).card :=
    Finset.card_le_card_of_injOn Subtype.val (fun _ hy => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hy).2⟩)
      Subtype.val_injective.injOn
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole] at atom ⊢
  rw [Fintype.card_coe]
  apply (div_le_iff₀ (by exact_mod_cast pos)).mpr
  rw [mul_assoc,div_mul_cancel₀ _ (by exact_mod_cast pos.ne')]
  have cardT : 0 < Fintype.card T := lt_of_lt_of_le pos s.card_le_univ
  exact (show (_ : ℝ) ≤ _ by exact_mod_cast count).trans ((div_le_iff₀ (by exact_mod_cast cardT)).mp atom)

theorem available_atom (b : Block) (h : List (Block × Block)) (x : Words)
    (pos : 0 < (available b h).card) :
    (𝔼 y : ↥(available b h), if CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode x then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64) * ((Q:ℝ)^5 / (available b h).card) := by
  simpa only [Fintype.card_fun,Fintype.card_fin,Nat.cast_pow] using restricted_atom (available b h)
    CheckpointFinalEntry.decode _ _ (CheckpointFinalEntry.atom x) pos
def Reference (x b : Block) (h : List (Block × Block)) :=
  {p : Equiv.Perm Block // RoK.Agrees p h ∧ p x = b}
abbrev UnusedWords (b : Block) (h : List (Block × Block)) :=
  ↥(available b h)

attribute [local irreducible] available
def Kept (x b : Block) (h : List (Block × Block)) :=
  {p : Equiv.Perm Block // RoK.Agrees p h ∧ p x = withFinal b (finalWords (p x))}

theorem reset (b : Block) : withFinal b (finalWords b) = b := by
  apply Prod.ext
  · funext i
    simp only [withFinal, finalWords]
    split
    · rename_i h
      apply congrArg b.1
      apply Fin.ext
      simp
      omega
    · rfl
  · rfl

theorem overwrite (b : Block) (y z : Words) : withFinal (withFinal b y) z = withFinal b z := by
  apply Prod.ext
  · funext i
    simp only [withFinal]
    split <;> simp_all
  · rfl

theorem cancelRetry (p : Equiv.Perm Block) (x : Block) (y : Words) :
    retryPerm (retryPerm p x y) x (finalWords (p x)) = p := by
  apply Equiv.ext
  intro a
  simp only [retryPerm, Equiv.trans_apply, Equiv.swap_apply_left, overwrite, reset]
  rw [Equiv.swap_comm (withFinal (p x) y), Equiv.swap_apply_self]

noncomputable def bins (x b : Block) (h : List (Block × Block))
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd) :
    Reference x b h × UnusedWords b h ≃ Kept x b h where
  toFun pair := by
    let p := pair.1
    let y := pair.2
    have free' : withFinal (p.val x) y.val ∉ h.map Prod.snd := by rw [p.property.2]; exact (mem_available b h y.val).mp y.property
    refine ⟨retryPerm p.val x y.val,retry_agrees p.val x y.val h p.property.1 fresh free',?_⟩
    rw [retry_output,p.property.2,withFinal_words]
  invFun q := by
    have eq := q.property.2
    have out : withFinal (q.val x) (finalWords b) = b := by
      rw [eq,overwrite,reset]
    have free' : withFinal (q.val x) (finalWords b) ∉ h.map Prod.snd := by rw [out]; exact free
    refine (⟨retryPerm q.val x (finalWords b),retry_agrees q.val x (finalWords b) h q.property.1 fresh free',?_⟩,⟨finalWords (q.val x),?_⟩)
    · rw [retry_output,out]
    · apply (mem_available b h _).mpr
      rw [← eq]
      intro used
      obtain ⟨e,he,hy⟩ := List.mem_map.mp used
      exact fresh (List.mem_map.mpr ⟨e,he,q.val.injective ((q.property.1 e he).trans hy)⟩)
  left_inv pair := by
    rcases pair with ⟨p,y⟩
    apply Prod.ext
    · apply Subtype.ext
      change retryPerm (retryPerm p.val x y.val) x (finalWords b) = p.val
      simpa only [p.property.2] using cancelRetry p.val x y.val
    · apply Subtype.ext
      change finalWords (retryPerm p.val x y.val x) = y.val
      rw [retry_output,withFinal_words]
  right_inv q := by
    apply Subtype.ext
    change retryPerm (retryPerm q.val x (finalWords b)) x (finalWords (q.val x)) = q.val
    exact cancelRetry q.val x (finalWords b)

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

noncomputable instance referenceFintype (x b : Block) (h : List (Block × Block)) : Fintype (Reference x b h) := by
  classical
  unfold Reference
  infer_instance

noncomputable instance keptFintype (x b : Block) (h : List (Block × Block)) : Fintype (Kept x b h) := by
  classical
  unfold Kept
  infer_instance

theorem uniformBins {x b : Block} {h : List (Block × Block)}
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd) (stat : Kept x b h → ℝ) :
    (𝔼 q, stat q) = 𝔼 p : Reference x b h, 𝔼 y : UnusedWords b h, stat (bins x b h fresh free (p,y)) := by
  let e := bins x b h fresh free
  rw [Fintype.expect_equiv e.symm stat (fun pair => stat (e pair)) (fun q => by rw [e.apply_symm_apply])]
  rw [← univ_product_univ, expect_product]


theorem original_available {b : Block} {h : List (Block × Block)} (free : b ∉ h.map Prod.snd) :
    finalWords b ∈ available b h :=
  (mem_available b h _).mpr (by simpa only [reset] using free)

theorem unused_atom {b : Block} {h : List (Block × Block)} (free : b ∉ h.map Prod.snd) (x : Words) :
    (𝔼 y : UnusedWords b h, if CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode x then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64) * ((Q:ℝ)^5 / (available b h).card) :=
  available_atom b h x (Finset.card_pos.mpr ⟨_,original_available free⟩)

theorem physicalRetry {x b : Block} {h : List (Block × Block)}
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd)
    (reference : Reference x b h) (accept : Kept x b h → Bool) (n : ℕ) :
    let e := bins x b h fresh free
    let test := fun q y => accept (e ((e.symm q).1,y))
    let decode := fun y : UnusedWords b h => CheckpointFinalEntry.decode y.val
    let bucket := ((1+1/2^171)/5^64) * ((Q:ℝ)^5 / (available b h).card)
    (𝔼 q, if accept q then (𝔼 ys : Retry.Tape (UnusedWords b h) n,
      Retry.miss (fun y => decide (decode y = decode (e.symm q).2)) (Retry.search (test q) n ys).1) else 0)
      ≤ 1/((n:ℝ)+1) + bucket ∧
    (𝔼 q, if accept q then (𝔼 ys : Retry.Tape (UnusedWords b h) n, ((Retry.search (test q) n ys).2 : ℝ)) else 0)
      ≤ 1 := by
  intro e test decode bucket
  let : Nonempty (Reference x b h) := ⟨reference⟩
  let : Nonempty (UnusedWords b h) := ⟨⟨finalWords b, original_available free⟩⟩
  have per (p : Reference x b h) := CheckpointEntryRetry.retry_test (fun y => accept (e (p,y))) decode n bucket
    (fun y => unused_atom free y.val)
  constructor
  · rw [uniformBins fresh free]
    refine (expect_le_expect fun p _ => ?_).trans_eq (Fintype.expect_const _)
    simpa only [test, show ∀ p y, e.symm (bins x b h fresh free (p,y)) = (p,y) from fun p y => e.symm_apply_apply (p,y)] using (per p).1
  · rw [uniformBins fresh free]
    refine (expect_le_expect fun p _ => ?_).trans_eq (Fintype.expect_const _)
    simpa only [test, show ∀ p y, e.symm (bins x b h fresh free (p,y)) = (p,y) from fun p y => e.symm_apply_apply (p,y)] using (per p).2

def referenceWords (i : ℕ) : Words := fun j =>
  ⟨i / Q^j.val % Q, Nat.mod_lt _ (by decide)⟩

theorem reference_digits (i : Fin (Q^5)) : referenceWords i = finFunctionFinEquiv.symm i := by
  funext j
  exact Fin.ext (finFunctionFinEquiv_symm_apply_val ..).symm

def referenceIndex (b : Block) (h : List (Block × Block)) : Option (Fin (h.length+1)) :=
  Circuit.BlockHistorySearch.first fun i =>
    if withFinal b (referenceWords i.val) ∈ h.map Prod.snd then none else some i

theorem reference_found (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) :
    ∃ i, referenceIndex b h = some i ∧ withFinal b (referenceWords i.val) ∉ h.map Prod.snd := by
  let out := fun i : Fin (h.length+1) => withFinal b (referenceWords i.val)
  have inj : Function.Injective out := by
    intro i j eq
    have words := congrArg finalWords eq
    simp only [out,withFinal_words] at words
    let ii : Fin (Q^5) := ⟨i,by omega⟩
    let jj : Fin (Q^5) := ⟨j,by omega⟩
    have eq' : finFunctionFinEquiv.symm ii = finFunctionFinEquiv.symm jj :=
      (reference_digits ii).symm.trans (words.trans (reference_digits jj))
    exact Fin.ext (congrArg (fun u : Fin (Q^5) => u.val) (finFunctionFinEquiv.symm.injective eq'))
  cases found : referenceIndex b h with
  | none =>
    have all := (Circuit.BlockHistorySearch.first_none _).mp found
    have used : ∀ i, out i ∈ h.map Prod.snd := by
      intro i
      by_contra free
      exact (by simpa [out, free] using all i : False)
    have lim := blocked_count out inj (h.map Prod.snd)
    simp [used] at lim
  | some i =>
    refine ⟨i,rfl,?_⟩
    obtain ⟨j,hj⟩ := Circuit.BlockHistorySearch.first_some found
    split at hj
    · contradiction
    · exact Option.some.inj hj ▸ ‹_›

theorem reference_same (b : Block) (y : Words) (h : List (Block × Block)) :
    referenceIndex (withFinal b y) h = referenceIndex b h := by
  unfold referenceIndex
  apply congrArg Circuit.BlockHistorySearch.first
  funext i
  simp only [overwrite]

def referenceBlock (b : Block) (h : List (Block × Block)) :=
  (referenceIndex b h).map fun i => withFinal b (referenceWords i.val)

theorem reference_valid (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) :
    ∃ i : Fin (h.length+1), referenceBlock b h = some (withFinal b (referenceWords i.val)) ∧
      withFinal b (referenceWords i.val) ∉ h.map Prod.snd := by
  obtain ⟨i,hit,free⟩ := reference_found b h room
  exact ⟨i,by simp [referenceBlock,hit],free⟩

theorem reference_invariant (b : Block) (y : Words) (h : List (Block × Block)) :
    referenceBlock (withFinal b y) h = referenceBlock b h := by
  rw [referenceBlock,referenceBlock,reference_same]
  apply congrArg (fun f => (referenceIndex b h).map f)
  funext i
  exact overwrite ..

theorem scan_min {n : ℕ} (used : Fin n → Bool) (fuel start : ℕ) (i : Fin n)
    (hit : Circuit.BlockHistorySearch.scan (fun j => if used j then none else some j) fuel start = some i) :
    start ≤ i.val ∧ i.val < start+fuel ∧ ∀ j : Fin n, start ≤ j.val → j.val < i.val → used j = true := by
  induction fuel generalizing start with
  | zero => contradiction
  | succ fuel ih =>
    unfold Circuit.BlockHistorySearch.scan at hit
    split at hit
    next inside =>
      cases k : used ⟨start,inside⟩ with
      | false =>
        simp only [k,Bool.false_eq_true,ite_false,Option.some.injEq] at hit
        subst i
        exact ⟨le_rfl,by simp,fun j lo hi => False.elim ((Nat.not_lt_of_ge lo) hi)⟩
      | true =>
        simp only [k,ite_true] at hit
        obtain ⟨lo,hi,prior⟩ := ih (start+1) hit
        refine ⟨by omega,by omega,fun j hj lt => ?_⟩
        by_cases l : j.val = start
        · exact (Fin.ext l : j = ⟨start,inside⟩) ▸ k
        · exact prior j (by omega) lt
    next => contradiction

theorem reference_first (b : Block) (h : List (Block × Block)) (i : Fin (h.length+1))
    (hit : referenceIndex b h = some i) :
    ∀ j : Fin (h.length+1), j.val < i.val → withFinal b (referenceWords j.val) ∈ h.map Prod.snd := by
  let used := fun j : Fin (h.length+1) => decide (withFinal b (referenceWords j.val) ∈ h.map Prod.snd)
  have scan : Circuit.BlockHistorySearch.scan (fun j => if used j then none else some j) (h.length+1) 0 = some i := by
    simpa only [used,decide_eq_true_eq,referenceIndex,Circuit.BlockHistorySearch.first] using hit
  intro j earlier
  exact of_decide_eq_true ((scan_min used _ _ _ scan).2.2 j (Nat.zero_le _) earlier)

end ProtogaLattice.Exec.IVC.CheckpointBlockFamily
