import ProtogaLattice.Proofs.Compression.Akita.Terminal.Observation.Fork

/-!
# Failure mass for five terminal coordinate forks from one accepted permutation
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalObservedGroup

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaTerminalForkFamily AkitaTerminalForkTrials AkitaTerminalObservedFork RoK Finset

def Few {h : History} {x : State} (base : Tuple) (verify : Verifier) (k : ℕ) (w : GoodWorld h x) :=
  ∃ i, RetryBins.Sparse (coordinates h x base i) (fun v => AkitaTerminalForkTrials.accepted verify v = true) k w

theorem few_mass (h : History) (x : State) (base : Tuple) (verify : Verifier) (k : ℕ) :
    alphabet.card * Nat.card {w : GoodWorld h x // Few base verify k w} ≤ 5*k*Nat.card (GoodWorld h x) := by
  classical
  let _ : Fintype (GoodWorld h x) := Fintype.ofFinite _
  let event := fun (i : Fin 5) => RetryBins.Sparse (coordinates h x base i) (fun v => AkitaTerminalForkTrials.accepted verify v=true) k
  have count := union_count (univ : Finset (Fin 5)) event
  simp only [mem_univ,true_and] at count
  have inc : Nat.card {w : GoodWorld h x // Few base verify k w} ≤ ∑ i, Nat.card {w // event i w} := by exact_mod_cast count
  apply (Nat.mul_le_mul_left alphabet.card inc).trans
  rw [Finset.mul_sum]
  apply (sum_le_sum (fun i _ => thin h x base i _ k)).trans
  simp [Nat.mul_assoc]

abbrev Tape (n : ℕ) := Fin n → Word

def check (x : State) (base current : Tuple) (verify : Verifier) (i : Fin 5) (n : ℕ) (t : Tape n) :=
  draws x base i (fun j => current.get (i.succAbove j)) (current.get i) verify n t

theorem chart_reads {h : History} {x : State} (base : Tuple) (w : GoodWorld h x) (i : Fin 5) :
    let e := coordinates h x base i
    (tuple w).get i = (e.symm w).2 ∧ ∀ j, (tuple w).get (i.succAbove j) = (e.symm w).1.2 j := by
  have law := coordinate_values h x base i ((coordinates h x base i).symm w).1 ((coordinates h x base i).symm w).2
  simpa only [Prod.mk.eta,Equiv.apply_symm_apply] using law

def Miss {h : History} {x : State} (base : Tuple) (verify : Verifier) (n : ℕ) (w : GoodWorld h x) (t : Tape n) :=
  ∃ i, ((check x base (tuple w) verify i n t).runCount (PermQuery.answer w.val)).1 = none

theorem dense_failure {h : History} {x : State} (base : Tuple) (w : GoodWorld h x) (verify : Verifier)
    (Q : ℕ) (bounded : verify.QueryBound Q) (n k : ℕ) (positive : 0 < k)
    (live : AkitaTerminalForkTrials.accepted verify w=true) (dense : ¬ Few base verify k w) :
    Nat.card {t : Tape n // Miss base verify n w t} ≤ 5*(2^131-k)^n := by
  classical
  let fails := fun (i : Fin 5) (t : Tape n) => ((check x base (tuple w) verify i n t).runCount (PermQuery.answer w.val)).1 = none
  have per (i : Fin 5) : Nat.card {t // fails i t} ≤ (2^131-k)^n := by
    let e := coordinates h x base i
    let b := (e.symm w).1
    let c := (e.symm w).2
    have many : k < (RetryBins.successes e (fun v => AkitaTerminalForkTrials.accepted verify v=true) b).card := by
      by_contra! small
      exact dense ⟨i,live,small⟩
    have bound := (capped i b c verify Q bounded n k positive many).2.1
    have chart : coordinates h x base i (b,c) = w := e.apply_symm_apply w
    have read := chart_reads base w i
    change Nat.card {t : Tape n // ((draws x base i (fun j => (tuple w).get (i.succAbove j)) ((tuple w).get i) verify n t).runCount _).1=none} ≤ _
    rw [funext read.2,read.1]
    simpa only [chart] using bound
  have both := union_count (univ : Finset (Fin 5)) fails
  simp only [mem_univ,true_and] at both
  have inc : Nat.card {t : Tape n // Miss base verify n w t} ≤ ∑ i, Nat.card {t // fails i t} := by exact_mod_cast both
  exact inc.trans ((sum_le_sum fun i _ => per i).trans_eq (by simp))

def Failed {h : History} {x : State} (base : Tuple) (verify : Verifier) (n : ℕ) (z : GoodWorld h x × Tape n) :=
  AkitaTerminalForkTrials.accepted verify z.1 = true ∧ Miss base verify n z.1 z.2

set_option maxRecDepth 8192 in
theorem group_failure (h : History) (x : State) (base : Tuple) (verify : Verifier)
    (Q : ℕ) (bounded : verify.QueryBound Q) (n k : ℕ) (positive : 0 < k) :
    alphabet.card * Nat.card {z // Failed (h := h) (x := x) base verify n z} ≤
      Nat.card (GoodWorld h x) * (5*k*(2^131)^n + alphabet.card*(5*(2^131-k)^n)) := by
  classical
  let _ : Fintype (GoodWorld h x) := Fintype.ofFinite _
  let worlds := GoodWorld h x
  let sparse := univ.filter (Few (h := h) (x := x) base verify k)
  let failure := fun (w : GoodWorld h x) => Nat.card {t : Tape n // Failed base verify n (w,t)}
  have split : Nat.card {z // Failed (h := h) (x := x) base verify n z} = ∑ w, failure w := by
    let iso : {z // Failed (h := h) (x := x) base verify n z} ≃ Σ w : GoodWorld h x, {t : Tape n // Failed base verify n (w,t)} :=
      ⟨fun z => ⟨z.val.1,z.val.2,z.property⟩,fun z => ⟨(z.1,z.2.val),z.2.property⟩,fun _ => rfl,fun _ => rfl⟩
    rw [Nat.card_congr iso,Nat.card_eq_fintype_card,Fintype.card_sigma]
    simp only [failure,Nat.card_eq_fintype_card]
  have localBound (w : GoodWorld h x) : failure w ≤
      (if w ∈ sparse then (2^131)^n else 0) + 5*(2^131-k)^n := by
    by_cases light : w ∈ sparse
    · rw [ite_eq_left light]
      apply Nat.le_add_right_of_le
      have width : Nat.card (Tape n) = (2^131)^n := by simp [Tape,Word,AkitaSharedPool.Code,Nat.card_eq_fintype_card]; rfl
      exact (Nat.card_le_card_of_injective Subtype.val Subtype.val_injective).trans_eq width
    · rw [ite_eq_right light,zero_add]
      by_cases live : AkitaTerminalForkTrials.accepted verify w=true
      · have reduction : failure w = Nat.card {t : Tape n // Miss base verify n w t} :=
          Nat.card_congr (Equiv.subtypeEquivRight fun t => by simp [Failed,live])
        rw [reduction]
        exact dense_failure base w verify Q bounded n k positive live (fun p => light (mem_filter.mpr ⟨mem_univ _,p⟩))
      · have empty : IsEmpty {t : Tape n // Failed base verify n (w,t)} := ⟨fun v => live v.property.1⟩
        exact (Nat.card_of_isEmpty (α := {t : Tape n // Failed base verify n (w,t)})).le.trans (Nat.zero_le _)
  have sparseBound : alphabet.card * sparse.card ≤ 5*k*Nat.card (GoodWorld h x) := by
    simpa only [Nat.card_eq_fintype_card,Fintype.card_subtype,sparse] using few_mass h x base verify k
  rw [split]
  apply (Nat.mul_le_mul_left _ (sum_le_sum (fun w _ => localBound w))).trans
  rw [sum_add_distrib]
  simp only [sum_ite_mem,univ_inter,sum_const,nsmul_eq_mul,card_univ]
  rw [← Nat.card_eq_fintype_card]
  calc
    _ = (alphabet.card*sparse.card)*(2^131)^n + Nat.card worlds*(alphabet.card*(5*(2^131-k)^n)) := by dsimp [worlds]; ring
    _ ≤ (5*k*Nat.card worlds)*(2^131)^n + Nat.card worlds*(alphabet.card*(5*(2^131-k)^n)) :=
      Nat.add_le_add_right (Nat.mul_le_mul_right _ sparseBound) _
    _ = _ := by dsimp [worlds]; ring

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalObservedGroup
