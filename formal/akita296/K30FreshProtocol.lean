import K30FreshLinear
import K30FreshTicket
import Mathlib.Data.Finset.Sort

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators

abbrev Header (Root : Type) := Image × Root
abbrev Reply (Proof : Type) := F × Values × Proof
abbrev Point (Root Proof : Type) := Header Root × Reply Proof
abbrev Oracle (Root Proof : Type) := Point Root Proof → Fin (2 ^ 20)

structure Test (Root Proof : Type) where
  commit : Key → Word → Root
  prove : Key → Word → F → Proof
  check : Key → Image → Root → F → Values → Proof → Bool
  complete : ∀ A w x, check A (project A (columns w)) (commit A w) x (sample w x)
    (prove A w x) = true

structure Receipt (Root Proof : Type) where
  root : Root
  replies : Fin 16 → Reply Proof

variable {Root Proof : Type}

def point (p : Point Root Proof) : F := p.2.1

def values (p : Point Root Proof) : Values := p.2.2.1

def points (V : Image) (r : Receipt Root Proof) (i : Fin 16) : Point Root Proof :=
  ((V, r.root), r.replies i)

def keys (V : Image) (r : Receipt Root Proof) : List (Point Root Proof) :=
  List.ofFn (points V r)

theorem keys_length (V : Image) (r : Receipt Root Proof) : (keys V r).length = 16 :=
  List.length_ofFn

theorem point_mem (V : Image) (r : Receipt Root Proof) (i : Fin 16) :
    points V r i ∈ keys V r :=
  List.mem_ofFn.mpr ⟨i, rfl⟩

def paid (h : Oracle Root Proof) (V : Image) (r : Receipt Root Proof) : Prop :=
  ∀ i, h (points V r i) = 0

theorem paid_iff (h : Oracle Root Proof) (V : Image) (r : Receipt Root Proof) :
    paid h V r ↔ ∀ p ∈ keys V r, h p = 0 := by
  constructor
  · intro ok p hp
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
    exact ok i
  · exact fun ok i => ok _ (point_mem V r i)

variable (C : Test Root Proof) (A : Key)

def valid (p : Point Root Proof) : Prop :=
  C.check A p.1.1 p.1.2 (point p) (values p) p.2.2.2 = true

def eligible (p : Point Root Proof) : Prop :=
  valid C A p ∧ rangeCheck (point p) (values p)

def admissible (V : Image) (r : Receipt Root Proof) : Prop :=
  Function.Injective (point ∘ points V r) ∧ ∀ i, eligible C A (points V r i)

def collect (log : List (Point Root Proof)) (g : Header Root) : Finset (Point Root Proof) :=
  log.toFinset.filter fun p => eligible C A p ∧ p.1 = g

theorem mem_collect (log : List (Point Root Proof)) (g : Header Root) (p : Point Root Proof) :
    p ∈ collect C A log g ↔ p ∈ log ∧ eligible C A p ∧ p.1 = g := by
  simp only [collect, Finset.mem_filter, List.mem_toFinset]

theorem paid_count (log : List (Point Root Proof)) (h : Oracle Root Proof)
    (V : Image) (r : Receipt Root Proof) (adm : admissible C A V r) (ok : paid h V r)
    (inc : ∀ i, points V r i ∈ log) :
    16 ≤ ((collect C A log (V, r.root)).filter fun p => h p = 0).card := by
  have inj : Function.Injective (points V r) := fun _ _ eq => adm.1 (congrArg point eq)
  have sub : Finset.univ.image (points V r) ⊆
      (collect C A log (V, r.root)).filter fun p => h p = 0 := by
    intro p hp
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hp
    exact Finset.mem_filter.mpr ⟨(mem_collect ..).mpr ⟨inc i, adm.2 i, rfl⟩, ok i⟩
  simpa only [Finset.card_image_of_injective _ inj, Finset.card_univ, Fintype.card_fin] using
    Finset.card_le_card sub

def indices (s : Finset (Point Root Proof)) : Finset F := s.image point

def answers (s : Finset (Point Root Proof)) (x : F) : Values :=
  ∑ p ∈ s.filter (fun p => point p = x), values p

theorem answers_at (s : Finset (Point Root Proof)) (inj : Set.InjOn point (s : Set (Point Root Proof)))
    (p : Point Root Proof) (hp : p ∈ s) : answers s (point p) = values p := by
  unfold answers
  refine Finset.sum_eq_single_of_mem p (Finset.mem_filter.mpr ⟨hp, rfl⟩) ?_
  intro q hq ne
  have h := Finset.mem_filter.mp hq
  exact (ne (inj h.1 hp h.2)).elim

def batch (g : Header Root) (s : Finset (Point Root Proof)) : Prop :=
  ∀ p ∈ s, valid C A p ∧ p.1 = g

def ambiguous (g : Header Root) (s : Finset (Point Root Proof)) : Prop :=
  batch C A g s ∧ ¬ Set.InjOn point (s : Set (Point Root Proof))

def inconsistent (g : Header Root) (s : Finset (Point Root Proof)) : Prop :=
  batch C A g s ∧ Set.InjOn point (s : Set (Point Root Proof)) ∧ 3 * Width ≤ s.card ∧
    ¬ LinearCheck A g.1 (indices s) (answers s)

namespace PCS

section

local instance fieldOrder : LinearOrder F := LinearOrder.lift' ZMod.val (ZMod.val_injective _)

def first (n : ℕ) (xs : Finset F) : Finset F :=
  ((xs.sort (· ≤ ·)).take n).toFinset

theorem first_subset (n : ℕ) (xs : Finset F) : first n xs ⊆ xs := by
  intro x hx
  exact (Finset.mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hx))

theorem first_card (n : ℕ) (xs : Finset F) : (first n xs).card = min n xs.card := by
  unfold first
  rw [List.toFinset_card_of_nodup, List.length_take, Finset.length_sort]
  exact (Finset.sort_nodup _ _).sublist (List.take_sublist _ _)

end

end PCS

theorem reconstruct_subset {A : Key} {V : Image} {xs : Finset F} {ys : F → Values}
    (fit : Fits A V xs ys) {window : Finset F}
    (sub : window ⊆ xs) (many : Width ≤ window.card) :
    reconstruct window ys = reconstruct xs ys := by
  obtain ⟨w, _, agree⟩ := fit
  unfold reconstruct
  rw [recover_eq _ _ many w (fun x hx => agree x (sub hx)),
    recover_eq _ _ (many.trans (Finset.card_le_card sub)) w agree]

theorem reconstruct_first {A : Key} {V : Image} {xs : Finset F} {ys : F → Values}
    (fit : Fits A V xs ys) :
    reconstruct (PCS.first Width xs) ys = reconstruct xs ys := by
  by_cases many : Width ≤ xs.card
  · exact reconstruct_subset fit (PCS.first_subset _ _)
      (by rw [PCS.first_card, min_eq_left many])
  · rw [Finset.eq_of_subset_of_card_le (PCS.first_subset Width xs)
      (by rw [PCS.first_card, min_eq_right (Nat.le_of_not_ge many)])]

def extract (s : Finset (Point Root Proof)) : Unmix.Vector :=
  reconstruct (PCS.first Width (indices s)) (answers s)

theorem extract_or_report (g : Header Root) (log : List (Point Root Proof))
    (large : 3 * Width ≤ (collect C A log g).card) :
    let s := collect C A log g
    ambiguous C A g s ∨ inconsistent C A g s ∨
      (negaNorm Params.v1Modulus 64).vecNorm (extract s) ≤ 1 ∧ A *ᵥ extract s = g.1 := by
  let s := collect C A log g
  have all : batch C A g s := by
    intro p hp
    obtain ⟨_, ok, eq⟩ := (mem_collect C A log g p).mp hp
    exact ⟨ok.1, eq⟩
  by_cases inj : Set.InjOn point (s : Set (Point Root Proof))
  · right
    by_cases fits : LinearCheck A g.1 (indices s) (answers s)
    · right
      have enough : 3 * Width ≤ (indices s).card := by
        rw [indices, Finset.card_image_of_injOn inj]
        exact large
      have fit := (fits_iff _ _ _ _ enough).mpr fits
      rw [extract, reconstruct_first fit]
      apply reconstruct_short A g.1 (indices s) (answers s) enough fit
      intro x hx
      obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hx
      rw [answers_at s inj p hp]
      exact ((mem_collect C A log g p).mp hp).2.1.2
    · exact Or.inl ⟨all, inj, large, fits⟩
  · exact Or.inl ⟨all, inj⟩

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Test
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Receipt
#audit_axioms ProtogaLattice.Akita.K30.Fresh.point
#audit_axioms ProtogaLattice.Akita.K30.Fresh.values
#audit_axioms ProtogaLattice.Akita.K30.Fresh.points
#audit_axioms ProtogaLattice.Akita.K30.Fresh.keys
#audit_axioms ProtogaLattice.Akita.K30.Fresh.keys_length
#audit_axioms ProtogaLattice.Akita.K30.Fresh.point_mem
#audit_axioms ProtogaLattice.Akita.K30.Fresh.paid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.paid_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.valid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.eligible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.admissible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.collect
#audit_axioms ProtogaLattice.Akita.K30.Fresh.mem_collect
#audit_axioms ProtogaLattice.Akita.K30.Fresh.paid_count
#audit_axioms ProtogaLattice.Akita.K30.Fresh.indices
#audit_axioms ProtogaLattice.Akita.K30.Fresh.answers
#audit_axioms ProtogaLattice.Akita.K30.Fresh.answers_at
#audit_axioms ProtogaLattice.Akita.K30.Fresh.batch
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ambiguous
#audit_axioms ProtogaLattice.Akita.K30.Fresh.inconsistent
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first_subset
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first_card
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct_subset
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct_first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.extract
#audit_axioms ProtogaLattice.Akita.K30.Fresh.extract_or_report
