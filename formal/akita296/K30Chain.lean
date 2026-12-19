import K30Segments

/-! Akita Theorem 10.45. Adapted from SuperNeo #296, 68b0b0d, Extract.Compose
(Apache-2.0, see NOTICE), for the PGL key, witness and inverse-table order. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Track

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Lib (mle)
open Compose (worked_none)
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩

noncomputable section
variable {B : Batch (Fin 3)} {Wire Coord Slot E Mid : Type} {total : ℕ}
  [Field E] [Algebra Zq E] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
  (C : Track B Wire Coord Slot E Mid total)

variable {Inner BreakT CandT KeyT : Type} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  {body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire) Inner BreakT
    CandT KeyT
    (Option B.Weak)}
  {key : (g : Fin 3) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin 3 → ℕ}
  {commit : Wire → (g : Fin 3) → (B.shape g).Payload} {value : Wire → Fin 3 → E}
  {place : Wire → Fin 3 → List E} {error : ℝ} {loops tree : ℕ}

structure Ran (commit : Wire → (g : Fin 3) → (B.shape g).Payload) (value : Wire → Fin 3 → E)
    (place : Wire → Fin 3 → List E) (point : Prefix Wire (Option Coord → Slot) total) : Prop where
  led : ∃ m, C.front.game 0 point = .pure (some m)
  bound : commit (point.wire C.root) = C.bound (point.take C.front.finish)
  ended : ∃ claims, C.back.game (fun _ _ => 0) point = .pure (some claims) ∧
    place (point.wire C.root) = (fun g => (claims g).1) ∧
    value (point.wire C.root) = fun g => (claims g).2

def Middle (key : (g : Fin 3) → Key (B.shape g)) (mass : Fin 3 → ℕ)
    (point : Prefix Wire (Option Coord → Slot) total) (opening : Option B.Weak) : Prop :=
  Decommits key mass (fun _ => True) (C.bound (point.take C.front.finish)) opening ∧
    C.back.test (point.take C.front.finish) (Batch.tablesOf opening)

def Extracted (key : (g : Fin 3) → Key (B.shape g)) (mass : Fin 3 → ℕ)
    (point : Prefix Wire (Option Coord → Slot) total) (opening : Option B.Weak) : Prop :=
  Decommits key mass (· ≠ 2) (C.bound (point.take 0)) opening ∧
    (Batch.tablesOf opening 0 = C.layer.key → C.layer.good (point.wire 0) (Batch.tablesOf opening 1))

noncomputable def backChain (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire) Inner
      BreakT CandT KeyT
      (Option B.Weak))
    (key : (g : Fin 3) → Key (B.shape g)) (openKey : B.OpenKey) (mass : Fin 3 → ℕ)
    (embed : B.LevelBreak key openKey
      (fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g)) → BreakT) :=
  C.back.over accept body (fun inner => Batch.tablesOf (body.witness inner))
    (fun inner other => embed (Batch.collide key openKey _ (body.witness inner)
      (body.witness other)))
    (C.Middle key mass)

noncomputable def chain (accept : Prefix Wire (Option Coord → Slot) total → Prop)
    (body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire) Inner
      BreakT CandT KeyT
      (Option B.Weak))
    (key : (g : Fin 3) → Key (B.shape g)) (openKey : B.OpenKey) (mass : Fin 3 → ℕ)
    (embed : B.LevelBreak key openKey
      (fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g)) → BreakT) :=
  C.front.over accept (C.backChain accept body key openKey mass embed)
    (fun inner => (Batch.tablesOf ((C.backChain accept body key openKey mass embed).witness
        inner) 0,
      Batch.tablesOf ((C.backChain accept body key openKey mass embed).witness inner) 1))
    (fun inner other => embed (Batch.collide key openKey _
      ((C.backChain accept body key openKey mass embed).witness inner)
      ((C.backChain accept body key openKey mass embed).witness other)))
    (C.Extracted key mass)

def price : ℝ := (C.layer.before + C.layer.after : ℕ) * rate

variable {C}

theorem suffix [Nonempty Coord] (sized : C.Sized)
    (ran : ∀ point, accept point → C.Ran commit value place point)
    (embed : B.LevelBreak key openKey
      (fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g)) → BreakT)
    (embedded : ∀ solution, solution.isSome → body.breaks (embed solution))
    (later : Tier.Suffix accept C.root (OpensAt C.root commit value place key mass)
      body error loops tree) :
    Tier.Suffix accept 0 (C.Extracted key mass)
      (C.chain accept body key openKey mass embed)
      (C.price + error) (2 + loops) (4 * tree) := by
  have decommits : ∀ point opening, accept point →
      OpensAt C.root commit value place key mass point opening →
      Decommits key mass (fun _ => True) (C.bound (point.take C.front.finish)) opening := by
    rintro point _ accepted ⟨⟨ω, rfl, certified⟩, _⟩
    refine ⟨ω, rfl, fun g _ => ?_⟩
    rw [← (ran point accepted).bound]
    exact certified g
  have early : ∀ point opening, C.Middle key mass point opening →
      Decommits key mass (· ≠ 2) (C.bound (point.take 0)) opening := by
    rintro point _ ⟨⟨ω, rfl, certified⟩, _⟩
    refine ⟨ω, rfl, fun g small => ?_⟩
    have group := certified g trivial
    rwa [sized.early _ g small,
      Prefix.take_take (show 0 ≤ C.front.finish from Nat.le_add_right _ _)] at group
  have middle := C.back.suffix_before (back_valid sized) later sized.fits Batch.tablesOf
    (fun opening other => embed (Batch.collide key openKey _ opening other))
    (C.Middle key mass)
    (fun point opening opens => by
      show Decommits key mass _ (C.bound ((point.take C.front.finish).take C.front.finish))
          opening ∧
        C.back.test ((point.take C.front.finish).take C.front.finish) (Batch.tablesOf opening)
      rw [Prefix.take_take le_rfl]
      exact opens)
    (fun point opening accepted opens good => ⟨decommits point opening accepted opens, good⟩)
    (fun point opening accepted opens => by
      obtain ⟨claims, ended, places, values⟩ := (ran point accepted).ended
      refine ⟨⟨some claims, back_game sized _ _ ended, claims, rfl, fun _ => ?_⟩,
        worked_none rfl point⟩
      have claimed := opens.2
      rw [Prefix.wire_take le_rfl, places, values] at claimed
      intro g
      unfold ProtogaLattice.Compression.Lib.mle
      rw [Fresh24.fold_agrees]
      exact (congrFun claimed g).symm)
    (fun point other opening opening' accepted accepted' opens opens' same different => by
      have same : point.take C.front.finish = other.take C.front.finish := same
      have right := decommits other opening' accepted' opens'
      rw [← same] at right
      obtain ⟨g, differs⟩ := Function.ne_iff.mp different
      exact embedded _ ((decommits point opening accepted opens).collide_isSome openKey right
        trivial differs))
  have result := C.front.suffix_before (front_valid sized) middle
    (show C.front.finish ≤ total from (Nat.le_add_right _ _).trans sized.fits)
    (fun opening : Option B.Weak => (Batch.tablesOf opening 0, Batch.tablesOf opening 1))
    (fun opening other => embed (Batch.collide key openKey _ opening other))
    (C.Extracted key mass)
    (fun point opening opens => by
      show C.Extracted key mass (point.take 0) opening
      exact ⟨by
        rw [Prefix.take_take le_rfl]
        exact opens.1, by
        rw [Prefix.wire_take (Nat.zero_le _)]
        exact opens.2⟩)
    (fun point opening accepted opens good => ⟨early point opening opens, by
      have good : Batch.tablesOf opening 0 = C.layer.key →
        C.layer.good ((point.take 0).wire 0) (Batch.tablesOf opening 1) := good
      rwa [Prefix.wire_take (Nat.zero_le _)] at good⟩)
    (fun point opening accepted opens => by
      obtain ⟨m, ended⟩ := (ran point accepted).led
      refine ⟨⟨some m, front_game sized _ ended, fun honest => ?_⟩, worked_none rfl point⟩
      obtain ⟨m', found, stable⟩ := opens.2 honest
      have same : some m' = some m := by
        rw [← found, C.ran_take]
        unfold Track.ran
        rw [ended]
        rfl
      exact ⟨m', same.symm, stable⟩)
    (fun point other opening opening' accepted accepted' opens opens' same different => by
      have same : point.take 0 = other.take 0 := same
      have right := early other opening' opens'
      rw [← same] at right
      by_cases zero : Batch.tablesOf opening 0 = Batch.tablesOf opening' 0
      · exact embedded _ ((early point opening opens).collide_isSome openKey right (g := 1)
          (by decide) fun one => different (Prod.ext zero one))
      · exact embedded _ ((early point opening opens).collide_isSome openKey right (g := 0)
          (by decide) zero))
  have costs : (credit (List.replicate C.layer.before rate)
      (List.replicate (List.replicate C.layer.before rate).length 0)).sum +
      ((credit (List.replicate C.layer.after rate)
        (List.replicate (List.replicate C.layer.after rate).length 0)).sum + error) =
      C.price + error := by
    rw [credit_zero, credit_zero, List.sum_replicate, List.sum_replicate, nsmul_eq_mul,
      nsmul_eq_mul, price, Nat.cast_add]
    ring
  have count : 1 + (1 + loops) = 2 + loops := by omega
  have size : 2 * (2 * tree) = 4 * tree := by omega
  rw [← costs, ← count, ← size]
  exact result

end
end ProtogaLattice.Akita.K30.Track

#audit_axioms ProtogaLattice.Akita.K30.Track.suffix
