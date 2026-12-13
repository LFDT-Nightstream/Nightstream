import W24PoseidonPair
import W24ReportWork

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Compact.Collision
open ProtogaLattice.Exec.Memory
open Starstream (Packet Blocks chains chainPair)
open Starstream.LaneHash (StatePair)
open W24 (Steps)
open Fin.CommRing

noncomputable section

/-- Supplied step charges. Each payment adds one step even at zero fee.
`chainList` covers constructing one lane's Cartesian product, and `pack` covers
assembling all candidate pairs, including conversion to padded chunks. -/
structure Fee where
  lane : ℕ
  state : ℕ
  chainList : ℕ
  chainTest : ℕ
  winnerTest : ℕ
  pack : ℕ
  output : ℕ

def Fee.time (f : Fee) : ℕ :=
  3 * (f.lane + 1 + (f.state + 1) + (f.chainList + 1) + 1) + 1424 * (f.chainTest + 1) +
    (f.pack + 1) + 9 * (f.winnerTest + 1) + (f.output + 1)

private def scan {α : Type} (fee : ℕ) (test : α → Bool) : List α → Steps (Option α)
  | [] => .done none
  | x :: xs => (Steps.paid fee (fun _ => test x)).bind fun ok =>
    if ok then .done (some x) else scan fee test xs

private theorem scan_within {α : Type} (fee : ℕ) (test : α → Bool) (xs : List α) :
    (scan fee test xs).Within (xs.find? test) (xs.length * (fee + 1)) := by
  induction xs with
  | nil => exact Steps.done_within _ _
  | cons x xs ih =>
    rw [scan, List.find?_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
    refine (Steps.paid_within _ _).bind ?_
    cases test x
    · exact ih
    · exact Steps.done_within _ _

private abbrev Row := Option LanePair × Option StatePair × Option (Blocks × Blocks)

private def pack (rows : Fin 3 → Row) : List Pair :=
  let indices := List.finRange 3
  indices.filterMap (fun i => (rows i).1.map Pair.lane) ++
    (indices.filterMap (fun i => (rows i).2.1.map Pair.nebula) ++
     indices.filterMap (fun i => (rows i).2.2.map (Pair.nebula ∘ raw)))

local instance (a b : Blocks) : Decidable (TranscriptCollision a b) :=
  inferInstanceAs (Decidable (blockChunks a ≠ blockChunks b ∧
    squeezeDigest (absorbed a) = squeezeDigest (absorbed b)))

variable {Id : Type} (reg : Id → Statement) (z : Packet reg) (fees : Fee)

private def row (i : Fin 3) : Row :=
  (lanePair (reg z.1).registered i (z.2 i), statePair (reg z.1).registered i (z.2 i),
    chainPair (chains (z.2 i)))

private def readRow (i : Fin 3) : Steps Row :=
  (Steps.paid fees.lane (fun _ => lanePair (reg z.1).registered i (z.2 i))).bind fun a =>
  (Steps.paid fees.state (fun _ => statePair (reg z.1).registered i (z.2 i))).bind fun b =>
  (Steps.paid fees.chainList (fun _ =>
    let xs := chains (z.2 i)
    xs ×ˢ xs)).bind fun pairs =>
  (scan fees.chainTest (fun p => decide (TranscriptCollision p.1 p.2)) pairs).bind fun c =>
  .done (a, b, c)

private def rowPrice (i : Fin 3) : ℕ :=
  fees.lane + 1 + (fees.state + 1 + (fees.chainList + 1 +
    ((chains (z.2 i) ×ˢ chains (z.2 i)).length * (fees.chainTest + 1) + 0)))

private theorem readRow_within (i : Fin 3) :
    (readRow reg z fees i).Within (row reg z i) (rowPrice reg z fees i) := by
  unfold readRow rowPrice
  refine (Steps.paid_within _ _).bind ((Steps.paid_within _ _).bind
    ((Steps.paid_within _ _).bind ((scan_within _ _ _).bind ?_)))
  exact Steps.done_within _ _

def metered : Steps (Option Pair) :=
  (Steps.collect (readRow reg z fees) (none, none, none) (List.finRange 3)).bind fun rows =>
  (Steps.paid fees.pack (fun _ => pack rows)).bind fun xs =>
  (scan fees.winnerTest (fun p => decide p.Wins) xs).bind fun out =>
  Steps.paid fees.output (fun _ => out)

theorem metered_within
    (cap : (∑ c : Fin 3, (chains (z.2 c) ×ˢ chains (z.2 c)).length) ≤ 1424) :
    (metered reg z fees).Within (solve reg z) fees.time := by
  have rows := Steps.collect_within (readRow_within reg z fees) (none, none, none) (List.finRange 3)
  simp only [List.mem_finRange, ite_true] at rows
  simp only [List.finRange, List.map_ofFn, Function.comp_def,
    List.sum_ofFn, rowPrice, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, smul_eq_mul, ← Finset.sum_mul] at rows
  have tests := Nat.mul_le_mul_right (fees.chainTest + 1) cap
  have winners := Nat.mul_le_mul_right (fees.winnerTest + 1) (candidates_length reg z)
  unfold metered
  refine Steps.Within.mono (rows.bind ((Steps.paid_within fees.pack _).bind
    ((scan_within fees.winnerTest (fun p : Pair => decide p.Wins) (candidates reg z)).bind
      (Steps.paid_within fees.output _)))) ?_
  unfold Fee.time
  omega

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Collision.metered_within

end
end ProtogaLattice.Akita.Fresh24.Compact.Collision
