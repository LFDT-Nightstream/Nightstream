import W24CellDecodeWords

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Factored

variable {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Tails}

private def padded (deg : Fin 9) (f : Fin (deg.val + 1) → K) : Move :=
  .recv (WireRound.padded (⟨deg.val, Nat.le_of_lt_succ deg.isLt, f, 0⟩ : WireRound K 8))

private def page {degs : DirectBytes.Degrees} (a : DirectBytes.Argument raw widths degs)
    (j : Fin 76) : List Move :=
  if h : 3 ≤ j.val ∧ j.val < 25 then
    [padded (degs 0) (a.fresh 0 ⟨j.val - 3, by change _ < 22; omega⟩)]
  else if h : 28 ≤ j.val ∧ j.val < 49 then
    [padded (degs 1) (a.fresh 1 ⟨j.val - 28, by change _ < 21; omega⟩)]
  else if j.val = 49 then [.recv a.named]
  else if h : 51 ≤ j.val ∧ j.val < 75 then [.recv (a.main ⟨j.val - 51, by omega⟩)]
  else []

set_option maxHeartbeats 2000000 in
private theorem page_eq {degs : DirectBytes.Degrees} (a : DirectBytes.Argument raw widths degs)
    (r : Early.ApplicationRows) (d : DirectBytes.Draws) (j : Fin 76) :
    segments (a.transcript r d).path j.val = page a j := by
  fin_cases j <;> rfl

private theorem scan_eq {n m : ℕ} (rows other : Fin n → Factored.Row K m) (v : K) (i : Fin n)
    (before : ∀ k : Fin n, k.val < i.val → rows k = other k)
    (current : (rows i).coeff = (other i).coeff) :
    (Factored.scan rows v).1 i = (Factored.scan other v).1 i := by
  induction n generalizing v with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp only [Factored.scan, Fin.cons_zero, current]
    | succ i =>
      simp only [Factored.scan, Fin.cons_succ, before 0 (Nat.zero_lt_succ i.val)]
      exact ih _ _ _ i (fun k h => before k.succ (Nat.succ_lt_succ h)) current

attribute [local irreducible] Factored.scan

private theorem fresh_eq (a : Factored.Argument raw widths tails) (d d' : DirectBytes.Draws)
    (g : Fin 2) (i : Fin (DirectBytes.roundCounts g))
    (alpha : d.alpha g = d'.alpha g)
    (before : ∀ k : Fin (DirectBytes.roundCounts g), k.val < i.val → d.fresh g k = d'.fresh g k) :
    (a.expand d).fresh g i = (a.expand d').fresh g i := by
  apply scan_eq
  · intro k lt
    rw [alpha, before k lt]
  · rw [alpha]
    rfl

private theorem main_eq (a : Factored.Argument raw widths tails) (d d' : DirectBytes.Draws)
    (i : Fin 24) (o : d.omega = d'.omega) (m : d.mu = d'.mu)
    (before : ∀ k : Fin 24, k.val < i.val → d.main k = d'.main k) :
    (a.expand d).main i = (a.expand d').main i := by
  simp only [Factored.Argument.expand, Factored.Argument.scalarBatch, o, m]
  apply scan_eq
  · intro k lt
    rw [before k lt]
  · rfl

private theorem scalar_same {y z : Y} (k : Fin 75) (h : y k = z k) :
    scalarWord y k = scalarWord z k := by rw [scalarWord, scalarWord, h]

private theorem page_congr (a : Factored.Argument raw widths tails) (y z : Y) (j : Fin 76)
    (same : ∀ k : Fin 75, k.val < j.val → y k = z k) :
    page (a.expand (decode y)) j = page (a.expand (decode z)) j := by
  unfold page
  split_ifs
  · apply congrArg (fun f => [padded _ f])
    apply fresh_eq
    · exact congrArg (fun v : Words 0 => fun i => coords.symm (v i)) (same 0 (by omega))
    · intro k lt
      dsimp at lt
      exact scalar_same ⟨3 + k.val, by omega⟩ (same _ (by dsimp; omega))
  · apply congrArg (fun f => [padded _ f])
    apply fresh_eq
    · exact congrArg (fun v : Words 25 => fun i => coords.symm (v i)) (same 25 (by omega))
    · intro k lt
      dsimp at lt
      exact scalar_same ⟨28 + k.val, by omega⟩ (same _ (by dsimp; omega))
  · rfl
  · apply congrArg (fun f => [Move.recv f])
    apply main_eq
    · exact scalar_same 49 (same 49 (by omega))
    · exact scalar_same 50 (same 50 (by omega))
    · intro k lt
      dsimp at lt
      exact scalar_same ⟨51 + k.val, by omega⟩ (same _ (by dsimp; omega))
  · rfl

theorem cells_congr (a : Factored.Argument raw widths tails) (r : Early.ApplicationRows)
    (d d' : DirectBytes.Draws) (j : ℕ) (le : j ≤ 75)
    (same : ∀ k : Fin 75, k.val < j → expected d k = expected d' k) :
    (cellsOf (a.transcript r d).path j : Fin 4 → Cell K 33 3029804899) =
      cellsOf (a.transcript r d').path j := by
  let i : Fin 76 := ⟨j, Nat.lt_succ_of_le le⟩
  apply cellsOf_congr
  refine (page_eq (a.expand d) r d i).trans (Eq.trans ?_ (page_eq (a.expand d') r d' i).symm)
  simpa only [decode_expected] using page_congr a (expected d) (expected d') i same

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.cells_congr
end
end ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw
