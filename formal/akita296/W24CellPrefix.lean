import W24CellPrefixWords
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Link (Coord)
open W24Link.PrefixLaw (K R)

attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

namespace W24Link.PrefixLaw

private theorem from_reads {α Wire : Type} {g : Game α} {path : List Move} {result : α}
    {xs : List (R × Wire)}
    (run : g.Runs path result)
    (seen : ∀ (i : ℕ) (m : Move), (drawList path)[i]? = some m →
      ∃ x : R × Wire, xs[i]? = some x ∧ ReadMove x.1 m) :
    Samples (Coord → CodeSlot K) g path (xs.map fun x => view x.1) := by
  induction g generalizing path xs with
  | pure =>
    cases path with
    | nil => exact trivial
    | cons m path => cases m <;> exact run.elim
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | draw => exact run.elim
      | recv x =>
        obtain ⟨same, rest⟩ := run
        exact ⟨same, ih _ rest seen⟩
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | recv => exact run.elim
      | draw x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨first, got, ok⟩ := seen 0 (.draw x) (by rw [drawList, List.getElem?_cons_zero])
        cases xs with
        | nil => cases got
        | cons y ys =>
          obtain rfl : y = first := Option.some.inj got
          exact ⟨rfl, ok, ih x rest (fun i m found => seen (i + 1) m found)⟩

theorem prefixSamples {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}
    (a : Factored.Argument raw widths tails) (r : Early.ApplicationRows) (draws : DirectBytes.Draws)
    {Wire : Type} (p : W24Link.Path K Wire) (ok : a.Checked r draws)
    (complete : p.rest.length = 568)
    (seen : ∀ k : Fin 75, ∃ reply, p.reply k.val = some reply ∧ read k reply = expected draws k) :
    Samples (Coord → CodeSlot K) (a.game r draws) (a.transcript r draws).path
      ((Early.prefixMoves p).map Prod.fst) := by
  rw [Early.prefixMoves, List.map_map]
  apply from_reads (xs := p.rest.take 75) (a.plays r draws ok)
  rw [drawList_transcript]
  intro i m got
  obtain ⟨inside, eq⟩ := List.getElem?_eq_some_iff.mp got
  rw [List.getElem_ofFn] at eq
  rw [List.length_ofFn] at inside
  let k : Fin 75 := ⟨i, inside⟩
  obtain ⟨reply, got, readout⟩ := seen k
  have lt : i < p.rest.length := by omega
  have at_i : p.rest[i]? = some p.rest[i] := List.getElem?_eq_getElem lt
  have same : p.rest[i].1 = reply := by
    change (p.rest[i]?.map Prod.fst) = some reply at got
    rw [at_i] at got
    exact Option.some.inj got
  refine ⟨p.rest[i], (List.getElem?_take_of_lt inside).trans at_i, ?_⟩
  rw [same, ← eq]
  exact readMove_expected draws k reply readout

end W24Link.PrefixLaw

namespace Factored

theorem Layout.packs_count {Slot : Type} [Fintype Slot] {path : List Move} {n i j : ℕ}
    (h : Layout Slot path n i j) : Packs K 33 3029804899 4 path i ∧ countDraws path = n := by
  induction h with
  | done => exact ⟨trivial, rfl⟩
  | recv _ space fits _ ih => exact ⟨⟨space, fits, ih.1⟩, ih.2⟩
  | draw _ _ _ ih => exact ⟨ih.1, congrArg Nat.succ ih.2⟩

open W24Link.PrefixLaw (read expected prefixSamples)

theorem Argument.presented_of_reads {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Tails}
    (a : Argument raw widths tails) (r : Early.ApplicationRows) (draws : DirectBytes.Draws)
    {D : Type} (p : W24Link.Path K (Message D)) (ok : a.Checked r draws)
    (complete : p.rest.length = 568)
    (seen : ∀ k : Fin 75, ∃ reply, p.reply k.val = some reply ∧ read k reply = expected draws k)
    (cells : ∀ j ≤ 75, (p.wire j).cells = cellsOf (a.transcript r draws).path j) :
    a.Presented r draws p := by
  obtain ⟨packs, count⟩ := (layout (CodeSlot K) (a.transcript r draws)).packs_count
  refine pathOf_of_samples (prefixSamples a r draws p ok complete seen) packs (cells 0 (by decide)) ?_
  intro j lt move found
  rw [count] at lt
  rw [Early.prefixMoves, List.getElem?_map, List.getElem?_take_of_lt lt] at found
  obtain ⟨x, h, rfl⟩ := Option.map_eq_some_iff.mp found
  have after : p.wire (j + 1) = x.2 := by rw [Prefix.wire, h]; rfl
  exact after ▸ cells (j + 1) lt

end Factored

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.prefixSamples
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Layout.packs_count
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.presented_of_reads

end ProtogaLattice.Akita.Fresh24
