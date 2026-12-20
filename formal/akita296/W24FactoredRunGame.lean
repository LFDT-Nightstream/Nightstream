import W24FactoredRunLayout

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open W24Link (Coord Reply drive)
open ProtogaLattice.Exec
open DirectBytes (Widths Draws)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section
variable {Wire D α : Type}

theorem count_le {R : Type} [Fintype R] (read : Reader Wire) (g : Game α)
    (w : Wire) (i : ℕ) (moves : List (R × Wire)) :
    count (pathOf read g w i moves) ≤ moves.length := by
  induction g generalizing w i moves with
  | pure => exact Nat.zero_le _
  | recv M next ih => exact ih (read.message M w i) w (i+1) moves
  | draw C bad next ih =>
    cases moves with
    | nil => exact le_rfl
    | cons m rest => exact Nat.succ_le_succ (ih (sample R C m.1) m.2 0 rest)

namespace Argument
variable {raw : ByteArray} {widths : Widths} {tails : Tails}
    (a : Argument raw widths tails) (r : Early.ApplicationRows) (draws : Draws)

def game := Early.game (Early.publicGame r (List.ofFn draws.main) a.value)

theorem plays (ok : a.Checked r draws) :
    (a.game r draws).Runs (a.transcript r draws).path true := by
  have h := Early.Transcript.Data.runs _ ((a.checked_iff r draws).mp ok)
  rw [(a.expand draws).scalarPoint r draws] at h
  exact h

def Presented (p : W24Link.Path E (Message D)) :=
  Presents Page.read (p.wire 0) (Early.prefixMoves p) (a.transcript r draws).path (a.game r draws)

theorem drive_of_presented {p : W24Link.Path E (Message D)}
    (ok : a.Checked r draws) (present : a.Presented r draws p) :
    drive Page.read (p.rest.take 75) (settle Page.read (p.wire 0) (a.game r draws) 0) = some true := by
  rw [drive_path, show pathOf Page.read (a.game r draws) (p.wire 0) 0
    (Factored.inputs (p.rest.take 75)) = (a.transcript r draws).path from present]
  refine ⟨a.plays r draws ok, ?_⟩
  have size := count_le Page.read (a.game r draws) (p.wire 0) 0 (Early.prefixMoves p)
  rw [show pathOf _ _ _ _ _ = _ from present, Early.prefixMoves, List.length_map] at size
  refine le_antisymm size ?_
  rw [(layout Slot (a.transcript r draws)).length]
  exact List.length_take_le _ _

theorem presentation (ok : a.Checked r draws) (data : D) :
    ∃ p : W24Link.Path E (Message D), p.rest.length = 75 ∧ (p.wire 0).data = data ∧
      (p.wire 75).data = data ∧ Page.read.nonce (p.wire 75) < responseTries ∧
      a.Presented r draws p := by
  obtain ⟨first, moves, firstEq, _, length, held, present⟩ :=
    (layout Slot (a.transcript r draws)).present data (a.plays r draws ok)
  let p : W24Link.Path E (Message D) := ⟨first, moves, by rw [length]; decide⟩
  have h : 74 < moves.length := by omega
  have last : p.wire 75 = moves[74].2 := by
    change (moves[74]?.map Prod.snd).getD first = _
    rw [List.getElem?_eq_getElem h]
    rfl
  have final := held _ (List.getElem_mem h)
  refine ⟨p, length, firstEq, last.symm ▸ final.1, last.symm ▸ final.2, ?_⟩
  have taken : p.rest.take 75 = moves := by
    change moves.take 75 = moves
    rw [← length, List.take_length]
  unfold Presented Early.prefixMoves
  rw [taken]
  exact present

end Argument

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.plays
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.drive_of_presented
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.presentation

end
end ProtogaLattice.Akita.Fresh24.Factored
