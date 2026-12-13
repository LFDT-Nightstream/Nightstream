import W24LinkedLawMatch
import W24LinkedGamePath

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec
open NightstreamFPrime.Spec.Compression.Game (Move)
open W24Link.PrefixLaw (K types drawList)

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open NightstreamFPrime.Spec.Compression (Game)
open Early.Transcript

private theorem types_append (x y : List Move) : types (x ++ y) = types x ++ types y := by
  induction x with
  | nil => rfl
  | cons m rest ih => cases m <;> simp only [List.cons_append, types, ih]

private theorem types_rounds {d : ℕ} (x : List (Round K d)) :
    types (roundPath x) = List.replicate x.length K := by
  induction x with
  | nil => rfl
  | cons x xs ih =>
    change K :: types (roundPath xs) = _
    rw [ih, List.length_cons, List.replicate_succ]

theorem schedule {r : Registered} (t : Data r) : types t.path = List.ofFn challenge := by
  conv_lhs =>
    simp only [Data.path, List.ofFn_succ, List.ofFn_zero, List.flatten_cons, List.flatten_nil,
      List.append_nil, types_append, batchPath, BatchTrace.path, types, types_rounds,
      t.mainLength, r.width, BatchTrace.length, show ((0 : Fin 2) == 0) = true from rfl,
      show ((0 : Fin 1).succ == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
  rfl

variable {Wire α : Type} {raw : ByteArray} {ws : Fin 5 → ℕ}

theorem presents_iff {r : Registered} (t : Data r)
    (reader : Reader Wire) (g : Game α) {p q : W24Link.Path K Wire} (h : Same p q) :
    Presents reader (p.wire 0) (Early.prefixMoves p) t.path g ↔
      Presents reader (q.wire 0) (Early.prefixMoves q) t.path g :=
  presents_iff_of_schedule (schedule t) reader g h

theorem presented_iff (a : Argument raw ws) (r : Registered) (d : Draws)
    {D : Type} {p q : W24Link.Path K (Factored.Message D)} (h : Same p q) :
    a.Presented r d p ↔ a.Presented r d q :=
  presents_iff (a.transcript r d) Page.read (a.game r d) h

theorem drawList_transcript (a : Argument raw ws) (r : Registered) (d : Draws) :
    drawList (a.transcript r d).path = List.ofFn (expectedMove d) := by
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.presents_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.presented_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.drawList_transcript

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law
