import W24PrefixLawPath

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

def scalarAt (d : DirectBytes.Draws) (k : Fin 75) : K :=
  if k.val = 1 then d.gamma 0
  else if k.val = 2 then d.beta 0
  else if h : k.val < 25 then d.fresh 0 ⟨k.val - 3, by change _ < 22; omega⟩
  else if k.val = 26 then d.gamma 1
  else if k.val = 27 then d.beta 1
  else if h : k.val < 49 then d.fresh 1 ⟨k.val - 28, by change _ < 21; omega⟩
  else if k.val = 49 then d.omega
  else if k.val = 50 then d.mu
  else d.main ⟨k.val - 51, by omega⟩

def expected (d : DirectBytes.Draws) (k : Fin 75) : Words k :=
  if h : k.val = 0 then fun j => coords (d.alpha 0 (Fin.cast (by simp [width, h]) j))
  else if h : k.val = 25 then fun j => coords (d.alpha 1 (Fin.cast (by simp [width, h]) j))
  else fun _ => coords (scalarAt d k)

def expectedMove (d : DirectBytes.Draws) (k : Fin 75) : Move :=
  if k.val = 0 then .draw (d.alpha 0)
  else if k.val = 25 then .draw (d.alpha 1)
  else .draw (scalarAt d k)

def drawList : List Move → List Move
  | [] => []
  | .recv _ :: tail => drawList tail
  | .draw x :: tail => .draw x :: drawList tail

private theorem drawList_append (a b : List Move) :
    drawList (a ++ b) = drawList a ++ drawList b := by
  induction a with
  | nil => rfl
  | cons m path ih => cases m <;> simp only [List.cons_append, drawList, ih]

private theorem drawList_rounds {n : ℕ} (rows : List (Round K n)) :
    drawList (roundPath rows) = rows.map (fun row => Move.draw row.2) := by
  induction rows with
  | nil => rfl
  | cons x xs ih =>
    change Move.draw x.2 :: drawList (roundPath xs) = _
    rw [ih]
    rfl

theorem drawList_transcript {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}
    (a : Factored.Argument raw widths tails) (r : Early.ApplicationRows) (d : DirectBytes.Draws) :
    drawList (a.transcript r d).path = List.ofFn (expectedMove d) := by
  conv_lhs =>
    simp only [Early.Transcript.Data.path, List.ofFn_succ, List.ofFn_zero, List.flatten_cons,
      List.flatten_nil, List.append_nil, drawList_append, BatchTrace.path, drawList, drawList_rounds]
  rfl

def ReadMove (reply : R) : Move → Prop
  | .recv _ => False
  | @Move.draw C x => ∀ [Fintype C] [Nonempty C], sample (Coord → CodeSlot K) C (view reply) = x

private theorem vectorMove {n : ℕ} (reply : R) (x : Fin n → K)
    (eq : vector n reply = x) : ReadMove reply (.draw x) := by
  let std : Fintype (Fin n → K) := inferInstance
  intro f _
  obtain rfl : f = std := Subsingleton.elim _ _
  exact eq

theorem readMove_expected (d : DirectBytes.Draws) (k : Fin 75) (reply : R)
    (seen : read k reply = expected d k) : ReadMove reply (expectedMove d k) := by
  by_cases first : k.val = 0
  · obtain rfl : k = 0 := Fin.ext first
    apply vectorMove
    exact funext fun i => coords.injective (congrFun seen i)
  by_cases second : k.val = 25
  · obtain rfl : k = 25 := Fin.ext second
    apply vectorMove
    exact funext fun i => coords.injective (congrFun seen i)
  have one : width k = 1 := by simp [width, first, second]
  simp only [read, one, ite_true, expected, first, second, dite_false] at seen
  rw [expectedMove, ite_eq_right first, ite_eq_right second]
  let std : Fintype K := inferInstance
  intro f _
  obtain rfl : f = std := Subsingleton.elim _ _
  exact coords.injective (congrFun seen ⟨0, by omega⟩)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.drawList_transcript
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.readMove_expected

end
end ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw
