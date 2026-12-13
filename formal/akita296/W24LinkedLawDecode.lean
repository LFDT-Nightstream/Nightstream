import W24LinkedLaw
import W24LinkedBytes

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Link (Coord)
open W24Link.PrefixLaw (K R scalar vector coords)
open NightstreamFPrime.Spec.Compression.Game (Move)
open W24Link.PrefixLaw (drawList ReadMove types)
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

def gammaBeta (d : Draws) : Fin 2 → K := ![d.gamma 0, d.beta 0]

def scalarAt (d : Draws) (k : Fin 75) : K :=
  if h : k.val < 25 then d.fresh 0 ⟨k.val - 2, by change _ < 23; omega⟩
  else if k.val = 26 then d.gamma 1
  else if k.val = 27 then d.beta 1
  else if h : k.val < 49 then d.fresh 1 ⟨k.val - 28, by change _ < 21; omega⟩
  else if k.val = 49 then d.omega
  else if k.val = 50 then d.mu
  else d.main ⟨k.val - 51, by omega⟩

def expected (d : Draws) (k : Fin 75) : Words k :=
  if h : k.val = 0 then fun j => coords (d.alpha 0 (Fin.cast (by simp [width, h]) j))
  else if h : k.val = 1 then fun j => coords (gammaBeta d (Fin.cast (by simp [width, h]) j))
  else if h : k.val = 25 then fun j => coords (d.alpha 1 (Fin.cast (by simp [width, h]) j))
  else fun _ => coords (scalarAt d k)

def expectedMove (d : Draws) (k : Fin 75) : Move :=
  if k.val = 0 then .draw (d.alpha 0)
  else if k.val = 1 then .draw (gammaBeta d)
  else if k.val = 25 then .draw (d.alpha 1)
  else .draw (scalarAt d k)

def scalarWord (y : Y) (k : Fin 75) : K :=
  coords.symm (y k ⟨0, by unfold width; split_ifs <;> decide⟩)

def decode (y : Y) : Draws where
  alpha
    | 0 => fun i => coords.symm (y 0 i)
    | 1 => fun i => coords.symm (y 25 i)
  gamma := ![coords.symm (y 1 ⟨0, by decide⟩), scalarWord y 26]
  beta := ![coords.symm (y 1 ⟨1, by decide⟩), scalarWord y 27]
  fresh
    | 0 => fun i => scalarWord y ⟨2 + i.val, by have hi : i.val < 23 := i.isLt; omega⟩
    | 1 => fun i => scalarWord y ⟨28 + i.val, by have hi : i.val < 21 := i.isLt; omega⟩
  omega := scalarWord y 49
  mu := scalarWord y 50
  main i := scalarWord y ⟨51 + i.val, by omega⟩

private theorem draw_ext (x y : Draws) (a : x.alpha = y.alpha)
    (g : x.gamma = y.gamma) (b : x.beta = y.beta) (f : x.fresh = y.fresh)
    (o : x.omega = y.omega) (m : x.mu = y.mu) (s : x.main = y.main) : x = y := by
  cases x
  cases y
  congr

theorem decode_expected (d : Draws) : decode (expected d) = d := by
  apply draw_ext
  · funext g i
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g
    · change (_ : Fin 23 → K) = _
      funext i
      fin_cases i <;> exact coords.symm_apply_apply _
    · change (_ : Fin 21 → K) = _
      funext i
      fin_cases i <;> exact coords.symm_apply_apply _
  · exact coords.symm_apply_apply _
  · exact coords.symm_apply_apply _
  · funext i
    fin_cases i <;> exact coords.symm_apply_apply _

private theorem scalar_eq (y : Y) (k : Fin 75) (h : width k = 1)
    (eq : scalarAt (decode y) k = scalarWord y k) : expected (decode y) k = y k := by
  funext i
  unfold width at h
  unfold expected
  split_ifs at * <;> try contradiction
  rw [eq, scalarWord, Equiv.apply_symm_apply]
  apply congrArg (y k)
  apply Fin.ext
  have hi := i.isLt
  unfold width at hi
  change 0 = i.val
  split_ifs at hi
  omega

set_option maxHeartbeats 2000000 in
theorem expected_decode (y : Y) : expected (decode y) = y := by
  funext k
  fin_cases k <;> try first | exact scalar_eq y _ rfl rfl | exact funext fun i => coords.apply_symm_apply _
  change (_ : Fin 2 → _) = _
  funext i
  fin_cases i <;> exact coords.apply_symm_apply _

private theorem vectorMove {n : ℕ} (reply : R) (x : Fin n → K)
    (eq : vector n reply = x) : ReadMove reply (.draw x) := by
  let std : Fintype (Fin n → K) := inferInstance
  intro f _
  obtain rfl : f = std := Subsingleton.elim _ _
  exact eq

theorem readMove_expected (d : Draws) (k : Fin 75) (reply : R)
    (seen : read k reply = expected d k) : ReadMove reply (expectedMove d k) := by
  by_cases first : k.val = 0
  · obtain rfl : k = 0 := Fin.ext first
    apply vectorMove
    exact funext fun i => coords.injective (congrFun seen i)
  by_cases pair : k.val = 1
  · obtain rfl : k = 1 := Fin.ext pair
    apply vectorMove
    exact funext fun i => coords.injective (congrFun seen i)
  by_cases second : k.val = 25
  · obtain rfl : k = 25 := Fin.ext second
    apply vectorMove
    exact funext fun i => coords.injective (congrFun seen i)
  have one : width k = 1 := by simp [width, first, pair, second]
  simp only [read, one, ite_true, expected, first, pair, second, dite_false] at seen
  rw [expectedMove, ite_eq_right first, ite_eq_right pair, ite_eq_right second]
  let std : Fintype K := inferInstance
  intro f _
  obtain rfl : f = std := Subsingleton.elim _ _
  exact coords.injective (congrFun seen ⟨0, by omega⟩)


#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.decode_expected
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.expected_decode
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.readMove_expected

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law
