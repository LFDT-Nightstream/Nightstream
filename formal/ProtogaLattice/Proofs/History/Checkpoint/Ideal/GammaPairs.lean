import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaLanding
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaReading

/-! # A final ring fork on each side of a distinct gamma return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] retained result certificate candidate joinForks
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ)

open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
local notation "keep" => retained a seed A slack m
local notation "dest" => landing a seed A n
variable (p : World) (t : Retry.Tape E n) (b : Bits slack m)

def together {α : Type} (x y : Option α) := x.bind fun u => y.map (u,·)

noncomputable def paired : Option (Fork a seed A × Fork a seed A) :=
  (dest p t).bind fun q => together (keep (p,b)) (keep (q,b))

theorem landing_rows (q : World) (hit : dest p t = some q) :
    ∃ r s, result A (environment a seed p) = some r ∧ result A (environment a seed q) = some s ∧
      ¬escape a seed A p ∧ ¬escape a seed A q ∧
      visitKey a seed A p (rawInput a seed r.1 p) = visitKey a seed A q (rawInput a seed s.1 q) ∧
      let c := ch a seed (leafOracle a seed p) r.1
      let d := ch a seed (leafOracle a seed q) s.1
      d.α = c.α ∧ d.βlo = c.βlo ∧ c.γ ≠ d.γ := by
  obtain ⟨k,g,sel,h,rfl⟩ := landing_some a seed A n p t q hit
  obtain ⟨r,one,clean,s,two,other,_,_,same,draws,_⟩ := returned a seed A n p t g h
  have eq := (select_iff a seed A p _).mpr ⟨r,one,clean,rfl⟩
  cases Option.some.inj (eq.symm.trans sel)
  exact ⟨r,s,one,two,clean,other,same.symm,draws.1,draws.2.1,
    fun h => draws.2.2.2 (h.trans draws.2.2.1)⟩

variable (u v : Fork a seed A)

theorem paired_rows (hit : paired a seed A slack m n p t b = some (u,v)) :
    ∃ q, dest p t = some q ∧ keep (p,b) = some u ∧ keep (q,b) = some v ∧
      Compatible u v ∧
      let c := ch a seed (leafOracle a seed p) u.val.first.1
      let d := ch a seed (leafOracle a seed q) v.val.first.1
      d.α = c.α ∧ d.βlo = c.βlo ∧ c.γ ≠ d.γ := by
  obtain ⟨q,land,both⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨x,left,right⟩ := Option.bind_eq_some_iff.mp both
  obtain ⟨y,out,eq⟩ := Option.map_eq_some_iff.mp right
  cases eq
  obtain ⟨r,s,one,two,_,_,same,draws⟩ := landing_rows a seed A n p t q land
  have first := (retained_origin a seed A slack m (p,b) u left).2.1
  have second := (retained_origin a seed A slack m (q,b) v out).2.1
  cases Option.some.inj (first.symm.trans one)
  cases Option.some.inj (second.symm.trans two)
  refine ⟨q,land,left,out,route_match a seed A slack m (p,b) u (q,b) v left out ?_,draws⟩
  simp only [route,left,out,Option.map_some,Option.some.injEq]
  exact same

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
