import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

/-- A one-step lane frame, its public endpoints, and the joint property of witnesses at those
endpoints. The size and width bounds give a per-draw error of at most `32 / |Fq²|`. -/
structure Registration where
  k : ℕ
  frame : LaneFrame k
  profile : DirectProfile frame.lane
  header : ∀ i, DirectProfile.DirectHeader (frame.lane i)
  start : ∀ i, (frame.lane i).types.State
  finish : ∀ i, (frame.lane i).types.State
  aligned : ∀ i, (header i).z0 = start i ∧ (header i).zn = finish i
  good : ((i : Fin k) → (frame.lane i).types.Witness) → Prop
  pieces : ∀ ws, (∀ i, evidenceValid (frame.lane i).scheme (start i) (finish i) (.inl (ws i))) →
    good ws
  groups : ℕ
  split : RegisteredLanes.Grouping k groups
  degree : ∀ g, split.d g = 8
  arity : ∀ i t, t ∈ (frame.lane i).dk.cs.terms → t.2.length ≤ 7
  size : ∀ g, split.n g + 8 + split.m g ≤ 32
  width : k + 5 + 2 ≤ 32
  packed : RegisteredLanes.Packed frame.toRegistered profile
  support : RegisteredLanes.Supports frame.toRegistered profile split

namespace Registration

variable (r : Registration)

noncomputable abbrev batches :=
  RegisteredLanes.batch r.frame.toRegistered r.profile r.header r.split

noncomputable abbrev weights :=
  RegisteredLanes.weights r.frame.toRegistered r.profile r.split

theorem batchDegree (g : Fin r.groups) : (r.batches g).Degree :=
  RegisteredLanes.degree _ _ _ _ g (by rw [r.degree]; decide)
    (fun _ t ht => by rw [r.degree]; exact Nat.lt_succ_of_le (r.arity _ t ht))

def ofJoint (j : Joint.Registered 32) : Registration where
  k := j.k
  frame := Joint.frame j.batch j.fits
  profile := j.profile
  header := j.header
  start := fun _ => 0
  finish := fun i => (j.batch.jobs i).finish
  aligned := j.aligned
  good := Joint.Good j.batch j.fits
  pieces := Joint.pieces j.batch j.fits j.one
  groups := j.groups
  split := j.split
  degree := j.degree
  arity := Joint.arity j.batch j.fits
  size := j.size
  width := j.width
  packed := RegisteredLanes.packed_of_bounds _ _ j.packed
  support := j.support

end Registration
end ProtogaLattice.Akita.Fresh24
