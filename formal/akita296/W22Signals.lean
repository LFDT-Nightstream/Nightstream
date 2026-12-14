import Batteries.Tactic.OpenPrivate
import W22Descriptor

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.W22.Early

open Exec Exec.IVC.DirectFresh
open private RegisteredLanes.linConstant RegisteredLanes.constant from
  ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows
attribute [local instance] Circuit.fact_nonSquare_v1

variable (r : Registered)

abbrev Signals := ∀ i, Fin ((r.circuits.lane i).dk.cs.w + (r.circuits.lane i).dk.cs.w) →
  Fin Params.v1Modulus

def signals : Signals r := fun i => (r.header i).state

private def signalLink (signal : Signals r) : r.circuits.HeaderLink :=
  fun i _ _ j => signal i (Fin.natAdd (r.circuits.lane i).dk.cs.w j)

private def signalHeader (signal : Signals r) (i : Fin r.k) :
    DirectProfile.DirectHeader (r.circuits.lane i) (signalLink r signal i) where
  z0 := fun _ => 0
  zn := fun _ => 0
  state := signal i
  binds := rfl

noncomputable def ofSignals (signal : Signals r) : Descriptor where
  k := r.k
  groups := r.groups
  split := r.split
  wVars := r.profile.wVars
  batches := RegisteredLanes.batch r.circuits r.profile (link := signalLink r signal)
    (signalHeader r signal) r.split
  weights := r.weights
  rounds _ := rfl
  routes := r.split.routes
  batchDegree g := RegisteredLanes.degree r.circuits r.profile (link := signalLink r signal)
    (signalHeader r signal) r.split g (by rw [r.degree]; decide)
    (fun _ t ht => by rw [r.degree]; exact Nat.lt_succ_of_le (Joint.arity _ _ _ t ht))
  degree := r.degree
  size := r.size
  width := r.width

theorem ofSignals_signals : ofSignals r (signals r) = describe r := by
  delta ofSignals describe
  delta Joint.Registered.batches
  delta RegisteredLanes.batch
  delta RegisteredLanes.linConstant
  delta RegisteredLanes.constant
  delta signalHeader signals
  rfl

theorem shape_ofSignals (signal : Signals r) : Shape (ofSignals r signal) ↔ Shape (describe r) :=
  ⟨fun h => ⟨h.arity, h.widths, h.witness⟩, fun h => ⟨h.arity, h.widths, h.witness⟩⟩

end ProtogaLattice.Akita.W22.Early

#audit_axioms ProtogaLattice.Akita.W22.Early.ofSignals
#audit_axioms ProtogaLattice.Akita.W22.Early.ofSignals_signals
#audit_axioms ProtogaLattice.Akita.W22.Early.shape_ofSignals
