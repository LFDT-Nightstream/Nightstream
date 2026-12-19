import W24PieceHistory
import NightstreamFPrime.Spec.Compression.Akita.Commitment

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
  (RowFrameN HeaderLink Supports linked512 batch weights rowBinding packed_of_bounds degree)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.IVC.HeterogeneousCreate
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

noncomputable section

def rows (C : Create) : RowFrameN 5 := ⟨Create.columns, lanes C⟩

section
attribute [local irreducible] lanes rows Create.runFor
structure Registered where
  C : Create
  m : C.Checked
  fits : ∀ c, Circuit.CompactLane.Fits (ℓz := Create.columns c)
    (C.runFor c).block (C.runFor c).spans
  profile : DirectProfile (ThreeRunCreate.lanes (rows C))
  width : profile.wVars = 24
  packed : ∀ c, profile.chunkOffset c * 2 ^ profile.chunkVars + profile.directCols c ≤ 2 ^ profile.wVars
  support : Supports (rows C) profile linked512
  hasUncovered : ∀ c, ∃ col, profile.isLane c col = true
  arity : ∀ c t, t ∈ (lanes C c).dk.cs.terms → t.2.length ≤ 7
  input : (c : Fin 5) → Fin (lanes C c).dk.cs.w → Fin Q

end

namespace Registered

variable (r : Registered)

abbrev geom := rows r.C
abbrev lane := ThreeRunCreate.lanes r.geom

abbrev link : HeaderLink r.geom := fun c z0 zn =>
  compactStateHash (r.lane c) ⟨(r.lane c).ppElems, 1, z0, zn, Exec.CompactLane.project laneInitAcc⟩

def hdr (c : Fin 5) : DirectProfile.DirectHeader (r.lane c) (r.link c) where
  z0 := starts r.C r.m c
  zn := ends r.C r.m c
  state := directPublicState (L := r.lane) c (r.input c) (starts r.C r.m c) (ends r.C r.m c)
  binds := funext fun j => Fin.addCases_right j

abbrev read (c : Fin 5) :=
  let R := r.C.runFor c
  Circuit.CompactLane.layout (Circuit.CompactLane.base R.colFits r.C.seed R.block R.spans) R.colFits

abbrev batches := batch r.geom r.profile r.hdr linked512

def ClearedRows (w : Table) : Prop :=
  Cleared r.batches (weights r.geom r.profile linked512)
    (fun i => algebraMap (ZMod Q) E (w i)) r.profile.wVars

def witness (w : Table) (c : Fin 5) := r.profile.directW w c (r.hdr c).state

def evidence (w : Table) (c : Fin 5) : OneStepEvidence (compactTypes (lanes r.C c)) :=
  oneStepEvidence (compactScheme (r.lane c)) (relations (r.lane c) (r.read c) (fun _ => 0)
    ((r.lane c).b - 1) 0) (starts r.C r.m c) (ends r.C r.m c)
    (compactScheme (r.lane c)).default (r.witness w c)

theorem originalHeader (c : Fin 5) :
    (r.hdr c).z0 = starts r.C r.m c ∧ (r.hdr c).zn = ends r.C r.m c ∧
    (∀ j, (r.hdr c).state (Fin.castAdd _ j) = r.input c j) ∧
    (∀ j, (r.hdr c).state (Fin.natAdd _ j) = r.link c (starts r.C r.m c) (ends r.C r.m c) j) :=
  ⟨rfl, rfl, fun j => by dsimp only [hdr, directPublicState]; erw [Fin.addCases_left],
    fun j => congrFun (r.hdr c).binds j⟩

theorem degrees (g : Fin 2) : (r.batches g).Degree :=
  degree r.geom r.profile r.hdr linked512 g (by change 5 ≤ 8; decide)
    (fun _ t ht => Nat.lt_succ_of_le (r.arity _ t ht))

theorem sound (c : Fin 5) : FPrimeSound (r.lane c) (r.read c) :=
  Circuit.CompactLane.sound _ _ _ _ (r.fits c)

theorem fresh (w : Table) (cleared : r.ClearedRows w) (c : Fin 5) :
    IVC.Lane.FreshOK (ℓ₀ := 6) (r.lane c)
      ((r.lane c).key *ᵥ r.witness w c, (r.hdr c).state) (r.witness w c) := by
  have hr := rowBinding r.geom r.profile r.hdr linked512
    (packed_of_bounds _ _ r.packed) r.support
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact r.profile.freshOfAssignment w c _ cs ternary

theorem validEvidence (w : Table) (cleared : r.ClearedRows w) (c : Fin 5) :
    evidenceValid (compactScheme (lanes r.C c)) (starts r.C r.m c) (ends r.C r.m c)
      (r.evidence w c) := by
  have hr := rowBinding r.geom r.profile r.hdr linked512
    (packed_of_bounds _ _ r.packed) r.support
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact directFresh_valid r.profile c (r.read c) (r.sound c) w (r.input c) _ _ cs ternary

theorem history_or_hit (w : Table) (cleared : r.ClearedRows w) :
    History r.C r.m (r.evidence w) ∨ Hit r.C r.m (r.evidence w) :=
  V2.history_or_hit r.C r.m (r.evidence w) (r.validEvidence w cleared)

end Registered

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.originalHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.degrees
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.sound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.fresh
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.validEvidence
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Registered.history_or_hit

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2
