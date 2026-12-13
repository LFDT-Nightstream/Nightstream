import W24PieceHistory
import W24Execution
import NightstreamFPrime.Spec.Compression.Akita.Commitment

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
  (RowFrame HeaderLink Supports small512 rowBinding packed_of_bounds)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.IVC.HeterogeneousCreate
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "Q" => fieldModulus

noncomputable section

def geometry (seed : List UInt8) (cols : Fin 3 → ℕ) (run : ∀ c, Run (cols c)) : RowFrame :=
  ⟨cols, fun c =>
    let R := run c
    Circuit.CompactLane.assembled (Circuit.CompactLane.base R.colFits seed R.block R.spans) R.colFits⟩

section
attribute [local irreducible] geometry
structure Registered (n : ℕ) where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  checked : ∀ c, (run c).Checked n
  z : Fin (n + 1) → Fin 3 → Digest
  start : ∀ c, z 0 c = (checked c).start
  final : ∀ c, z (Fin.last n) c = (checked c).final
  fits : ∀ c, Circuit.CompactLane.Fits (ℓz := cols c) (run c).block (run c).spans
  profile : DirectProfile (ThreeRunCreate.lanes (geometry seed cols run))
  width : profile.wVars = 24
  packed : ∀ c, profile.chunkOffset c * 2 ^ profile.chunkVars + profile.directCols c ≤ 2 ^ profile.wVars
  support : Supports (geometry seed cols run) profile small512
  hasUncovered : ∀ c, ∃ col, profile.isLane c col = true
  arity : ∀ c t, t ∈ ((geometry seed cols run).lane c).dk.cs.terms → t.2.length ≤ 7
  input : Fin n → (c : Fin 3) → Fin ((geometry seed cols run).lane c).dk.cs.w → Fin Q
end

abbrev Slice (n : ℕ) := Registered n × Fin n

namespace Slice

variable {n : ℕ} (r : Slice n)

abbrev geom := geometry r.1.seed r.1.cols r.1.run
abbrev lane := ThreeRunCreate.lanes r.geom
abbrev starts := r.1.z r.2.castSucc
abbrev ends := r.1.z r.2.succ
abbrev input := r.1.input r.2

abbrev link : HeaderLink r.geom := fun c z0 zn =>
  compactStateHash (r.lane c) ⟨(r.lane c).ppElems, 1, z0, zn, Exec.CompactLane.project laneInitAcc⟩

def hdr (c : Fin 3) : DirectProfile.DirectHeader (r.lane c) (r.link c) where
  z0 := r.starts c
  zn := r.ends c
  state := directPublicState (L := r.lane) c (r.input c) (r.starts c) (r.ends c)
  binds := funext fun j => Fin.addCases_right j

abbrev read (c : Fin 3) :=
  let R := r.1.run c
  Circuit.CompactLane.layout (Circuit.CompactLane.base R.colFits r.1.seed R.block R.spans) R.colFits

def rows : Early.ApplicationRows where
  frame := r.geom
  profile := r.1.profile
  link := r.link
  header := r.hdr
  width := r.1.width
  arity := r.1.arity

def ClearedRows (w : Table) : Prop := Early.CheckedRows r.rows w

instance : Starstream.Registration (Slice n) where
  rows := rows
  cleared := ClearedRows
  certified _ _ h := h

def witness (w : Table) (c : Fin 3) := r.1.profile.directW w c (r.hdr c).state

def evidence (w : Table) (c : Fin 3) : OneStepEvidence (compactTypes (r.lane c)) :=
  oneStepEvidence (compactScheme (r.lane c)) (relations (r.lane c) (r.read c) (fun _ => 0)
    ((r.lane c).b - 1) 0) (r.starts c) (r.ends c)
    (compactScheme (r.lane c)).default (r.witness w c)

theorem originalHeader (c : Fin 3) :
    (r.hdr c).z0 = r.starts c ∧ (r.hdr c).zn = r.ends c ∧
    (∀ j, (r.hdr c).state (Fin.castAdd _ j) = r.input c j) ∧
    (∀ j, (r.hdr c).state (Fin.natAdd _ j) = r.link c (r.starts c) (r.ends c) j) :=
  ⟨rfl, rfl, fun j => by dsimp only [hdr, directPublicState]; erw [Fin.addCases_left],
    fun j => congrFun (r.hdr c).binds j⟩

theorem sound (c : Fin 3) : FPrimeSound (r.lane c) (r.read c) :=
  Circuit.CompactLane.sound _ _ _ _ (r.1.fits c)

theorem fresh (w : Table) (cleared : r.ClearedRows w) (c : Fin 3) :
    IVC.Lane.FreshOK (ℓ₀ := 6) (r.lane c)
      ((r.lane c).key *ᵥ r.witness w c, (r.hdr c).state) (r.witness w c) := by
  have hr := rowBinding r.geom r.1.profile r.hdr small512
    (packed_of_bounds _ _ r.1.packed) r.1.support
  dsimp only [ClearedRows, Early.CheckedRows, Early.ApplicationRows.batches, rows] at cleared
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact r.1.profile.freshOfAssignment w c _ cs ternary

theorem validEvidence (w : Table) (cleared : r.ClearedRows w) (c : Fin 3) :
    evidenceValid (compactScheme (r.lane c)) (r.starts c) (r.ends c)
      (r.evidence w c) := by
  have hr := rowBinding r.geom r.1.profile r.hdr small512
    (packed_of_bounds _ _ r.1.packed) r.1.support
  dsimp only [ClearedRows, Early.CheckedRows, Early.ApplicationRows.batches, rows] at cleared
  obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ w cleared c
  exact directFresh_valid r.1.profile c (r.read c) (r.sound c) w (r.input c) _ _ cs ternary

abbrev Witness (c : Fin 3) := Fin (4 + (r.1.run c).block.k) → F
abbrev Input (c : Fin 3) := Protocols.IVC.HashInput (compactTypes (r.lane c))
abbrev Report := (c : Fin 3) → Option (r.Input c × r.Input c)

def observe (w : Table) : r.Report := fun c => (r.evidence w c).getRight?

def LaneWin (pkt : r.Report) : Prop :=
  ∃ c x y, pkt c = some (x, y) ∧ x ≠ y ∧
    (compactScheme (r.lane c)).hash x = (compactScheme (r.lane c)).hash y

def Runs (w : Table) : Prop :=
  ∀ c, ∃ a : r.Witness c, r.evidence w c = .inl a ∧
    (r.1.run c).block.valid (r.starts c) a ∧ (r.1.run c).block.step (r.starts c) a = r.ends c

theorem account (w : Table) (cleared : r.ClearedRows w) :
    r.Runs w ∨ r.LaneWin (r.observe w) := by
  by_cases h : r.LaneWin (r.observe w)
  · exact .inr h
  refine .inl fun c => ?_
  have ok := r.validEvidence w cleared c
  rcases eq : r.evidence w c with a | ⟨x, y⟩ <;> rw [eq] at ok
  · exact ⟨a, rfl, ok⟩
  · exact (h ⟨c, x, y, congrArg Sum.getRight? eq, ok⟩).elim

instance : Starstream.Execution (Slice n) where
  runs := Runs
  Report := Report
  observe := observe
  hit := LaneWin
  account := account

end Slice
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Slice.originalHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Slice.sound
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Slice.fresh
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Slice.validEvidence
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Slice.account
end
end ProtogaLattice.Akita.Fresh24.History
