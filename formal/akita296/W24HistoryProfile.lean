import W24HistoryMemory
import W24ProfileFixture

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 180000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
  (WholeRunClaims small512 batch weights)
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (SmallProfile)
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

structure Template where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  fits : ∀ c, Circuit.CompactLane.Fits (ℓz := cols c) (run c).block (run c).spans
  layout : SmallProfile (geometry seed cols run)
  width : layout.profile.wVars = 24
  chunk : layout.profile.chunkVars = 15
  offsets : layout.profile.chunkOffset = ![0, 108, 216]
  columns : layout.profile.directCols = ![3508900, 3508900, 1716566]
  blockSteps : ∀ c, (run c).n = ![1, 1, 8] c

def Template.ofFixture (C : WholeRunClaims) (shape : Profile.Fixture.RegisteredShape C) :
    Template where
  seed := C.seed
  cols := C.cols
  run := C.run
  fits := Profile.compact_fits C
  layout := Profile.profile C (Profile.Fixture.size shape)
  width := rfl
  chunk := rfl
  offsets := rfl
  columns := Profile.Fixture.direct_columns shape
  blockSteps c := (shape c).steps.trans (by fin_cases c <;> rfl)

abbrev Template.frame (t : Template) := geometry t.seed t.cols t.run
abbrev Template.Input (t : Template) := (c : Fin 3) → Fin (t.frame.lane c).dk.cs.w → F

def Template.Caps (t : Template) : Prop :=
  ∀ c, (t.run c).plan.n = (t.run c).n ∧ (t.run c).plan.sMax = ![19, 19, 8] c

structure Wire (t : Template) (n : ℕ) where
  initial : Fin 3 → List F
  claim : Fin 3 → IVC.PieceWire.Claim fieldModulus
  steps : ∀ c, (claim c).steps.toNat = n
  checked : ∀ c, IVC.PieceWire.ClaimChecks Run.wireDigest ((t.run c).wireStart t.seed (initial c)) (claim c)
  z : Fin (n + 1) → Fin 3 → Digest
  start : ∀ c, z 0 c = (claim c).z0
  final : ∀ c, z (Fin.last n) c = (claim c).zn

namespace Wire

variable {t : Template} {n : ℕ}

def ofMiddle (initial : Fin 3 → List F) (claim : Fin 3 → IVC.PieceWire.Claim fieldModulus)
    (steps : ∀ c, (claim c).steps.toNat = n + 1)
    (checked : ∀ c, IVC.PieceWire.ClaimChecks Run.wireDigest
      ((t.run c).wireStart t.seed (initial c)) (claim c))
    (middle : Fin n → Fin 3 → Digest) : Wire t (n + 1) where
  initial := initial
  claim := claim
  steps := steps
  checked := checked
  z := Fin.cons (fun c => (claim c).z0) (Fin.snoc middle (fun c => (claim c).zn))
  start _ := rfl
  final c := by
    rw [show Fin.last (n + 1) = (Fin.last n).succ by rfl, Fin.cons_succ, Fin.snoc_last]

theorem interior (initial : Fin 3 → List F) (claim : Fin 3 → IVC.PieceWire.Claim fieldModulus)
    (steps : ∀ c, (claim c).steps.toNat = n + 1)
    (checked : ∀ c, IVC.PieceWire.ClaimChecks Run.wireDigest
      ((t.run c).wireStart t.seed (initial c)) (claim c))
    (middle : Fin n → Fin 3 → Digest) (i : Fin n) :
    (ofMiddle (t := t) initial claim steps checked middle).z i.castSucc.succ = middle i := by
  dsimp only [ofMiddle]
  rw [Fin.cons_succ, Fin.snoc_castSucc]

variable (x : Wire t n) (input : Fin n → t.Input)

def register : Registered n where
  seed := t.seed
  cols := t.cols
  run := t.run
  checked c := (t.run c).ofWire t.seed (x.initial c) (x.claim c) (x.checked c) (x.steps c)
  z := x.z
  start := x.start
  final := x.final
  fits := t.fits
  profile := t.layout.profile
  width := t.width
  packed := t.layout.packed
  support := t.layout.support
  hasUncovered := t.layout.hasUncovered
  arity := t.layout.arity
  input := input

theorem boundaries (c : Fin 3) :
    (x.register input).z 0 c = (x.claim c).z0 ∧
    (x.register input).z (Fin.last n) c = (x.claim c).zn ∧ (x.register input).z = x.z :=
  ⟨x.start c, x.final c, rfl⟩

theorem header (i : Fin n) (c : Fin 3) :
    let h := (Slice.rows (x.register input, i)).header c
    h.z0 = x.z i.castSucc c ∧ h.zn = x.z i.succ c ∧
    ∀ j, h.state (Fin.castAdd _ j) = input i c j :=
  ⟨rfl, rfl, (Slice.originalHeader (x.register input, i) c).2.2.1⟩

theorem segments (caps : t.Caps) (c : Fin 3) :
    (x.claim c).segments.toNat = n ∧ 1 ≤ n ∧ n ≤ ![19, 19, 8] c := by
  obtain ⟨_, _, _, _, _, lower, upper, count, _⟩ := x.checked c
  change (x.claim c).steps.toNat * (t.run c).n =
    (x.claim c).segments.toNat * (t.run c).plan.n at count
  change (x.claim c).segments.toNat ≤ (t.run c).plan.sMax at upper
  rw [x.steps c, (caps c).1] at count
  rw [(caps c).2] at upper
  have eq := Nat.eq_of_mul_eq_mul_right (t.run c).slot count
  exact ⟨eq.symm, eq.symm ▸ lower, eq.symm ▸ upper⟩

include x in
theorem admissible (caps : t.Caps) : 1 ≤ n ∧ n ≤ 8 := (x.segments caps 2).2

theorem recorded (c : Fin 3) :
    let r := x.register input
    let m := r.checked c
    (x.claim c).steps.toNat = n ∧ m.start = (x.claim c).z0 ∧ m.final = (x.claim c).zn ∧
    List.ofFn m.claim.initial = x.initial c ∧ List.ofFn m.claim.final = (x.claim c).finalState ∧
    (r.data c).startWords = ((t.run c).wireStart t.seed (x.initial c)).initialCarry ∧
    m.claim.finalWords = (x.claim c).finalWords ∧ m.claim.segments = (x.claim c).segments.toNat :=
  ⟨x.steps c, rfl, rfl, Run.readState (w := (t.run c).app.width) (x.checked c).1,
    Run.readState (w := (t.run c).app.width) (x.checked c).2.1, rfl, rfl, rfl⟩

theorem direct_columns : (x.register input).profile.directCols = ![3508900, 3508900, 1716566] := t.columns

theorem nonempty (c : Fin 3) : 0 < (x.register input).profile.directCols c := by
  rw [x.direct_columns input]
  fin_cases c <;> decide

theorem dimensions (i : Fin n) :
    let r := x.register input
    let b := (Slice.rows (r, i)).batches
    ((b 0).members, (b 0).n, (b 0).d) = (2, 22, 8) ∧
    ((b 1).members, (b 1).n, (b 1).d) = (1, 21, 8) ∧
    r.profile.wVars = 24 ∧ r.profile.chunkVars = 15 ∧
    r.profile.chunkOffset = ![0, 108, 216] :=
  ⟨rfl, rfl, t.width, t.chunk, t.offsets⟩

theorem cleared_iff (i : Fin n) (w : Table) :
    Slice.ClearedRows (x.register input, i) w ↔
      Cleared (batch t.frame t.layout.profile (Slice.hdr (x.register input, i)) small512)
        (weights t.frame t.layout.profile small512)
        (fun j => algebraMap (ZMod fieldModulus) (Fq2 fieldModulus 2) (w j)) 24 := by
  rw [← t.width]
  dsimp only [Slice.ClearedRows, Early.CheckedRows, Early.ApplicationRows.batches, Slice.rows,
    register, Slice.geom, Template.frame]
  exact Iff.rfl

end Wire

variable (C : WholeRunClaims) (shape : Profile.Fixture.RegisteredShape C) {n : ℕ}

def registerFixture (x : Wire (Template.ofFixture C shape) n)
    (input : Fin n → IVC.CompactLane.Direct.ThreeRun.Input C) : Registered n :=
  x.register input

theorem fixture_layout (x : Wire (Template.ofFixture C shape) n)
    (input : Fin n → IVC.CompactLane.Direct.ThreeRun.Input C) :
    let r := registerFixture C shape x input
    r.seed = C.seed ∧ r.cols = C.cols ∧ r.run = C.run ∧ r.profile = Profile.direct C ∧
    r.z = x.z ∧ r.input = input :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem fixture_caps :
    (Template.ofFixture C shape).Caps ↔
      ∀ c, (C.run c).plan.n = (C.run c).n ∧ (C.run c).plan.sMax = ![19, 19, 8] c := Iff.rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.interior
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.boundaries
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.header
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.segments
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.admissible
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.recorded
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.direct_columns
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.nonempty
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.dimensions
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Wire.cleared_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.fixture_layout
#audit_axioms ProtogaLattice.Akita.Fresh24.History.fixture_caps
end
end ProtogaLattice.Akita.Fresh24.History
