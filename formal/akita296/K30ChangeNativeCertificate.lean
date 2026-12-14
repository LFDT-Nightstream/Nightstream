import K30ChangeNativePlan

/-! # DR-039. Static Coin and interleaving templates for the history circuit -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Native

open Exec Circuit IVC Memory.Joint Protocols.Memory AdaptiveFoldGame
open Automatic.Authorized (Shape Phases LocalData decodeNative decodeAppRows room)
attribute [local instance] Circuit.fact_nonSquare_v1

def shape (i : Fin 4) : Shape :=
  if i = 3 then ⟨⟨8,12,16,992,4352,1,64⟩,32,134675,93106,714934,754527⟩
  else ⟨⟨11,7,11,1448,2176,1,1⟩,47,599275,529990,797442,990382⟩

def phases (i : Fin 4) : Phases :=
  if i = 3 then ⟨596509,182822,648267,539209,163264⟩
  else ⟨783900,6496,786308,205676,782002⟩

variable (i : Fin 4) (g : Lane.Change.Layout)

def readLocal (native app : ByteArray) : Except String LocalData := do
  return ⟨← decodeNative (shape i) native, ← decodeAppRows (shape i) (phases i).appRows app⟩

def rom : Rom (shape i).geometry := fun j => Fin.ofNat _ (g.rom.getD j.val 0)

def layout (d : LocalData) :=
  HistoryBlock.layout (shape i).geometry ((shape i).program d.application) (rom i g)

private def same (x y : Lane.Change.Layout) : Bool :=
  x.slots == y.slots && x.aux == y.aux && x.rom == y.rom

def accepts (d : LocalData) : Bool :=
  d.native.k == (shape i).own && d.native.rows.length == (shape i).rows &&
  d.application.length == (phases i).appRows && same (layout i g d) g &&
  check (shape i).geometry ((shape i).program d.application) (rom i g) d.native
    (plan (shape i) (phases i))

structure Certificate extends LocalData where
  checked : accepts i g toLocalData = true

theorem geometry : Unified.GeometryBounds (shape i).geometry ∧
    (shape i).geometry.FitsWord Params.v1Modulus := by
  apply Unified.automaticWasmBounds <;> unfold shape <;> split <;> decide

namespace Certificate

variable {i g} (d : Certificate i g)

theorem dimensions : d.native.k = (shape i).own ∧ d.native.rows.length = (shape i).rows := by
  have ok := d.checked
  simp only [accepts, Bool.and_eq_true, beq_iff_eq] at ok
  exact ok.1.1.1

theorem fits : V1LaneFits room d.native (shape i).spans := by
  rw [v1LaneFits_room, d.dimensions.1, d.dimensions.2]
  simp only [Shape.spans, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate]
  unfold shape
  split <;> decide

def app : Application := ⟨20, room, d.native, (shape i).spans, d.fits⟩

def registration : HistoryBlock.Registration d.app where
  p := (shape i).geometry
  prog := (shape i).program d.application
  rom := rom i g
  bounds := (geometry i).1
  appFits := by change (shape i).width < _; unfold shape; split <;> decide
  decode := (plan (shape i) (phases i)).readEnv d.native
  correspondence := columns _ _ _ d.native _ (Bool.and_eq_true_iff.mp d.checked).2

theorem layout : d.registration.layout = g := by
  have ok : same (Native.layout i g d.toLocalData) g = true :=
    (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp d.checked).1).2
  change Native.layout i g d.toLocalData = g
  generalize Native.layout i g d.toLocalData = x at *
  cases x
  cases g
  simpa [same, and_assoc] using ok

theorem fitsWord : d.registration.p.FitsWord Params.v1Modulus := (geometry i).2

end Certificate

end ProtogaLattice.Akita.K30.Change.Native
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.shape
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.phases
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.readLocal
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.rom
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.layout
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.accepts
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.geometry
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.dimensions
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.app
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.registration
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.layout
#audit_axioms ProtogaLattice.Akita.K30.Change.Native.Certificate.fitsWord
