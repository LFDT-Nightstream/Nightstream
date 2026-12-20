import W22AuthorizedHash
import W22AuthorizedMapping
import W22AuthorizedRouting
import W22AuthorizedRows
import ProtogaLattice.Proofs.Compression.History.JointRun

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Memory Memory.Joint IVC.Lane.JointHistory

def Shape.plan (s : Shape) : NativeRows.Plan :=
  let localRows := s.localEquations
  let (routes, gates) := routing s s.sourceRow
  { columns := s.columns
    equations := localRows ++ routes
    hashes := hashes s
    gates := Array.replicate localRows.size none ++ gates }

variable (c : Fin 3)

def rom := initialRom (shape c).geometry (memory c) (bounded c _)

structure LocalData where
  native : NativeRows.Block
  application : List Expr

def readLocal (s : Shape) (block rows : ByteArray) : Except String LocalData := do
  return ⟨← decodeNative s block, ← decodeAppFor s rows⟩

def constraints (d : LocalData) :=
  Layout.bundle (shape c).geometry ((shape c).program d.application) (rom c)

def accepts (d : LocalData) : Bool :=
  d.native.k == (shape c).own && d.native.rows.length == (shape c).rows &&
    d.application.length == (shape c).phases.appRows &&
    (shape c).plan.check d.native (constraints c d)

structure Certificate (c : Fin 3) extends LocalData where
  checked : accepts c toLocalData = true

namespace Certificate

variable {c} (d : Certificate c)

theorem columns_eq : d.native.k = (shape c).own := by
  simpa only [beq_iff_eq] using (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp d.checked).1).1).1

theorem rows_eq : d.native.rows.length = (shape c).rows := by
  simpa only [beq_iff_eq] using (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp d.checked).1).1).2

def presentation : Presentation (shape c).geometry ((shape c).program d.application) (rom c) where
  block := d.native
  decode := (shape c).plan.decode d.native
  sound := (shape c).plan.sound (Bool.and_eq_true_iff.mp d.checked).2

def run : RunSpec 20 where
  geometry := (shape c).geometry
  program := (shape c).program d.application
  initial := initial c
  memory := memory c
  bounded := bounded c _
  bounds := (geometry c).1
  packing := (geometry c).2
  spans := (shape c).spans
  room := room
  presentation := d.presentation
  fits := layout c d.native d.columns_eq d.rows_eq

end Certificate

end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.columns_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.rows_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.presentation
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Certificate.run
