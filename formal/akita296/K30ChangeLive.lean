import K30ChangeBound
import K30ChangeFile
import K30ChangeRegisterWire

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open Exec.IVC.Lane.Change (Ends Layout)
open VCVio.Algorithms.Sha2 (sha256)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

structure Template (n : ℕ) (room : 4 + 4 < 2 ^ n) where
  block : Circuit.Block Params.v1Modulus 4
  spans : List Span
  fits : Circuit.V1LaneFits room block spans
  program : HistoryBlock.Registration ⟨n, room, block, spans, fits⟩
  words : program.p.FitsWord Params.v1Modulus

def Template.Profile {n : ℕ} {room : 4 + 4 < 2 ^ n} (t : Template n room)
    (slots inputs rom ram state : ℕ) : Prop :=
  t.program.p.bOps = slots ∧ t.program.prog.inputWidth = inputs ∧ t.program.p.romSize = rom ∧
  t.program.p.ramSize = ram ∧ t.program.prog.width = state

structure Setup where
  cols : ℕ
  room : 4 + 4 < 2 ^ cols
  wasm : Template cols room
  interleaving : Template cols room
  wasmSize : wasm.Profile 1448 599275 2048 128 47
  interleavingSize : interleaving.Profile 992 134675 256 4096 32

namespace Setup

variable (b : Setup)

def role (c : Fin 4) := if c = 3 then b.interleaving else b.wasm

def layouts : Fin 4 → Layout := fun c => (b.role c).program.layout

def programs : Programs where
  cols := b.cols
  room := b.room
  block c := (b.role c).block
  spans c := (b.role c).spans
  fits c := (b.role c).fits

def registration : Registration b.programs where
  ledger := Register.fixed b.layouts
  role c := (b.role c).program
  words c := (b.role c).words
  layouts _ := rfl

theorem shared :
    b.role 0 = b.wasm ∧ b.role 1 = b.wasm ∧ b.role 2 = b.wasm ∧ b.role 3 = b.interleaving :=
  ⟨rfl, rfl, rfl, rfl⟩

def roots (last : Ends) : Wire.Ends := Ledger.finish b.registration.ledger last

end Setup

structure Evidence where
  moduleBytes : ByteArray
  transactions : List Register.Bytes
  layouts : ByteArray
  openings : ByteArray

def Evidence.Checked (e : Evidence) (b : Setup) (last : Ends) : Prop :=
  Register.read e.moduleBytes e.transactions e.layouts e.openings = some (b.layouts, last)

variable {e : Evidence} {b : Setup} {last : Ends}

theorem Evidence.authentic (ok : e.Checked b last) :
    sha256 e.moduleBytes = Register.contract ∧ e.transactions = Register.transactions ∧
    sha256 e.layouts = Register.layoutDigest ∧ Register.openings e.openings = some last ∧
    Ledger.Effects b.registration.ledger last :=
  Register.read_sound ok

theorem admitted (ok : e.Checked b last) (a : Seed) (file : Wire.File (b.roots last)) :
    b.registration.guard a (Wire.state (b.programs.deploy a) last file) :=
  ⟨(Evidence.authentic ok).2.2.2.2.toCheck, fun _ => ⟨rfl, rfl⟩⟩

theorem headers (ok : e.Checked b last) (a : Seed)
    {key : CompressedTranscript.Key} {bs : List UInt8} {file : Wire.File (b.roots last)}
    (parsed : Wire.native (b.programs.deploy a) key (b.roots last) bs = some file) :
    let d := b.programs.deploy a
    let state := Wire.state d last file
    b.registration.guard a state ∧ (∀ c, (state.steps c).toNat = d.steps c) ∧
    (∀ c, (state.names c).stateLink) ∧ bs = Wire.encode file := by
  exact ⟨admitted ok a file, fun _ => rfl, Wire.state_link _ _ parsed, (Wire.canonical parsed).1⟩

theorem transactions {a : Seed} {ws : Histories b.programs}
    (receipt : b.registration.Receipt a last ws) (j : Fin 3) :
    let spend := ![Register.a, Register.b, Register.c] j
    let calls := fun i => b.registration.read ws i j
    ∃ widths : Register.Widths calls, Register.Matches spend calls widths := by
  have same : b.registration.read ws = Ledger.lanes b.registration.ledger last :=
    funext fun c => funext fun k => (receipt.executed c k).1
  dsimp only
  rw [same]
  exact (Register.check_iff _ _).mp (receipt.ledger.transactions j)

end
end ProtogaLattice.Akita.K30.Change.Live

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.programs
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.registration
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.shared
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Evidence.authentic
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.admitted
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.headers
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.transactions
