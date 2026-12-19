import K30ChangeBound
import K30ChangeNativeCertificate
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

open Automatic.Authorized (room)

structure Template where
  block : Circuit.Block Params.v1Modulus 4
  spans : List Span
  fits : Circuit.V1LaneFits room block spans
  program : HistoryBlock.Registration ⟨20, room, block, spans, fits⟩
  words : program.p.FitsWord Params.v1Modulus

def template {i : Fin 4} {g : Layout} (c : Native.Certificate i g) : Template :=
  ⟨c.native, (Native.shape i).spans, c.fits, c.registration, c.fitsWord⟩

structure Setup where
  wasmLayout : Layout
  interleavingLayout : Layout
  wasm : Native.Certificate 0 wasmLayout
  interleaving : Native.Certificate 3 interleavingLayout

namespace Setup

variable (b : Setup)

def role (c : Fin 4) := if c = 3 then template b.interleaving else template b.wasm

def layouts : Fin 4 → Layout := fun c => if c = 3 then b.interleavingLayout else b.wasmLayout

theorem registered (c : Fin 4) : (b.role c).program.layout = b.layouts c := by
  fin_cases c
  · exact b.wasm.layout
  · exact b.wasm.layout
  · exact b.wasm.layout
  · exact b.interleaving.layout

def programs : Programs where
  cols := 20
  room := room
  block c := (b.role c).block
  spans c := (b.role c).spans
  fits c := (b.role c).fits

def registration : Registration b.programs where
  ledger := Register.fixed b.layouts
  role c := (b.role c).program
  words c := (b.role c).words
  layouts := b.registered

theorem shared :
    b.role 0 = template b.wasm ∧ b.role 1 = template b.wasm ∧
    b.role 2 = template b.wasm ∧ b.role 3 = template b.interleaving :=
  ⟨rfl, rfl, rfl, rfl⟩

theorem sizes (c : Fin 4) :
    let p := (b.role c).program
    (p.p.bOps, p.prog.inputWidth, p.p.romSize, p.p.ramSize, p.prog.width) =
      if c = 3 then (992, 134675, 256, 4096, 32) else (1448, 599275, 2048, 128, 47) := by
  fin_cases c <;> rfl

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

theorem ten {Msg Tape Coin : Type} [Finite Msg]
    [Fintype Tape] [Nonempty Tape] [Fintype Coin] [Nonempty Coin]
    (b : Setup) (parse : Reader Msg) (p : Producer b.programs Ends Msg Tape)
    (pool : Fold.Extractors b.programs Msg Tape Coin)
    (budget : Bounded b.programs p)
    (akita : Fold.matrixRisk b.programs parse p ≤ 1 / 2^12)
    (localFold : Fold.Knowledge b.programs parse b.registration.guard p pool (1 / 2^19))
    (msis : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.binding b.programs parse p pool x d)) ≤ 1 / 2^13)
    (state : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.collision b.programs parse p pool x d)) ≤ 1 / 2^13)
    (roots : ∀ x : Fold.Plan pool,
      (𝔼 d, mean b.programs (Fold.endpoint b.programs b.registration parse p pool x d)) ≤ 1 / 2^13) :
    ∃ x : Fold.Plan pool,
      mean b.programs (Fold.forgery b.programs b.registration parse p) ≤
        (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p pool x d)) ∧
      (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p pool x d)) ≤
        Fold.allowance ∧
      Fold.allowance < 1 / 2^10 ∧
      (∀ a, Work (b.programs.deploy a) parse (p a)) ∧
      ∀ d a s z t, Fold.calls b.programs parse p pool x d a s z t ≤ 8 :=
  Fold.ten b.programs b.registration parse p pool budget akita localFold msis state roots

end
end ProtogaLattice.Akita.K30.Change.Live

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.sizes
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.programs
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.registration
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Setup.shared
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Evidence.authentic
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.admitted
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.headers
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.transactions
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.ten
