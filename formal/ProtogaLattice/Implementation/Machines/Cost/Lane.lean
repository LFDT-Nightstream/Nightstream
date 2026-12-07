import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Spec.IVC.Compiler.Model

/-!
# Machine inputs and cost bounds for the v1 lane

HyperNova Definitions 7–9 and 29. Key preparation is charged separately from online verification.
The proof, accumulator and witnesses use the lane's component encodings.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

open Circuit Protocols.IVC CompilerModel AdaptiveFoldGame

attribute [local instance] fact_nonSquare_v1

structure KeyInput where
  seed : Fin 32 → UInt8
  app : Application

abbrev KeyInput.lane (s : KeyInput) := s.app.lane (List.ofFn s.seed)

def KeyInput.bytes (s : KeyInput) : List UInt8 :=
  let b := s.app.block
  List.ofFn s.seed ++ bits ([s.app.logCols, b.k, b.rows.length] ++ b.rows.flatMap rowWords ++
    s.app.spans.length :: s.app.spans.map Span.word)

def KeyInput.keyBytes (s : KeyInput) : List UInt8 :=
  let X := s.lane
  X.pp ++ bits (ccsWords X.dk.cs ++ X.layWords) ++ encodeFn RqC.encodeVec 17 X.key

def framed (b : List UInt8) : List UInt8 := bits [b.length] ++ b

structure ProverInput where
  setup : KeyInput
  state : setup.lane.ProverState

def ProverInput.bytes (p : ProverInput) : List UInt8 :=
  let s := p.state
  framed p.setup.bytes ++ bits (s.run.index :: fieldWords s.zi ++ fieldWords s.fresh.2) ++
    laneAccBytes s.run.acc ++ RqC.encodeVec s.run.w ++ RqC.encodeVec s.fresh.1 ++ RqC.encodeVec s.w

def ProverInput.output (p : ProverInput) : List UInt8 :=
  let (π, run) := p.setup.lane.fold p.state
  encodeStackProof π ++ laneAccBytes run.acc ++ RqC.encodeVec run.w ++ bits [run.index]

structure CheckArgs {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  index : Fin 65
  running : X.types.Running
  fresh : X.types.Fresh
  message : List UInt8

abbrev Check := (s : KeyInput) × CheckArgs s.lane

def Check.bytes (c : Check) (vk : List UInt8) : List UInt8 :=
  framed vk ++ bits (c.2.index.val :: fieldWords c.2.fresh.2) ++ laneAccBytes c.2.running ++
    RqC.encodeVec c.2.fresh.1 ++ c.2.message

def Check.output (c : Check) : List UInt8 :=
  let X := c.1.lane
  match laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
    ⟨X.pp, c.2.index, c.2.running, c.2.fresh.1, c.2.fresh.2⟩ c.2.message with
  | none => [0]
  | some (acc, i) => 1 :: laneAccBytes acc ++ bits [i]

/-- At v1 there are 2^25 circuit rows, 2^logCols columns and 2^19 ring witness entries.
The public logarithmic size measure also counts the serialized circuit description. -/
def KeyInput.logSize (s : KeyInput) : ℕ :=
  1 + max 25 (max s.app.logCols (Nat.log2 (ccsWords s.lane.dk.cs).length))

set_option maxRecDepth 100000 in
/-- The v1 fold message has 25 rounds, two value vectors and five ring elements. -/
theorem message_length (s : KeyInput) (π : s.lane.types.Proof) :
    (encodeStackProof π).length = 5952 := by
  rw [length_encodeStackProof]
  rfl

/-- One finite-control machine must compute the specified bytes on every typed input within
the supplied number of TM2 transitions. The bound can depend on protocol dimensions. -/
def computesWithin {α : Type} (control : ℕ) (input output : α → List UInt8)
    (steps : α → ℕ) : Prop :=
  ∃ m : Turing.TM2ComputableAux UInt8 UInt8, (∀ k, Finite (m.tm.Γ k)) ∧ controlSize m.tm ≤ control ∧
    ∀ a, Nonempty (Turing.TM2OutputsInTime m.tm ((input a).map m.inputAlphabet.symm)
      (some ((output a).map m.outputAlphabet.symm)) (steps a))

/-- Key generation from the 32 setup bytes and chosen application, including the commitment key. -/
def key_preparation (control : ℕ) (time : Polynomial ℕ) : Prop :=
  computesWithin control KeyInput.bytes KeyInput.keyBytes fun s => time.eval s.bytes.length

/-- Rust v1 accepts CCS column exponents up to MAX_LOG_SIZE (circuit/ccs/mod.rs). -/
abbrev BoundedKeyInput := { s : KeyInput // s.app.logCols ≤ 30 }

/-- Key generation for applications within the Rust v1 column limit
(`crates/protogalattice/src/circuit/ccs/mod.rs`, `MAX_LOG_SIZE`). -/
def bounded_key_preparation (control : ℕ) (time : Polynomial ℕ) : Prop :=
  computesWithin control (fun s : BoundedKeyInput => s.val.bytes) (fun s => s.val.keyBytes)
    fun s => time.eval s.val.bytes.length

end ProtogaLattice.Exec.IVC.LaneCost
