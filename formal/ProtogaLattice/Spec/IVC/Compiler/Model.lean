import ProtogaLattice.Proofs.Compiler.Lane.Constraints
import ProtogaLattice.Proofs.IVC.Scheme.Prefix
import Mathlib.Computability.TuringMachine.Computable

/-!
# Uniform field-circuit compiler and update cost experiments

HyperNova Definitions 11 and 12 (ePrint 2023/573).
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

open Circuit Protocols.IVC

abbrev F := Fin Params.v1Modulus
abbrev State := Fin 4 → F

/-- Field arithmetic with absolute wire indices. A gate can read inputs, advice or earlier gates. -/
inductive Gate
  | constant (a : F)
  | add (i j : ℕ)
  | mul (i j : ℕ)

def Gate.eval (wires : Array F) : Gate → Option F
  | .constant a => some a
  | .add i j => return (← wires[i]?) + (← wires[j]?)
  | .mul i j => return (← wires[i]?) * (← wires[j]?)

def Gate.words : Gate → List ℕ
  | .constant a => [0, a.val]
  | .add i j => [1, i, j]
  | .mul i j => [2, i, j]

structure Program where
  advice : ℕ
  gates : List Gate
  outputs : Fin 4 → ℕ

def Program.words (P : Program) : List ℕ :=
  P.advice :: P.gates.length :: P.gates.flatMap Gate.words ++ List.ofFn P.outputs

def inputWires (p : Program) (x : State) (w : Fin p.advice → F) : Array F :=
  (List.ofFn x ++ List.ofFn w).toArray

def runGates (a : Array F) (gs : List Gate) : Option (Array F) :=
  gs.foldlM (fun wires g => do pure (wires.push (← g.eval wires))) a

def Program.eval (P : Program) (x : State) (w : Fin P.advice → F) : Option (List F) := do
  let wires ← runGates (inputWires P x w) P.gates
  (List.ofFn P.outputs).mapM fun i => wires[i]?

def Program.WellFormed (P : Program) : Prop :=
  (∀ (i : Fin P.gates.length), match P.gates[i] with
    | .constant _ => True
    | .add a b | .mul a b => a < 4 + P.advice + i.val ∧ b < 4 + P.advice + i.val) ∧
  ∀ j, P.outputs j < 4 + P.advice + P.gates.length

abbrev Source := {P : Program // P.WellFormed}

structure Trace where
  program : Source
  x : State
  y : State
  w : Fin program.val.advice → F

structure Shape where
  rows : ℕ
  cols : ℕ
  ccs : FqCCS Params.v1Modulus rows cols 4
  width : ccs.w = 4
  room : 8 < cols

structure Encoded where
  shape : Shape
  instanceWords : Fin 8 → F
  assignment : Fin shape.cols → F

def Encoded.Valid (e : Encoded) : Prop :=
  e.assignment ⟨0, by have := e.shape.room; omega⟩ = 1 ∧
    e.shape.ccs.satC e.assignment = true ∧
    e.instanceWords = fun i => e.shape.ccs.pubOf e.assignment (Fin.cast (by rw [e.shape.width]) i)

def fieldWords {n : ℕ} (x : Fin n → F) : List ℕ := (List.ofFn x).map Fin.val

/-- Delimited binary numerals expose the bit length of both dimensions and indices to the machine. -/
def bits (ws : List ℕ) : List UInt8 :=
  ws.flatMap fun n => (Nat.toDigits 2 n).map (fun c => c.toNat.toUInt8) ++ [44]

def traceBytes (t : Trace) : List UInt8 :=
  bits (t.program.val.words ++ fieldWords t.x ++ fieldWords t.y ++ fieldWords t.w)

def shapeBytes (S : Shape) : List UInt8 := bits (ccsWords S.ccs)

def encodedBytes (e : Encoded) : List UInt8 :=
  shapeBytes e.shape ++ bits (fieldWords e.instanceWords ++ fieldWords e.assignment)

def polytime {α β : Type} (input : α → List UInt8) (output : β → List UInt8) (f : α → β) : Prop :=
  ∃ M : Turing.TM2ComputableInPolyTime input output f, ∀ k, Finite (M.tm.Γ k)

def optionalBytes {α : Type} (encode : α → List UInt8) : Option α → List UInt8
  | none => [0]
  | some a => 1 :: encode a

attribute [local instance] fact_nonSquare_v1

structure Configuration where
  ℓz : ℕ
  h8 : 4 + 4 < 2 ^ ℓz
  seed : List UInt8
  block : Block Params.v1Modulus 4
  spans : List Span
  fits : V1LaneFits h8 block spans
  span : block.FitsSpans spans

def Configuration.lane (c : Configuration) := v1LaneIVC c.h8 c.seed c.block c.spans

structure UpdateArgs {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  i : ℕ
  z0 : Fin X.zw → Fin q
  zi : Fin X.zw → Fin q
  prior : Option (FinalProof X.types X.types.RunningWitness)
  advice : Fin X.ww → Fin q

/-- Inputs for one update, including the seed, circuit, layout and the entire incoming proof. -/
abbrev Update := (c : Configuration) × UpdateArgs c.lane

def Update.nextBytes (u : Update) : List UInt8 :=
  let X := u.1.lane
  optionalBytes X.clearProofBytes (X.extendPrefix (v1LaneLayout u.1.h8 u.1.seed u.1.block u.1.spans)
    u.2.i u.2.z0 u.2.zi u.2.prior u.2.advice)

def linWords (L : Lin Params.v1Modulus) : List ℕ :=
  L.const.val :: L.terms.length :: L.terms.flatMap fun (i, a) => [i, a.val]

def rowWords (R : Row Params.v1Modulus) : List ℕ :=
  linWords R.a ++ linWords R.b ++ linWords R.c ++ linWords R.s

def Update.blockWords (u : Update) : List ℕ :=
  u.1.block.k :: u.1.block.rows.length :: u.1.block.rows.flatMap rowWords

def Update.inputBytes (u : Update) : List UInt8 :=
  let X := u.1.lane
  bits ([u.1.ℓz, u.1.seed.length] ++ u.1.seed.map UInt8.toNat ++ u.blockWords ++
    u.1.spans.length :: u.1.spans.map Span.word ++
    [u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi ++ fieldWords u.2.advice) ++
      optionalBytes X.clearProofBytes u.2.prior

def Update.Accepted (u : Update) : Prop :=
  u.1.seed.length = 32 ∧ u.2.i < 64 ∧
    u.1.lane.verify u.2.i u.2.z0 u.2.zi u.2.prior = .ok () ∧ u.1.lane.valid u.2.zi u.2.advice

abbrev Public := State × State

def publicBytes (v : Public) : List UInt8 := bits (fieldWords v.1 ++ fieldWords v.2)

structure Encoding where
  structureOf : Source → Shape
  instanceOf : Public → (Fin 8 → F)
  encode : Trace → Encoded
  readStructure : Shape → Option Source
  readInstance : (Fin 8 → F) → Option Public
  readTrace : Encoded → Option Trace

/-- The CCS assignment satisfies the encoded public statement exactly for correct execution.
The full encoder and left inverse must each have one polynomial-time machine over binary data. -/
def CircuitEncoding (E : Encoding) : Prop :=
  (∀ t, (E.encode t).Valid ↔ t.program.val.eval t.x t.w = some (List.ofFn t.y)) ∧
  (∀ (p : Source) (xy : Public) (e : Encoded), e.shape = E.structureOf p →
    e.instanceWords = E.instanceOf xy → e.Valid →
    ∃ t : Trace, E.readTrace e = some t ∧ t.program = p ∧ t.x = xy.1 ∧ t.y = xy.2 ∧
      t.program.val.eval t.x t.w = some (List.ofFn t.y)) ∧
  (∀ t, E.readTrace (E.encode t) = some t) ∧
  polytime traceBytes encodedBytes E.encode ∧
  polytime encodedBytes (optionalBytes traceBytes) E.readTrace

/-- One structure is shared by the running and fresh relation. The two partial encoders and
their inverses run independently of any assignment supplied by the prover. -/
def PartialEncodings (E : Encoding) : Prop :=
  (∀ t, (E.encode t).shape = E.structureOf t.program ∧
    (E.encode t).instanceWords = E.instanceOf (t.x, t.y)) ∧
  (∀ p, E.readStructure (E.structureOf p) = some p) ∧
  (∀ xy, E.readInstance (E.instanceOf xy) = some xy) ∧
  polytime (fun p : Source => bits p.val.words) shapeBytes E.structureOf ∧
  polytime shapeBytes (optionalBytes (fun p : Source => bits p.val.words)) E.readStructure ∧
  polytime publicBytes (fun x => bits (fieldWords x)) E.instanceOf ∧
  polytime (fun x => bits (fieldWords x)) (optionalBytes publicBytes) E.readInstance

abbrev partial_encodings := PartialEncodings

/-- Gate count orders the actual row dimensions of both output structures, including padding. -/
def monotone_constraints (E : Encoding) : Prop :=
  ∀ p q : Source, p.val.gates.length ≤ q.val.gates.length →
    (E.structureOf p).rows ≤ (E.structureOf q).rows

structure BlockCompiler where
  compile : Source → Block Params.v1Modulus 4
  write : (t : Trace) → Fin (4 + (compile t.program).k) → F
  extract : (p : Source) → State → (Fin (4 + (compile p).k) → F) → (Fin p.val.advice → F)

/-- A source circuit compiles to an executable lane application block. Every correct execution
has a target witness with the same output. Every valid target witness extracts source advice for
that input and output. Both directions hold before the layout fit checks for v1 packaging. -/
def SourceToLaneBlock : Prop :=
  ∃ C : BlockCompiler,
    (∀ t : Trace, t.program.val.eval t.x t.w = some (List.ofFn t.y) →
      (C.compile t.program).valid t.x (C.write t) ∧
      (C.compile t.program).step t.x (C.write t) = t.y) ∧
    (∀ (p : Source) (x : State) w, (C.compile p).valid x w →
      p.val.eval x (C.extract p x w) = some (List.ofFn ((C.compile p).step x w)))

end ProtogaLattice.Exec.IVC.CompilerModel
