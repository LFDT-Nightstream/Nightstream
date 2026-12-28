import tests.Whiteout.Packet
import tests.Whiteout.CreateRegistration

/-! # Registration of application queries and execution extraction -/

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Adapter
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

def ordered (pp : CompressedPrefix.State) (state : Fin 8 → CompressedPrefix.Field) : Run :=
  Fin.append pp (Fin.append ![1, 2^19, 4] state)

theorem ordered_words (pp : CompressedPrefix.State) (state : Fin 8 → CompressedPrefix.Field) :
    List.ofFn (ordered pp state) =
      CompressedTranscriptStatement.prefixWords pp 1 ++ List.ofFn state := by
  rw [ordered, List.ofFn_fin_append, List.ofFn_fin_append, CompressedTranscriptStatement.prefixWords,
    List.append_assoc]
  rfl

def draws (t : Trace) : CreateDraws :=
  ⟨t.wasm,t.interleaving,t.omega,t.mu,t.rho⟩

theorem width {k g w : ℕ} {B : Fin g → DirectBatch E k 5} (shape : CreateProfile B w) :
    k = 3 := by cases shape; rfl

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)

def registration : Registration :=
  ⟨r.batch.key.bytes.toByteArray, fun i =>
    let j := Fin.cast (width shape).symm i
    ordered (r.circuits.lane j).ppElems (r.header j).state⟩

theorem run_words (i : Fin 3) :
    let j := Fin.cast (width shape).symm i
    List.ofFn ((registration r shape).runs i) =
      CompressedTranscriptStatement.prefixWords (r.circuits.lane j).ppElems
        (r.batch.jobs j).steps ++ List.ofFn (r.header j).state := by
  dsimp only [registration]
  rw [show (r.batch.jobs (Fin.cast (width shape).symm i)).steps = 1 from
    r.one (Fin.cast (width shape).symm i)]
  exact ordered_words _ _

def coefficientsOf (p : Inputs E) : Public :=
  ⟨p.offsets,p.lane,![p.wasm.scale, p.interleaving.scale],p.G⟩

def coefficients : Packet.Coefficients :=
  fun _ t => coefficientsOf (registeredInputs r shape (draws t))

theorem refill {k g w : ℕ} {B : Fin g → DirectBatch E k 5} (s : CreateProfile B w)
    (owner : Fin k → Fin g) (A : Fin k → Fin 5 → ℕ → ℕ → E)
    (table : PublicTable k) (t : Trace) :
    let p := s.inputs (draws t) owner A table
    (coefficientsOf p).inputs t p.weights = p := by
  cases s
  rfl

theorem inputs_eq (t : Trace) :
    let p := registeredInputs r shape (draws t)
    (coefficients r shape (registration r shape) t).inputs t p.weights = p :=
  refill shape r.split.group r.weights (publicTable r) t

variable {bs : Bytes} {c : Packet.Claim}

theorem application (prepared :
    Packet.prepare (registration r shape) (coefficients r shape) bs = some c)
    (W : ℕ → E) (pads : Slots E) :
    (c.rows.check pads = true ∧ c.body.wire 358 - pads 358 =
      ProtogaLattice.Compression.Lib.mle (List.ofFn c.trace.rho) W) ↔
      Satisfied (registeredInputs r shape (draws c.trace)) W pads c.body.wire := by
  have inst := ((Packet.prepare_iff ..).mp prepared).2
  let p := registeredInputs r shape (draws c.trace)
  have eqn : (coefficients r shape (registration r shape) c.trace).inputs c.trace p.weights = p :=
    inputs_eq r shape _
  have g := congrArg Inputs.G eqn.symm
  have equiv := Adapter.checked_iff inst p.weights g W pads
  exact equiv.trans (iff_of_eq (congrArg (fun a => Satisfied a W pads c.body.wire) eqn))

theorem extracted (prepared :
    Packet.prepare (registration r shape) (coefficients r shape) bs = some c)
    (lanes : PrivateLanes r) (W : ℕ → ZMod Q) (pads : Slots E)
    (rows : c.rows.check pads = true)
    (opening : c.body.wire 358 - pads 358 =
      ProtogaLattice.Compression.Lib.mle (List.ofFn c.trace.rho) (RegisteredLanes.embedTable W))
    (good : RegisteredGood r shape (draws c.trace) (RegisteredLanes.embedTable W)
      (decode (c.body.wire - pads))) :
    r.Extracted W ∧ (r.FalseClaim → r.Collision W) :=
  registered_execution r W _ pads _ ((application r shape prepared _ pads).mp ⟨rows, opening⟩)
    (registered_path r shape _ _ _ lanes good)

end
end Whiteout.Execution
