import ProtogaLattice.Implementation.FPrime.Transition
import ProtogaLattice.Implementation.Circuits.Rows.Columns
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotV1

/-!
# The two-slot step circuit over a fold verifier of its kind, as a formal circuit

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-ii and 9b, as the one-slot
`Implementation.FPrime.Transition`. A step circuit of `LaneTwoSlotIVC` checks one step of the
two-slot augmented transition but the application: the base case or the fold of `u_i` into the
selected slot by the verifier of the circuit's kind, the schedule's update, and the two state
hashes over both slots' digests, the kind that ran last and both depths.

The circuit holds the selected slot's accumulator and depth first and the other slot's second, in
that order whatever the kind that ran last. Its bit `prev` says which slot is which, so no row
selects between two accumulators. The state hash takes the slots in the order light, refresh:
`arrangeFC`'s rows put the two digests and the two depths in that order.

* `FoldGadget X kind`: what the step circuit asks of its fold verifier: the proof's values and
  forms on columns, its bytes, the verifier on values (`run`) that is the scheme's fold of that
  kind on those bytes, the depths the kind folds at (`Depth`) with a circuit that checks one
  (`guard`), the selected slot's next depth, and the verifier as a circuit enabled by `e`, sound and
  complete for `run`.
* `kindOf`, `arrange`: the kind a bit names, and two values in the order light, refresh when the
  first belongs to the selected slot.
* `pickFC`, `stateHashFC`: `x + p (y − x)` on a vector, one row an element, and the state hash of
  the two slots' digests and depths arranged by the bit `p`.
* `StepIn`, `StepOut`: the step circuit's inputs and outputs as forms, with their values as
  Construction 2's input and output.
* `stepFC X G k inp`: the step circuit: the zero test of `i`, `i + 1 ≠ 0`, the bit `prev`, the
  guard on the selected depth; the selected key, both slots' digests, the fold verifier enabled by
  `e = 1 − [i = 0]` and `U' = e · V`; then `h_i`, `U'`'s digest, the other slot's digest or the
  initial accumulator's when `e = 0`, the next depths, `x`, `z_i = z_0` when `i = 0`, `u_i`'s
  output state `h_i` when `i ≠ 0`, and the public states `h_i` and `x`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

/-- The kind a field element names: light for `0`, refresh otherwise. -/
def kindOf (a : Fin Q) : CircuitKind :=
  if a = 0 then .light else .refresh

/-- Two values in the order light, refresh, the first belonging to the slot `k`. -/
def arrange {α : Type} (k : CircuitKind) (selected other : α) : Slots α :=
  match k with
  | .light => ⟨selected, other⟩
  | .refresh => ⟨other, selected⟩

/-- The selected slot's depth after a fold of `kind` at depth `d`. -/
def nextDepth (kind : CircuitKind) (d : ℕ) : ℕ :=
  match kind with
  | .light => d + 1
  | .refresh => 0

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- What the two-slot step circuit asks of the fold verifier of `kind`. `run src st π` is the
verifier on values, for a fresh instance of kind `src`: the scheme's fold of `kind` on the proof's
bytes (`run_folds`, `folds_run`). `Depth d` says that the schedule selects `kind` at the selected
depth `d` (`depth_iff`), `guard e d` checks it when `e ≠ 0`, and `next d` is the form of the depth
after the fold. `fc e x dig π` is the verifier on the statement `x` with the digest's forms `dig`,
enabled by `e`: with `e ≠ 0` its rows give `run`'s acceptance with its result (`sound`), and its
prover satisfies them when `e = 0` or `run` accepts (`pre`). -/
structure FoldGadget (kind : CircuitKind) where
  Val : Type
  Form : Type
  slot : Slot Val Form
  bytes : Val → List UInt8 ⊕ List UInt8
  parse : List UInt8 ⊕ List UInt8 → Val
  run : CircuitKind → LaneStatement Q r N κ ℓ₀ ℓ₁ s ℓ₂ t X.w → Val → Option X.shape.Acc
  Depth : ℕ → Prop
  guard : Lin Q → Lin Q → FormalCircuit Q Unit
  next : Lin Q → Lin Q
  fc : Lin Q → LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t X.w → List (Lin Q) → Form →
    FormalCircuit Q (LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
  kind_bytes : ∀ π, proofKind (bytes π) = kind
  depth_iff : ∀ d, Depth d ↔
    d ≤ X.cap ∧ (if d < X.cap then CircuitKind.light else CircuitKind.refresh) = kind
  run_folds : ∀ key src depth acc u π out, run src (X.statement key src depth acc u) π = some out ↔
    X.folds.apply key src depth acc u (bytes π) = some out
  folds_run : ∀ key src depth acc u π out, proofKind π = kind →
    X.folds.apply key src depth acc u π = some out →
      run src (X.statement key src depth acc u) (parse π) = some out
  eval_agree : ∀ {π m} {E env : Env Q}, slot.Depends π m → (∀ i < m, E i = env i) →
    slot.eval π E = slot.eval π env
  guard_sound : ∀ e d m env, (guard e d).Spec m env → e.eval env = 1 → Depth (d.eval env).val
  guard_assumptions : ∀ {e d m}, e.DependsBelow m → d.DependsBelow m → (guard e d).Assumptions m
  guard_pre : ∀ {e d m}, e.DependsBelow m → d.DependsBelow m → ∀ env,
    (e.eval env = 0 ∨ e.eval env = 1 ∧ Depth (d.eval env).val) → (guard e d).Pre m env
  next_depends : ∀ {d m}, d.DependsBelow m → (next d).DependsBelow m
  next_eval : ∀ d env, Depth (d.eval env).val →
    (next d).eval env = Fin.ofNat Q (nextDepth kind (d.eval env).val)
  sound : ∀ src e x dig π m env, (fc e x dig π).Spec m env →
    dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env) →
    e.eval env ≠ 0 → Depth (x.index.eval env).val →
      run src (x.eval r env) (slot.eval π env) =
        some (laneAccEval r ((fc e x dig π).main.output m) env)
  assumptions : ∀ {e x dig π m}, x.DependsBelow m → (∀ f ∈ dig, f.DependsBelow m) →
    slot.Depends π m → e.DependsBelow m →
      (fc e x dig π).Assumptions m ∧
        LaneAccDepends ((fc e x dig π).main.output m) ((fc e x dig π).main.next m)
  pre : ∀ src {e x dig π m}, x.DependsBelow m → (∀ f ∈ dig, f.DependsBelow m) →
    slot.Depends π m → e.DependsBelow m → ∀ env,
      dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r x.acc env) →
      (e.eval env = 0 ∨ ∃ out, run src (x.eval r env) (slot.eval π env) = some out) →
        (fc e x dig π).Pre m env

/-! ## Selections and the state hash -/

/-- `x + p (y − x)` on every element of a vector, one row each: `x` for `p = 0` and `y` for
`p = 1`. -/
def pickFC {n : ℕ} (p : Lin Q) (x y : Fin n → Lin Q) : FormalCircuit Q (Fin n → Lin Q) :=
  forFC 0 fun j => selectCircuit p (y j) (x j)

/-- The state hash's input as forms: each kind's key, the iteration, `z_0`, `z`, each slot's
digest, the kind that ran last and each slot's depth. -/
def stateForms {zw : ℕ} (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q) (z0 z : Fin zw → Lin Q)
    (digs : Slots (Fin 4 → Lin Q)) (prev : Lin Q) (depths : Slots (Lin Q)) : List (Lin Q) :=
  List.ofFn keys.light ++ List.ofFn keys.refresh ++ [i] ++ List.ofFn z0 ++ List.ofFn z ++
    List.ofFn digs.light ++ List.ofFn digs.refresh ++ [prev, depths.light, depths.refresh]

/-- The state hash of the selected slot's digest `dig` and depth `d` and the other slot's `dig'`
and `d'`, put in the order light, refresh by the bit `p`, with the kind `prev` that ran last. -/
def stateHashFC (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q) (z0 z : Fin X.zw → Lin Q)
    (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q) : FormalCircuit Q (List (Lin Q)) :=
  (pickFC p dig dig').andThen fun gl =>
  (pickFC p dig' dig).andThen fun gr =>
  (selectCircuit p d' d).andThen fun dl =>
  (selectCircuit p d d').andThen fun dr =>
  hashFC (rootForms X.stateTag) (stateForms keys i z0 z ⟨gl, gr⟩ prev ⟨dl, dr⟩) X.w

/-! ## The step circuit -/

/-- The step circuit's inputs as forms: each kind's key, the iteration `i`, `z_0`, `z_i`,
`z_{i+1}`, the bit of the kind that ran last, the selected slot's depth and accumulator, the other
slot's, `u_i = (cm, x)`, the fold's proof, and the public input and output states. -/
structure StepIn (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w : ℕ) (Proof : Type) where
  keys : Slots (Fin 4 → Lin Q)
  iter : Lin Q
  z0 : Fin zw → Lin Q
  zi : Fin zw → Lin Q
  zNext : Fin zw → Lin Q
  prev : Lin Q
  depth : Lin Q
  idle : Lin Q
  acc : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
  rest : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
  cm : Fin κ → RLin Q N
  xu : Fin (w + w) → Lin Q
  π : Proof
  sIn : Fin w → Lin Q
  sOut : Fin w → Lin Q

/-- The step circuit's outputs as forms: `z_{i+1}`, the selected slot's next accumulator and
`x`. -/
structure StepOut (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w : ℕ) where
  zNext : Fin zw → Lin Q
  U : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
  x : Fin w → Lin Q

variable {X} {kind : CircuitKind}

/-- The step circuit's inputs for `X` and the fold verifier `G`. -/
abbrev In (G : FoldGadget X kind) :=
  StepIn N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w G.Form

variable (X) in
/-- The step circuit's outputs for `X`. -/
abbrev Out :=
  StepOut N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w

variable {G : FoldGadget X kind}

/-- Every input form depends only on the columns below `m`. -/
def StepIn.DependsBelow (inp : In G) (m : ℕ) : Prop :=
  (∀ k j, (inp.keys.get k j).DependsBelow m) ∧ inp.iter.DependsBelow m ∧
    (∀ j, (inp.z0 j).DependsBelow m) ∧ (∀ j, (inp.zi j).DependsBelow m) ∧
    (∀ j, (inp.zNext j).DependsBelow m) ∧ inp.prev.DependsBelow m ∧ inp.depth.DependsBelow m ∧
    inp.idle.DependsBelow m ∧ LaneAccDepends inp.acc m ∧ LaneAccDepends inp.rest m ∧
    (∀ i, (inp.cm i).DependsBelow m) ∧ (∀ j, (inp.xu j).DependsBelow m) ∧
    G.slot.Depends inp.π m ∧ (∀ j, (inp.sIn j).DependsBelow m) ∧ ∀ j, (inp.sOut j).DependsBelow m

/-- Every output form depends only on the columns below `m`. -/
def StepOut.DependsBelow (out : Out X) (m : ℕ) : Prop :=
  (∀ j, (out.zNext j).DependsBelow m) ∧ LaneAccDepends out.U m ∧ ∀ j, (out.x j).DependsBelow m

/-- Each kind's key at the inputs' values. -/
def StepIn.keyVals (inp : In G) (env : Env Q) : Slots (Fin 4 → Fin Q) :=
  ⟨fun j => (inp.keys.light j).eval env, fun j => (inp.keys.refresh j).eval env⟩

/-- The running instance at the inputs' values: the kind that ran last from the bit, and the
selected and the other slot in the order light, refresh. -/
def StepIn.running (inp : In G) (env : Env Q) : Running X.shape.Acc :=
  ⟨⟨kindOf (inp.prev.eval env),
      arrange (kindOf (inp.prev.eval env)) (inp.depth.eval env).val (inp.idle.eval env).val⟩,
    arrange (kindOf (inp.prev.eval env)) (laneAccEval r inp.acc env) (laneAccEval r inp.rest env)⟩

/-- `h_i`'s preimage at the inputs' values. -/
def StepIn.prior (inp : In G) (env : Env Q) : Protocols.IVC.HashInput X.types :=
  ⟨inp.keyVals env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, inp.running env⟩

/-- The inputs' values with the witness `ω`, as Construction 2's input: the fresh instance has the
kind that ran last, and the proof is its values' bytes. -/
def StepIn.eval (inp : In G) (env : Env Q) (ω : Fin X.ww → Fin Q) :
    Protocols.IVC.Input X.types :=
  ⟨inp.keyVals env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, inp.running env,
    ⟨kindOf (inp.prev.eval env), (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env)⟩, ω,
    G.bytes (G.slot.eval inp.π env)⟩

/-- The running instance after the step, from the selected slot's next accumulator: the start at
`i = 0`, and otherwise the input's with its schedule advanced and its selected slot replaced. -/
def StepIn.runningNext (inp : In G) (env : Env Q) (acc : X.shape.Acc) : Running X.shape.Acc :=
  if inp.iter.eval env = 0 then ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩
  else (inp.running env).next X.cap acc

/-- The outputs' values for the inputs `inp`, as Construction 2's output. -/
def StepOut.eval (out : Out X) (inp : In G) (env : Env Q) : Protocols.IVC.Output X.types :=
  ⟨fun j => (out.zNext j).eval env, inp.runningNext env (laneAccEval r out.U env),
    fun j => (out.x j).eval env⟩

/-- The statement the fold verifier checks, as forms: the key of the kind that ran last, the
selected slot's depth and accumulator, and `u_i`. -/
def StepIn.stmt (inp : In G) (key : Fin 4 → Lin Q) : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t X.w :=
  ⟨key, inp.depth, inp.acc, inp.cm, inp.xu⟩

variable (X) (G)

/-- The initial accumulator's digest as constant forms. -/
def initDigest : Fin 4 → Lin Q :=
  fun j => Lin.ofConst ((laneAccDigest r X.params
    (laneInitAcc : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)).getD j 0)

/-- The step circuit's guards: the zero test of `i`, `i + 1 ≠ 0`, the bit `prev`, and the guard
on the selected depth when `i ≠ 0`. Its result is the zero test's. -/
def guardsFC (inp : In G) : FormalCircuit Q (Lin Q) :=
  (isZeroCircuit inp.iter).andThen fun zf =>
  (nonZeroCircuit (inp.iter + Lin.ofConst 1)).andThen fun _ =>
  (bitCircuit inp.prev).andThen fun _ =>
  (G.guard (Lin.ofConst 1 - zf) inp.depth).mapOut fun _ => zf

/-- The step circuit's fold, with `e = 1 − zf`: the key of the kind that ran last, both slots'
digests, the fold verifier enabled by `e`, and `U' = e · V`. Its results are the two digests'
forms and `U'`. -/
def foldFC (inp : In G) (zf : Lin Q) :
    FormalCircuit Q (List (Lin Q) × List (Lin Q) ×
      LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (pickFC inp.prev inp.keys.light inp.keys.refresh).andThen fun key =>
  (laneAccDigestFC X.params inp.acc).andThen fun dig =>
  (laneAccDigestFC X.params inp.rest).andThen fun dig' =>
  (G.fc (Lin.ofConst 1 - zf) (inp.stmt key) dig inp.π).andThen fun V =>
  (laneAccScaleFC (Lin.ofConst 1 - zf) V).mapOut fun U' => (dig, dig', U')

/-- The step circuit's two state hashes, with `e = 1 − zf`, from the forms `dig` and `dig'` of the
selected and the other slot's digests and the selected slot's next accumulator `U'`: `h_i`; `U'`'s
digest; the other slot's digest, or the initial accumulator's when `e = 0`; the next depths, `0`
when `e = 0`; and `x` with the kind `e · kind`. Its results are `h_i` and `x`. -/
def hashCoreFC (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    FormalCircuit Q (List (Lin Q) × List (Lin Q)) :=
  (stateHashFC X inp.keys inp.iter inp.z0 inp.zi inp.prev inp.depth inp.idle
    (fun j => dig.getD j 0) (fun j => dig'.getD j 0) inp.prev).andThen fun hi =>
  (laneAccDigestFC X.params U').andThen fun dign =>
  (pickFC (Lin.ofConst 1 - zf) (initDigest X) fun j => dig'.getD j 0).andThen fun dign' =>
  (selectCircuit (Lin.ofConst 1 - zf) (G.next inp.depth) 0).andThen fun dn =>
  (selectCircuit (Lin.ofConst 1 - zf) inp.idle 0).andThen fun dn' =>
  (stateHashFC X inp.keys (inp.iter + Lin.ofConst 1) inp.z0 inp.zNext inp.prev dn dn'
    (fun j => dign.getD j 0) dign'
    (Lin.smul (LaneTwoSlotIVC.kindElem kind) (Lin.ofConst 1 - zf))).mapOut fun xo => (hi, xo)

/-- The step circuit's checks on `h_i` and `x`: `z_i = z_0` when `zf ≠ 0`, `u_i`'s output state
`h_i` when `1 − zf ≠ 0`, and the public states `h_i` and `x`. -/
def checksFC (inp : In G) (zf : Lin Q) (hi xo : List (Lin Q)) : FormalCircuit Q Unit :=
  (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).andThen fun _ =>
  (forFC () fun j : Fin X.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.w j)) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.w => eqCircuit (inp.sIn j) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.w => eqCircuit (inp.sOut j) (xo.getD j 0)).mapOut fun _ => ()

/-- The step circuit's state hashes and their checks. Its outputs are `z_{i+1}`, `U'` and `x`. -/
def hashesFC (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) : FormalCircuit Q (Out X) :=
  (hashCoreFC X G inp zf dig dig' U').andThen fun hx =>
  (checksFC X G inp zf hx.1 hx.2).mapOut fun _ => ⟨inp.zNext, U', fun j => hx.2.getD j 0⟩

/-- The two-slot step circuit of `kind` over its fold verifier `G`: the guards, the fold of `u_i`
into the selected slot, and the state hashes. -/
def stepFC (inp : In G) : FormalCircuit Q (Out X) :=
  (guardsFC X G inp).andThen fun zf =>
  (foldFC X G inp zf).andThen fun f =>
  hashesFC X G inp zf f.1 f.2.1 f.2.2

end ProtogaLattice.Exec.Circuit.TwoSlotStep
