import ProtogaLattice.Implementation.FPrime.TwoSlot.CCS
import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshGadget

/-!
# The two-slot step circuits as CCS data, and their layouts

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. Each kind's step circuit is
`stepFC` over that kind's fold verifier, built against the shape `stepShape`, whose circuits are
the link rows alone, and assembled with the application's block as the one-slot `F'` is
(`Implementation.FPrime.CCS`).

* `stepInSlot`, `inputForms`: a step circuit's inputs on its first columns.
* `stepShape`, `stepRows`, `stepIVC`: the shape, a kind's rows, and the IVC whose circuit of each
  kind is the link rows, that kind's rows and the application's block.
* `stepLayout`: a kind's layout, which reads the inputs, the application's witness and the outputs
  off the circuit's columns and writes the prover's assignment.
* `step_sound`: each kind's circuit is sound for its layout (`LaneTwoSlotIVC.StepSound`) when its
  rows and the block's fit in `2^{ℓ₀+ℓ₁}`.
* `stepLight`, `stepRefresh`, `stepGadgets`: the light and the refresh fold verifier on the shape,
  and the two as the step circuits' verifiers. `stepGadgets_sound`, `stepLight_sound`,
  `stepRefresh_sound`: with them each kind's circuit is sound for its layout when its rows and the
  block's fit.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)

/-- `X` at the state width `4` with the link rows alone as both step circuits and an empty seed:
the shape the step circuits are built against. -/
def stepShape : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  LaneTwoSlotIVC.withRows { X with w := 4, two_w_lt := h8 } [] ⟨[], []⟩
    ⟨X.lay .light, X.lay .light⟩ ⟨[], []⟩

variable {X h8} {kind : CircuitKind}

/-- A step circuit's inputs on its first columns: the public input and output states, then each
kind's key, `i`, `z_0`, `z_i`, `z_{i+1}`, the bit of the kind that ran last, the selected and the
other slot's depth, the selected and the other slot's accumulator, `u_i`'s commitment and public
state, and the fold's proof. `z_{i+1}` follows `z_i`, so a block's local columns `1, …, 2zw` land
on consecutive columns. -/
def stepInSlot (G : FoldGadget (stepShape X h8) kind) :=
  (linSlot.vec 4).pair ((linSlot.vec 4).pair ((linSlot.vec 4).pair ((linSlot.vec 4).pair
    (linSlot.pair ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair
    (linSlot.pair (linSlot.pair (linSlot.pair ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).pair
    ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).pair ((rSlot.vec κ).pair ((linSlot.vec (4 + 4)).pair
    G.slot))))))))))))))

/-- The input forms: the slot's forms from column `0`. -/
def inputForms (G : FoldGadget (stepShape X h8) kind) : In G :=
  let b := (stepInSlot G).forms 0
  ⟨⟨b.2.2.1, b.2.2.2.1⟩, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, b.1, b.2.1⟩

theorem inputForms_depends (G : FoldGadget (stepShape X h8) kind) :
    (inputForms G).DependsBelow (stepInSlot G).width := by
  have h := (stepInSlot G).depends 0
  rw [zero_add] at h
  exact ⟨fun k j => by cases k <;> [exact h.2.2.1 j; exact h.2.2.2.1 j], h.2.2.2.2.1, h.2.2.2.2.2.1,
    h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, h.1, h.2.1⟩

/-- A kind's step circuit on its input columns, built against the shape. -/
def stepOn (G : FoldGadget (stepShape X h8) kind) : FormalCircuit Q (Out (stepShape X h8)) :=
  stepFC (stepShape X h8) G (inputForms G)

/-- A kind's rows, from the first column past its inputs. -/
def stepRows (G : FoldGadget (stepShape X h8) kind) : List (Row Q) :=
  rows ((stepOn G).main.ops (stepInSlot G).width)

variable (X) in
/-- `z_i`'s first column among a step circuit's inputs, after the public states, both keys, `i`
and `z_0`. `z_{i+1}` follows it. -/
def stepZiColumn : ℕ :=
  4 + 4 + 4 + 4 + 1 + X.zw

/-- The first column past a kind's: its inputs, then its own. -/
def stepEnd (G : FoldGadget (stepShape X h8) kind) : ℕ :=
  (stepOn G).main.next (stepInSlot G).width

/-- A kind's rows and the application's block placed on that kind's columns. -/
def stepBlock (G : FoldGadget (stepShape X h8) kind) : List (Row Q) :=
  assemble (stepRows G) (stepZiColumn X) (stepEnd G) X.app

variable (X h8) in
/-- `X` at the state width `4` under its seed, with each kind's circuit the link rows, that kind's
rows and the application's block, under the lane layouts `lays` with the words `words`. -/
def stepIVC (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) :
    LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  LaneTwoSlotIVC.withRows { X with w := 4, two_w_lt := h8 } X.seed
    ⟨stepBlock (G .light), stepBlock (G .refresh)⟩ lays words

/-- The application's witness off a kind's columns: `z_{i+1}` from the inputs, then the block's
own columns from `stepEnd`, where `assemble` puts them. -/
def witnessOf (G : FoldGadget (stepShape X h8) kind) (E : Env Q) : Fin X.ww → Fin Q :=
  fun j => E (blockColumn X.zw (stepZiColumn X) (stepEnd G) (1 + X.zw + j.val))

/-- The kind that is not `k`. -/
def otherKind : CircuitKind → CircuitKind
  | .light => .refresh
  | .refresh => .light

/-- An input and output as the slot's values: `h_i` and `x` as the public states, `i`, the kind
that ran last and the depths as elements, the selected slot's depth and accumulator before the
other's, and the proof parsed. -/
def inputVals (G : FoldGadget (stepShape X h8) kind)
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) :=
  ((stepShape X h8).stateHash inp.prior, out.x, inp.key.light, inp.key.refresh,
    Fin.ofNat Q inp.iteration, inp.z0, inp.zi, out.zNext,
    LaneTwoSlotIVC.kindElem (q := Q) inp.running.schedule.previous,
    Fin.ofNat Q inp.running.schedule.activeDepth,
    Fin.ofNat Q (inp.running.schedule.depths.get (otherKind inp.running.schedule.previous)),
    inp.running.active, inp.running.slots.get (otherKind inp.running.schedule.previous),
    inp.fresh.inst.1, inp.fresh.inst.2, G.parse inp.proof)

/-- The prover's columns of a kind's circuit: the input's coordinates, then the circuit's fill. -/
def circuitFill (G : FoldGadget (stepShape X h8) kind)
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) : Env Q :=
  fill ((stepOn G).main.ops (stepInSlot G).width) fun j => (stepInSlot G).coord (inputVals G inp out) j

/-- The prover's columns of a step: the circuit's, then the block's own from the witness. -/
def stepFill (G : FoldGadget (stepShape X h8) kind)
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) : Env Q := fun c =>
  if c < stepEnd G then circuitFill G inp out c else
  if h : c - stepEnd G < X.app.k then
    inp.witness ⟨X.zw + (c - stepEnd G), show X.zw + _ < X.zw + X.app.k by omega⟩
  else 0

variable (X h8) in
/-- A kind's layout: read the inputs, the application's witness and the outputs off the circuit's
columns; write the prover's. -/
def stepLayout (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind) :
    (stepIVC X h8 G lays words).Layout kind where
  read z := ((inputForms (G kind)).eval (circuitEnv z) (witnessOf (X := X) (h8 := h8) (G kind) (circuitEnv z)),
    ((stepOn (G kind)).main.output (stepInSlot (G kind)).width).eval (inputForms (G kind))
      (circuitEnv z))
  write inp out := ccsOf (stepFill (G kind) inp out)
  read_priv z z' h := by
    have hc : circuitEnv z = circuitEnv z' := funext fun c => by
      show Poseidon2.zAt z (c + (1 + 4 + 4)) = Poseidon2.zAt z' (c + (1 + 4 + 4))
      unfold Poseidon2.zAt
      split_ifs with hlt
      · exact h _ (by
          show decide (0 < c + (1 + 4 + 4) ∧ c + (1 + 4 + 4) ≤ 4 + 4) = false
          simp)
      · rfl
    simp only [hc]

variable (X h8) in
theorem stepIVC_transition (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) :
    (stepIVC X h8 G lays words).scheme.Transition inp out ↔
      (stepShape X h8).scheme.Transition inp out :=
  LaneTwoSlotIVC.transition_withRows _ _ _ _ _ _ _ _ _ _

variable (X h8) in
theorem stepIVC_stateHash (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (h : Protocols.IVC.HashInput (stepShape X h8).types) :
    (stepIVC X h8 G lays words).stateHash h = (stepShape X h8).stateHash h :=
  LaneTwoSlotIVC.stateHash_withRows _ _ _ _ _ _ _ _ _ _

theorem sIn_eval (G : FoldGadget (stepShape X h8) kind) (env : Env Q) (j : Fin 4) :
    ((inputForms G).sIn j).eval env = env j := by
  show (Lin.var (0 + 1 * j.val)).eval env = env j.val
  rw [Lin.eval_var, zero_add, one_mul]

theorem sOut_eval (G : FoldGadget (stepShape X h8) kind) (env : Env Q) (j : Fin 4) :
    ((inputForms G).sOut j).eval env = env (4 + j) := by
  show (Lin.var (0 + 4 * 1 + 1 * j.val)).eval env = env (4 + j.val)
  rw [Lin.eval_var]
  congr 1
  omega

theorem zi_eval (G : FoldGadget (stepShape X h8) kind) (env : Env Q) (j : Fin X.zw) :
    ((inputForms G).zi j).eval env = env (stepZiColumn X + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + 1 * j.val)).eval env = _
  rw [Lin.eval_var]
  congr 1
  unfold stepZiColumn
  omega

theorem zNext_eval (G : FoldGadget (stepShape X h8) kind) (env : Env Q) (j : Fin X.zw) :
    ((inputForms G).zNext j).eval env = env (stepZiColumn X + X.zw + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + X.zw * 1 + 1 * j.val)).eval
    env = _
  rw [Lin.eval_var]
  congr 1
  unfold stepZiColumn
  omega

/-- On the block's local columns `1, …, zw`, the assembly reads the input `z_i`. -/
theorem block_zi (G : FoldGadget (stepShape X h8) kind) (E : Env Q) :
    (fun j : Fin X.zw => E (blockColumn X.zw (stepZiColumn X) (stepEnd G) (1 + j.val))) =
      fun j => ((inputForms G).zi j).eval E := by
  funext j
  rw [zi_eval, blockColumn_state (by omega)]
  congr 1
  omega

/-- The witness's step is the input `z_{i+1}`. -/
theorem witnessOf_step (G : FoldGadget (stepShape X h8) kind) (z : Fin X.zw → Fin Q)
    (E : Env Q) :
    X.F z (witnessOf G E) = fun j => ((inputForms G).zNext j).eval E := by
  funext j
  show E (blockColumn X.zw (stepZiColumn X) (stepEnd G) (1 + X.zw + j.val)) = _
  rw [zNext_eval, blockColumn_state (by omega)]
  congr 1
  omega

variable (X h8) in
/-- Each kind's step circuit is sound for its layout: an assignment with `1` in column `0` that
satisfies the kind's CCS reads as an input and output of the two-slot augmented transition, with
its public columns `h_i` and `x` and `i + 1 < q`, for every block whose rows fit with the
circuit's. -/
theorem step_sound (hX : X.sponge = Duplex.v1) (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (hR : 4 + 4 + (stepRows (G kind)).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (stepIVC X h8 G lays words).StepSound kind (stepLayout X h8 G lays words kind) := by
  intro z hz1 hsat
  have hz : zAt z 0 = 1 := by
    have h0 : 0 < 2 ^ ℓz := by omega
    rw [zAt, dite_eq_left h0]
    exact hz1 _ rfl
  have hcs : (stepIVC X h8 G lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (stepBlock (G kind)) (2 ^ ℓz) := by
    cases kind <;> rfl
  rw [hcs] at hsat
  obtain ⟨hlink, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [stepBlock, assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [stepBlock, assemble, rowsHold_append] at hrows
  have hA := (stepFC_assumptions (stepShape X h8) (G kind) (inputForms_depends (G kind))).1
  have hspec := (stepOn (G kind)).sound _ (circuitEnv z) hA hrows.1
  have hval := (X.app.rowsHold_place_iff _ (circuitEnv z)).mp hrows.2
  rw [block_zi (G kind)] at hval
  obtain ⟨htr, hsIn, hsOut, hit⟩ := stepFC_sound (stepShape X h8) (G kind) hX _ _ _ hspec
    (witnessOf (X := X) (h8 := h8) (G kind) (circuitEnv z)) hval (witnessOf_step (G kind) _ _)
  refine ⟨(stepIVC_transition X h8 G lays words _ _).mpr htr, funext fun j => ?_,
    funext fun j => ?_, hit⟩
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsOut j)
    refine Eq.trans ?_ (sOut_eval (G kind) (circuitEnv z) j).symm
    show zAt z (4 + j.val + 1) = zAt z (4 + j.val + (1 + 4 + 4))
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hlink _ (by omega),
      Nat.add_comm (4 + j.val)]
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun (stepIVC_stateHash X h8 G lays words _) j).symm
    refine Eq.trans ?_ (congrFun hsIn j)
    refine Eq.trans ?_ (sIn_eval (G kind) (circuitEnv z) j).symm
    show zAt z (j.val + 1) = zAt z (j.val + (1 + 4 + 4))
    rw [show j.val + 1 = 1 + j.val by omega, hlink _ (by omega), Nat.add_comm j.val]

variable (X h8) in
/-- The light fold verifier on the shape, for DR-008's sponge and a cap `2^k`. -/
def stepLight (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q) (hcap : X.cap = 2 ^ k) :
    FoldGadget (stepShape X h8) .light :=
  lightGadget (stepShape X h8) hX rfl hℓ hℓ₂ ht k hk hcap

variable (X h8) in
/-- The refresh fold verifier on the shape, for DR-008's sponge, a cap below `q` and
`K + 1 < 2^32` children. -/
def stepRefresh (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t) (hcap : X.cap < Q) :
    FoldGadget (stepShape X h8) .refresh :=
  refreshGadget (stepShape X h8) hX rfl hℓ hℓ₂ hK ht hcap

variable (X h8) in
/-- Both step circuits' fold verifiers on the shape, for DR-008's sponge, a cap `2^k` and
`K + 1 < 2^32` children: `stepLight` and `stepRefresh`. -/
def stepGadgets (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q) (hcap : X.cap = 2 ^ k) :
    ∀ kind, FoldGadget (stepShape X h8) kind
  | .light => stepLight X h8 hX hℓ hℓ₂ ht k hk hcap
  | .refresh => stepRefresh X h8 hX hℓ hℓ₂ hK ht (hcap ▸ Nat.lt_of_succ_lt hk)

variable (X h8) in
/-- With the light and the refresh fold verifier, each kind's step circuit is sound for its
layout, for every block whose rows fit with the circuit's. -/
theorem stepGadgets_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q)
    (hcap : X.cap = 2 ^ k) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (kind : CircuitKind)
    (hR : 4 + 4 + (stepRows (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap kind)).length +
      X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (stepIVC X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words).StepSound kind
      (stepLayout X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words kind) :=
  step_sound X h8 hX _ lays words kind hR

variable (X h8) in
/-- The light step circuit over `stepLight` is sound for its layout when its rows and the block's
fit in `2^{ℓ₀+ℓ₁}`. -/
theorem stepLight_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32)
    (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q) (hcap : X.cap = 2 ^ k)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (hR : 4 + 4 + (stepRows (stepLight X h8 hX hℓ hℓ₂ ht k hk hcap)).length +
      X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (stepIVC X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words).StepSound .light
      (stepLayout X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words .light) :=
  stepGadgets_sound X h8 hX hℓ hℓ₂ hK ht k hk hcap lays words .light hR

variable (X h8) in
/-- The refresh step circuit over `stepRefresh` is sound for its layout when its rows and the
block's fit in `2^{ℓ₀+ℓ₁}`. -/
theorem stepRefresh_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q)
    (hcap : X.cap = 2 ^ k) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (hR : 4 + 4 + (stepRows (stepRefresh X h8 hX hℓ hℓ₂ hK ht
      (hcap ▸ Nat.lt_of_succ_lt hk))).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (stepIVC X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words).StepSound .refresh
      (stepLayout X h8 (stepGadgets X h8 hX hℓ hℓ₂ hK ht k hk hcap) lays words .refresh) :=
  stepGadgets_sound X h8 hX hℓ hℓ₂ hK ht k hk hcap lays words .refresh hR

end ProtogaLattice.Exec.Circuit.TwoSlotStep
