import ProtogaLattice.Implementation.FPrime.TwoSlot.Layout
import ProtogaLattice.Implementation.FPrime.TwoSlot.RStep
import ProtogaLattice.Spec.Accumulation.Hash.OnSystem

/-!
# The step circuits of variant R as CCS data, and their layouts

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Each
kind's step circuit of variant R is `rStepFC` over that kind's fold verifier and that kind's
update of the side state, built against the shape `stepShape` and assembled with a block as the
two-slot step circuits are (`Implementation.FPrime.TwoSlot.Layout`). The light circuit's block
is the application's. The refresh circuit runs no application: its block is the rest block.

A circuit's input columns are the two-slot circuit's (`stepInSlot`), then the light and the
refresh kind's side state on 13 columns each, then the columns of its kind's update: none for
the light kind and a certificate for the refresh kind.

Both kinds' certificates are read by one compiled step `Z`, and the variant's compiled step of a
kind is `Z` on that kind's equation system (`CompiledStep.onSystem`) at that kind's tag
(`CompiledStep.withTag`, `kindTag`).

* `haccVal`, `sideState`, `sideVals`: a side state's values on 13 places as a side state, and
  back.
* `rConsts`: the tags of variant R's four hashes and the digests of the empty lists.
* `sideAt`, `rStart`, `rStepOn`, `rRows`, `rEnd`, `kindBlock`, `rBlock`, `rStepIVC`: a kind's
  circuit on its columns, its rows, and the IVC whose circuit of each kind is the link rows,
  that kind's rows and that kind's block: the application's for the light kind and the rest
  block for the refresh kind.
* `rVariant`: **variant R over that IVC**.
* `rWitnessOf`, `rInputVals`, `rInputEnv`, `rCircuitFill`, `rFill`: the application's witness off
  a kind's columns, and the prover's columns.
* `rStepLayout`: **a kind's layout**, which reads the inputs, the side state, the exported
  statement and the outputs off the circuit's columns and writes the prover's, with the columns
  `cols` of the kind's update.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-! ## A side state's values -/

/-- A kind's accumulator digest from its 13 places: absent when the flag is `0`. -/
def haccVal (v : Fin 13 → Fin Q) : Option (Fin 4 → Fin Q) :=
  if sideFlag v = 0 then none else some (sideHacc v)

/-- The side state with the light kind's 13 places `L` and the refresh kind's `R`. -/
def sideState (L R : Fin 13 → Fin Q) : RState Q :=
  ⟨⟨sidePend L, sidePend R⟩, ⟨haccVal L, haccVal R⟩, ⟨sideExp L, sideExp R⟩⟩

/-- A kind's 13 places of a side state: an absent accumulator digest is the flag `0` and
zeros. -/
def sideVals (e : RState Q) (k : CircuitKind) : Fin 13 → Fin Q :=
  sideOf (e.pend.get k) (if (e.hacc.get k).isSome then 1 else 0)
    ((e.hacc.get k).getD fun _ => 0) (e.exp.get k)

/-- A kind's side state on the 13 columns from `c`. -/
def sideAt (c : ℕ) : Fin 13 → Lin Q :=
  fun j => Lin.var (c + j.val)

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)

/-- **The constants of variant R's step circuits** over `X`, for accumulators of `n` elements:
the tags of the pending, accumulator, export and state hashes under DR-018's domain, the pending
digest of the empty list, and each kind's export digest of the empty list. -/
def rConsts (n : ℕ) : RConsts where
  pend := Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params (LaneTwoSlotIVC.VariantR.pendPattern 4)
  acc := Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params (LaneTwoSlotIVC.VariantR.accPattern n)
  exp := Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params LaneTwoSlotIVC.VariantR.expPattern
  state := Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params
    (LaneTwoSlotIVC.VariantR.statePattern X.zw 4)
  pnone := Duplex.digestOf (Duplex.hash Duplex.v1
    (Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params (LaneTwoSlotIVC.VariantR.pendPattern 4))
    (Duplex.flagElem false :: List.replicate (4 + (4 + 4)) 0) 4)
  enone :=
    ⟨Duplex.digestOf (Duplex.hash Duplex.v1
      (Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params LaneTwoSlotIVC.VariantR.expPattern)
      (Duplex.flagElem false :: LaneTwoSlotIVC.kindElem .light :: List.replicate (4 + 12) 0) 4),
    Duplex.digestOf (Duplex.hash Duplex.v1
      (Duplex.tag (q := Q) StackIVC.ivcDomainLabel X.params LaneTwoSlotIVC.VariantR.expPattern)
      (Duplex.flagElem false :: LaneTwoSlotIVC.kindElem .refresh :: List.replicate (4 + 12) 0) 4)⟩

variable {X h8} {kind : CircuitKind}

/-! ## A kind's circuit on its columns -/

/-- The first column past a kind's inputs: the two-slot circuit's, both kinds' side states, and
the columns of the kind's update. -/
def rStart (G : FoldGadget (stepShape X h8) kind) (M : SideGadget) : ℕ :=
  (stepInSlot G).width + 13 + 13 + M.width

/-- A kind's step circuit of variant R on its input columns, built against the shape. -/
def rStepOn (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget) :
    FormalCircuit Q (Out (stepShape X h8) × StmtForms) :=
  rStepFC (stepShape X h8) G T M (inputForms G) (sideAt (stepInSlot G).width)
    (sideAt ((stepInSlot G).width + 13)) (M.forms ((stepInSlot G).width + 13 + 13))

/-- A kind's rows, from the first column past its inputs. -/
def rRows (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget) : List (Row Q) :=
  rows ((rStepOn G T M).main.ops (rStart G M))

/-- The first column past a kind's: its inputs, then its own. -/
def rEnd (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget) : ℕ :=
  (rStepOn G T M).main.next (rStart G M)

variable (X) in
/-- **The block of a kind's circuit**: the application's block for the light kind, and for the
refresh kind the rest block, which has no own column and keeps the state
(`paper/decisions/DR-046-application-free-refresh.md`). -/
def kindBlock (kind : CircuitKind) : Block Q X.zw :=
  match kind with
  | .light => X.app
  | .refresh => Block.rest Q X.zw

omit [Fact (NonSquare Q r)] in
variable (X) in
/-- A kind's block has at most the application's own columns. -/
theorem kindBlock_k_le (kind : CircuitKind) : (kindBlock X kind).k ≤ X.app.k := by
  cases kind
  · exact le_rfl
  · exact Nat.zero_le _

/-- A kind's rows and that kind's block placed on the kind's columns. -/
def rBlock (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget) :
    List (Row Q) :=
  assemble (rRows G T M) (stepZiColumn X) (rEnd G T M) (kindBlock X kind)

variable (X h8) in
/-- `X` at the state width `4` under its seed, with each kind's circuit the link rows, that
kind's rows of variant R and that kind's block, under the lane layouts `lays` with the words
`words`. -/
def rStepIVC (G : ∀ kind, FoldGadget (stepShape X h8) kind) (T : RConsts)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64))
    (words : Slots (List ℕ)) : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  LaneTwoSlotIVC.withRows { X with w := 4, two_w_lt := h8 } X.seed
    ⟨rBlock (G .light) T (Ms .light), rBlock (G .refresh) T (Ms .refresh)⟩ lays words

section Variant

attribute [local instance] fact_five_lt_v1

variable [Fact (TowerNonSquare Q r)] {ν lam l₂ sp tq ρ : ℕ}

variable (X h8) in
/-- **Variant R over the IVC of its step circuits**: each kind's compiled step is `Z` on the
equation system `S kind`, with the kind's element added to the last capacity element of its
transcript's tag (`kindTag`). -/
def rVariant (G : ∀ kind, FoldGadget (stepShape X h8) kind) (T : RConsts)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64))
    (words : Slots (List ℕ))
    (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
    (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂) :
    (rStepIVC X h8 G T Ms lays words).VariantR (Fq4 Q r) 4 ν lam l₂ sp tq ρ :=
  ⟨fun kind => (Z.withTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem kind))).onSystem (S kind), hold⟩

end Variant

/-! ## The prover's columns -/

/-- The step's witness off a kind's columns: `z_{i+1}` from the inputs, then the own columns of
the kind's block from `rEnd`, where `assemble` puts them, and `0` past them. The refresh kind's
block has no own column, so its witness is the rest's. -/
def rWitnessOf (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget)
    (E : Env Q) : Fin X.ww → Fin Q :=
  fun j =>
    if j.val < X.zw + (kindBlock X kind).k then
      E (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + X.zw + j.val))
    else 0

/-- An input and output of the two-slot scheme as the slot's values, with `hin` as the public
input state: `inputVals` with that state. -/
def rInputVals (G : FoldGadget (stepShape X h8) kind) (hin : Fin 4 → Fin Q)
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) :=
  (hin, out.x, inp.key.light, inp.key.refresh,
    Fin.ofNat Q inp.iteration, inp.z0, inp.zi, out.zNext,
    LaneTwoSlotIVC.kindElem (q := Q) inp.running.schedule.previous,
    Fin.ofNat Q inp.running.schedule.activeDepth,
    Fin.ofNat Q (inp.running.schedule.depths.get (otherKind inp.running.schedule.previous)),
    inp.running.active, inp.running.slots.get (otherKind inp.running.schedule.previous),
    inp.fresh.inst.1, inp.fresh.inst.2, G.parse inp.proof)

/-- A kind's input columns: the two-slot inputs' columns `bc`, the side state `e`, and the
columns `mc` of the kind's update. -/
def rInputEnv (G : FoldGadget (stepShape X h8) kind) (bc : ℕ → Fin Q) (e : RState Q)
    (mc : ℕ → Fin Q) : Env Q := fun c =>
  if c < (stepInSlot G).width then bc c
  else if h : c - (stepInSlot G).width < 13 then sideVals e .light ⟨c - (stepInSlot G).width, h⟩
  else if h : c - ((stepInSlot G).width + 13) < 13 then
    sideVals e .refresh ⟨c - ((stepInSlot G).width + 13), h⟩
  else mc (c - ((stepInSlot G).width + 13 + 13))

/-- The prover's columns of a kind's circuit: the input columns, then the circuit's fill. -/
def rCircuitFill (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget)
    (bc : ℕ → Fin Q) (e : RState Q) (mc : ℕ → Fin Q) : Env Q :=
  fill ((rStepOn G T M).main.ops (rStart G M)) (rInputEnv G bc e mc)

/-- The prover's columns of a step: the circuit's, then the own columns of the kind's block from
the witness. -/
def rFill (G : FoldGadget (stepShape X h8) kind) (T : RConsts) (M : SideGadget)
    (bc : ℕ → Fin Q) (e : RState Q) (mc : ℕ → Fin Q) (ω : Fin X.ww → Fin Q) : Env Q :=
  fun c =>
    if c < rEnd G T M then rCircuitFill G T M bc e mc c else
    if h : c - rEnd G T M < (kindBlock X kind).k then
      ω ⟨X.zw + (c - rEnd G T M), show X.zw + _ < X.zw + X.app.k by
        have := kindBlock_k_le X kind
        omega⟩
    else 0

section Layout

attribute [local instance] fact_five_lt_v1

variable [Fact (TowerNonSquare Q r)] {ν lam l₂ sp tq ρ : ℕ}

variable (X h8) in
/-- **A kind's layout in variant R.** It reads the two-slot inputs, the side state, the
application's witness, the exported statement and the two-slot outputs off the circuit's
columns; the side state after the step is the scheme's: the initial one at the base step and the
fold verifier's update otherwise. It writes the prover's columns, with `cols` on the columns of
the kind's update. -/
def rStepLayout (G : ∀ kind, FoldGadget (stepShape X h8) kind) (T : RConsts)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64))
    (words : Slots (List ℕ))
    (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
    (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
    (cols : CircuitKind →
      Protocols.IVC.Input (rVariant X h8 G T Ms lays words Z S hold).types →
      Protocols.IVC.Output (rVariant X h8 G T Ms lays words Z S hold).types → ℕ → Fin Q)
    (kind : CircuitKind) : (rVariant X h8 G T Ms lays words Z S hold).Layout kind where
  read z :=
    let E := circuitEnv z
    let inp := (inputForms (G kind)).eval E
      (rWitnessOf (X := X) (h8 := h8) (G kind) T (Ms kind) E)
    let o := (rStepOn (G kind) T (Ms kind)).main.output (rStart (G kind) (Ms kind))
    let out := o.1.eval (inputForms (G kind)) E
    let e := sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
      fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E
    (⟨inp.key, inp.iteration, inp.z0, inp.zi, (inp.running, e), inp.fresh, inp.witness,
        (inp.proof, o.2.eval E)⟩,
      ⟨fun j => ((inputForms (G kind)).zNext j).eval E,
        (out.runningNext,
          if inp.iteration = 0 then (rVariant X h8 G T Ms lays words Z S hold).init
          else (rVariant X h8 G T Ms lays words Z S hold).next inp.running e inp.fresh
            (o.2.eval E)),
        out.x⟩)
  write inp out :=
    ccsOf (rFill (G kind) T (Ms kind)
      ((stepInSlot (G kind)).coord (rInputVals (G kind)
        ((rVariant X h8 G T Ms lays words Z S hold).stateHash inp.prior)
        ⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
          inp.proof.1⟩
        ⟨out.zNext, out.runningNext.1, out.x⟩))
      inp.running.2 (cols kind inp out) inp.witness)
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

end Layout

end ProtogaLattice.Exec.Circuit.TwoSlotStep
