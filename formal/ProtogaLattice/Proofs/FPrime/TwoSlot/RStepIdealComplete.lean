import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepComplete
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealSound
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import ProtogaLattice.Proofs.Accumulation.Hash.Degree

/-!
# Completeness of the ideal step circuits of variant R for their layouts

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Each kind's ideal step circuit of variant R
(`Proofs.FPrime.TwoSlot.RStepIdealSound`) is complete for its layout in the sense of
`VariantR.StepComplete`, when a refresh circuit's exported statement has an opening: public
inputs and two accumulators whose digests are the statement's three (`StmtOpened`). Every
certificate's statement has one, whatever function checks the certificate. So the ideal circuits
meet the layout hypothesis of `VariantR.ideal_complete` on every function `O`, and the honest
prover of the ideal scheme over them is accepted on every `O`.

* `Opening`, `openVals`, `openOf_reads`: what a statement opens, its values on its columns, and
  that columns that hold them read as it.
* `openStmt`, `StmtOpened`, `stmtOpened_stmt`: the statement that an opening has, a statement
  with an opening, and that a certificate's statement has one.
* `idealRefreshSide_fills`: the ideal refresh update fills its columns from an opening whose
  statement passes the two checks when the update is enabled.
* `idealOpening`, `idealCols`: the opening that the ideal refresh circuit's prover writes, and
  its columns.
* `idealSides_fill`: both kinds' ideal updates fill their columns from that opening.
* `idealStep_complete`: **both kinds' ideal circuits are complete for their layouts** when the
  exported statement has an opening.
* `idealStep_complete_certified`: hence when it is certified on any function `O`.
* `rStepIVC_degree`, `rStep_toSystem_degree_le`: each kind's system has degree at most 7,
  whatever the updates of the side state.
* `idealScheme_complete`: **the honest prover of the ideal scheme over the ideal circuits is
  accepted by the ideal final verifier on every function `O`.**

What this does not give. The ideal refresh circuit hashes what the statement opens, so it is not
complete for a statement with no opening: `VariantR.StepComplete` with nothing asked of the
statement would need a preimage of an arbitrary digest under DR-008's sponge. The prover's
opening is a choice among the statement's openings and not an algorithm. `hE`, that the lane
layout encodes the prover's assignment, is a hypothesis.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## What a statement opens -/

section Opening

variable {r : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

/-- **What a refresh statement opens**: `w` public inputs of `κ` elements, an old accumulator's
instance and a new one's. -/
abbrev Opening (r w d m κ ν : ℕ) [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] : Type :=
  (Fin w → Fin κ → ZMod Q) × AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν ×
    AccInstance (Fin d → ZMod Q) (Fq4 Q r) m κ ν

variable {w d m κ ν : ℕ}

/-- An opening's values on its columns, in the order of `openRaw`. -/
def openVals (o : Opening r w d m κ ν) :=
  ((fun (j : Fin w) (c : Fin κ) => ofZ (o.1 j c)), instVals o.2.1, instVals o.2.2)

/-- **Columns that hold an opening's values read as it.** -/
theorem openOf_reads {c : ℕ} {env : Env Q} {o : Opening r w d m κ ν}
    (h : ∀ j < (openRaw w d m κ ν).width,
      env (c + j) = (openRaw w d m κ ν).coord (openVals o) j) :
    (fun j c' => ((openOf w d m κ ν c).xs j c').eval env) = (fun j c' => ofZ (o.1 j c')) ∧
      (openOf w d m κ ν c).old.read env = o.2.1 ∧ (openOf w d m κ ν c).new.read env = o.2.2 := by
  have hv := (openRaw w d m κ ν).eval_forms (openVals o) c env h
  exact ⟨congrArg (·.1) hv, instOf_read _ _ env (congrArg (·.2.1) hv),
    instOf_read _ _ env (congrArg (·.2.2) hv)⟩

variable {m' κ' k' lam l₂ sp tq ρ : ℕ}
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ)

/-- **The statement that an opening has**: the chain digest of its public inputs and the digests
of its old and its new accumulator. -/
def openStmt (T : RConsts) (o : Opening r Z.fresh.width Z.acc.digest m' κ' ν) : RStmt Q :=
  ⟨chainVal T.pend T.pnone (List.ofFn fun j => List.ofFn fun c => ofZ (o.1 j c)),
    Duplex.digestOf (Duplex.hash Duplex.v1 T.acc ((Z.encAcc o.2.1).map ofZ) 4),
    Duplex.digestOf (Duplex.hash Duplex.v1 T.acc ((Z.encAcc o.2.2).map ofZ) 4)⟩

/-- **A statement has an opening**: its three digests are those of some public inputs, some old
accumulator and some new one. No proof and no function on the sponge's states is named. -/
def StmtOpened (T : RConsts) (S : RStmt Q) : Prop :=
  ∃ o : Opening r Z.fresh.width Z.acc.digest m' κ' ν, openStmt Z T o = S

variable {Z}

/-- **The ideal refresh update fills its columns from an opening**: with the opening's values on
its columns and a statement that passes the update's two checks when `ev ≠ 0`, the update has
its precondition and leaves `refreshMv` of the opening's statement. No certificate is asked. -/
theorem idealRefreshSide_fills (T : RConsts) (hc : TowerCoords Z) {c n : ℕ} {env : Env Q}
    (hcn : c + (openRaw Z.fresh.width Z.acc.digest m' κ' ν).width ≤ n)
    {o : Opening r Z.fresh.width Z.acc.digest m' κ' ν}
    (hcol : ∀ j < (openRaw Z.fresh.width Z.acc.digest m' κ' ν).width,
      env (c + j) = (openRaw Z.fresh.width Z.acc.digest m' κ' ν).coord (openVals o) j)
    {pv ev : Fin Q} {selv : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q}
    (h1 : ev = 0 ∨ (openStmt Z T o).pend = pav)
    (h2 : ev * sideFlag selv = 0 ∨ (openStmt Z T o).old = sideHacc selv) :
    (idealRefreshSide T Z.fresh.width Z.acc.digest m' κ' ν).Fills
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c) n env pv ev selv pav
      (refreshMv T pv selv (openStmt Z T o)) := by
  intro p e sel pa k E hE hp he hsel hpa
  subst hp he hsel hpa
  obtain ⟨hxs', hrd, hnw⟩ := openOf_reads (o := o) (env := E) (c := c)
    fun j hj => (hE _ (by omega)).trans (hcol j hj)
  have hxs : (fun j => List.ofFn fun c' =>
      ((openOf Z.fresh.width Z.acc.digest m' κ' ν c).xs j c').eval E) =
      fun j => List.ofFn fun c' => ofZ (o.1 j c') :=
    funext fun j => congrArg List.ofFn (congrFun hxs' j)
  refine ⟨fun hn hpD heD hselD hpaD => ?_, fun _ hspec => ?_⟩
  · have hD := (openOf_depends Z.fresh.width Z.acc.digest m' κ' ν c).mono (le_trans hcn hn)
    exact refreshCoreFC_pre T hD.1 hD.2.1 hD.2.2 (fun _ _ => trivial) hpD heD hselD hpaD
      (by rw [hxs]; exact h1) (by rw [accInst_map_eval hc, hrd]; exact h2)
      fun _ _ _ _ => trivial
  · obtain ⟨hpend, hold', hnew, ⟨ex, hout, hex⟩, -, -, -⟩ :=
      refreshCoreFC_sound T (openOf Z.fresh.width Z.acc.digest m' κ' ν c).xs
        (openOf Z.fresh.width Z.acc.digest m' κ' ν c).old
        (openOf Z.fresh.width Z.acc.digest m' κ' ν c).new (FormalCircuit.pureFC ()) p e sel pa
        hspec
    rw [hxs] at hpend
    rw [accInst_map_eval hc, hrd] at hold'
    rw [accInst_map_eval hc, hnw] at hnew
    rw [hpend, hold', hnew] at hex
    show (fun j => (((refreshCoreFC T (openOf Z.fresh.width Z.acc.digest m' κ' ν c).xs
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c).old
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c).new (FormalCircuit.pureFC ()) p e sel
      pa).main.output k).1 j).eval E) = _
    rw [hout]
    funext j
    unfold refreshMv sideOf
    split_ifs
    · exact Lin.eval_ofConst _ _
    · exact Lin.eval_ofConst _ _
    · exact congrFun hnew _
    · exact congrFun hex _

variable (Z)

open Classical in
/-- **The opening that the ideal refresh circuit's prover writes** for a statement: one of the
statement's openings when it has one, and otherwise the zero opening. -/
noncomputable def idealOpening (T : RConsts) (S : RStmt Q) :
    Opening r Z.fresh.width Z.acc.digest m' κ' ν :=
  if h : StmtOpened Z T S then Classical.choose h
  else (fun _ _ => 0, ⟨fun _ => 0, ⟨fun _ => 0, 0, fun _ => 0, fun _ => 0, 0⟩⟩,
    ⟨fun _ => 0, ⟨fun _ => 0, 0, fun _ => 0, fun _ => 0, 0⟩⟩)

/-- The written opening has the statement when the statement has an opening. -/
theorem idealOpening_spec {T : RConsts} {S : RStmt Q} (h : StmtOpened Z T S) :
    openStmt Z T (idealOpening Z T S) = S := by
  unfold idealOpening
  rw [dite_eq_left h]
  exact Classical.choose_spec h

end Opening

/-! ## The ideal step circuits are complete -/

section Final

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐈" =>
  idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν
local notation "𝐗" =>
  rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z S hold

/-- **A certificate's statement has an opening**: its public inputs, its first old accumulator
and its new one. -/
theorem stmtOpened_stmt (hX : X.sponge = Duplex.v1) (kind : CircuitKind) (C : 𝐑.Cert kind) :
    StmtOpened Z 𝐓 (𝐑.stmt C) :=
  ⟨(C.1.offSystem.xs, C.1.offSystem.olds ⟨0, hold⟩, C.2.1),
    (r_stmt G 𝐈 lays words Z S hold hX kind C).symm⟩

/-- **The columns of the written opening**, for the columns of a kind's update: the opening
`idealOpening` of the exported statement. The light update has no column. -/
noncomputable def idealCols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q :=
  fun _ inp _ => (openRaw Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν).coord
    (openVals (idealOpening Z 𝐓 inp.proof.2))

/-- **Both kinds' ideal updates fill their columns** from the written opening's columns
`idealCols`, at every input and output that the circuit binds, when a refresh circuit's exported
statement has an opening past the base step. -/
theorem idealSides_fill (hc : TowerCoords Z) (kind : CircuitKind) (inp : Input 𝐑.types)
    (out : Output 𝐑.types) (hb : 𝐑.Binds kind inp out)
    (hchk : kind = .refresh → 0 < inp.iteration → StmtOpened Z 𝐓 inp.proof.2) :
    ∃ mv, (𝐈 kind).Fills ((𝐈 kind).forms ((stepInSlot (G kind)).width + 13 + 13))
        (rStart (G kind) (𝐈 kind))
        (rWriteEnv G 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold) kind inp out)
        (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
        (if inp.iteration = 0 then 0 else 1)
        (sideVals inp.running.2 inp.running.1.schedule.previous)
        (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
          VariantR.pub inp.fresh))) mv ∧
      (0 < inp.iteration → MidFacts 𝐓 kind (fun _ _ => True)
        (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous) 1
        (sideVals inp.running.2 inp.running.1.schedule.previous)
        (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
          VariantR.pub inp.fresh))) mv inp.proof.2) := by
  cases kind with
  | light => exact ⟨_, lightSide_fills _ _ _ _ _ _, fun _ => rfl⟩
  | refresh =>
    have hSt : 0 < inp.iteration →
        openStmt Z 𝐓 (idealOpening Z 𝐓 inp.proof.2) = inp.proof.2 := fun hp =>
      idealOpening_spec Z (hchk rfl hp)
    have hchecks : 0 < inp.iteration → 𝐑.RefreshChecks inp.running inp.fresh inp.proof.2 :=
      fun hp => (hb.2.2 hp).1
    refine ⟨refreshMv 𝐓 (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
      (sideVals inp.running.2 inp.running.1.schedule.previous)
      (openStmt Z 𝐓 (idealOpening Z 𝐓 inp.proof.2)),
      idealRefreshSide_fills 𝐓 hc (c := (stepInSlot (G .refresh)).width + 13 + 13)
        (le_refl _) (fun j _ => rInputEnv_mid _ _ _ _ j) ?_ ?_, fun hp => ?_⟩
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (ite_eq_left h0)
      · refine Or.inr ?_
        exact (congrArg (fun s : RStmt Q => s.pend) (hSt (by omega))).trans (hchecks (by omega)).1
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (by rw [ite_eq_left h0, zero_mul])
      · cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
        | none => exact Or.inl (by rw [sideFlag_sideVals_none hh, mul_zero])
        | some d =>
          refine Or.inr ?_
          exact (congrArg (fun s : RStmt Q => s.old) (hSt (by omega))).trans
            (((hchecks (by omega)).2 d hh).trans (sideHacc_sideVals_some hh).symm)
    · refine ⟨congrArg _ (hSt hp), fun _ => (hchecks hp).1, fun _ hf => ?_, trivial⟩
      cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
      | none =>
        rw [sideFlag_sideVals_none hh] at hf
        exact absurd hf.symm one_ne_zero_Q
      | some d => rw [(hchecks hp).2 d hh, sideHacc_sideVals_some hh]

/-- **Each kind's ideal step circuit of variant R is complete for its layout**
(`VariantR.StepComplete`) when a refresh circuit's exported statement has an opening, with the
written opening's columns `idealCols`: for DR-008's sponge, a cap below `q`, a compiled step
with the tower's coordinates, rows and columns that fit with the block's, and a lane layout that
encodes the prover's assignment of every step. No certificate, no compiled verifier and no
function on the sponge's states is named. -/
theorem idealStep_complete (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (hc : TowerCoords Z)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (𝐗).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold)
          kind).write inp out)) :
    𝐑.StepComplete kind
      (rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold) kind)
      fun _ St => StmtOpened Z 𝐓 St := by
  exact rstep_complete_of G 𝐈 lays words Z S hold hX hcap _ kind
    (fun inp out hb hchk => idealSides_fill X h8 G lays words Z S hold hc kind inp out hb hchk)
    hR hC hE

/-- **Each kind's ideal step circuit is complete for its layout when the exported statement is
certified on `O`, for every function `O` on the sponge's states** (`VariantR.StepComplete` with
`VariantR.Certified O`): a certified statement is a certificate's, which has an opening. This is
the layout hypothesis of `VariantR.ideal_complete`, and no hypothesis here names `O`. -/
theorem idealStep_complete_certified (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (hc : TowerCoords Z) {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (𝐗).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold)
          kind).write inp out)) :
    𝐑.StepComplete kind
      (rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold) kind)
      (𝐑.Certified O) :=
  VariantR.StepComplete.mono 𝐑
    (fun k _ ⟨C, hC', _⟩ => hC' ▸ stmtOpened_stmt X h8 G lays words Z S hold hX k C)
    (idealStep_complete X h8 G lays words Z S hold hX hcap hc kind hR hC hE)

/-! ## The systems' degree -/

omit [Fact (TowerNonSquare Q r)] in
/-- Each kind's step circuit of variant R has degree 7, whatever the updates of the side
state. -/
theorem rStepIVC_degree (T : RConsts) (Ms : CircuitKind → SideGadget) (kind : CircuitKind) :
    ((rStepIVC X h8 G T Ms lays words).cs kind).degree = 7 := by
  cases kind <;> rfl

omit [Fact (TowerNonSquare Q r)] in
/-- **Each kind's equation system of variant R has degree at most 7**, whatever the updates of
the side state: the deployed circuits' systems and the ideal ones'. -/
theorem rStep_toSystem_degree_le (T : RConsts) (Ms : CircuitKind → SideGadget)
    (kind : CircuitKind) :
    ((rStepIVC X h8 G T Ms lays words).cs kind).toSystem.degree ≤ 7 :=
  (rStepIVC_degree X h8 G lays words T Ms kind) ▸ FqCCS.toSystem_degree_le _

/-! ## The ideal scheme over the ideal circuits is complete on every function -/

/-- The equation systems of the ideal step circuits. -/
noncomputable def idealSystems (kind : CircuitKind) :
    EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) :=
  ((𝐗).cs kind).toSystem

end Final

section Scheme

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐈" =>
  idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν
local notation "𝐗" =>
  rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words
local notation "𝐒" => idealSystems X h8 G lays words Z
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z (idealSystems X h8 G lays words Z) hold
local notation "𝐋" =>
  rStepLayout X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z (idealSystems X h8 G lays words Z) hold
    (idealCols X h8 G lays words Z (idealSystems X h8 G lays words Z) hold)

/-- **The honest prover of the ideal scheme of variant R over the ideal step circuits is
accepted by the ideal final verifier on every function `O` on the sponge's states.**

The scheme is variant R over the IVC of the ideal step circuits, whose refresh circuit runs no
compiled verifier, with each kind's compiled step `Z` on that kind's own equation system. Take
the hypotheses of the two-slot IVC's completeness on the lattice, DR-008's sponge, a compiled
step with the tower's coordinates whose code extends a base code `C₀`, of degree at least 7,
with trees of at least `2^ν` leaves and certificates of `cap + 1` step instances, rows and
columns that fit with the block's, and lane layouts that encode the prover's assignments. For
every run on the schedule of fewer than `q` steps and every `O`, the ideal final verifier accepts on
`O` the honest prover's claim with its certificates, at every bound that is at least each kind's
number of refresh folds.

No hypothesis asks a step circuit to be complete, names a certificate that a circuit accepts,
or restricts `O`. -/
theorem idealScheme_complete (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hR : ∀ kind, 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤
      2 ^ (ℓ₀ + ℓ₁))
    (hC : ∀ kind, 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ kind inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (𝐗).LaneEncodes kind ((𝐋 kind).write inp out))
    (hM : 64 ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm Q 64))
    (hCh : ∀ x ∈ negaChallenges Q 64 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, (𝐗).Layout kind)
    (C₀ : RoK.Code.LinearCode (ZMod Q) (2 ^ ℓz) (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend (Fq4 Q r)).onCube) (hdeg : 7 ≤ Z.step.degree)
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hwidth : Z.fresh.width = X.cap + 1) {rt : ℕ}
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (z0 : (𝐗).shape.State)
    (ωs : List (𝐗).shape.Witness) (valid : 𝐑.ScheduledRun base z0 ωs) (short : ωs.length < Q)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    𝐑.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl 𝐑.scheme.step z0,
      𝐑.proveIdeal ((𝐗).prover lat) (𝐑.certifier O C₀) (fun kind => 𝐋 kind) O z0 ωs⟩ :=
  VariantR.ideal_complete 𝐑 (by norm_num [Params.v1Modulus]) (by norm_num [Params.v1Modulus])
    hM hb Ch hCh hT hcap fits lat (fun kind => 𝐋 kind)
    (fun kind => idealStep_complete_certified X h8 G lays words Z 𝐒 hold hX
      (lt_of_le_of_lt hcap (by norm_num [Params.TwoSlot.cap, Params.v1Modulus])) hc O kind
      (hR kind) (hC kind) (hE kind))
    (fun _ => rfl) C₀ (fun _ => hcode)
    (fun kind => (rStep_toSystem_degree_le X h8 G lays words 𝐓 𝐈 kind).trans hdeg)
    (fun _ => hnF) (fun _ => hnA) (fun _ => hwidth) z0 ωs valid short bound hbound

end Scheme

end ProtogaLattice.Exec.Circuit.TwoSlotStep
