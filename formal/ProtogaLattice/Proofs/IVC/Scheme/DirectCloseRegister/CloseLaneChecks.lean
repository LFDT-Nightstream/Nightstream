import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneRows

/-!
# The closing lane of the register, check by check

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, sections 3 and 9. What
the closing lane of the register checks (`CloseRegisterOpens`), stated on the values in the
lane's cells and in the hashes of the variant `rVariant`. These are the parts of the clear
final verifier `VariantR.DirectCloseAccepts` that the lane is responsible for.

* `closeRunning`, `closeInstance`, `closePath`: the running instance, a kind's accumulator
  instance and a query's path on the lane's columns.
* `CloseCellsOpen`: **the lane's checks on the cells' values**: the state hash opens to the
  running instance and the side state, each pending digest to the public inputs of the places
  with the bit `1`, each accumulator digest to the instance, and each leaf to the root at the
  drawn position.
* `closeState_iff`, `closePend_iff`, `closeAcc_iff`, `closePaths_iff`: one check each.
* `closeRegisterOpens_iff`: **the lane checks exactly `CloseCellsOpen`.** The direction from
  `CloseCellsOpen` is what the honest prover's cells have.
* `closePath_length`, `closePath_digits`: a query's path has the tree's height and goes to the
  drawn position.
* `closeRegister_exposes`, `closeRows_exposes`: **`CloseLaneExposes`**, of `CloseRegisterOpens`
  and of the lane's rows.
* `closeLane_cells`: **binding on the packed table.** When the residuals of the lane's member
  of a direct batch vanish, `CloseCellsOpen` holds of the table's cells.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-- **The pending public inputs on a lane's columns are the live members of its places.** -/
theorem pendingAt_members {cap tq d w : ℕ} (cells : CloseCells cap tq d w) (env : Env Q)
    (kind : CircuitKind) :
    ((cells.pendingAt env kind).map fun x => List.ofFn fun c => ofZ (x c)) =
      liveMembers (List.ofFn fun j =>
        (env (cells.live kind j), List.ofFn fun c => env (cells.pub kind j c))) := by
  unfold CloseCells.pendingAt liveMembers
  rw [List.ofFn_eq_map, List.ofFn_eq_map]
  simp only [List.filter_map, List.map_map]
  exact List.map_congr_left fun j _ => congrArg List.ofFn (funext fun c => ofZ_toZ _)

theorem length_pendingAt_le {cap tq d w : ℕ} (cells : CloseCells cap tq d w) (env : Env Q)
    (kind : CircuitKind) : (cells.pendingAt env kind).length ≤ cap := by
  unfold CloseCells.pendingAt
  rw [List.length_map]
  exact (List.length_filter_le _ _).trans (by rw [List.length_ofFn])

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐈" => closeInputs (cap := cap) (h := Z.accHeight) (tq := pq) (stepShape X h8)
  Z.acc

/-! ## The values on the lane's columns -/

/-- **The running instance on the lane's columns**, with the depths `depths`: the kind that ran
last, both running accumulators and the side state. -/
def closeRunning (depths : Slots ℕ) (env : Env Q) : 𝐑.types.Running :=
  (⟨⟨kindOf (env 𝐁.w), depths⟩,
      ⟨laneAccEval r ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms (𝐁.w + 1)) env,
        laneAccEval r ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms
          (𝐁.w + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t)) env⟩⟩,
    sideState (𝐂.sideAt env .light) (𝐂.sideAt env .refresh))

variable (X h8) in
/-- **A kind's accumulator instance on the lane's columns**, with `α`, `τ` and `η` of the
public inputs, zero for a kind that has none. -/
def closeInstance (shown : Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
    (env : Env Q) (kind : CircuitKind) :
    AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν :=
  ⟨𝐂.rootAt env kind, ⟨(shown.getD (0, 0, 0)).1, 𝐂.muAt env kind, (shown.getD (0, 0, 0)).2.1,
    𝐂.xAt env kind, (shown.getD (0, 0, 0)).2.2⟩⟩

variable (X h8) in
/-- **A query's path on the lane's columns**, to the position `place`. -/
def closePath (env : Env Q) (kind : CircuitKind) (k : Fin pq) (place : Fin ν → Bool) :
    List (Step (Fin Z.acc.digest → ZMod Q) Z.acc.arity) :=
  zOpen env (digits Z.acc.arity Z.accHeight (binEquiv ν place))
    (List.ofFn fun l j c => Lin.var (closeKidColumn 𝐁 Z.acc cap Z.accHeight pq kind k l j c))

/-- **The lane's checks on the cells' values**, at the public inputs `P`.

* Both side states are well formed, the bit of the kind that ran last is `0` or `1`, and the
  hash is the scheme's state hash of the key, the public step count, `z_0` and `z_n`, and the
  running instance `closeRunning`.
* For each kind: every place's bit is `0` or `1`, and the pending digest is the chain digest of
  the public inputs of the places with the bit `1`. An accumulator digest is the accumulator
  hash of `closeInstance`. A kind with no accumulator among the public inputs has the flag
  `0`. Each query's leaf opens the root along `closePath` to the drawn position, in the
  deployed mode alone.
* The light kind's bit of the last step and the bit of the kind that ran last sum to `1`, and
  a kind with the bit `1` of the last step has the hash as the output half of the last public
  input in its cells (`CloseLastOpens`). -/
def CloseCellsOpen [mode : CloseMode Z.acc] (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) : Prop :=
  (SideWf (𝐂.sideAt env .light) ∧ SideWf (𝐂.sideAt env .refresh) ∧
    (env 𝐁.w = 0 ∨ env 𝐁.w = 1) ∧
    𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn,
      closeRunning G Ms lays words Z S hold cap pq P.depths env⟩ = 𝐂.hashAt env) ∧
  (∀ kind,
    ((∀ j, 𝐂.liveAt env kind j = 0 ∨ 𝐂.liveAt env kind j = 1) ∧
      chainDigest 𝐑.pendHash (𝐂.pendingAt env kind) = sidePend (𝐂.sideAt env kind)) ∧
    (∀ digest, haccVal (𝐂.sideAt env kind) = some digest →
      𝐑.accHash kind (closeInstance X h8 Z cap pq (P.shown kind) env kind) = digest) ∧
    (P.shown kind = none → sideFlag (𝐂.sideAt env kind) = 0) ∧
    ∀ k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q) (𝐂.rootAt env kind)
      (𝐂.leafAt env kind k) (closePath X h8 Z cap pq env kind k (P.places kind k)))) ∧
  CloseLastOpens (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc env

/-! ## One check each -/

/-- **The state hash's opening**, for a step count and depths below `q`. -/
theorem closeState_iff (hX : X.sponge = Duplex.v1)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (hsteps : P.steps < Q)
    (hdepths : ∀ slot, P.depths.get slot < Q) (env : Env Q) :
    (𝐈 𝐑.scheme.key P).StateOpens 𝐓 env ↔
      SideWf (𝐂.sideAt env .light) ∧ SideWf (𝐂.sideAt env .refresh) ∧
        (env 𝐁.w = 0 ∨ env 𝐁.w = 1) ∧
        𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn,
          closeRunning G Ms lays words Z S hold cap pq P.depths env⟩ = 𝐂.hashAt env := by
  have light : (fun j => ((𝐈 𝐑.scheme.key P).sides.light j).eval env) = 𝐂.sideAt env .light :=
    funext fun j => closeInputs_side 𝐁 Z.acc 𝐑.scheme.key P .light j env
  have refresh :
      (fun j => ((𝐈 𝐑.scheme.key P).sides.refresh j).eval env) = 𝐂.sideAt env .refresh :=
    funext fun j => closeInputs_side 𝐁 Z.acc 𝐑.scheme.key P .refresh j env
  have prev : (𝐈 𝐑.scheme.key P).prev.eval env = env 𝐁.w := Lin.eval_var _ _
  have hash : (fun j => ((𝐈 𝐑.scheme.key P).hash j).eval env) = 𝐂.hashAt env :=
    funext fun j => Lin.eval_var _ _
  have iter : ((𝐈 𝐑.scheme.key P).iter.eval env).val = P.steps := by
    show ((Lin.ofConst (Fin.ofNat Q P.steps)).eval env).val = _
    rw [Lin.eval_ofConst, Fin.val_ofNat, Nat.mod_eq_of_lt hsteps]
  have depthLight : ((𝐈 𝐑.scheme.key P).depths.light.eval env).val = P.depths.light := by
    show ((Lin.ofConst (Fin.ofNat Q P.depths.light)).eval env).val = _
    rw [Lin.eval_ofConst, Fin.val_ofNat]
    exact Nat.mod_eq_of_lt (hdepths .light)
  have depthRefresh : ((𝐈 𝐑.scheme.key P).depths.refresh.eval env).val = P.depths.refresh := by
    show ((Lin.ofConst (Fin.ofNat Q P.depths.refresh)).eval env).val = _
    rw [Lin.eval_ofConst, Fin.val_ofNat]
    exact Nat.mod_eq_of_lt (hdepths .refresh)
  have keyLight : (fun j => ((𝐈 𝐑.scheme.key P).keys.light j).eval env) =
      𝐑.scheme.key.light := funext fun j => Lin.eval_ofConst _ _
  have keyRefresh : (fun j => ((𝐈 𝐑.scheme.key P).keys.refresh j).eval env) =
      𝐑.scheme.key.refresh := funext fun j => Lin.eval_ofConst _ _
  have z0 : (fun j => ((𝐈 𝐑.scheme.key P).z0 j).eval env) = P.z0 :=
    funext fun j => Lin.eval_ofConst _ _
  have zn : (fun j => ((𝐈 𝐑.scheme.key P).zi j).eval env) = P.zn :=
    funext fun j => Lin.eval_ofConst _ _
  unfold CloseIn.StateOpens
  rw [light, refresh, prev, hash]
  refine and_congr_right fun wfLight => and_congr_right fun wfRefresh =>
    and_congr_right fun _ => ?_
  have value : stateVal 𝐁 𝐓 (𝐈 𝐑.scheme.key P) env =
      𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn,
        closeRunning G Ms lays words Z S hold cap pq P.depths env⟩ := by
    rw [VariantR.scheme_hash, r_stateHash G Ms lays words Z S hold hX]
    unfold stateVal
    rw [map_sideElems, light, refresh, sideElems_eq wfLight wfRefresh, iter, depthLight,
      depthRefresh, keyLight, keyRefresh, z0, zn, prev]
    rfl
  rw [value]
  exact Iff.rfl

/-- **A kind's pending digest opens** to the public inputs of the places with the bit `1`. -/
theorem closePend_iff (hX : X.sponge = Duplex.v1) (env : Env Q) (kind : CircuitKind) :
    PendOpens 𝐓 (𝐂.sideAt env kind) (fun j => env (𝐂.live kind j))
        (fun j c => env (𝐂.pub kind j c)) ↔
      (∀ j, 𝐂.liveAt env kind j = 0 ∨ 𝐂.liveAt env kind j = 1) ∧
        chainDigest 𝐑.pendHash (𝐂.pendingAt env kind) = sidePend (𝐂.sideAt env kind) := by
  unfold PendOpens
  refine and_congr_right fun bits => ?_
  have chain : chainDigest 𝐑.pendHash (𝐂.pendingAt env kind) =
      pendVal 𝐓.pend 𝐓.pnone (List.ofFn fun j =>
        (env (𝐂.live kind j), List.ofFn fun c => env (𝐂.pub kind j c))) := by
    refine (r_chain G Ms lays words Z S hold hX _).trans ?_
    rw [pendVal_eq_chainVal _ _ _ fun place member => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp member
      exact bits j]
    exact congrArg _ (pendingAt_members 𝐂 env kind)
  exact ⟨fun opens => chain.trans opens, fun opens => chain.symm.trans opens⟩

/-- **A kind's accumulator digest opens** to the instance on the lane's columns. -/
theorem closeAcc_iff (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (shown : Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
    (places : Fin pq → Fin ν → Bool) (env : Env Q) (kind : CircuitKind) :
    AccOpens 𝐓 (𝐂.sideAt env kind)
        ((List.ofFn (closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
          places).inst.root ++ (closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind
            shown places).inst.claim.enc).map (·.eval env)) ↔
      ∀ digest, haccVal (𝐂.sideAt env kind) = some digest →
        𝐑.accHash kind (closeInstance X h8 Z cap pq shown env kind) = digest := by
  have read : (closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
      places).inst.read env = closeInstance X h8 Z cap pq shown env kind := by
    unfold AccInstForms.read AccClaimForms.read closeInstance closeKindInputs
    simp only [kConst_eval, kVar_eval, Lin.zval, Lin.eval_var]
    rfl
  rw [accOpens_iff_accHash G Ms lays words Z S hold hX hc kind, read]

/-- The position that the lane reads from a query's constant is the drawn position. -/
theorem closeDraw_val (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (place : Fin ν → Bool) (env : Env Q) :
    ((Lin.ofConst (Fin.ofNat Q (binEquiv ν place).val)).eval env).val % 2 ^ ν =
      (binEquiv ν place).val := by
  have small := (binEquiv ν place).isLt
  rw [Lin.eval_ofConst, Fin.val_ofNat,
    Nat.mod_eq_of_lt (small.trans_le (hleaves.trans hQ.le)), Nat.mod_eq_of_lt small]

/-- **A kind's leaves open** the root at the drawn positions, in the deployed mode. -/
theorem closePaths_iff [mode : CloseMode Z.acc] (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (shown : Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
    (places : Fin pq → Fin ν → Bool) (env : Env Q) (kind : CircuitKind) :
    (∀ k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q)
        (fun i => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
          places).inst.root i).zval env)
        (fun i => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
          places).leaves k i).zval env)
        (zOpen env (digits Z.acc.arity Z.accHeight
          ((((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
            places).draws k).eval env).val % 2 ^ ν))
          (List.ofFn ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
            places).kids k))))) ↔
      ∀ k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q) (𝐂.rootAt env kind)
        (𝐂.leafAt env kind k) (closePath X h8 Z cap pq env kind k (places k))) := by
  refine forall_congr' fun k => ?_
  obtain ⟨_ | _⟩ := mode
  · exact Iff.rfl
  show Z.acc.VerifiesOn _ _ _ _ ↔ Z.acc.VerifiesOn _ _ _ _
  have draw := closeDraw_val Z hQ hleaves (places k) env
  have root : (fun i => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
      places).inst.root i).zval env) = 𝐂.rootAt env kind :=
    funext fun i => congrArg toZ (Lin.eval_var _ _)
  have leaf : (fun i => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind shown
      places).leaves k i).zval env) = 𝐂.leafAt env kind k :=
    funext fun i => congrArg toZ (Lin.eval_var _ _)
  rw [root, leaf]
  show Z.acc.VerifiesOn _ _ _ (zOpen env (digits Z.acc.arity Z.accHeight
    (((Lin.ofConst (Fin.ofNat Q (binEquiv ν (places k)).val)).eval env).val % 2 ^ ν)) _) ↔ _
  rw [draw]
  rfl

/-- A side state's forms are the columns' variables. -/
theorem closeInputs_sides (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) (kind : CircuitKind) :
    (fun j => ((𝐈 key P).sides.get kind j).eval env) = 𝐂.sideAt env kind :=
  funext fun j => closeInputs_side 𝐁 Z.acc key P kind j env

/-- **A kind's part of the lane**, check by check. -/
theorem closeKind_iff [CloseMode Z.acc] (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q)
    (kind : CircuitKind) :
    ((𝐈 key P).kinds.get kind).Opens 𝐓 Z.acc ((𝐈 key P).sides.get kind) env ↔
      ((∀ j, 𝐂.liveAt env kind j = 0 ∨ 𝐂.liveAt env kind j = 1) ∧
        chainDigest 𝐑.pendHash (𝐂.pendingAt env kind) = sidePend (𝐂.sideAt env kind)) ∧
      (∀ digest, haccVal (𝐂.sideAt env kind) = some digest →
        𝐑.accHash kind (closeInstance X h8 Z cap pq (P.shown kind) env kind) = digest) ∧
      ∀ k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q) (𝐂.rootAt env kind)
        (𝐂.leafAt env kind k) (closePath X h8 Z cap pq env kind k (P.places kind k))) := by
  have inputs : (𝐈 key P).kinds.get kind =
      closeKindInputs 𝐁 Z.acc kind (P.shown kind) (P.places kind) := by
    cases kind <;> rfl
  unfold CloseKindIn.Opens
  rw [closeInputs_sides Z cap pq key P env kind, inputs]
  refine and_congr ?_ (and_congr ?_ ?_)
  · have live : (fun j => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind
        (P.shown kind) (P.places kind)).live j).eval env) = fun j => env (𝐂.live kind j) :=
      funext fun j => Lin.eval_var _ _
    have pubs : (fun j c => ((closeKindInputs (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind
        (P.shown kind) (P.places kind)).pubs j c).eval env) =
        fun j c => env (𝐂.pub kind j c) :=
      funext fun j => funext fun c => Lin.eval_var _ _
    rw [live, pubs]
    exact closePend_iff G Ms lays words Z S hold cap pq hX env kind
  · exact closeAcc_iff G Ms lays words Z S hold cap pq hX hc (P.shown kind) (P.places kind) env
      kind
  · exact closePaths_iff Z cap pq hQ hleaves (P.shown kind) (P.places kind) env kind

/-- **The closing lane of the register checks exactly `CloseCellsOpen`**, for a step count and
depths below `q`. From `CloseCellsOpen` to `CloseRegisterOpens` is what the honest prover's
cells have, and `closeLane_complete` extends such a table to one that clears the lane. -/
theorem closeRegisterOpens_iff [CloseMode Z.acc] (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (hsteps : P.steps < Q)
    (hdepths : ∀ slot, P.depths.get slot < Q) (env : Env Q) :
    CloseRegisterOpens (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc 𝐑.scheme.key P env ↔
      CloseCellsOpen G Ms lays words Z S hold cap pq P env := by
  have kinds := closeKind_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves 𝐑.scheme.key P env
  unfold CloseRegisterOpens CloseShownOpens CloseIn.Opens CloseCellsOpen
  rw [closeState_iff G Ms lays words Z S hold cap pq hX P hsteps hdepths env]
  constructor
  · rintro ⟨⟨⟨state, light, refresh⟩, absent⟩, last⟩
    refine ⟨state, fun kind => ?_, last⟩
    have opens := (kinds kind).mp (by cases kind <;> [exact light; exact refresh])
    exact ⟨opens.1, opens.2.1, absent kind, opens.2.2⟩
  · rintro ⟨state, all, last⟩
    exact ⟨⟨⟨state, (kinds .light).mpr ⟨(all .light).1, (all .light).2.1, (all .light).2.2.2⟩,
      (kinds .refresh).mpr ⟨(all .refresh).1, (all .refresh).2.1, (all .refresh).2.2.2⟩⟩,
      fun kind => (all kind).2.2.1⟩, last⟩

/-! ## The paths -/

/-- A query's path has the tree's height. -/
theorem closePath_length (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (env : Env Q)
    (kind : CircuitKind) (k : Fin pq) (place : Fin ν → Bool) :
    (closePath X h8 Z cap pq env kind k place).length = Z.accHeight :=
  (length_zOpen_digits env hleaves place _).1

/-- A query's path goes to the drawn position. -/
theorem closePath_digits (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (env : Env Q)
    (kind : CircuitKind) (k : Fin pq) (place : Fin ν → Bool) :
    (closePath X h8 Z cap pq env kind k place).map Prod.fst =
      digits Z.acc.arity Z.accHeight (binEquiv ν place) :=
  (length_zOpen_digits env hleaves place _).2

/-! ## What the lane exposes -/

/-- **`CloseRegisterOpens` gives what the closing lane exposes.** -/
theorem closeRegister_exposes [CloseMode Z.acc] (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (own : ℕ) :
    CloseLaneExposes G Ms lays words Z S hold
      (closeCells 𝐁 Z.acc cap Z.accHeight pq own)
      (CloseRegisterOpens (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc 𝐑.scheme.key) where
  pending P env opens kind := by
    have kinds := (closeKind_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves 𝐑.scheme.key P
      env kind).mp (by cases kind <;> [exact opens.1.1.2.1; exact opens.1.1.2.2])
    exact ⟨kinds.1.1, length_pendingAt_le _ env kind, kinds.1.2⟩
  leaves P env opens kind k := by
    have kinds := (closeKind_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves 𝐑.scheme.key P
      env kind).mp (by cases kind <;> [exact opens.1.1.2.1; exact opens.1.1.2.2])
    exact ⟨closePath X h8 Z cap pq env kind k (P.places kind k),
      closePath_length Z cap pq hleaves env kind k _,
      closePath_digits Z cap pq hleaves env kind k _, kinds.2.2 k⟩
  output P env hsteps hdepths opens :=
    ⟨closeRunning G Ms lays words Z S hold cap pq P.depths env, rfl, rfl,
      ((closeState_iff G Ms lays words Z S hold cap pq hX P hsteps hdepths env).mp
        opens.1.1.1).2.2.2⟩
  accumulator P env opens kind digest present := by
    have kinds := (closeKind_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves 𝐑.scheme.key P
      env kind).mp (by cases kind <;> [exact opens.1.1.2.1; exact opens.1.1.2.2])
    have present' : haccVal (𝐂.sideAt env kind) = some digest := present
    have flag : sideFlag (𝐂.sideAt env kind) ≠ 0 := fun zero => by
      unfold haccVal at present'
      rw [ite_eq_left zero] at present'
      exact absurd present' (by simp)
    rcases known : P.shown kind with _ | shown
    · exact absurd (opens.1.2 kind known) flag
    · refine ⟨shown, rfl, ?_⟩
      have hash := kinds.2.1 digest present'
      rw [known] at hash
      exact hash
  last P env hsteps hdepths opens := by
    have state := (closeState_iff G Ms lays words Z S hold cap pq hX P hsteps hdepths env).mp
      opens.1.1.1
    obtain ⟨sum, halves⟩ := opens.2
    have bits : ∀ kind, 𝐂.lastAt env kind = if kind = kindOf (env 𝐁.w) then 1 else 0 := by
      intro kind
      rcases state.2.2.1 with zero | one
      · have light : env (𝐂.last .light) = 1 := by
          rw [zero, add_zero] at sum
          exact sum
        rw [zero, kindOf_zero]
        cases kind
        · exact light.trans (ite_eq_left rfl).symm
        · exact zero.trans (ite_eq_right (by simp)).symm
      · have light : env (𝐂.last .light) = 0 := by
          rw [one] at sum
          exact add_eq_right.mp sum
        rw [one, kindOf_one]
        cases kind
        · exact light.trans (ite_eq_right (by simp)).symm
        · exact one.trans (ite_eq_left rfl).symm
    refine ⟨closeRunning G Ms lays words Z S hold cap pq P.depths env, rfl, rfl, state.2.2.2,
      bits, funext fun j => ?_⟩
    have live : 𝐂.lastAt env (kindOf (env 𝐁.w)) ≠ 0 := by
      rw [bits, ite_eq_left rfl]
      exact one_ne_zero_Q
    show ofZ (toZ (env (𝐂.lastPub (kindOf (env 𝐁.w)) (Fin.natAdd 4 j)))) = _
    rw [ofZ_toZ]
    exact (halves _ j).resolve_left live

variable {cap pq} (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The lane's rows give what the closing lane exposes.** -/
theorem closeRows_exposes [CloseMode Z.acc]
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (own : ℕ) :
    CloseLaneExposes G Ms lays words Z S hold
      (closeCells 𝐁 Z.acc cap Z.accHeight pq own)
      fun P env => RowsHold env
        (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 𝐑.scheme.key P) := by
  have exposes := closeRegister_exposes G Ms lays words Z S hold cap pq hX hc hQ hleaves
    own
  have sound := fun (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) =>
    closeRows_sound (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves
      𝐑.scheme.key P (env := env)
  exact ⟨fun P env rows => exposes.pending P env (sound P env rows),
    fun P env rows => exposes.leaves P env (sound P env rows),
    fun P env hsteps hdepths rows => exposes.output P env hsteps hdepths (sound P env rows),
    fun P env rows => exposes.accumulator P env (sound P env rows),
    fun P env hsteps hdepths rows => exposes.last P env hsteps hdepths (sound P env rows)⟩

/-- **Binding on the packed table.** The closing lane is the member `j` of a direct batch, as
in `closeLane_binds`. When the member's residuals vanish on the packed table `W`, the lane's
checks hold of the values in the table's cells at the public inputs. -/
theorem closeLane_cells [CloseMode Z.acc] {E : Type} [Field E] [Algebra (ZMod Q) E] {k eqs : ℕ}
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (hsteps : P.steps < Q)
    (hdepths : ∀ slot, P.depths.get slot < Q) (addr : ℕ → ℕ) (B : DirectBatch E k eqs)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (j : Fin B.members) (slot : Fin 4 → Fin eqs)
    (ccs : B.ccs j = rowGateAt j slot)
    (known : ∀ e i, B.known (j, some (slot e)) i =
      (closeLane (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 𝐑.scheme.key P addr).known e i)
    (weights : ∀ e i x, A (B.run j) (slot e) i x =
      (closeLane (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 𝐑.scheme.key P addr).weights
        e i x)
    (fits : (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 𝐑.scheme.key P).length ≤
      2 ^ B.n) (w : ℕ) (W : ℕ → ZMod Q)
    (clear : ∀ i < 2 ^ B.n, B.residual (B.ccs j)
      (B.columns w (fun x => algebraMap (ZMod Q) E (W x)) A) i = 0) :
    CloseCellsOpen G Ms lays words Z S hold cap pq P
      ((closeLane (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 𝐑.scheme.key P addr).env w
        W) :=
  (closeRegisterOpens_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves P hsteps hdepths _).mp
    (closeLane_binds 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves 𝐑.scheme.key P addr B A j slot ccs known
      weights fits w W clear)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
