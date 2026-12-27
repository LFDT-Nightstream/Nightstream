import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestReads
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete
import Mathlib.LinearAlgebra.Lagrange

/-!
# The honest prover's table past the first refresh has the hypotheses of `accSetup_clears`

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`accSetup_clears` takes a table whose closing-lane input cells open (`CloseCellsOpen`), whose
added rows hold (`accRows`), whose slots hold satisfied steps or zeros, and in which each hosted
accumulator's two tables have `JointClaim` with the symbols on the lane's leaves. Here each is
shown of a table that holds the parts of a claim (`AccReads`).

* `interpolant`, `sysMessage_interpolant`: **the coefficients of a message's interpolant** on
  the nodes `g^j`, when the nodes are distinct.
* `haccVal_sideVals`: a kind's accumulator digest on its 13 places.
* `accRows_hold`: **the added rows hold** of columns whose position cells hold the positions'
  numbers and whose root, `µ` and `x` of a kind with an accumulator are the first table's.
* `accReads_opens`: **the closing lane's input cells open.**
* `accReads_instance`: **the accumulator instance on the lane's columns.**
* `pathKid`, `accReads_path`: **a query's path on the lane's columns is the path whose children
  the cells hold.**
* `accReads_symbol`: **a query's opened symbol on the lane's leaf cells.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## The interpolant of a message -/

section Interpolant

variable {K : Type} [Field K] {k : ℕ}

/-- **The coefficients of the interpolant of a message** on the nodes `g^j`: the polynomial of
degree below `k` with the value `w j` at `g^j`. -/
noncomputable def interpolant (g : K) (w : Fin k → K) : Fin k → K :=
  fun m => (Lagrange.interpolate Finset.univ (fun j : Fin k => g ^ j.val) w).coeff m.val

/-- **A message is the systematic message of its interpolant's coefficients**, when the nodes
`g^j` are distinct. -/
theorem sysMessage_interpolant (g : K) (nodes : Function.Injective fun j : Fin k => g ^ j.val)
    (w : Fin k → K) : sysMessage g (interpolant g w) = w := by
  funext j
  have degree : (Lagrange.interpolate Finset.univ (fun j : Fin k => g ^ j.val) w).natDegree <
      k := by
    by_cases zero : Lagrange.interpolate Finset.univ (fun j : Fin k => g ^ j.val) w = 0
    · rw [zero, Polynomial.natDegree_zero]
      exact j.pos
    · refine (Polynomial.natDegree_lt_iff_degree_lt zero).mpr ?_
      have bound := Lagrange.degree_interpolate_lt (s := Finset.univ) w nodes.injOn
      rwa [Finset.card_univ, Fintype.card_fin] at bound
  unfold sysMessage interpolant
  rw [Fin.sum_univ_eq_sum_range (fun m =>
      (Lagrange.interpolate Finset.univ (fun j : Fin k => g ^ j.val) w).coeff m *
        (g ^ j.val) ^ m) k,
    ← Polynomial.eval_eq_sum_range' degree]
  exact Lagrange.eval_interpolate_at_node w nodes.injOn (Finset.mem_univ j)

end Interpolant

/-- A kind's accumulator digest on the 13 places of a side state. -/
theorem haccVal_sideVals (e : RState Q) (k : CircuitKind) :
    haccVal (sideVals e k) = e.hacc.get k := by
  have whole := congrArg (fun s : RState Q => s.hacc.get k) (sideState_sideVals e)
  cases k <;> exact whole

/-- A cell of a table of `2^wVars` cells on the lane's column. -/
theorem tableEnv_cell {wVars c : ℕ} (W : ℕ → ZMod Q) (inside : c < 2 ^ wVars) :
    tableEnv wVars W c = ofZ (W c) :=
  ite_eq_left inside

/-- **An element of a child of node `l` of a path**, zero past the path's end. -/
def pathKid {a d : ℕ} (P : List (Step (Fin d → ZMod Q) a)) (l : ℕ) (j : Fin a) (c : Fin d) :
    ZMod Q :=
  (P[l]?.map fun node => node.2 j c).getD 0

theorem pathKid_at {a d : ℕ} (P : List (Step (Fin d → ZMod Q) a)) {l : ℕ} (inside : l < P.length)
    (j : Fin a) (c : Fin d) : pathKid P l j c = P[l].2 j c := by
  unfold pathKid
  rw [List.getElem?_eq_getElem inside]
  rfl

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

/-! ## The added rows -/

/-- **The rows that a view adds to the closing lane hold** of columns whose position cells hold
the drawn positions' numbers and whose root, `µ` and `x` of a kind with an accumulator are the
first table's cells. -/
theorem accRows_hold (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (env : Env Q)
    (positions : ∀ kind (k : Fin pq), env (posCell pq pbase kind k.val) =
      Fin.ofNat Q (binEquiv ν (V.places kind (Fin.cast (hq kind).symm k))).val)
    (ties : ∀ kind, (V.accs kind).isSome →
      (∀ i : Fin Z.acc.digest, env (𝐂.root kind i) = env (rootCell ℓz a fbase kind i.val)) ∧
      (∀ b : Fin 4, env (𝐂.mu kind b) = env (headCell ℓz a fbase kind 0 b)) ∧
      ∀ (j : Fin (4 + 4)) (b : Fin 4),
        env (𝐂.x kind j b) = env (headCell ℓz a fbase kind (j.val + 1) b)) :
    RowsHold env (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) := by
  have tied : ∀ kind, (V.accs kind).isSome →
      ∀ row ∈ tieRows X h8 Z cap pq a fbase kind, row.Holds env := by
    intro kind present row member
    obtain ⟨roots, mus, xs⟩ := ties kind present
    rcases List.mem_append.mp member with root | rest
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp root
      exact eqRow_of (roots i)
    · rcases List.mem_append.mp rest with mu | x
      · obtain ⟨b, rfl⟩ := List.mem_ofFn.mp mu
        exact eqRow_of (mus b)
      · obtain ⟨j, -, inner⟩ := List.mem_flatMap.mp x
        obtain ⟨b, rfl⟩ := List.mem_ofFn.mp inner
        exact eqRow_of (xs j b)
  intro row member
  rcases List.mem_append.mp member with position | tie
  · rcases List.mem_append.mp position with light | refresh
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp light
      exact constRow_of (positions .light k)
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp refresh
      exact constRow_of (positions .refresh k)
  · rcases List.mem_append.mp tie with light | refresh
    · split_ifs at light with present
      · exact tied .light present row light
      · exact absurd light List.not_mem_nil
    · split_ifs at refresh with present
      · exact tied .refresh present row refresh
      · exact absurd refresh List.not_mem_nil

section Reads

variable {wVars base pbase : ℕ} {W : ℕ → ZMod Q} {hash : Fin 4 → Fin Q}
  {prev : CircuitKind} {accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)}
  {side : RState Q}
  {pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))}
  {last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)}
  {cells : CircuitKind → KindCells Z.acc Z.accHeight pq}
  {places : CircuitKind → Fin pq → Fin ν → Bool}

/-! ## The lane's checks -/

/-- What the hash rows give follows from what gives it in the deployed mode. -/
theorem CloseMode.Hashed.imp {T : SpongeTree (ZMod Q) 4} [mode : CloseMode T] {A B : Prop}
    (given : CloseMode.Hashed T A) (follows : A → B) : CloseMode.Hashed T B := by
  obtain ⟨_ | _⟩ := mode
  · trivial
  · exact follows given

/-- A fact holds of the hash rows in either mode. -/
theorem CloseMode.Hashed.of {T : SpongeTree (ZMod Q) 4} [mode : CloseMode T] {A : Prop}
    (holds : A) : CloseMode.Hashed T A := by
  obtain ⟨_ | _⟩ := mode
  · trivial
  · exact holds

/-- **The closing lane's input cells open** on a table that holds the parts of a claim whose
last routed input carries the state hash and whose pending routed inputs open the pending
digests, when each accumulator digest is the accumulator hash of the instance on the lane's
columns, a kind with no shown accumulator has no digest, and each query's leaf opens the root
along its path. The last is asked in the deployed mode alone. -/
theorem accReads_opens [CloseMode Z.acc] {n : ℕ} {z0 zn : (𝐑).types.State} {U : (𝐑).types.Running}
    (reads : AccReads X h8 Z cap pq wVars base pbase W
      ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩) U.1.schedule.previous U.1.slots U.2
      pending last cells places)
    (short : ∀ kind, (pending kind).length ≤ cap)
    (out : (𝐑).state.outOf last.1 = (𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩)
    (opened : ∀ kind,
      chainDigest (𝐑).pendHash ((pending kind).map Prod.fst) = U.2.pend.get kind)
    (shown : CircuitKind → Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
    (drawn : CircuitKind → Fin pq → Fin ν → Bool)
    (digests : ∀ kind digest, U.2.hacc.get kind = some digest →
      (𝐑).accHash kind (closeInstance X h8 Z cap pq (shown kind) (tableEnv wVars W) kind) =
        digest)
    (absent : ∀ kind, shown kind = none → U.2.hacc.get kind = none)
    (verifies : ∀ kind k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q)
      (𝐂.rootAt (tableEnv wVars W) kind) (𝐂.leafAt (tableEnv wVars W) kind k)
      (closePath X h8 Z cap pq (tableEnv wVars W) kind k (drawn kind k)))) :
    CloseCellsOpen G Ms lays words Z S hold cap pq
      ⟨n, z0, zn, U.1.schedule.depths, shown, drawn⟩ (tableEnv wVars W) := by
  have running := accReads_running G Ms lays words Z S hold reads
  have sides : ∀ kind, 𝐂.sideAt (tableEnv wVars W) kind = sideVals U.2 kind :=
    fun kind => funext (reads.sides kind)
  have pendings : ∀ kind,
      𝐂.pendingAt (tableEnv wVars W) kind = (pending kind).map Prod.fst := fun kind =>
    𝐂.pendingAt_prefix (tableEnv wVars W) kind _ (by rw [List.length_map]; exact short kind)
      (fun j => by rw [List.length_map]; exact reads.live kind j) fun j at_ => by
        rw [List.length_map] at at_
        rw [List.getElem_map]
        funext c
        change toZ (tableEnv wVars W (𝐂.pub kind j c)) = _
        rw [reads.pub, dite_eq_left at_, toZ_ofZ]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, fun kind => ⟨⟨fun j => ?_, ?_⟩, fun digest held => ?_,
    fun none => ?_, verifies kind⟩, ?_, fun kind j => ?_⟩
  · rw [sides]
    exact sideWf_sideVals U.2 .light
  · rw [sides]
    exact sideWf_sideVals U.2 .refresh
  · rw [reads.bit]
    exact kindElem_bit _
  · change (𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn,
      closeRunning G Ms lays words Z S hold cap pq U.1.schedule.depths (tableEnv wVars W)⟩ = _
    rw [running]
    exact (funext reads.hashed).symm
  · change tableEnv wVars W (𝐂.live kind j) = 0 ∨ tableEnv wVars W (𝐂.live kind j) = 1
    rw [reads.live]
    split_ifs
    · exact Or.inr rfl
    · exact Or.inl rfl
  · rw [pendings, sides, sidePend_sideVals]
    exact opened kind
  · rw [sides, haccVal_sideVals] at held
    exact digests kind digest held
  · rw [sides]
    exact sideFlag_sideVals_none (absent kind none)
  · rw [reads.lastBit, reads.bit]
    cases U.1.schedule.previous
    · rw [ite_eq_left rfl, kindElem_light, add_zero]
    · rw [ite_eq_right (by simp), kindElem_refresh, zero_add]
  · by_cases same : kind = U.1.schedule.previous
    · refine Or.inr ?_
      change tableEnv wVars W (𝐂.lastPub kind (Fin.natAdd 4 j)) = tableEnv wVars W (𝐂.hash j)
      rw [reads.lastPub, ite_eq_left same, reads.hashed]
      exact congrFun out j
    · exact Or.inl ((reads.lastBit kind).trans (ite_eq_right same))

/-- **The accumulator instance on the lane's columns** is the instance whose root, `µ` and `x`
the kind's cells hold, with the shown `α`, `τ` and `η`. -/
theorem accReads_instance
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind)
    (inst : AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν)
    (root : (cells kind).root = inst.root)
    (mu : ∀ b, (cells kind).mu b = inst.claim.μ.coord b)
    (x : ∀ j b, (cells kind).x j b = (inst.claim.x j).coord b) :
    closeInstance X h8 Z cap pq (some (inst.claim.α, inst.claim.τ, inst.claim.η))
      (tableEnv wVars W) kind = inst := by
  have rootAt : 𝐂.rootAt (tableEnv wVars W) kind = inst.root := by
    funext i
    change toZ (tableEnv wVars W (𝐂.root kind i)) = _
    rw [reads.root, toZ_ofZ, root]
  have muAt : 𝐂.muAt (r := r) (tableEnv wVars W) kind = inst.claim.μ :=
    kAt_coords _ _ _ fun b => (reads.mu kind b).trans (mu b)
  have xAt : 𝐂.xAt (r := r) (tableEnv wVars W) kind = inst.claim.x :=
    funext fun j => kAt_coords _ _ _ fun b => (reads.x kind j b).trans (x j b)
  unfold closeInstance
  rw [rootAt, muAt, xAt]
  rfl

/-- **A query's path on the lane's columns** is the path of the tree's height to the query's
position whose children the kind's cells hold. -/
theorem accReads_path
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (k : Fin pq) (place : Fin ν → Bool)
    (P : List (Step (Fin Z.acc.digest → ZMod Q) Z.acc.arity)) (height : P.length = Z.accHeight)
    (runs : P.map Prod.fst = digits Z.acc.arity Z.accHeight (binEquiv ν place))
    (kids : ∀ l j c, (cells kind).kid k l j c = pathKid P l.val j c) :
    closePath X h8 Z cap pq (tableEnv wVars W) kind k place = P := by
  unfold closePath zOpen
  refine (List.zip_of_prod runs ?_).symm
  refine List.ext_getElem (by rw [List.length_map, List.length_map, List.length_ofFn, height])
    fun l h₁ h₂ => ?_
  have inside : l < P.length := by rwa [List.length_map] at h₁
  have level : l < Z.accHeight := lt_of_lt_of_eq inside height
  rw [List.getElem_map, List.getElem_map, List.getElem_ofFn]
  funext j c
  change P[l].2 j c = toZ ((Lin.var (closeKidColumn 𝐁 Z.acc cap Z.accHeight pq kind k
    ⟨l, level⟩ j c)).eval (tableEnv wVars W))
  rw [Lin.eval_var, reads.kid, toZ_ofZ, kids, pathKid_at P inside]

/-- **A query's opened symbol on the lane's leaf cells** is the element of `K` whose
coordinates the kind's cells hold. -/
theorem accReads_symbol (hc : TowerCoords Z)
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (k : Fin pq) (y : Fq4 Q r)
    (leaf : (cells kind).leaf k = Z.coords y) :
    accSymbol X h8 Z cap pq (tableEnv wVars W) kind k = y := by
  refine kAt_coords _ _ _ fun b => ?_
  have narrow : b.val < Z.acc.width := lt_of_lt_of_eq b.isLt hc.width.symm
  unfold leafColumn
  rw [dite_eq_left narrow, reads.leaf, leaf, hc.coords_apply]
  fin_cases b <;> exact ofZ_toZ _

end Reads

end ProtogaLattice.Exec.Circuit.TwoSlotStep
