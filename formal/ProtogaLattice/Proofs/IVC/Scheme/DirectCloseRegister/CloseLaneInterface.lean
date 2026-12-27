import ProtogaLattice.Proofs.FPrime.TwoSlot.CloseLaneScheme

/-!
# The closing lane in the register of the direct close: what it exposes

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, sections 3 and 9. The
closing lane `closeLaneFC` is one lane of the batch of the compact game
(`VariantR.DirectCloseCompact`). The other lanes of that batch read some of its cells: the
shared step lanes read each pending step's public input and the state hash, and the joint claim
reads the opened leaves and the accumulator's root, `µ` and `x`. This file names those cells and
states what the closing lane's rows give of them. Its only proofs are of what the readouts
are by definition.

A lane's assignment is an `Env Q`, column `c` at `c`. A register reads column `c` from the cell
`addr c` of the packed table, so two lanes share a value by reading one cell.

* `CloseCells`: **the lane's columns that other lanes read**, and the range of its own columns.
* `ClosePublic`: **the lane's public inputs**, which the verifier fixes from its view: the
  statement, both depths, `α`, `τ`, `η` of each accumulator that the statement has, and the
  drawn positions.
* `CloseCells.hashAt`, `sideAt`, `liveAt`, `pubAt`, `pendingAt`, `lastAt`, `lastPubAt`,
  `tailAt`, `rootAt`, `muAt`, `xAt`, `leafAt`: the values on those columns.
* `CloseCells.mem_pendingAt`, `pendingAt_prefix`: **a kind's pending public inputs are those in
  the `pub` cells of the places whose `live` cell is `1`**, and places that hold a list on
  their first places and zeros after hold that list.
* `CloseCells.IdleZero`, `idleZero_of_agree`: **a place with no step holds zeros**: the `pub`
  cells of a place whose bit is `0`, and the `lastPub` cells of a kind that did not run last.
* `CloseLaneExposes`: **what the lane's rows give of those values**, one field an item.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-- **The closing lane's columns that other lanes read**, for `cap` pending places and `tq`
openings a kind, digests of `d` elements and leaves of `w`.

* `hash`: the state hash, which the last step's public input carries as its output half.
* `side`: a kind's 13 places of the side state.
* `live`, `pub`: a pending place's bit and its public input of `4 + 4` elements.
* `root`, `mu`, `x`: the root, the claimed evaluation and the public input of a kind's
  accumulator, an element of `K` on its four coordinates.
* `leaf`: the opened leaf of a query.
* `last`: a kind's bit of the last step, `1` when the last step is of this kind and `0`
  otherwise. It gates the place `cap` of the kind's shared step lane.
* `lastPub`: the last step's public input in the cells of its kind, of `4 + 4` elements.
* `inputs`, `width`: the lane's own columns are `inputs, …, inputs + width − 1`, and every
  column that the lane reads is below `inputs + width`. -/
structure CloseCells (cap tq d w : ℕ) where
  hash : Fin 4 → ℕ
  side : CircuitKind → Fin 13 → ℕ
  live : CircuitKind → Fin cap → ℕ
  pub : CircuitKind → Fin cap → Fin (4 + 4) → ℕ
  root : CircuitKind → Fin d → ℕ
  mu : CircuitKind → Fin 4 → ℕ
  x : CircuitKind → Fin (4 + 4) → Fin 4 → ℕ
  leaf : CircuitKind → Fin tq → Fin w → ℕ
  last : CircuitKind → ℕ
  lastPub : CircuitKind → Fin (4 + 4) → ℕ
  inputs : ℕ
  width : ℕ

/-- **The closing lane's public inputs**: the step count, `z_0`, `z_n`, both slots' depths, for
each kind `α`, `τ` and `η` of its accumulator's claim when the statement has one, and each
query's drawn position. The verifier fixes them from its view; none is a cell of a table. -/
structure ClosePublic (K : Type) (zw m ν tq : ℕ) where
  steps : ℕ
  z0 : Fin zw → Fin Q
  zn : Fin zw → Fin Q
  depths : Slots ℕ
  shown : CircuitKind → Option ((Fin ν → K) × (Fin m → K) × K)
  places : CircuitKind → Fin tq → Fin ν → Bool

namespace CloseCells

variable {cap tq d w : ℕ} (cells : CloseCells cap tq d w) (env : Env Q)

/-- The state hash on the lane's columns. -/
def hashAt : Fin 4 → Fin Q :=
  fun j => env (cells.hash j)

/-- A kind's 13 places of the side state. -/
def sideAt (kind : CircuitKind) : Fin 13 → Fin Q :=
  fun j => env (cells.side kind j)

/-- A pending place's bit. -/
def liveAt (kind : CircuitKind) (j : Fin cap) : Fin Q :=
  env (cells.live kind j)

/-- A pending place's public input. -/
def pubAt (kind : CircuitKind) (j : Fin cap) : Fin (4 + 4) → ZMod Q :=
  fun c => toZ (env (cells.pub kind j c))

/-- **A kind's pending public inputs**: those of the places whose bit is `1`, in order. -/
def pendingAt (kind : CircuitKind) : List (Fin (4 + 4) → ZMod Q) :=
  ((List.ofFn fun j => (cells.liveAt env kind j, cells.pubAt env kind j)).filter
    fun place => place.1 = 1).map (·.2)

/-- A kind's bit of the last step. -/
def lastAt (kind : CircuitKind) : Fin Q :=
  env (cells.last kind)

/-- The last step's public input in the cells of a kind. -/
def lastPubAt (kind : CircuitKind) : Fin (4 + 4) → ZMod Q :=
  fun c => toZ (env (cells.lastPub kind c))

/-- **The public inputs of a kind's steps that no refresh step certified**: its pending public
inputs, and the last step's when the kind's bit of the last step is `1`. -/
def tailAt (kind : CircuitKind) : List (Fin (4 + 4) → ZMod Q) :=
  cells.pendingAt env kind ++ if cells.lastAt env kind = 1 then [cells.lastPubAt env kind] else []

/-- **A place with no step holds zeros**: every `pub` cell of a place whose bit is `0`, and
every `lastPub` cell of a kind whose bit of the last step is `0`. A shared step lane reads such
a place as zeros alone. -/
def IdleZero : Prop :=
  (∀ kind j, cells.liveAt env kind j = 0 → ∀ c, env (cells.pub kind j c) = 0) ∧
    ∀ kind, cells.lastAt env kind = 0 → ∀ c, env (cells.lastPub kind c) = 0

/-- **A kind's pending public inputs are those in the `pub` cells of the places whose `live`
cell is `1`.** -/
theorem mem_pendingAt (kind : CircuitKind) (x : Fin (4 + 4) → ZMod Q) :
    x ∈ cells.pendingAt env kind ↔ ∃ j, cells.liveAt env kind j = 1 ∧ cells.pubAt env kind j = x := by
  unfold pendingAt
  constructor
  · intro member
    obtain ⟨place, live, rfl⟩ := List.mem_map.mp member
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp (List.mem_filter.mp live).1
    exact ⟨j, of_decide_eq_true (List.mem_filter.mp live).2, rfl⟩
  · rintro ⟨j, live, rfl⟩
    exact List.mem_map.mpr ⟨(cells.liveAt env kind j, cells.pubAt env kind j),
      List.mem_filter.mpr ⟨List.mem_ofFn.mpr ⟨j, rfl⟩, decide_eq_true live⟩, rfl⟩

/-- **Places that hold a list on their first places and zeros after hold that list**: with the
bit `1` and a member of `inputs` on each of the first places, and the bit `0` after, a kind's
pending public inputs are `inputs`. -/
theorem pendingAt_prefix (kind : CircuitKind) (inputs : List (Fin (4 + 4) → ZMod Q))
    (short : inputs.length ≤ cap)
    (live : ∀ j : Fin cap, cells.liveAt env kind j = if j.val < inputs.length then 1 else 0)
    (pubs : ∀ j : Fin cap, ∀ at_ : j.val < inputs.length, cells.pubAt env kind j = inputs[j.val]) :
    cells.pendingAt env kind = inputs := by
  have split : (List.ofFn fun j => (cells.liveAt env kind j, cells.pubAt env kind j)) =
      inputs.map (fun x => ((1 : Fin Q), x)) ++
        (List.ofFn fun j : Fin (cap - inputs.length) =>
          ((0 : Fin Q), cells.pubAt env kind ⟨inputs.length + j.val, by omega⟩)) := by
    refine List.ext_getElem (by simp; omega) fun i h₁ h₂ => ?_
    rw [List.length_ofFn] at h₁
    rw [List.getElem_ofFn]
    by_cases hi : i < inputs.length
    · rw [List.getElem_append_left (by rwa [List.length_map]), List.getElem_map,
        live ⟨i, h₁⟩, pubs ⟨i, h₁⟩ hi, ite_eq_left hi]
    · rw [List.getElem_append_right (by rw [List.length_map]; omega), List.getElem_ofFn,
        live ⟨i, h₁⟩, ite_eq_right hi]
      simp only [List.length_map]
      congr 3
      omega
  unfold pendingAt
  rw [split, List.filter_append, List.map_append,
    List.filter_eq_self.mpr (by
      intro place member
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp member
      exact decide_eq_true rfl),
    List.filter_eq_nil_iff.mpr (by
      intro place member
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp member
      rw [decide_eq_true_eq]
      exact fun e => one_ne_zero_Q e.symm),
    List.map_nil, List.append_nil, List.map_map]
  exact List.map_id _

/-- Places with no step hold zeros on an assignment that agrees on the `live`, `pub`, `last`
and `lastPub` cells with one where they do. -/
theorem idleZero_of_agree {env' : Env Q}
    (live : ∀ kind j, env' (cells.live kind j) = env (cells.live kind j))
    (pub : ∀ kind j c, env' (cells.pub kind j c) = env (cells.pub kind j c))
    (last : ∀ kind, env' (cells.last kind) = env (cells.last kind))
    (lastPub : ∀ kind c, env' (cells.lastPub kind c) = env (cells.lastPub kind c))
    (zero : cells.IdleZero env) : cells.IdleZero env' :=
  ⟨fun kind j idle c => by
      rw [pub]
      exact zero.1 kind j ((live kind j).symm.trans idle) c,
    fun kind idle c => by
      rw [lastPub]
      exact zero.2 kind ((last kind).symm.trans idle) c⟩

/-- The root of a kind's accumulator. -/
def rootAt (kind : CircuitKind) : Fin d → ZMod Q :=
  fun i => toZ (env (cells.root kind i))

/-- The element of `K` on four columns, on the basis `1, u, v, u v`. -/
def kAt {r : ℕ} (c : Fin 4 → ℕ) : Fq4 Q r :=
  ⟨⟨env (c 0), env (c 1)⟩, ⟨env (c 2), env (c 3)⟩⟩

/-- The claimed evaluation `µ` of a kind's accumulator. -/
def muAt {r : ℕ} (kind : CircuitKind) : Fq4 Q r :=
  kAt env (cells.mu kind)

/-- The public input `x` of a kind's accumulator. -/
def xAt {r : ℕ} (kind : CircuitKind) : Fin (4 + 4) → Fq4 Q r :=
  fun j => kAt env (cells.x kind j)

/-- The opened leaf of a query. -/
def leafAt (kind : CircuitKind) (k : Fin tq) : Fin w → ZMod Q :=
  fun i => toZ (env (cells.leaf kind k i))

end CloseCells

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8

/-- **What the closing lane's rows give of the cells that other lanes read**, for the variant
`rVariant` on Poseidon2. `Holds P env` says that the lane's rows hold of the assignment `env` at
the public inputs `P`.

* `pending`: each pending place's bit is `0` or `1`, and a kind's pending public inputs
  `pendingAt`, at most `cap` of them, open the pending digest of the kind's side state. A
  shared step lane binds the public input of the step in place `j` to `pubAt kind j` and checks
  it when `liveAt kind j` is `1`.
* `leaves`: each query's leaf `leafAt` opens the root `rootAt` of its kind's accumulator along
  a path of the tree's height to the drawn position. The joint claim binds its symbols to
  these leaves. In the ideal mode the path has the height and the position, and the lane says
  nothing of its hashes.
* `output`: for a step count and depths below `q`, the hash `hashAt` is the scheme's state
  hash of the key, the public step count, `z_0` and `z_n`, and a running instance with the
  public depths and the side state `sideAt`. The last step's public input carries it as its
  output half.
* `accumulator`: a kind whose side state has an accumulator digest has `α`, `τ` and `η` among
  the public inputs, and the digest is the accumulator hash of the instance with the root
  `rootAt`, the claimed evaluation `muAt` and the public input `xAt`.
* `last`: `output`, and of the same running instance: a kind's bit of the last step `lastAt` is
  `1` for the kind that the schedule says ran last and `0` for the other, and the output half
  of that kind's `lastPubAt` is the hash `hashAt`. The place `cap` of a kind's shared step lane
  is gated by `lastAt kind` and reads its public input at `lastPub kind`. -/
structure CloseLaneExposes [mode : CloseMode Z.acc] {cap pq : ℕ}
    (cells : CloseCells cap pq Z.acc.digest Z.acc.width)
    (Holds : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq → Env Q → Prop) : Prop where
  pending : ∀ P env, Holds P env → ∀ kind,
    (∀ j, cells.liveAt env kind j = 0 ∨ cells.liveAt env kind j = 1) ∧
      (cells.pendingAt env kind).length ≤ cap ∧
      chainDigest 𝐑.pendHash (cells.pendingAt env kind) = sidePend (cells.sideAt env kind)
  leaves : ∀ P env, Holds P env → ∀ kind k,
    ∃ path : List (Step Z.acc.Digest Z.acc.arity), path.length = Z.accHeight ∧
      path.map Prod.fst = digits Z.acc.arity Z.accHeight (binEquiv ν (P.places kind k)) ∧
      CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q) (cells.rootAt env kind)
        (cells.leafAt env kind k) path)
  output : ∀ P env, P.steps < Q → (∀ slot, P.depths.get slot < Q) → Holds P env →
    ∃ U : 𝐑.types.Running, U.1.schedule.depths = P.depths ∧
      U.2 = sideState (cells.sideAt env .light) (cells.sideAt env .refresh) ∧
      𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn, U⟩ = cells.hashAt env
  accumulator : ∀ P env, Holds P env → ∀ kind digest,
    haccVal (cells.sideAt env kind) = some digest →
      ∃ shown, P.shown kind = some shown ∧
        𝐑.accHash kind ⟨cells.rootAt env kind,
          ⟨shown.1, cells.muAt env kind, shown.2.1, cells.xAt env kind, shown.2.2⟩⟩ = digest
  last : ∀ P env, P.steps < Q → (∀ slot, P.depths.get slot < Q) → Holds P env →
    ∃ U : 𝐑.types.Running, U.1.schedule.depths = P.depths ∧
      U.2 = sideState (cells.sideAt env .light) (cells.sideAt env .refresh) ∧
      𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn, U⟩ = cells.hashAt env ∧
      (∀ kind, cells.lastAt env kind = if kind = U.1.schedule.previous then 1 else 0) ∧
      (fun j : Fin 4 => ofZ (cells.lastPubAt env U.1.schedule.previous (Fin.natAdd 4 j))) =
        cells.hashAt env

end ProtogaLattice.Exec.Circuit.TwoSlotStep
