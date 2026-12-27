import ProtogaLattice.Proofs.FPrime.TwoSlot.CloseLaneScheme

/-!
# The closing lane in the register of the direct close: what it exposes

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, sections 3 and 9. The
closing lane `closeLaneFC` is one lane of the batch of the compact game
(`VariantR.DirectCloseCompact`). The other lanes of that batch read some of its cells: the
shared step lanes read each pending step's public input and the state hash, and the joint claim
reads the opened leaves and the accumulator's root, `µ` and `x`. This file names those cells and
states what the closing lane's rows give of them. It holds no proof.

A lane's assignment is an `Env Q`, column `c` at `c`. A register reads column `c` from the cell
`addr c` of the packed table, so two lanes share a value by reading one cell.

* `CloseCells`: **the lane's columns that other lanes read**, and the range of its own columns.
* `ClosePublic`: **the lane's public inputs**, which the verifier fixes from its view: the
  statement, both depths, `α`, `τ`, `η` of each accumulator that the statement has, and the
  drawn positions.
* `CloseCells.hashAt`, `sideAt`, `liveAt`, `pubAt`, `pendingAt`, `rootAt`, `muAt`, `xAt`,
  `leafAt`: the values on those columns.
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
  these leaves.
* `output`: for a step count and depths below `q`, the hash `hashAt` is the scheme's state
  hash of the key, the public step count, `z_0` and `z_n`, and a running instance with the
  public depths and the side state `sideAt`. The last step's public input carries it as its
  output half.
* `accumulator`: a kind whose side state has an accumulator digest has `α`, `τ` and `η` among
  the public inputs, and the digest is the accumulator hash of the instance with the root
  `rootAt`, the claimed evaluation `muAt` and the public input `xAt`. -/
structure CloseLaneExposes {cap pq : ℕ}
    (cells : CloseCells cap pq Z.acc.digest Z.acc.width)
    (Holds : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq → Env Q → Prop) : Prop where
  pending : ∀ P env, Holds P env → ∀ kind,
    (∀ j, cells.liveAt env kind j = 0 ∨ cells.liveAt env kind j = 1) ∧
      (cells.pendingAt env kind).length ≤ cap ∧
      chainDigest 𝐑.pendHash (cells.pendingAt env kind) = sidePend (cells.sideAt env kind)
  leaves : ∀ P env, Holds P env → ∀ kind k,
    ∃ path : List (Step Z.acc.Digest Z.acc.arity), path.length = Z.accHeight ∧
      path.map Prod.fst = digits Z.acc.arity Z.accHeight (binEquiv ν (P.places kind k)) ∧
      Z.acc.VerifiesOn (Duplex.poseidonZ Q) (cells.rootAt env kind) (cells.leafAt env kind k)
        path
  output : ∀ P env, P.steps < Q → (∀ slot, P.depths.get slot < Q) → Holds P env →
    ∃ U : 𝐑.types.Running, U.1.schedule.depths = P.depths ∧
      U.2 = sideState (cells.sideAt env .light) (cells.sideAt env .refresh) ∧
      𝐑.scheme.hash ⟨𝐑.scheme.key, P.steps, P.z0, P.zn, U⟩ = cells.hashAt env
  accumulator : ∀ P env, Holds P env → ∀ kind digest,
    haccVal (cells.sideAt env kind) = some digest →
      ∃ shown, P.shown kind = some shown ∧
        𝐑.accHash kind ⟨cells.rootAt env kind,
          ⟨shown.1, cells.muAt env kind, shown.2.1, cells.xAt env kind, shown.2.2⟩⟩ = digest

end ProtogaLattice.Exec.Circuit.TwoSlotStep
