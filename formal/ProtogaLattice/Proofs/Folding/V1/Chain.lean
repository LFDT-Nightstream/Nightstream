import ProtogaLattice.Proofs.Folding.V1.BootRepair
import ProtogaLattice.Spec.Folding.V1.Schedule

/-!
# Extraction backwards over a schedule

Decision record: `paper/decisions/DR-004-boot-composition.md`. Paper: Section 1.2 (lines 94 and
106–107), Section 5.3 (lines 515–521), Corollary 1 (lines 366–378) and Theorem 3 (lines 719–725)
of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-002's schedules
(`Spec.Folding.V1.Schedule`).

Knowledge soundness of a run is argued backwards from the final accumulator. Each step's extractor
needs accepted outputs at every challenge of its grid, and those outputs are what the extraction of
the later steps returns on each branch. A deterministic prover is therefore a tree (`Tree`): a node
per step, whose children are the continuations at each challenge of that step. The tree's index
`l : List Kind` is the schedule's shape, the same on every branch.

* `Kind.fold`: a range proof on a fresh input, then DR-001's fold with `k = 1` (`Spec.Folding.V1.Step`).
* `Kind.boot`: PGL-Boot on the homogenized accumulator (DR-001 item 8), extracted by rewinding.
* `Kind.bootRP` and `Kind.dfold`: the repaired boot of DR-004. Each of PGL-Boot's `k + 1` digit
  commitments `t_j` is split into `s` sub-digit commitments `t_{j,i}` of base `B_s`, which the
  verifier checks recombine, `∑_{i < s} B_s^i t_{j,i} = t_j` (`recombine`). Each sub-digit gets a
  range proof, and the next `(k + 1)s` steps fold their claims into the accumulator as fresh
  instances (`dfold`). With `s = 1` the range proofs run on the digits themselves. The boot itself
  is not rewound: its input accumulator is reconstructed from the digits recombined from the tight
  sub-digit openings that the `dfold` steps extract (`hboot_reconstruct`). The sub-digit
  commitments still to be folded are the list `pend` that the definitions pass down.

The extractor (`Chain.ext`) rewinds at choices given by a `Strategy`: at each node, any rewinding
pair with distinct coordinates whose gaps have operator norm at most `Z`, as a function of the
challenges so far. `Z = 2T` allows every pair of distinct challenges, so it covers an extractor
whose sibling challenges come at random. At a node, `ext` returns the extracted input witness
and the tight openings of `pend`. The collisions at a node (`Chain.AllZero`, `Chain.CollOK`) are
`relCollision` for fold and boot nodes and `bootRPCollision` for repaired boots, computed from the
witnesses that `ext` returns for the children.

`Chain.extract` proves, by induction on the tree: at every node whose subtrees have only zero
collisions, every collision of the node is `0` or a solution of `MSIS_β` with the node's bound
(`nodeMSIS`); and if every collision of the tree is `0`, the root has a witness in the homogenized
relation with the bounds `chainBound l`, every pending sub-digit commitment has a tight opening, and
every fresh input of a `fold` node has a tight opening that satisfies the constraints.

`chainBound` runs backwards from the final witness `(1, γ_max)`: a fold keeps the slack bound and
adds `TϱB` (`TϱB_d` for a digit fold), a boot maps `(ϱ, γ)` to
`(Z^k ϱ^{k+1}, relBootBound k Z T ϱ γ b)`, and a repaired boot resets to
`(1, B_dig ∑_{j ≤ k} b^j)` with `B_dig = B_d ∑_{i < s} B_s^i` (`Chain.digitBound`). Over folds and boots only, `chainBound_closed` gives
`ϱ = Z^{(k+1)^{n_b} − 1}` and `γ Z^{n_b} ≤ ϱ M^{n_b}(γ_max + n_f T B)` with
`M = Z + 2(kT + ∑_{l=1}^{k} D_l)`, for `n_b` boots and `n_f` folds. Over a schedule of folds and
repaired boots with at most `L` folds in a row, `chainMSIS_repair_le` bounds every node's MSIS
bound by a constant independent of the schedule's length.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

/-- The kind of a step of an extraction chain. -/
inductive Kind
  | fold
  | boot
  | bootRP
  | dfold
  deriving DecidableEq

/-- A deterministic prover over a schedule of shape `l`. A `fold` node carries the fresh
commitment, its range-proof prover and DR-001's messages `F(ρ, δ)` and `G(ρ, δ, α)`, and its
children are the continuations at `(ρ, δ, α, c)`. A `boot` node carries PGL-Boot's message, and
a `bootRP` node also carries the sub-digit commitments, digit by digit. The children of both are
the continuations at `y`. A `dfold` node folds the next pending sub-digit commitment: its range-proof
prover and messages, with children at `(ρ, δ, α, c)`. A `leaf` is the final accumulator's
witness. -/
inductive Tree (R : Type u) [CommRing R] (κ m mRP t k : ℕ) (Path Prover : Type v) :
    List Kind → Type (max u v)
  | leaf (W : RelWit R m) : Tree R κ m mRP t k Path Prover []
  | fold {l : List Kind} (cm : Fin κ → R) (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
      (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
      (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l) :
      Tree R κ m mRP t k Path Prover (.fold :: l)
  | boot {l : List Kind} (msg : BootMsg R κ k)
      (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l) :
      Tree R κ m mRP t k Path Prover (.boot :: l)
  | bootRP {l : List Kind} (msg : BootMsg R κ k) (sub : List (Fin κ → R))
      (next : (Fin k → R) → Tree R κ m mRP t k Path Prover l) :
      Tree R κ m mRP t k Path Prover (.bootRP :: l)
  | dfold {l : List Kind} (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
      (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R)
      (next : (Fin 1 → Path) → R → R → (Fin 1 → R) → Tree R κ m mRP t k Path Prover l) :
      Tree R κ m mRP t k Path Prover (.dfold :: l)

/-- What an extraction chain fixes: the scheme (key, constraints `f` as the fold system, degree,
base, the verifier's digit map, `B`), the norm model, the grid `S` of challenges, the range proofs
for fresh inputs (`V`, tight bound `B`) and for the repaired boot's sub-digits (`Vd`, tight bound
`B_d`), the number `s` of sub-digits per digit and their base `B_s`, and the final witness's bound
`γ_max`. With `s = 1` the range proofs run on PGL-Boot's digits themselves. -/
structure Chain (R : Type u) [CommRing R] (κ m mRP n k : ℕ) (Path Prover : Type v) (nV nD : ℕ) where
  S : Scheme R κ m mRP n k
  N : NormModel R
  grid : Finset R
  V : RangeVerifier R κ m mRP nV Path Prover
  Vd : RangeVerifier R κ m mRP nD Path Prover
  Bd : ℕ
  s : ℕ
  Bs : ℕ
  γmax : ℕ

/-- A challenge of one step: a fold's `(ρ, δ, α, c)` or a boot's `y`. -/
abbrev Chal (R : Type u) (Path : Type v) (k : ℕ) : Type (max u v) :=
  ((Fin 1 → Path) × R × R × (Fin 1 → R)) ⊕ (Fin k → R)

/-- A fold's rewinding choice: the path `ρ_0`, `δ_0`, `α_0` and the pair `c, c'`. -/
structure FoldPick (R : Type u) (Path : Type v) where
  ρ : Fin 1 → Path
  δ : R
  α : R
  c : Fin 1 → R
  c' : Fin 1 → R

/-- An extraction strategy: the rewinding choices at a fold, a digit fold and a boot, as functions
of the challenges sent before the node (latest first). A repaired boot uses the first component
of `boot`, the branch whose digit openings it reconstructs from. -/
structure Strategy (R : Type u) (Path : Type v) (k : ℕ) where
  fold : List (Chal R Path k) → FoldPick R Path
  dfold : List (Chal R Path k) → FoldPick R Path
  boot : List (Chal R Path k) → (Fin k → R) × (Fin k → R)

variable {R : Type u} [CommRing R] {κ m mRP n t k : ℕ} {Path Prover : Type v} {nV nD : ℕ}

/-- A fold's choice is valid: `ρ_0` in the range proof's grid, everything else in `S`, `c ≠ c'`
coordinatewise and the gaps of operator norm at most `Z`. -/
def FoldPick.Valid (N : NormModel R) (grid : Set Path) (S : Finset R) (Z : ℕ)
    (p : FoldPick R Path) : Prop :=
  (∀ j, p.ρ j ∈ grid) ∧ p.δ ∈ S ∧ p.α ∈ S ∧ (∀ j, p.c j ∈ S) ∧ (∀ j, p.c' j ∈ S) ∧
    (∀ j, p.c j ≠ p.c' j) ∧ ∀ j, N.opNorm (p.c j - p.c' j) ≤ Z

/-- Digit `j` recombined from the sub-digit entries `j s, …, j s + s − 1` of `D`:
`∑_{i < s} B_s^i D_{j s + i}`. With `s = 1` it is `D_j`. -/
noncomputable def recombine {M : Type*} [AddCommMonoid M] [Module R M] (Bs s : ℕ) (D : List M)
    (j : ℕ) : M :=
  ∑ i : Fin s, (Bs : R) ^ (i : ℕ) • D.getD (j * s + i) 0

/-- DR-001's output instance after folding the commitment `cm` with the range proof `V`. -/
noncomputable def foldNext {nR : ℕ} (V : RangeVerifier R κ m mRP nR Path Prover)
    (inst : HAccInst R κ mRP t) (cm : Fin κ → R) (rp : Prover) (F : (Fin 1 → Path) → R → Fin t → R)
    (G : (Fin 1 → Path) → R → R → MvPolynomial (Fin 1) R) (ρ : Fin 1 → Path) (δ α : R)
    (c : Fin 1 → R) : HAccInst R κ mRP t :=
  hfoldVerifier (stepFoldInput V ⟨inst, fun _ => cm⟩ (fun _ => rp) ρ) δ α (F ρ δ) (G ρ δ α) c

/-! ## Bounds -/

/-- The bounds `(ϱ, γ)` of the witness extracted for the input of a chain of shape `l`, from the
final witness `(1, γ_max)`. -/
def chainBound (k Z T B Bd Bdig b γmax : ℕ) : List Kind → ℕ × ℕ
  | [] => (1, γmax)
  | .fold :: l => ((chainBound k Z T B Bd Bdig b γmax l).1,
      (chainBound k Z T B Bd Bdig b γmax l).2 + T * (chainBound k Z T B Bd Bdig b γmax l).1 * B)
  | .dfold :: l => ((chainBound k Z T B Bd Bdig b γmax l).1,
      (chainBound k Z T B Bd Bdig b γmax l).2 + T * (chainBound k Z T B Bd Bdig b γmax l).1 * Bd)
  | .boot :: l => (Z ^ k * (chainBound k Z T B Bd Bdig b γmax l).1 ^ (k + 1),
      relBootBound k Z T (chainBound k Z T B Bd Bdig b γmax l).1 (chainBound k Z T B Bd Bdig b γmax l).2 b)
  | .bootRP :: _ => (1, Bdig * ∑ j ∈ range (k + 1), b ^ j)

/-- The MSIS bound of the collisions at a node of kind `x` whose children have shape `l`. -/
def nodeMSIS (k Z T B Bd Bdig b γmax : ℕ) (x : Kind) (l : List Kind) : ℕ :=
  match x with
  | .fold | .dfold => relCollBound 1 Z T (chainBound k Z T B Bd Bdig b γmax l).1
      (chainBound k Z T B Bd Bdig b γmax l).2
  | .boot => relCollBound k Z T (chainBound k Z T B Bd Bdig b γmax l).1
      (chainBound k Z T B Bd Bdig b γmax l).2
  | .bootRP => (chainBound k Z T B Bd Bdig b γmax l).2 +
      (chainBound k Z T B Bd Bdig b γmax l).1 * ((2 * T * k + 1) * Bdig)

/-- The largest MSIS bound over the nodes of a chain of shape `l`. -/
def chainMSIS (k Z T B Bd Bdig b γmax : ℕ) : List Kind → ℕ
  | [] => 0
  | x :: l => max (nodeMSIS k Z T B Bd Bdig b γmax x l) (chainMSIS k Z T B Bd Bdig b γmax l)

theorem nodeMSIS_le_chainMSIS (k Z T B Bd Bdig b γmax : ℕ) (x : Kind) (l : List Kind) :
    nodeMSIS k Z T B Bd Bdig b γmax x l ≤ chainMSIS k Z T B Bd Bdig b γmax (x :: l) :=
  le_max_left _ _

theorem chainMSIS_le_append (k Z T B Bd Bdig b γmax : ℕ) (p l : List Kind) :
    chainMSIS k Z T B Bd Bdig b γmax l ≤ chainMSIS k Z T B Bd Bdig b γmax (p ++ l) := by
  induction p with
  | nil => exact le_rfl
  | cons x p ih => exact ih.trans (le_max_right _ _)

namespace Chain

variable (C : Chain R κ m mRP n k Path Prover nV nD)

/-- The bound `B_d ∑_{i < s} B_s^i` of a digit recombined from tight sub-digits. -/
def digitBound : ℕ := C.Bd * ∑ i ∈ range C.s, C.Bs ^ i

/-- PGL-Boot's output instance at `y`, with the verifier's digits of `x_RP`. -/
noncomputable def bootNext (inst : HAccInst R κ mRP t) (msg : BootMsg R κ k) (y : Fin k → R) :
    HAccInst R κ mRP t :=
  hbootVerifier inst (C.S.xDigits inst.x) msg y

/-- The bounds of `chainBound` for this chain's parameters. -/
def bound (Z T : ℕ) (l : List Kind) : ℕ × ℕ :=
  chainBound k Z T C.S.B C.Bd C.digitBound C.S.b C.γmax l

/-- The verifier accepts the tree on every branch of the grids: at each node the range proofs
accept and the fold's or the boot's checks pass, and the leaf is a witness with slack `1` and
bound `γ_max`. A repaired boot also checks that it sent `(k + 1)s` sub-digit commitments that
recombine into its digit commitments. `pend` lists the sub-digit commitments of the last repaired
boot still to be folded: only `dfold` nodes may run while it is nonempty, and a `dfold` node needs
one. -/
def Accepts : {l : List Kind} → List (Fin κ → R) → HAccInst R κ mRP t →
    Tree R κ m mRP t k Path Prover l → Prop
  | _, pend, inst, .leaf W => pend = [] ∧ W.s = 1 ∧ HAccRel C.N C.S.A C.S.f C.S.d C.γmax 1 inst W
  | _, pend, inst, .fold cm rp F G next => pend = [] ∧
      ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
        (∀ j, c j ∈ C.grid) → (∀ j, C.V.accepts cm rp (ρ j)) ∧ hfoldChecks C.S.d (G ρ δ α) ∧
          Accepts [] (foldNext C.V inst cm rp F G ρ δ α c) (next ρ δ α c)
  | _, pend, inst, .boot msg next => pend = [] ∧ bootChecks C.S.d (C.S.b : R) inst.toAccInst msg ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) → Accepts [] (C.bootNext inst msg y) (next y)
  | _, pend, inst, .bootRP msg sub next => pend = [] ∧
      bootChecks C.S.d (C.S.b : R) inst.toAccInst msg ∧ sub.length = (k + 1) * C.s ∧
      (∀ j : Fin (k + 1), recombine (R := R) C.Bs C.s sub j = msg.cms j) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        Accepts sub (C.bootNext inst msg y) (next y)
  | _, pend, inst, .dfold rp F G next =>
      match pend with
      | [] => False
      | cm :: rest => ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) → (∀ j, C.Vd.accepts cm rp (ρ j)) ∧
            hfoldChecks C.S.d (G ρ δ α) ∧
            Accepts rest (foldNext C.Vd inst cm rp F G ρ δ α c) (next ρ δ α c)

/-- The extractor. At a node it returns the extracted witness for the node's input accumulator
and the extracted openings of the pending sub-digit commitments, from what it returns for the
children. A fold or digit fold rewinds its `c` at the strategy's choice: `w̄_0 = w(c) − c w̄_1` with
the slack `σ(c)` of the main branch, and a digit fold adds its fresh opening `w̄_1` to the list. A
boot rewinds `y`: `∑_j b^j w̄_j` with the slack `σ(y) ∏_i ζ_i`. A repaired boot recombines the
sub-digit openings of its main branch into digits `ŵ_j` and returns `(∑_j b^j ŵ_j, 1)`. -/
noncomputable def ext (st : Strategy R Path k) : {l : List Kind} → List (Chal R Path k) →
    List (Fin κ → R) → HAccInst R κ mRP t → Tree R κ m mRP t k Path Prover l →
    RelWit R m × List (Fin m → R)
  | _, _, _, _, .leaf W => (W, [])
  | _, h, _, inst, .fold cm rp F G next =>
      let p := st.fold h
      let W : (Fin 1 → R) → RelWit R m := fun c =>
        (ext st (.inl (p.ρ, p.δ, p.α, c) :: h) [] (foldNext C.V inst cm rp F G p.ρ p.δ p.α c)
          (next p.ρ p.δ p.α c)).1
      (⟨relExtract W p.c p.c' 0, (W p.c).s⟩, [])
  | _, h, _, inst, .boot msg next =>
      let p := st.boot h
      let W : (Fin k → R) → RelWit R m := fun y =>
        (ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1
      (⟨∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • bootExtract (fun y => (W y).w) p.1 p.2 j,
        relSlack W p.1 p.2⟩, [])
  | _, h, _, inst, .bootRP msg sub next =>
      let y₀ := (st.boot h).1
      let D := (ext st (.inr y₀ :: h) sub (C.bootNext inst msg y₀) (next y₀)).2
      (⟨∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • recombine (R := R) C.Bs C.s D j, 1⟩, [])
  | _, h, pend, inst, .dfold rp F G next =>
      match pend with
      | [] => (⟨0, 1⟩, [])
      | cm :: rest =>
        let p := st.dfold h
        let X : (Fin 1 → R) → RelWit R m × List (Fin m → R) := fun c =>
          ext st (.inl (p.ρ, p.δ, p.α, c) :: h) rest (foldNext C.Vd inst cm rp F G p.ρ p.δ p.α c)
            (next p.ρ p.δ p.α c)
        (⟨relExtract (fun c => (X c).1) p.c p.c' 0, (X p.c).1.s⟩,
          relExtract (fun c => (X c).1) p.c p.c' (0 : Fin 1).succ :: (X p.c).2)

/-- Every collision of the tree is `0`, at every node of every branch of the grids. -/
def AllZero (st : Strategy R Path k) : {l : List Kind} → List (Chal R Path k) →
    List (Fin κ → R) → HAccInst R κ mRP t → Tree R κ m mRP t k Path Prover l → Prop
  | _, _, _, _, .leaf _ => True
  | _, h, _, inst, .fold cm rp F G next =>
      ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
        (∀ j, c j ∈ C.grid) →
        relCollision (fun c => (C.ext st (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h)
            [] (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
            (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c (st.fold h).c' c
          (C.ext st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
            (next ρ δ α c)).1 = 0 ∧
        AllZero st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c) (next ρ δ α c)
  | _, h, _, inst, .boot msg next =>
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        relCollision (fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1)
          (st.boot h).1 (st.boot h).2 y
          (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1 = 0 ∧
        AllZero st (.inr y :: h) [] (C.bootNext inst msg y) (next y)
  | _, h, _, inst, .bootRP msg sub next =>
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        bootRPCollision (fun y => (C.ext st (.inr y :: h) sub
            (C.bootNext inst msg y) (next y)).1)
          (fun j => recombine (R := R) C.Bs C.s (C.ext st (.inr (st.boot h).1 :: h) sub
            (C.bootNext inst msg (st.boot h).1) (next (st.boot h).1)).2 j) y = 0 ∧
        AllZero st (.inr y :: h) sub (C.bootNext inst msg y) (next y)
  | _, h, pend, inst, .dfold rp F G next =>
      match pend with
      | [] => True
      | cm :: rest => ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
          relCollision (fun c => (C.ext st
              (.inl ((st.dfold h).ρ, (st.dfold h).δ, (st.dfold h).α, c) :: h) rest
              (foldNext C.Vd inst cm rp F G (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)
              (next (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)).1) (st.dfold h).c
              (st.dfold h).c' c
            (C.ext st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
              (next ρ δ α c)).1 = 0 ∧
          AllZero st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
            (next ρ δ α c)

/-- At every node whose subtrees have only zero collisions, every collision of the node is `0` or
a solution of `MSIS_β` with `β = nodeMSIS` of the node. -/
def CollOK (st : Strategy R Path k) (Z T : ℕ) : {l : List Kind} → List (Chal R Path k) →
    List (Fin κ → R) → HAccInst R κ mRP t → Tree R κ m mRP t k Path Prover l → Prop
  | _, _, _, _, .leaf _ => True
  | _, h, _, inst, .fold (l := l) cm rp F G next =>
      ((∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
          (∀ j, c j ∈ C.grid) →
          C.AllZero st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
            (next ρ δ α c)) →
        ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
          relCollision (fun c => (C.ext st
              (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h) []
              (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
              (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c
              (st.fold h).c' c
            (C.ext st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
              (next ρ δ α c)).1 = 0 ∨
          IsMSISSolution C.N C.S.A (nodeMSIS k Z T C.S.B C.Bd C.digitBound C.S.b C.γmax .fold l)
            (relCollision (fun c => (C.ext st
              (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h) []
              (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
              (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c
              (st.fold h).c' c
            (C.ext st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
              (next ρ δ α c)).1)) ∧
      ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
        (∀ j, c j ∈ C.grid) →
        CollOK st Z T (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
          (next ρ δ α c)
  | _, h, _, inst, .boot (l := l) msg next =>
      ((∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          C.AllZero st (.inr y :: h) [] (C.bootNext inst msg y) (next y)) →
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          relCollision (fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1)
            (st.boot h).1 (st.boot h).2 y
            (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1 = 0 ∨
          IsMSISSolution C.N C.S.A (nodeMSIS k Z T C.S.B C.Bd C.digitBound C.S.b C.γmax .boot l)
            (relCollision (fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y)
              (next y)).1) (st.boot h).1 (st.boot h).2 y
              (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1)) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        CollOK st Z T (.inr y :: h) [] (C.bootNext inst msg y) (next y)
  | _, h, _, inst, .bootRP (l := l) msg sub next =>
      ((∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          C.AllZero st (.inr y :: h) sub (C.bootNext inst msg y) (next y)) →
        ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
          bootRPCollision (fun y => (C.ext st (.inr y :: h) sub
              (C.bootNext inst msg y) (next y)).1)
            (fun j => recombine (R := R) C.Bs C.s (C.ext st (.inr (st.boot h).1 :: h) sub
            (C.bootNext inst msg (st.boot h).1) (next (st.boot h).1)).2 j) y = 0 ∨
          IsMSISSolution C.N C.S.A (nodeMSIS k Z T C.S.B C.Bd C.digitBound C.S.b C.γmax .bootRP l)
            (bootRPCollision (fun y => (C.ext st (.inr y :: h) sub
              (C.bootNext inst msg y) (next y)).1)
              (fun j => recombine (R := R) C.Bs C.s (C.ext st (.inr (st.boot h).1 :: h) sub
            (C.bootNext inst msg (st.boot h).1) (next (st.boot h).1)).2 j) y)) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        CollOK st Z T (.inr y :: h) sub (C.bootNext inst msg y) (next y)
  | _, h, pend, inst, .dfold (l := l) rp F G next =>
      match pend with
      | [] => True
      | cm :: rest =>
        ((∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
            ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
            C.AllZero st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
              (next ρ δ α c)) →
          ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
            ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
            relCollision (fun c => (C.ext st
                (.inl ((st.dfold h).ρ, (st.dfold h).δ, (st.dfold h).α, c) :: h) rest
                (foldNext C.Vd inst cm rp F G (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)
                (next (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)).1) (st.dfold h).c
                (st.dfold h).c' c
              (C.ext st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
                (next ρ δ α c)).1 = 0 ∨
            IsMSISSolution C.N C.S.A (nodeMSIS k Z T C.S.B C.Bd C.digitBound C.S.b C.γmax .dfold l)
              (relCollision (fun c => (C.ext st
                (.inl ((st.dfold h).ρ, (st.dfold h).δ, (st.dfold h).α, c) :: h) rest
                (foldNext C.Vd inst cm rp F G (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)
                (next (st.dfold h).ρ (st.dfold h).δ (st.dfold h).α c)).1) (st.dfold h).c
                (st.dfold h).c' c
              (C.ext st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
                (next ρ δ α c)).1)) ∧
        ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
          CollOK st Z T (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
            (next ρ δ α c)

/-- Every fresh input of a `fold` node, on every branch, has the extracted opening `w̄_1`, tight
with bound `B`, satisfying every constraint row at its `x_RP`. -/
def FreshOK (st : Strategy R Path k) : {l : List Kind} → List (Chal R Path k) →
    List (Fin κ → R) → HAccInst R κ mRP t → Tree R κ m mRP t k Path Prover l → Prop
  | _, _, _, _, .leaf _ => True
  | _, h, _, inst, .fold cm rp F G next =>
      (C.S.A *ᵥ relExtract (fun c => (C.ext st
          (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h) []
          (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
          (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c (st.fold h).c'
          (0 : Fin 1).succ = cm ∧
        C.N.vecNorm (relExtract (fun c => (C.ext st
          (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h) []
          (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
          (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c (st.fold h).c'
          (0 : Fin 1).succ) ≤ C.S.B ∧
        ∀ i, eval (Sum.elim (C.V.xRP cm rp ((st.fold h).ρ 0)) (relExtract (fun c => (C.ext st
          (.inl ((st.fold h).ρ, (st.fold h).δ, (st.fold h).α, c) :: h) []
          (foldNext C.V inst cm rp F G (st.fold h).ρ (st.fold h).δ (st.fold h).α c)
          (next (st.fold h).ρ (st.fold h).δ (st.fold h).α c)).1) (st.fold h).c (st.fold h).c'
          (0 : Fin 1).succ)) (C.S.f i) = 0) ∧
      ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid, ∀ c : Fin 1 → R,
        (∀ j, c j ∈ C.grid) →
        FreshOK st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
          (next ρ δ α c)
  | _, h, _, inst, .boot msg next =>
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        FreshOK st (.inr y :: h) [] (C.bootNext inst msg y) (next y)
  | _, h, _, inst, .bootRP msg sub next =>
      ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        FreshOK st (.inr y :: h) sub (C.bootNext inst msg y) (next y)
  | _, h, pend, inst, .dfold rp F G next =>
      match pend with
      | [] => True
      | cm :: rest => ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid, ∀ α ∈ C.grid,
          ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
          FreshOK st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
            (next ρ δ α c)

/-- A strategy is valid for gap bound `Z`: every fold and digit-fold choice is valid for its range
proof's grid, and every boot choice has coordinates in `S`, distinct, with gaps of operator norm at
most `Z`. -/
def ValidStrategy (Z : ℕ) (st : Strategy R Path k) : Prop :=
  (∀ h, (st.fold h).Valid C.N C.V.grid C.grid Z) ∧ (∀ h, (st.dfold h).Valid C.N C.Vd.grid C.grid Z) ∧
    ∀ h, (∀ j, (st.boot h).1 j ∈ C.grid) ∧ (∀ j, (st.boot h).2 j ∈ C.grid) ∧
      (∀ j, (st.boot h).1 j ≠ (st.boot h).2 j) ∧
      ∀ j, C.N.opNorm ((st.boot h).1 j - (st.boot h).2 j) ≤ Z

end Chain

/-- Entries of two lists related entrywise are related at every index of the second. -/
theorem forall₂_getD {α β : Type*} {P : α → β → Prop} {l : List α} {l' : List β} (d : α)
    (d' : β) (h : List.Forall₂ P l l') {i : ℕ} (hi : i < l'.length) :
    P (l.getD i d) (l'.getD i d') := by
  obtain ⟨hlen, hget⟩ := List.forall₂_iff_get.mp h
  have hi' : i < l.length := hlen ▸ hi
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi', Option.getD_some,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  simpa using hget i hi' hi

/-- Tight openings of the sub-digit commitments recombine into openings of the recombined
commitments, with norm at most `B_d ∑_{i < s} B_s^i`. -/
theorem recombine_open {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {Bd Bs s : ℕ}
    {D : List (Fin m → R)} {sub : List (Fin κ → R)}
    (hD : List.Forall₂ (fun w cm => A *ᵥ w = cm ∧ N.vecNorm w ≤ Bd) D sub)
    (hlen : sub.length = (k + 1) * s) (j : Fin (k + 1)) :
    A *ᵥ recombine (R := R) Bs s D j = recombine (R := R) Bs s sub j ∧
      N.vecNorm (recombine (R := R) Bs s D j) ≤ Bd * ∑ i ∈ range s, Bs ^ i := by
  have hi : ∀ i : Fin s, (j : ℕ) * s + i < sub.length := fun i => by
    rw [hlen]
    calc (j : ℕ) * s + i < (j : ℕ) * s + s := Nat.add_lt_add_left i.isLt _
      _ = ((j : ℕ) + 1) * s := by ring
      _ ≤ (k + 1) * s := Nat.mul_le_mul_right _ j.isLt
  have hP := fun i : Fin s => forall₂_getD 0 0 hD (hi i)
  refine ⟨?_, ?_⟩
  · rw [recombine, recombine, mulVec_sum_smul]
    exact sum_congr rfl fun i _ => by rw [(hP i).1]
  · refine (vecNorm_sum_le _ _).trans ?_
    calc ∑ i : Fin s, N.vecNorm ((Bs : R) ^ (i : ℕ) • D.getD ((j : ℕ) * s + i) 0)
        ≤ ∑ i : Fin s, Bs ^ (i : ℕ) * Bd := sum_le_sum fun i _ => by
          rw [← Nat.cast_pow]
          exact (vecNorm_natCast_smul_le _ _).trans (Nat.mul_le_mul_left _ (hP i).2)
      _ = Bd * ∑ i ∈ range s, Bs ^ i := by
          rw [Fin.sum_univ_eq_sum_range (fun i => Bs ^ i * Bd), ← sum_mul, mul_comm]

namespace Chain

variable (C : Chain R κ m mRP n k Path Prover nV nD)

/-- Extraction backwards over a schedule. Let `S ⊆ C` with `d < |S|` and `2^t − 1 < |S|`,
`2 ≤ d`, `n ≤ 2^t`, `deg f_i ≤ d`, `T ≥ 1`, let the range proofs make openings tight with bounds
`B` and `B_d` from every relaxed bound and slack (as Π_NC does, `ncCoeff_sound`), let the verifier's
digit map reassemble every `x_RP`, and let the strategy be valid for the gap bound `Z`. For every
tree accepted from `(pend, inst)`, by induction on the tree:

* `CollOK`: at every node whose subtrees have only zero collisions, every collision of the node is
  `0` or a solution of `MSIS_{nodeMSIS}`;
* if every collision is `0` (`AllZero`), the extracted witness has a unit slack and lies in the
  homogenized relation with the bounds `chainBound l`, the extracted digit openings open `pend`
  with norm at most `B_d`, and every fresh input of a `fold` node has a tight opening satisfying the
  constraints (`FreshOK`). -/
theorem extract (Ch : ChallengeSet C.N) (hSC : C.grid ⊆ Ch.C) (hT1 : 1 ≤ Ch.T)
    (hd : 2 ≤ C.S.d) (hcard : C.S.d < C.grid.card) (hcardt : 2 ^ t - 1 < C.grid.card)
    (hn : n ≤ 2 ^ t) (hdeg : ∀ i, (C.S.f i).totalDegree ≤ C.S.d)
    (hV : ∀ Bext ϱ, RangeTight C.N C.S.A C.S.f C.V C.S.B Bext ϱ)
    (hVd : ∀ Bext ϱ, RangeTight C.N C.S.A C.S.f C.Vd C.Bd Bext ϱ)
    (hxd : ∀ x, ∑ j : Fin (k + 1), (C.S.b : R) ^ (j : ℕ) • C.S.xDigits x j = x)
    {Z : ℕ} {st : Strategy R Path k} (hst : C.ValidStrategy Z st) :
    ∀ {l : List Kind} (tr : Tree R κ m mRP t k Path Prover l) (h : List (Chal R Path k))
      (pend : List (Fin κ → R)) (inst : HAccInst R κ mRP t), C.Accepts pend inst tr →
      C.CollOK st Z Ch.T h pend inst tr ∧
        (C.AllZero st h pend inst tr →
          IsUnit (C.ext st h pend inst tr).1.s ∧
          HAccRel C.N C.S.A C.S.f C.S.d (C.bound Z Ch.T l).2 (C.bound Z Ch.T l).1 inst
            (C.ext st h pend inst tr).1 ∧
          List.Forall₂ (fun w cm => C.S.A *ᵥ w = cm ∧ C.N.vecNorm w ≤ C.Bd)
            (C.ext st h pend inst tr).2 pend ∧
          C.FreshOK st h pend inst tr) := by
  intro l tr
  induction tr with
  | leaf W =>
    intro h pend inst hA
    simp only [Chain.Accepts] at hA
    obtain ⟨rfl, hs, hW⟩ := hA
    simp only [Chain.CollOK, Chain.AllZero, Chain.FreshOK, Chain.ext]
    exact ⟨trivial, fun _ => ⟨hs ▸ isUnit_one, hW, List.Forall₂.nil, trivial⟩⟩
  | fold cm rp F G next ih =>
    rename_i l
    intro h pend inst hA
    simp only [Chain.Accepts] at hA
    obtain ⟨rfl, hacc⟩ := hA
    obtain ⟨hp1, hp2, hp3, hp4, hp5, hp6, hp7⟩ := hst.1 h
    have hch := fun ρ (hρ : ∀ j, ρ j ∈ C.V.grid) δ (hδ : δ ∈ C.grid) α (hα : α ∈ C.grid)
        (c : Fin 1 → R) (hc : ∀ j, c j ∈ C.grid) =>
      ih ρ δ α c (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
        (hacc ρ hρ δ hδ α hα c hc).2.2
    let Wf : (Fin 1 → Path) → R → R → (Fin 1 → R) → RelWit R m := fun ρ δ α c =>
      (C.ext st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
        (next ρ δ α c)).1
    let P : StepProver R m t 1 Path Prover := ⟨fun _ => rp, fun ρ => ⟨F ρ, G ρ, Wf ρ⟩⟩
    have key := fun (hz : ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.V.grid) → ∀ δ ∈ C.grid,
        ∀ α ∈ C.grid, ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
        C.AllZero st (.inl (ρ, δ, α, c) :: h) [] (foldNext C.V inst cm rp F G ρ δ α c)
          (next ρ δ α c)) =>
      step_sound_rel (k := 1) Ch C.V (g := C.S.f)
        (hV (2 * (C.bound Z Ch.T l).1 * (C.bound Z Ch.T l).2) (Z * (C.bound Z Ch.T l).1 ^ 2))
        hSC (by omega) hcard hcardt hn hdeg le_rfl le_rfl (inp := ⟨inst, fun _ => cm⟩) (P := P)
        (fun ρ hρ δ hδ α hα c hc => ⟨(hacc ρ hρ δ hδ α hα c hc).1,
          (hacc ρ hρ δ hδ α hα c hc).2.1, ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).1,
          ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).2.1⟩)
        hp1 hp2 hp3 hp4 hp5 hp6 hp7
    simp only [Chain.CollOK, Chain.AllZero, Chain.FreshOK, Chain.ext]
    refine ⟨⟨fun hz => (key hz).1, fun ρ hρ δ hδ α hα c hc => (hch ρ hρ δ hδ α hα c hc).1⟩,
      fun hzero => ?_⟩
    have hz := fun ρ hρ δ hδ α hα c hc => (hzero ρ hρ δ hδ α hα c hc).2
    obtain ⟨hfr, hu, hW⟩ := (key hz).2 fun ρ hρ δ hδ α hα c hc => (hzero ρ hρ δ hδ α hα c hc).1
    rw [one_mul] at hW
    exact ⟨hu, hW, List.Forall₂.nil, hfr 0,
      fun ρ hρ δ hδ α hα c hc => ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).2.2.2⟩
  | boot msg next ih =>
    rename_i l
    intro h pend inst hA
    simp only [Chain.Accepts] at hA
    obtain ⟨rfl, hchk, hacc⟩ := hA
    obtain ⟨hy, hy', hne, hZ⟩ := hst.2.2 h
    have hch := fun (y : Fin k → R) (hy : ∀ j, y j ∈ C.grid) =>
      ih y (.inr y :: h) [] (C.bootNext inst msg y) (hacc y hy)
    have key := fun (hz : ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        C.AllZero st (.inr y :: h) [] (C.bootNext inst msg y) (next y)) =>
      hboot_extract_rel Ch hSC hd hcard (b := C.S.b) (hxd inst.x) (msg := msg)
        (W := fun y => (C.ext st (.inr y :: h) [] (C.bootNext inst msg y) (next y)).1)
        (fun y hy => ⟨hchk, ((hch y hy).2 (hz y hy)).1, ((hch y hy).2 (hz y hy)).2.1⟩)
        hy hy' hne hZ
    simp only [Chain.CollOK, Chain.AllZero, Chain.FreshOK, Chain.ext]
    refine ⟨⟨fun hz => (key hz).2.2.1, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    exact ⟨(key hz).1, (key hz).2.2.2 fun y hy => (hzero y hy).1, List.Forall₂.nil,
      fun y hy => ((hch y hy).2 (hz y hy)).2.2.2⟩
  | bootRP msg sub next ih =>
    rename_i l
    intro h pend inst hA
    simp only [Chain.Accepts] at hA
    obtain ⟨rfl, hchk, hlen, hrec, hacc⟩ := hA
    obtain ⟨hy₀, -, -, -⟩ := hst.2.2 h
    have hch := fun (y : Fin k → R) (hy : ∀ j, y j ∈ C.grid) =>
      ih y (.inr y :: h) sub (C.bootNext inst msg y) (hacc y hy)
    have key := fun (hz : ∀ y : Fin k → R, (∀ j, y j ∈ C.grid) →
        C.AllZero st (.inr y :: h) sub (C.bootNext inst msg y) (next y)) =>
      hboot_reconstruct Ch hT1 hSC hd hcard (b := C.S.b) (Bd := C.digitBound) (hxd inst.x) hchk
        (wd := fun j => recombine (R := R) C.Bs C.s (C.ext st (.inr (st.boot h).1 :: h) sub
          (C.bootNext inst msg (st.boot h).1) (next (st.boot h).1)).2 j)
        (fun j => by
          obtain ⟨h1, h2⟩ := recombine_open ((hch _ hy₀).2 (hz _ hy₀)).2.2.1 hlen j
          exact ⟨h1.trans (hrec j), h2⟩)
        (W := fun y => (C.ext st (.inr y :: h) sub (C.bootNext inst msg y)
          (next y)).1)
        (fun y hy => ⟨((hch y hy).2 (hz y hy)).1, ((hch y hy).2 (hz y hy)).2.1⟩)
    simp only [Chain.CollOK, Chain.AllZero, Chain.FreshOK, Chain.ext]
    refine ⟨⟨fun hz => (key hz).1, fun y hy => (hch y hy).1⟩, fun hzero => ?_⟩
    have hz := fun y hy => (hzero y hy).2
    exact ⟨isUnit_one, (key hz).2 fun y hy => (hzero y hy).1, List.Forall₂.nil,
      fun y hy => ((hch y hy).2 (hz y hy)).2.2.2⟩
  | dfold rp F G next ih =>
    rename_i l
    intro h pend inst hA
    cases pend with
    | nil => simp only [Chain.Accepts] at hA
    | cons cm rest =>
    simp only [Chain.Accepts] at hA
    obtain ⟨hp1, hp2, hp3, hp4, hp5, hp6, hp7⟩ := hst.2.1 h
    have hch := fun ρ (hρ : ∀ j, ρ j ∈ C.Vd.grid) δ (hδ : δ ∈ C.grid) α (hα : α ∈ C.grid)
        (c : Fin 1 → R) (hc : ∀ j, c j ∈ C.grid) =>
      ih ρ δ α c (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
        (hA ρ hρ δ hδ α hα c hc).2.2
    let Wf : (Fin 1 → Path) → R → R → (Fin 1 → R) → RelWit R m := fun ρ δ α c =>
      (C.ext st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
        (next ρ δ α c)).1
    let P : StepProver R m t 1 Path Prover := ⟨fun _ => rp, fun ρ => ⟨F ρ, G ρ, Wf ρ⟩⟩
    have key := fun (hz : ∀ ρ : Fin 1 → Path, (∀ j, ρ j ∈ C.Vd.grid) → ∀ δ ∈ C.grid,
        ∀ α ∈ C.grid, ∀ c : Fin 1 → R, (∀ j, c j ∈ C.grid) →
        C.AllZero st (.inl (ρ, δ, α, c) :: h) rest (foldNext C.Vd inst cm rp F G ρ δ α c)
          (next ρ δ α c)) =>
      step_sound_rel (k := 1) Ch C.Vd (g := C.S.f)
        (hVd (2 * (C.bound Z Ch.T l).1 * (C.bound Z Ch.T l).2) (Z * (C.bound Z Ch.T l).1 ^ 2))
        hSC (by omega) hcard hcardt hn hdeg le_rfl le_rfl (inp := ⟨inst, fun _ => cm⟩) (P := P)
        (fun ρ hρ δ hδ α hα c hc => ⟨(hA ρ hρ δ hδ α hα c hc).1,
          (hA ρ hρ δ hδ α hα c hc).2.1, ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).1,
          ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).2.1⟩)
        hp1 hp2 hp3 hp4 hp5 hp6 hp7
    simp only [Chain.CollOK, Chain.AllZero, Chain.FreshOK, Chain.ext]
    refine ⟨⟨fun hz => (key hz).1, fun ρ hρ δ hδ α hα c hc => (hch ρ hρ δ hδ α hα c hc).1⟩,
      fun hzero => ?_⟩
    have hz := fun ρ hρ δ hδ α hα c hc => (hzero ρ hρ δ hδ α hα c hc).2
    obtain ⟨hfr, hu, hW⟩ := (key hz).2 fun ρ hρ δ hδ α hα c hc => (hzero ρ hρ δ hδ α hα c hc).1
    rw [one_mul] at hW
    have hmain := (hch _ hp1 _ hp2 _ hp3 _ hp4).2 (hz _ hp1 _ hp2 _ hp3 _ hp4)
    exact ⟨hu, hW, List.Forall₂.cons ⟨(hfr 0).1, (hfr 0).2.1⟩ hmain.2.2.1,
      fun ρ hρ δ hδ α hα c hc => ((hch ρ hρ δ hδ α hα c hc).2 (hz ρ hρ δ hδ α hα c hc)).2.2.2⟩

end Chain

/-! ## Closed forms over folds and boots -/

/-- `M = Z + 2(kT + ∑_{l=1}^{k} D_l)`: a boot maps `γ/ϱ` to at most `(M/Z) γ/ϱ`. -/
def bootGrowth (k Z T b : ℕ) : ℕ := Z + 2 * (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j)

theorem relBootBound_eq {k : ℕ} (hk : 1 ≤ k) (Z T ϱ γ b : ℕ) :
    relBootBound k Z T ϱ γ b = (Z * ϱ) ^ (k - 1) * ϱ * γ * bootGrowth k Z T b := by
  obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  simp only [relBootBound, bootGrowth, Nat.add_sub_cancel, pow_succ]
  ring

theorem le_bootGrowth (k Z T b : ℕ) : Z ≤ bootGrowth k Z T b := Nat.le_add_right _ _

/-- Over folds and boots only, with `n_b` boots and `n_f` folds:
`ϱ = Z^{(k+1)^{n_b} − 1}` and `γ Z^{n_b} ≤ ϱ M^{n_b} (γ_max + n_f T B)`, `M = bootGrowth`. -/
theorem chainBound_closed {k : ℕ} (hk : 1 ≤ k) (Z T B Bd Bdig b γmax : ℕ) :
    ∀ l : List Kind, (∀ x ∈ l, x = .fold ∨ x = .boot) →
      (chainBound k Z T B Bd Bdig b γmax l).1 = Z ^ ((k + 1) ^ l.count .boot - 1) ∧
      (chainBound k Z T B Bd Bdig b γmax l).2 * Z ^ l.count .boot ≤
        (chainBound k Z T B Bd Bdig b γmax l).1 * bootGrowth k Z T b ^ l.count .boot *
          (γmax + l.count .fold * T * B)
  | [], _ => by simp [chainBound]
  | x :: l, hl => by
    obtain ⟨ih1, ih2⟩ :=
      chainBound_closed hk Z T B Bd Bdig b γmax l fun y hy => hl y (List.mem_cons_of_mem _ hy)
    set ϱ := (chainBound k Z T B Bd Bdig b γmax l).1 with hϱ
    set γ := (chainBound k Z T B Bd Bdig b γmax l).2 with hγ
    set M := bootGrowth k Z T b
    rcases hl x List.mem_cons_self with rfl | rfl
    · have hc1 : List.count Kind.boot (Kind.fold :: l) = List.count Kind.boot l := by
        simp
      have hc2 : List.count Kind.fold (Kind.fold :: l) = List.count Kind.fold l + 1 := by
        simp
      rw [hc1, hc2]
      refine ⟨ih1, ?_⟩
      show (γ + T * ϱ * B) * Z ^ List.count Kind.boot l ≤
        ϱ * M ^ List.count Kind.boot l * (γmax + (List.count Kind.fold l + 1) * T * B)
      have hpow : Z ^ List.count Kind.boot l ≤ M ^ List.count Kind.boot l :=
        Nat.pow_le_pow_left (le_bootGrowth k Z T b) _
      have h3 := Nat.mul_le_mul_left (T * ϱ * B) hpow
      nlinarith
    · have hc1 : List.count Kind.boot (Kind.boot :: l) = List.count Kind.boot l + 1 := by
        simp
      have hc2 : List.count Kind.fold (Kind.boot :: l) = List.count Kind.fold l := by
        simp
      rw [hc1, hc2]
      set nb := List.count Kind.boot l
      set X := γmax + List.count Kind.fold l * T * B
      refine ⟨?_, ?_⟩
      · show Z ^ k * ϱ ^ (k + 1) = Z ^ ((k + 1) ^ (nb + 1) - 1)
        rw [ih1, ← pow_mul, ← pow_add]
        congr 1
        have hP : 1 ≤ (k + 1) ^ nb := Nat.one_le_pow _ _ (by omega)
        rw [pow_succ, Nat.sub_one_mul]
        have : k + 1 ≤ (k + 1) ^ nb * (k + 1) := Nat.le_mul_of_pos_left _ hP
        omega
      · show relBootBound k Z T ϱ γ b * Z ^ (nb + 1) ≤ Z ^ k * ϱ ^ (k + 1) * M ^ (nb + 1) * X
        obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
        calc relBootBound (k' + 1) Z T ϱ γ b * Z ^ (nb + 1)
            = (Z * ϱ) ^ k' * ϱ * M * Z * (γ * Z ^ nb) := by
              rw [relBootBound_eq hk, Nat.add_sub_cancel, pow_succ]
              ring
          _ ≤ (Z * ϱ) ^ k' * ϱ * M * Z * (ϱ * M ^ nb * X) := Nat.mul_le_mul_left _ ih2
          _ = Z ^ (k' + 1) * ϱ ^ (k' + 1 + 1) * M ^ (nb + 1) * X := by
              rw [mul_pow]
              ring

/-- With `Z ≥ 1`, over folds and boots only:
`γ ≤ Z^{(k+1)^{n_b} − 1 − n_b} M^{n_b} (γ_max + n_f T B)`. -/
theorem chainBound_le_closed {k : ℕ} (hk : 1 ≤ k) {Z : ℕ} (hZ : 1 ≤ Z) (T B Bd Bdig b γmax : ℕ)
    (l : List Kind) (hl : ∀ x ∈ l, x = .fold ∨ x = .boot) :
    (chainBound k Z T B Bd Bdig b γmax l).2 ≤
      Z ^ ((k + 1) ^ l.count .boot - 1 - l.count .boot) * bootGrowth k Z T b ^ l.count .boot *
        (γmax + l.count .fold * T * B) := by
  obtain ⟨h1, h2⟩ := chainBound_closed hk Z T B Bd Bdig b γmax l hl
  set nb := l.count Kind.boot
  have hnb : nb ≤ (k + 1) ^ nb - 1 := by
    have := Nat.lt_pow_self (n := nb) (a := k + 1) (by omega)
    omega
  have hsplit : Z ^ ((k + 1) ^ nb - 1) = Z ^ nb * Z ^ ((k + 1) ^ nb - 1 - nb) := by
    rw [← pow_add]
    congr 1
    omega
  rw [h1, hsplit] at h2
  have hpos : 0 < Z ^ nb := pow_pos (by omega) _
  refine Nat.le_of_mul_le_mul_left ?_ hpos
  calc Z ^ nb * (chainBound k Z T B Bd Bdig b γmax l).2
      = (chainBound k Z T B Bd Bdig b γmax l).2 * Z ^ nb := mul_comm _ _
    _ ≤ Z ^ nb * Z ^ ((k + 1) ^ nb - 1 - nb) * bootGrowth k Z T b ^ nb *
          (γmax + l.count .fold * T * B) := h2
    _ = Z ^ nb * (Z ^ ((k + 1) ^ nb - 1 - nb) * bootGrowth k Z T b ^ nb *
          (γmax + l.count .fold * T * B)) := by ring

/-! ## Schedules: v1 as it runs, and repaired -/

/-- The shape of a schedule as v1 runs it: each step is a fold or a boot. -/
def stepKinds {κ m mRP : ℕ} : List (Step R κ m mRP k) → List Kind
  | [] => []
  | .fold .. :: l => .fold :: stepKinds l
  | .boot _ :: l => .boot :: stepKinds l

/-- The shape of a schedule under DR-004: each boot becomes a repaired boot followed by `k + 1`
digit folds. -/
def repairKinds {κ m mRP : ℕ} (s : ℕ) : List (Step R κ m mRP k) → List Kind
  | [] => []
  | .fold .. :: l => .fold :: repairKinds s l
  | .boot _ :: l => .bootRP :: (List.replicate ((k + 1) * s) .dfold ++ repairKinds s l)

omit [CommRing R] in
/-- A schedule as v1 runs it has only folds and boots, so `chainBound_closed` applies to it. -/
theorem stepKinds_fold_or_boot {κ m mRP : ℕ} :
    ∀ (l : List (Step R κ m mRP k)), ∀ x ∈ stepKinds l, x = .fold ∨ x = .boot
  | [], _, h => absurd h List.not_mem_nil
  | .fold .. :: l, x, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact Or.inl rfl
    · exact stepKinds_fold_or_boot l x h
  | .boot _ :: l, x, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact Or.inr rfl
    · exact stepKinds_fold_or_boot l x h

theorem relCollBound_mono {k Z T ϱ γ γ' : ℕ} (h : γ ≤ γ') :
    relCollBound k Z T ϱ γ ≤ relCollBound k Z T ϱ γ' := by
  unfold relCollBound
  gcongr

theorem chainBound_replicate_dfold (k Z T B Bd Bdig b γmax : ℕ) (l : List Kind) :
    ∀ i : ℕ, chainBound k Z T B Bd Bdig b γmax (List.replicate i .dfold ++ l) =
      ((chainBound k Z T B Bd Bdig b γmax l).1,
        (chainBound k Z T B Bd Bdig b γmax l).2 + i * (T * (chainBound k Z T B Bd Bdig b γmax l).1 * Bd))
  | 0 => by simp
  | i + 1 => by
    rw [List.replicate_succ, List.cons_append, chainBound, chainBound_replicate_dfold k Z T B Bd
      Bdig b γmax l i]
    simp only [Prod.mk.injEq, true_and]
    ring

theorem chainMSIS_replicate_dfold_le (k Z T B Bd Bdig b γmax : ℕ) (l : List Kind)
    (hl : (chainBound k Z T B Bd Bdig b γmax l).1 = 1) :
    ∀ i : ℕ, chainMSIS k Z T B Bd Bdig b γmax (List.replicate i .dfold ++ l) ≤
      max (relCollBound 1 Z T 1 ((chainBound k Z T B Bd Bdig b γmax l).2 + i * (T * Bd)))
        (chainMSIS k Z T B Bd Bdig b γmax l)
  | 0 => by simp
  | i + 1 => by
    rw [List.replicate_succ, List.cons_append, chainMSIS]
    refine max_le ?_ ((chainMSIS_replicate_dfold_le k Z T B Bd Bdig b γmax l hl i).trans ?_)
    · show relCollBound 1 Z T (chainBound k Z T B Bd Bdig b γmax (List.replicate i .dfold ++ l)).1
        (chainBound k Z T B Bd Bdig b γmax (List.replicate i .dfold ++ l)).2 ≤ _
      rw [chainBound_replicate_dfold, hl]
      refine le_max_of_le_left (relCollBound_mono ?_)
      simp only [mul_one]
      nlinarith
    · exact max_le_max (relCollBound_mono (by nlinarith)) le_rfl

omit [CommRing R] in
/-- Under DR-004, a schedule with at most `L` folds in a row keeps slack `1` along the whole
extraction, and the bound `j` folds into a segment is at most
`max(γ_max, B_d ∑_{i ≤ k} b^i) + (L − j) T B`. -/
theorem chainBound_repair {κ m mRP : ℕ} (s Z T B Bd Bdig b γmax L : ℕ) :
    ∀ (l : List (Step R κ m mRP k)) (j : ℕ), FoldsWithin L j l →
      (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).1 = 1 ∧
      (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).2 ≤
        max γmax (Bdig * ∑ i ∈ range (k + 1), b ^ i) + (L - j) * T * B
  | [], _, _ => ⟨rfl, (le_max_left _ _).trans (Nat.le_add_right _ _)⟩
  | .fold .. :: l, j, hl => by
    obtain ⟨hj, hl⟩ := hl
    obtain ⟨h1, h2⟩ := chainBound_repair s Z T B Bd Bdig b γmax L l (j + 1) hl
    refine ⟨h1, ?_⟩
    show (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).2 +
      T * (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).1 * B ≤ _
    rw [h1]
    have hL : L - j = L - (j + 1) + 1 := by omega
    rw [hL]
    nlinarith
  | .boot _ :: l, j, hl => ⟨rfl, (le_max_right _ _).trans (Nat.le_add_right _ _)⟩

omit [CommRing R] in
/-- Under DR-004, every node of the extraction of a schedule with at most `L` folds in a row has
MSIS bound at most `max(relCollBound 1 Z T 1 Γ, Γ + (2Tk + 1) B_d)` with
`Γ = max(γ_max, B_d ∑_{i ≤ k} b^i) + L T B + (k + 1) T B_d`, whatever the schedule's length. -/
theorem chainMSIS_repair_le {κ m mRP : ℕ} (s Z T B Bd Bdig b γmax L : ℕ) :
    ∀ (l : List (Step R κ m mRP k)) (j : ℕ), FoldsWithin L j l →
      chainMSIS k Z T B Bd Bdig b γmax (repairKinds s l) ≤
        max (relCollBound 1 Z T 1
            (max γmax (Bdig * ∑ i ∈ range (k + 1), b ^ i) + L * T * B + (k + 1) * s * (T * Bd)))
          (max γmax (Bdig * ∑ i ∈ range (k + 1), b ^ i) + L * T * B + (k + 1) * s * (T * Bd) +
            (2 * T * k + 1) * Bdig)
  | [], _, _ => Nat.zero_le _
  | .fold .. :: l, j, hl => by
    obtain ⟨hj, hl'⟩ := hl
    obtain ⟨h1, h2⟩ := chainBound_repair s Z T B Bd Bdig b γmax L l (j + 1) hl'
    refine max_le ?_ (chainMSIS_repair_le s Z T B Bd Bdig b γmax L l (j + 1) hl')
    show relCollBound 1 Z T (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).1
      (chainBound k Z T B Bd Bdig b γmax (repairKinds s l)).2 ≤ _
    rw [h1]
    refine le_max_of_le_left (relCollBound_mono ?_)
    have : (L - (j + 1)) * T * B ≤ L * T * B :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.sub_le _ _))
    omega
  | .boot _ :: l, j, hl => by
    have hl' : FoldsWithin L 0 l := hl
    obtain ⟨h1, h2⟩ := chainBound_repair s Z T B Bd Bdig b γmax L l 0 hl'
    rw [Nat.sub_zero] at h2
    rw [repairKinds, chainMSIS]
    refine max_le ?_ ((chainMSIS_replicate_dfold_le k Z T B Bd Bdig b γmax _ h1 ((k + 1) * s)).trans
      (max_le (le_max_of_le_left (relCollBound_mono (by omega)))
        (chainMSIS_repair_le s Z T B Bd Bdig b γmax L l 0 hl')))
    show (chainBound k Z T B Bd Bdig b γmax
        (List.replicate ((k + 1) * s) .dfold ++ repairKinds s l)).2 +
      (chainBound k Z T B Bd Bdig b γmax
        (List.replicate ((k + 1) * s) .dfold ++ repairKinds s l)).1 * ((2 * T * k + 1) * Bdig) ≤ _
    rw [chainBound_replicate_dfold, h1]
    refine le_max_of_le_right ?_
    simp only [mul_one, one_mul]
    omega

/-- v1's schedule shape with `j` boots, as it runs: `L` folds and a boot, `j` times, then `L`
folds. -/
def cycleKinds (L : ℕ) : ℕ → List Kind
  | 0 => List.replicate L .fold
  | j + 1 => List.replicate L .fold ++ .boot :: cycleKinds L j

/-- More boots never lower the largest MSIS bound: `cycleKinds L j` is a suffix of
`cycleKinds L j'` for `j ≤ j'`. -/
theorem chainMSIS_cycleKinds_mono (k Z T B Bd Bdig b γmax L : ℕ) {i j : ℕ} (h : i ≤ j) :
    chainMSIS k Z T B Bd Bdig b γmax (cycleKinds L i) ≤
      chainMSIS k Z T B Bd Bdig b γmax (cycleKinds L j) := by
  induction j, h using Nat.le_induction with
  | base => exact le_rfl
  | succ j _ ih =>
    refine ih.trans ?_
    have h : cycleKinds L (j + 1) = (List.replicate L .fold ++ [.boot]) ++ cycleKinds L j := by
      rw [cycleKinds, List.append_assoc, List.singleton_append]
    rw [h]
    exact chainMSIS_le_append k Z T B Bd Bdig b γmax _ _

end ProtogaLattice.Protocols
