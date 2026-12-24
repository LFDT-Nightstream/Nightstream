import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Implementation.Folding.Lane.Computation.CompressError
import ProtogaLattice.Implementation.Folding.Lane.Computation.Fresh
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge

/-!
# The compressed final verifier for the runs of a transaction on the lane cube

Decision records: `paper/decisions/DR-028-akita-compression.md`, sections 1 and 7,
`paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. A transaction makes `k` runs, each its
own IVC `X c` over the step on the lane cube (`LaneIVC`), and the runs share the Ajtai key `A` and
the coefficient slots `binEquiv ℓ₀`. The compressed final verifier is Construction 2's own: it
decides each run's `U_n` and its last fresh instance `u_n` separately (`Scheme.AcceptsSplit`), with
no last fold, as SuperNeo's compression does (`crates/nightstream/src/lifecycle/bounded_depth/
compression.rs` and `Export/BoundedDepth/FinalVerifier.lean` at `2e4818e`). After the prover names
`W`, the verifier runs Π_CCS on each run's `u_n` (`Implementation.Folding.Lane.Computation.Fresh`), and then one argument over
each run's running claim, with a table, and its fresh claim, without one.

* `RunProof`: a run's statement `(n, z_0, z_n)` and the parts of its final proof before `W`, `U_n`
  and `u_n`. `RunProof.Pre`: between `1` and `L` steps, `u_n` carries `hash(vk, n, z_0, z_n, U_n)`,
  and `U_1 = u_⊥`. `RunProof.claim`: the run's claim with a decider part.
* `claimList`: the argument's claims, each run of at least two steps with its running claim at
  `U_n`'s point, then every run with its fresh claim. A run of one step has `U_1 = u_⊥`, whose
  witness is `0`, so it has no running claim, and an argument of such runs alone has no table.
* `CompressSetup`: the runs' shared key and coefficient slots, the argument's lookups and row
  variables, and, for the runs' steps, the layout of `W` (Rust `Layout::new`, which Lean does not
  model), the column point's variables and `V`'s zeros. `argParams`, `vf`: the argument's
  parameters, a running claim with the table at `(n − 1) T (b − 1)`, and its verifier data.
  `freshRun`: run `c`'s fresh sum-check on its slice of `W`. `Fits`, `Premises`: what the argument
  and the fresh sum-checks need at the runs' steps up to `L`, each draw's density at most `ε`.
* `CompressSetup.game`: the verifier as one public-coin game. The prover names the runs, and the
  verifier checks `Pre`. The prover names `W`, each run's fresh sum-check runs, the prover names the
  claims' values, and the argument runs with ideal Akita openings (`afterTables`). The verifier then
  checks each claim (`Checks`): a running claim against its run's `U_n` (`ClaimCheck` with the
  scalar `laneScale`), a fresh claim against its run's `u_n` and fresh sum-check (`FreshCheck`).
* `CompressSetup.Clear`: each run's `U_n` with the witness of its running claim's slice, `0` for a
  run of one step, passes `laneDecide` at `(n − 1) T (b − 1)`, and `u_n` with the witness of its
  fresh claim's slice is in the fresh relation at `b − 1` (`FreshOK`). `Witnessed`: each run has
  such witnesses. `Wins`: the verifier accepts an outcome that is not `Witnessed`.
* `CompressSetup.game_ends`: every outcome that the verifier accepts passes `Pre` and its checks.
* `CompressSetup.sound`: in the state-restoration experiment with `Q` queries, the verifier accepts
  an outcome that is not `Clear` with probability at most `Q · ε`. On each path that avoids the bad
  sets, the fresh sum-checks give each fresh witness its norm and `F'` (`freshGame_avoids`,
  `fresh_valid`), and the lane `claims_sound` turns `Relation` and the checks into `laneDecide`
  (`game_avoids`); each draw's density is at most `ε` (`game_densityLe`).
* `AkitaKnowledge`, `CompressSetup.real_sound`: Akita's knowledge soundness with the error
  `εAkita` as a named assumption, in the shape of SuperNeo's `FinalVerifier.AkitaKnowledge`, and
  the bound `Q · ε + εAkita` on `Wins` with Akita's openings.
* `CompressSetup.complete`: for runs whose `U_n` and `u_n` have witnesses in their relations, each
  fresh sum-check's true sum is its claimed `0`, and the witnesses on their slices of `W` with the
  honest values satisfy `Relation` and every claim's check at the true final values.
-/

namespace ProtogaLattice.Exec.IVC.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane
open scoped Matrix

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-- A run's statement `(n, z_0, z_n)` and the parts of its compressed final proof before `W`:
`U_n` and the last fresh instance `u_n`. -/
structure RunProof (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  steps : ℕ
  z0 : Fin Y.zw → Fin q
  zn : Fin Y.zw → Fin q
  running : Y.types.Running
  fresh : Y.types.Fresh

variable [Fact q.Prime] [Fact (NonSquare q r)]

instance (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Nonempty (RunProof Y) :=
  ⟨⟨0, 0, 0, laneInitAcc, (0, 0)⟩⟩

namespace RunProof

variable {Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}

def stateLink (p : RunProof Y) : Prop :=
  Y.scheme.out p.fresh = Y.scheme.hash ⟨Y.scheme.key, p.steps, p.z0, p.zn, p.running⟩

/-- The verifier's checks of a run before `W`: between `1` and `L` steps, `u_n` carries
`hash(vk, n, z_0, z_n, U_n)`, and after one step `U_1 = u_⊥`. -/
def Pre (p : RunProof Y) (link : RunProof Y → Prop := stateLink) : Prop :=
  0 < p.steps ∧ p.steps ≤ Y.L ∧ link p ∧
    (p.steps = 1 → p.running = laneInitAcc)

/-- The run's claim, with the decider part `d`. Its fold proof is `F'`'s zero proof, which
`AcceptsSplit` does not read. -/
def claim {P : Type} (p : RunProof Y) (d : P) : Claim Y.types P :=
  ⟨p.steps, p.z0, p.zn, some ⟨p.running, p.fresh, Y.zeroProof, d⟩⟩

end RunProof

variable {k : ℕ}

abbrev StateLinks (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) :=
  (c : Fin k) → RunProof (X c) → Prop

/-- The private CCS of run `c`'s circuit, its public columns at zero. -/
noncomputable def privOf (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (c : Fin k) : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s :=
  (X c).dk.cs.toSpec.priv (X c).dk.cs.pubSet

/-- The layout of run `c`'s circuit on the lane cube. -/
def layOf (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (c : Fin k) :
    SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀) :=
  (X c).lay.span

/-- The runs a prover names. -/
abbrev Runs (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  (c : Fin k) → RunProof (X c)

/-- The runs' steps. -/
def stepsOf {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (runs : Runs X) :
    Fin k → ℕ :=
  fun c => (runs c).steps

/-- Run `c`'s running bound after `n` steps, `U_n`'s after its `n − 1` folds: `(n − 1) T (b − 1)`. -/
def runBound (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (steps : Fin k → ℕ)
    (c : Fin k) : ℕ :=
  (steps c - 1) * (X c).T * ((X c).b - 1)

/-- The argument's claims for runs of `steps`: each run of at least two steps with its running
claim, in the runs' order, then every run with its fresh claim. -/
def claimList (steps : Fin k → ℕ) : List (Fin k × Bool) :=
  ((List.finRange k).filter fun c => 2 ≤ steps c).map (·, true) ++ (List.finRange k).map (·, false)

/-- The number of the argument's claims. -/
abbrev claimCount (steps : Fin k → ℕ) : ℕ :=
  (claimList steps).length

/-- Claim `i`: its run and whether it is the running claim. -/
def claimAt (steps : Fin k → ℕ) (i : Fin (claimCount steps)) : Fin k × Bool :=
  (claimList steps).get i

theorem mem_fresh (steps : Fin k → ℕ) (c : Fin k) : (c, false) ∈ claimList steps :=
  List.mem_append_right _ (List.mem_map.mpr ⟨c, List.mem_finRange c, rfl⟩)

theorem mem_running {steps : Fin k → ℕ} {c : Fin k} (h : 2 ≤ steps c) :
    (c, true) ∈ claimList steps :=
  List.mem_append_left _ (List.mem_map.mpr ⟨c, List.mem_filter.mpr ⟨List.mem_finRange c,
    decide_eq_true h⟩, rfl⟩)

/-- The index of a claim of the list. -/
noncomputable def claimIndex (steps : Fin k → ℕ) (a : Fin k × Bool) (h : a ∈ claimList steps) :
    Fin (claimCount steps) :=
  Classical.choose (List.mem_iff_get.mp h)

theorem claimAt_claimIndex (steps : Fin k → ℕ) (a : Fin k × Bool) (h : a ∈ claimList steps) :
    claimAt steps (claimIndex steps a h) = a :=
  Classical.choose_spec (List.mem_iff_get.mp h)

/-- The point of a fresh sum-check's list as a function, `0` past its length. -/
def pointFn {E : Type} [Zero E] (n : ℕ) (ρ : List E) : Fin n → E :=
  fun i => ρ.getD i 0

theorem ofFn_pointFn {E : Type} [Zero E] {n : ℕ} {ρ : List E} (h : ρ.length = n) :
    List.ofFn (pointFn n ρ) = ρ := by
  refine List.ext_getElem (by rw [List.length_ofFn, h]) fun i h₁ h₂ => ?_
  rw [List.getElem_ofFn, pointFn, List.getD_eq_getElem _ _ h₂]

/-- What the prover names and the verifier accepts: the runs, each run's fresh sum-check, the
claims' values and `W`. -/
abbrev Outcome (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  Σ runs : Runs X, (Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) ×
    (Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)) × (ℕ → ZMod q)

/-- The compressed final verifier's setup for the runs `X`: the runs' shared Ajtai key and
coefficient slots `binEquiv ℓ₀`, the argument's lookups and row variables, and, for the runs'
steps, the layout of `W` (Rust `Layout::new`, which Lean does not model), the variables of the
column point and the zeros of `V`'s opening point. -/
structure CompressSetup (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q (2 ^ ℓ₀))
  key : ∀ c, (X c).key = A
  idx : ∀ c, (X c).idx = binEquiv ℓ₀
  lookups : ℕ
  rowVars : ℕ
  layout : (steps : Fin k → ℕ) → Compress.Layout (claimCount steps)
  columnVars : (Fin k → ℕ) → ℕ
  zeros : (Fin k → ℕ) → ℕ

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

def RadixFreshOK (radix : ℕ) (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) : Prop :=
  Y.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ Y.b - 1) ∧
    Y.dk.cs.satC (pubZCBase radix Y.lay Y.dk.cs u.2 w) = true

/-- A fresh instance `u = (cm, x)` with the witness `w` in the fresh relation at `b − 1`: `A w = cm`,
`‖w‖_∞ ≤ b − 1`, and the decoding with its public columns set to `x` satisfies `F'`
(`LaneIVC.relations`'s fresh relation at `βf = b − 1`). -/
def FreshOK (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) : Prop :=
  Y.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ Y.b - 1) ∧
    Y.dk.cs.satC (pubZC Y.lay Y.dk.cs u.2 w) = true

omit [Fact (NonSquare q r)] in
theorem radixFreshOK_of (radix : ℕ) (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (commit : Y.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = fun i => RqC.toRq (u.1 i))
    (norm : (negaNorm q (2 ^ ℓ₀)).vecNorm (fun j => RqC.toRq (w j)) ≤ Y.b - 1)
    (sat : Y.dk.cs.toSpec.Sat (pubSubst Y.dk.cs.pubSet (Y.dk.cs.pubVals u.2)
      (freshZBase radix Y.lay.span fun j => RqC.toRq (w j)))) :
    RadixFreshOK radix Y u w := by
  refine ⟨funext fun i => RqC.toRq_injective ?_, fun j => ?_, ?_⟩
  · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit]
    exact congrFun commit i
  · rw [RqC.infNorm_eq_negaInfNorm]
    have := (negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff.mp norm j
    rwa [negaNorm_norm] at this
  · rw [FqCCS.satC_iff, toZ_pubZCBase]
    exact sat

omit [Fact (NonSquare q r)] in
/-- The fresh relation from the spec: the commitment over `R_q`, the norm and the CCS with the public
columns set. -/
theorem freshOK_of (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (commit : Y.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = fun i => RqC.toRq (u.1 i))
    (norm : (negaNorm q (2 ^ ℓ₀)).vecNorm (fun j => RqC.toRq (w j)) ≤ Y.b - 1)
    (sat : Y.dk.cs.toSpec.Sat (pubSubst Y.dk.cs.pubSet (Y.dk.cs.pubVals u.2)
      (freshZ Y.lay.span fun j => RqC.toRq (w j)))) :
    FreshOK Y u w :=
  radixFreshOK_of 3 Y u w commit norm sat

omit [Fact (NonSquare q r)] in
theorem radixFreshOK_spec (radix : ℕ) {Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {u : Y.types.Fresh}
    {w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)} (h : RadixFreshOK radix Y u w) :
    Y.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = (fun i => RqC.toRq (u.1 i)) ∧
      (negaNorm q (2 ^ ℓ₀)).vecNorm (fun j => RqC.toRq (w j)) ≤ Y.b - 1 ∧
      Y.dk.cs.toSpec.Sat (pubSubst Y.dk.cs.pubSet (Y.dk.cs.pubVals u.2)
        (freshZBase radix Y.lay.span fun j => RqC.toRq (w j))) := by
  obtain ⟨commit, norm, sat⟩ := h
  refine ⟨funext fun i => ?_, (negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, commit]
  · rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
    exact norm j
  · rw [FqCCS.satC_iff, toZ_pubZCBase] at sat
    exact sat

omit [Fact (NonSquare q r)] in
/-- And back: the fresh relation gives the spec's commitment, norm and CCS. -/
theorem freshOK_spec {Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {u : Y.types.Fresh}
    {w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)} (h : FreshOK Y u w) :
    Y.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = (fun i => RqC.toRq (u.1 i)) ∧
      (negaNorm q (2 ^ ℓ₀)).vecNorm (fun j => RqC.toRq (w j)) ≤ Y.b - 1 ∧
      Y.dk.cs.toSpec.Sat (pubSubst Y.dk.cs.pubSet (Y.dk.cs.pubVals u.2)
        (freshZ Y.lay.span fun j => RqC.toRq (w j))) :=
  radixFreshOK_spec 3 h

/-- The degree of a run's fresh sum-check, `1 + max(2b − 1, deg)`. -/
def freshDegree (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : ℕ :=
  1 + max (2 * Y.b - 1) Y.dk.cs.toSpec.degree

namespace CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : CompressSetup X)

/-- The argument's parameters for runs of `steps`: claim `i` of run `c` has the run's private CCS
and layout, and a running claim the table `[−(n − 1) T (b − 1), (n − 1) T (b − 1)]`. -/
noncomputable abbrev argParams (steps : Fin k → ℕ) :
    Compression.Verifier.Params (ZMod q) (Fq2 q r) :=
  params (E := Fq2 q r) (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => runBound X steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps)

/-- The verifier's data for runs of `steps`, `laneVerifier`. Its matrix part is one pass over each
claim's private CCS on cells through its layout. -/
noncomputable def vf (steps : Fin k → ℕ) : VerifierData (S.argParams steps) :=
  laneVerifier (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => runBound X steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps) (S.columnVars steps)
    (S.zeros steps)

/-- The witness of run `c`'s fresh claim's slice of `W`, over `R_q`. -/
noncomputable def freshSlice (steps : Fin k → ℕ) (W : ℕ → ZMod q) (c : Fin k) :
    Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀) :=
  sliceWitness W ((S.layout steps).witness (claimIndex steps (c, false) (mem_fresh steps c)))

/-- The tables of run `c`'s fresh sum-check on the witness `w`. -/
noncomputable abbrev freshTablesOf (runs : Runs X) (c : Fin k)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → Fin (s + 2) → ℕ → Fq2 q r :=
  freshTables (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
    (layOf X c) w

/-- Run `c`'s fresh sum-check on its slice of `W`. -/
noncomputable def freshRun (runs : Runs X) (W : ℕ → ZMod q) (c : Fin k) :
    Game (Option (FreshOut (Fq2 q r) (ℓ₀ + ℓ₁))) :=
  freshGame (ℓ₀ + ℓ₁) (freshDegree (X c))
    (freshNCTable (X c).b (S.freshSlice (stepsOf runs) W c))
    (freshCCSTable (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
      (layOf X c) (S.freshSlice (stepsOf runs) W c))
    (freshTablesOf runs c (S.freshSlice (stepsOf runs) W c))
    (freshComb (X c).dk.cs.toSpec (X c).b)

/-- The verifier's check of one claim: a running claim against its run's `U_n` with the witness
multiplier's scalar `laneScale`, a fresh claim against its run's `u_n` and fresh sum-check. -/
def ClaimOK (runs : Runs X) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) :
    Fin k × Bool → ClaimValues (ZMod q) (Fq2 q r) → Prop
  | (c, true), v => ClaimCheck bF (privOf X c) (toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running)
      (laneScale (X c).bits (runs c).running) v
  | (c, false), v => FreshCheck (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (fun i => RqC.toRq ((runs c).fresh.1 i)) (f c).1
      (f c).2.1 (pointFn (ℓ₀ + ℓ₁) (f c).2.2.1) (f c).2.2.2 v

/-- Every claim passes its check. -/
def Checks (runs : Runs X) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁))
    (st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)) : Prop :=
  ∀ i, ClaimOK runs f (claimAt (stepsOf runs) i) (st i)

/-- What the argument and the fresh sum-checks need at the runs' steps: a well-formed layout whose
slices have fewer than `q` cells and fit the key's blocks, the lookups within the column point, the
key's rows within its row variables, the argument's error at most `ε`, and each fresh sum-check's
draws at density at most `ε`. -/
structure Fits (ε : ℝ) (steps : Fin k → ℕ) : Prop where
  wf : WellFormed (S.argParams steps)
  small : ∀ i, 2 ^ ((S.layout steps).witness i).vars < q
  columns : S.lookups ≤ 2 ^ (S.vf steps).columnVars
  rows : κ ≤ 2 ^ S.rowVars
  key_fits : ∀ i, ((S.layout steps).witness i).vars - ℓ₀ ≤ (S.layout steps).keyBlockVars
  error_le : error (S.vf steps) ≤ ε
  fresh_le : ∀ c, ((ℓ₀ + ℓ₁ + freshDegree (X c) : ℕ) : ℝ) / Fintype.card (Fq2 q r) ≤ ε

/-- `ε` is not negative, and the argument fits at every run's steps between `1` and `L`. -/
def Premises (ε : ℝ) : Prop :=
  0 ≤ ε ∧ ∀ steps : Fin k → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ (X c).L) → S.Fits ε steps

/-- The verifier as one public-coin game: the prover names the runs, which must pass `Pre`; the
prover names `W`; each run's fresh sum-check runs; the prover names the claims' values and the
argument runs with ideal Akita openings; the verifier checks each claim. -/
noncomputable def game (link : StateLinks X := fun _ => RunProof.stateLink) : Game (Option (Outcome X)) :=
  .recv (Runs X) fun runs => by
    classical
    exact if ∀ c, (runs c).Pre (link c) then
      .recv (ℕ → ZMod q) fun W =>
        Game.bind (allOf k (S.freshRun runs W)) fun fo => match fo with
          | none => .pure none
          | some f => .recv (Statement (S.argParams (stepsOf runs))) fun st =>
              Game.bind (afterTables (S.vf (stepsOf runs)) st W) fun res =>
                .pure (res.bind fun o =>
                  if Checks runs f st ∧ o = (st, W) then some ⟨runs, f, st, W⟩ else none)
    else .pure none

/-- The witness of run `c`'s running claim's slice of `W`, and `0` for a run of one step. -/
noncomputable def runningWitness (o : Outcome X) (c : Fin k) : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀) :=
  if h : 2 ≤ (o.1 c).steps then
    sliceWitnessC o.2.2.2 ((S.layout (stepsOf o.1)).witness
      (claimIndex (stepsOf o.1) (c, true) (mem_running h)))
  else 0

/-- The witness of run `c`'s fresh claim's slice of `W`. -/
noncomputable def freshWitness (o : Outcome X) (c : Fin k) : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀) :=
  sliceWitnessC o.2.2.2 ((S.layout (stepsOf o.1)).witness
    (claimIndex (stepsOf o.1) (c, false) (mem_fresh _ c)))

/-- Each run of the outcome passes `Pre`, `laneDecide` at its running bound with the witness of its
running claim and its fresh relation with the witness of its fresh claim: the verifier in the clear
accepts it with those witnesses. -/
def Clear (o : Outcome X) (link : StateLinks X := fun _ => RunProof.stateLink) : Prop :=
  ∀ c, (o.1 c).Pre (link c) ∧ laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (runBound X (stepsOf o.1) c) (o.1 c).running (S.runningWitness o c) = true ∧
    FreshOK (X c) (o.1 c).fresh (S.freshWitness o c)

end CompressSetup

/-- Each run of the outcome passes `Pre` and has witnesses of `U_n` and `u_n` in their relations. -/
def Witnessed {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (o : Outcome X) :
    Prop :=
  ∀ c, (o.1 c).Pre ∧ ∃ W w, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (runBound X (stepsOf o.1) c) (o.1 c).running W = true ∧ FreshOK (X c) (o.1 c).fresh w

/-- The verifier accepts an outcome with a run that no witnesses make pass: SuperNeo's
`FinalVerifier.Wins`. -/
def Wins {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (res : Option (Option (Outcome X))) : Prop :=
  ¬ ∀ a, res = some a → ∀ o, a = some o → Witnessed o

namespace CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {S : CompressSetup X}

theorem witnessed_of_clear {o : Outcome X} (h : S.Clear o) : Witnessed o :=
  fun c => ⟨(h c).1, _, _, (h c).2.1, (h c).2.2⟩

/-- The steps of runs that pass `Pre` are between `1` and `L`. -/
theorem steps_of_pre {runs : Runs X} {link : StateLinks X} (pre : ∀ c, (runs c).Pre (link c)) (c : Fin k) :
    0 < stepsOf runs c ∧ stepsOf runs c ≤ (X c).L :=
  ⟨(pre c).1, (pre c).2.1⟩

end CompressSetup

structure RadixCompressSetup (radix : ℕ) (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    extends CompressSetup X where
  boundFn : (Fin k → ℕ) → Fin k → ℕ
  gate : Runs X → Prop := fun _ => True

namespace RadixCompressSetup

open CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {radix : ℕ}
  (S : RadixCompressSetup radix X)

noncomputable abbrev argParams (steps : Fin k → ℕ) :
    Compression.Verifier.Params (ZMod q) (Fq2 q r) :=
  paramsBase radix (E := Fq2 q r) (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => S.boundFn steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps)

noncomputable def vf (steps : Fin k → ℕ) : VerifierData (S.argParams steps) :=
  laneVerifierBase radix (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => S.boundFn steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps) (S.columnVars steps)
    (S.zeros steps)

noncomputable abbrev freshTablesOf (radix : ℕ) (runs : Runs X) (c : Fin k)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → Fin (s + 2) → ℕ → Fq2 q r :=
  freshTablesBase radix (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
    (layOf X c) w

noncomputable def freshRun (runs : Runs X) (W : ℕ → ZMod q) (c : Fin k) :
    Game (Option (FreshOut (Fq2 q r) (ℓ₀ + ℓ₁))) :=
  freshGame (ℓ₀ + ℓ₁) (freshDegree (X c))
    (freshNCTable (X c).b (S.freshSlice (stepsOf runs) W c))
    (freshCCSTableBase radix (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
      (layOf X c) (S.freshSlice (stepsOf runs) W c))
    (freshTablesOf radix runs c (S.freshSlice (stepsOf runs) W c))
    (freshComb (X c).dk.cs.toSpec (X c).b)

structure Fits (ε : ℝ) (steps : Fin k → ℕ) : Prop where
  wf : WellFormed (S.argParams steps)
  small : ∀ i, 2 ^ ((S.layout steps).witness i).vars < q
  columns : S.lookups ≤ 2 ^ (S.vf steps).columnVars
  rows : κ ≤ 2 ^ S.rowVars
  key_fits : ∀ i, ((S.layout steps).witness i).vars - ℓ₀ ≤ (S.layout steps).keyBlockVars
  error_le : error (S.vf steps) ≤ ε
  fresh_le : ∀ c, ((ℓ₀ + ℓ₁ + freshDegree (X c) : ℕ) : ℝ) / Fintype.card (Fq2 q r) ≤ ε

def Premises (ε : ℝ) : Prop :=
  0 ≤ ε ∧ ∀ runs : Runs X, S.gate runs →
    (∀ c, 0 < (runs c).steps ∧ (runs c).steps ≤ (X c).L) → S.Fits ε (stepsOf runs)

noncomputable def game (link : StateLinks X := fun _ => RunProof.stateLink) : Game (Option (Outcome X)) :=
  .recv (Runs X) fun runs => by
    classical
    exact if S.gate runs ∧ ∀ c, (runs c).Pre (link c) then
      .recv (ℕ → ZMod q) fun W =>
        Game.bind (allOf k (S.freshRun runs W)) fun fo => match fo with
          | none => .pure none
          | some f => .recv (Statement (S.argParams (stepsOf runs))) fun st =>
              Game.bind (afterTables (S.vf (stepsOf runs)) st W) fun res =>
                .pure (res.bind fun o =>
                  if Checks runs f st ∧ o = (st, W) then some ⟨runs, f, st, W⟩ else none)
    else .pure none

def Clear (o : Outcome X) (link : StateLinks X := fun _ => RunProof.stateLink) : Prop :=
  ∀ c, (o.1 c).Pre (link c) ∧ laneDecideBase radix (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (S.boundFn (stepsOf o.1) c) (o.1 c).running (S.runningWitness o c) = true ∧
    RadixFreshOK radix (X c) (o.1 c).fresh (S.freshWitness o c)

variable {S}

theorem clear_of_layout {runs : Runs X} {link : StateLinks X}
    (wf : WellFormed (S.argParams (stepsOf runs))) (pre : ∀ c, (runs c).Pre (link c))
    {f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (holds : Relation (S.argParams (stepsOf runs)) st W) (checks : Checks runs f st)
    (fresh : ∀ c, (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
        (freshTablesOf radix runs c (S.freshSlice (stepsOf runs) W c) (f c).1)
        (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := Fq2 q r) (X c).b
        (S.freshSlice (stepsOf runs) W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTableBase radix (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (S.freshSlice (stepsOf runs) W c) i = 0)
    (lengths : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁) :
    S.Clear ⟨runs, f, st, W⟩ link := by
  intro c
  refine ⟨pre c, ?_, ?_⟩
  · by_cases two : 2 ≤ (runs c).steps
    · have at_i : claimAt (stepsOf runs) (claimIndex (stepsOf runs) (c, true) (mem_running two)) =
          (c, true) := claimAt_claimIndex _ _ _
      have check := checks (claimIndex (stepsOf runs) (c, true) (mem_running two))
      rw [at_i] at check
      have rel := claim_soundBase radix bF (S.A.map RqC.toRq) (fun i => layOf X (claimAt (stepsOf runs) i).1)
        (fun i => privOf X (claimAt (stepsOf runs) i).1)
        (fun i => S.boundFn (stepsOf runs) (claimAt (stepsOf runs) i).1)
        (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs))
        (fun _ => toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running)
        (fun _ => laneScale (X c).bits (runs c).running) st W wf.blocks_fit holds
        (claimIndex (stepsOf runs) (c, true) (mem_running two)) (by simp only [at_i])
        (toLaneAcc_G_zero _ _) (by simp only [at_i]; exact check)
      simp only [at_i] at rel
      have hd : laneDecideBase radix (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
          (S.boundFn (stepsOf runs) c) (runs c).running
          (sliceWitnessC W ((S.layout (stepsOf runs)).witness
            (claimIndex (stepsOf runs) (c, true) (mem_running two)))) = true := by
        rw [laneDecideBase_iff, S.key c, S.idx c]
        have same : (fun j => RqC.toRq (sliceWitnessC (lv := ℓ₀) W
            ((S.layout (stepsOf runs)).witness
              (claimIndex (stepsOf runs) (c, true) (mem_running two))) j)) =
            sliceWitness W ((S.layout (stepsOf runs)).witness
              (claimIndex (stepsOf runs) (c, true) (mem_running two))) :=
          funext fun j => toRq_sliceWitnessC (lv := ℓ₀) (ℓ₁ := ℓ₁) W _ j
        rw [same]
        exact rel
      have witness : S.runningWitness ⟨runs, f, st, W⟩ c =
          sliceWitnessC W ((S.layout (stepsOf runs)).witness
            (claimIndex (stepsOf runs) (c, true) (mem_running two))) := by
        rw [runningWitness, dite_eq_left two]
      rw [witness]
      exact hd
    · have one : (runs c).steps = 1 := by have := (pre c).1; omega
      have zero : S.runningWitness ⟨runs, f, st, W⟩ c = 0 := by
        rw [runningWitness, dite_eq_right two]
      rw [zero, (pre c).2.2.2 one]
      rw [laneDecideBase_iff]
      exact LaneAccRel.mono (laneInitAcc_validBase radix _ _ _ _ _) (Nat.zero_le _)
  · have at_i : claimAt (stepsOf runs) (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c)) =
        (c, false) := claimAt_claimIndex _ _ _
    have check := checks (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c))
    rw [at_i] at check
    obtain ⟨commit, final⟩ := freshCheck_truthBase radix (S.A.map RqC.toRq)
      (fun i => layOf X (claimAt (stepsOf runs) i).1) (fun i => privOf X (claimAt (stepsOf runs) i).1)
      (fun i => S.boundFn (stepsOf runs) (claimAt (stepsOf runs) i).1)
      (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs)) st W
      holds (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c)) (X c).b (X c).dk.cs.toSpec
      (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c)
      (by simp only [at_i]) (by simp only [at_i, privOf]) (fun i => RqC.toRq ((runs c).fresh.1 i))
      (f c).1 (f c).2.1 (pointFn (ℓ₀ + ℓ₁) (f c).2.2.1) (f c).2.2.2 check
    rw [ofFn_pointFn (lengths c)] at final
    obtain ⟨hNC, hCCS⟩ := fresh c final
    obtain ⟨norm, sat⟩ := freshBase_valid radix _ _ _ _ _ _ hNC hCCS
    have same : (fun j => RqC.toRq (S.freshWitness ⟨runs, f, st, W⟩ c j)) =
        S.freshSlice (stepsOf runs) W c :=
      funext fun j => toRq_sliceWitnessC (lv := ℓ₀) (ℓ₁ := ℓ₁) W _ j
    refine radixFreshOK_of radix (X c) _ _ ?_ ?_ ?_
    · rw [S.key c, same]
      exact commit
    · rw [same]
      exact norm
    · rw [same]
      exact sat

theorem clear_of_checks {ε : ℝ} (prem : S.Premises ε) {runs : Runs X} {link : StateLinks X}
    (gate : S.gate runs) (pre : ∀ c, (runs c).Pre (link c))
    {f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (holds : Relation (S.argParams (stepsOf runs)) st W) (checks : Checks runs f st)
    (fresh : ∀ c, (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
        (freshTablesOf radix runs c (S.freshSlice (stepsOf runs) W c) (f c).1)
        (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := Fq2 q r) (X c).b
        (S.freshSlice (stepsOf runs) W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTableBase radix (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (S.freshSlice (stepsOf runs) W c) i = 0)
    (lengths : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁) :
    S.Clear ⟨runs, f, st, W⟩ link :=
  clear_of_layout (prem.2 _ gate (steps_of_pre pre)).wf pre holds checks fresh lengths

variable (S)

theorem game_ends (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Ends fun res => ∀ o, res = some o → (S.gate o.1 ∧ ∀ c, (o.1 c).Pre (link c)) ∧
    (∀ c, (o.2.1 c).2.2.1.length = ℓ₀ + ℓ₁) ∧ Checks o.1 o.2.1 o.2.2.1 := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    rw [ends_bind]
    refine (allOf_ends k (S.freshRun runs W) (fun _ o => o.2.2.1.length = ℓ₀ + ℓ₁)
      fun c => freshGame_ends).mono fun fo lengths => ?_
    rcases fo with _ | f
    · intro o ho
      cases ho
    · intro st
      rw [ends_bind]
      refine Ends.of_forall (fun res o ho => ?_) _
      rcases res with _ | a
      · cases ho
      · simp only [Option.bind_some] at ho
        split_ifs at ho with hc
        cases ho
        exact ⟨pre, lengths f rfl, hc.1⟩
  · intro o ho
    cases ho

theorem game_avoids {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Avoids fun res => ∀ o, res = some o → S.Clear o link := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    have fits := prem.2 _ pre.1 (steps_of_pre pre.2)
    rw [avoids_bind]
    have fresh := (allOf_avoids k (S.freshRun runs W) _ fun c =>
      freshGame_avoids (freshTruthBase radix (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
        (S.freshSlice (stepsOf runs) W c))).and_ends
      (allOf_ends k (S.freshRun runs W) (fun _ o => o.2.2.1.length = ℓ₀ + ℓ₁)
        fun c => freshGame_ends)
    refine fresh.mono fun fo ⟨hfo, lengths⟩ => ?_
    rcases fo with _ | f
    · intro o ho
      cases ho
    · intro st
      rw [avoids_bind]
      have main : (afterTables (S.vf (stepsOf runs)) st W).Avoids fun res =>
          ∀ a, res = some a → Relation (S.argParams (stepsOf runs)) a.1 a.2 :=
        Compression.Verifier.game_avoids (S.vf (stepsOf runs)) fits.wf
          (countsNonzero_paramsBase radix _ _ _ _ _ _ _ _ fits.small)
          (matrixSpec_laneVerifierBase radix _ _ _ _ _ _ _ _ _ _) fits.columns fits.rows fits.key_fits st W
      refine main.mono fun res hres o ho => ?_
      rcases res with _ | a
      · cases ho
      · simp only [Option.bind_some] at ho
        split_ifs at ho with hc
        cases ho
        obtain ⟨checks, same⟩ := hc
        have rel := hres a rfl
        rw [same] at rel
        exact clear_of_checks prem pre.1 pre.2 rel checks (fun c => hfo f rfl c) (lengths f rfl)
  · intro o ho
    cases ho

theorem game_densityLe {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).DensityLe ε := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    have fits := prem.2 _ pre.1 (steps_of_pre pre.2)
    refine densityLe_bind (allOf_densityLe k _ fun c =>
      (freshGame_densityLe (freshTruthBase radix (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
        (S.freshSlice (stepsOf runs) W c)) (Nat.le_add_right 1 _)).mono
        (fits.fresh_le c)) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun fo _ => ?_
    rcases fo with _ | f
    · trivial
    · intro st
      exact densityLe_bind
        (((Compression.Verifier.game_densityLe (S.vf (stepsOf runs)) fits.wf).mono
          fits.error_le) st W) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
        fun _ _ => trivial
  · trivial

theorem sound {ε : ℝ} (prem : S.Premises ε) (st : Strategy (Option (Option (Outcome X))))
    (Q : ℕ) (link : StateLinks X := fun _ => RunProof.stateLink) :
    prob st (restore (S.game link) Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o link) ≤ Q * ε :=
  restore_sound (S.game link) st (fun res => ∀ o, res = some o → S.Clear o link) ε (S.game_avoids prem link)
    (S.game_densityLe prem link) prem.1 Q

end RadixCompressSetup

namespace CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {S : CompressSetup X}

def toRadix (S : CompressSetup X) : RadixCompressSetup 3 X where
  toCompressSetup := S
  boundFn := runBound X

theorem Premises.toRadix {ε : ℝ} (h : S.Premises ε) : S.toRadix.Premises ε :=
  ⟨h.1, fun runs _ legal =>
    let fit := h.2 (stepsOf runs) legal
    ⟨fit.wf, fit.small, fit.columns, fit.rows, fit.key_fits, fit.error_le, fit.fresh_le⟩⟩

theorem game_three (S : CompressSetup X) (link : StateLinks X) :
    S.toRadix.game link = S.game link := by
  unfold RadixCompressSetup.game game
  congr 1
  funext runs
  by_cases pre : ∀ c, (runs c).Pre (link c)
  · rw [ite_eq_left ⟨trivial, pre⟩, ite_eq_left pre]
    rfl
  · rw [ite_eq_right (fun h => pre h.2), ite_eq_right pre]

/-- `Relation`, the fresh sum-checks' property and the checks give each run's `Clear` part: the
lane `claims_sound` puts each running claim's slice in DR-030's relation at its bound, which is
`laneDecide`, a run of one step has `U_1 = u_⊥` with the witness `0`, and each fresh claim's check
makes its fresh sum-check end at the true value, so its slice has its norm and satisfies `F'`. -/
theorem clear_of_layout {runs : Runs X} {link : StateLinks X}
    (wf : WellFormed (S.argParams (stepsOf runs))) (pre : ∀ c, (runs c).Pre (link c))
    {f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (holds : Relation (S.argParams (stepsOf runs)) st W) (checks : Checks runs f st)
    (fresh : ∀ c, (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
        (freshTablesOf runs c (S.freshSlice (stepsOf runs) W c) (f c).1)
        (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := Fq2 q r) (X c).b
        (S.freshSlice (stepsOf runs) W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTable (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (S.freshSlice (stepsOf runs) W c) i = 0)
    (lengths : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁) :
    S.Clear ⟨runs, f, st, W⟩ link :=
  RadixCompressSetup.clear_of_layout (S := S.toRadix) wf pre holds checks fresh lengths

/-- Specialized to setups whose layout and error bounds hold at every legal step count. -/
theorem clear_of_checks {ε : ℝ} (prem : S.Premises ε) {runs : Runs X} {link : StateLinks X}
    (pre : ∀ c, (runs c).Pre (link c))
    {f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (holds : Relation (S.argParams (stepsOf runs)) st W) (checks : Checks runs f st)
    (fresh : ∀ c, (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
        (freshTablesOf runs c (S.freshSlice (stepsOf runs) W c) (f c).1)
        (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := Fq2 q r) (X c).b
        (S.freshSlice (stepsOf runs) W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTable (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (S.freshSlice (stepsOf runs) W c) i = 0)
    (lengths : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁) :
    S.Clear ⟨runs, f, st, W⟩ link :=
  RadixCompressSetup.clear_of_checks prem.toRadix trivial pre holds checks fresh lengths

variable (S)

/-- Every outcome that the verifier accepts passes `Pre`, its fresh sum-checks end at points of
`ℓ₀ + ℓ₁` coordinates, and it passes its checks. -/
theorem game_ends (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Ends fun res => ∀ o, res = some o → (∀ c, (o.1 c).Pre (link c)) ∧
    (∀ c, (o.2.1 c).2.2.1.length = ℓ₀ + ℓ₁) ∧ Checks o.1 o.2.1 o.2.2.1 :=
  by simpa only [game_three, show S.toRadix.gate = fun _ => True from rfl, true_and] using S.toRadix.game_ends link

/-- On each path of `game` that avoids the bad sets, an accepted outcome is `Clear`. -/
theorem game_avoids {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Avoids fun res => ∀ o, res = some o → S.Clear o link :=
  by simpa only [game_three] using! S.toRadix.game_avoids prem.toRadix link

/-- Each draw of `game` has density at most `ε`. -/
theorem game_densityLe {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).DensityLe ε :=
  by simpa only [game_three] using! S.toRadix.game_densityLe prem.toRadix link

/-- The compressed final verifier's soundness with ideal Akita openings: in the state-restoration
experiment with `Q` queries, it accepts an outcome that is not `Clear` with probability at most
`Q · ε`. -/
theorem sound {ε : ℝ} (prem : S.Premises ε) (st : Strategy (Option (Option (Outcome X))))
    (Q : ℕ) (link : StateLinks X := fun _ => RunProof.stateLink) :
    prob st (restore (S.game link) Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o link) ≤ Q * ε :=
  by simpa only [game_three] using! S.toRadix.sound prem.toRadix st Q link

/-- With ideal openings, the verifier accepts an outcome that is not `Witnessed` with probability
at most `Q · ε`. -/
theorem sound_wins {ε : ℝ} (prem : S.Premises ε) (st : Strategy (Option (Option (Outcome X))))
    (Q : ℕ) : prob st (restore S.game Q []) Wins ≤ Q * ε :=
  (prob_mono st _ fun _ hw hc => hw fun a ha o ho => witnessed_of_clear (hc a ha o ho)).trans
    (S.sound prem st Q)

end CompressSetup

/-- Akita's knowledge soundness with the error `εAkita`, as an assumption (DR-028, section 7), in
the shape of SuperNeo's `FinalVerifier.AkitaKnowledge` (`Export/BoundedDepth/FinalVerifier.lean`
at `b4e170d`), for the runs on the lane cube. For each prover `real` of the compressed final
verifier with Akita's openings, whose probability of the event `E` is `winsOf real`, there is a
prover of `game` with ideal openings and the same `Q` queries whose probability of `E` is at most
`εAkita` lower. With ideal openings the prover names `W` and `V`; with Akita's it commits them and
Akita opens them. -/
def AkitaKnowledge {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {Real : Type}
    (winsOf : Real → ℝ) (S : CompressSetup X) (E : Option (Option (Outcome X)) → Prop) (Q : ℕ)
    (εAkita : ℝ) : Prop :=
  OpeningKnowledge S.game winsOf E Q εAkita

namespace CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : CompressSetup X)

/-- The compressed final verifier's soundness with Akita's openings: under `AkitaKnowledge` for
`Wins`, each prover wins with probability at most `Q · ε + εAkita`, as SuperNeo's
`FinalVerifier.real_soundness`. -/
theorem real_sound {ε : ℝ} (prem : S.Premises ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ)
    (εAkita : ℝ) (akita : AkitaKnowledge winsOf S Wins Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound_wins prem st Q) real

/-- The commitment, point, slack and witness of a claim: a running claim's at its run's `U_n` with
the witness `wr c`, a fresh claim's at its fresh sum-check's point with `u = 1` and the witness
`wf c`. -/
noncomputable def claimCm (runs : Runs X) : Fin k × Bool → Fin κ → NegaQ q (2 ^ ℓ₀)
  | (c, true) => (toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running).cm
  | (c, false) => fun e => RqC.toRq ((runs c).fresh.1 e)

noncomputable def claimPoint (runs : Runs X) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) :
    Fin k × Bool → Fin (ℓ₀ + ℓ₁) → Fq2 q r
  | (c, true) => (toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running).r
  | (c, false) => pointFn (ℓ₀ + ℓ₁) (f c).2.2.1

noncomputable def claimSlack (runs : Runs X) : Fin k × Bool → NegaQ q (2 ^ ℓ₀)
  | (c, true) => (toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running).u
  | (_, false) => 1

noncomputable def claimWit (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) :
    Fin k × Bool → Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)
  | (c, true) => fun j => RqC.toRq (wr c j)
  | (c, false) => fun j => RqC.toRq (wf c j)

/-- The honest values of claim `i` with the runs' witnesses and fresh sum-checks. -/
noncomputable def honestClaims (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) (i : Fin (claimCount (stepsOf runs))) :
    ClaimValues (ZMod q) (Fq2 q r) :=
  honestValues (layOf X (claimAt (stepsOf runs) i).1) (privOf X (claimAt (stepsOf runs) i).1)
    (claimCm runs (claimAt (stepsOf runs) i)) (claimPoint runs f (claimAt (stepsOf runs) i))
    (claimSlack runs (claimAt (stepsOf runs) i)) (claimWit wr wf (claimAt (stepsOf runs) i))

end CompressSetup

namespace RadixCompressSetup

open CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {radix : ℕ}
  (S : RadixCompressSetup radix X)

noncomputable def honestClaims (radix : ℕ) (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) (i : Fin (claimCount (stepsOf runs))) :
    ClaimValues (ZMod q) (Fq2 q r) :=
  honestValuesBase radix (layOf X (claimAt (stepsOf runs) i).1) (privOf X (claimAt (stepsOf runs) i).1)
    (claimCm runs (claimAt (stepsOf runs) i)) (claimPoint runs f (claimAt (stepsOf runs) i))
    (claimSlack runs (claimAt (stepsOf runs) i)) (claimWit wr wf (claimAt (stepsOf runs) i))

theorem complete (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (W : ℕ → ZMod q) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) (hb : ∀ c, 1 ≤ (X c).b)
    (run : ∀ c, laneDecideBase radix (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (S.boundFn (stepsOf runs) c) (runs c).running (wr c) = true)
    (fresh : ∀ c, RadixFreshOK radix (X c) (runs c).fresh (wf c))
    (fits : ∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (stepsOf runs)).witness i).vars)
    (holds : ∀ i, ∀ y < 2 ^ ((S.layout (stepsOf runs)).witness i).vars,
      W (((S.layout (stepsOf runs)).witness i).offset + y) =
        witnessCell (claimWit wr wf (claimAt (stepsOf runs) i)) y)
    (final : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁ ∧ (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
      (freshTablesOf radix runs c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1) :
    (∀ c α γ, combTruth (ℓ₀ + ℓ₁) (freshTablesOf radix runs c (fun j => RqC.toRq (wf c j)) α)
      (freshComb (X c).dk.cs.toSpec (X c).b γ) [] = 0) ∧
    Relation (S.argParams (stepsOf runs)) (honestClaims radix runs wr wf f) W ∧
      Checks runs f (honestClaims radix runs wr wf f) := by
  have rel : ∀ c, LaneAccRel bF (negaRingTwist q (2 ^ ℓ₀)) (binEquiv ℓ₁)
      ((layOf X c).toLayoutBase radix q) (negaNorm q (2 ^ ℓ₀)) (S.A.map RqC.toRq) (privOf X c)
      (S.boundFn (stepsOf runs) c) (toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running)
      (fun j => RqC.toRq (wr c j)) := fun c => by
    have := (laneDecideBase_iff radix _ _ _ _ _ _ _ _).mp (run c)
    rw [S.key c, S.idx c] at this
    exact this
  have spec := fun c => radixFreshOK_spec radix (fresh c)
  refine ⟨fun c α γ => ?_, ?_, fun i => ?_⟩
  · obtain ⟨-, norm, sat⟩ := spec c
    obtain ⟨hNC, hCCS⟩ := freshBase_zero radix (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
      ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (hb c) _ norm sat
    rw [freshTruthBase_start, mle_congr (List.ofFn α) fun i lt =>
        hNC i (by rwa [List.length_ofFn] at lt),
      mle_congr (List.ofFn α) fun i lt => hCCS i (by rwa [List.length_ofFn] at lt), mle_const,
      mul_zero, add_zero]
  · refine claims_completeBase radix (S.A.map RqC.toRq) (fun i => layOf X (claimAt (stepsOf runs) i).1)
      (fun i => privOf X (claimAt (stepsOf runs) i).1)
      (fun i => S.boundFn (stepsOf runs) (claimAt (stepsOf runs) i).1)
      (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs))
      (fun i => claimCm runs (claimAt (stepsOf runs) i))
      (fun i => claimPoint runs f (claimAt (stepsOf runs) i))
      (fun i => claimSlack runs (claimAt (stepsOf runs) i))
      (fun i => claimWit wr wf (claimAt (stepsOf runs) i)) W fits (fun i => ?_) (fun i tab => ?_)
      holds
    · generalize claimAt (stepsOf runs) i = a
      rcases a with ⟨c, _ | _⟩
      · rw [← S.key c]
        exact (spec c).1
      · exact (rel c).1
    · generalize claimAt (stepsOf runs) i = a at tab ⊢
      rcases a with ⟨c, _ | _⟩
      · cases tab
      · exact (rel c).2.1
  · simp only [honestClaims]
    generalize claimAt (stepsOf runs) i = a
    rcases a with ⟨c, _ | _⟩
    · have honest := freshCheck_honestBase radix (S.A.map RqC.toRq) (X c).b (X c).dk.cs.toSpec
        (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c)
        (fun j => RqC.toRq (wf c j)) (f c).1 (f c).2.1 (pointFn (ℓ₀ + ℓ₁) (f c).2.2.1)
      rw [← S.key c, (spec c).1, ofFn_pointFn (final c).1, ← (final c).2] at honest
      exact honest
    · exact claimCheck_honestBase radix bF (S.A.map RqC.toRq) (layOf X c) (privOf X c) _ _ _ _
        (toLaneAcc_G_zero _ _) (rel c)

end RadixCompressSetup

namespace CompressSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : CompressSetup X)

/-- The compressed final verifier's completeness at the level of the claims: for runs whose `U_n`
and `u_n` have witnesses in their relations, each fresh sum-check's true sum is `0`, its claimed sum,
and with a table `W` that holds each claim's witness on its slice and fresh sum-checks that end at
their true values, the honest values satisfy `Relation` and every claim's check. -/
theorem complete (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (W : ℕ → ZMod q) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) (hb : ∀ c, 1 ≤ (X c).b)
    (run : ∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (runBound X (stepsOf runs) c) (runs c).running (wr c) = true)
    (fresh : ∀ c, FreshOK (X c) (runs c).fresh (wf c))
    (fits : ∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (stepsOf runs)).witness i).vars)
    (holds : ∀ i, ∀ y < 2 ^ ((S.layout (stepsOf runs)).witness i).vars,
      W (((S.layout (stepsOf runs)).witness i).offset + y) =
        witnessCell (claimWit wr wf (claimAt (stepsOf runs) i)) y)
    (final : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁ ∧ (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
      (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1) :
    (∀ c α γ, combTruth (ℓ₀ + ℓ₁) (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) α)
      (freshComb (X c).dk.cs.toSpec (X c).b γ) [] = 0) ∧
    Relation (S.argParams (stepsOf runs)) (honestClaims runs wr wf f) W ∧
      Checks runs f (honestClaims runs wr wf f) :=
  S.toRadix.complete runs wr wf W f hb run fresh fits holds final

end CompressSetup

end ProtogaLattice.Exec.IVC.Lane
