import tests.Meta.AxiomAudit
import tests.V1.LaneStep
import tests.V1.StackRun

/-!
# DR-030: v1's run on the lane cube, its extraction at `κ = 17`, completeness and non-vacuity

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, sections 2 ("What the extractor
gives") and 4. v1's run is one slot of the step on the lane cube (`Proofs.Folding.Lane.Chain`), at most
`64` folds per accumulator, on a key of `2^19` ring elements at `κ = 17`. Each `def … : Prop`
states one claim, and the `theorem` after it proves it from the library.

* `LaneChainExtraction`: extraction backwards over a run of folds, `LaneChain.extract` over any
  ring setting. At every node whose subtrees have only zero collisions, every collision is `0` or
  a solution of `MSIS_{6Tγ}` for the children's bound; if every collision is `0`, the extracted
  witness is in `LaneAccRel` with bound `γ_max + LT(b − 1)`, and every fresh opening is valid.
* `V1LaneFoldChain`: `LaneChain.extract` at v1, `T = 128`, `b = 2`, `ν = 2` rows and `t = 1`. A
  node with `j` folds below it and only zero collisions in its child subtrees needs
  `MSIS_{6T(8192 + 128 j)}`, at most `12484608`, within the
  chain's bound `16LT²B = 16777216`, DR-027's, unchanged by the encoding. The chain's instance is
  `(κ, m, N, q, β) = (17, 2^19, 64, q, 16777216)`, with `2β < q`.
* `LaneHonestChainAccepts`, `LaneScheduleComplete`: the honest tree is accepted, and every honest
  run under the budget stays within it, from the all-zero accumulator included.
* `LaneChainNonVacuous`: `LaneChainExtraction`'s hypotheses hold together at v1's instance for
  every key, on an honest run of `64` folds of a CCS of degree `7` whose rows are the `2^25` lanes
  of a witness of `2^19` ring elements, under a span layout of one lane per column
  (`bitLayout`). The fresh witness comes from the layout's encoding (`exists_ccsFreshLane`).
* `V1LaneStepNonVacuous`: `V1LaneStepTreeSS`'s hypotheses and `V1LaneBindKnowledge`'s hold together
  at v1's instance, with the accepted fraction `ε = 1`.

Each non-vacuity target is followed by an `example` that feeds its hypotheses to the theorem it
covers, so that a hypothesis copied wrongly fails the build.
-/

namespace ProtogaLattice.Tests.LaneRun

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params ProtogaLattice.Tests.StackRun
open scoped Matrix

universe u

/-! ## The run's extraction -/

/-- Extraction backwards over a run of folds on the lane cube, over any ring with a coefficient
representation and a norm that is the largest centred coefficient. Setting: a run (`LaneChain`),
`1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid inside the challenge set `C` with at least `ν`
and `t + 1` elements, `S` with at least `3` elements and more than `max(2b, deg + 1)`, and a
strategy whose choices lie in the grids with `c ≠ c'`. For every tree of `L` folds accepted from
the accumulator `inst`: `CollOK` at the children's bound `γ_max + L' T (b − 1)` for a node with
`L'` folds below it, and if every collision is `0`, the extracted witness is in `LaneAccRel` at
the input's carried point and multipliers with bound `γ_max + L T (b − 1)`, and every fresh
opening of every node is in `CCSFreshRelLane` with bound `b − 1` (`FreshOK`). -/
def LaneChainExtraction : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ)
    (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    ν ≤ 2 ^ t → C.grid ⊆ Ch.C → ν ≤ #C.grid → t + 1 ≤ #C.grid → 3 ≤ #C.S →
    max (2 * C.b) (C.cs.degree + 1) < #C.S →
    (∀ h, (st h).τ.1 ∈ mergedPaths C.S ℓ₀ (ℓ₀ + ℓ₁) ×ˢ Fintype.piFinset (fun _ : Fin ℓ₂ => C.S) ∧
      (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
      (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c') →
    ∀ (L : ℕ) (tr : LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t L)
      (h : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t),
      C.Accepts inst tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h inst tr ∧
        (C.AllZero st h inst tr →
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
              (C.γmax + L * Ch.T * (C.b - 1)) inst (laneExt C st h inst tr) ∧
            C.FreshOK st h inst tr)

theorem laneChainExtraction : LaneChainExtraction.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t C Ch st hN hb hDM hn hgrid hσ hα hS3 hSd hst L
    tr h inst hA
  exact C.extract hN hb hDM hn Ch hgrid hσ hα hS3 hSd hst tr h inst hA

/-- v1's runs on the lane cube, `LaneChain.extract` at `t = 1`. At v1's instance with any layout
and any readings' points: the ring `F_q[X]/(X^64 + 1)` over any prime `q`, the twists, `64`
coefficient slots, `b = 2`, `ν = 2` rows and `t = 1`, `γ_max = v1.foldOut = 8192` and a challenge
set with `T = 128`, over any extension `E` with a basis of size `2`, a CCS on the lane cube with
`s` matrices, public columns `P` and key `A`, a grid inside `C`, at least `5` and `deg + 2`
elements of `S`, and a valid strategy. For every accepted tree of `L` folds from an accumulator at
depth `d`, with `d + L ≤ 64`, `CollOK` applies at each node whose child subtrees satisfy `AllZero`.
With `j` folds below that node, each local collision is `0` or an `MSIS` solution with bound
`6T(8192 + 128 j)`, hence also with bound `16777216`. If every collision in the tree is `0`,
the extracted witness is in `LaneAccRel` with bound
`γ(d) = 8192 + (64 − d) · 128`, with every fresh opening valid. The chain's instance at DR-030's
step is `(κ, m, N, q, β) = (17, 2^19, 64, 2^64 − 59, 16777216)`, with `2β < q`. -/
def V1LaneFoldChain : Prop :=
  (∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (idx : (Fin 6 → Bool) ≃ Fin 64) (ℓ₁ ℓz ℓ₂ m s κ : ℕ)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin m) (NegaQ q 64))
    (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool)) (S : Finset E)
    (Ch : ChallengeSet (negaNorm q 64)) (grid : Finset (NegaQ q 64))
    (st : List (StackTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂) → StackPick (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂)
    (d L : ℕ) (tr : LaneTree q (NegaQ q 64) E κ 6 ℓ₁ ℓz ℓ₂ m (s + 2) 2 1 L)
    (h : List (StackTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1),
    let C : LaneChain q (NegaQ q 64) E 64 6 64 2 ℓ₁ ℓz ℓ₂ m s κ :=
      ⟨negaCoeffRep q 64, negaCtTwist E 64, idx, bE, negaRingTwist q 64, pos, lay, bits,
        negaNorm q 64, A, cs, P, 2, S, grid, Params.v1.foldOut⟩
    Ch.T = 128 → grid ⊆ Ch.C → 5 ≤ #S → cs.degree + 2 ≤ #S → C.ValidStrategy st →
    d + L ≤ Params.v1.L → C.Accepts inst tr →
    C.CollOK st (fun j => 6 * 128 * (8192 + j * 128)) h inst tr ∧
      C.CollOK st (fun _ => Params.v1.chainMSIS) h inst tr ∧
      (C.AllZero st h inst tr →
        LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A (cs.priv P)
            (8192 + (64 - d) * 128) inst (laneExt C st h inst tr) ∧
          C.FreshOK st h inst tr)) ∧
  Params.v1.T = 128 ∧ Params.v1.bNC = 2 ∧ Params.v1.ν = 2 ∧ Params.v1.stackT = 1 ∧
  Params.v1.L = 64 ∧ Params.v1.foldOut = 8192 ∧
  (∀ j < 64, 6 * 128 * (8192 + j * 128) ≤ 12484608) ∧
  16 * Params.v1.L * Params.v1.T ^ 2 * Params.v1.B = Params.v1.chainMSIS ∧
  Params.v1.chainMSIS = 16777216 ∧ 12484608 < Params.v1.chainMSIS ∧
  Params.v1.msis .chain =
    ⟨17, 2 ^ 19, 64, 2 ^ 64 - 59, 16777216⟩ ∧
  2 * Params.v1.chainMSIS < Params.v1.q

theorem v1LaneFoldChain : V1LaneFoldChain.{u} := by
  have hL : Params.v1.L = 64 := by decide
  have h21 : Params.v1.foldOut = 8192 := by decide
  have hcm : Params.v1.chainMSIS = 16777216 := by decide
  refine ⟨?_, by decide, by decide, by decide, by decide, hL, h21, fun j _ => by omega, by decide,
    hcm, by rw [hcm]; norm_num, by decide, by decide⟩
  intro q _ E _ _ bE idx ℓ₁ ℓz ℓ₂ m s κ pos lay bits A cs P S Ch grid st d L tr h inst C hT hgrid
    hS5 hSd hst hdL hA
  have hdL' : d + L ≤ 64 := hL ▸ hdL
  obtain ⟨-, -, -, -, hc, hc', hne⟩ := hst []
  have hg2 : 2 ≤ #grid := one_lt_card.mpr ⟨_, hc, _, hc', hne⟩
  obtain ⟨hcoll, hvalid⟩ := C.extract negaNorm_norm_le_iff (by norm_num) le_rfl
    (show 2 ≤ 2 ^ 1 by norm_num) Ch hgrid hg2 (show 1 + 1 ≤ #grid by omega)
    (show 3 ≤ #S by omega) (show max (2 * 2) (cs.degree + 1) < #S from max_lt (by omega) (by omega))
    hst tr h inst hA
  refine ⟨LaneChain.CollOK.mono C tr h inst (fun j _ => ?_) hcoll,
    LaneChain.CollOK.mono C tr h inst (fun j hj => ?_) hcoll, fun hz => ?_⟩
  · show 6 * Ch.T * (Params.v1.foldOut + j * Ch.T * (2 - 1)) ≤ 6 * 128 * (8192 + j * 128)
    rw [hT, h21]
    omega
  · show 6 * Ch.T * (Params.v1.foldOut + j * Ch.T * (2 - 1)) ≤ Params.v1.chainMSIS
    rw [hT, h21, hcm]
    omega
  · obtain ⟨hrel, hfr⟩ := hvalid hz
    refine ⟨hrel.mono ?_, hfr⟩
    show Params.v1.foldOut + L * Ch.T * (2 - 1) ≤ 8192 + (64 - d) * 128
    rw [hT, h21]
    omega

/-! ## Completeness of the run -/

/-- The honest prover's tree on the lane cube is accepted (the premise of `LaneChainExtraction`
about the transcripts), over any ring setting: for a norm that is the largest centred coefficient,
`1 ≤ b`, `D ≤ M` and the grid inside `C`, from an accumulator witness in `LaneAccRel` with bound `γ`
and fresh inputs in `CCSFreshRelLane` with bound `b − 1`, under the budget
`γ + L T (b − 1) ≤ γ_max`. -/
def LaneHonestChainAccepts : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ)
    (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    C.grid ⊆ Ch.C →
    ∀ (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R)))
      (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w0 : Fin m → R) (γ : ℕ),
      LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) γ inst w0 →
      γ + fr.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ fr, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) →
      C.Accepts inst (C.honestTree fr inst w0)

theorem laneHonestChainAccepts : LaneHonestChainAccepts.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t C Ch hN hb hDM hgrid fr inst w0 γ hacc hγ hfr
  exact C.honestTree_accepts hN hb hDM Ch hgrid fr inst w0 γ hacc hγ hfr

/-- Completeness of the run on the lane cube, over any ring setting: from the all-zero accumulator
with the witness `0`, under the budget `L T (b − 1) ≤ γ_max`, every state of the honest run is in
`LaneAccRel` with its tracked bound, at most `γ_max`; every output has `e* = 0`; and every step is
accepted. -/
def LaneScheduleComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ)
    (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    ∀ (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E)
      (l : List (LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m)),
      l.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ l, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.x (C.b - 1) (C.A *ᵥ f.w) f.w ∧
        f.y.2.2.2 ∈ Ch.C) →
      (∀ a ∈ C.honestRun Ch.T
          (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l,
          a.bound ≤ C.γmax ∧
            LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
        (∀ a ∈ (C.honestRun Ch.T
            (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l).tail,
          a.inst.e = 0) ∧
        C.HonestRunAccepts Ch.T
          (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l

theorem laneScheduleComplete : LaneScheduleComplete.{u} := by
  intro q _ R E _ _ _ _ D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t C Ch hN hb hDM r G l hL hl
  exact C.run_complete_zero hN hb hDM Ch r G l hL hl

/-! ## v1's instance -/

local instance : Fact (Exec.NonSquare v1Modulus 2) := ⟨Exec.nonSquare_v1⟩

/-- v1's `E = F_q[u]/(u² − 2)`. -/
local notation "E₂" => Exec.Fq2 v1Modulus 2

/-- v1's ring `F_q[X]/(X^64 + 1)`. -/
local notation "Rq" => NegaQ v1Modulus 64

/-- The elements `{0,1}^19 ≃ Fin 2^19` of a step of `2^19` positions. -/
noncomputable def pos₁₉ : (Fin 19 → Bool) ≃ Fin (2 ^ 19) :=
  Fintype.equivFinOfCardEq (by simp)

/-- A span layout with one lane per column: column `c ≠ 0` of `{0,1}^{25}` holds one digit, on
coefficient `idx₆(c_lo)` of element `pos₁₉(c_hi)`, and column `0` holds none. -/
noncomputable def bitLayout : SpanLayout (6 + 19) (2 ^ 19) 64 where
  width c := if c = (fun _ => false) then 0 else 1
  lane x := (pos₁₉ fun j => x.1 (Fin.natAdd 6 j), idx₆ fun j => x.1 (Fin.castAdd 19 j))
  lane_injective := by
    rintro ⟨c, i⟩ ⟨c', i'⟩ h
    simp only [Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    have hc : c = c' := by
      funext k
      refine Fin.addCases (fun j => ?_) (fun j => ?_) k
      · exact congrFun h.2 j
      · exact congrFun h.1 j
    subst hc
    have : Subsingleton (Fin (if c = (fun _ => false) then 0 else 1)) := by
      split_ifs <;> infer_instance
    rw [Subsingleton.elim i i']

/-- A CCS whose rows are the `2^25` lanes, at v1's shape: four matrices and DR-032's row
`a · b + s⁷ = c` with `a = b = c = z_x` and `s = 0` for every `x`, so `z_x² = z_x`, which every
bit satisfies. -/
def laneBoolCCS : FieldCCS (ZMod v1Modulus) (6 + 19) (6 + 19) 4 :=
  ⟨fun l x b => if l = 3 then 0 else if b = x then 1 else 0,
    [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]⟩

theorem laneBoolCCS_degree : laneBoolCCS.degree = 7 :=
  rfl

theorem laneBoolCCS_sat : laneBoolCCS.Sat fun _ => 1 := fun x => by
  simp [laneBoolCCS, FieldCCS.rowVal, FieldCCS.mulVec]

/-- For every key, `laneBoolCCS` has a fresh witness with bound `1` under `bitLayout`, without
public columns: the layout's encoding of the all-ones vector, each column's digit `1` on its lane. -/
theorem exists_laneBoolFresh (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq) :
    ∃ w, CCSFreshRelLane (negaCoeffRep v1Modulus 64) (negaNorm v1Modulus 64) A
      (bitLayout.toLayout v1Modulus) laneBoolCCS ∅ 0 1 (A *ᵥ w) w := by
  have h1 : ((1 : ZMod v1Modulus).valMinAbs).natAbs = 1 := by
    rw [ZMod.valMinAbs_def_pos, ZMod.val_one, ite_eq_left (by norm_num [v1Modulus])]
    rfl
  obtain ⟨w, -, hw⟩ := exists_ccsFreshLane (negaCoeffRep v1Modulus 64) negaNorm_norm_le_iff
    bitLayout A laneBoolCCS ∅ 0 rfl (fun _ h => by simp at h) laneBoolCCS_sat
    fun c _ hc => by simp [bitLayout, hc, h1]
  exact ⟨w, hw⟩

/-- The path on the lane cube whose every coordinate, `λ⃗` included, is `0`. -/
def laneZeroPath : StackPath E₂ 6 (6 + 19) 3 :=
  ((fun _ => 0, fun _ => 0, 0, fun _ => 0), fun _ => 0)

theorem laneZeroPath_mem :
    laneZeroPath ∈ mergedPaths univE 6 (6 + 19) ×ˢ Fintype.piFinset fun _ : Fin 3 => univE := by
  simp only [laneZeroPath, mergedPaths, mem_product, Fintype.mem_piFinset]
  exact ⟨⟨fun _ => mem_univE _, fun _ => mem_univE _, mem_univE _, fun _ => mem_univE _⟩,
    fun _ => mem_univE _⟩

/-- The all-zero accumulator, at the point `0` with the multipliers `0`, is in `LaneAccRel` with
bound `0` at `w = 0`. -/
theorem laneAcc₀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq) :
    LaneAccRel (Exec.Fq2.basis (q := v1Modulus) (r := 2)) (negaRingTwist v1Modulus 64) pos₁₉
      (bitLayout.toLayout v1Modulus) (negaNorm v1Modulus 64) A (laneBoolCCS.priv ∅) 0
      (⟨0, 0, 0, 0, 0, 0, 0⟩ : StackAccInst Rq E₂ κ (6 + 19) 4 64 2 1) 0 :=
  laneAccRel_zero _ _ pos₁₉ _ _ A _ 0 0 0

/-! ## Non-vacuity of the run's extraction -/

/-- `LaneChainExtraction`'s hypotheses hold together on a run of `64` folds at v1's instance at
`2^19` positions, for every key `A` of `κ` rows and `2^19` columns and every challenge set with
`T = 128` and `5^64` elements: the ring `F_q[X]/(X^64 + 1)` over `q = 2^64 − 59` with its
coefficients, its norm and the ring twist, `E = F_q[u]/(u² − 2)` with its basis and all `q²` of its
elements as the front end's grid, `64` coefficient slots, the twist `negaCtTwist E 64`, the layout
`bitLayout`, the `6` readings at `bits₆`, `b = 2`, `γ_max = v1.foldOut`, the challenge set as the
grid of `σ`, `δ`, `α_f` and `c`, `ν = 2` stacked rows with `t = 1`, a CCS of degree `7` on the
lane cube with `4` matrices, a valid strategy, and a tree of `64` folds that the verifier accepts.
The witness is the honest prover's tree on the encoded fresh input, from the all-zero
accumulator. The `example` after it feeds the hypotheses to `laneChainExtraction`. -/
def LaneChainNonVacuous : Prop :=
  ∀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq)
    (Ch : ChallengeSet (negaNorm v1Modulus 64)), Ch.T = 128 → #Ch.C = 5 ^ 64 →
    let C : LaneChain v1Modulus Rq E₂ 64 6 64 2 19 (6 + 19) 3 (2 ^ 19) 4 κ :=
      ⟨negaCoeffRep v1Modulus 64, negaCtTwist E₂ 64, idx₆, Exec.Fq2.basis,
        negaRingTwist v1Modulus 64, pos₁₉, bitLayout.toLayout v1Modulus, bits₆,
        negaNorm v1Modulus 64, A, laneBoolCCS, ∅, 2, univE, Ch.C, Params.v1.foldOut⟩
    ∃ (st : List (StackTuple Rq E₂ 6 (6 + 19) 3) → StackPick Rq E₂ 6 (6 + 19) 3) (L : ℕ)
      (tr : LaneTree v1Modulus Rq E₂ κ 6 19 (6 + 19) 3 (2 ^ 19) (4 + 2) 2 1 L)
      (inst : StackAccInst Rq E₂ κ (6 + 19) 4 64 2 1),
      L = Params.v1.L ∧ C.cs.degree = 7 ∧ #C.S = (2 ^ 64 - 59) ^ 2 ∧
      (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin 64, cabs ((C.cr.rep x).coeff i) ≤ B) ∧ 1 ≤ C.b ∧
      64 ≤ 64 ∧ 2 ≤ 2 ^ 1 ∧ C.grid ⊆ Ch.C ∧ 2 ≤ #C.grid ∧ 1 + 1 ≤ #C.grid ∧ 3 ≤ #C.S ∧
      max (2 * C.b) (C.cs.degree + 1) < #C.S ∧
      (∀ h, (st h).τ.1 ∈ mergedPaths C.S 6 (6 + 19) ×ˢ Fintype.piFinset (fun _ : Fin 3 => C.S) ∧
        (st h).τ.2 ∈ C.grid ∧ (st h).δ ∈ C.grid ∧ (st h).α ∈ C.grid ∧ (st h).c ∈ C.grid ∧
        (st h).c' ∈ C.grid ∧ (st h).c ≠ (st h).c') ∧
      C.Accepts inst tr

theorem laneChainNonVacuous : LaneChainNonVacuous := by
  intro κ A Ch hT hC C
  obtain ⟨w1, hw1⟩ := exists_laneBoolFresh κ A
  obtain ⟨c₀, hc₀, c₁, hc₁, hne⟩ := one_lt_card.mp (show 1 < #Ch.C by rw [hC]; norm_num)
  have hcardS : #univE = (2 ^ 64 - 59) ^ 2 := card_univE
  have hacc := C.honestTree_accepts negaNorm_norm_le_iff (by norm_num) (by norm_num)
    Ch (subset_refl _) (List.replicate 64 (0, w1)) _ 0 0 (laneAcc₀ κ A)
    (by
      show 0 + (List.replicate 64 _).length * Ch.T * (2 - 1) ≤ Params.v1.foldOut
      rw [List.length_replicate, hT]
      decide)
    (fun f hf => by
      rw [List.eq_of_mem_replicate hf]
      exact hw1)
  refine ⟨fun _ => ⟨(laneZeroPath, c₀), c₀, c₀, c₀, c₁⟩, _, _, _, List.length_replicate ..,
    laneBoolCCS_degree, hcardS, negaNorm_norm_le_iff, by norm_num, by norm_num, by norm_num,
    subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num,
    by show 1 + 1 ≤ #Ch.C; rw [hC]; norm_num, by show 3 ≤ #univE; rw [hcardS]; norm_num, ?_,
    fun _ => ⟨laneZeroPath_mem, hc₀, hc₀, hc₀, hc₀, hc₁, hne⟩, hacc⟩
  show max (2 * 2) (laneBoolCCS.degree + 1) < #univE
  rw [laneBoolCCS_degree, hcardS]
  norm_num

example (h : LaneChainNonVacuous) (Ch : ChallengeSet (negaNorm v1Modulus 64))
    (hT : Ch.T = 128) (hC : #Ch.C = 5 ^ 64) : True := by
  rcases h 17 0 Ch hT hC with ⟨st, L, tr, inst, -, -, -, hN, hb, hDM, hn, hgrid, hσ, hα, hS3,
    hSd, hst, hA⟩
  exact (fun _ => trivial) (laneChainExtraction.{0} v1Modulus Rq E₂ 64 6 64 2 19 (6 + 19) 3
    (2 ^ 19) 4 17 1 _ Ch st hN hb hDM hn hgrid hσ hα hS3 hSd hst L tr [] inst hA)

/-! ## Non-vacuity of v1's step targets -/

open Classical in
/-- `V1LaneStepTreeSS`'s hypotheses and `V1LaneBindKnowledge`'s hold together at v1's instance at
`2^19` positions, for every key `A` of `κ` rows and `2^19` columns and every challenge set with
`T = 128` and `5^64` elements, with the front end's trees with every node's children all `q²`
elements of `E`, `λ⃗` included, and the fold's every node's children the whole challenge set. The
prover is the honest prover (`laneStepHonest`) on the all-zero accumulator and the encoded fresh
input, with output bound `γ = T = 128`. It is accepted at every leaf, two leaves differ only in
`c`, the shape is within the binding route's budget, and the accepted fraction over the binding
route's tuples is `ε = 1`. The `example` after it feeds the hypotheses to `v1LaneStepTreeSS` and
`v1LaneBindKnowledge`. -/
def V1LaneStepNonVacuous : Prop :=
  ∀ (κ : ℕ) (A : Matrix (Fin κ) (Fin (2 ^ 19)) Rq)
    (Ch : ChallengeSet (negaNorm v1Modulus 64)), Ch.T = 128 → #Ch.C = 5 ^ 64 →
  ∃ (P : Finset (Fin (6 + 19) → Bool)) (x : (Fin (6 + 19) → Bool) → ZMod v1Modulus)
    (inst : StackAccInst Rq E₂ κ (6 + 19) 4 64 2 1)
    (cm1 : Fin κ → Rq) (pr : StackStepProver Rq E₂ 6 (6 + 19) 3 (4 + 2) 2 (2 ^ 19) 1) (γ : ℕ)
    (S : Finset E₂) (τ₀ : StackPath E₂ 6 (6 + 19) 3 × Rq) (δ₀ α₀ c c' : Rq),
    let Tα : ChallengeTree E₂ (6 + 19) := fun _ _ => S
    let Tβ : (Fin (6 + 19) → E₂) → ChallengeTree E₂ 6 := fun _ _ _ => S
    let Sγ : (Fin (6 + 19) → E₂) → (Fin 6 → E₂) → Finset E₂ := fun _ _ => S
    let Tr : (Fin (6 + 19) → E₂) → (Fin 6 → E₂) → E₂ → ChallengeTree E₂ (6 + 19) :=
      fun _ _ _ _ _ => S
    let Tlam : MergedPath E₂ 6 (6 + 19) → ChallengeTree E₂ 3 := fun _ _ _ => S
    let Sσ : StackPath E₂ 6 (6 + 19) 3 → Finset Rq := fun _ => Ch.C
    let Sδ : StackPath E₂ 6 (6 + 19) 3 × Rq → Finset Rq := fun _ => Ch.C
    let Sα : StackPath E₂ 6 (6 + 19) 3 × Rq → Rq → Finset Rq := fun _ _ => Ch.C
    let Sc : StackPath E₂ 6 (6 + 19) 3 × Rq → Rq → Rq → Finset Rq := fun _ _ _ => Ch.C
    let Γ := stackTree Tα Tβ Sγ Tr Tlam
    let Γ' := stackSTree Γ Sσ
    let Acc := LaneStepAccepts (negaCoeffRep v1Modulus 64) (negaCtTwist E₂ 64) idx₆
      Exec.Fq2.basis (negaRingTwist v1Modulus 64) pos₁₉ (bitLayout.toLayout v1Modulus) bits₆
      (negaNorm v1Modulus 64) A 2 γ laneBoolCCS P x inst cm1 pr
    let X := stepTuples (stackPaths S 6 (6 + 19) 3 ×ˢ Ch.C) Ch.C
    laneBoolCCS.degree ≤ 7 ∧ (∀ i pre, 2 ≤ #(Tα i pre)) ∧ (∀ α i pre, 2 ≤ #(Tβ α i pre)) ∧
    (∀ α βlo, 3 ≤ #(Sγ α βlo)) ∧ (∀ α βlo γ' i pre, 9 ≤ #(Tr α βlo γ' i pre)) ∧
    (∀ ρ i pre, 2 ≤ #(Tlam ρ i pre)) ∧
    (∀ π ∈ Γ, Sσ π ⊆ Ch.C ∧ 2 ≤ #(Sσ π)) ∧ (∀ τ ∈ Γ', Sδ τ ⊆ Ch.C ∧ 2 ≤ #(Sδ τ)) ∧
    (∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, Sα τ δ ⊆ Ch.C ∧ 2 ≤ #(Sα τ δ)) ∧
    (∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ, Sc τ δ α ⊆ Ch.C ∧ 2 ≤ #(Sc τ δ α)) ∧
    (∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → Acc y) ∧ StepTreeLeaf Γ' Sδ Sα Sc (τ₀, δ₀, α₀, c) ∧
    StepTreeLeaf Γ' Sδ Sα Sc (τ₀, δ₀, α₀, c') ∧ c ≠ c' ∧
    #S = (2 ^ 64 - 59) ^ 2 ∧ LaneStep.V1LaneBindShape 19 3 7 ∧
    (#{y ∈ X | Acc y} : ℚ) / #X = 1

open Classical in
theorem v1LaneStepNonVacuous : V1LaneStepNonVacuous := by
  intro κ A Ch hT hC
  obtain ⟨w1, hw1⟩ := exists_laneBoolFresh κ A
  obtain ⟨c₀, hc₀, c₁, hc₁, hne⟩ := one_lt_card.mp (show 1 < #Ch.C by rw [hC]; norm_num)
  have hcomp := lane_step_complete (negaCoeffRep v1Modulus 64) (negaCtTwist E₂ 64) idx₆
    Exec.Fq2.basis (negaRingTwist v1Modulus 64) pos₁₉ (bitLayout.toLayout v1Modulus) bits₆
    negaNorm_norm_le_iff (b := 2) (by norm_num) le_rfl Ch A laneBoolCCS ∅ 0
    ⟨0, 0, 0, 0, 0, 0, 0⟩ hw1 (laneAcc₀ κ A)
  have h128 : 0 + Ch.T * (2 - 1) = 128 := by rw [hT]
  refine ⟨∅, 0, ⟨0, 0, 0, 0, 0, 0, 0⟩, A *ᵥ w1, laneStepHonest
    (negaCoeffRep v1Modulus 64) (negaCtTwist E₂ 64) idx₆ Exec.Fq2.basis
    (negaRingTwist v1Modulus 64) pos₁₉ (bitLayout.toLayout v1Modulus) bits₆ 2 laneBoolCCS ∅ 0
    ⟨0, 0, 0, 0, 0, 0, 0⟩ (A *ᵥ w1) 0 w1, 128, univE, (laneZeroPath, c₀), c₀, c₀, c₀, c₁, ?_⟩
  intro Tα Tβ Sγ Tr Tlam Sσ Sδ Sα Sc Γ Γ' Acc X
  have hS : #univE = (2 ^ 64 - 59) ^ 2 := card_univE
  have hAcc : ∀ y : StackTuple Rq E₂ 6 (6 + 19) 3, y.2.2.2 ∈ Ch.C → Acc y := fun y hy => by
    have h := (hcomp y hy).1
    rwa [h128] at h
  have hτ₀ : (laneZeroPath, c₀) ∈ Γ' :=
    ⟨mem_stackTree_const.mpr laneZeroPath_mem, hc₀⟩
  have hX0 : 0 < #X := by
    rw [card_stepTuples, card_product, card_stackPaths, hS, hC]
    positivity
  refine ⟨by rw [laneBoolCCS_degree], fun _ _ => by show 2 ≤ #univE; rw [hS]; norm_num,
    fun _ _ _ => by show 2 ≤ #univE; rw [hS]; norm_num,
    fun _ _ => by show 3 ≤ #univE; rw [hS]; norm_num,
    fun _ _ _ _ _ => by show 9 ≤ #univE; rw [hS]; norm_num,
    fun _ _ _ => by show 2 ≤ #univE; rw [hS]; norm_num,
    fun _ _ => ⟨subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num⟩,
    fun _ _ => ⟨subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num⟩,
    fun _ _ _ _ => ⟨subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num⟩,
    fun _ _ _ _ _ _ => ⟨subset_refl _, by show 2 ≤ #Ch.C; rw [hC]; norm_num⟩,
    fun y hy => hAcc y hy.2.2.2, ⟨hτ₀, hc₀, hc₀, hc₀⟩, ⟨hτ₀, hc₀, hc₀, hc₁⟩, hne, hS,
    by unfold LaneStep.V1LaneBindShape laneUnits; decide, ?_⟩
  have hall : {y ∈ X | Acc y} = X := filter_true_of_mem fun y hy => by
    simp only [X, stepTuples, mem_product] at hy
    exact hAcc y hy.2.2.2
  rw [hall, div_self (by exact_mod_cast hX0.ne')]

example (h : V1LaneStepNonVacuous) : True := by
  obtain ⟨P, x, inst, cm1, pr, γ, S, τ₀, δ₀, α₀, c, c', hdeg, hα, hβ, hγ, hr, hlam, hSσ, hSδ,
    hSα, hSc, hacc, h₀, h₀', hne, hS, hshape, hε⟩ := h 17 0 nega64ChallengeSet
      nega64ChallengeSet_T card_nega64ChallengeSet
  have htree := (LaneStep.v1LaneStepTreeSS.{0}).2 v1Modulus E₂ Exec.Fq2.basis 19 (6 + 19) 3
    (2 ^ 19) 4 17 γ idx₆ pos₁₉ (bitLayout.toLayout v1Modulus) bits₆ laneBoolCCS P x
    nega64ChallengeSet 0 inst cm1 pr _ _ _ _ _ _ _ _ _ hdeg hα hβ hγ hr hlam hSσ hSδ hSα hSc hacc
    τ₀ δ₀ α₀ c c' h₀ h₀' hne
  have hbind := LaneStep.v1LaneBindKnowledge.{0} v1Modulus E₂ Exec.Fq2.basis S (2 ^ 19)
    17 γ 19 (6 + 19) 3 4 7 idx₆ pos₁₉ (bitLayout.toLayout v1Modulus) bits₆ laneBoolCCS P x
    nega64ChallengeSet 0 inst cm1 pr hS card_nega64ChallengeSet hdeg hshape
  have hτ : v1BindThreshold (laneUnits 6 19 2 7 + 3) ≤ 1 := by
    rw [laneUnits_v1.1]
    exact (v1_bindThreshold_le (by norm_num)).2.2.1.le.trans (by norm_num)
  exact (fun _ _ => trivial) htree (hbind.2.2 (by rw [hε]; exact hτ))

/-! ## Axiom audit: the targets and their helpers at v1's instance -/

#audit_axioms ProtogaLattice.Tests.LaneRun.laneChainExtraction
#audit_axioms ProtogaLattice.Tests.LaneRun.v1LaneFoldChain
#audit_axioms ProtogaLattice.Tests.LaneRun.laneHonestChainAccepts
#audit_axioms ProtogaLattice.Tests.LaneRun.laneScheduleComplete
#audit_axioms ProtogaLattice.Tests.LaneRun.laneBoolCCS_degree
#audit_axioms ProtogaLattice.Tests.LaneRun.laneBoolCCS_sat
#audit_axioms ProtogaLattice.Tests.LaneRun.exists_laneBoolFresh
#audit_axioms ProtogaLattice.Tests.LaneRun.laneZeroPath_mem
#audit_axioms ProtogaLattice.Tests.LaneRun.laneAcc₀
#audit_axioms ProtogaLattice.Tests.LaneRun.laneChainNonVacuous
#audit_axioms ProtogaLattice.Tests.LaneRun.v1LaneStepNonVacuous

end ProtogaLattice.Tests.LaneRun
