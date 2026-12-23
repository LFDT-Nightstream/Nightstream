import ProtogaLattice.Proofs.Accumulation.Hash.Degree
import ProtogaLattice.Proofs.Accumulation.Hash.Fields
import ProtogaLattice.Proofs.Accumulation.Hash.Step
import ProtogaLattice.Proofs.Transcript.Code.ExtractBound
import tests.Meta.AxiomAudit
import tests.V1.TwoSlotClosed

/-!
# The accumulation relation at v1

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2. Paper: ePrint
2025/753, Remark 5.4 and Construction 10.4. Each `def … : Prop` states one claim, and the
`theorem` after it proves it from the library.

* `V1StepSystemDegree`: the system of polynomial equations of each step circuit of `v1Steps`
  (`tests.V1.TwoSlotClosed`) has degree at most `7`, the degree of the circuit's CCS.
* `V1AccumulatorInRelation`: a small instance of the instantiated relation. The field is v1's,
  used as the base and as the challenge field. The code is the Reed-Solomon code of rate `1/16`
  on the `32` points `2^j`, and the tree has v1's shape: three children a node, digests of four
  elements, rate `12` and capacity `4`, with one element a leaf. The system is the one equation
  `w₀ w₁ = x` at `x = 6`, `w = (2, 3)`. The fresh accumulator of that pair is in the relation,
  and so is the accumulator that one step makes of the pair and that fresh accumulator, at every
  value of the challenges and for every oracle. The decider accepts it. The decider is not
  computable, since `P̂` is a sum of polynomials, so this is a theorem and not a `#guard`.
* `V1CodeExtraction`: `SpongeTree.extract_adversary_ne_le` at v1's tree and the interleaved
  Reed-Solomon code on the points `2^j`, with its share in closed form.
-/

namespace ProtogaLattice.Tests.AccumulationJoin

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotIVC ProtogaLattice.Tests.TwoSlotClosed

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- At v1 with `K` children, for the light and the refresh kind: the step CCS has degree `7`, and
its system of polynomial equations has degree at most `7` (Definition 5.1's `d`). -/
def V1StepSystemDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (kind : CircuitKind),
    let cs := (v1Steps h8 K hK seed circuits B lays words).cs kind
    cs.degree = 7 ∧ cs.toSystem.degree ≤ 7

theorem v1StepSystemDegree (K : ℕ) (hK : K + 1 < 2 ^ 32) : V1StepSystemDegree K hK :=
  fun h8 seed circuits B lays words kind => by
    intro cs
    have hd : cs.degree = 7 := by cases kind <;> rfl
    exact ⟨hd, hd ▸ cs.toSystem_degree_le⟩

/-! ## A small accumulator in the instantiated relation -/

local notation "Fq" => ZMod Q

/-- One equation in one public and two witness variables: `w₀ w₁ = x`. -/
noncomputable def toySystem : EquationSystem Fq 0 1 2 :=
  ⟨fun _ => MvPolynomial.X (.inr 0) * MvPolynomial.X (.inr 1) - MvPolynomial.X (.inl 0)⟩

def toyX : Fin 1 → Fq := ![6]

def toyW : Fin 2 → Fq := ![2, 3]

theorem toySystem_sat : toySystem.Sat (K := Fq) toyX toyW := by
  intro i
  simp only [EquationSystem.rowVal, toySystem, toyX, toyW, map_sub, map_mul, MvPolynomial.aeval_X,
    Sum.elim_inr, Sum.elim_inl, Matrix.cons_val_zero, Matrix.cons_val_one]
  norm_num

/-- The `32` points `1, 2, …, 2^31` of v1's field. -/
def v1Points : Fin (2 ^ 5) → Fq := RoK.Code.ReedSolomon.geomPoints 2 (2 ^ 5)

theorem v1Points_injective : Function.Injective v1Points :=
  Params.v1_geomPoints_injective_of_le (by norm_num)

/-- The Reed-Solomon code of message length `2` on the points `2^j`, of rate `1/16`. -/
def v1Code : RoK.Code.LinearCode Fq 2 (2 ^ 5) :=
  RoK.Code.ReedSolomon.code v1Points v1Points_injective (by norm_num)

/-- A tree of v1's shape for a word over `F_q`: three children a node, one element a leaf,
digests of four elements. -/
abbrev accTree (leafRoot nodeRoot : Fin 4 → Fq) : RoK.HashTree.SpongeTree Fq 4 :=
  ⟨3, 1, 4, leafRoot, nodeRoot⟩

/-- An element of `F_q` as a leaf of one element. -/
def rowOne (leafRoot nodeRoot : Fin 4 → Fq) : Fq ≃ₗ[Fq] (accTree leafRoot nodeRoot).Leaf :=
  (LinearEquiv.funUnique (Fin 1) Fq Fq).symm

/-- At v1's field, for every tree of v1's shape, every oracle and every value of the challenges:
the fresh accumulator of the pair `(toyX, toyW)` is in the two-field accumulation relation at the
Reed-Solomon code on the points `2^j`; the accumulator that one step makes of that pair and that
accumulator is in the relation; the decider accepts it; and it is in `rsAccRelation` on those
points. -/
def V1AccumulatorInRelation : Prop :=
  ∀ (leafRoot nodeRoot : Fin 4 → Fq) (O : RoK.Block Fq 12 4 → RoK.Block Fq 12 4) (h : ℕ)
    (τ₁ : Fin 0 → Fq) (γ : Fin 1 → Fq) (α : Fin 5 → Fq),
    let T := accTree leafRoot nodeRoot
    let φ := rowOne leafRoot nodeRoot
    let C := (v1Code.extend Fq).onCube
    let fresh : AccInstance T.Digest Fq 0 1 5 × AccWitness Fq 2 5 :=
      (⟨accCommit T O h φ (freshWord C toyW), freshClaim C τ₁ toyX toyW⟩,
        ⟨freshWord C toyW, liftMsg toyW⟩)
    let acc := accumulate (accCommit T O h φ) C toySystem 1 (fun _ : Fin 1 => τ₁) γ α
      (fun _ => toyX) (fun _ => toyW) (fun _ : Fin 1 => fresh.1) (fun _ => fresh.2)
    fieldsAccRelation T O h φ v1Code toySystem fresh.1 fresh.2 ∧
      fieldsAccRelation T O h φ v1Code toySystem acc.1 acc.2 ∧
      treeDecider T O h φ (v1Code.extend Fq) toySystem acc.1 acc.2 = true ∧
      rsAccRelation T O h φ v1Points v1Points_injective (by norm_num) toySystem acc.1 acc.2

theorem v1AccumulatorInRelation : V1AccumulatorInRelation := by
  intro leafRoot nodeRoot O h τ₁ γ α T φ C fresh acc
  have hfresh : fieldsAccRelation T O h φ v1Code toySystem fresh.1 fresh.2 :=
    ⟨rfl, rfl, freshClaim_holds C toySystem toySystem_sat τ₁⟩
  have hacc : fieldsAccRelation T O h φ v1Code toySystem acc.1 acc.2 :=
    (accumulate_complete (lam := 1) (ρ := 0) (accCommit T O h φ) C toySystem (fun _ : Fin 1 => τ₁)
      (fun _ => toyX) (fun _ => toyW) (fun _ : Fin 1 => fresh.1) (fun _ => fresh.2) (by norm_num)
      (fun _ => toySystem_sat) (fun _ => hfresh) 0 γ 0 α 0 0).2.2.1
  exact ⟨hfresh, hacc, (treeDecider_iff T O h φ toySystem acc.1 acc.2 _).mpr hacc,
    (fieldsAccRelation_reedSolomon_iff T O h φ toySystem acc.1 acc.2 v1Points v1Points_injective
      (by norm_num)).mp hacc⟩

/-! ## The code extractor at v1 -/

open Classical Finset Equiv RoK RoK.HashTree RoK.Code in
/-- `SpongeTree.extract_adversary_ne_le` at v1's sponge (rate `12`, capacity `4` over
`2^64 − 59`), a tree of three children a node and digests of four elements whose leaf holds
`width` symbols, and the `width`-interleaving of the Reed-Solomon code of message length `k` on
the `n ≤ 2^25` points `2^j`, corrected a row at a time by interpolation. An adversary of at most
`Q'` queries outputs a root, a set `S` of positions and an opening for each. With
`N = Q' + n · verifyCalls` at most `q^12`, the share of the permutations on which every opening
of `S` verifies at its position, `S` misses fewer than `n − k + 1` positions, and the extractor
on the adversary's queries fails is at most
`(N² + #roots · N)/(q^4 − 1) + (4 N (N − 1) + 8 N)/q^4`. -/
def V1CodeExtraction : Prop :=
  ∀ (width k n h : ℕ) (leafRoot nodeRoot : Fin 4 → Fq) (roots : Finset (Fin 4 → Fq)) (Q' : ℕ),
    0 < width → k ≤ n → n ≤ 2 ^ 25 →
    let T : SpongeTree Fq 4 := ⟨3, width, 4, leafRoot, nodeRoot⟩
    let C : Set (Fin n → T.Leaf) :=
      interleave (ReedSolomon.words (ReedSolomon.geomPoints (2 : Fq) n) k : Set (Fin n → Fq))
        width
    let ec : (Fin n → Option T.Leaf) → Option (Fin n → T.Leaf) :=
      correctRows (ReedSolomon.correct (ReedSolomon.geomPoints (2 : Fq) n) k)
    ∀ A : OracleComp (PermQuery (Block Fq 12 4)) (Block Fq 12 4) (T.Openings n),
    leafRoot ∈ roots → nodeRoot ∈ roots → A.QueryBound Q' →
    Q' + n * T.verifyCalls 12 h ≤ Q ^ 12 →
    (#{σ : Perm (Block Fq 12 4) | T.OpensAll σ h (A.run (PermQuery.answer σ)) ∧
        #(A.run (PermQuery.answer σ)).2.1ᶜ < n - k + 1 ∧
        ((∃ U ∈ C, (∀ j ∈ (A.run (PermQuery.answer σ)).2.1,
              ((A.run (PermQuery.answer σ)).2.2 j).1 = U j) ∧
            T.extract ec h (A.run (PermQuery.answer σ)).2.1 (A.trace (PermQuery.answer σ))
              (A.run (PermQuery.answer σ)).1 ≠ some U) ∨
          ∃ U, T.extract ec h (A.run (PermQuery.answer σ)).2.1 (A.trace (PermQuery.answer σ))
              (A.run (PermQuery.answer σ)).1 = some U ∧
            ¬ (U ∈ C ∧ ∀ j ∈ (A.run (PermQuery.answer σ)).2.1,
              ((A.run (PermQuery.answer σ)).2.2 j).1 = U j))} : ℚ) /
        (Fintype.card (Block Fq 12 4)).factorial ≤
      (((Q' + n * T.verifyCalls 12 h) ^ 2 + #roots * (Q' + n * T.verifyCalls 12 h) : ℕ) : ℚ) /
          (Q ^ 4 - 1 : ℕ) +
        ((4 * ((Q' + n * T.verifyCalls 12 h) * (Q' + n * T.verifyCalls 12 h - 1)) +
            8 * (Q' + n * T.verifyCalls 12 h) : ℕ) : ℚ) / (Q ^ 4 : ℕ)

open Classical Finset Equiv RoK RoK.HashTree RoK.Code in
theorem v1CodeExtraction : V1CodeExtraction := by
  intro width k n h leafRoot nodeRoot roots Q' hw hk hn T C ec A hleaf hnode hA hN
  have hq : Fintype.card Fq = Q := ZMod.card Q
  have hx := Params.v1_geomPoints_injective_of_le hn
  have hec : IsErasureCorrector C (n - k + 1) ec :=
    isErasureCorrector_correctRows (ReedSolomon.isErasureCorrector_correct hx hk) hw
  have hb := T.extract_adversary_ne_le (r := 12) hleaf hnode (show 0 < 4 by norm_num)
    (show 4 ≤ 12 by norm_num) (show 3 * 4 ≤ 12 by norm_num) h hec hA (by rw [hq]; exact hN)
    (by rw [hq, Params.v1Modulus_eq]; norm_num)
  rw [hq] at hb
  exact hb

end ProtogaLattice.Tests.AccumulationJoin

#audit_axioms ProtogaLattice.Tests.AccumulationJoin.v1StepSystemDegree
#audit_axioms ProtogaLattice.Tests.AccumulationJoin.toySystem_sat
#audit_axioms ProtogaLattice.Tests.AccumulationJoin.v1Points_injective
#audit_axioms ProtogaLattice.Tests.AccumulationJoin.v1AccumulatorInRelation
#audit_axioms ProtogaLattice.Tests.AccumulationJoin.v1CodeExtraction
