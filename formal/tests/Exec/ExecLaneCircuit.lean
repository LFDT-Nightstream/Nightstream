import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-030's F′ on the lane cube: its gadgets

DR-030 (`paper/decisions/DR-030-hybrid-encoding.md`, unit H4) regenerates F′ for the step on the
lane cube. `Implementation.Circuits.Lane.Weights` holds the gadgets that differ from DR-027's: the multipliers
from the generators `(r, λ⃗, μ_0, K)`, the input's weights, and the output's multipliers. Each
`def … : Prop` states one claim and the `theorem` after it proves it from the library.

* `LaneKFromTwoProducts`: the output's vector `K(c)` at every `t` is the twisted read of two
  products in `R_q`, so F′ computes all `N` multipliers of a matrix claim from two ring products.
* `LaneOutputMultipliers`: the rows of `laneWtKFC` give the spec's output multipliers `laneWtKC`.
* `LaneVerifierCircuit`: the verifier on the lane cube (`Implementation.Circuits.Lane.Verifier`), the
  transcript, the check enabled by `e` and the fold. With `e ≠ 0` and the fold index below the
  cap, its rows give `laneFsVerify`'s acceptance of the proof's encoding, with the circuit's result
  as `laneOut`; when `e = 0` or `laneFsVerify` accepts, the prover's assignment satisfies them; and
  the result depends only on the columns below its end.
* `LaneVerifierHonest`: the prover's assignment satisfies every row on the honest prover's proof,
  under `laneFsVerify_honest`'s hypotheses.
-/

namespace ProtogaLattice.Tests.ExecLaneCircuit

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit

/-- `K_t(c) = ct(ê(β_lo) · c · X^t)` is the twisted read of `tw(a_b) · c` in each coordinate `b`
of `ê(β_lo)`. -/
def LaneKFromTwoProducts : Prop :=
  ∀ (q r N M ℓ₀ : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (c : RqC q N) (βlo : Fin ℓ₀ → Fq2 q r) (t : Fin N),
    kCoeffLC idx c βlo t =
      ⟨twReadC (negaTwRC (fun j => (eqLoC idx βlo j).re) * c) t,
        twReadC (negaTwRC (fun j => (eqLoC idx βlo j).im) * c) t⟩

theorem laneKFromTwoProducts : LaneKFromTwoProducts :=
  fun _ _ _ _ _ _ _ _ idx c βlo t => kCoeffLC_eq_twRead idx c βlo t

/-- Over a table that evaluates to `eqVec β_lo`, with the weights and the carried point of a
linear accumulator equation `L`, the rows of `laneWtKFC` give `laneWtKC` at `L`. -/
def LaneOutputMultipliers : Prop :=
  ∀ (q r : ℕ) [NeZero q] [Fact (Odd q)] [Fact q.Prime] [Fact (NonSquare q r)] (N ℓ₀ ℓ₁ M s : ℕ)
    [NeZero N] (hq : 2 * N < q) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (Tβ : List (ELin q))
    (ω : Fin ((s + 1) * 2) → RLin q N) (rc ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (L : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (βlo : Fin ℓ₀ → Fq2 q r) (n : ℕ)
    (env : Env q),
    Tβ.map (fun p => (p.eval env : Fq2 q r)) = (eqVec βlo).toList →
    (∀ i, (ω i).eval env = L.ω i) → (∀ j, ((rc j).eval env : Fq2 q r) = L.r j) →
    (laneWtKFC r hq idx Tβ ω rc ρ).Spec n env → ∀ l t,
      (((laneWtKFC r hq idx Tβ ω rc ρ).main.output n l t).eval env : Fq2 q r) =
        laneWtKC idx L βlo (fun j => (ρ j).eval env) l t

theorem laneOutputMultipliers : LaneOutputMultipliers :=
  fun _ r _ _ _ _ _ _ _ _ _ _ hq idx Tβ ω rc ρ L βlo n env hTβ hω hrc h l t =>
    laneWtKFC_sound r hq idx Tβ ω rc ρ L βlo n env hTβ hω hrc h l t

local notation "Q" => Params.v1Modulus

/-- The verifier on the lane cube as a circuit, over v1's prime for a ring of `N ≤ 64`
coefficients, for a statement, the forms `dig` of its accumulator's digest and a proof, all
depending only on the columns below `m`, at most `2^32 − 1` rounds, `ℓ₂ < 2^32` and `t ≥ 1`: with
`e ≠ 0`, the fold index below `L` and `dig` holding the digest, its rows give `laneFsVerify`'s
acceptance with the result as the output; when `e = 0` or `laneFsVerify` accepts, the prover's
assignment makes every row hold and changes only its own columns; and the result depends only on
the columns below its end. -/
def LaneVerifierCircuit : Prop :=
  ∀ (r : ℕ) [Fact (NonSquare Q r)] (N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ) [NeZero N]
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
    (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (hN : N ≤ 64) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t)
    (L m : ℕ), ℓ₀ + ℓ₁ < 2 ^ 32 → ℓ₂ < 2 ^ 32 → 1 ≤ t → x.DependsBelow m →
    (∀ f ∈ dig, f.DependsBelow m) → π.DependsBelow m → e.DependsBelow m →
    (∀ env, RowsHold env (rows ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.ops m)) →
      dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env) →
      e.eval env ≠ 0 → (x.index.eval env).val < L →
      laneFsVerify (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) cs b L idx bits
          (x.eval r env) (encodeStackProof (π.eval r env)) =
        some (laneAccEval r ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.output m)
          env, (x.index.eval env).val + 1)) ∧
    (∀ env, dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env) →
      (e.eval env = 0 ∨ ∃ out, laneFsVerify (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) cs
        b L idx bits (x.eval r env) (encodeStackProof (π.eval r env)) = some out) →
      RowsHold (fill ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.ops m) env)
        (rows ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.ops m))) ∧
    LaneAccDepends ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.output m)
      ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.next m)

theorem laneVerifierCircuit : LaneVerifierCircuit := by
  intro r _ N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t _ idx bits params b cs hN e x dig π L m hℓ hℓ₂ ht hx hdig hπ hen
  have hA := laneVerifierFC_assumptions .products r idx bits params b cs hN hx hdig hπ hen
  refine ⟨fun env hrows hd he hL => ?_, fun env hd hacc => ?_, hA.2⟩
  · exact laneVerifierFC_sound .products r idx bits params b cs hN e x dig π hℓ hℓ₂ ht L m env
      ((laneVerifierFC .products r idx bits params b cs hN e x dig π).sound m env hA.1 hrows) hd he hL
  · exact (laneVerifierFC_complete .products r idx bits params b cs hN hℓ hℓ₂ ht L hx hdig hπ hen env hd
      hacc).2

/-- The verifier's prover makes every row hold on the honest prover's proof, for a fresh witness
in `CCSFreshRelLane` with bound `b − 1`, an accumulator witness in `LaneAccRel`, a layout and a
challenge set that holds every challenge the sampler draws, with the fold index below `L`. -/
def LaneVerifierHonest : Prop :=
  ∀ (r : ℕ) [Fact (NonSquare Q r)] (N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ) [NeZero N]
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
    (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (hN : N ≤ 64), N ≤ M →
    ℓ₀ + ℓ₁ < 2 ^ 32 → ℓ₂ < 2 ^ 32 → 1 ≤ t → 1 ≤ b → ∀ (Ch : ChallengeSet (negaNorm Q N)),
    (∀ c ∈ Math.negaChallenges Q N 2, c ∈ Ch.C) → ∀ (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ Q N)) (L : ℕ) (e : Lin Q)
    (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (π : LStackProof Q N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t) (m : ℕ),
    x.DependsBelow m → (∀ f ∈ dig, f.DependsBelow m) → π.DependsBelow m → e.DependsBelow m →
    ∀ (env : Env Q), dig.map (·.eval env) = laneAccDigest r params (laneAccEval r x.acc env) →
    (x.index.eval env).val < L → ∀ (w0 w1 : Fin (2 ^ ℓ₁) → RqC Q N) (γ : ℕ),
    CCSFreshRelLane (negaCoeffRep Q N) (negaNorm Q N) A (lay.span.toLayout Q) cs.toSpec
      cs.pubSet (cs.pubVals (x.eval r env).state) (b - 1)
      (fun i => RqC.toRq ((x.eval r env).fresh i)) (fun i => RqC.toRq (w1 i)) →
    LaneAccRel (Fq2.basis : Module.Basis (Fin 2) (ZMod Q) (Fq2 Q r)) (negaRingTwist Q N)
      (binEquiv ℓ₁) (lay.span.toLayout Q) (negaNorm Q N) A (cs.toSpec.priv cs.pubSet) γ
      (toLaneAcc idx bits (x.eval r env).acc) (fun i => RqC.toRq (w0 i)) →
    π.eval r env = laneFsProof (laneStepHash (N := N) (ℓ₀ := ℓ₀) r params b cs) b cs.degree idx
      bits (x.eval r env)
      (laneHonestClaimsC b lay idx bits cs (x.eval r env).state (x.eval r env).acc w0 w1) →
    RowsHold (fill ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.ops m) env)
      (rows ((laneVerifierFC .products r idx bits params b cs hN e x dig π).main.ops m))

theorem laneVerifierHonest : LaneVerifierHonest := by
  intro r _ N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t _ idx bits params b cs hN hM hℓ hℓ₂ ht hb Ch hC lay A L e x dig π
    m hx hdig hπ hen env hd hL w0 w1 γ hw1 hw0 hπv
  exact (laneVerifierFC_complete_honest .products r idx bits params b cs hN hM hℓ hℓ₂ ht hb Ch hC lay A L hx
    hdig hπ hen env hd hL w0 w1 hw1 hw0 hπv).2

/-! ## Axiom audit: targets and every library theorem of `Implementation.Circuits.Lane.Weights`,
`LaneFinal`, `LaneTranscript`, `LaneVerifier`, `LaneSize` and `LaneFPrime`, and of `Spec.IVC.Scheme.V1` -/

#audit_axioms ProtogaLattice.Tests.ExecLaneCircuit.laneKFromTwoProducts
#audit_axioms ProtogaLattice.Tests.ExecLaneCircuit.laneOutputMultipliers
#audit_axioms ProtogaLattice.Tests.ExecLaneCircuit.laneVerifierCircuit
#audit_axioms ProtogaLattice.Tests.ExecLaneCircuit.laneVerifierHonest
#audit_axioms ProtogaLattice.Exec.Circuit.laneCoefL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.laneEntL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.laneConstL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.laneMultFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneMultFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneMultFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneMultFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneOmegaFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneOmegaFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneOmegaFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneOmegaFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneC0FC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneC0FC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneC0FC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneC0FC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.baseDotFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.baseDotFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.baseDotFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.baseDotFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.lanePublicPrefix_bits
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_castLE
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.lanePubSize_linked_v1
#audit_axioms ProtogaLattice.Exec.Circuit.laneVAccFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneVAccFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneVAccFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneVAccFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.eval_twReadL
#audit_axioms ProtogaLattice.Exec.Circuit.twReadL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.laneKFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneKFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneKFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneWt0C_eq_accWtC
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.LaneAccDepends.mono
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccEval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.laneW0_le
#audit_axioms ProtogaLattice.Exec.Circuit.laneValuesFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneValuesFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneValuesFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneChallenges_eq_ops
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccBytes_eq
#audit_axioms ProtogaLattice.Exec.Circuit.map_laneAccForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_laneStmtForms
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneTranscriptFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneTranscriptFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneTranscriptFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.LaneAccDepends.of_fold
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.LLaneStatement.eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.LLaneStatement.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_complete_honest
#audit_axioms ProtogaLattice.Exec.Circuit.laneMultFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneOmegaFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneC0FC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneVAccFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneKFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneValuesFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneTranscriptFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.callsFrom_laneOps_shape
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneWtKFC_v1_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneStepCalls_v1
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScale_one
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScale_zero
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.stmt_depends
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.stmt_eval
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.prior_agree
#audit_axioms ProtogaLattice.Exec.Circuit.laneXof_digest
#audit_axioms ProtogaLattice.Exec.Circuit.laneXof_eq
#audit_axioms ProtogaLattice.Exec.Circuit.laneStateHash_forms
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.scheme_verify_eq_some_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.scheme_verify_eq_some_iff_holds
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.transition_base
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.stateElems_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.fold_eq


-- Library theorems the deleted stacked tests audited (DR-030's unit H6e)
-- Implementation.Circuits.Assembly.Assembly
#audit_axioms ProtogaLattice.Exec.Circuit.Block.valid_ofCells
#audit_axioms ProtogaLattice.Exec.Circuit.CellBlock.eval_lin
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.cells_sorted
#audit_axioms ProtogaLattice.Exec.Circuit.assembleCells_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.blockColumn_lt
#audit_axioms ProtogaLattice.Exec.Circuit.cellColumn_eq
#audit_axioms ProtogaLattice.Exec.Circuit.cells_placedRow
#audit_axioms ProtogaLattice.Exec.Circuit.filter_fst_eq
#audit_axioms ProtogaLattice.Exec.Circuit.filter_key_append
#audit_axioms ProtogaLattice.Exec.Circuit.flatMap_range'_filter
#audit_axioms ProtogaLattice.Exec.Circuit.linRows_append
#audit_axioms ProtogaLattice.Exec.Circuit.linRows_map_range
-- Implementation.Circuits.Rows.Basic
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.andThen_pre_of
#audit_axioms ProtogaLattice.Exec.Circuit.LStackProof.DependsBelow.mono
-- Implementation.Circuits.Assembly.Block
#audit_axioms ProtogaLattice.Exec.Circuit.AppCircuit.onState_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.AppCircuit.result_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Block.env_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Block.env_past
#audit_axioms ProtogaLattice.Exec.Circuit.Block.env_state
#audit_axioms ProtogaLattice.Exec.Circuit.Block.env_witness
#audit_axioms ProtogaLattice.Exec.Circuit.Block.env_zero
#audit_axioms ProtogaLattice.Exec.Circuit.Block.placedEnv_eq
#audit_axioms ProtogaLattice.Exec.Circuit.Block.rowsHold_place_iff
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_place
#audit_axioms ProtogaLattice.Exec.Circuit.blockColumn_own
#audit_axioms ProtogaLattice.Exec.Circuit.blockColumn_state
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_place
-- Proofs.Circuits.Assembly.Bridge
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_shift
#audit_axioms ProtogaLattice.Exec.Circuit.coeff_toForm_shift
#audit_axioms ProtogaLattice.Exec.Circuit.filter_formCells_eq_nil
#audit_axioms ProtogaLattice.Exec.Circuit.filter_formRows_eq_nil
#audit_axioms ProtogaLattice.Exec.Circuit.formRows_append
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_linkRows
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_shift
#audit_axioms ProtogaLattice.Exec.Circuit.Row.DependsBelow.shift
#audit_axioms ProtogaLattice.Exec.Circuit.linkRows_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.satC_linkedCCS_iff
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.coeff_add
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.coeff_smul
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.coeff_sum
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.coeff_unit
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.coeff_zero
-- Implementation.Circuits.Rows.Cells
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.coeffAt_eq_zero
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.cols_nodup
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.cols_sorted
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.filter_finRange_cols
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.formCells_toForm
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.sum_map_mul_ite
#audit_axioms ProtogaLattice.Exec.Circuit.compile_eq
#audit_axioms ProtogaLattice.Exec.Circuit.formRows_toForm
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.coeffAt_eq_zero_of_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.cells_castLE
#audit_axioms ProtogaLattice.Exec.Circuit.linRows_castLE
#audit_axioms ProtogaLattice.Exec.Circuit.compileCells_padCols
-- Proofs.Circuits.Assembly.ChainApp
#audit_axioms ProtogaLattice.Exec.Circuit.chainApp_block_sized
#audit_axioms ProtogaLattice.Exec.Circuit.chainCirc_sized
#audit_axioms ProtogaLattice.Exec.Circuit.fact_nonSquare_v1
#audit_axioms ProtogaLattice.Exec.Circuit.length_chainForms
#audit_axioms ProtogaLattice.Exec.Circuit.v1_h8
-- Implementation.Circuits.Rows.Columns
#audit_axioms ProtogaLattice.Exec.Circuit.degree_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.filter_mats_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.pubValC_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.zAt_ccsOf_pub
#audit_axioms ProtogaLattice.Exec.Circuit.zAt_ccsOf_shift
#audit_axioms ProtogaLattice.Exec.Circuit.zAt_ccsOf_zero
-- Proofs.Circuits.Gadgets.GadgetSize
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.andThen
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.congr
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.mapOut
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.next
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.rows
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.width
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.listFC_ofFn_sized
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.listFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.pureFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.rows_length_andThen
#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.width_andThen
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.coeff_toForm
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_pos
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.bitCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.canonicalCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.chainFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.coeff_toForm
#audit_axioms ProtogaLattice.Exec.Circuit.condEqCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.condEqECircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.ctFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.dot3FC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.dotFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.drawFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eTildeFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eqCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eqFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eqVecFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.filter_formCells_length
#audit_axioms ProtogaLattice.Exec.Circuit.filter_formRows_length
#audit_axioms ProtogaLattice.Exec.Circuit.finRange_filter_length_one
#audit_axioms ProtogaLattice.Exec.Circuit.finRange_filter_length_zero
#audit_axioms ProtogaLattice.Exec.Circuit.foldFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.hornerFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.kTildeFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_ringMul_sized
#audit_axioms ProtogaLattice.Exec.Circuit.mulEachFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.ncFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.nonZeroCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.opsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.permBlockFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.powChainFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.powTabFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.prodFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.pubCellsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.pubCells_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.pubValFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.rangeCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.ringMulEach_sized
#audit_axioms ProtogaLattice.Exec.Circuit.rowCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.selectCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.sqChainFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_out
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.termsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.vecForms_length
#audit_axioms ProtogaLattice.Exec.Circuit.wideFC_sized
-- Implementation.Circuits.Gadgets.Gadgets
#audit_axioms ProtogaLattice.Exec.Circuit.RqC.scale_one
#audit_axioms ProtogaLattice.Exec.Circuit.RqC.scale_zero
#audit_axioms ProtogaLattice.Exec.Circuit.agree_le
#audit_axioms ProtogaLattice.Exec.Circuit.agree_trans
#audit_axioms ProtogaLattice.Exec.Circuit.condEqs_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.eScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eVecScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eqs_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_pre_rows
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.forFC_spec
#audit_axioms ProtogaLattice.Exec.Circuit.getD_depends_fin
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_pre_rows
#audit_axioms ProtogaLattice.Exec.Circuit.listFC_spec
#audit_axioms ProtogaLattice.Exec.Circuit.lists_depends_mono
#audit_axioms ProtogaLattice.Exec.Circuit.ofNat_val_succ
#audit_axioms ProtogaLattice.Exec.Circuit.one_ne_zero_Q
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.selectZero_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.selectZero_spec
#audit_axioms ProtogaLattice.Exec.Circuit.val_one_Q
#audit_axioms ProtogaLattice.Exec.Circuit.vecScaleFC_assumptions
-- Implementation.FPrime.CCS
#audit_axioms ProtogaLattice.Exec.Circuit.fprime_hN
-- Proofs.FPrime.V1
#audit_axioms ProtogaLattice.Exec.Circuit.v1_hk
-- Implementation.Circuits.Gadgets.Range
#audit_axioms ProtogaLattice.Exec.Circuit.fill_range
#audit_axioms ProtogaLattice.Exec.Circuit.rangeRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.range_complete
#audit_axioms ProtogaLattice.Exec.Circuit.range_sound
#audit_axioms ProtogaLattice.Exec.Circuit.rows_range
#audit_axioms ProtogaLattice.Exec.Circuit.width_range
-- Implementation.Circuits.Gadgets.Sponge
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_depends
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_depends
-- Proofs.Circuits.Stack.Claims
#audit_axioms ProtogaLattice.Exec.Circuit.ctRL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.eqLoL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.eval_ctRL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_eqLoL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_lamWtL
#audit_axioms ProtogaLattice.Exec.Circuit.lamCheckFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.lamCheckFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.lamCheckFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.lamPairs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.lamWtL_depends
-- Implementation.FPrime.Stack.Transition
#audit_axioms ProtogaLattice.Exec.Circuit.eVecScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.eVecScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.iterGuardFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.iterGuardFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.iterGuardFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleNFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleNFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleNFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.stateForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.val_sub_one_Q
#audit_axioms ProtogaLattice.Exec.Circuit.vecScaleNFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.vecScaleNFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.vecScaleNFC_sound
-- Proofs.FPrime.Stack.Size
#audit_axioms ProtogaLattice.Exec.Circuit.eVecScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.iterGuardFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.rScaleNFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.stateForms_length
#audit_axioms ProtogaLattice.Exec.Circuit.vecScaleNFC_sized
-- Implementation.Circuits.Stack.Final
#audit_axioms ProtogaLattice.Exec.Circuit.eLin_eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.eMulCircuit_sound
#audit_axioms ProtogaLattice.Exec.Circuit.rLin_eval_agree
-- Proofs.Circuits.Stack.Size
#audit_axioms ProtogaLattice.Exec.Circuit.accWtFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.lamCheckFC_sized
-- Implementation.Circuits.Stack.Transcript
#audit_axioms ProtogaLattice.Exec.Circuit.LStackProof.eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.LStackProof.map_msgs
#audit_axioms ProtogaLattice.Exec.Circuit.LStackProof.msgs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.chalNFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.chalNFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.chalNFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.coeff_challengeOfDraw_castLE
#audit_axioms ProtogaLattice.Exec.Circuit.digit_mod_pow
#audit_axioms ProtogaLattice.Exec.Circuit.map_flatMap_eForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_stackClaimForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_stackFForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_stackMsgForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_stackOps
#audit_axioms ProtogaLattice.Exec.Circuit.map_stackValueForms
#audit_axioms ProtogaLattice.Exec.Circuit.opsV_stackOps
#audit_axioms ProtogaLattice.Exec.Circuit.sampleChallenge_take_elems
#audit_axioms ProtogaLattice.Exec.Circuit.stackOps_depend
#audit_axioms ProtogaLattice.Exec.Circuit.v1_twoN_lt
#audit_axioms ProtogaLattice.Exec.Circuit.vecFormsN_depends
-- Proofs.Circuits.Stack.VerifierSize
#audit_axioms ProtogaLattice.Exec.Circuit.callsFrom_stackOps
#audit_axioms ProtogaLattice.Exec.Circuit.chalNFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.stackMsgs_length_sum
-- Implementation.Circuits.Stack.Weights
#audit_axioms ProtogaLattice.Exec.Circuit.accWtFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.accWtFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.accWtFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eval_mulCoordCoeffL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_negaTwRL
#audit_axioms ProtogaLattice.Exec.Circuit.eval_powTab_one
#audit_axioms ProtogaLattice.Exec.Circuit.eval_twRL
#audit_axioms ProtogaLattice.Exec.Circuit.mulCoordCoeffL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.negaTwRL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.twRL_depends
-- Implementation.Circuits.Rows.TranscriptParts
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.getD_depends
#audit_axioms ProtogaLattice.Exec.Circuit.bytesOfElems_append
#audit_axioms ProtogaLattice.Exec.Circuit.drop_bytesOfElems
#audit_axioms ProtogaLattice.Exec.Circuit.drop_take_two
#audit_axioms ProtogaLattice.Exec.Circuit.eFormsList_depends
#audit_axioms ProtogaLattice.Exec.Circuit.elemsOfBytes_bytesOfElems
#audit_axioms ProtogaLattice.Exec.Circuit.encodeFn_bytesOfElems
#audit_axioms ProtogaLattice.Exec.Circuit.encodeFn_wordBytes
#audit_axioms ProtogaLattice.Exec.Circuit.encodeFq2_eq
#audit_axioms ProtogaLattice.Exec.Circuit.encodeRound_eq
#audit_axioms ProtogaLattice.Exec.Circuit.encodeVec_eq
#audit_axioms ProtogaLattice.Exec.Circuit.encode_eq
#audit_axioms ProtogaLattice.Exec.Circuit.evalState_init
#audit_axioms ProtogaLattice.Exec.Circuit.eval_pairL
#audit_axioms ProtogaLattice.Exec.Circuit.getD_lists_depends
#audit_axioms ProtogaLattice.Exec.Circuit.getD_map_eval
#audit_axioms ProtogaLattice.Exec.Circuit.getD_map_lists
#audit_axioms ProtogaLattice.Exec.Circuit.getD_outs_mid
#audit_axioms ProtogaLattice.Exec.Circuit.getD_outs_tail
#audit_axioms ProtogaLattice.Exec.Circuit.length_bytesOfElems
#audit_axioms ProtogaLattice.Exec.Circuit.length_opsV_rounds
#audit_axioms ProtogaLattice.Exec.Circuit.length_squeezeVs
#audit_axioms ProtogaLattice.Exec.Circuit.map_rForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_vecForms
#audit_axioms ProtogaLattice.Exec.Circuit.modulus_le_pow64
#audit_axioms ProtogaLattice.Exec.Circuit.neZero_64
#audit_axioms ProtogaLattice.Exec.Circuit.opsFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.opsFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.opsFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.opsV_absorbs
#audit_axioms ProtogaLattice.Exec.Circuit.opsV_append
#audit_axioms ProtogaLattice.Exec.Circuit.pairE_nil
#audit_axioms ProtogaLattice.Exec.Circuit.pairL_depends
#audit_axioms ProtogaLattice.Exec.Circuit.requested_eq
#audit_axioms ProtogaLattice.Exec.Circuit.run_append
#audit_axioms ProtogaLattice.Exec.Circuit.run_foldl_absorb
#audit_axioms ProtogaLattice.Exec.Circuit.sampleE_pairE
#audit_axioms ProtogaLattice.Exec.Circuit.sampleE_take
#audit_axioms ProtogaLattice.Exec.Circuit.sampleEs_pairE
#audit_axioms ProtogaLattice.Exec.Circuit.scRounds_oracle
#audit_axioms ProtogaLattice.Exec.Circuit.squeeze_oracle
#audit_axioms ProtogaLattice.Exec.Circuit.step_absorb
#audit_axioms ProtogaLattice.Exec.Circuit.step_squeeze
#audit_axioms ProtogaLattice.Exec.Circuit.take_bytesOfElems
-- Implementation.Transcript.Hash.Poseidon2Fast
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.cw_zero
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.external16_toList
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.external_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.getD_constants16
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.getD_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.getD_map_cw
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.internal16_toList
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.internal_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.m4_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.ofFins_eq
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.ofWord_toWord
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.permute16_toList
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.permute_eq_permuteFast
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.permute_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.pow_toWord
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.round16_toList
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.round_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.sum_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.tablesOf_eq
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toArray_getD
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toList_ofList
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toNat_toWord
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_add
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_mul
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_ofNat
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_three
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_two
#audit_axioms ProtogaLattice.Exec.Poseidon2.Fast.toWord_zero

end ProtogaLattice.Tests.ExecLaneCircuit
