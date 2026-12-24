import ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
import ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
import ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
import ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
import tests.Meta.AxiomAudit

/-! # Sum-check refinements at the registered file boundary -/

namespace ProtogaLattice.Tests.ExecSumcheckRefinement

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open Compression.Verifier Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- Lean’s window contributions agree with the main round at every prefix and preserve
the scheduled file for disjoint lookup and fresh zero-tail windows. -/
def MultiSliceMainSubstitution : Prop :=
  (∀ {K F : Type} [Field K] [Field F] [DecidableEq F] [Algebra F K]
    {P : Compression.Verifier.Params F K} {W V : ℕ → F} {τ : Fin P.lookups → F}
    {cs : List (Fin P.claims)} {w : Fin P.claims → LookupTail.Window},
    MainRounds.AllReady P cs w W V τ →
    ∀ (st : Statement P) (ch : Challenges P) (split : ℕ) (i : Fin P.witnessVars)
      (past : Fin i → K), (6 : K) ≠ 0 →
      (MainRounds.onlineAll P st W V τ ch cs w split).toSpec i past =
        combRound P.witnessVars (mainTables P st W V τ ch) mainComb (List.ofFn past)) ∧
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)
    (ok : x.Honest wr wf), x.Regular wr wf →
    ∀ (cs : List (Fin (claimCount x.steps))) (nodup : cs.Nodup) (bits split : ℕ),
    let p := x.prover wr wf
    let data := x.bytes (p.replace { p.unchanged with
      main := x.splitMainAll wr wf ok cs nodup bits split })
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf)

theorem multiSliceMainSubstitution : MultiSliceMainSubstitution :=
  ⟨@MainRounds.onlineAll_toSpec, @Registered.Inputs.multiSlice_optimized_file⟩

/-- The lane-first key product agrees with every quadratic round and preserves the scheduled file. -/
def SeparableKeyProductRefinement : Prop :=
  (∀ {K : Type} [Field K] (F : ℕ → K) (l b : ℕ) (form blocks : ℕ → K)
    (claim : K) (h2 : (2 : K) ≠ 0)
    (sum : claim = combTruth (l+b) ![separableTable l form blocks, F] productComb [])
    (i : Fin (l+b)) (pre : Fin i → K),
    ((separableProductRefinement F l b form blocks claim h2 sum).prover i pre).toPoly =
      (productRoundSpec F (separableTable l form blocks)).round i pre) ∧
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64),
    x.Honest wr wf → x.Regular wr wf →
    let p := x.prover wr wf
    let data := x.bytes (p.replace (x.separableKey wr wf))
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf)

theorem separableKeyProductRefinement : SeparableKeyProductRefinement :=
  ⟨fun F l b form blocks claim h2 sum =>
    (separableProductRefinement F l b form blocks claim h2 sum).prefix_correct,
   @Registered.Inputs.separableKey_file⟩

/-- Non-deferred tracker, tile and joined rounds agree at every prefix and preserve the scheduled file. -/
def StructuredTrackerRefinement : Prop :=
  (∀ {K : Type} [Field K] {n : ℕ} {T : Fin 6 → ℕ → K} {C : Type} [Fintype C]
    (L : StructuredLayout C n T) (six : (6 : K) ≠ 0) (claim : K)
    (sum : claim = combTruth n T mainComb []) (i : Fin n) (pre : Fin i → K),
    ((structuredMainRefinement L six claim sum).prover i pre).toPoly =
      combRound n T mainComb (List.ofFn pre)) ∧
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)
    (ok : x.Honest wr wf), x.Regular wr wf →
    let p := x.prover wr wf
    let data := x.bytes (p.replace { p.unchanged with main := x.structuredMain wr wf ok })
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf)

theorem structuredTrackerRefinement : StructuredTrackerRefinement :=
  ⟨fun L six claim sum => (structuredMainRefinement L six claim sum).prefix_correct,
   @Registered.Inputs.structuredMain_file⟩

/-- Deferred zero-chunk tracker (init, split-round rebuild, runtime `dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split`
code-binned dispatch with zero-extended out-of-range codes), zero-masked local deferred weights,
deferred block-skipping rounds, and join-round restoration agree at every prefix and preserve the
registered kind-15 scheduled file and opening-verified acceptance. -/
def StructuredDeferredRefinement : Prop :=
  (∀ {K : Type} [Field K] {n : ℕ} {T : Fin 6 → ℕ → K} {C : Type} [Fintype C]
    (D : DeferredLayout C n T) (hBlockN : D.blockVars ≤ n) (six : (6 : K) ≠ 0) (claim : K)
    (sum : claim = combTruth n T mainComb []) (i : Fin n) (pre : Fin i → K),
    ((deferredMainRefinement D hBlockN six claim sum).prover i pre).toPoly =
      combRound n T mainComb (List.ofFn pre)) ∧
  (∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2 ^ 19) → RqC q 64)
    (ok : x.Honest wr wf), x.Regular wr wf →
    let p := x.prover wr wf
    let data := x.bytes (p.replace { p.unchanged with main := x.structuredDeferred wr wf ok })
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf)) ∧
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2 ^ 19) → RqC q 64)
    (ok : x.Honest wr wf), x.Regular wr wf →
    ∀ (verify : CompressedVerifiedFile.VerifyOpening),
    (let f := x.file wr wf;
      verify x.key x.row f.draws.sessionBytes
        (f.requests x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
        f.arg.opening.2.val = true) →
    let p := x.prover wr wf
    CompressedVerifiedFile.checked x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup
      rfl rfl x.key verify
      (x.bytes (p.replace { p.unchanged with main := x.structuredDeferred wr wf ok })) =
        some (x.file wr wf)

theorem structuredDeferredRefinement : StructuredDeferredRefinement :=
  ⟨fun D hBlockN six claim sum => (deferredMainRefinement D hBlockN six claim sum).prefix_correct,
   @Registered.Inputs.structuredDeferred_file,
   @Registered.Inputs.structuredDeferred_checked⟩

/-- The base-to-extension sender agrees on every valid prefix and preserves the direct file
when the base tables embed to the registered columns on each group’s Boolean cube. -/
def DirectFreshPhaseRefinement : Prop :=
  (∀ {m n : ℕ} (lane : Fin m → Bool) (T : Fin m × Option (Fin 5) → ℕ → Base),
    DirectFile.Fresh.Agrees (DirectFresh.directFreshPhaseSend (n := n) lane T)
      (DirectFresh.Reference.tail lane (DirectFresh.RegisteredLanes.embedTable ∘ T))) ∧
  ∀ {budget : ℕ} (r : DirectFresh.Joint.Registered budget)
    (tables : ∀ g, Fin (r.split.m g) × Option (Fin 5) → ℕ → Base) (W : ℕ → Base),
    (∀ g c y, y < 2 ^ (r.split.n g) →
      DirectFresh.RegisteredLanes.embedTable (tables g c) y = r.columns g W c y) →
    ∀ {bytes : ℕ} {valid : Bytes → Bool} (file : DirectFile.File r.k (r.fileProfile bytes) valid)
      (fits : r.profile.wVars < q),
    r.fileBy W file fits (r.phaseSender tables) = r.withScalar W file fits

theorem directFreshPhaseRefinement : DirectFreshPhaseRefinement :=
  ⟨@DirectFresh.directFreshPhase_agrees, @DirectFresh.Joint.Registered.phase_file⟩

#guard Id.run do
  let f : ℕ → E := fun i => (i * i + 3 : ℕ)
  let t := separableTable 1 f f
  let claim := Compression.Lib.cubeSum 2 fun j => t j * f j
  let p := (separableProductRefinement f 1 1 f f claim (by decide)
    (Compression.Lib.product_truth_nil 2 ![t, f]).symm).prover
  let dense := TExpr.prover (TableRounds.columns 2 ![t, f]) TableRounds.product
  return (List.finRange 2).all fun i =>
    (p i (fun _ => 5)).coeffs == (dense i (fun _ => 5)).coeffs

#guard Id.run do
  let t : Fin 6 → ℕ → E := ![fun j => (j : E), fun _ => 3,
    fun j => if j < 4 then 5 * eqAt [2, 3] j else 0, fun j => (j : E) + 1,
    fun j => if j < 4 then (j : E) + 2 else 0, fun j => if j < 4 then 7 else 0]
  let layout : StructuredLayout Unit 3 t :=
    { blockVars := 2, slice := fun _ => ⟨0, 2⟩, beta := fun _ => [2, 3]
      xi := fun _ => 5, lam := fun _ => 7
      fits := fun _ => by unfold Slice.Fits; decide
      width := fun _ => le_rfl, size := fun _ => rfl
      apart := fun c d ne => (ne (Subsingleton.elim c d)).elim
      check := fun _ j hj => by simp [t, show j < 4 from hj]
      constant := fun _ j hj => by simp [t, show j < 4 from hj]
      outside := fun j out => by
        have h : ¬ j < 4 := not_lt.mpr ((out ()).resolve_left (Nat.not_lt_zero _))
        simp [t, h] }
  let claim := cubeSum 3 fun j =>
    t 0 j * (t 1 j - t 2 j * t 3 j) + t 2 j * t 4 j + t 5 j * t 3 j
  let machine := structuredMainRefinement layout (by decide) claim (by
    simp [combTruth_nil, mainComb, claim])
  let messages := machine.run (fun _ => 11)
  let dense := TExpr.prover (TableRounds.columns 3 t) MainRounds.expression
  return (List.finRange 3).all fun i =>
    let actual := messages i
    let expected := dense i (fun _ => 11)
    (List.range 4).all fun j => actual.coeff j == expected.coeff j

#guard MainRounds.outsideAll (fun k _ => if k.val < 2 then (3 : E) else 0) 3
  (fun offset => ⟨offset, 1⟩) [0, 4] [] 7 == 18

#guard (trackerBind 1 [2, 3] (fun i => (i : E)) []
  (trackerInit 1 [2, 3] 1 (fun i => (i : E))) 2 5).active == #[5, 7]

#guard (DirectFresh.directFreshPhaseSend (m := 1) (n := 1) (fun _ => false)
  (fun c i => if c.2 == some 3 then (i : Base) else 0) (fun _ => 2) 3 5 [] 6) == 3

#guard Id.run do
  let zi : E := 9
  let zs : E := 13
  let codes : ℕ → ℕ := fun j => if j < 4 then j % 3 else 3
  let scaledDict : ℕ → E := fun k => if k == 3 then zs else (k : E) + 4
  let t : Fin 6 → ℕ → E := ![
    fun j => if j < 4 then (j : E) + 1 else 0,
    fun j => (j : E) * (j : E) + 3,
    fun j => if j < 8 then 5 * eqAt [2, 3, 7] j else 0,
    fun j => if j < 4 then (j : E) + 2 else if j < 8 then zi else 0,
    fun j => if j < 8 then dictAt 4 scaledDict (codes j) else 0,
    fun j => if j < 8 then 11 else 0]
  let dl : DeferredLayout Unit 4 t :=
    { blockVars := 2, blockPos := by decide, slice := fun _ => ⟨0, 3⟩, beta := fun _ => [2, 3, 7],
      xi := fun _ => 5, lam := fun _ => 11,
      fits := fun _ => by unfold Slice.Fits; decide,
      width := fun _ => by decide, size := fun _ => rfl,
      apart := fun c d ne => (ne (Subsingleton.elim c d)).elim,
      check := fun _ j hj => by simp [t, show j < 8 from hj],
      constant := fun _ j hj => by simp [t, show j < 8 from hj],
      outside := fun j out => by
        have h : ¬ j < 8 := not_lt.mpr ((out ()).resolve_left (Nat.not_lt_zero _))
        simp [t, h],
      outsideInv := fun j out => by
        have h : ¬ j < 8 := not_lt.mpr ((out ()).resolve_left (Nat.not_lt_zero _))
        have h4 : ¬ j < 4 := by omega
        simp [t, h, h4],
      dictLen := fun _ => 4,
      codes := fun _ => codes,
      scaled := fun _ => scaledDict,
      dict_eq := fun _ j hj => by simp [t, show j < 8 from hj],
      deferred := fun _ k => if k == 1 then some (zi, zs) else none,
      outsideDeferred := fun task => task ≥ 2,
      deferred_slice := fun _ k hk zi' zs' hd j hj => by
        have hk1 : k = 1 := by
          simp only [beq_iff_eq] at hd; split_ifs at hd with h; exact h
        subst hk1
        simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hd
        obtain ⟨rfl, rfl⟩ := hd
        dsimp only [t]
        have hIdx : 0 + (1 * 2 ^ 2 + j) = 4 + j := by omega
        rw [hIdx]
        have hGe : ¬ 4 + j < 4 := by omega
        have hLt : 4 + j < 8 := by omega
        simp [hGe, hLt, codes, dictAt, scaledDict],
      deferred_outside := fun task _ hdef j hj => by
        have hGe : ¬ task * 4 + j < 4 := by
          simp only [ge_iff_le, decide_eq_true_eq] at hdef; omega
        simp [t, hGe],
      restore := fun p j => Compression.Lib.fold p (t 1) j,
      restore_eq := fun _ _ _ _ _ => rfl }
  let claim := cubeSum 4 fun j =>
    t 0 j * (t 1 j - t 2 j * t 3 j) + t 2 j * t 4 j + t 5 j * t 3 j
  let machine := deferredMainRefinement dl (by decide) (by decide) claim (by
    simp [combTruth_nil, mainComb, claim])
  let messages := machine.run (fun _ => 17)
  let dense := TExpr.prover (TableRounds.columns 4 t) MainRounds.expression
  -- Check `trackerBindDeferredBinned` with out-of-range codes (99 ≥ dictLen) and `trackerBindDeferredDispatch`.
  let binnedOk :=
    let codesOob : ℕ → ℕ := fun j => if j < 2 then j % 3 else if j < 4 then 99 else 3
    let defM : ℕ → Option E := fun c => if c == 1 then some (dictAt 4 scaledDict 3) else none
    let tbl := fun j => dictAt 4 scaledDict (codesOob j)
    let init0 := trackerInitDeferred 1 2 [2, 3, 7] 5 tbl defM
    let b0 := trackerBindDeferredBinned 1 2 4 [2, 3, 7] codesOob scaledDict defM [] init0 2 17
    let bD := trackerBindDeferredDispatch 1 2 4 [2, 3, 7] codesOob scaledDict defM [] init0 2 17
    let bRef := trackerBind 1 [2, 3, 7] tbl [] init0 2 17
    b0.factor == bRef.factor && b0.active == bRef.active &&
      bD.factor == bRef.factor && bD.active == bRef.active
  return binnedOk && (List.finRange 4).all fun i =>
    let actual := messages i
    let expected := dense i (fun _ => 17)
    (List.range 4).all fun j => actual.coeff j == expected.coeff j

end ProtogaLattice.Tests.ExecSumcheckRefinement

#audit_axioms ProtogaLattice.Tests.ExecSumcheckRefinement.multiSliceMainSubstitution
#audit_axioms ProtogaLattice.Tests.ExecSumcheckRefinement.separableKeyProductRefinement
#audit_axioms ProtogaLattice.Tests.ExecSumcheckRefinement.structuredTrackerRefinement
#audit_axioms ProtogaLattice.Tests.ExecSumcheckRefinement.directFreshPhaseRefinement
#audit_axioms ProtogaLattice.Exec.RoundMachine.run_eq_prover
#audit_axioms ProtogaLattice.Exec.ofFn_snoc
#audit_axioms ProtogaLattice.Exec.Refinement.stateAt_inv
#audit_axioms ProtogaLattice.Exec.Refinement.prefix_correct
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.baseToExt_transition private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.quotient_degree private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cell_pack private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.halve_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.gate_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.Valid.pair private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.samples_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.scale_step private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.step_valid private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Phase.quotient_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tail_congr private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.DirectFreshPhase
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.directFreshPhase_agrees
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.phaseSender_agrees_split
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.phase_file
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.ZeroReady.aligned private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.ZeroReady.place_zero private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.ZeroReady.chunk
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.ZeroReady.zero_round private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.ZeroReady.local_eval private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.endpoints private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.pairRange_sum private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.slice_round_all
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.sampleSlice_eq private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.outsideAll_eq private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.sampleAll_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.onlineAll_toSpec
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.fresh_support private_in ProtogaLattice.Proofs.Compression.Verifier.MultiSlice
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.allReady
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.multiSlice_optimized_file
#audit_axioms ProtogaLattice.Compression.Verifier.message_pack private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.halve_pack private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.message_eq private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.fold_lanes private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.fold_weight private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.lane_round private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.dot_eq private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Compression.Verifier.blockStage_eq private_in ProtogaLattice.Proofs.Compression.Verifier.SeparableProduct
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.separableKey_file
#audit_axioms ProtogaLattice.Compression.Verifier.cache_congr
#audit_axioms ProtogaLattice.Compression.Verifier.read_cache
#audit_axioms ProtogaLattice.Compression.Verifier.dot_eq
#audit_axioms ProtogaLattice.Compression.Verifier.trackerInit_inv
#audit_axioms ProtogaLattice.Compression.Verifier.eq_snoc private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.bind_cache private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.trackerBind_inv
#audit_axioms ProtogaLattice.Compression.Verifier.eval_cache private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.trackerEval_eq
#audit_axioms ProtogaLattice.Compression.Verifier.eval_cubic private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.cubicFromClaim_eq
#audit_axioms ProtogaLattice.Compression.Verifier.third_sum private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.third_product private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.WciTileAcc.finish_two
#audit_axioms ProtogaLattice.Compression.Verifier.WciTileAcc.cubic
#audit_axioms ProtogaLattice.Compression.Verifier.tile_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.outer_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.wci_eq
#audit_axioms ProtogaLattice.Compression.Verifier.blockSum_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.combine_cubic private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.eqTiles_wci_eq
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.aligned
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.shifted
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.outside_fold
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.roundBeta
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.sample_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.bounds
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.join_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.start_ok private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.step_ok private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.evaluate_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.leading_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Compression.Verifier.StructuredLayout.message_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredTracker
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.structuredMain_file
#audit_axioms ProtogaLattice.Tests.ExecSumcheckRefinement.structuredDeferredRefinement
#audit_axioms ProtogaLattice.Compression.Verifier.trackerInit_congr
#audit_axioms ProtogaLattice.Compression.Verifier.trackerBind_congr
#audit_axioms ProtogaLattice.Compression.Verifier.trackerInitDeferred_eq
#audit_axioms ProtogaLattice.Compression.Verifier.binnedDot_eq
#audit_axioms ProtogaLattice.Compression.Verifier.trackerBindDeferred_eq
#audit_axioms ProtogaLattice.Compression.Verifier.trackerBindDeferredBinned_eq
#audit_axioms ProtogaLattice.Compression.Verifier.trackerBindDeferredDispatch_eq
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.cut_lt_blockVars private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredScaled_const private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredDict_const private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.fold_deferred_chunk private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.fold_outside_deferred private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.outside_inv_fold private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredCombineRound_eq
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.div_two_mul_step private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.cells_step_iff private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.isDeferredCell_step private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.bindLow_deferredEntries private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.isDeferredCell_false_slice private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.isDeferredCell_false_outside private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredStart_ok private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredJoin_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredSample_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredLeading_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredStep_ok private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredEvaluate_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.DeferredLayout.deferredMessage_eq private_in ProtogaLattice.Proofs.Compression.Verifier.StructuredDeferred
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.zero_cell_inverses
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.structuredDeferred_file
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.structuredDeferred_checked
