import WVerifier
import WBridge

/-! Akita Theorem 10.17 for the weighted suffix of the direct create opening. -/

namespace Whiteout.WExtract
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (E Chunk Bytes)
open ProtogaLattice.Compression.Lib (mle)
open scoped BigOperators

run_cmd do
  for m in [`WRoot, `WRows, `WVerifier, `WBinding, `WBridge] do
    let ns := Lean.mkPrivateNameCore m (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  for m in [`BindingPCS] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 v1Algebra degree

variable {Wire Coord Slot : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
  [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E] {total : ℕ}
  (s : VerifierInputs Wire Coord Slot total)

private abbrev statement :=
  (VerifierInputs.claim s).statement (VerifierInputs.key s) (VerifierInputs.openKey s)

private noncomputable def decoded (w : root.Weak) (i : Fin 2) :
    NightstreamFPrime.Spec.Compression.Akita.Table :=
  (root.shape i).decode (w.certified i).source

private def Valid (w : root.Weak) : Prop :=
  w.Opens (VerifierInputs.β s) factor (fun i => (root.fold i).sourceBound (root.shape i))
    (statement s) (decoded w)

private def Weighted (q : Query) (g : Chunk 2) (w : root.Weak) : Prop :=
  (∑ i, g i * mle (List.ofFn (Query.points q i)) (fun j =>
    algebraMap (ZMod ProtogaLattice.Params.v1Modulus) E (decoded w i j))) = batch g (Query.claims q)

private structure Registered (key : Keys) (q : Query) (g : Chunk 2) : Prop where
  setup : VerifierInputs.key s = key
  rows : ∀ i, row i ((statement s).payload i) = Query.rows q i
  points : Placed (statement s) (Query.points q)
  weight : (statement s).weight = g
  value : (statement s).value = batch g (Query.claims q)

variable {key : Keys} {q : Query} {g : Chunk 2}

private def Report (q : Query) (g : Chunk 2) (cert : Option root.Weak) : Prop :=
  ∃ w, cert = some w ∧ Valid s w ∧ Weighted q g w

private theorem extraction [Finite Wire] (ok : Checks s) (reg : Registered s key q g)
    (prover : OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract (body s) prover budget table tape,
      accepts s ((body s).protocol.final prover table) ∧
        Sum.elim (fun c => Report s q g ((body s).witness c)) (body s).breaks out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget (body s).protocol.stages,
      if accepts s ((body s).protocol.final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract (body s) prover budget table tape = none
      then (1 : ℝ) else 0) ≤
      (queries + 1) * stageError s + (queries + 1) * 118 / budget := by
  have checked := suffix s ok
  constructor
  · intro table tape out result
    obtain ⟨accepted, output⟩ := checked.extract_sound rfl prover budget table tape out result
    refine ⟨(congrFun (congrArg Protocol.accept checked.protocol) _).mp accepted, ?_⟩
    rcases out with cert | bad
    · obtain ⟨w, same, valid⟩ := output
      have h : Valid s w := valid
      have eq := weighted valid (Registered.points reg)
      rw [Registered.weight reg, Registered.value reg] at eq
      exact ⟨w, same, h, eq⟩
    · exact output
  · have bound := checked.extraction_le rfl prover bounded positive
    rw [congrArg Protocol.accept checked.protocol] at bound
    exact bound

private structure Trial where
  prover : OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire)
  queries : ℕ
  budget : ℕ
  bounded : prover.QueryBound queries
  positive : 0 < budget

variable [Finite Wire] (r : Trial (Wire := Wire) (total := total) (Coord := Coord) (Slot := Slot))

private def Frequent : Prop :=
  (r.queries + 1) * stageError s + (r.queries + 1) * 118 / r.budget <
    𝔼 table, if accepts s ((body s).protocol.final r.prover table) then (1 : ℝ) else 0

private def TowerEvent : Prop :=
  ∃ table tape b, NightstreamFPrime.Spec.Checkpoint.extract (body s) r.prover r.budget table tape =
    some (.inr b) ∧ (body s).breaks b

private def Produced (q : Query) (g : Chunk 2) (w : root.Weak) : Prop :=
  (∃ table tape c, NightstreamFPrime.Spec.Checkpoint.extract (body s) r.prover r.budget table tape =
    some (.inl c) ∧ (body s).witness c = some w) ∧ Valid s w ∧ Weighted q g w

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1600000 in
private theorem obtain_opening (ok : Checks s) (reg : Registered s key q g)
    (large : Frequent s r) : TowerEvent s r ∨ ∃ w, Produced s r q g w := by
  obtain ⟨sound, miss⟩ := extraction s ok reg r.prover r.bounded r.positive
  by_contra neither
  apply not_lt_of_ge (le_trans _ miss) large
  apply Finset.expect_le_expect
  intro table _
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Tape (Address Wire total)
    (Option Coord) Slot r.budget (body s).protocol.stages)) (if accepts s
      ((body s).protocol.final r.prover table) then (1 : ℝ) else 0)]
  apply Finset.expect_le_expect
  intro tape _
  have empty : NightstreamFPrime.Spec.Checkpoint.extract (body s) r.prover r.budget table tape =
      none := by
    cases eq : NightstreamFPrime.Spec.Checkpoint.extract (body s) r.prover r.budget table tape with
    | none => rfl
    | some out =>
      have valid := (sound table tape out eq).2
      rcases out with c | b
      · obtain ⟨w, hw, opened, weighted⟩ := valid
        exact False.elim (neither (.inr ⟨w, ⟨table, tape, c, eq, hw⟩, opened, weighted⟩))
      · exact False.elim (neither (.inl ⟨table, tape, b, eq, valid⟩))
  simp only [empty, and_true, le_refl]

variable (t : VerifierInputs Wire Coord Slot total)
  (r' : Trial (Wire := Wire) (total := total) (Coord := Coord) (Slot := Slot))
  {g' : Chunk 2}

private def Evaluates (q : Query) (w : root.Weak) : Prop :=
  ∀ i, mle (List.ofFn (Query.points q i)) (fun j =>
    algebraMap (ZMod ProtogaLattice.Params.v1Modulus) E (decoded w i j)) = Query.claims q i

private theorem split_weights {w w' : root.Weak}
    (a : Weighted q g w) (b : Weighted q g' w') (same : decoded w = decoded w')
    (independent : g 0 * g' 1 ≠ g 1 * g' 0) : Evaluates q w := by
  unfold Weighted at a b
  rw [← same] at b
  rw [Fin.sum_univ_two, batch_eq] at a b
  let value (i : Fin 2) := mle (List.ofFn (Query.points q i)) (fun j =>
    algebraMap (ZMod ProtogaLattice.Params.v1Modulus) E (decoded w i j))
  change g 0 * value 0 + g 1 * value 1 = _ at a
  change g' 0 * value 0 + g' 1 * value 1 = _ at b
  intro i
  apply sub_eq_zero.mp
  apply (mul_eq_zero.mp (show (g 0 * g' 1 - g 1 * g' 0) * _ = 0 from ?_)).resolve_left
    (sub_ne_zero.mpr independent)
  fin_cases i
  · change (g 0 * g' 1 - g 1 * g' 0) * (value 0 - Query.claims q 0) = 0
    linear_combination g' 1 * a - g 1 * b
  · change (g 0 * g' 1 - g 1 * g' 0) * (value 1 - Query.claims q 1) = 0
    linear_combination g 0 * b - g' 0 * a

omit [Nonempty Coord] [FieldSlot Slot E] [Finite Wire] in
private theorem binding {w w' : root.Weak}
    (first : Registered s key q g) (second : Registered t key q g')
    (a : Valid s w) (b : Valid t w') (good : ¬PairBad key w w') :
    decoded w = decoded w' := by
  refine tables_eq a b (Registered.setup first) (Registered.setup second) ?_ good
  exact funext fun i => row_injective i
    ((Registered.rows first i).trans (Registered.rows second i).symm)

set_option maxRecDepth 8192 in
private theorem two_evaluations (ok : Checks s) (ok' : Checks t)
    (first : Registered s key q g) (second : Registered t key q g')
    (large : Frequent s r) (large' : Frequent t r')
    (independent : g 0 * g' 1 ≠ g 1 * g' 0) :
    TowerEvent s r ∨ TowerEvent t r' ∨
    ∃ w w', Produced s r q g w ∧ Produced t r' q g' w' ∧
      (PairBad key w w' ∨ (decoded w = decoded w' ∧ Evaluates q w)) := by
  rcases obtain_opening s r ok first large with bad | ⟨w, a⟩
  · exact .inl bad
  rcases obtain_opening t r' ok' second large' with bad | ⟨w', b⟩
  · exact .inr (.inl bad)
  refine .inr (.inr ⟨w, w', a, b, ?_⟩)
  by_cases bad : PairBad key w w'
  · exact .inl bad
  have same := binding s t first second a.2.1 b.2.1 bad
  exact .inr ⟨same, split_weights a.2.2 b.2.2 same independent⟩

run_cmd do
  for m in [`BoundOpening, `BoundAdaptive] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Whiteout.Native

private abbrev Reference := (Fin 2 → Native.Payload) → Fin 2 →
  NightstreamFPrime.Spec.Compression.Akita.Table

variable (ref : Reference) (verify : Bytes → Query → Bool)
  {p : Opening.Payload} {pt : Chunk 21} {tag : Chunk 2}

private noncomputable def recovered (key : Keys) :=
  recover (pcs key verify) (fun rows => digits (ref rows))

private def ReferenceEvent (key : Keys) (q : Query) (w : root.Weak) :=
  ReferenceBad key w (fun i => (commit (key i) (ref (Query.payloads q) i)).2)

omit [Nonempty Coord] [FieldSlot Slot E] [Finite Wire] in
private theorem to_whiteout {w : root.Weak} (reg : Registered s key q g)
    (prep : prepare p pt tag = some q) (a : Valid s w) (evaluated : Evaluates q w)
    (fits : Fits (ref (Query.payloads q)))
    (initial : ∀ i, row i (commit (key i) (ref (Query.payloads q) i)).1 = Query.rows q i)
    (good : ¬ReferenceEvent ref key q w) :
    RootRelation (pcs key verify) q g (digits (ref (Query.payloads q))) ∧
    Reliable (recovered ref verify key) p pt tag := by
  have start (i : Fin 2) : (statement s).payload i = (commit (key i) (ref (Query.payloads q) i)).1 :=
    row_injective i ((Registered.rows reg i).trans (initial i).symm)
  have bound := relation verify a (Registered.points reg) (Registered.weight reg)
    (Registered.value reg) (Registered.setup reg) (Registered.rows reg) start fits good
  refine ⟨bound, (reliable_iff ..).mpr ?_⟩
  intro u prepared _ _ _
  obtain rfl := Option.some.inj (prepared.symm.trans prep)
  refine ⟨columnsOf (digits (ref (Query.payloads u))), rfl, ?_, ?_⟩
  · intro i
    fin_cases i
    · have hz := RootRelation.z bound
      exact hz
    · have ha := RootRelation.aux bound
      exact ha
  · have same := (recommit a (Registered.setup reg) start fits good).1
    intro i
    rw [lagrange_eq, padded fits, ← same]
    exact evaluated i

set_option maxRecDepth 8192 in
private theorem recursive_reliability (ok : Checks s) (ok' : Checks t)
    (first : Registered s key q g) (second : Registered t key q g')
    (large : Frequent s r) (large' : Frequent t r')
    (independent : g 0 * g' 1 ≠ g 1 * g' 0) (prep : prepare p pt tag = some q)
    (draw : weights pcsDescriptor q = some g) (accepted : verify pcsDescriptor q = true)
    (fits : Fits (ref (Query.payloads q)))
    (initial : ∀ i, row i (commit (key i) (ref (Query.payloads q) i)).1 = Query.rows q i) :
    TowerEvent s r ∨ TowerEvent t r' ∨
    (∃ w w', Produced s r q g w ∧ Produced t r' q g' w' ∧
      (PairBad key w w' ∨ ReferenceEvent ref key q w)) ∨
    (pcsCheck (recovered ref verify key) p pt tag = true ∧
      RootRelation (pcs key verify) q g (digits (ref (Query.payloads q))) ∧
      Reliable (recovered ref verify key) p pt tag) := by
  rcases two_evaluations s r t r' ok ok' first second large large' independent with
    bad | bad | ⟨w, w', a, b, fork⟩
  · exact .inl bad
  · exact .inr (.inl bad)
  refine .inr (.inr ?_)
  rcases fork with bad | ⟨_, eq⟩
  · exact .inl ⟨w, w', a, b, .inl bad⟩
  by_cases bad : ReferenceEvent ref key q w
  · exact .inl ⟨w, w', a, b, .inr bad⟩
  exact .inr ⟨checked_iff.mpr ⟨q, prep, g, draw, accepted⟩,
    to_whiteout s ref verify first prep a.2.1 eq fits initial bad⟩

end Whiteout.WExtract
