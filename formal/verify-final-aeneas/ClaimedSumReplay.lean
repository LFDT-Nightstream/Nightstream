import ClaimedSumModel
import OuterClaimedSum
import PerClaimTarget
import TypedReplay
import SumcheckGame

open Aeneas Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.ClaimedSumReplay

structure Row (s : ns_compress.Statement) where
  ce : ClaimRows.CE
  cells : ClaimRows.Words
  claim : ns_compress.Statement.impl.claim s = .ok ce
  dense : neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone ce.X = .ok cells
  matrices : ce.eval_a.val.length = 4
  publicCells : ce.m_in.val = 320
  columns : ce.X.cols.val = 5

noncomputable def Row.values {s : ns_compress.Statement} (row : Row s) :=
  let v := PerClaimTarget.values row.ce row.cells.val
  ClaimedSumModel.padded { v with publicInput := fun y => PerClaimTarget.baseAt row.cells.val ((y % 64) * 5 + y / 64) } 4 320

private theorem values_eq {s : ns_compress.Statement} (row : Row s) :
    row.values = ClaimedSumModel.padded (PerClaimTarget.values row.ce row.cells.val) 4 320 := by
  unfold Row.values PerClaimTarget.values
  rw [row.columns]

theorem of_success {st : Slice ns_compress.Statement} {ch : weights.Challenges} {initial}
    (h : claimed_sum st ch = .ok initial) {n : ℕ} (order : st.val.length = n + 1)
    (rows : (i : Fin (n + 1)) → Row (st.val.get (i.cast order.symm)))
    (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Verifier.Matrices F)
    (depths : Fin n → ℕ) (layout : Production.Layout (n + 1))
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = layout.spanVars)
    (freshXi : K := 0) (freshLam : K := 0) :
    decodeNative initial = Verifier.claimedSum (Production.params key matrices depths layout)
      (fun i => (rows i).values) (ClaimedSumModel.challenges ch xi lam beta freshXi freshLam) := by
  let target (i : Fin (n + 1)) := ClaimedSumModel.rowTarget (rows i).values 4 320
    (decodeNative ch.omega) (decodeNative ch.delta) (decodeNative ch.gamma)
  have each (i : Fin st.val.length) (v : K) (hv : StartingClaim.TargetValue ch (st.val.get i) v) :
      v = target (i.cast order) := by
    obtain ⟨w, ok, rfl⟩ := hv
    let row := rows (i.cast order)
    have eq := PerClaimTarget.claim_eq row.claim row.dense ok
    change _ = ClaimedSumModel.rowTarget row.values 4 320 _ _ _
    rw [values_eq, ClaimedSumModel.rowTarget_padded]
    change _ = ClaimedSumModel.rowTarget (PerClaimTarget.values row.ce row.cells.val) row.ce.eval_a.val.length row.ce.m_in.val
      (decodeNative ch.omega) (decodeNative ch.delta) (decodeNative ch.gamma) at eq
    rwa [row.matrices, row.publicCells] at eq
  refine Eq.trans ?_ (ClaimedSumModel.assembly key matrices depths layout (fun i => (rows i).values)
    ch xi lam beta freshXi freshLam).symm
  rw [StartingClaim.sum_eq h _ each]
  exact congrArg (· + _) (Fin.sum_congr' (fun i => decodeNative ch.mu ^ i.val * target i) order)

private def sourceLayout {n : ℕ} (shape : layout.Layout)
    (witness counts : Fin n → Compression.Verifier.Slice) : Production.Layout n where
  witness := witness
  counts := counts
  witnessVars := shape.witness_vars.val
  spanVars := shape.table_witness_vars.val
  keyBlockVars := shape.key_vars.val - Compression.Rust.laneVars - Compression.Rust.rowVars

open NightstreamFPrime.Export.BoundedDepth.CompressionSponge (Claim)
open CompressionTrace

def Row.Encodes {s : ns_compress.Statement} (row : Row s) (typed : Claim) : Prop :=
  ∃ b norm, s.blocks = .ok b ∧ ns_compress.Statement.impl.norm s = .ok norm ∧ typed = ClaimRows.asClaim row.ce b norm row.cells

def IdealStart (st : Slice ns_compress.Statement) (slots : List (ClaimRows.CE × U64))
    (typed : List Claim) (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations) : Prop :=
  ∃ (size : st.val.length = slots.length + 1)
    (rows : (i : Fin (slots.length + 1)) → Row (st.val.get (i.cast size.symm)))
    (initial : ClaimRows.Coord) (xi : e.challenges.xi.val.length = slots.length)
    (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    claimed_sum st e.challenges = .ok initial ∧
    (∀ i, ∃ c, typed[i.val]? = some c ∧ (rows i).Encodes c) ∧
    ∀ (key : ℕ → ℕ → ℕ → F) (matrices : Fin (slots.length + 1) → Verifier.Matrices F)
      (witness counts : Fin (slots.length + 1) → Verifier.Slice) (freshXi freshLam : K),
      let P := Production.params key matrices (fun i => (slots.get i).2.val) (sourceLayout shape witness counts)
      let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
      let ideal := Verifier.claimedSum P (fun i => (rows i).values) ch
      decodeNative initial = ideal ∧ SumcheckGame.Runs 6 rfl P.witnessVars p.rounds.val e.rho.val ideal
        (decodeNative e.value)

theorem of_typed {st : Slice ns_compress.Statement} {slots : List (ClaimRows.CE × U64)}
    {typed : List Claim} {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    {blocks : Usize} (accepted : ns_compress.layout st blocks = .ok (.Ok shape))
    (size : st.val.length = slots.length + 1)
    (dimensions : ∀ s ∈ st.val, ∀ c, ns_compress.Statement.impl.claim s = .ok c → c.eval_a.val.length = 4 ∧ c.m_in.val = 320)
    (source : List.Forall₂ TypedReplay.FromStatement st.val typed)
    (xi : e.challenges.xi.val.length = slots.length) (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val) (both : SumcheckGame.Both st p shape e) :
    IdealStart st slots typed p shape e := by
  obtain ⟨initial, _, _, h, _, _, main, _⟩ := both
  obtain ⟨targets, targetCalls, _⟩ := StartingClaim.of_success h
  let atSource (i : Fin (slots.length + 1)) := st.val.get (i.cast size.symm)
  have inputs (i : Fin (slots.length + 1)) : ∃ r : Row (atSource i), ∃ c, typed[i.val]? = some c ∧ r.Encodes c := by
    let j := i.cast size.symm
    have fit : i.val < typed.length := by rw [← source.length_eq]; exact j.isLt
    have read := source.get j.isLt fit
    obtain ⟨ce, b, norm, cells, hc, hb, hn, dense, cellsLength, typedEq⟩ := read
    obtain ⟨m, w⟩ := dimensions _ (List.get_mem _ j) ce hc
    obtain ⟨_, called, _⟩ := targetCalls.get j.isLt (targetCalls.length_eq ▸ j.isLt)
    have bound := PerClaimTarget.columns_le hc dense called w (cellsLength.trans w)
    have cols := LayoutWidth.fiveColumns accepted (List.get_mem _ j) hc w bound
    exact ⟨⟨ce, cells, hc, dense, m, w, cols⟩, typed[i.val], List.getElem?_eq_getElem fit,
      b, norm, hb, hn, typedEq⟩
  let rows := fun i => Classical.choose (inputs i)
  refine ⟨size, rows, initial, xi, lam, beta, h, fun i => Classical.choose_spec (inputs i), ?_⟩
  intro key matrices witness counts freshXi freshLam
  dsimp only
  have same := of_success h size rows key matrices (fun i => (slots.get i).2.val)
    (sourceLayout shape witness counts) xi lam beta freshXi freshLam
  exact ⟨same, same ▸ main⟩

open Lean Elab Command in
run_cmd do
  let sourceOnly := [``ns_compress.claimed_sum, ``ns_compress.weights.target.claim,
    ``ns_compress.weights.target.base_value, ``ns_compress.weights.target.extension_value,
    ``ns_compress.weights.target.equation, ``ns_compress.weights.target.batch]
  for thm in [``of_success, ``of_typed] do
    let deps ← liftCoreM <| collectAxioms thm
    let assumed := deps.toList.filter sourceOnly.contains
    unless assumed.isEmpty do throwError m!"Opaque starting-claim operations in {thm}: {assumed}"

end Nightstream.ClaimedSumReplay
