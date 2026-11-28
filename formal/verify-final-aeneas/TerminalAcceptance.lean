import TerminalReplay
import TerminalClosedIdeal
import MatrixDispatch

open Aeneas Aeneas.Std nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalReplay

private theorem comparison (w k r c m h check inv scaled sum : K) :
    w * (k + r + c - check * inv) + check * scaled + sum * inv =
      w * (k + m + h - check * inv) + check * scaled + sum * inv ↔ w = 0 ∨ r + c = m + h := by
  rw [← sub_eq_zero, show _ - _ = w * ((r+c)-(m+h)) by ring, mul_eq_zero, sub_eq_zero]

theorem accepts_iff {n : ℕ} {shape st p} {e : verifier.Evaluations} (o : TerminalGuards.Operands e shape st p)
    (row : IdealRow e) (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate n true ++ [false])
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n+1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) :
    let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
    let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
    let rho := e.rho.val.map decodeNative
    let kp := e.key_point.val.map decodeNative
    let taus := fun k : Fin 4 => TerminalFactors.tau e.challenges.taus.val k
    let vals : Verifier.Values K := (decodeNative p.witness_value, TerminalFactors.ext p.inverse_values.val,
      decodeNative p.key_part)
    ∀ (vf : Verifier.VerifierData P) (statement : Verifier.Statement P) (W V : ℕ → F)
        (col : Fin vf.columnVars → K),
      Verifier.Accepts vf statement W V taus ch rho (decodeNative e.value) vals col kp
          (decodeNative e.key_claim) (decodeNative p.key_polynomial_value) ↔
        Verifier.Shaped P statement ∧
        (∀ c, (P.shape c).lookup = true → ∀ k, ∀ v < 2 * (P.shape c).bound + 1,
          taus k ≠ Verifier.tableValue (P.shape c).bound v) ∧
        (vals.1 = 0 ∨ decodeNative o.matrices + decodeNative o.closed =
          vf.matrixPart statement ch rho + Verifier.closedPart P statement taus ch rho) ∧
        decodeNative p.key_polynomial_value = Lib.mle (kp ++ Algebra.rowPoint P.rowVars (Verifier.Challenges.omega (P:=P) ch))
          (Algebra.keyTable P.lanes P.keyBlockVars P.rows (fun i j h => algebraMap F K (P.key i j h))) ∧
        vals.1 = Lib.mle rho (fun x => algebraMap F K (W x)) ∧
        Lib.mle (List.ofFn col) vals.2.1 =
          Lib.mle (rho.take P.spanVars ++ List.ofFn col ++ List.replicate vf.zeros 0) (fun x => algebraMap F K (V x)) := by
  dsimp only
  intro vf statement W V col
  have hk := key_equation o row size dims xi lam beta key entries depths freshXi freshLam
  have hm := TerminalFactors.main_equation o size tags xi lam beta key (dims.matrices entries)
    depths freshXi freshLam
  dsimp only [TerminalFactors.Equation] at hm
  constructor
  · rintro ⟨s, t, _, _, main, openings⟩
    exact ⟨s, t, (comparison _ _ _ _ _ _ _ _ _ _).mp (hm.symm.trans main), openings⟩
  · rintro ⟨s, t, remaining, openings⟩
    exact ⟨s, t, row.1, hk, hm.trans ((comparison _ _ _ _ _ _ _ _ _ _).mpr remaining), openings⟩

open NightstreamFPrime.Export.BoundedDepth.CompressionSponge (Claim)

def AtPoint (slots : List (ClaimRows.CE × U64)) (st : Slice Statement) (typed : List Claim)
    (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations) : Prop :=
  ∃ (o : TerminalGuards.Operands e shape st p) (size : shape.cells.val.length = slots.length + 1)
    (dims : TerminalLayout.MatrixInputs st shape size)
    (rows : (i : Fin (slots.length + 1)) → ClaimedSumReplay.Row (st.val.get (i.cast dims.statements.symm)))
    (xi : e.challenges.xi.val.length = slots.length) (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    (∀ i, ∃ c, typed[i.val]? = some c ∧ (rows i).Encodes c) ∧
    st.val.length = o.uses.claims.val.length ∧
    (∃ groupValues, List.Forall₂ (MatrixDispatch.computed st o.uses e.challenges)
      (MatrixDispatch.plan st o.uses) groupValues ∧ decodeNative o.matrices = groupValues.sum) ∧
    ∀ (key : ℕ → ℕ → ℕ → F) (entries : Fin (slots.length + 1) → ℕ → ℕ → ℕ → F) (freshXi freshLam : K),
      let depths := fun i => (slots.get i).2.val
      let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
      let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
      let rho := e.rho.val.map decodeNative
      let statement := fun i => (rows i).values
      let taus := fun k : Fin 4 => TerminalFactors.tau e.challenges.taus.val k
      let inv := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P := P) ch k * TerminalFactors.ext p.inverse_values.val k
      let scaled := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P := P) ch k * algebraMap F K (taus k) * TerminalFactors.ext p.inverse_values.val k
      KeyEquation e p size dims xi lam beta key entries depths freshXi freshLam ∧
      decodeNative o.closed = Verifier.closedPart P statement taus ch rho ∧ TerminalClosed.NoTablePoles P taus ∧
      ∀ vf : Verifier.VerifierData P,
        (decodeNative e.value = decodeNative p.witness_value *
          (decodeNative p.key_part + vf.matrixPart statement ch rho + Verifier.closedPart P statement taus ch rho -
            Verifier.checkAt P ch rho * inv) + Verifier.checkAt P ch rho * scaled + Verifier.sumAt P ch rho * inv) ↔
          decodeNative p.witness_value = 0 ∨ decodeNative o.matrices = vf.matrixPart statement ch rho

theorem atPoint {slots st typed p shape e} (source : TerminalClosed.TypedPart st slots typed p shape e)
    (row : IdealRow e) (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate slots.length true ++ [false])
    (bounds : ∀ size, TerminalClosed.ProductionBounds shape size (fun i => (slots.get i).2.val)) :
    AtPoint slots st typed p shape e := by
  obtain ⟨o, size, dims, rows, _, xi, lam, beta, _, encodes, all⟩ := source
  have used := congrArg List.length (TerminalKey.uses_claims o.madeUses)
  simp only [List.length_map, List.length_ofFn] at used
  refine ⟨o, size, dims, rows, xi, lam, beta, encodes, dims.statements.trans (used.trans size).symm,
    MatrixDispatch.fromSource o.matrixAt, ?_⟩
  intro key entries f g
  obtain ⟨_, _, _, calibrated⟩ := all key entries f g
  obtain ⟨closed, poles⟩ := calibrated (bounds size)
  refine ⟨key_equation o row size dims xi lam beta key entries _ f g, closed, poles, ?_⟩
  intro vf
  have hm := TerminalFactors.main_equation o size tags xi lam beta key (dims.matrices entries)
    (fun i => (slots.get i).2.val) f g
  dsimp only [TerminalFactors.Equation] at hm
  rw [closed] at hm
  dsimp only
  rw [hm, comparison]
  apply or_congr_right
  constructor
  · intro same
    exact add_right_cancel same
  · intro same
    exact congrArg (· + _) same

end Nightstream.TerminalReplay
