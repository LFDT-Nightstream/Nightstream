import ProtogaLattice.Proofs.Compression.Argument.RegisteredData

/-! # The finite named fields used by the kind-15 verifier -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup CompressedVerifiedFile CompressedTranscript
attribute [local instance] fact_nonSquare_v1

/-- The file encodes 64 lanes of each of the five values. The ideal claims are functions
on natural numbers, whose unused entries need not vanish. -/
def project (v : ClaimValues Base E) : ClaimValues Base E :=
  {v with
    evalK := fun h => if h < 64 then v.evalK h else 0
    evalA := fun m h => if m < 4 ∧ h < 64 then v.evalA m h else 0}

theorem decode_named (v : ClaimValues Base E) :
    (fun h => if hh : h < 64 then encodeNamed v 0 ⟨h, hh⟩ else 0) = (project v).evalK ∧
    (fun m h => if hm : m < 4 ∧ h < 64 then
      encodeNamed v ⟨m + 1, by omega⟩ ⟨h, hm.2⟩ else 0) = (project v).evalA := by
  constructor
  · funext h
    split <;> simp_all [encodeNamed, project]
  · funext m h
    split
    · rename_i hm
      change encodeNamed v (Fin.succ ⟨m, hm.1⟩) _ = _
      rw [encodeNamed, Fin.cons_succ, project]
      simp [hm]
    · rename_i hm
      simp [project, hm]

theorem project_namedClaims {e : ℕ} (cs : Protocols.FieldCCS Base (6+19) e 4)
    (v : ClaimValues Base E) (r : Fin (6+19) → E) (u : Math.NegaQ Params.v1Modulus (2 ^ 6)) :
    namedClaims Fq2.basis cs (project v) r u = namedClaims Fq2.basis cs v r u := by
  funext i
  unfold namedClaims
  apply congrArg
  funext h
  have lt : h.val < 64 := h.isLt
  have equal (l : Fin (4+1)) : namedLanes cs (project v) r u l h = namedLanes cs v r u l h := by
    cases l using Fin.cases with
    | zero => simp [namedLanes, project, lt]
    | succ m => simp [namedLanes, project, lt]
  rw [equal]

theorem checks_project {e k : ℕ} {X : Fin k → LaneIVC Params.v1Modulus 2 (2^6) (2^6) 17 6 19 e 4 3 1}
    {runs : Runs X} {f : Fin k → FreshOut E 25}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues Base E}
    (ok : Checks runs f st) : Checks runs f (fun i => project (st i)) := by
  intro i
  have h := ok i
  generalize claimAt (stepsOf runs) i = c at h ⊢
  rcases c with ⟨c, _ | _⟩
  · simpa [ClaimOK, FreshCheck, project] using h
  · simp only [ClaimOK, ClaimCheck, project_namedClaims]
    exact h

theorem claimed_project {P : Compression.Verifier.Params Base E}
    (lanes : P.lanes = 64) (matrices : P.matrices = 4) (st : Statement P) (ch : Challenges P) :
    claimedSum P (fun i => project (st i)) ch = claimedSum P st ch := by
  unfold claimedSum
  apply congrArg (· + _)
  refine Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_
  unfold claimTarget
  apply congrArg (· + _)
  refine Finset.sum_congr rfl fun j hj => congrArg (_ * ·) ?_
  unfold value
  refine Finset.sum_congr rfl fun h hh => congrArg (· * _) ?_
  have cell : h < 64 := lanes ▸ Finset.mem_range.mp hh
  have eqn := Finset.mem_range.mp hj
  rw [Compression.Verifier.Params.equations, matrices] at eqn
  unfold Compression.Verifier.Params.right
  split
  · rfl
  split
  · simp [project, cell]
  · simp [project, cell, show j - P.rows - 1 < 4 by omega]

theorem checked_project {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    {P : Compression.Verifier.Params Base E} {a : Argument steps valid} {d : AggregateDraws a P}
    {vf : VerifierData P} {four : P.lookups = 4} {st : Statement P} {main key : E}
    (lanes : P.lanes = 64) (matrices : P.matrices = 4) (matrix : MatrixSpec vf)
    (ok : CheckedAggregate a d vf four st main key) :
    CheckedAggregate a d vf four (fun i => project (st i)) main key := by
  obtain ⟨wc, kc, wm, km, shape, allowed, regular, final, eq⟩ := ok
  refine ⟨wc, kc, ?_, km, ⟨shape.lanes_le, shape.point_long, shape.blocks_le⟩, allowed, regular, final, ?_⟩
  · rw [claimed_project lanes matrices]
    exact wm
  · have len : (List.ofFn d.rho).length = P.witnessVars := List.length_ofFn.trans wc
    rw [matrix _ _ _ len]
    rw [matrix _ _ _ len] at eq
    exact eq

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
