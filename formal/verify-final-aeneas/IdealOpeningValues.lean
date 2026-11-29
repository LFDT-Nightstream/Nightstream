import NightstreamFPrime.Spec.Compression.Verifier.Game
import AkitaOpeningAdapter

open NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Algebra
open NightstreamFPrime.Spec.Compression.Verifier

namespace Nightstream.IdealOpeningValues

variable {C F K : Type} [DecidableEq C] [Field F]
  [Field K] [DecidableEq K] [Algebra F K]

def Matches (requests : List (OpeningRequest C K)) (tables : List (ℕ → K)) : Prop :=
  List.Forall₂ (fun r table => r.2.2 = mle r.2.1 table) requests tables

private abbrev keyValues (P : Params F K) :=
  keyTable P.lanes P.keyBlockVars P.rows (fun i j h => algebraMap F K (P.key i j h))

theorem matches_iff (observed : List (OpeningRequest C K)) (key witness inverse : C)
    (rowVars spanVars zeros : ℕ) (omega : K) (kp ρ : List K) (kv wv sharedInverse : K)
    (keyTable W V : ℕ → K)
    (checked : checkOpeningRequests observed key witness inverse rowVars spanVars zeros omega kp ρ kv wv sharedInverse = true) :
    Matches observed [keyTable, W, V] ↔
    kv = mle (kp ++ rowPoint rowVars omega) keyTable ∧ wv = mle ρ W ∧
    sharedInverse = mle (ρ.take spanVars ++ List.replicate zeros 0) V := by
  obtain rfl := (checkOpeningRequests_iff ..).mp checked
  simp [Matches]

theorem matches_of_accepts {P : Params F K} {vf : VerifierData P}
    {requests : List (OpeningRequest C K)} {key witness inverse : C} {st : Statement P}
    {W V : ℕ → F} {τ ch ρ value vals kp kfinal kv}
    (checked : checkOpeningRequests requests key witness inverse P.rowVars P.spanVars vf.zeros
      ch.omega kp ρ kv vals.1 vals.2.1 = true)
    (accepted : Accepts vf st W V τ ch ρ value vals kp kfinal kv) :
    Matches requests [keyValues P, (algebraMap F K) ∘ W, (algebraMap F K) ∘ V] :=
  (matches_iff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ checked).mpr accepted.2.2.2.2.2

theorem requestCheck_allows_wrong_key_value {P : Params F K} (vf : VerifierData P)
    (key witness inverse : C) (st : Statement P) (τ : Fin P.lookups → F)
    (ch : Challenges P) (ρ : List K) (value : K) (vals : Values K)
    (kp : List K) (kfinal : K) :
    ∃ kv requests, checkOpeningRequests requests key witness inverse P.rowVars P.spanVars vf.zeros
        ch.omega kp ρ kv vals.1 vals.2.1 = true ∧
      ∀ W V, ¬Accepts vf st W V τ ch ρ value vals kp kfinal kv := by
  let expected := mle (kp ++ rowPoint P.rowVars ch.omega) (keyValues P)
  refine ⟨expected + 1, _, (checkOpeningRequests_iff ..).mpr rfl, ?_⟩
  intro W V accepted
  have mismatch : expected + 1 ≠ expected := by simp
  exact mismatch accepted.2.2.2.2.2.1

end Nightstream.IdealOpeningValues

open Aeneas Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.IdealOpeningValues

def SourceEquations (p : Proof) (e : verifier.Evaluations) (shape : layout.Layout)
    (keyTable : ℕ → K) (W V : ℕ → F) : Prop :=
  let ρ := e.rho.val.map decodeNative
  decodeNative p.key_polynomial_value =
    mle (e.key_point.val.map decodeNative ++ rowPoint 5 (decodeNative e.challenges.omega)) keyTable ∧
  decodeNative p.witness_value = mle ρ ((algebraMap F K) ∘ W) ∧
  decodeNative p.shared_inverse = mle (ρ.take shape.table_witness_vars.val ++
    List.replicate (shape.inverse_vars.val - shape.table_witness_vars.val) 0) ((algebraMap F K) ∘ V)

theorem checkedRequests_iff {vk p e shape out} (checked : CompressionTrace.CheckedRequests vk p e shape out)
    (keyTable : ℕ → K) (W V : ℕ → F) :
    Matches (out.val.map observe) [keyTable, (algebraMap F K) ∘ W, (algebraMap F K) ∘ V] ↔
    SourceEquations p e shape keyTable W V :=
  matches_iff _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ checked

end Nightstream.IdealOpeningValues

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for n in [``Nightstream.IdealOpeningValues.matches_iff, ``Nightstream.IdealOpeningValues.matches_of_accepts, ``Nightstream.IdealOpeningValues.checkedRequests_iff,
            ``Nightstream.IdealOpeningValues.requestCheck_allows_wrong_key_value] do
    let deps ← liftCoreM <| collectAxioms n
    let sourceTypes := if n == ``Nightstream.IdealOpeningValues.checkedRequests_iff then
      [``nightstream.alloc.rcs.arc.Arc, ``ns_compress.akita.Schedules, ``ns_compress.layout.Cells,
       ``ns_compress.akita.verifier.Verifier, ``nightstream.std.sync.once_lock.OnceLock]
      else []
    let extra := deps.toList.filter fun ax => !allowed.contains ax && !sourceTypes.contains ax
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {n}: {extra}"
