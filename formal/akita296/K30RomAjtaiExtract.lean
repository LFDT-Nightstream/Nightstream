import K30RomAjtaiPacket
import K30RomAjtaiCost
import K30ChangeKnowledge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 360000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open K30Schedule (Registered)
attribute [local irreducible] layout packet
open Bundle.Application (probability)
open NightstreamFPrime.Spec.Checkpoint (Tape)

noncomputable section

abbrev Draw (M : Type) :=
  Tape (Key M) (Option Coord) (Replay.CodeSlot E) retries maxStages

variable {M X : Type}

def project (get : X → Proof M) : OracleComp (Key M) Reply X → Prover M
  | .done x => .done (stream (get x))
  | .query u k => .query u (fun a => project get (k a))

variable (get : X → Proof M) (p : OracleComp (Key M) Reply X)

theorem project_run (h : Oracle M) : (project get p).run h = stream (get (p.run h)) := by
  induction p with
  | done => rfl
  | query key next ih => exact ih (h key)

theorem project_queries (h : Oracle M) : (project get p).queries h = p.queries h := by
  induction p with
  | done => rfl
  | query key next ih => exact congrArg (key :: ·) (ih (h key))

theorem project_bound {q : ℕ} (bound : p.QueryBound q) : (project get p).QueryBound q := by
  induction bound with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

variable (A : Fresh.Key) (parse : Reader M) (s : Supply) (h : Oracle M) (d : Draw M)
local notation "x" => packet A parse s
local notation "cp" => project get p

def checked (proof : Proof M) : Prop := (x).Accepted s (stream proof) h

def extract (c : Fin 4) : Unmix.Vector := read ((x).recover s cp (h,d)) c

def failed : Prop :=
  checked A parse s h (get (p.run h)) ∧ ¬ (Holds A (get (p.run h)).state.1
    ((x).recover s cp (h,d)) ∧ (x).Original s cp (h,d))

def solve : Option (Mixed.Kernel s) := ((x).solve s cp (h,d)).map (Sigma.mk row)

theorem solve_iff :
    (solve get p A parse s h d).isSome ↔ (x).Hit s cp (h,d) := by
  rw [solve, Option.isSome_map]
  rfl

theorem recover (ok : checked A parse s h (get (p.run h)))
    (clean : ¬ failed get p A parse s h d) :
    (∀ c, (negaNorm Params.v1Modulus 64).vecNorm (extract get p A parse s h d c) ≤ 1 ∧
      A *ᵥ extract get p A parse s h d c = (get (p.run h)).state.1 c) ∧
    (x).Original s cp (h,d) := Classical.byContradiction fun bad => clean ⟨ok,bad⟩

theorem classify (bad : failed get p A parse s h d) :
    (x).Skipped s cp (h,d) ∨ (solve get p A parse s h d).isSome := by
  have pass : (x).Accepted s ((cp).run h) h := by rw [project_run]; exact bad.1
  cases got : (x).output s cp (h,d) with
  | none => exact .inl ⟨pass, got⟩
  | some out =>
    right
    apply (solve_iff get p A parse s h d).mpr
    rcases ((x).certified s cp (h,d) out got).2 with ⟨good, orig⟩ | hit
    · apply False.elim
      apply bad.2
      refine ⟨?_, orig⟩
      unfold Packet.Good at good
      dsimp only at good
      have rule : (x).track.layer.good = fun w W => Valid A w.state.1 w.state.2 W := by
        unfold packet
        rfl
      rw [project_run, rule] at good
      exact holds A (get (p.run h)).state.1 (get (p.run h)).state.2 _ good
    · exact hit

variable [Finite M]

theorem loss {q : ℕ} (bound : p.QueryBound q) (limit : q ≤ 2^20) :
    (𝔼 r : Random M, if failed get p A parse s r.1 r.2 then (1 : ℝ) else 0) ≤
      1 / 2^31 + 𝔼 r : Random M, if (solve get p A parse s r.1 r.2).isSome then (1 : ℝ) else 0 := by
  refine le_trans ?_ (add_le_add (skipped_le x s cp (project_bound get p bound) limit) le_rfl)
  unfold probability
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun r _ => ?_
  by_cases bad : failed get p A parse s r.1 r.2
  · rcases classify get p A parse s r.1 r.2 bad with skip | hit
    · rw [ite_eq_left bad, ite_eq_left skip]
      split <;> norm_num
    · rw [ite_eq_left bad, ite_eq_left hit]
      split <;> norm_num
  · rw [ite_eq_right bad]
    split_ifs <;> norm_num

theorem expected {q : ℕ} (bound : p.QueryBound q) :
    (𝔼 r : Random M, ((x).runs s cp r : ℝ)) ≤ (proverCalls q : ℝ) :=
  (x).expected s cp (project_bound get p bound) retries

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Draw
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.project
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.project_run
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.project_queries
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.project_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.extract
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.failed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.solve
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.solve_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.recover
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.classify
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.expected
