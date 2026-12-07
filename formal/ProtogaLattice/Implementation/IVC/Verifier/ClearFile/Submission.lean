import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Verifier

/-! # Reading the arguments to the clear v1 verifier -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14History

open Protocols.IVC Kind14Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

/-- Arguments to the clear verifier after the caller has constructed the application key. -/
structure Submission where
  app : Application
  steps : UInt32
  start : List (Fin Params.v1Modulus)
  finish : List (Fin Params.v1Modulus)
  file : Option (List UInt8)

abbrev Seed := Fin 32 → UInt8

def Submission.key (s : Submission) (z : Seed) : LaneCost.KeyInput := ⟨z, s.app⟩

def Submission.read (s : Submission) (z : Seed) :
    Option (Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness) := do
  let key := s.key z
  let z0 ← state key.lane.zw s.start
  let zn ← state key.lane.zw s.finish
  let p ← proofFile key.lane (by decide) (liveWidth key) s.file
  return ⟨s.steps.toNat, z0, zn, p⟩

theorem read_iff (s : Submission) (z : Seed) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness) :
    s.read z = some c ↔ s.steps.toNat = c.steps ∧ List.ofFn c.z0 = s.start ∧
      List.ofFn c.zn = s.finish ∧ Represents (s.key z).lane (by decide) (liveWidth (s.key z)) s.file c.proof := by
  obtain ⟨n,z0,zn,p⟩ := c
  simp only [Submission.read, Option.bind_eq_bind, Option.bind_eq_some_iff, state_iff, file_iff,
    pure, Option.some.injEq, Claim.mk.injEq]
  constructor
  · rintro ⟨a,ha,b,hb,f,hf,hn,rfl,rfl,rfl⟩
    exact ⟨hn,ha,hb,hf⟩
  · rintro ⟨hn,ha,hb,hf⟩
    exact ⟨z0,ha,zn,hb,p,hf,hn,rfl,rfl,rfl⟩

/-- The caller supplies the deployment's mapping from attacker output to verifier arguments.
Invalid requests can be represented by empty endpoint slices. -/
abbrev Caller := List UInt8 → List Bool → Submission

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14History
