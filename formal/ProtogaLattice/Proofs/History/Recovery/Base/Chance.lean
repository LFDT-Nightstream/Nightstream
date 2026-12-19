import ProtogaLattice.Proofs.History.Recovery.Base.File
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Work
import ProtogaLattice.Proofs.Security.StateHash.SplitStateHash

/-! # One-step false acceptance over the original attacker's random setup and tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseChance
open AdaptiveFoldGame Kind14History Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

def Accepted (z : Seed) (s : Submission) := s.steps = 1 ∧
  Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()

def output (s : Submission) (z : Seed) :=
  (s.read z).bind (CheckpointBaseCircuit.read s.app (List.ofFn z))

def event (P : (z : Seed) → Submission → Prop) (seed : List UInt8) (bs : List Bool) : Prop :=
  ∃ z s, List.ofFn z = seed ∧ Kind14Arguments.decode bs = some s ∧ Accepted z s ∧ P z s

def missed (z : Seed) (s : Submission) := output s z = none

theorem missed_iff (s : Submission) (z : Seed) (ok : Accepted z s) :
    missed z s ↔ ∃ claim p, s.read z = some claim ∧ claim.proof = some p ∧
      CheckpointBaseCircuit.satisfies s.app (List.ofFn z) p = false := by
  obtain ⟨z0,zn,proof,h0,hn,wire,verified⟩ := (Kind14Verifier.acceptsV1 ..).1 ok.2
  let claim : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness := ⟨s.steps.toNat,z0,zn,proof⟩
  have read := (read_iff s z claim).2 ⟨rfl,h0,hn,wire⟩
  have one : claim.steps = 1 := by change s.steps.toNat = 1; rw [ok.1]; rfl
  have file : ∃ p, claim.proof = some p := by
    cases h : proof with
    | some p => exact ⟨p,h⟩
    | none =>
      change (s.key z).lane.scheme.Accepts (s.key z).lane.finalCheck claim at verified
      have hp : claim.proof = none := h
      simp [Scheme.Accepts,hp,one] at verified
  obtain ⟨p,hp⟩ := file
  have ret := CheckpointBaseCircuit.returned s.app (List.ofFn z) claim one
  rw [hp] at ret
  have eqn : output s z = CheckpointBaseCircuit.read s.app (List.ofFn z) claim := by rw [output,read]; rfl
  constructor
  · intro miss
    refine ⟨claim,p,read,hp,?_⟩
    apply Bool.eq_false_iff.mpr
    intro sat
    have yes := ret.2 ⟨p,rfl,sat⟩
    rw [←eqn,show output s z = none from miss] at yes
    cases yes
  · rintro ⟨q,w,same,hq,failed⟩
    cases Option.some.inj (same.symm.trans read)
    cases Option.some.inj (hq.symm.trans hp)
    unfold missed
    rw [eqn]
    cases h : CheckpointBaseCircuit.read s.app (List.ofFn z) claim with
    | none => rfl
    | some e =>
      rw [h] at ret
      obtain ⟨_,same,yes⟩ := ret.1 rfl
      cases Option.some.inj same
      rw [failed] at yes
      cases yes

def reported (z : Seed) (s : Submission) : Prop :=
  ∃ x y, output s z = some (.collision x y) ∧
    (spongePair (s.key z).lane x y).AtDomainWidth ∧ (spongePair (s.key z).lane x y).Wins

theorem split (s : Submission) (z : Seed) (ok : Accepted z s) (absent : ¬Kind14Work.hasRun s z) :
    missed z s ∨ reported z s := by
  cases read : s.read z with
  | none => exact Or.inl (by rw [missed,output,read]; rfl)
  | some claim =>
    obtain ⟨count,h0,hn,_⟩ := (read_iff s z claim).1 read
    have cap : s.steps.toNat ≤ 1 := by rw [ok.1]; decide
    have verified := ((eligible s z 1).2 ⟨cap,ok.2⟩).2
    change clearAccepts _ _ ((s.read z).getD _) at verified
    rw [read,Option.getD_some] at verified
    cases h : CheckpointBaseCircuit.read s.app (List.ofFn z) claim with
    | none => exact Or.inl (by rw [missed,output,read]; exact h)
    | some e =>
      cases e with
      | broken b => exact (CheckpointBaseCircuit.no_break _ _ _ b h).elim
      | collision x y =>
        exact Or.inr ⟨x,y,by rw [output,read]; exact h,CheckpointBaseCircuit.collision _ _ claim verified x y h⟩
      | history ws =>
        obtain ⟨len,valid,finish⟩ := (CheckpointBaseCircuit.checked _ _ claim verified _ h).1
        exact (absent ⟨ws,claim.z0,h0,len.trans count.symm,valid,(congrArg List.ofFn finish).trans hn⟩).elim

def report (enc : Encoding SpongePair) (seed : List UInt8) (bs : List Bool) : List Bool :=
  ((do
    let z ← SeededRecursiveUpdate.readSeed seed
    let s ← Kind14Arguments.decode bs
    let .collision x y ← output s z | none
    return enc.encode (spongePair (s.key z).lane x y)) : Option (List Bool)).getD []

theorem report_wins (enc : Encoding SpongePair) (seed : List UInt8) (bs : List Bool)
    (ok : event reported seed bs) : spongeWins enc seed (report enc seed bs) := by
  obtain ⟨z,s,rfl,decoded,_,x,y,hit,win⟩ := ok
  refine ⟨_,?_,win⟩
  have hz : SeededRecursiveUpdate.readSeed (List.ofFn z) = some z := by
    unfold SeededRecursiveUpdate.readSeed
    rw [dite_eq_left (List.length_ofFn (f := z))]
    apply congrArg some
    funext i
    exact List.getElem_ofFn ..
  simp only [report,hz,Option.bind_eq_bind,Option.bind_some,decoded,hit,Option.pure_def,Option.getD_some]
  exact (enc.canonical _ _).2 rfl

attribute [local irreducible] event missed reported spongeWins projectEvidence evidenceChance report
set_option maxRecDepth 4000 in
theorem chance {b : ℕ → ℕ} (A : Run b) (enc : Encoding SpongePair) :
    evidenceChance 32 A (event (fun z s => ¬Kind14Work.hasRun s z)) ≤
      evidenceChance 32 A (event missed) + evidenceChance 32 (projectEvidence (report enc) A) (spongeWins enc) := by
  have incl (seed : List UInt8) (bs : List Bool) (bad : event (fun z s => ¬Kind14Work.hasRun s z) seed bs) :
      event missed seed bs ∨ event reported seed bs := by
    unfold event at bad ⊢
    obtain ⟨z,s,key,file,ok,absent⟩ := bad
    exact (split s z ok absent).imp (fun h => ⟨z,s,key,file,ok,h⟩) (fun h => ⟨z,s,key,file,ok,h⟩)
  have same : projectEvidence (fun _ bs => bs) A = A := by unfold projectEvidence; rfl
  have bound := projectedChance 32 A (fun _ bs => bs) _ _ incl
  rw [same] at bound
  exact (bound.trans (SplitStateHash.evidenceChance_union A _ _)).trans
    (add_le_add_right (projectedChance 32 A (report enc) _ _ (report_wins enc)) _)

end ProtogaLattice.Exec.IVC.CheckpointBaseChance
