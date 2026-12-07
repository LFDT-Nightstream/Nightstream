import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Evidence

/-!
# Loss for five terminal openings with separate reachable-capacity and digest collision terms
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileLoss

open AkitaTerminalFileEvidence AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding
  AkitaTerminalPoolOrbit AkitaTerminalObservedGroup AkitaTerminalCheck CompressedArgument RoK RoK.PermutationVisits

inductive Channel
  | capacity
  | digest

def FindingChannel : Channel → Finding → Prop
  | .capacity,.capacity _ _ => True
  | .digest,.digest _ _ => True
  | _,_ => False

def Reported (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Recovery) (c : Channel) : Prop :=
  Verified b a p out ∧ ∃ r i finding, out=some r ∧ r.findings i=some finding ∧ FindingChannel c finding

def Opened (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Recovery) : Prop :=
  Verified b a p out ∧ ∃ r, out=some r ∧ ∀ i, ∃ z, r.findings i=some (.opening z)

theorem alternatives (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Recovery) (ok : Verified b a p out) :
    Opened b a p out ∨ Reported b a p out .capacity ∨ Reported b a p out .digest := by
  classical
  by_cases cap : Reported b a p out .capacity
  · exact Or.inr (Or.inl cap)
  by_cases tag : Reported b a p out .digest
  · exact Or.inr (Or.inr tag)
  have verified := ok
  obtain ⟨r,A,u,same,_,_,_,all⟩ := ok
  refine Or.inl ⟨verified,r,same,fun i => ?_⟩
  obtain ⟨_,_,_,finding,_,_,_,_,value,_⟩ := all i
  cases finding with
  | opening z => exact ⟨z,value⟩
  | capacity l h => exact (cap ⟨verified,r,i,_,same,value,trivial⟩).elim
  | digest l h => exact (tag ⟨verified,r,i,_,same,value,trivial⟩).elim

theorem opening_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) (capacity digest : ℚ)
    (cap : mass [] (fun p t => Reported b a p ((recover b a base n t).run (PermQuery.answer p)) .capacity) ≤
      capacity * mass (S := State) [] (fun _ (_ : Tape n) => True))
    (hash : mass [] (fun p t => Reported b a p ((recover b a base n t).run (PermQuery.answer p)) .digest) ≤
      digest * mass (S := State) [] (fun _ (_ : Tape n) => True)) :
    let A := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Opened b a p ((recover b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k + capacity + digest) * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  let out := fun p t => (recover b a base n t).run (PermQuery.answer p)
  let fail := fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧ ¬Verified b a p (out p t)
  let hit := fun c p t => Reported b a p (out p t) c
  have cover : mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧ ¬Opened b a p (out p t)) ≤
      mass [] (fun p t => fail p t ∨ hit .capacity p t ∨ hit .digest p t) := by
    apply PermutationVisits.mono
    rintro p _ t ⟨accepted,missing⟩
    by_cases ok : Verified b a p (out p t)
    · exact Or.inr ((alternatives b a p _ ok).resolve_left missing)
    · exact Or.inl ⟨accepted,ok⟩
  apply (cover.trans (subadd [] fail (fun p t => hit .capacity p t ∨ hit .digest p t))).trans
  apply (add_le_add (recovery_loss b a base n k positive Q bounded room)
    ((subadd [] (hit .capacity) (hit .digest)).trans (add_le_add cap hash))).trans_eq
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileLoss
