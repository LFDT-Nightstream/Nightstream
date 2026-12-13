import ProtogaLattice.Implementation.Machines.Tapes.PublicCopy
import ProtogaLattice.Proofs.Compression.Transfer.CodeLimit
import ProtogaLattice.Proofs.Compression.Transfer.RegisteredWork

/-! # A published kind-15 file under the two-stage admission rule -/

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork

open AdaptiveFoldGame AkitaRegisteredJoin Compression.Game Protocols.IVC Circuit
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC verifyRegisteredBits
set_option maxRecDepth 4096

noncomputable def copy : Program where
  bits := 0
  run x _ := x
  time := 2*Polynomial.X+2
  cert := PublicCopy.cert

noncomputable def resubmit (x : List Bool) : Solver where
  published := x
  prepare := literal []
  online := copy

theorem resubmit_control (x : List Bool) : (resubmit x).control = 128 := by
  change (literal []).control + TabulatedControl.size PublicCopy.cert.machine.tm = _
  rw [literal_control,PublicCopy.size_eq]
  rfl

theorem resubmit_output (x : List Bool) (r : (resubmit x).Coins) : (resubmit x).output r = x :=
  List.append_nil x

theorem resubmit_cost (x : List Bool) (r : (resubmit x).Coins) :
    (resubmit x).cost r = 3*x.length + 388 := by
  change (literal []).control + 0 + (seedInput.length+2) + x.length +
    TabulatedControl.size PublicCopy.cert.machine.tm + 0 + (2*(x ++ []).length + 2) = _
  rw [literal_control,PublicCopy.size_eq,seed_length,List.append_nil,List.length_nil]
  omega

theorem resubmit_mean (x : List Bool) : (resubmit x).mean = ↑(3*x.length + 388 : ℕ) := by
  simp only [Solver.mean,resubmit_cost,Fintype.expect_const]

theorem resubmit_price (bs : CompressedArgument.Bytes) (size : bs.length = 118123) :
    let A := resubmit (seedBits bs)
    A.Admitted (seedBits bs) 128 ∧ A.mean = 2835340 ∧ A.mean < 2^22 := by
  refine ⟨⟨rfl,(resubmit_control _).le⟩,?_⟩
  rw [resubmit_mean,seedBits_length,size]
  norm_num

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

theorem published_acceptance (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f) :
    let A := resubmit (seedBits bs)
    A.Admitted (seedBits bs) 128 ∧ A.mean = 2835340 ∧ A.mean < 2^22 ∧
    chance (fun r => verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
      (A.output r) = some (f.runs st h8 ScheduledFile.pinnedSeed B spans)) = 1 := by
  obtain ⟨ok,eq,le⟩ := resubmit_price bs size
  refine ⟨ok,eq,le,?_⟩
  have check := (RegisteredLayout.verify_iff h8 B spans st key budget bs
    (f.runs st h8 ScheduledFile.pinnedSeed B spans)).mpr ⟨f,accepted,rfl⟩
  simp only [chance,resubmit_output,check,ite_true,Fintype.expect_const]

end ProtogaLattice.Exec.IVC.Lane.ReplayWork
