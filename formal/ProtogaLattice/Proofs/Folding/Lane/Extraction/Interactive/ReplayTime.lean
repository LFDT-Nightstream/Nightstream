import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.Scan
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Machine transitions for replaying the admitted prover on variable public paths
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Replay

open Protocols.IVC AdaptiveFoldGame

attribute [local irreducible] paths

set_option maxRecDepth 4000

noncomputable def pathWidth (wire : Wire) := paths.sup (fun y => (wire.path.encode y).length)

theorem frame_length (x r : List Bool) : (extractorInput x r).length = 2*x.length+1+r.length := by
  simp [extractorInput]; omega

theorem input_length {bits : ℕ → ℕ} (wire : Wire) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) :
    (input (bits:=bits) wire seed r y).length =
      4*(seedBits seed).length + 2*bits (seedBits seed).length + 3 + (wire.path.encode y).length := by
  simp only [input,frame_length,List.length_ofFn]
  omega

theorem path_input_le {bits : ℕ → ℕ} (wire : Wire) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (original : Path) (y : ↥paths) :
    (input (bits:=bits) wire seed r y.val).length ≤ (input (bits:=bits) wire seed r original).length + pathWidth wire := by
  have width : (wire.path.encode y.val).length ≤ pathWidth wire := Finset.le_sup (f:=fun v => (wire.path.encode v).length) y.property
  rw [input_length,input_length]
  omega

theorem one_tape {profile : MachineProfile} {replay : Run (fun _ => 0)}
    (cert : ExpectedTime profile.time (fun _ => 0) replay) (x : List Bool) :
    cert.steps x Fin.elim0 ≤ profile.time.eval x.length := by
  have avg := cert.expected x
  have one := Finset.single_le_sum (f:=cert.steps x) (fun _ _ => Nat.zero_le _) (Finset.mem_univ (Fin.elim0 : Fin 0 → Bool))
  exact one.trans (by simpa only [pow_zero,mul_one] using avg)

noncomputable def replayBudget (wireWidth : ℕ) (play : MachineProfile) := play.time.comp (Polynomial.X + Polynomial.C wireWidth)

/-- The same admitted deterministic machine replays every path. The bound uses the original
input length and the longest valid path encoding. It counts only the prover transitions. -/
theorem bounded_replays {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (choose play : MachineProfile)
    (admitted : A.admitted wire choose play) :
    ∃ (replay : Run (fun _ => 0)) (cert : ExpectedTime play.time (fun _ => 0) replay),
      controlSize cert.machine.tm ≤ play.control ∧ ∀ seed r (original : Path) (queries : List ↥paths),
        (∀ y ∈ queries, read (bits:=bits) wire replay seed r y.val = some (transcript (A.strategy seed r) y.val)) ∧
        (queries.map (fun y => cert.steps (input (bits:=bits) wire seed r y.val) Fin.elim0)).sum ≤
          queries.length * (replayBudget (pathWidth wire) play).eval (input (bits:=bits) wire seed r original).length := by
  obtain ⟨replay,⟨_,⟨cert,control⟩⟩,correct⟩ := admitted_replay wire A choose play admitted
  refine ⟨replay,cert,control,fun seed r original queries => ⟨fun y _ => (correct seed r y.val).1,?_⟩⟩
  have single (y : ↥paths) := (one_tape (profile:=play) cert (input (bits:=bits) wire seed r y.val)).trans
    (BytePipeline.monotone_eval play.time (path_input_le wire seed r original y))
  simp only [replayBudget,Polynomial.eval_comp,Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_X]
  induction queries with
  | nil => simp
  | cons y ys ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
    simpa only [Nat.add_comm] using Nat.add_le_add (single y) ih

end ProtogaLattice.Exec.IVC.InteractiveGame.Replay
