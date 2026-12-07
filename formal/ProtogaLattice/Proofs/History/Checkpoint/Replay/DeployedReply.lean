import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost
import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-! # Deployed Poseidon2 reply at the fold checkpoint -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open HistoryFoldFork HistoryFoldCollision LaneFinalFork Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def finalElems : List (Fin Q) :=
  ((checkpoint a seed f).foldl (Duplex.step Duplex.v1) (a.lane seed).xof.start).2

theorem five_elems : (finalElems a seed f).length = 5 := by
  have size (tr : Transcript) (st : Duplex.State Q × List (Fin Q)) :
      ((tr ++ [request]).foldl (Duplex.step Duplex.v1) st).2.length = 5 := by
    rw [List.foldl_append,List.foldl_cons,List.foldl_nil]
    change (Duplex.step Duplex.v1 _ ⟨.squeeze,labelBytes "fold/c",kindC :: wordBytes 4 1⟩).2.length = 5
    rw [Circuit.step_squeeze,Circuit.length_squeezeVs,Circuit.requested_eq _ (by decide)]
    rfl
  exact size _ _

noncomputable def actualWords : Words :=
  fun i => (finalElems a seed f)[i.val]'(by rw [five_elems]; exact i.isLt)

theorem actual_encoding : List.ofFn (actualWords a seed f) = finalElems a seed f := by
  apply List.ext_getElem
  · rw [List.length_ofFn,five_elems]
  · intro i hi hj; rw [List.getElem_ofFn]; rfl

theorem sponge_read (tr : Transcript) (n : ℕ) :
    (a.lane seed).xof.toFS.oracle tr n =
      (Duplex.bytesOfElems (tr.foldl (Duplex.step Duplex.v1) (a.lane seed).xof.start).2).take n := rfl

theorem actual_reply :
    (a.lane seed).xof.toFS.oracle (checkpoint a seed f) 40 = Duplex.bytesOfElems (List.ofFn (actualWords a seed f)) := by
  rw [actual_encoding,sponge_read]
  change (Duplex.bytesOfElems (finalElems a seed f)).take 40 = _
  apply List.take_of_length_le
  rw [Circuit.length_bytesOfElems,five_elems]

theorem actual_challenge : (a.lane seed).foldChallenge f = challengeOfDraw (actualWords a seed f) := by
  change sampleChallenge Q 64 ((a.lane seed).xof.toFS.oracle (checkpoint a seed f) 40) = _
  rw [actual_reply,Duplex.bytesOfElems,sampleChallenge_elems (by decide)]

theorem actual_successor (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    forkOutput a seed f (actualWords a seed f) = f.folded := by
  let X := a.lane seed
  have eq := ((X.scheme_verify_eq_some_iff_holds (by decide) X.scheme.key f.folds f.running f.fresh
    f.proof f.folded).mp ok.1).2.2
  rw [forkOutput,← actual_challenge]
  exact eq.symm

theorem actual_verification (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    verifies a seed f (actualWords a seed f) = true ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (actualWords a seed f)) f.witness := by
  constructor
  · unfold verifies
    dsimp only
    rw [HistoryFoldFork.verify a seed f ok.1]
    rfl
  · rw [actual_successor a seed f ok]
    exact ok.2

theorem actual_acceptance :
    f.Accepted (a.scheme seed) (a.relation seed) ↔
      verifies a seed f (actualWords a seed f) = true ∧
      forkOutput a seed f (actualWords a seed f) = f.folded ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (actualWords a seed f)) f.witness := by
  constructor
  · intro ok
    obtain ⟨verify,opened⟩ := actual_verification a seed f ok
    exact ⟨verify,actual_successor a seed f ok,opened⟩
  · rintro ⟨verify,output,opened⟩
    let X := a.lane seed
    refine ⟨?_,output ▸ opened⟩
    apply (X.scheme_verify_eq_some_iff_holds (by decide) X.scheme.key f.folds f.running f.fresh f.proof f.folded).mpr
    obtain ⟨out,passed⟩ := Option.isSome_iff_exists.mp verify
    obtain ⟨cap,π,decoded,holds,_⟩ := (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp passed
    rw [decodeStackProof_encodeStackProof (by decide)] at decoded
    obtain rfl := Option.some.inj decoded
    rw [fork_path,← actual_challenge] at holds
    rw [forkOutput,← actual_challenge] at output
    exact ⟨cap,holds,output.symm⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
