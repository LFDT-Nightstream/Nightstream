import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reports.ReportFork
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Causal

/-! # The verifier address and byte width of the stacking challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointValueAddress

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork HistoryAddressPrefixes HistoryFoldCollision OracleComp
open CheckpointGamma (E)
variable (a : Application) (seed : List UInt8)
def appendValues (tr : Transcript) (v w : Fin 6 → E) :=
  tr ++ [absorb "sum/values" (encodeRound v ++ encodeRound w), squeeze "sum/lambda" kindE 3]
noncomputable def addr (f : File a seed) :=
  appendValues (CheckpointRound.addr a seed f 24) f.proof.v1 f.proof.v0

theorem unpack (tr tr' : Transcript) (v w v' w' : Fin 6 → E)
    (same : appendValues tr v w = appendValues tr' v' w') : tr = tr' ∧ v = v' ∧ w = w' := by
  have cut := congrArg (fun tr : Transcript => tr.dropLast.dropLast) same
  have root : tr = tr' := by simpa [appendValues] using cut
  have bytes := same
  simp only [appendValues,root,List.append_right_inj,List.cons.injEq,and_true,absorb,Op.mk.injEq,true_and] at bytes
  have left := congrArg (List.take 96) bytes
  have right := congrArg (List.drop 96) bytes
  have len (x : Fin 6 → E) : (encodeRound x).length = 96 := length_encodeRound x
  have split (x y : Fin 6 → E) : (encodeRound x ++ encodeRound y).take 96 = encodeRound x ∧
      (encodeRound x ++ encodeRound y).drop 96 = encodeRound y := by rw [← len x,List.take_left,List.drop_left]; exact ⟨rfl,rfl⟩
  rw [(split _ _).1,(split _ _).1] at left
  rw [(split _ _).2,(split _ _).2] at right
  have inj := LaneCost.VerifierCompact.encodeFn_injective LaneCost.VerifierCompact.ext_injective length_encodeFq2 6
  exact ⟨root,inj left,inj right⟩

theorem compatible (f g : File a seed) (same : addr a seed f = addr a seed g) :
    CheckpointRound.addr a seed f 24 = CheckpointRound.addr a seed g 24 ∧
    f.proof.v1 = g.proof.v1 ∧ f.proof.v0 = g.proof.v0 :=
  unpack _ _ _ _ _ _ same

theorem scheduled (f : File a seed) :
    (HistoryRawRoute.addresses a seed f)[28]? = some (addr a seed f) := by
  change ((HistoryChallengeSchedule.chart _ _ _).map Prod.fst)[28]? = _
  rw [chart_prefixes]
  let ms := f.proof.roundBytes.map roundOps
  have len : ms.length = 25 := by simp [ms,StackProof.roundBytes]
  let ops := [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3]
  let tail := (blocks (ℓ₂ := 3) f.proof).drop 29
  have blockEq : blocks (ℓ₂ := 3) f.proof =
      [[squeeze "sum/alpha" kindE 25],[squeeze "sum/beta" kindE 6],[squeeze "sum/gamma" kindE 1]] ++
        (ms ++ ops::tail) := by simp [tail,blocks,ms,ops,StackProof.roundBytes]
  rw [blockEq,prefixes_append,List.getElem?_append_right (by rw [CheckpointUniform.count]; decide)]
  simp only [CheckpointUniform.count,List.length_cons,List.length_nil]

  rw [prefixes_append,List.getElem?_append_right (by rw [CheckpointUniform.count,len])]
  simp only [CheckpointUniform.count,len,Nat.sub_self,prefixes,List.getElem?_cons_zero]
  have all : f.proof.roundBytes.take (24+1) = f.proof.roundBytes := by
    apply List.take_of_length_le
    simp [StackProof.roundBytes]
  simp [addr,appendValues,CheckpointRound.addr,all,CheckpointRound.extend,ops,ms,StackProof.valueBytes,HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,HistoryAddressPrefixes.squeeze,Transcript.squeeze,List.append_assoc]

theorem request (f : HistoryAdaptiveFork.ChosenFile.File a seed) :
    (HistoryFileSchedule.reads a seed f)[28]? = some (addr a seed f,48) := by
  have fst := scheduled a seed f
  have widths := HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (HistoryFoldCollision.fileStatement a seed f) f.proof
  have snd := congrArg (fun xs : List ℕ => xs[28]?) widths
  have atRound : ([400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] : List ℕ)[28]? = some 48 := by
    clear fst snd
    decide
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[28]? = _ at snd
  have snd := snd.trans atRound
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[28]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[28]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q =>
    simp only [Option.map_some,Option.some.injEq] at fst snd ⊢
    exact Prod.ext fst snd

abbrev Draw := Fin 3 → E
abbrev Values := Fin 6 → E

noncomputable def keys := Finset.univ.image fun p : ↥(CheckpointRound.roundKeys a seed) × Values × Values =>
  appendValues p.1.val p.2.1 p.2.2

theorem covers (H : Oracle) (A : Submitter a seed) (r : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some r) : addr a seed r.1 ∈ keys a seed :=
  Finset.mem_image.mpr ⟨(⟨_,CheckpointRound.covers a seed H A r ok 24⟩,r.1.proof.v1,r.1.proof.v0),Finset.mem_univ _,rfl⟩

noncomputable def payload (k : ↥(keys a seed)) : Values × Values :=
  (Finset.mem_image.mp k.property).choose.2

theorem payload_eq (f : File a seed) (k : ↥(keys a seed)) (atKey : addr a seed f = k.val) :
    payload a seed k = (f.proof.v1,f.proof.v0) := by
  classical
  let p := (Finset.mem_image.mp k.property).choose
  have pack : appendValues p.1.val p.2.1 p.2.2 = k.val := (Finset.mem_image.mp k.property).choose_spec.2
  obtain ⟨_,fresh,running⟩ := unpack _ _ _ _ _ _ (pack.trans atKey.symm)
  exact Prod.ext fresh running

noncomputable def stage : CheckpointForkStage.Stage a seed Draw Draw :=
  ⟨{slot := 28, width := 48, address := addr a seed, keys := keys a seed, encode := encodeRound,
    parse := sampleEs Params.v1Modulus 2 3, decode := id},request a seed,covers a seed,
    fun z => by
      rw [List.take_of_length_le (show (encodeRound z).length ≤ 48 by rw [length_encodeRound])]
      exact HistoryPathFeed.field_vector (by decide) z⟩

theorem challenge (H : Oracle) (f : File a seed) :
    (CheckpointRoundCausal.ch a seed H f).lam = sampleEs Params.v1Modulus 2 3 (H (addr a seed f) 48) := by
  simp only [CheckpointRoundCausal.ch,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,
    rounds_end,Transcript.absorb,addr,appendValues,CheckpointRound.addr,CheckpointRound.extend,
    HistoryReplayGammaLimit.address,
    LaneGammaFork.before,LaneGammaFork.request,StackProof.valueBytes,HistoryAddressPrefixes.squeeze,HistoryAddressPrefixes.absorb,List.append_assoc]
  rfl

end ProtogaLattice.Exec.IVC.CheckpointValueAddress
