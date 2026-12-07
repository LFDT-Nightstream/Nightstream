import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Validity

/-! # The initial field challenge addresses and their raw byte replies -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialFork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport HistoryAddressPrefixes HistoryFoldCollision CheckpointRoundCausal OracleComp
open CheckpointGamma (E)
inductive Point | alpha | beta | gamma deriving DecidableEq
def Point.slot : Point → Fin 33 | .alpha => 0 | .beta => 1 | .gamma => 2
def Point.count : Point → ℕ | .alpha => 25 | .beta => 6 | .gamma => 1
def Point.label : Point → String | .alpha => "sum/alpha" | .beta => "sum/beta" | .gamma => "sum/gamma"
def Point.request (pt : Point) := squeeze pt.label kindE pt.count
def Point.ops : Point → Transcript
  | .alpha => [Point.alpha.request]
  | .beta => [Point.alpha.request,Point.beta.request]
  | .gamma => [Point.alpha.request,Point.beta.request,Point.gamma.request]
abbrev Draw (pt : Point) := Fin pt.count → E
def parse (pt : Point) (bytes : List UInt8) : Draw pt :=
  match pt with
  | .alpha => sampleEs Params.v1Modulus 2 25 bytes
  | .beta => sampleEs Params.v1Modulus 2 6 bytes
  | .gamma => fun _ => sampleE Params.v1Modulus 2 bytes
variable (a : Application) (seed : List UInt8)
noncomputable def addr (pt : Point) (f : File a seed) :=
  laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f) ++ pt.ops

theorem gamma (f : File a seed) : addr a seed .gamma f = HistoryReplayGammaLimit.address a seed f := by
  simp [addr,Point.ops,Point.request,Point.label,Point.count,HistoryReplayGammaLimit.address,LaneGammaFork.before,
    LaneGammaFork.request,Transcript.squeeze,List.append_assoc,squeeze]

theorem same_gamma (pt : Point) (f g : File a seed) (h : addr a seed pt f = addr a seed pt g) :
    HistoryReplayGammaLimit.address a seed f = HistoryReplayGammaLimit.address a seed g := by
  simpa only [← gamma,addr,List.append_left_inj] using h

theorem scheduled (pt : Point) (f : File a seed) : (HistoryRawRoute.addresses a seed f)[pt.slot.val]? = some (addr a seed pt f) := by
  change ((HistoryChallengeSchedule.chart _ _ _).map Prod.fst)[pt.slot.val]? = _
  rw [chart_prefixes,blocks,List.append_assoc,prefixes_append]
  cases pt <;> simp [Point.slot,prefixes,addr,Point.ops,Point.request,Point.label,Point.count,List.append_assoc]

theorem request (pt : Point) (f : File a seed) :
    (HistoryFileSchedule.reads a seed f)[pt.slot.val]? = some (addr a seed pt f,16*pt.count) := by
  have fst := scheduled a seed pt f
  have widths := HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (fileStatement a seed f) f.proof
  have snd := congrArg (fun xs : List ℕ => xs[pt.slot.val]?) widths
  have size : ([400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] : List ℕ)[pt.slot.val]? = some (16*pt.count) := by cases pt <;> decide
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[pt.slot.val]? = _ at snd
  have snd := snd.trans size
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[pt.slot.val]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[pt.slot.val]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q => exact congrArg some (Prod.ext (Option.some.inj fst) (Option.some.inj snd))

noncomputable def keys (pt : Point) := ((CheckpointGamma.keys a seed).image fun tr => tr.dropLast.dropLast.dropLast ++ pt.ops)
theorem covers (pt : Point) (H : Oracle) (A : Submitter a seed) (r : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some r) : addr a seed pt r.1 ∈ keys a seed pt := by
  apply Finset.mem_image.mpr
  exact ⟨_,CheckpointGamma.covered a seed H A r ok,by simp [← gamma,addr,Point.ops]⟩

theorem decoded (pt : Point) (s : Draw pt) : parse pt ((encodeRound s).take (16*pt.count)) = s := by
  rw [List.take_of_length_le (by rw [length_encodeRound]; omega)]
  cases pt with
  | alpha | beta => exact HistoryPathFeed.field_vector (by decide) s
  | gamma =>
    funext i
    have enc : encodeRound s = encodeFq2 (s (0 : Fin 1)) := by simp [encodeRound,encodeFn,Point.count]
    rw [enc]
    exact (HistoryPathFeed.field_one _).trans (congrArg s (Subsingleton.elim (0 : Fin 1) i))

noncomputable def stage (pt : Point) : CheckpointForkStage.Stage a seed (Draw pt) (Draw pt) :=
  ⟨{ slot := pt.slot,width := 16*pt.count,address := addr a seed pt,keys := keys a seed pt,encode := encodeRound,
     parse := parse pt,decode := id },request a seed pt,covers a seed pt,decoded pt⟩

noncomputable def draw (pt : Point) (H : Oracle) (f : File a seed) : Draw pt :=
  let c := ch a seed H f
  match pt with
  | .alpha => c.α
  | .beta => c.βlo
  | .gamma => fun _ => c.γ

theorem challenge (pt : Point) (H : Oracle) (f : File a seed) :
    draw a seed pt H f = parse pt (H (addr a seed pt f) (16*pt.count)) := by
  cases pt <;> simp only [draw,ch,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,
    addr,Point.ops,Point.request,Point.label,Point.count,parse,squeeze,List.append_assoc] <;> rfl

end ProtogaLattice.Exec.IVC.CheckpointInitialFork
