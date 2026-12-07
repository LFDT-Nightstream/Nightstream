import ProtogaLattice.Proofs.History.Checkpoint.Replay.PrimitiveReports

/-! # Accumulator collision reports reached from an accepted kind-14 history -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedAccumulator
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointHistoryReplay LaneCost OracleSpec OracleComp
open CheckpointChosenApplication (Raw Evidence FalseFile replay)
open CheckpointPrimitiveReports (pairEncoding hashBytes vectorBytes chance program)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world
variable (key : KeyInput) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer key B
local notation "claim" => CheckpointClearHistory.original key P pinned
local notation "seed" => List.ofFn key.seed
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "runAt" => fun prog => evalWithAnswerFn (answers pinned) (simulateQ (lower key.app seed) prog)
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

def atDomain (d : HashDomain) (bytes : List UInt8) (out : List Bool) : Prop :=
  KeyedStateHash.domainCollision pairEncoding bytes out ∧ ∃ pair, pairEncoding.decode out = some pair ∧ pair.domain = d

private theorem empty (d : HashDomain) (bytes : List UInt8) : ¬atDomain d bytes [] := by
  rintro ⟨_,p,read,_⟩
  change none = some p at read
  cases read

def terminal (bits : coins) : Prop :=
  ∃ x y : HashInput key.lane.types,
    runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) = some (.collision x y) ∧
    Reached key.app seed claim (.done (.collision x y)) ∧
    (Extraction.collision x y).Valid key.lane.scheme (key.app.relation seed) claim ∧
    (spongePair key.lane x y).domain = .accumulator

attribute [local irreducible] CheckpointCheckedHistory.run spongePair in
theorem accumulator_iff (depth : (claim).steps ≤ 64)
    (inv : HistoryChainSoundness.Invariant 64 (InitialHistoryRecord.record ⟨key,claim⟩)) (bits : coins) :
    let tagged := (runAt (CheckpointCheckedFiles.report key B schedule cap attempts bits)).map (fun e => (⟨key,e⟩ : Evidence))
    atDomain .accumulator seed (hashBytes tagged) ↔ terminal key B schedule cap attempts bits := by
  dsimp only
  have value := CheckpointCheckedFiles.reported key B schedule cap attempts bits
  dsimp only at value
  rw [value]
  unfold terminal
  dsimp only
  cases hit : evalWithAnswerFn (answers pinned) (simulateQ (lower key.app seed) (CheckpointCheckedHistory.run key schedule cap attempts P bits)) with
  | none =>
    constructor
    · exact fun h => (empty _ _ h).elim
    · rintro ⟨_,_,h,_⟩; cases h
  | some e =>
    obtain ⟨valid,reached⟩ := CheckpointCheckedHistory.returned_from key schedule cap attempts P inv bits e hit
    cases e with
    | history ws =>
      constructor
      · exact fun h => (empty _ _ h).elim
      · rintro ⟨_,_,h,_⟩; cases h
    | broken b =>
      constructor
      · exact fun h => (empty _ _ h).elim
      · rintro ⟨_,_,h,_⟩; cases h
    | collision x y =>
      rw [CheckpointCheckedFiles.evidence_value]
      let pair := spongePair key.lane x y
      have read : pairEncoding.decode (pairEncoding.encode pair) = some pair := (pairEncoding.canonical ..).2 rfl
      change atDomain .accumulator seed (pairEncoding.encode pair) ↔ _
      constructor
      · rintro ⟨_,p,found,dom⟩
        cases Option.some.inj (read.symm.trans found)
        exact ⟨x,y,rfl,reached,valid,dom⟩
      · rintro ⟨x',y',same,_,_,dom⟩
        cases same
        have safe := reachedCounterSafe key.app seed _ (depth.trans_lt (by decide : 64 < Params.v1Modulus)) reached
        exact ⟨⟨pair,read,spongePair_width _ key.app x y,
          spongePair_wins key.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2,
          KeyedStateHash.spongePair_key _ _ _ _ (KeyedStateHash.keyed_reached _ _ _ _ reached)⟩,pair,read,dom⟩

def fromOpening (root : Claim key.lane.types key.lane.types.RunningWitness) (x y : HashInput key.lane.types)
    (f : FoldClaim key.lane.types) (W : key.lane.types.RunningWitness) (w : key.lane.types.FreshWitness) : Prop :=
    1 ≤ x.iteration ∧ x.iteration ≤ root.steps ∧ x.key = key.lane.scheme.key ∧ x.z0 = root.z0 ∧
    x.running = f.running ∧ f.folds + 1 = x.iteration ∧
    f.Accepted key.lane.scheme (key.app.relation seed) ∧ f.Extracted (key.app.relation seed) (.inl (W,w)) ∧
    y = ((key.app.relation seed).read w).1.next ((key.app.relation seed).read w).2 ∧
    ∃ suffix, suffix.length + x.iteration = root.steps ∧ key.lane.scheme.ValidRun x.current suffix ∧
      suffix.foldl key.lane.scheme.step x.current = root.zn

def fromFold (root : Claim key.lane.types key.lane.types.RunningWitness) (x y : HashInput key.lane.types) : Prop :=
  ∃ f W w, fromOpening key root x y f W w

private def origin (root : Claim key.lane.types key.lane.types.RunningWitness) : Pending key.lane.types → Prop
  | .done (.collision x y) => fromFold key root x y
  | _ => True

private theorem reached_fold {root : Claim key.lane.types key.lane.types.RunningWitness} {p : Pending key.lane.types}
    (accepted : clearAccepts key.app seed root) (path : Reached key.app seed root p) :
    p.Good key.lane.scheme (key.app.relation seed) root.steps root ∧ origin key root p := by
  induction path with
  | start =>
    refine ⟨(HistoryChainSoundness.initial ⟨key,root⟩ (le_refl _) accepted).2,?_⟩
    unfold Pending.start
    split
    · trivial
    · split <;> trivial
  | @advance p o _ opened ih =>
    obtain ⟨good,source⟩ := ih
    have more : p.Good key.lane.scheme (key.app.relation seed) (root.steps+1) root := by
      cases p with
      | done => exact good
      | fold => exact ⟨good.1,good.2.1.trans (Nat.le_succ _),good.2.2⟩
    refine ⟨Pending.good_advance (ReachableTerminal.circuit key.app seed) more opened,?_⟩
    cases p with
    | done => exact source
    | fold i z0 zi ws f =>
      cases o with
      | inr => trivial
      | inl ww =>
        obtain ⟨W,w⟩ := ww
        simp only [Pending.advance]
        split
        · split <;> trivial
        · exact ⟨f,W,w,good.1,good.2.1,rfl,good.2.2.1,rfl,good.2.2.2.1,good.2.2.2.2.1,
            opened _ _ _ _ _ rfl,rfl,ws,good.2.2.2.2.2.2⟩

theorem terminal_origin (ok : clearAccepts key.app seed claim) (bits : coins)
    (hit : terminal key B schedule cap attempts bits) :
    ∃ x y : HashInput key.lane.types,
      runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) = some (.collision x y) ∧
      fromFold key claim x y ∧ x.running ≠ y.running ∧
      Circuit.laneAccDigest 2 Params.v1.words x.running = Circuit.laneAccDigest 2 Params.v1.words y.running := by
  obtain ⟨x,y,output,path,valid,domain⟩ := hit
  have safe := (CheckpointCheckedHistory.returned key schedule cap attempts P ok bits _ output).2
  have win := spongePair_wins key.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2
  by_cases same : key.lane.stateElems x = key.lane.stateElems y
  · rw [spongePair,ite_eq_left same] at win
    exact ⟨x,y,output,(reached_fold key ok path).2,fun eq => win.1 (congrArg (Circuit.laneAccElems 2) eq),win.2⟩
  · rw [spongePair,ite_eq_right same] at domain
    cases domain

theorem excludes_zero (ok : clearAccepts key.app seed claim) (bits : coins) (x y : HashInput key.lane.types)
    (zero : x.iteration = 0) :
    runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) ≠ some (.collision x y) := by
  intro hit
  have path := (CheckpointCheckedHistory.returned_reached key schedule cap attempts P ok bits _ hit).2
  obtain ⟨_,_,_,positive,_⟩ := (reached_fold key ok path).2
  omega

theorem base_opening (root : Protocols.IVC.Claim key.lane.types key.lane.types.RunningWitness)
    (x y : HashInput key.lane.types) (source : fromFold key root x y) (safe : counterSafe (.done (.collision x y)))
    (domain : (spongePair key.lane x y).domain = .accumulator) (base : x.iteration = 1) :
    ∃ ws, (Extraction.history ws).Valid key.lane.scheme (key.app.relation seed) root := by
  have same : key.lane.stateElems x = key.lane.stateElems y := by
    by_contra diff
    rw [spongePair,ite_eq_right diff] at domain
    cases domain
  obtain ⟨_,counter,starts,states,_⟩ := key.lane.stateElems_eq safe.1 safe.2 same
  obtain ⟨f,W,w,_,_,_,start,_,_,_,opened,next,ws,count,steps,last⟩ := source
  let inp := ((key.app.relation seed).read w).1
  let out := ((key.app.relation seed).read w).2
  have transition := (ReachableTerminal.circuit key.app seed f.fresh w opened.2).1
  change key.lane.scheme.Transition inp out at transition
  rw [next] at starts states counter
  change x.iteration = inp.iteration + 1 at counter
  change x.z0 = inp.z0 at starts
  change x.current = out.zNext at states
  obtain ⟨valid,step,_,branch⟩ := transition
  have initial : inp.zi = root.z0 := by
    rcases branch with ⟨_,eq,_⟩ | ⟨pos,_⟩
    · exact eq.trans (starts.symm.trans start)
    · omega
  have first : key.lane.scheme.step root.z0 inp.witness = x.current := by
    rw [←initial,←step,←states]
  refine ⟨inp.witness :: ws,?_,?_,?_⟩
  · change ws.length + 1 = _
    rwa [base] at count
  · exact ⟨initial ▸ valid,first.symm ▸ steps⟩
  · change ws.foldl _ (key.lane.scheme.step root.z0 inp.witness) = _
    exact (congrArg (fun state => ws.foldl key.lane.scheme.step state) first).trans last

theorem base_history (ok : clearAccepts key.app seed claim) (bits : coins)
    (x y : HashInput key.lane.types) (output : runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) = some (.collision x y))
    (domain : (spongePair key.lane x y).domain = .accumulator) (base : x.iteration = 1) :
    ∃ ws, (Extraction.history ws).Valid key.lane.scheme (key.app.relation seed) claim := by
  have path := (CheckpointCheckedHistory.returned_reached key schedule cap attempts P ok bits _ output).2
  have safe := (CheckpointCheckedHistory.returned key schedule cap attempts P ok bits _ output).2
  exact base_opening key claim x y (reached_fold key ok path).2 safe domain base

variable (z : Seed) (A : Raw)

theorem submission_value (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    let k := s.key z
    let args := CheckpointClearFileProducer.original k (replay A v)
    CheckpointClearFileProducer.submission s.app args = s ∧
      Kind14Verifier.verifyV1 k args.steps args.start args.finish args.file = some () := by
  intro k args
  let B := replay A v
  have same := (congrArg (CheckpointClearFileProducer.submission s.app) (CheckpointChosenApplication.replay_value k A v read)).trans
    (CheckpointChosenApplication.same_submission v s checked)
  have valid := (congrArg (fun u : Submission => Kind14Verifier.verifyV1 k u.steps u.start u.finish u.file) same).trans ok
  exact ⟨same,valid⟩

def reached (minimum : ℕ) (bits : coins) : Prop :=
  ∃ (v : Kind14Arguments.Arguments) (s : Submission),
    Kind14Arguments.encoding.decode (A.run pinned) = some v ∧ v.check = some s ∧
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧
    terminal (s.key z) (replay A v) schedule cap attempts bits ∧
    ∀ x y, evalWithAnswerFn (answers pinned) (simulateQ (lower s.app (List.ofFn z))
      (CheckpointCheckedHistory.run (s.key z) schedule cap attempts (CheckpointClearFileProducer.producer (s.key z) (replay A v)) bits)) =
        some (.collision x y) → minimum ≤ x.iteration

noncomputable def frequency (minimum : ℕ) : ℝ := 𝔼 bits : coins, if reached schedule cap attempts z A minimum bits then 1 else 0

theorem partition (bytes : List UInt8) (out : List Bool) :
    (if KeyedStateHash.domainCollision pairEncoding bytes out then (1:ℝ) else 0) =
      (if atDomain .state bytes out then 1 else 0) + (if atDomain .accumulator bytes out then 1 else 0) := by
  by_cases h : KeyedStateHash.domainCollision pairEncoding bytes out
  · have witness := h
    obtain ⟨p,read,_⟩ := witness
    have branch (d) : atDomain d bytes out ↔ p.domain = d := by
      constructor
      · rintro ⟨_,q,hq,hdom⟩
        cases Option.some.inj (read.symm.trans hq)
        exact hdom
      · exact fun hd => ⟨h,p,read,hd⟩
    rw [ite_eq_left h]
    simp only [branch]
    cases p.domain <;> simp
  · simp [atDomain,h]

attribute [local irreducible] CheckpointCheckedFiles.report terminal in
theorem hash_split (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    chance schedule cap attempts z A hashBytes (KeyedStateHash.domainCollision pairEncoding) =
      chance schedule cap attempts z A hashBytes (atDomain .state) + frequency schedule cap attempts z A 0 := by
  let k := s.key z
  let B := replay A v
  obtain ⟨_,valid⟩ := submission_value z A v s read checked ok
  have accepted := (CheckpointClearFileProducer.original_claim k B).symm ▸ CheckpointClearFileProducer.accepted k _ valid
  unfold chance frequency
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_congr rfl
  intro bits _
  have depth := ClearVerifierDepth.accepted_steps k.app (List.ofFn z) _ accepted
  have eqn := accumulator_iff k B schedule cap attempts depth (HistoryChainSoundness.initial _ depth accepted) bits
  dsimp only at eqn
  rw [partition]
  congr 1
  simp only [program,RoK.OracleComp.run_map,CheckpointBlockExposure.forward_run,
    CheckpointCheckedSeeded.report,evalWithAnswerFn_bind,CheckpointPermutation.lift_value,
    CheckpointCheckedSeeded.selected,read,checked,evalWithAnswerFn_pure]
  have sameEvent : reached schedule cap attempts z A 0 bits ↔ terminal k B schedule cap attempts bits := by
    constructor
    · rintro ⟨w,u,hw,hu,_,h,_⟩
      cases Option.some.inj (read.symm.trans hw)
      cases Option.some.inj (checked.symm.trans hu)
      exact h
    · exact fun t => ⟨v,s,read,checked,ok,t,fun _ _ _ => Nat.zero_le _⟩
  exact if_congr (eqn.trans sameEvent.symm) rfl rfl

theorem false_frequency (bad : FalseFile z A) :
    frequency schedule cap attempts z A 0 = frequency schedule cap attempts z A 2 := by
  obtain ⟨_,s,hz,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective hz
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ _).2 enc
  let k := s.key z
  let B := replay A v
  let args := CheckpointClearFileProducer.original k B
  obtain ⟨same,valid⟩ := submission_value z A v s read checked ok
  have original := CheckpointClearFileProducer.original_claim k B
  have accepted := original.symm ▸ CheckpointClearFileProducer.accepted k args valid
  apply Finset.expect_congr rfl
  intro bits _
  apply if_congr _ rfl rfl
  constructor
  · rintro ⟨w,u,hw,hu,_,term,_⟩
    cases Option.some.inj (read.symm.trans hw)
    cases Option.some.inj (checked.symm.trans hu)
    refine ⟨v,s,read,checked,ok,term,?_⟩
    obtain ⟨x,y,returned,_,_,domain⟩ := term
    intro x' y' found
    cases Option.some.inj (returned.symm.trans found)
    by_contra small
    have pos : x.iteration ≠ 0 := fun zero => excludes_zero k B schedule cap attempts accepted bits _ _ zero returned
    obtain ⟨ws,hist⟩ := base_history k B schedule cap attempts accepted bits x y returned domain (by omega)
    rw [original] at hist
    obtain ⟨len,steps,last⟩ := hist
    obtain ⟨count,start,finish⟩ := CheckpointClearFileProducer.endpoints k args valid
    apply absent
    have history : Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app args) z :=
      ⟨ws,_,start,len.trans count,steps,(congrArg List.ofFn last).trans finish⟩
    exact same ▸ history
  · rintro ⟨v,s,hv,hs,ok,term,_⟩
    exact ⟨v,s,hv,hs,ok,term,fun _ _ _ => Nat.zero_le _⟩

theorem short_zero (v : Kind14Arguments.Arguments) (s : Submission)
    (read : Kind14Arguments.encoding.decode (A.run pinned) = some v) (checked : v.check = some s)
    (short : s.steps.toNat ≤ 1) : frequency schedule cap attempts z A 2 = 0 := by
  unfold frequency
  conv_rhs => rw [←Fintype.expect_const (ι := coins) (0:ℝ)]
  apply Finset.expect_congr rfl
  intro bits _
  apply ite_eq_right
  rintro ⟨w,u,hw,hu,ok,term,late⟩
  cases Option.some.inj (read.symm.trans hw)
  cases Option.some.inj (checked.symm.trans hu)
  let k := s.key z
  let B := replay A v
  let args := CheckpointClearFileProducer.original k B
  obtain ⟨same,valid⟩ := submission_value z A v s read checked ok
  have original := CheckpointClearFileProducer.original_claim k B
  have accepted := original.symm ▸ CheckpointClearFileProducer.accepted k args valid
  obtain ⟨x,y,returned,path,_,_⟩ := term
  have hi := (reached_fold k accepted path).2
  obtain ⟨_,_,_,_,count,_⟩ := hi
  have lo := late x y returned
  rw [original,(CheckpointClearFileProducer.endpoints k args valid).1] at count
  have eqs : args.steps = s.steps := congrArg Submission.steps same
  rw [eqs] at count
  omega

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      (𝔼 z : Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) hashBytes (atDomain .state)) +
      (𝔼 z : Seed, 𝔼 t : Tape, frequency schedule cap attempts z (attack z t) 2) +
      𝔼 z : Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) vectorBytes vectorWin := by
  have nn (z : Seed) (A : Raw) (encode win) : 0 ≤ chance schedule cap attempts z A encode win :=
    Finset.expect_nonneg fun _ _ => by split <;> norm_num
  simp only [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect; intro z _
  apply Finset.expect_le_expect; intro t _
  by_cases bad : FalseFile z (attack z t)
  · rw [ite_eq_left bad]
    have bound := (CheckpointCheckedSeeded.false_file z schedule cap attempts _ bad).trans
      (add_le_add (le_refl _) (CheckpointPrimitiveReports.split_false schedule cap attempts z _ bad))
    have later := false_frequency schedule cap attempts z _ bad
    obtain ⟨_,s,hz,decoded,ok,_⟩ := bad
    cases List.ofFn_injective hz
    obtain ⟨v,enc,h⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
    rw [hash_split schedule cap attempts z _ v s ((Kind14Arguments.encoding.canonical _ _).2 enc) h ok,later] at bound
    simpa only [add_assoc] using bound
  · rw [ite_eq_right bad]
    exact add_nonneg (add_nonneg (add_nonneg (CheckpointCheckedSeeded.loss_nonneg ..) (nn ..))
      (Finset.expect_nonneg fun _ _ => by split <;> norm_num)) (nn ..)

end ProtogaLattice.Exec.IVC.CheckpointReachedAccumulator
