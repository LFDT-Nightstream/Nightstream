import ProtogaLattice.Proofs.History.Checkpoint.Replay.ReachedAccumulator

/-! # Shorter kind-14 submissions from a reached accumulator collision -/

namespace ProtogaLattice.Exec.IVC.CheckpointCollisionPrefix
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointHistoryReplay LaneCost OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput)
local notation "seed" => List.ofFn key.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "X" => key.lane

def liveWitness (W : key.lane.types.RunningWitness) : key.lane.types.RunningWitness :=
  fun j => if j.val < (Kind14Verifier.liveWidth key).val then W j else 0

def proof (inp : Input key.lane.types) (W : key.lane.types.RunningWitness) : Kind14File.Proof X :=
  ⟨inp.running,inp.fresh,inp.proof,liveWitness key W⟩

def submission (inp : Input key.lane.types) (W : key.lane.types.RunningWitness) : Submission :=
  ⟨key.app,UInt32.ofNat inp.iteration,List.ofFn inp.z0,List.ofFn inp.zi,
    some (Kind14File.encode X (by decide) (Kind14Verifier.liveWidth key) (proof key inp W))⟩

private theorem same_run (a : Application) (n : UInt32) (start finish : List (Fin Params.v1Modulus))
    (file other : Option (List UInt8)) (z : Seed) :
    Kind14Work.hasRun ⟨a,n,start,finish,file⟩ z ↔ Kind14Work.hasRun ⟨a,n,start,finish,other⟩ z := Iff.rfl

theorem file_check (inp : Input key.lane.types) (out : Output key.lane.types) (W : key.lane.types.RunningWitness)
    (positive : 0 < inp.iteration) (size : inp.iteration < 2^32) (fixedKey : inp.key = key.lane.scheme.key)
    (step : key.lane.scheme.Transition inp out) :
    let s := submission key inp W
    Kind14Verifier.verifyV1 key s.steps s.start s.finish s.file = some () ↔
      key.lane.finalCheck inp.iteration out.runningNext (liveWitness key W) := by
  intro s
  have count : s.steps.toNat = inp.iteration := Nat.mod_eq_of_lt size
  have supported : Kind14File.Supported X (Kind14Verifier.liveWidth key) (proof key inp W) := by
    intro i hi
    exact ite_eq_right (Nat.not_lt_of_ge hi)
  have file : Kind14Verifier.Represents X (by decide) (Kind14Verifier.liveWidth key) s.file (some (proof key inp W)) :=
    ⟨rfl,supported⟩
  rcases step.2.2.2 with ⟨zero,_⟩ | ⟨_,hash,fold⟩
  · omega
  rw [fixedKey] at fold
  have keyHash : key.lane.scheme.out inp.fresh = key.lane.scheme.hash ⟨key.lane.scheme.key,inp.iteration,inp.z0,inp.zi,inp.running⟩ := by
    simpa only [Input.prior,fixedKey] using hash
  rw [Kind14Verifier.acceptsV1]
  constructor
  · rintro ⟨z0,zn,p,a,b,rep,accept⟩
    cases List.ofFn_injective (show List.ofFn z0 = List.ofFn inp.z0 from a)
    cases List.ofFn_injective (show List.ofFn zn = List.ofFn inp.zi from b)
    have unique := Option.some.inj (((Kind14Verifier.file_iff ..).2 file).symm.trans ((Kind14Verifier.file_iff ..).2 rep))
    subst p
    rw [count] at accept
    obtain ⟨_,_,U,checked,final⟩ := accept
    cases Option.some.inj (fold.symm.trans checked)
    exact final
  · intro final
    exact ⟨inp.z0,inp.zi,_,rfl,rfl,file,count.symm ▸ ⟨positive,keyHash,out.runningNext,fold,final⟩⟩

private theorem append_run {T : Types} (S : Scheme T) (prior suffix : List T.Witness) (start : T.State)
    (left : S.ValidRun start prior) (right : S.ValidRun (prior.foldl S.step start) suffix) :
    S.ValidRun start (prior ++ suffix) := by
  induction prior generalizing start with
  | nil => exact right
  | cons w ws ih => exact ⟨left.1,ih _ left.2 right⟩

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer key B
local notation "root" => CheckpointClearHistory.original key P pinned
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "runAt" => fun prog => evalWithAnswerFn (answers pinned) (simulateQ (lower key.app seed) prog)

theorem extend_opening (small : (root).steps ≤ 64) (x y : HashInput key.lane.types)
    (safe : counterSafe (.done (.collision x y)))
    (domain : (spongePair X x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (f : FoldClaim key.lane.types) (W : key.lane.types.RunningWitness) (w : key.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening key root x y f W w) :
    ∃ (suffix : List key.lane.types.Witness),
      let inp := ((key.app.relation seed).read w).1
      let s := submission key inp W
      f.running = x.running ∧ f.Accepted key.lane.scheme (key.app.relation seed) ∧
      f.Extracted (key.app.relation seed) (.inl (W,w)) ∧ s.steps.toNat = inp.iteration ∧ inp.iteration + 1 = x.iteration ∧ 0 < s.steps.toNat ∧ s.steps.toNat < (root).steps ∧
      (∀ V, let candidate := submission key inp V
        Kind14Verifier.verifyV1 key candidate.steps candidate.start candidate.finish candidate.file = some () ↔
        key.lane.finalCheck inp.iteration y.running (liveWitness key V)) ∧
      ∀ (prior : List key.lane.types.Witness), prior.length = s.steps.toNat → key.lane.scheme.ValidRun inp.z0 prior →
        prior.foldl key.lane.scheme.step inp.z0 = inp.zi →
        (Extraction.history (prior ++ (inp.witness :: suffix : List key.lane.types.Witness))).Valid key.lane.scheme (key.app.relation seed) root := by
  have same : key.lane.stateElems x = key.lane.stateElems y := by
    by_contra diff
    rw [spongePair,ite_eq_right diff] at domain
    cases domain
  obtain ⟨keys,counters,starts,states,_⟩ := key.lane.stateElems_eq safe.1 safe.2 same
  obtain ⟨_,within,fixedKey,initial,running,_,foldOK,opened,next,suffix,count,valid,finish⟩ := source
  let inp := ((key.app.relation seed).read w).1
  let out := ((key.app.relation seed).read w).2
  have step := (ReachableTerminal.circuit key.app seed f.fresh w opened.2).1
  change key.lane.scheme.Transition inp out at step
  rw [next] at keys counters starts states
  change x.iteration = inp.iteration + 1 at counters
  change x.key = inp.key at keys
  change x.z0 = inp.z0 at starts
  change x.current = out.zNext at states
  have pos : 0 < inp.iteration := by omega
  have fits : inp.iteration < 2^32 := by omega
  have width : (submission key inp W).steps.toNat = inp.iteration := Nat.mod_eq_of_lt fits
  refine ⟨suffix,running.symm,foldOK,opened,width,counters.symm,width.symm ▸ pos,?_,?_,?_⟩
  · rw [width]; omega
  · intro V; exact next.symm ▸ file_check key inp out V pos fits (keys.symm.trans fixedKey) step
  · intro prior len run endpoint
    have initial' := starts.symm.trans initial
    have join : key.lane.scheme.step inp.zi inp.witness = x.current := step.2.1.symm.trans states.symm
    have tail : key.lane.scheme.ValidRun inp.zi (inp.witness :: suffix) := ⟨step.1,join.symm ▸ valid⟩
    refine ⟨?_,?_,?_⟩
    · change (prior ++ (inp.witness :: suffix : List key.lane.types.Witness)).length = _
      rw [List.length_append,len,width]
      change inp.iteration + (suffix.length + 1) = _
      omega
    · rw [←initial']
      exact append_run key.lane.scheme prior _ _ run (endpoint.symm ▸ tail)
    · change (prior ++ (inp.witness :: suffix : List key.lane.types.Witness)).foldl key.lane.scheme.step (root).z0 = _
      rw [←initial']
      exact (List.foldl_append (f := key.lane.scheme.step) (b := inp.z0) (l := prior) (l' := (inp.witness :: suffix : List key.lane.types.Witness))).trans (by
        rw [endpoint]
        change suffix.foldl key.lane.scheme.step (key.lane.scheme.step inp.zi inp.witness) = _
        rw [join,finish])

theorem shorter (accepted : clearAccepts key.app seed root) (bits : coins) (x y : HashInput key.lane.types)
    (hit : runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) = some (.collision x y))
    (domain : (spongePair X x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    ∃ (f : FoldClaim key.lane.types) (W : key.lane.types.RunningWitness) (w : key.lane.types.FreshWitness)
      (suffix : List key.lane.types.Witness),
      let inp := ((key.app.relation seed).read w).1
      let s := submission key inp W
      f.running = x.running ∧ f.Accepted key.lane.scheme (key.app.relation seed) ∧
      f.Extracted (key.app.relation seed) (.inl (W,w)) ∧ s.steps.toNat = inp.iteration ∧ inp.iteration + 1 = x.iteration ∧ 0 < s.steps.toNat ∧ s.steps.toNat < (root).steps ∧
      (∀ V, let candidate := submission key inp V
        Kind14Verifier.verifyV1 key candidate.steps candidate.start candidate.finish candidate.file = some () ↔
        key.lane.finalCheck inp.iteration y.running (liveWitness key V)) ∧
      ∀ (prior : List key.lane.types.Witness), prior.length = s.steps.toNat → key.lane.scheme.ValidRun inp.z0 prior →
        prior.foldl key.lane.scheme.step inp.z0 = inp.zi →
        (Extraction.history (prior ++ (inp.witness :: suffix : List key.lane.types.Witness))).Valid key.lane.scheme (key.app.relation seed) root := by
  have term := CheckpointCheckedHistory.returned_reached key schedule cap attempts P accepted bits _ hit
  obtain ⟨x',y',hit',source,_,_⟩ := CheckpointReachedAccumulator.terminal_origin key B schedule cap attempts accepted bits
    ⟨x,y,hit,term.2,term.1,domain⟩
  cases Option.some.inj (hit.symm.trans hit')
  obtain ⟨f,W,w,opened⟩ := source
  exact ⟨f,W,w,extend_opening key B (ClearVerifierDepth.accepted_steps key.app seed root accepted) x y
    ((CheckpointCheckedHistory.returned key schedule cap attempts P accepted bits _ hit).2) domain later f W w opened⟩

theorem false_prefix (accepted : clearAccepts key.app seed root)
    (absent : ¬∃ ws, (Extraction.history ws).Valid key.lane.scheme (key.app.relation seed) root)
    (bits : coins) (x y : HashInput key.lane.types)
    (hit : runAt (CheckpointCheckedHistory.run key schedule cap attempts P bits) = some (.collision x y))
    (domain : (spongePair X x y).domain = .accumulator) (later : 2 ≤ x.iteration) :
    ∃ (f : FoldClaim key.lane.types) (W : key.lane.types.RunningWitness) (w : key.lane.types.FreshWitness),
      let inp := ((key.app.relation seed).read w).1
      let s := submission key inp W
      f.running = x.running ∧ f.Accepted key.lane.scheme (key.app.relation seed) ∧
      f.Extracted (key.app.relation seed) (.inl (W,w)) ∧
      s.steps.toNat = inp.iteration ∧ s.steps.toNat + 1 = x.iteration ∧ s.steps.toNat < (root).steps ∧ ¬Kind14Work.hasRun s key.seed ∧
      (∀ V, let candidate := submission key inp V
        Kind14Verifier.verifyV1 key candidate.steps candidate.start candidate.finish candidate.file = some () ↔
        key.lane.finalCheck inp.iteration y.running (liveWitness key V)) := by
  obtain ⟨f,W,w,suffix,left,ok,opens,fits,count,_,smaller,ver,extend⟩ :=
    shorter key B schedule cap attempts accepted bits x y hit domain later
  let inp := ((key.app.relation seed).read w).1
  let s := submission key inp W
  change inp.iteration+1 = x.iteration at count
  refine ⟨f,W,w,left,ok,opens,fits,fits.symm ▸ count,smaller,?_,ver⟩
  rintro ⟨ws,z0,start,len,run,last⟩
  change List.ofFn z0 = List.ofFn inp.z0 at start
  cases List.ofFn_injective start
  exact absent ⟨_,extend ws len run (List.ofFn_injective last)⟩

def arguments (v : Kind14Arguments.Arguments) (s : Submission) : Kind14Arguments.Arguments :=
  {v with steps := s.steps, start := s.start, finish := s.finish, file := s.file}

theorem decode (v : Kind14Arguments.Arguments) (original next : Submission)
    (checked : v.check = some original) (same : next.app = original.app) :
    Kind14Arguments.decode (Kind14Arguments.encoding.encode (arguments v next)) = some next := by
  obtain ⟨cap,wf,logCols,block,spans,_⟩ := (Kind14Arguments.check_iff v original).1 checked
  apply (Kind14Arguments.decode_iff ..).2
  refine ⟨_,rfl,(Kind14Arguments.check_iff ..).2 ⟨cap,wf,?_,?_,?_,rfl,rfl,rfl,rfl⟩⟩
  · exact (congrArg Application.logCols same).trans logCols
  · exact (congrArg Application.block same).trans block
  · exact (congrArg Application.spans same).trans spans

def prefixReport (z : Seed) (A : CheckpointChosenApplication.Raw) (bits : coins) : Prop :=
    ∃ (v : Kind14Arguments.Arguments) (s : Submission),
      Kind14Arguments.encoding.decode (A.run pinned) = some v ∧ v.check = some s ∧
      let k := s.key z
      let B := CheckpointChosenApplication.replay A v
      ∃ (x y : HashInput k.lane.types) (f : FoldClaim k.lane.types)
        (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
        let inp := ((k.app.relation (List.ofFn z)).read w).1
        let child := submission k inp W
        evalWithAnswerFn (answers pinned) (simulateQ (lower k.app (List.ofFn z))
          (CheckpointCheckedHistory.run k schedule cap attempts (CheckpointClearFileProducer.producer k B) bits)) = some (.collision x y) ∧
        f.running = x.running ∧ f.Accepted k.lane.scheme (k.app.relation (List.ofFn z)) ∧
        f.Extracted (k.app.relation (List.ofFn z)) (.inl (W,w)) ∧
        child.steps.toNat = inp.iteration ∧ child.steps.toNat + 1 = x.iteration ∧ child.steps.toNat < s.steps.toNat ∧ ¬Kind14Work.hasRun child z ∧
        ∀ V, Kind14Work.falseFile (List.ofFn z) (Kind14Arguments.encoding.encode (arguments v (submission k inp V))) ↔
          k.lane.finalCheck inp.iteration y.running (liveWitness k V)

theorem raw (z : Seed) (A : CheckpointChosenApplication.Raw) (bad : CheckpointChosenApplication.FalseFile z A)
    (bits : coins) (collision : CheckpointReachedAccumulator.reached schedule cap attempts z A 2 bits) :
    prefixReport schedule cap attempts z A bits := by
  obtain ⟨v,s,read,checked,ok,term,late⟩ := collision
  obtain ⟨z',s',hz,decoded,_,absent⟩ := bad
  cases List.ofFn_injective hz
  have decoded' := (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩
  cases Option.some.inj (decoded'.symm.trans decoded)
  let k := s.key z
  let B := CheckpointChosenApplication.replay A v
  let args := CheckpointClearFileProducer.original k B
  obtain ⟨same,valid⟩ := CheckpointReachedAccumulator.submission_value z A v s read checked ok
  have original := CheckpointClearFileProducer.original_claim k B
  have accepted := original.symm ▸ CheckpointClearFileProducer.accepted k args valid
  obtain ⟨count,start,finish⟩ := CheckpointClearFileProducer.endpoints k args valid
  have none : ¬∃ ws, (Extraction.history ws).Valid k.lane.scheme (k.app.relation (List.ofFn z))
      (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned) := by
    rw [original]
    rintro ⟨ws,len,run,last⟩
    apply absent
    have hist : Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app args) z :=
      ⟨ws,_,start,len.trans count,run,(congrArg List.ofFn last).trans finish⟩
    exact same ▸ hist
  obtain ⟨x,y,returned,_,_,domain⟩ := term
  obtain ⟨f,W,w,left,foldOK,opens,fits,counter,less,noRun,verify⟩ := false_prefix k B schedule cap attempts accepted none bits x y returned domain (late x y returned)
  let inp := ((k.app.relation (List.ofFn z)).read w).1
  let child := submission k inp W
  have length := (congrArg Claim.steps original).trans (count.trans (congrArg (fun u : Submission => u.steps.toNat) same))
  refine ⟨v,s,read,checked,x,y,f,W,w,returned,left,foldOK,opens,fits,counter,less.trans_eq length,noRun,?_⟩
  intro V
  have childRead := decode v s (submission k inp V) checked rfl
  constructor
  · rintro ⟨u,c,hu,hc,hok,_⟩
    cases List.ofFn_injective hu
    cases Option.some.inj (childRead.symm.trans hc)
    exact (verify V).mp hok
  · exact fun passes => ⟨z,submission k inp V,rfl,childRead,(verify V).mpr passes,fun run => noRun ((same_run s.app child.steps child.start child.finish (submission k inp V).file child.file z).mp run)⟩

def shortest (z : Seed) (s : Submission) : Prop :=
  ∀ raw child, Kind14Arguments.decode raw = some child → child.app = s.app → child.steps.toNat < s.steps.toNat →
    ¬Kind14Work.falseFile (List.ofFn z) raw

theorem shortest_exists (z : Seed) (bytes : List Bool) (s : Submission)
    (read : Kind14Arguments.decode bytes = some s) (bad : Kind14Work.falseFile (List.ofFn z) bytes) :
    ∃ raw child, Kind14Arguments.decode raw = some child ∧ Kind14Work.falseFile (List.ofFn z) raw ∧
      child.app = s.app ∧ child.steps.toNat ≤ s.steps.toNat ∧ shortest z child := by
  classical
  let represented := fun n : ℕ => ∃ (raw : List Bool) (child : Submission),
    Kind14Arguments.decode raw = some child ∧ Kind14Work.falseFile (List.ofFn z) raw ∧
    child.app = s.app ∧ child.steps.toNat = n
  have original : represented s.steps.toNat := ⟨bytes,s,read,bad,rfl,rfl⟩
  have existsLength : ∃ n, represented n := ⟨_,original⟩
  obtain ⟨raw,child,decoded,invalid,app,size⟩ := Nat.find_spec existsLength
  refine ⟨raw,child,decoded,invalid,app,size.trans_le (Nat.find_min' existsLength original),?_⟩
  intro bs shorter hs ha lt falseFile
  exact Nat.find_min existsLength (lt.trans_eq size) ⟨bs,shorter,hs,falseFile,ha.trans app,rfl⟩

theorem shortest_gap (z : Seed) (A : CheckpointChosenApplication.Raw) (s : Submission)
    (decoded : Kind14Arguments.decode (A.run pinned) = some s)
    (bad : CheckpointChosenApplication.FalseFile z A) (least : shortest z s)
    (bits : coins) (collision : CheckpointReachedAccumulator.reached schedule cap attempts z A 2 bits) :
    let k := s.key z
    ∃ (v : Kind14Arguments.Arguments) (x y : HashInput k.lane.types), v.check = some s ∧
      evalWithAnswerFn (answers pinned) (simulateQ (lower k.app (List.ofFn z))
        (CheckpointCheckedHistory.run k schedule cap attempts (CheckpointClearFileProducer.producer k (CheckpointChosenApplication.replay A v)) bits))
        = some (.collision x y) ∧
      ∀ V, ¬k.lane.finalCheck (x.iteration - 1) y.running (liveWitness k V) := by
  intro k
  obtain ⟨v,s',read,checked,x,y,f,W,w,hit,_,_,_,fit,count,less,_,criterion⟩ := raw schedule cap attempts z A bad bits collision
  have actual := (Kind14Arguments.decode_iff ..).2 ⟨v,(Kind14Arguments.encoding.canonical ..).1 read,checked⟩
  cases Option.some.inj (decoded.symm.trans actual)
  let inp := ((k.app.relation (List.ofFn z)).read w).1
  refine ⟨v,x,y,checked,hit,?_⟩
  intro V valid
  let child := submission k inp V
  change (UInt32.ofNat inp.iteration).toNat < s.steps.toNat at less
  have shorter : child.steps.toNat < s.steps.toNat := by exact less
  apply least _ child (decode v s child checked rfl) rfl shorter
  apply (criterion V).2
  change (submission k inp W).steps.toNat = inp.iteration at fit
  change (submission k inp W).steps.toNat + 1 = x.iteration at count
  have n : inp.iteration = x.iteration - 1 := by omega
  exact n.symm ▸ valid

end ProtogaLattice.Exec.IVC.CheckpointCollisionPrefix
