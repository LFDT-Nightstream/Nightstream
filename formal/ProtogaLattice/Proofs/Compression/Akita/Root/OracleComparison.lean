import ProtogaLattice.Proofs.Compression.Akita.Query.MatchLimit
import ProtogaLattice.Implementation.Compression.Akita.Root.KeyView

/-!
# Comparing the deployed and uniform root squeeze on a cancellation event

DR-028 §7 and Akita d50f700, `fold/root.rs::verify_root`. The verifier makes
one final request at the nonce parsed from the submitted bytes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootOracleComparison

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss AkitaRootVerifier
open AkitaRootSponge AkitaRootQueries AkitaPoolCount AkitaQueryCoverage Compression.Game
open Protocols.IVC AdaptiveFoldGame
open scoped BigOperators
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] squeezeState Keccak.rateBytes AkitaRootVerifier.read AkitaReplayedRoot.draw

abbrev Log := List (Bytes × Bytes)

def byteLog (h : History) : Log := h.map fun e => (e.1,e.2.bytes)

def byteHit (diff : Weights) (bs : Bytes) : Prop :=
  wordValue (bs.take 8) % 4 = 0 ∧ ∃ γ, pool (bs.drop 8) = some γ ∧
    (∃ i, diff i ≠ 0) ∧ AkitaCoefficientPacking.batch γ diff = 0

def dirty (predict : Bytes → Weights) (log : Log) : Prop :=
  ∃ e ∈ log, byteHit (predict e.1) e.2

theorem byte_hit (a : Reply) (diff : Weights) : byteHit diff a.bytes ↔ Hit diff a := by
  have width := length_wordBytes 8 a.1.val
  simp only [byteHit,Hit,Reply.bytes,List.take_left' width,List.drop_left' width,wordValue_wordBytes,
    Nat.mod_eq_of_lt (show a.1.val < 256^8 from a.1.isLt)]

theorem decoded_dirty (predict : Bytes → Weights) (log : History) :
    dirty predict (byteLog log) → ¬ Clean predict log := by
  rintro ⟨e,member,hit⟩ clean
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp member
  exact clean a ha ((byte_hit ..).mp hit)

variable {e k : ℕ} (K : Registry e k)
local notation "req" => File.requests K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key

noncomputable def checkpoint (raw : List Bool) : Option Bytes := do
  let bs ← AdaptiveFoldGame.readOctets raw
  let f ← CompressedVerifiedFile.read K.statements K.key (fun c => (v1Runs K.h8 K.seed K.blocks K.spans c).ppElems) bs
  let root ← AkitaRootVerifier.read f.row (req f) f.arg.opening.2.val
  let desc ← AkitaRootDescriptor.descriptor f.row
  let (nonce,_) ← readNonce root.tail
  return preamble f.draws.sessionBytes desc ++ root.absorbed ++ wordBytes 8 nonce.val

theorem accepted_checkpoint (raw : List Bool) (f : File K.statements) (ok : K.decode raw = some f)
    (r : Root) (d : Draw) (parsed : AkitaRootVerifier.read f.row (req f) f.arg.opening.2.val = some r)
    (drawn : AkitaReplayedRoot.draw f.row f.draws.sessionBytes r = some d) :
    ∃ desc, AkitaRootDescriptor.descriptor f.row = some desc ∧
      checkpoint K raw = some (keyBytes f.draws.sessionBytes desc r d) ∧
      AkitaQueryMatchLimit.deployedBytes (keyBytes f.draws.sessionBytes desc r d) = Keccak.rateBytes 72 d.state ∧
      wordValue ((Keccak.rateBytes 72 d.state).take 8) % 4 = 0 ∧ pool ((Keccak.rateBytes 72 d.state).drop 8) = some d.weights := by
  obtain ⟨bs,octets,checked⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨file,_⟩ := Option.filter_eq_some_iff.mp checked
  unfold AkitaReplayedRoot.draw at drawn
  obtain ⟨desc,descriptor,replayed⟩ := Option.bind_eq_some_iff.mp drawn
  obtain ⟨suffix,state,grind,weights⟩ := (replay_iff ..).mp replayed
  have nonce := (readNonce_iff ..).mpr suffix
  refine ⟨desc,descriptor,?_,?_,grind,weights⟩
  · simp only [checkpoint,octets,Option.bind_some,Option.bind_eq_bind,file,parsed,descriptor,nonce,
      keyBytes,Option.pure_def]
  · simp only [AkitaQueryMatchLimit.deployedBytes,keyBytes,state,Option.map_some,Option.getD_some]

structure Plan where
  ask : Log → Bytes
  submit : Log → List Bool
  table : Bytes → Fin 3 → ℕ → E

def profiles := (CompressedSchedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ K.statements))).bind
  (fun row => CompressedProfile.catalog.lookup row)

theorem accepted_profiles (raw : List Bool) (f : File K.statements) (ok : K.decode raw = some f)
    (r : Root) (parsed : AkitaRootVerifier.read f.row (req f) f.arg.opening.2.val = some r) :
    profiles K = some r.profiles := by
  obtain ⟨bs,_,checked⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨file,_⟩ := Option.filter_eq_some_iff.mp checked
  obtain ⟨⟨parts,tail⟩,_,h⟩ := Option.bind_eq_some_iff.mp file
  obtain ⟨a,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨row,picked,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d,_,final⟩ := Option.bind_eq_some_iff.mp h
  cases final
  simpa only [profiles,picked,Option.bind_some] using ((read_iff ..).mp parsed).1

noncomputable def predictor (p : Plan) (key : Bytes) : Weights :=
  ((profiles K).map (fun profile => AkitaRootKeyView.predict profile p.table key)).getD 0

def EvaluationMismatch (f : File K.statements) (p : Plan) (W V : Table) : Prop :=
  AtCheckpoint K f fun key r _ => ∃ i,
    Compression.Lib.mle (r.statement.requests i).point (p.table key i) ≠
      Compression.Lib.mle (r.statement.requests i).point
        (openingTable (P := K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)) W V i)

theorem mismatch_iff (raw : List Bool) (f : File K.statements) (ok : K.decode raw = some f)
    (p : Plan) (W V : Table) :
    Changed K f (predictor K p) W V ↔ EvaluationMismatch K f p W V := by
  classical
  have atRoot (r : Root) (d : Draw) (desc : Bytes)
      (parsed : AkitaRootVerifier.read f.row (req f) f.arg.opening.2.val = some r) :
      predictor K p (keyBytes f.draws.sessionBytes desc r d) =
        discrepancy r (p.table (keyBytes f.draws.sessionBytes desc r d)) := by
    simp only [predictor,accepted_profiles K raw f ok r parsed,Option.map_some,Option.getD_some,
      AkitaRootKeyView.predict_key]
  constructor
  · rintro ⟨r,d,desc,parsed,hd,drawn,changed⟩
    refine ⟨r,d,desc,parsed,hd,drawn,?_⟩
    by_contra! same
    apply changed
    rw [atRoot r d desc parsed]
    funext i
    exact congrArg ((r.statement.requests i).value - ·) (same i)
  · rintro ⟨r,d,desc,parsed,hd,drawn,i,ne⟩
    refine ⟨r,d,desc,parsed,hd,drawn,?_⟩
    change predictor K p _ ≠ _
    rw [atRoot r d desc parsed]
    intro equal
    exact ne (sub_right_inj.mp (congrFun equal i))

def realLog (p : Plan) : ℕ → Log
  | 0 => []
  | n+1 =>
    let log := realLog p n
    let key := p.ask log
    (key,AkitaQueryMatchLimit.deployedBytes key)::log

def submission (p : Plan) (q : ℕ) := p.submit (realLog p q)

noncomputable def verifiedLog (p : Plan) (q : ℕ) : Log :=
  let log := realLog p q
  match checkpoint K (p.submit log) with
  | none => log
  | some key => (key,AkitaQueryMatchLimit.deployedBytes key)::log

noncomputable def nextKey (p : Plan) (q : ℕ) (h : Log) : Option Bytes :=
  if h.length < q then some (p.ask h) else checkpoint K (p.submit h)

def evaluate (ask : Log → Option Bytes) (answer : Bytes → Bytes) : ℕ → Log
  | 0 => []
  | n+1 =>
    let h := evaluate ask answer n
    match ask h with
    | none => h
    | some key => (key,answer key)::h

theorem real_length (p : Plan) (n : ℕ) : (realLog p n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [realLog,List.length_cons,ih]

theorem real_prefix (p : Plan) (q n : ℕ) (le : n ≤ q) :
    evaluate (nextKey K p q) AkitaQueryMatchLimit.deployedBytes n = realLog p n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [evaluate,ih (by omega)]
    simp only [nextKey,real_length,ite_eq_left (show n < q by omega),realLog]

theorem real_verified (p : Plan) (q : ℕ) :
    evaluate (nextKey K p q) AkitaQueryMatchLimit.deployedBytes (q+1) = verifiedLog K p q := by
  rw [evaluate,real_prefix K p q q le_rfl]
  simp only [nextKey,real_length,lt_irrefl,ite_false,verifiedLog]

noncomputable def idealSuccess (p : Plan) (q : ℕ) (s : Strategy History) : ℝ :=
  prob s (queries (predictor K p) (nextKey K p q ∘ byteLog) (q+1) []) (fun h => dirty (predictor K p) (byteLog h))

theorem ideal_bound (p : Plan) (q : ℕ) (s : Strategy History) :
    idealSuccess K p q s ≤ (q+1 : ℕ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) :=
  (prob_mono _ _ (decoded_dirty (predictor K p))).trans (any_query ..)

theorem cancellation_detected (p : Plan) (q : ℕ) (f : File K.statements)
    (ok : K.decode (submission p q) = some f) (W V : Table) (source : AkitaRootHistoryLoss.Source)
    (cancelled : AkitaRootHistoryLoss.Cancelled K f W V source) :
    EvaluationMismatch K f p W V ∨ dirty (predictor K p) (verifiedLog K p q) := by
  obtain ⟨r,d,parsed,drawn,_,wrong,zero⟩ := cancelled
  obtain ⟨desc,descriptor,key,bytes,grind,weights⟩ := accepted_checkpoint K _ f ok r d parsed drawn
  let diff := discrepancy r (openingTable (P := K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)) W V)
  let input := keyBytes f.draws.sessionBytes desc r d
  by_cases same : (predictor K p) input = diff
  · right
    have member : (input,AkitaQueryMatchLimit.deployedBytes input) ∈ verifiedLog K p q := by
      unfold verifiedLog
      change checkpoint K (p.submit (realLog p q)) = some input at key
      simp only [key,List.mem_cons_self]
    exact ⟨_,member, by
      change byteHit ((predictor K p) input) (AkitaQueryMatchLimit.deployedBytes input)
      rw [same,show AkitaQueryMatchLimit.deployedBytes input = _ from bytes]
      exact ⟨grind,d.weights,weights,wrong,zero⟩⟩
  · exact Or.inl ((mismatch_iff K _ f ok p W V).mp ⟨r,d,desc,parsed,descriptor,drawn,same⟩)

def ChangedOn {Ω : Type} (raw : Ω → List Bool) (plans : Ω → Plan)
    (tables : Ω → File K.statements → Table × Table) (t : Ω) : Prop :=
  K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2 ∧
    EvaluationMismatch K f (plans t) (tables t f).1 (tables t f).2

def SpongeGap {Ω : Type} [Fintype Ω] (plans : Ω → Plan) (q : ℕ) (δ : ℝ) : Prop :=
  chance (fun t => dirty (predictor K (plans t))
      (evaluate (nextKey K (plans t) q) AkitaQueryMatchLimit.deployedBytes (q+1))) ≤
    (𝔼 t, idealSuccess K (plans t) q (fun _ _ _ => Classical.choice inferInstance)) + δ

theorem cancellation_bound {Ω : Type} [Fintype Ω] [Nonempty Ω] (raw : Ω → List Bool) (plans : Ω → Plan)
    (q : ℕ) (δ : ℝ) (same : ∀ t, submission (plans t) q = raw t) (gap : SpongeGap K plans q δ)
    (tables : Ω → File K.statements → Table × Table) (source : Ω → File K.statements → AkitaRootHistoryLoss.Source) :
    chance (fun t => K.OnAccepted (raw t) fun f => AkitaRootHistoryLoss.Cancelled K f (tables t f).1 (tables t f).2 (source t f)) ≤
      chance (ChangedOn K raw plans tables) + ((q+1 : ℕ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) + δ) := by
  classical
  have cover (t : Ω) : K.OnAccepted (raw t) (fun f => AkitaRootHistoryLoss.Cancelled K f
      (tables t f).1 (tables t f).2 (source t f)) →
      ChangedOn K raw plans tables t ∨ dirty (predictor K (plans t)) (verifiedLog K (plans t) q) := by
    rintro ⟨f,ok,bad⟩
    exact (cancellation_detected K _ q f ((same t).symm ▸ ok) _ _ _ bad).imp_left fun h =>
      ⟨f,ok,AkitaRootHistoryLoss.cancelled_disagrees K f _ _ _ bad,h⟩
  have ideal := Finset.expect_le_expect (s := Finset.univ) fun t _ =>
    ideal_bound K (plans t) q (fun _ _ _ => Classical.choice inferInstance)
  rw [Fintype.expect_const] at ideal
  simp only [SpongeGap,real_verified] at gap
  apply LE.le.trans _ (add_le_add_right (gap.trans (add_le_add_left ideal δ)) _)
  unfold chance
  rw [← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  have h := cover t
  split_ifs <;> norm_num
  tauto

def EventBounds (c : Fin k) (budget : MachineProfile) (q : ℕ)
    (missing changed sponge replay collision : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let x := seedBits K.seed
    let Ω := Fin (bits x.length) → Bool
    ∃ (plans : Ω → Plan) (tables : Ω → File K.statements → Table × Table)
      (source : Ω → File K.statements → AkitaRootHistoryLoss.Source),
      (∀ t, submission (plans t) q = A x t) ∧ SpongeGap K plans q sponge ∧
      chance (ChangedOn K (A x) plans tables) ≤ changed ∧
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.Missing K f (tables t f).1 (tables t f).2 (source t f)) ≤ missing ∧
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.BadReplay K f (tables t f).1 (tables t f).2) ≤ replay ∧
      chance (fun t => K.OnAccepted (A x t) fun f =>
        AkitaRootHistoryLoss.Collision K c f (tables t f).1 (tables t f).2) ≤ collision

theorem events (c : Fin k) (budget : MachineProfile) (q : ℕ) (missing changed sponge replay collision : ℝ)
    (bounds : EventBounds K c budget q missing changed sponge replay collision) :
    AkitaRootHistoryLoss.EventBounds K c budget missing
      (changed + ((q+1 : ℕ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) + sponge)) replay collision := by
  intro bits A admitted
  obtain ⟨plans,tables,source,same,gap,changedBound,missingBound,replayBound,collisionBound⟩ := bounds bits A admitted
  exact ⟨tables,source,missingBound,(cancellation_bound K _ plans q sponge same gap tables source).trans
    (add_le_add_left changedBound _),replayBound,collisionBound⟩

theorem transfer {e k : ℕ} (K : Registry e k) (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries q : ℕ) (missing changed sponge replay collision ε : ℝ)
    (events : EventBounds K c budget q missing changed sponge replay collision)
    (total : missing + (changed + ((q+1 : ℕ) * (1 / (4 * (Params.v1Modulus : ℝ)^2)) + sponge)) + replay + collision ≤ ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      ∃ st : Strategy (Result (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)),
        chance (fun t => verifiedFalseHistory K.h8 (List.ofFn seed) K.blocks K.spans (CompressedOneStepTransfer.verifyAt K registered) c
          (A (seedBits (List.ofFn seed)) t)) ≤ prob st (restore (CompressedOneStepTransfer.setupAt K registered).game queries []) (FalseHistory c) + ε :=
  AkitaRootHistoryLoss.transfer K remaining fixed c seed registered fits covered one wf small size budget queries
    missing _ replay collision ε (AkitaRootOracleComparison.events K c budget q missing changed sponge replay collision events) total

end ProtogaLattice.Exec.IVC.Lane.AkitaRootOracleComparison
