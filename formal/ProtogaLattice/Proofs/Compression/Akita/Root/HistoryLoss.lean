import ProtogaLattice.Implementation.Compression.Akita.Root.ReplayedRoot
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Transfer

/-!
# False one-step histories after replaying Akita's root batch

DR-028 §7. The table and physical-partial sources see the adversary tape and the actual
checked file. The evaluation-batch weights are the ones the pinned root transcript produced.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootHistoryLoss

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Protocols.IVC
open Compression.Game AdaptiveFoldGame AkitaRootVerifier AkitaRootSponge AkitaPackedOpening
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey AkitaReplayedRoot.draw AkitaRootVerifier.read

variable {e k : ℕ} (K : Registry e k)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)
local notation "req" => File.requests K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key

abbrev Source := Root → Draw → Option Words

def OnRoot (f : File K.statements) (event : Root → Draw → Prop) : Prop :=
  ∃ r d, read f.row (req f) f.arg.opening.2.val = some r ∧
    AkitaReplayedRoot.draw f.row f.draws.sessionBytes r = some d ∧ event r d

def Recovered (source : Source) (table : Fin 3 → ℕ → E) (r : Root) (d : Draw) : Prop :=
  ∃ words, source r d = some words ∧ Partials r words table ∧ Equation r d.weights words

def Cancels (table : Fin 3 → ℕ → E) (r : Root) (d : Draw) : Prop :=
  let diff := fun i => (r.statement.requests i).value - Compression.Lib.mle (r.statement.requests i).point (table i)
  (∃ i, diff i ≠ 0) ∧ AkitaCoefficientPacking.batch d.weights diff = 0

def Missing (f : File K.statements) (W V : Table) (source : Source) : Prop :=
  ¬ K.OpeningsAgree f W V ∧ OnRoot K f (fun r d => ¬ Recovered source (openingTable (P := K.setup.argParams ns) W V) r d)

def Cancelled (f : File K.statements) (W V : Table) (source : Source) : Prop :=
  OnRoot K f (fun r d => let table := openingTable (P := K.setup.argParams ns) W V
    Recovered source table r d ∧ Cancels table r d)

theorem missing_not_cancelled (f : File K.statements) (W V : Table) (source : Source)
    (miss : Missing K f W V source) : ¬ Cancelled K f W V source := by
  obtain ⟨_,r,d,parsed,drawn,absent⟩ := miss
  rintro ⟨r',d',parsed',drawn',has,_⟩
  obtain rfl := Option.some.inj (parsed'.symm.trans parsed)
  obtain rfl := Option.some.inj (drawn'.symm.trans drawn)
  exact absent has

theorem cancelled_disagrees (f : File K.statements) (W V : Table) (source : Source)
    (cancelled : Cancelled K f W V source) : ¬ K.OpeningsAgree f W V := by
  obtain ⟨r,_,parsed,_,_,⟨i,wrong⟩,_⟩ := cancelled
  obtain ⟨_,same,_⟩ := (read_iff ..).mp parsed
  intro good
  have agree := good i
  change (req f i).value = Compression.Lib.mle (req f i).point _ at agree
  rw [same] at agree
  exact wrong (sub_eq_zero.mpr agree)

theorem opening_cases (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    (raw : List Bool) (f : File K.statements) (ok : K.decode raw = some f) (W V : Table)
    (source : Source) (wrong : ¬ K.OpeningsAgree f W V) :
    Missing K f W V source ∨ Cancelled K f W V source := by
  classical
  obtain ⟨bs,_,checked⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,pass⟩ := Option.filter_eq_some_iff.mp checked
  simp only [CompressedVerifiedFile.accepted,Bool.and_eq_true] at pass
  have verified := pass.2
  rw [fixed] at verified
  obtain ⟨_,r,d,parsed,drawn,_,_⟩ := (AkitaReplayedRoot.accepted ..).mp verified
  let table := openingTable (P := K.setup.argParams ns) W V
  by_cases recovered : Recovered source table r d
  · refine Or.inr ⟨r,d,parsed,drawn,recovered,?_⟩
    obtain ⟨profiles,same,_⟩ := (read_iff ..).mp parsed
    obtain ⟨words,_,binds,eq⟩ := recovered
    have falseSlot : ∃ i, (r.statement.requests i).value ≠
        Compression.Lib.mle (r.statement.requests i).point (table i) := by
      by_contra! all
      apply wrong
      change ∀ i, (req f i).value = Compression.Lib.mle (req f i).point (table i)
      rw [same]
      exact all
    have scalar (i : Fin 3) : ((axes r i).scalar (words i)) =
        Compression.Lib.mle (r.statement.requests i).point (table i) :=
      AkitaCoefficientPacking.Shape.scalar_opening _ _ (AkitaPackingShapes.point_length _ _ _ profiles _ i).le _ _ (binds i)
    refine ⟨falseSlot.imp (fun i ne => sub_ne_zero.mpr ne),?_⟩
    change AkitaCoefficientPacking.batch d.weights (fun i => (r.statement.requests i).value) =
      AkitaCoefficientPacking.batch d.weights (fun i => (axes r i).scalar (words i)) at eq
    have target := funext scalar
    rw [target] at eq
    simpa only [AkitaCoefficientPacking.batch,mul_sub,Finset.sum_sub_distrib,sub_eq_zero] using eq
  · exact Or.inl ⟨wrong,r,d,parsed,drawn,recovered⟩

def BadReplay (f : File K.statements) (W V : Table) : Prop :=
  K.OpeningsAgree f W V ∧ ¬ K.ReplayOutside f W V

def Collision (c : Fin k) (f : File K.statements) (W V : Table) : Prop :=
  K.OpeningsAgree f W V ∧ K.ReplayOutside f W V ∧ K.SplitCollision c f W

theorem chance_le_four {Ω : Type} [Fintype Ω] (p a b c d : Ω → Prop)
    (covers : ∀ t, p t → a t ∨ b t ∨ c t ∨ d t) :
    chance p ≤ chance a + chance b + chance c + chance d := by
  classical
  unfold chance
  rw [← Finset.expect_add_distrib,← Finset.expect_add_distrib,← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  have h := covers t
  split_ifs <;> norm_num
  tauto

theorem bound_of_clear (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining)) (c : Fin k)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table)
    (source : Ω → File K.statements → Source)
    (event : Ω → File K.statements → Prop)
    (terminal : ∀ t f, let W := (tables t f).1
      let V := (tables t f).2
      let o := K.outcome f W
      K.OpeningsAgree f W V → K.ReplayOutside f W V → K.setup.Clear o →
      (¬ ∃ ws, (Extraction.history ws).Valid (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
        (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)) (claimOf c (some (some o)))) → event t f) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => Missing K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => Cancelled K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => BadReplay K f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) (event t)) := by
  apply chance_le_four
  rintro t ⟨runs,verified,absent⟩
  obtain ⟨f,hf,rfl⟩ := Option.map_eq_some_iff.mp verified
  by_cases opens : K.OpeningsAgree f (tables t f).1 (tables t f).2
  · by_cases outside : K.ReplayOutside f (tables t f).1 (tables t f).2
    · obtain ⟨bs,_,ok⟩ := Option.bind_eq_some_iff.mp hf
      have clear : K.setup.Clear (K.outcome f (tables t f).1) :=
        CompressedVerifiedFile.witnesses K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.two
          K.key K.verifyOpening bs f ok wf small size (tables t f).1 (tables t f).2 (fun _ => opens) outside
      exact Or.inr (Or.inr (Or.inr ⟨f,hf,terminal t f opens outside clear absent⟩))
    · exact Or.inr (Or.inr (Or.inl ⟨f,hf,opens,outside⟩))
  · rcases opening_cases K remaining fixed (raw t) f hf (tables t f).1 (tables t f).2 (source t f) opens with miss | cancel
    · exact Or.inl ⟨f,hf,miss⟩
    · exact Or.inr (Or.inl ⟨f,hf,cancel⟩)

/-- The physical-partial source supplies words for the parsed root and its replayed draw.
The final two events use only tapes with matching public openings. -/
theorem bound (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining)) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (one : (K.statements c).steps = 1) (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table)
    (source : Ω → File K.statements → Source) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => Missing K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => Cancelled K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => BadReplay K f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => Collision K c f (tables t f).1 (tables t f).2) := by
  apply bound_of_clear K remaining fixed c wf small size raw tables source
  intro t f
  dsimp only
  intro opens outside clear absent
  exact ⟨opens,outside,CompressedFileHistory.one_false_history K.h8 K.seed K.blocks K.spans K.setup c
    fits covered (K.outcome f (tables t f).1) clear one absent⟩

def EventBounds (c : Fin k) (budget : MachineProfile) (missing cancelled replay collision : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let x := seedBits K.seed
    let Ω := Fin (bits x.length) → Bool
    ∃ (tables : Ω → File K.statements → Table × Table) (source : Ω → File K.statements → Source),
      chance (fun t => K.OnAccepted (A x t) fun f => Missing K f (tables t f).1 (tables t f).2 (source t f)) ≤ missing ∧
      chance (fun t => K.OnAccepted (A x t) fun f => Cancelled K f (tables t f).1 (tables t f).2 (source t f)) ≤ cancelled ∧
      chance (fun t => K.OnAccepted (A x t) fun f => BadReplay K f (tables t f).1 (tables t f).2) ≤ replay ∧
      chance (fun t => K.OnAccepted (A x t) fun f => Collision K c f (tables t f).1 (tables t f).2) ≤ collision

/-- The sum bounds the real false-history event directly at this setup. Consequently any ideal
strategy suffices, for every query budget, by nonnegativity of its false-history probability. -/
theorem transfer (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (missing cancelled replay collision ε : ℝ)
    (events : EventBounds K c budget missing cancelled replay collision)
    (total : missing + cancelled + replay + collision ≤ ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      ∃ st : Strategy (Result (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)),
        chance (fun t => verifiedFalseHistory K.h8 (List.ofFn seed) K.blocks K.spans (CompressedOneStepTransfer.verifyAt K registered) c
          (A (seedBits (List.ofFn seed)) t)) ≤ prob st (restore (CompressedOneStepTransfer.setupAt K registered).game queries []) (FalseHistory c) + ε := by
  generalize hx : List.ofFn seed = bytes at registered ⊢
  cases registered
  intro bits A admitted
  obtain ⟨tables, source, failed, cancelled, replayed, collisions⟩ := events bits A admitted
  let st : Strategy (Result (v1Runs K.h8 K.seed K.blocks K.spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st, ?_⟩
  have real := bound K remaining fixed c fits covered one wf small size (A (seedBits K.seed)) tables source
  exact real.trans (((add_le_add (add_le_add (add_le_add failed cancelled) replayed) collisions).trans total).trans
    (le_add_of_nonneg_left (ScheduledFile.prob_nonnegative st _ _)))

end ProtogaLattice.Exec.IVC.Lane.AkitaRootHistoryLoss
