import ProtogaLattice.Proofs.Compression.History.Joint
import ProtogaLattice.Proofs.IVC.Scheme.CertifiedChain

/-! # Joint extraction and soundness across the registered lanes -/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  AdaptiveFoldGame CompressedFileHistory Compression.Game

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} {Ω : Type} [Fintype Ω] [Nonempty Ω]
  (F : Frame e k) (submit : Ω → List UInt8) (tables : Ω → File F.registry.statements → Table × Table)
  (c : Fin k)
local notation "K" => F.registry
local notation "X" => v1Runs F.registry.h8 F.registry.seed F.registry.blocks F.registry.spans
local notation "Y" => v1LaneIVC F.registry.h8 F.registry.seed (F.registry.blocks c) (F.registry.spans c)
local notation "R" => v1LaneRelations F.registry.h8 F.registry.seed (F.registry.blocks c) (F.registry.spans c)
local notation "T" => LaneIVC.types Y
local notation "schemeOf" => LaneIVC.scheme Y
local notation "J" => F.statement c

noncomputable def submitted (t : Ω) : Result X :=
  match verify K (submit t) with
  | none => none
  | some f => some (some (F.registry.outcome f (tables t f).1))

noncomputable def attack : Adversary T (Result X) where
  Tape := Ω
  claim t := claimOf c (F.submitted submit tables t)

noncomputable def split : Stage T (Result X) :=
  (F.attack submit tables c).stageSplit schemeOf R (F.registry.setup.extractOf c)

local notation "initial" => F.split submit tables c
local notation "depth" => (Unified.Statement.steps (F.statement c) - 1)
local notation "Extractors" => Chain schemeOf R initial depth

/-- Only the final pending output of these extractors counts as evidence. -/
def Outcome (f : File F.registry.statements) (W : Table) (pending : Pending T) : Prop :=
  ∃ result, pending = .done result ∧ Path K c f W result ∧
    match result with
    | .history ws => (J).Executes (ws.map fun w => (F.project c w).ports) ∨ (J).Collision (F.project c) ws
    | .collision x y => x ≠ y ∧ (schemeOf).hash x = (schemeOf).hash y ∧
        x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus
    | .broken b => (R).breaks b

theorem recovered (reg : F.Registered) (ch : Extractors) (d : ch.last.Tape)
    (replays : ch.Replays d) {f : File F.registry.statements}
    (ok : verify K (submit (ch.root d)) = some f)
    (opens : F.registry.OpeningsAgree f (tables (ch.root d) f).1 (tables (ch.root d) f).2)
    (outside : F.registry.ReplayOutside f (tables (ch.root d) f).1 (tables (ch.root d) f).2) :
    F.Outcome c f (tables (ch.root d) f).1 (ch.last.pending d) := by
  let W := (tables (ch.root d) f).1
  let V := (tables (ch.root d) f).2
  let o := F.registry.outcome f W
  let app := registered F.registry.h8 F.registry.blocks F.registry.spans c (reg c).fits (reg c).spans
  have clear : F.registry.setup.Clear o :=
    witnesses F.registry.statements F.registry.h8 F.registry.seed F.registry.blocks F.registry.spans
      F.registry.setup F.registry.four F.registry.span F.registry.two F.registry.key F.registry.verifyOpening
      _ f ok (reg c).wf (reg c).small (reg c).size W V (fun _ => opens) outside
  have splitOk := CompressSetup.accepts_extract (S := F.registry.setup) (c := c)
    (v1LaneLayout F.registry.h8 F.registry.seed (F.registry.blocks c) (F.registry.spans c))
    v1LaneGamma (v1LaneGamma_ge F.registry.h8 F.registry.seed (F.registry.blocks c) (F.registry.spans c))
    1 Params.v1.chainMSIS le_rfl clear
  have cap : (o.1 c).steps ≤ 64 := (clear c).1.2.1
  have count : (o.1 c).steps = (J).steps := (reg c).steps
  let cl := claimOf c (some (some o))
  have size : cl.steps = (J).steps := count
  have names : (initial).claim (ch.root d) = cl := by
    change claimOf c (F.submitted submit tables (ch.root d)) = cl
    unfold submitted
    rw [ok]
  let start := Pending.startSplit schemeOf R (F.registry.setup.extractOf c) cl
  have beginEq : (initial).pending (ch.root d) = start := by
    change Pending.startSplit schemeOf R (F.registry.setup.extractOf c) ((initial).claim (ch.root d)) = start
    rw [names]
  unfold Chain.Replays at replays
  rw [names, beginEq] at replays
  have good : start.Good schemeOf R depth cl :=
    Pending.good_startSplit (ReachableTerminal.circuit app F.registry.seed) splitOk (by change cl.steps ≤ _; omega)
  obtain ⟨responses, result, length, valid, replay, terminal, resultOk⟩ := replays good
  have small : cl.steps < Params.v1Modulus := cap.trans_lt (by decide)
  have safe := Counters.responses_safe app F.registry.seed responses start
    (Counters.split_safe app F.registry.seed (F.registry.setup.extractOf c) cl small splitOk) valid
  change counterSafe (responses.foldl (Pending.advance schemeOf R) start) at safe
  rw [replay] at safe
  have path : Path K c f W result :=
    ⟨responses, by omega, by change responses.length ≤ cl.steps - 1; omega, valid, replay, resultOk, safe⟩
  refine ⟨result, terminal, path, ?_⟩
  cases result with
  | history ws => exact JointHistory.history (reg c) (ws := ws) resultOk
  | collision x y => exact ⟨resultOk.1, resultOk.2, safe⟩
  | broken b => exact resultOk

structure Conditions {U : Types} {P : Type} (scheme : Scheme U) (relations : Relations U)
    (start : Stage U P) where
  admitted : NifsAdversary U → Prop
  stages : Stage U P → Prop
  efficient : (A : NifsAdversary U) → NifsExtractor A → Prop
  ε : ℝ
  a1 : Assumption1 scheme relations admitted efficient ε
  closed : Closed scheme relations admitted stages efficient
  first : stages start

abbrev Assumptions := Conditions schemeOf R initial

abbrev Extractor := Extractors

theorem select (reg : F.Registered) (A : F.Assumptions submit tables c) :
    ∃ ch : Extractors, ch.Efficient A.efficient ∧
      chance (fun d => ¬ ch.Replays d) ≤ ((depth : ℕ) : ℝ) * A.ε := by
  have circuit : (schemeOf).CircuitSound R :=
    ReachableTerminal.circuit
      (registered F.registry.h8 F.registry.blocks F.registry.spans c (reg c).fits (reg c).spans)
      F.registry.seed
  exact Chain.certified A.a1 circuit A.closed depth initial A.first

def Clean (t : Ω) (f : File F.registry.statements) : Prop :=
  verify K (submit t) = some f ∧
    F.registry.OpeningsAgree f (tables t f).1 (tables t f).2 ∧
    F.registry.ReplayOutside f (tables t f).1 (tables t f).2

/-- Evidence is tied to the actual extracted output and the checked claim.
    A history with a wrong opening must supply two different bounded digest inputs. -/
def Evidence (ch : Extractors) (d : ch.last.Tape) : Prop :=
  ∃ f, F.Clean submit tables (ch.root d) f ∧
    F.Outcome c f (tables (ch.root d) f).1 (ch.last.pending d) ∧
    match ch.last.pending d with
    | .done (.history ws) => (J).Collision (F.project c) ws
    | .done (.collision ..) | .done (.broken _) => True
    | .fold .. => False

def Missing (t : Ω) : Prop :=
  (∃ f, F.Clean submit tables t f) ∧ ¬ ∃ trace, (J).Executes trace

theorem missing_bound (reg : F.Registered) (ch : Extractors) :
    chance (F.Missing submit tables c) ≤
      chance (fun d => ¬ ch.Replays d) + chance (F.Evidence submit tables c ch) := by
  refine le_trans (ch.chance_root (F.Missing submit tables c)).symm.le ?_
  apply Chain.chance_union
  rintro d ⟨⟨f, clean⟩, absent⟩
  by_cases replays : ch.Replays d
  · have out := F.recovered submit tables c reg ch d replays clean.1 clean.2.1 clean.2.2
    refine .inr ⟨f, clean, out, ?_⟩
    obtain ⟨result, hit, _, h⟩ := out
    rw [hit]
    cases result with
    | history ws =>
      rcases h with execution | collision
      · exact False.elim (absent ⟨_, execution⟩)
      · exact collision
    | collision x y | broken b => trivial
  · exact .inl replays

omit [Nonempty Ω] in
theorem chance_any (p : Fin k → Ω → Prop) :
    chance (fun t => ∃ i, p i t) ≤ ∑ i, chance (p i) := by
  classical
  unfold chance
  rw [← Finset.expect_sum_comm]
  apply Finset.expect_le_expect
  intro t _
  split
  · rename_i h
    obtain ⟨i, hi⟩ := h
    have at_i := Finset.single_le_sum (f := fun j => if p j t then (1 : ℝ) else 0)
      (fun j _ => by split <;> norm_num) (Finset.mem_univ i)
    simpa only [ite_eq_left hi] using at_i
  · exact Finset.sum_nonneg fun _ _ => by split <;> norm_num

def FalseClaim (t : Ω) : Prop :=
  (verify K (submit t)).isSome ∧ ∃ i, ¬ ∃ trace, (F.statement i).Executes trace

/-- DR-038 and DR-018. One opening and one replay term for the entire frame,
    plus the loss of each reverse fold and the actual extractors' evidence events. -/
theorem sound (reg : F.Registered) (A : ∀ i, F.Assumptions submit tables i) :
    ∃ chains : ∀ i, F.Extractor submit tables i,
      (∀ i, (chains i).Efficient (A i).efficient) ∧
      chance (F.FalseClaim submit) ≤
        F.risk submit tables (fun f W V => ¬ F.registry.OpeningsAgree f W V) +
        F.risk submit tables (fun f W V => ¬ F.registry.ReplayOutside f W V) +
        ∑ i, ((((F.statement i).steps - 1 : ℕ) : ℝ) * (A i).ε +
          chance (F.Evidence submit tables i (chains i))) := by
  choose chains efficient bound using fun i => F.select submit tables i reg (A i)
  refine ⟨chains, efficient, ?_⟩
  have union := (chance_any (F.Missing submit tables)).trans (Finset.sum_le_sum fun i _ =>
    (F.missing_bound submit tables i reg (chains i)).trans
      (add_le_add (bound i) (le_refl _)))
  refine le_trans (CompressedOneStepLoss.chance_le_three _ _ _
    (fun t => ∃ i, F.Missing submit tables i t) ?_) (add_le_add (le_refl _) union)
  rintro t ⟨ok, i, absent⟩
  obtain ⟨f, checked⟩ := Option.isSome_iff_exists.mp ok
  by_cases opens : F.registry.OpeningsAgree f (tables t f).1 (tables t f).2
  · by_cases outside : F.registry.ReplayOutside f (tables t f).1 (tables t f).2
    · exact .inr (.inr ⟨i, ⟨f, checked, opens, outside⟩, absent⟩)
    · exact .inr (.inl ⟨f, checked, outside⟩)
  · exact .inl ⟨f, checked, opens⟩

end ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame
