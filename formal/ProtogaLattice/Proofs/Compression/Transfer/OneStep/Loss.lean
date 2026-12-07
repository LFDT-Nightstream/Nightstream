import ProtogaLattice.Proofs.Compression.Files.History
import ProtogaLattice.Spec.Compression.Transfer.Lane
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-!
# False histories for a one-step registered compressed run

The three loss events use the same submitted bits, accepted file, and supplied tables.
The last event records the collision returned by the first split of that file (DR-018).
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedOneStepLoss

open Circuit CompressedArgument CompressedVerifiedFile Protocols.IVC
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

structure Registry (e k : ℕ) where
  h8 : 4 + 4 < 2 ^ e
  seed : List UInt8
  blocks : Fin k → Block Params.v1Modulus 4
  spans : Fin k → List Span
  statements : Fin k → CompressedPrefix.Statement
  setup : CompressSetup (v1Runs h8 seed blocks spans)
  four : setup.lookups = 4
  span : (setup.layout (CompressedPrefix.Statement.steps ∘ statements)).spanVars =
    CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ statements))
  two : (setup.vf (CompressedPrefix.Statement.steps ∘ statements)).columnVars = 2
  key : CompressedTranscript.Key
  verifyOpening : VerifyOpening

namespace Registry

variable {e k : ℕ} (K : Registry e k)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)
local notation "fileRuns" => File.runs K.statements K.h8 K.seed K.blocks K.spans
local notation "filePath" => File.path K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span

noncomputable def decode (raw : List Bool) : Option (File K.statements) :=
  (AdaptiveFoldGame.readOctets raw).bind (checked K.statements K.h8 K.seed K.blocks K.spans
    K.setup K.four K.span K.key K.verifyOpening)

noncomputable def verify (raw : List Bool) : Option (Runs (v1Runs K.h8 K.seed K.blocks K.spans)) :=
  (K.decode raw).map fileRuns

def HasHistory (c : Fin k) : Prop :=
  let S := ((v1Runs K.h8 K.seed K.blocks K.spans) c).scheme
  let st := K.statements c
  ∃ ws, ws.length = st.steps ∧ S.ValidRun st.z0 ws ∧ ws.foldl S.step st.z0 = st.zn

theorem false_history_iff (c : Fin k) (raw : List Bool) :
    verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c raw ↔
      (K.verify raw).isSome ∧ ¬ K.HasHistory c := by
  cases decoded : K.decode raw with
  | none => simp [verifiedFalseHistory,verify,decoded]
  | some f =>
    simp only [verifiedFalseHistory,verify,decoded,Option.map_some,Option.some.injEq,
      exists_eq_left',Option.isSome_some,true_and]
    rfl

def OnAccepted (raw : List Bool) (event : File K.statements → Prop) : Prop :=
  ∃ f, K.decode raw = some f ∧ event f

def OpeningsAgree (f : File K.statements) (W V : Table) : Prop :=
  ∀ i, let request := f.requests K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.key i
       request.value = Compression.Lib.mle request.point (openingTable (P := K.setup.argParams ns) W V i)

def ReplayOutside (f : File K.statements) (W V : Table) : Prop :=
  Outside K.h8 K.seed K.blocks K.spans K.setup (fileRuns f) f.arg (filePath f) K.two W V

noncomputable def outcome (f : File K.statements) (W : Table) : Outcome (v1Runs K.h8 K.seed K.blocks K.spans) :=
  ⟨fileRuns f, (filePath f).freshOutput K.h8 K.seed K.blocks K.spans K.setup (fileRuns f) f.arg,
    (filePath f).statement K.h8 K.seed K.blocks K.spans K.setup (fileRuns f) f.arg, W⟩

def SplitCollision (c : Fin k) (f : File K.statements) (W : Table) : Prop :=
  let Y := v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
  let R := v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
  let claim := claimOf c (some (some (K.outcome f W)))
  ∃ x y, Pending.startSplit (LaneIVC.scheme Y) R (K.setup.extractOf c) claim = .done (.collision x y) ∧
    x ≠ y ∧ (LaneIVC.scheme Y).hash x = (LaneIVC.scheme Y).hash y ∧
    x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus

end Registry

open Compression.Game in
theorem chance_le_three {Ω : Type} [Fintype Ω] (p a b c : Ω → Prop)
    (covers : ∀ t, p t → a t ∨ b t ∨ c t) :
    chance p ≤ chance a + chance b + chance c := by
  classical
  unfold chance
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  have cover := covers t
  split_ifs <;> norm_num
  tauto

open Compression.Game in
/-- The table source sees both the randomness and the checked file. No extraction or
independence property of that source enters this decomposition. -/
theorem bound {e k : ℕ} (K : Registry e k) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => K.SplitCollision c f (tables t f).1) := by
  apply chance_le_three
  rintro t ⟨runs, verified, absent⟩
  obtain ⟨f, hf, rfl⟩ := Option.map_eq_some_iff.mp verified
  by_cases opens : K.OpeningsAgree f (tables t f).1 (tables t f).2
  · by_cases outside : K.ReplayOutside f (tables t f).1 (tables t f).2
    · obtain ⟨bs, _, ok⟩ := Option.bind_eq_some_iff.mp hf
      have clear : K.setup.Clear (K.outcome f (tables t f).1) :=
        witnesses K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.two K.key K.verifyOpening
          bs f ok wf small size (tables t f).1 (tables t f).2 (fun _ => opens) outside
      exact Or.inr (Or.inr ⟨f, hf, CompressedFileHistory.one_false_history K.h8 K.seed K.blocks K.spans
        K.setup c fits covered (K.outcome f (tables t f).1) clear one absent⟩)
    · exact Or.inr (Or.inl ⟨f, hf, outside⟩)
  · exact Or.inl ⟨f, hf, opens⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedOneStepLoss
