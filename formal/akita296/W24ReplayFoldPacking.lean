import W24ReplayFoldTensor

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 350000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

local notation "state" => foldState pub proof messages
local notation "setup" => foldSetup pub
local notation "tailState" => tensorState pub proof messages

def rootStatementIn (E : Type) [Field E] [Algebra Zq E] [Degree2 E] : root.Statement E :=
  batchStatementFor root (setup 0) (claimPointIn (state 0) 0) (dataIn pub (state 0) 0)
    (fun k => .root (groupOrder 1 k).val) (rowsIn (state 0) 0 (fold24 0)) (claimsIn (state 0) 0 (fold24 0))

def firstStatementIn (E : Type) [Field E] [Algebra Zq E] [Degree2 E] : offload.Statement E :=
  batchStatementFor offload (setup 1) (claimPointIn (state 1) 1) (dataIn pub (state 1) 1)
    (batchSource (groupOrder 2) (rowLevel schedule 1) false)
    (rowsIn (state 1) 1 (fold24 1)) (claimsIn (state 1) 1 (fold24 1))

def secondStatementIn (E : Type) [Field E] [Algebra Zq E] [Degree2 E] : Statement packing.opening E :=
  packStatementFor packing.opening (setup 2) (claimPointIn (state 2) 2 0)
    (dataIn pub (state 2) 2) .witness (rowsIn (state 2) 2 (fold24 2)) (claimsIn (state 2) 2 (fold24 2))

def rootMoves (E : Type) [Field E] [Algebra Zq E] [Degree2 E] :=
  offloadPathIn E pub (state 0) 0 (fold24 0) (setup 0) 24 4

def foldMoves (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (level : Fin 6) :=
  let F := fold24 level
  foldPathIn E pub (state level) level F (setup level) F.vars F.batch

def joinedMoves (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (stage : Option TraceStage) :=
  let ℓ := previousLevel stage
  foldMoves pub proof messages E ℓ ++ tensorMoves E (tailState stage) ℓ ((fold24 ℓ).vars - 1)

def prefixResult (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (r : Replayer) : List E × E :=
  let o := (stage3In r 0 rootPlan).getD ([], Ext.zero)
  (o.1.map Ext.into, o.2.into)

variable {pub proof messages} {full : Array Fq} {z : Array ℤ}

theorem firstRun (cp : Checkpoints E pub proof messages full z)
    (st : firstStatementIn pub proof messages E =
      (claim₁ s d (p.wire 150)).statement (keys₁ s) (Batch.OpenKey.ofSetup s offload)) :
    ((tier₁ s read d).check (p.wire 150)
      (fun b => batchChallenge offload (state 1) 1 b.1 b.2) (fun _ => 0)).Runs
      (foldMoves pub proof messages E 1) (some (foldResult E (state 1) 1)) := by
  have run := cp.first (fun _ => 0)
  unfold firstPassed at run
  dsimp only at run
  unfold firstStatementIn at st
  rw [st] at run
  exact run

theorem secondRun {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z)
    (st : secondStatementIn pub proof messages E =
      (claim₂ d (p.wire 223)).statement (Key.ofSetup s packing.shape) (OpeningKey.ofSetup s packing.opening)) :
    ((tier₂ s read d).check (p.wire 223) (packingChallenge (state 2)) (fun _ => 0)).Runs
      (joinedMoves pub proof messages E (some .third)) (some (tensorResult E (tailState (some .third)) 2)) := by
  have run := cp.second (fun _ => 0)
  unfold secondPassed at run
  dsimp only at run
  unfold secondStatementIn at st
  rw [st] at run
  exact tensor_of_checkpoints layout scripted cp (some .third) run

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.firstRun
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.secondRun

private theorem transport {A : Type} {B : Type 1} (C : A → Type) (f : ∀ a, C a → B)
    {a b : A} (eq : a = b) (x : C b) :
    f a (Eq.mpr (congrArg C eq) x) = f b x := by cases eq; rfl

private def rootCheck (st : root.Statement E) (c : root.Challenge) :=
    offloadCheck (Batch.liftedReduction (B := root) (fun _ => basis20 E)
      (st.over fun i : Fin (2^20) => flat s i) c 24 (by decide) 8 22 (by decide) 4 (by decide))
      8 (root.gaps 22).support root.compressed (fun _ => 0) 20 (flat s)
      (Batch.codeScan (B := root) (fun _ => basis20 E) st c 24 (by decide) 8 22 (by decide) 4
        (by decide) 20 (flat s) 7 (by decide) (by decide))

/-- Akita (35) and Batch.codeScan. Matrix reads in the offloaded root
come from the shared setup. Only the chain maps use the local prefix. -/
theorem rootCheck_over (st : root.Statement E) (c : root.Challenge) :
    rootCheck s st c = rootCheck s (st.over s) c := rfl

private theorem rootGame (st : root.Statement E) (h : st.over s = st)
    (c : root.Challenge) :
    offloadCheck (Batch.liftedReduction (B := root) (fun _ => basis20 E) st c 24 (by decide) 8 22
      (by decide) 4 (by decide)) 8 (root.gaps 22).support root.compressed (fun _ => 0) 20
      (flat s) (scanFor s st h c) =
    rootCheck s st c := by
  let red := fun a : root.Statement E => Batch.liftedReduction (B := root) (fun _ => basis20 E)
    a c 24 (by decide) 8 22 (by decide) 4 (by decide)
  have eq : (fun i : Fin (2^20) => flat s i) = s := funext fun i => dite_eq_left i.isLt
  have same : st = st.over (fun i : Fin (2^20) => flat s i) := by rw [eq, h]
  have gameEq := transport (fun a => SetupScan (red a) 20 (flat s))
    (fun a => offloadCheck (red a) 8 (root.gaps 22).support root.compressed (fun _ => 0) 20 (flat s))
    same (Batch.codeScan (B := root) (fun _ => basis20 E) st c 24 (by decide) 8 22 (by decide) 4
      (by decide) 20 (flat s) 7 (by decide) (by decide))

  unfold scanFor
  exact gameEq

theorem rootRun (cp : Checkpoints E pub proof messages full z)
    (st : (rootStatementIn pub proof messages E).over s =
      (claim₀ d payload (p.wire 75)).statement (keys s) (Batch.OpenKey.ofSetup s root)) :
    ((tier₀ s read d payload).check (p.wire 75)
      (fun b => batchChallenge root (state 0) 0 b.1 b.2) (fun _ => 0)).Runs
      (rootMoves pub proof messages E) (some (foldResult E (state 0) 0, prefixResult E (state 0))) := by
  obtain ⟨o, found, run⟩ := cp.root (fun _ => 0) (flat s)
  let c := batchChallenge root (state 0) 0
  have sound := (rootCheck_over s (rootStatementIn pub proof messages E) c).trans
    (congrArg (fun t => rootCheck s t c) st)
  have result : prefixResult E (state 0) = (o.1.map Ext.into, o.2.into) := by
    unfold prefixResult
    rw [found]
    rfl
  have eq := rootGame s ((claim₀ d payload (p.wire 75)).statement (keys s)
    (Batch.OpenKey.ofSetup s root)) rfl (batchChallenge root (state 0) 0)
  have ran := (congrArg (fun game : Game (Option ((List E × E) × (List E × E))) =>
    game.Runs (rootMoves pub proof messages E)
      (some (foldResult E (state 0) 0, (o.1.map Ext.into, o.2.into)))) (eq.trans sound.symm)).mpr run
  dsimp only [tier₀, offBatch, scan]
  rw [result]
  exact ran

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootCheck_over
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootRun

end
end ProtogaLattice.Akita.Fresh24.W24Link
