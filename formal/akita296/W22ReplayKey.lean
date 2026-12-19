import W22ReplayLayout
import Fresh24Registry
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement
import NightstreamFPrime.Spec.Compression.Akita.Replay.PlanBits
import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalSetup
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunProof

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita.Replay

namespace Registered

private def work (site : Site) (rule : Rule) : Run :=
  let (loss, setBits) := match rule with
    | .field loss => (loss, 0)
    | .fold coordinates bits => (coordinates, bits)
  ⟨site.text, loss, rule.bits, rule.bits + 7, 1, setBits⟩

private def runs : List Op → List Rule → List Run
  | [], _ => []
  | .work site _ _ :: ops, rule :: rules => work site rule :: runs ops rules
  | .foldNonce level _ :: ops, rules =>
    ⟨(Site.foldResponse level).text, 0, 0, responseNonceBits, 1, 0⟩ :: runs ops rules
  | .squeeze level group g :: ops, rules =>
    ⟨(Site.foldChallengeGroup level group).text, 0, 0, 0, g.coordinates + 1, 0⟩ :: runs ops rules
  | _ :: ops, rules => runs ops rules

def layout := layout22 24576 8

def plan : Array Run := (runs (skeleton layout) (planRules layout)).toArray

def profile := Profile.ofShape (root.shape 0) (root.fold 0)

def group : RootGroup :=
  ⟨profile.vars, profile.bytes, payloadCoefficients (root.shape 0)⟩

/-- Akita d50f700, transcript_instance_descriptor for key30 fresh W22 in Lagrange basis,
with no setup batch. -/
def descriptor : ByteArray :=
  [6, 0, 0, 0, 14267403619509731327, 1, 2, 3, 64, 0, 1, 4, 6624163239626071197,
   15386823074223946918, 13142035544352214862, 9649957715261207784, 0, 12116032057831855413,
   10570984898040121528, 11176666059199116697, 10298521901010868622, 6586174040808129252,
   7890381357605961077, 17187508865578491090, 13252369177372168610, 18286362290583143205,
   16794517771606375580, 9993979552153226555, 3117257623967404625, 1, 1, 22, 1, 1, 0,
   11242088086409534640, 11233823714583292848, 10548096875891219120, 16586679594119936574].foldl
    (fun bytes n => bytes ++ le64 n) ByteArray.empty

def publicInput (session : ByteArray) (claim : Statement) : Public where
  layout := layout
  plan := plan
  session := session
  descriptor := descriptor
  groups := #[claim]
  root := #[group]
  slot := .empty
  setupRows := #[]
  seed := Setup.sampleSeed

theorem shape : profile =
    ⟨22, 4096, 32, 128, 8, 8, 8, ⟨1, 1024, 1, 256, 53477172⟩, 3, 22,
      ⟨2, 128, 1, 2816, 7⟩⟩ ∧
    group.vars = 22 ∧ group.header.size = 215 ∧ group.rows = 32 ∧
    descriptor.size = 312 ∧ layout.terminal.zMax = 24576 ∧ layout.terminal.rice = 8 ∧
    layout.terminal.zCoords = 16384 ∧ layout.terminal.limit = 2417093711 := by
  decide +kernel

theorem shaped (session : ByteArray) (claim : Statement) :
    (publicInput session claim).shaped = true ↔ claim.Shaped group := by
  rw [shaped_groups]
  refine ⟨fun h => h.2 0 (by change 0 < 1; decide) (by change 0 < 1; decide), fun h => ⟨rfl, ?_⟩⟩
  intro i inside _
  change i < 1 at inside
  obtain rfl : i = 0 := by omega
  exact h

theorem setupCounts :
    layout.folds.map Fold.setupCount = [360448, 393216, 327680, 458752, 262144, 131072] ∧
    layout.terminal.setupCount = 131072 ∧
    ∀ level : Fin 6, (fold22 level).stage3.isNone = true ∧ (fold22 level).setup.isNone = true := by
  decide +kernel

def ops : Array Op :=
  match script layout plan with
  | .ok result => result
  | .error _ => #[]

theorem scripted : script layout plan = .ok ops := by
  have valid : (script layout plan).isOk = true := by decide +kernel
  unfold ops
  cases h : script layout plan with
  | ok => rfl
  | error => rw [h] at valid; cases valid

theorem opCounts : ops.size = 1398 ∧ (ops.toList.flatMap Op.bits).length = 436 ∧
    plan.size = 450 ∧ (List.range 6).map (fusedIndex layout) = [163, 314, 459, 724, 1029, 1332] := by
  have erased := congrArg List.length (script_erase scripted)
  rw [List.length_map, Array.length_toList] at erased
  rw [erased, script_bits scripted]
  decide +kernel

end Registered

end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.Registered.shape
#audit_axioms ProtogaLattice.Akita.W22.Registered.shaped
#audit_axioms ProtogaLattice.Akita.W22.Registered.setupCounts
#audit_axioms ProtogaLattice.Akita.W22.Registered.scripted
#audit_axioms ProtogaLattice.Akita.W22.Registered.opCounts
