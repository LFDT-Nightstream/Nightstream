import W24OracleVerifier

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.Fresh24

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

def layout := layout24 24576 8

def plan : Array Run := (runs (skeleton layout) (planRules layout)).toArray

def group : RootGroup :=
  let profile := NightstreamFPrime.Spec.Compression.Akita.Replay.Profile.ofShape (root.shape 0) (root.fold 0)
  ⟨profile.vars, profile.bytes, payloadCoefficients (root.shape 0)⟩

def descriptor : ByteArray :=
  [6, 0, 0, 0, 14267403619509731327, 1, 2, 3, 64, 0, 1, 4,
   6624163239626071197, 15386823074223946918, 13142035544352214862, 9649957715261207784,
   0, 3595486027737395806, 867835660359106105, 3660276347040593977, 285526197948819161,
   17223191605709646462, 2454839898581337905, 4925956861161094364, 11201530275248784518,
   6864302048072589156, 17040743786243620521, 11002091346933742838, 12185902887240415657,
   1, 1, 24, 1, 1, 0, 12975277458966870918, 6542343352867581128, 5531063502448115132,
   9387635915508202854].foldl (fun bytes n => bytes ++ le64 n) ByteArray.empty

end Registered

def registeredSchedule : Factored.Small.Ideal.Schedule where
  plan := Registered.plan
  descriptor := Registered.descriptor
  root := #[Registered.group]
  zMax := 24576
  rice := 8

namespace Registered

theorem shape :
    registeredSchedule.root = #[group] ∧ registeredSchedule.root.size = 1 ∧
    group.vars = 24 ∧ group.header.size = 215 ∧ group.rows = 32 ∧
    registeredSchedule.descriptor.size = 312 ∧ registeredSchedule.zMax = 24576 ∧
    registeredSchedule.rice = 8 := by
  refine ⟨rfl, rfl, ?_⟩
  decide +kernel

theorem planCounts : registeredSchedule.plan.size = 508 ∧
    (registeredSchedule.plan.toList.filter (·.bits != 0)).length = 493 ∧
    (registeredSchedule.plan.toList.filter fun r => r.bits == 0 && r.nonceBits == 12).length = 7 ∧
    (registeredSchedule.plan.toList.filter (·.nonceBits == 0)).length = 8 := by
  decide +kernel

def ops : Array Op :=
  match script layout registeredSchedule.plan with
  | .ok result => result
  | .error _ => #[]

theorem scripted : script layout registeredSchedule.plan = .ok ops := by
  have valid : (script layout registeredSchedule.plan).isOk = true := by decide +kernel
  unfold ops
  cases h : script layout registeredSchedule.plan with
  | ok => rfl
  | error => rw [h] at valid; cases valid

theorem workBits : ops.toList.flatMap Op.bits = tierWork.flatten :=
  grindingMatchesTierWork scripted

theorem opCounts : ops.size = 1578 ∧ (ops.toList.flatMap Op.bits).length = 493 := by
  have erased := congrArg List.length (script_erase scripted)
  rw [List.length_map, Array.length_toList] at erased
  rw [erased, workBits]
  decide +kernel

#audit_axioms ProtogaLattice.Akita.Fresh24.Registered.shape
#audit_axioms ProtogaLattice.Akita.Fresh24.Registered.planCounts
#audit_axioms ProtogaLattice.Akita.Fresh24.Registered.scripted
#audit_axioms ProtogaLattice.Akita.Fresh24.Registered.workBits
#audit_axioms ProtogaLattice.Akita.Fresh24.Registered.opCounts

end Registered

end ProtogaLattice.Akita.Fresh24
