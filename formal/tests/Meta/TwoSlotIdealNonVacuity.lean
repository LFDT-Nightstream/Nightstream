import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealAbstract
import tests.Meta.AxiomAudit

/-!
# Non-vacuity of the ideal scheme of variant R at the abstract level

`IdealScheme.extraction_valid` (`Proofs.IVC.Scheme.TwoSlotIdealAbstract`) says that the
extraction of an accepted claim is valid when every satisfying witness of a step circuit reads
as `IdealScheme.Binds` says. It says nothing if `Binds` cannot hold along a run, or if no final
proof has the openings `IdealFinal.Opens`. The conventions are those of `tests.Meta.NonVacuity`:
a `…NonVacuous` target states the hypotheses on a fixed instance, and an `example` after it
feeds them to the theorem.

The instance is a toy with no circuit and no permutation. A digest of a list is the list. The
state hash of `(vk, i, z_0, z_i, U_i)` is `(i, z_0, z_i)`, which is not injective, and the
extraction does not need it to be. The fold proof is the next running instance. An accumulator
of a kind is the list of the public inputs it holds, its witness is the list of their step
witnesses, and a certificate appends its public inputs to its old accumulator. A certificate
also has a root, which no digest reads. A step witness is the augmented function's input and
output with the statement it exports, and it satisfies a circuit of a kind when `Binds` holds
of it. It holds no certificate. A step's own witness is a bit: `true` runs the application,
which adds one to the state, and `false` is a rest, which leaves the state. `kindValid` takes
`true` alone at a light step and `false` alone at a refresh step, so it is neither always true
nor always false, and the refresh step of the run is a rest.

* `toyTypes`, `toyScheme`, `toyShape`, `toy`: the toy scheme.
* `toyRel`, `toyExt`: a witness opens an accumulator when its step witnesses satisfy `Binds` on
  the accumulator's public inputs in order, and a certificate's extractor splits the witness.
* `toyWit₁`, `toyWit₂`, `toyWit₃`, `toyClaim`: a run of three steps from `0` to `2`, two of
  the application and one rest. Step 1 is
  the base step with the light circuit. Step 2 is a light step that appends the first fresh
  instance's public input to the light pending digest. Step 3 is a refresh step that exports the
  statement of a certificate over the two pending light public inputs, clears the light pending
  digest and writes the light accumulator digest. The final proof supplies that certificate, a
  tail certificate of the refresh kind over the last fresh instance's public input, and one
  accumulator a kind.
* `toyTwin`, `toyClaimTwin`: a second certificate with the statement of the first and another
  root, and the claim whose final proof supplies it in place of the first.
* `IdealExtractionNonVacuous`, `idealExtractionNonVacuous`: **the hypotheses of
  `IdealScheme.extraction_valid` hold together on `toyClaim`**, with `Binds` at a light step
  and a refresh step past the base, and the extraction is the three witnesses, whichever of the
  two certificates with one statement the final proof supplies. **`kindValid` decides**: the
  run's witnesses are a run on the schedule and the same with the application's bit at the
  refresh step is not, and no witness of the refresh circuit that reads as an application
  step has `Binds`.

Not covered: the calls of `IdealAccepts` on a permutation (`idealClaimCheckM`), which need a
compiled accumulation step with an accepted certificate and step circuits whose every
satisfying assignment has `Binds`. Those are the instance and completeness units of variant R.
-/

namespace ProtogaLattice.Tests.TwoSlotIdealNonVacuity

open ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot

/-- A toy public input: the state hash that a fresh instance carries. -/
abbrev ToyPub : Type := ℕ × ℕ × ℕ

/-- A toy certificate: the public inputs it accumulates, the accumulator it folds, and a root
that no digest reads. -/
structure ToyCert where
  inputs : List ToyPub
  old : List ToyPub
  root : ℕ
  deriving DecidableEq

/-- A toy exported statement: three lists, each its own digest. -/
abbrev ToyStmt : Type := ExportStmt (List ToyPub) (List ToyPub)

/-- A toy running instance: each kind's pending public inputs, accumulator if any and exported
statements, and the schedule. -/
structure ToyRunning where
  pend : Slots (List ToyPub)
  hacc : Slots (Option (List ToyPub))
  exp : Slots (List ToyStmt)
  schedule : Schedule
  deriving DecidableEq

/-- The toy types: states are numbers, a step's witness is a bit, a fresh instance is the hash
it carries, and a fold proof is the next running instance. -/
abbrev toyTypes : Types where
  Key := Unit
  Digest := ToyPub
  State := ℕ
  Witness := Bool
  Running := ToyRunning
  Fresh := ToyPub
  Proof := ToyRunning
  RunningWitness := Unit
  FreshWitness := Unit
  Break := Empty

instance : DecidableEq (HashInput toyTypes) := fun a b =>
  decidable_of_iff (a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      a.running = b.running)
    ⟨fun h => by
      obtain ⟨⟨⟩, _, _, _, _⟩ := a
      obtain ⟨⟨⟩, _, _, _, _⟩ := b
      simp only at h
      simp only [HashInput.mk.injEq, true_and]
      exact h,
    fun h => by subst h; exact ⟨rfl, rfl, rfl, rfl⟩⟩

/-- The toy scheme: a step adds one at the bit `true` and nothing at `false`, the state hash is
`(i, z_0, z_i)`, and the fold returns its proof. -/
def toyScheme : Scheme toyTypes where
  key := ()
  verify _ _ _ _ π := some π
  default := ⟨⟨[], []⟩, ⟨none, none⟩, ⟨[], []⟩, base⟩
  step z w := if w then z + 1 else z
  valid _ _ := True
  hash h := (h.iteration, h.z0, h.current)
  out u := u
  decEq := inferInstance

/-- A toy step witness: the augmented function's input and output and the statement the step
exports. -/
abbrev ToyWit : Type := Input toyTypes × Output toyTypes × ToyStmt

/-- The toy certificates: a digest of a list is the list, an accumulator is the list of the
public inputs it holds with their step witnesses, and a certificate's new accumulator is its
old one followed by its public inputs. -/
abbrev toyShape : IdealShape where
  Pub := ToyPub
  Wit := ToyWit
  PendDigest := List ToyPub
  AccDigest := List ToyPub
  ExpDigest := List ToyStmt
  Acc _ := List ToyPub
  Word _ := List ToyWit
  Cert _ := ToyCert
  inputs _ C := C.inputs
  old _ C := C.old
  new _ C := C.old ++ C.inputs

/-- The hash of a chain whose digest is the list itself. -/
def listHash {α : Type} : Option (List α × α) → List α
  | none => []
  | some (d, x) => d ++ [x]

/-- The toy ideal scheme. A light step takes the bit `true` and a refresh step the bit `false`. -/
def toy : IdealScheme toyTypes toyShape where
  scheme := toyScheme
  pendHash := listHash
  accHash _ a := a
  expHash _ := listHash
  pend U := U.pend.get
  hacc U := U.hacc.get
  exp U := U.exp.get
  previous U := U.schedule.previous
  cap := 1
  schedule U := U.schedule
  kindValid kind _ w := match kind with
    | .light => w = true
    | .refresh => w = false
  previous_schedule _ := rfl
  schedule_default := rfl
  pub u := u
  outOf x := x
  out_pub _ := rfl
  read _ _ w := (w.1, w.2.1)
  exported _ w := w.2.2

/-- A witness opens a toy accumulator: its step witnesses satisfy `Binds` of the kind on the
accumulator's public inputs, in order. -/
def toyRel (kind : CircuitKind) (a : List ToyPub) (W : List ToyWit) : Prop :=
  List.Forall₂ (toy.Binds kind) a W

/-- The extractor of a toy certificate: the step witnesses after those of the old accumulator,
and those of the old accumulator. -/
def toyExt (_ : CircuitKind) (C : ToyCert) (W : List ToyWit) : List ToyWit × List ToyWit :=
  (W.drop C.old.length, W.take C.old.length)

def toyPub₁ : ToyPub := (1, 0, 1)

def toyPub₂ : ToyPub := (2, 0, 2)

def toyPub₃ : ToyPub := (3, 0, 2)

/-- The running instance after the light step: the first public input is pending for the light
kind. -/
def toyRunning₂ : ToyRunning :=
  ⟨⟨[toyPub₁], []⟩, ⟨none, none⟩, ⟨[], []⟩, ⟨.light, ⟨1, 0⟩⟩⟩

/-- The certificate that the refresh step certifies: the two light public inputs on no
accumulator. -/
def toyCert : ToyCert :=
  ⟨[toyPub₁, toyPub₂], [], 0⟩

/-- A second certificate with the statement of `toyCert` and another root. -/
def toyTwin : ToyCert :=
  ⟨[toyPub₁, toyPub₂], [], 1⟩

/-- The statement of `toyCert`, which the refresh step exports. -/
def toyStmt : ToyStmt :=
  ⟨[toyPub₁, toyPub₂], [], [toyPub₁, toyPub₂]⟩

/-- The running instance after the refresh step: no light public input is pending, the light
kind has the accumulator of the certificate, whose statement is exported, and the last circuit
is the refresh one. -/
def toyRunning₃ : ToyRunning :=
  ⟨⟨[], []⟩, ⟨some [toyPub₁, toyPub₂], none⟩, ⟨[toyStmt], []⟩, ⟨.refresh, ⟨0, 0⟩⟩⟩

/-- The witness of the base step, of the light circuit. -/
def toyWit₁ : ToyWit :=
  (⟨(), 0, 0, 0, toyScheme.default, (0, 0, 0), true, toyScheme.default⟩,
    ⟨1, toyScheme.default, toyPub₁⟩, toyStmt)

/-- The witness of the light step, which folds the first fresh instance. -/
def toyWit₂ : ToyWit :=
  (⟨(), 1, 0, 1, toyScheme.default, toyPub₁, true, toyRunning₂⟩,
    ⟨2, toyRunning₂, toyPub₂⟩, toyStmt)

/-- The witness of the refresh step, which folds the second fresh instance, exports `toyStmt`
and rests: its bit is `false` and its state stays `2`. -/
def toyWit₃ : ToyWit :=
  (⟨(), 2, 0, 2, toyRunning₂, toyPub₂, false, toyRunning₃⟩,
    ⟨2, toyRunning₃, toyPub₃⟩, toyStmt)

/-- The tail certificate of the refresh kind: the last public input on no accumulator. -/
def toyTail : ToyCert :=
  ⟨[toyPub₃], [], 0⟩

/-- The certificate part of the final proof that supplies `C` as the light export: no pending
public input, the refresh tail certificate, and each kind's accumulator with its witness. -/
def toyFinalOf (C : ToyCert) : IdealFinal toyShape where
  exports kind := match kind with
    | .light => [C]
    | .refresh => []
  pending _ := []
  tail kind := match kind with
    | .light => none
    | .refresh => some toyTail
  last kind := match kind with
    | .light => some ([toyPub₁, toyPub₂], [toyWit₁, toyWit₂])
    | .refresh => some ([toyPub₃], [toyWit₃])

/-- The certificate part of the final proof of the run. -/
def toyFinal : IdealFinal toyShape :=
  toyFinalOf toyCert

/-- The claim that three steps from `0` reach `2`, with the final proof of the run. -/
def toyClaim : Claim toyTypes (Unit × IdealFinal toyShape) :=
  ⟨3, 0, 2, some ⟨toyRunning₃, toyPub₃, toyRunning₃, ((), toyFinal)⟩⟩

/-- The same claim with `toyTwin` supplied in place of `toyCert`. -/
def toyClaimTwin : Claim toyTypes (Unit × IdealFinal toyShape) :=
  ⟨3, 0, 2, some ⟨toyRunning₃, toyPub₃, toyRunning₃, ((), toyFinalOf toyTwin)⟩⟩

/-- **The hypotheses of `IdealScheme.extraction_valid` hold together on an accepted claim.** On
the toy scheme: the certificate's extractor `toyExt` turns a witness of a certificate's new
accumulator into satisfying witnesses of its public inputs and a witness of its old accumulator;
the verifier of Construction 2 accepts `toyClaim`; the final proof's digests open at the last
running and fresh instances; each decider's accumulator has a witness; `Binds` holds at the
light step and at the refresh step, both past the base; the final proof has one export and a
tail certificate; and the extraction is the three witnesses of the run. A second certificate
with another root has the statement of the exported one, the final proof that supplies it opens
the same digests, and the extraction from it is the same three witnesses: no digest has to hold
a certificate's root.

`kindValid` is not trivial here. The extracted witnesses `[true, true, false]` are a run on the
schedule from `0`, which ends at `2`, and `[true, true, true]` is not one: its third step is a
refresh step and takes no application step. A witness of the refresh circuit whose reading
runs the application has no `Binds`, and so has a witness of the light circuit whose reading
rests. -/
def IdealExtractionNonVacuous : Prop :=
  (∀ kind C W, toyRel kind (toyShape.new kind C) W →
    List.Forall₂ (toy.Binds kind) (toyShape.inputs kind C) (toyExt kind C W).1 ∧
      toyRel kind (toyShape.old kind C) (toyExt kind C W).2) ∧
    toy.scheme.Accepts (fun _ _ _ => True) toyClaim ∧
    toyFinal.Opens toy.toIdealState toyRunning₃ toyPub₃ ∧
    (∀ kind a W, toyFinal.last kind = some (a, W) → toyRel kind a W) ∧
    (toy.Binds .light toyPub₂ toyWit₂ ∧ 0 < toyWit₂.1.iteration) ∧
    (toy.Binds .refresh toyPub₃ toyWit₃ ∧ 0 < toyWit₃.1.iteration) ∧
    toyFinal.exports .light = [toyCert] ∧ toyFinal.tail .refresh = some toyTail ∧
    toy.extraction toyExt toyClaim = .history [true, true, false] ∧
    toyCert ≠ toyTwin ∧ toy.stmt .light toyCert = toy.stmt .light toyTwin ∧
    (toyFinalOf toyTwin).Opens toy.toIdealState toyRunning₃ toyPub₃ ∧
    toy.extraction toyExt toyClaimTwin = .history [true, true, false] ∧
    toy.ScheduledRun base 0 [true, true, false] ∧
    [true, true, false].foldl toy.scheme.step 0 = 2 ∧
    ¬ toy.ScheduledRun base 0 [true, true, true] ∧
    (∀ x w, (toy.read .refresh x w).1.witness = true → ¬ toy.Binds .refresh x w) ∧
    ∀ x w, (toy.read .light x w).1.witness = false → ¬ toy.Binds .light x w

theorem toyBinds₁ : toy.Binds .light toyPub₁ toyWit₁ :=
  ⟨⟨trivial, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩, rfl, fun h => absurd h (lt_irrefl 0), rfl,
    fun h => absurd h (lt_irrefl 0)⟩

theorem toyBinds₂ : toy.Binds .light toyPub₂ toyWit₂ :=
  ⟨⟨trivial, rfl, rfl, Or.inr ⟨Nat.one_pos, rfl, rfl⟩⟩, rfl, fun _ =>
    ⟨funext fun kind => by cases kind <;> rfl, rfl, rfl⟩, rfl, fun _ => rfl⟩

theorem toyBinds₃ : toy.Binds .refresh toyPub₃ toyWit₃ :=
  ⟨⟨trivial, rfl, rfl, Or.inr ⟨Nat.two_pos, rfl, rfl⟩⟩, rfl, fun _ =>
    ⟨rfl, funext fun kind => by cases kind <;> rfl, (fun _ h => by cases h),
      funext fun kind => by cases kind <;> rfl, funext fun kind => by cases kind <;> rfl⟩,
    rfl, fun _ => rfl⟩

theorem toyScheduled : toy.ScheduledRun base 0 [true, true, false] :=
  ⟨rfl, rfl, rfl, trivial⟩

theorem toyNotScheduled : ¬ toy.ScheduledRun base 0 [true, true, true] :=
  fun run => Bool.noConfusion run.2.2.1

theorem toyRefresh_rests (x : ToyPub) (w : ToyWit)
    (runs : (toy.read .refresh x w).1.witness = true) : ¬ toy.Binds .refresh x w :=
  fun binds => Bool.noConfusion (runs.symm.trans binds.2.2.2.1)

theorem toyLight_runs (x : ToyPub) (w : ToyWit)
    (rests : (toy.read .light x w).1.witness = false) : ¬ toy.Binds .light x w :=
  fun binds => Bool.noConfusion (binds.2.2.2.1.symm.trans rests)

theorem toyExt_sat (kind : CircuitKind) (C : ToyCert) (W : List ToyWit)
    (h : toyRel kind (toyShape.new kind C) W) :
    List.Forall₂ (toy.Binds kind) (toyShape.inputs kind C) (toyExt kind C W).1 ∧
      toyRel kind (toyShape.old kind C) (toyExt kind C W).2 := by
  have hdrop := List.forall₂_drop C.old.length h
  have htake := List.forall₂_take C.old.length h
  simp only [List.drop_left, List.take_left] at hdrop htake
  exact ⟨hdrop, htake⟩

theorem toyOpens (C : ToyCert) (hC : toy.stmt .light C = toyStmt) :
    (toyFinalOf C).Opens toy.toIdealState toyRunning₃ toyPub₃ where
  exports kind := by
    cases kind
    · show listHash (some (listHash none, toy.stmt .light C)) = [toyStmt]
      rw [hC]
      rfl
    · rfl
  pending kind := by cases kind <;> rfl
  tail kind C h := by
    cases kind
    · cases h
    · cases h
      exact ⟨fun x hx => hx, (fun _ hd => by cases hd), _, rfl⟩
  bare kind h := by
    cases kind
    · exact ⟨rfl, fun d hd => ⟨_, _, rfl, Option.some_injective _ hd⟩⟩
    · cases h

theorem toyLast (kind : CircuitKind) (a : List ToyPub) (W : List ToyWit)
    (h : toyFinal.last kind = some (a, W)) : toyRel kind a W := by
  cases kind
  · cases h
    exact .cons toyBinds₁ (.cons toyBinds₂ .nil)
  · cases h
    exact .cons toyBinds₃ .nil

theorem toyAccepts : toy.scheme.Accepts (fun _ _ _ => True) toyClaim :=
  ⟨Nat.succ_pos 2, rfl, _, rfl, trivial⟩

theorem idealExtractionNonVacuous : IdealExtractionNonVacuous :=
  ⟨toyExt_sat, toyAccepts, toyOpens toyCert rfl, toyLast, ⟨toyBinds₂, Nat.one_pos⟩,
    ⟨toyBinds₃, Nat.two_pos⟩, rfl, rfl, rfl, by decide, rfl, toyOpens toyTwin rfl, rfl,
    toyScheduled, rfl, toyNotScheduled, toyRefresh_rests, toyLight_runs⟩

example : (toy.extraction toyExt toyClaim).Valid toy.toIdealState
    (fun a b => a ≠ b ∧ toy.scheme.hash a = toy.scheme.hash b) toyClaim := by
  obtain ⟨hext, accepted, hopens, hlast, -⟩ := idealExtractionNonVacuous
  exact toy.extraction_valid (Sat := toy.Binds) (Rel := toyRel) (Good := fun _ _ => True)
    toyClaim _ (fun _ => True) (fun _ _ _ h => h) (fun kind C W _ h => hext kind C W h)
    (fun _ _ _ _ => trivial) (fun _ _ _ _ _ _ _ _ _ _ hne heq => ⟨hne, heq⟩) accepted
    fun p hp => by
      cases hp
      exact ⟨trivial, hopens, fun _ _ _ => trivial, hlast⟩

#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyBinds₁
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyBinds₂
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyBinds₃
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyScheduled
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyNotScheduled
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyRefresh_rests
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyLight_runs
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyExt_sat
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyOpens
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyLast
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.toyAccepts
#audit_axioms ProtogaLattice.Tests.TwoSlotIdealNonVacuity.idealExtractionNonVacuous

end ProtogaLattice.Tests.TwoSlotIdealNonVacuity
