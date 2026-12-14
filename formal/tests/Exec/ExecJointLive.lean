import tests.Exec.ExecJointRegistration
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint
import ProtogaLattice.Implementation.Compression.Files.DirectReplay

/-! # One registered compression format per vector of joint step counts

DR-038. A submission can select the statement on the same tape as the file.
The opening checkpoint must cover the actual accepted direct registration.
The other registrations use reverse extraction on their restricted submissions.
-/

namespace ProtogaLattice.Tests.ExecJointLive

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression.Game ProtogaLattice.Math Lane Lane.JointHistory
  Lane.CompressedArgument Lane.CompressedVerifiedFile DirectFresh.Joint

attribute [local instance] Circuit.fact_nonSquare_v1 CheckpointOpening.finite
local notation "E2" => Fq2 Params.v1Modulus 2

def kind {k : ℕ} (counts : Fin k → ℕ) : UInt8 :=
  if ∀ i, counts i = 1 then 17 else 15

theorem kind_iff {k : ℕ} (counts : Fin k → ℕ) (tag : UInt8) :
    kind counts = tag ↔
      (tag = 17 ∧ ∀ i, counts i = 1) ∨ (tag = 15 ∧ ∃ i, counts i ≠ 1) := by
  unfold kind
  split <;> simp_all [eq_comm, not_forall]

abbrev Method := Fin 8 → UInt32

structure LiveSchedule where
  profiles : List (UInt32 × UInt8)
  automatic : Option ((Fin 11 → UInt8) × UInt16 × UInt8)
  counts : List ℕ
  methods : List Method

def LiveSchedule.header (s : LiveSchedule) : List UInt8 :=
  [80, 71, 76, kind s.counts.get, 1]

def admits (registered supplied : LiveSchedule) (file : List UInt8) : Bool :=
  decide (supplied.automatic = registered.automatic) &&
  decide (supplied.profiles = registered.profiles) &&
  decide (supplied.counts = registered.counts) &&
  decide (supplied.methods = registered.methods) &&
  file.take 5 == registered.header

/-- After decoding, the field checks accept exactly the registered schedule
and the v1 file prefix selected by its step counts. -/
def V1LiveRegistration : Prop :=
  ∀ (r s : LiveSchedule) (file : List UInt8), admits r s file = true ↔
    s = r ∧ ((file.take 5 = [80, 71, 76, 17, 1] ∧ ∀ i, r.counts.get i = 1) ∨
      (file.take 5 = [80, 71, 76, 15, 1] ∧ ∃ i, r.counts.get i ≠ 1))

theorem v1LiveRegistration : V1LiveRegistration := by
  intro r s file
  have fields : admits r s file = true ↔ s = r ∧ file.take 5 = r.header := by
    cases r
    cases s
    simp only [admits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, LiveSchedule.mk.injEq]
    tauto
  rw [fields]
  by_cases single : ∀ i, r.counts.get i = 1
  · have tag := (kind_iff r.counts.get 17).mpr (.inl ⟨rfl, single⟩)
    have noLonger : ¬ ∃ i, r.counts.get i ≠ 1 := fun ⟨i, h⟩ => h (single i)
    rw [LiveSchedule.header, tag]
    tauto
  · have longer := not_forall.mp single
    have tag := (kind_iff r.counts.get 15).mpr (.inr ⟨rfl, longer⟩)
    rw [LiveSchedule.header, tag]
    tauto

/-- Starstream's interleaving preload, in address order (memory.rs, preload_tables). -/
def methodROM (ms : List Method) : List UInt32 :=
  ms.flatMap List.ofFn

private theorem methodWord (ms : List Method) (i : Fin ms.length) (j : Fin 8) :
    (methodROM ms)[8 * i.val + j.val]? = some (ms.get i j) := by
  induction ms with
  | nil => exact Fin.elim0 i
  | cons m ms ih =>
    rcases i with ⟨_ | i, hi⟩
    · change (List.ofFn m ++ methodROM ms)[8 * 0 + j.val]? = some (m j)
      rw [Nat.mul_zero, Nat.zero_add, List.getElem?_append_left (by simp),
        List.getElem?_eq_getElem (by simp), List.getElem_ofFn]
    · have h : i < ms.length := by simpa using hi
      change (List.ofFn m ++ methodROM ms)[8 * (i + 1) + j.val]? = some (ms.get ⟨i,h⟩ j)
      rw [List.getElem?_append_right (by simp; omega), List.length_ofFn,
        show 8 * (i + 1) + j.val - 8 = 8 * i + j.val by omega]
      exact ih ⟨i,h⟩

/-- With a fixed ledger registration, every admitted dictionary gives exactly
eight ROM words per registered method, with each limb at the registered address. -/
def V1LiveMethodROM : Prop :=
  ∀ (r s : LiveSchedule) (file : List UInt8), admits r s file = true →
    (methodROM s.methods).length = 8 * r.methods.length ∧
    ∀ (i : Fin r.methods.length) (j : Fin 8),
      (methodROM s.methods)[8 * i.val + j.val]? = some (r.methods.get i j)

theorem v1LiveMethodROM : V1LiveMethodROM := by
  intro r s file accepted
  obtain ⟨rfl, _⟩ := (v1LiveRegistration r s file).mp accepted
  refine ⟨?_, methodWord _⟩
  generalize s.methods = ms
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    change (List.ofFn m ++ methodROM ms).length = _
    rw [List.length_append, List.length_ofFn, ih, List.length_cons]
    omega

structure Base (draws : ℕ) where
  reg : DirectFresh.Joint.Registered draws
  commitmentBytes : ℕ
  valid : Bytes → Bool
  opening : CompressedTranscript.Key → ℕ → Bytes → List E → E → Bytes → Bytes → Bool

variable {draws m k : ℕ} {e : Fin m → ℕ}

def Base.layout (r : Base draws) : DirectFile.Profile :=
  ⟨List.ofFn r.reg.split.n,r.reg.profile.wVars,r.commitmentBytes⟩

abbrev Base.File (r : Base draws) := DirectFile.File r.reg.k r.layout r.valid

def Base.Passing (r : Base draws) (f : r.File) (d : DirectFile.Replay) : Prop :=
  r.reg.batch.seed = ScheduledFile.pinnedSeed ∧
  (∀ i (j : Fin 4), (r.reg.header i).state (Fin.castAdd 4 j) = f.input i j) ∧
  (∃ out : DirectFresh.BatchResults r.reg.batches,
    d.fresh = List.ofFn (fun g => DirectFile.Batch.mk (List.ofFn (out g).1)
      (out g).2.1 (out g).2.2.1 (out g).2.2.2.1 (out g).2.2.2.2) ∧
    (∀ g, (out g).2.2.2.2 = DirectFresh.terminal (r.reg.batches g) (out g) f.named) ∧
    d.mainValue = f.witnessValue * ProtogaLattice.Compression.Lib.mle d.rho
      (DirectFresh.combinedG
        (DirectFresh.scalarWeights r.reg.batches r.reg.split.group r.reg.weights out)
        d.omega d.mu)) ∧
  r.opening r.reg.batch.key r.layout.witnessVars f.witnessCommitment.val.2.val d.rho
    f.witnessValue f.opening.2.val d.session = true

open Classical in
noncomputable def Base.terminal (r : Base draws) (f : r.File) (d : DirectFile.Replay) : Bool :=
  decide (r.Passing f d)

noncomputable def Base.accepts (r : Base draws) (bs : Bytes) : Prop :=
  let b := r.reg.batch
  bs[3]? = some (kind b.counts) ∧
    (DirectFile.verify r.layout r.valid
      b.registry.statements b.key (fun i => (r.reg.circuits.lane i).ppElems) r.terminal bs).isSome

theorem Base.tag {r : Base draws} {bs : Bytes} (ok : r.accepts bs) :
    bs[3]? = some 17 := by
  exact ok.1.trans (congrArg some ((kind_iff _ _).mpr (.inl ⟨rfl,r.reg.one⟩)))

theorem Base.checked {r : Base draws} {bs : Bytes} (ok : r.accepts bs) :
    ∃ (f : r.File) (d : DirectFile.Replay),
      bs = DirectFile.header ++ (DirectFile.codec r.reg.k r.layout r.valid).encode f ∧
      DirectFile.replay r.reg.batch.key (fun i => (r.reg.circuits.lane i).ppElems)
        r.reg.batch.registry.statements f = some d ∧ r.Passing f d := by
  classical
  obtain ⟨⟨f,d⟩, pass⟩ := Option.isSome_iff_exists.mp ok.2
  obtain ⟨decoded, replay, terminal⟩ := DirectFile.verified _ _ _ _ _ _ _ _ _ pass
  exact ⟨f,d,((DirectFile.canonical _ _ _ _ _).mp decoded).1,replay,of_decide_eq_true terminal⟩

abbrev Selection (draws m : ℕ) := Option (Base draws ⊕ Fin m)

def multi : Selection draws m → Option (Fin m)
  | some (.inr j) => some j
  | _ => none

def acceptedFalseClaim (b : ∀ j, Batch (e j) k) (bs : Bytes) : Selection draws m → Prop
  | some (.inl r) => r.accepts bs ∧ r.reg.FalseClaim
  | some (.inr j) =>
    kind (b j).counts = 15 ∧ bs[3]? = some 15 ∧ (verify (b j).registry bs).isSome ∧
      ∃ i, ¬ ∃ trace, ((b j).jobs i).statement.Executes trace
  | none => False

/-- DR-038. For proof-selected registrations, a false execution accepted by the
unique count-selected encoding costs at most the base checkpoint bound plus
the sum of the folded bounds. The checkpoint must return the same direct
registration for every accepted base file. Each folded restriction requires
the geometry and layout bounds, A1, closure and admission. -/
def V1JointLiveSound : Prop :=
  ∀ (draws queries m k : ℕ) (e : Fin m → ℕ) (b : ∀ j, Batch (e j) k)
    (Certificate Break : Type)
    (c : CheckpointOpening (DirectFresh.Joint.game draws) queries Certificate Break)
    [Nonempty c.Tape] (choose : c.Tape → Selection draws m) (submit : c.Tape → Bytes)
    (tables : ∀ j, c.Tape → File (b j).registry.statements → Table × Table),
    let selected := fun j t => if multi (choose t) = some j then submit t else []
    ∀ (A : ∀ j i, (b j).frame.Assumptions (selected j) (tables j) i),
    (∀ j, (b j).Fits) →
    (∀ t r, choose t = some (.inl r) → r.accepts (submit t) →
      ∃ W, c.actual t = some (some (r.reg,W))) →
    ∃ chains : ∀ j i, (b j).frame.Extractor (selected j) (tables j) i,
      (∀ j i, (chains j i).Efficient (A j i).efficient) ∧
      chance (fun t => acceptedFalseClaim b (submit t) (choose t)) ≤
        (queries * (draws / (Fintype.card E2 : ℝ)) + (chance c.Miss + chance c.Collision) +
          chance (fun t => DirectFresh.Joint.Collision (c.actual t))) +
        ∑ j, ((b j).frame.risk (selected j) (tables j)
          (fun f W V => ¬ (b j).registry.OpeningsAgree f W V) +
          (b j).frame.risk (selected j) (tables j)
            (fun f W V => ¬ (b j).registry.ReplayOutside f W V) +
          ∑ i, (((((b j).jobs i).steps - 1 : ℕ) : ℝ) * (A j i).ε +
            chance ((b j).frame.Evidence (selected j) (tables j) i (chains j i))))

theorem v1JointLiveSound : V1JointLiveSound := by
  intro draws queries m k e b Certificate Break c nonempty choose submit tables selected A fits linked
  obtain ⟨chains, efficient, folded⟩ := ExecJointRegistration.v1JointSelectedSound
    m k e b c.Tape (fun t => multi (choose t)) submit tables A fits
  refine ⟨chains, efficient, ?_⟩
  refine le_trans (Chain.chance_union _ _ _ ?_)
    (add_le_add (DirectFresh.Joint.checkpoint c) folded)
  intro t bad
  cases h : choose t with
  | none => rw [h] at bad; exact bad.elim
  | some x =>
    rw [h] at bad
    cases x with
    | inl r =>
      obtain ⟨W, same⟩ := linked t r h bad.1
      left
      rw [same]
      exact bad.2
    | inr j => exact Or.inr ⟨j, rfl, bad.2.2⟩

end ProtogaLattice.Tests.ExecJointLive

#audit_axioms ProtogaLattice.Tests.ExecJointLive.methodWord private_in tests.Exec.ExecJointLive
#audit_axioms ProtogaLattice.Tests.ExecJointLive.v1LiveMethodROM
#audit_axioms ProtogaLattice.Tests.ExecJointLive.v1LiveRegistration
#audit_axioms ProtogaLattice.Tests.ExecJointLive.kind_iff
#audit_axioms ProtogaLattice.Tests.ExecJointLive.Base.tag
#audit_axioms ProtogaLattice.Tests.ExecJointLive.Base.checked
#audit_axioms ProtogaLattice.Tests.ExecJointLive.v1JointLiveSound
