import tests.Whiteout.ProverLayout

/-! # Causality and correctness of the masked issuance schedule -/

namespace Whiteout.Canonical
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

structure Session where
  cut : UInt32
  key : ByteArray
  rows : List (List CompressedPrefix.Field)
  commitment : ByteArray
  padCommitment : ByteArray

def Session.read (s : Session) := Transcript.fromSlots s.cut s.key s.rows s.commitment s.padCommitment

def Session.possible (s : Session) (wire : Slots E) (i : Fin 359) (t : Trace) : Prop :=
  ∃ w, Transcript.Agree wire w i.val ∧ s.read w = some t

variable {B : Fin 2 → DirectBatch E 3 5} {data : PublicData}

open scoped Classical in
private def nextValue (shape : Shape B) (d : PublicData) (W : ℕ → E)
    (i : Fin 359) (P : Trace → Prop) : E :=
  if h : ∃ t, P t then messages shape d W h.choose i else 0

def schedule (s : Session) (shape : Shape B) (d : PublicData) (W : ℕ → E) (w : Slots E) :
    Slots E := fun i => nextValue shape d W i (s.possible w i)

theorem schedule_causal (s : Session) (shape : Shape B) (d : PublicData) (W : ℕ → E) :
    Privacy.Causal (schedule s shape d W) := by
  intro a b i h
  have same : s.possible a i = s.possible b i := by
    funext t
    apply propext
    constructor
    · rintro ⟨w, p, r⟩
      exact ⟨w, fun j hj => (h j hj).symm.trans (p j hj), r⟩
    · rintro ⟨w, p, r⟩
      exact ⟨w, fun j hj => (h j hj).trans (p j hj), r⟩
  rw [schedule, schedule, same]

theorem schedule_exact {s : Session} (shape : Shape B) (d : PublicData) (W : ℕ → E)
    {w : Slots E} {t : Trace} (read : s.read w = some t) :
    schedule s shape d W w = messages shape d W t := by
  funext i
  have someTrace : ∃ p, s.possible w i p := ⟨t,w,fun _ _ => rfl,read⟩
  rw [schedule, nextValue, dite_eq_left someTrace]
  obtain ⟨u, earlier, compatible⟩ := someTrace.choose_spec
  exact online shape d W (Transcript.fromSlots_causal compatible read) i
    (fun j hj => (earlier j hj).symm)

def issue (s : Session) (shape : Shape B) (d : PublicData) (W : ℕ → E) (pads : Slots E) :
    Option (Slots E × Trace) :=
  let w := Privacy.masked (schedule_causal s shape d W) pads
  (s.read w).map (w, ·)

theorem issue_iff (s : Session) (shape : Shape B) (d : PublicData) (W : ℕ → E)
    (pads w : Slots E) (t : Trace) :
    issue s shape d W pads = some (w,t) ↔ s.read w = some t ∧
      send (inputs d t) (prover shape d.matrices W (inputs d t)) pads = w := by
  let m := Privacy.masked (schedule_causal s shape d W) pads
  change (s.read m).map (m, ·) = some (w,t) ↔ _
  constructor
  · intro ok
    obtain ⟨u, hu, eq⟩ := Option.map_eq_some_iff.mp ok
    obtain ⟨eqw, eqt⟩ := Prod.mk.inj eq
    subst u
    rw [eqw] at hu
    have fix := (Privacy.masked_iff (schedule_causal s shape d W) pads w).mp eqw
    rw [schedule_exact shape d W hu] at fix
    exact ⟨hu, fix.symm⟩
  · rintro ⟨read, sent⟩
    have eqw : m = w := by
      apply (Privacy.masked_iff (schedule_causal s shape d W) pads w).mpr
      rw [schedule_exact shape d W read]
      exact sent.symm
    rw [eqw, read]
    rfl

theorem issued_satisfied (s : Session) (shape : Shape B) (valid : data.Matches B)
    (W : ℕ → E) (deg : ∀ g, (B g).Degree) (eight : ∀ g, (B g).d = 8)
    (ok : Cleared B data.matrices W 22) (pads w : Slots E) (t : Trace)
    (issued : issue s shape data W pads = some (w,t)) :
    s.read w = some t ∧ Satisfied (inputs data t) W pads w := by
  obtain ⟨read, sent⟩ := (issue_iff ..).mp issued
  exact ⟨read, sent ▸ complete _ _ _ pads (honest shape valid W deg eight ok t)⟩

theorem issue_uniform (s : Session) (shape : Shape B) (d : PublicData) (W : ℕ → E)
    (test : Option (Slots E × Trace) → ℝ) :
    Privacy.average (fun pads => test (issue s shape d W pads)) =
      Privacy.average (fun w => test ((s.read w).map (w, ·))) :=
  Privacy.masked_uniform (schedule_causal s shape d W) (fun w => test ((s.read w).map (w, ·)))

end
end Whiteout.Canonical
