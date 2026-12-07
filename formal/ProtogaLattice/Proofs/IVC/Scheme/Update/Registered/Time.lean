import ProtogaLattice.Implementation.IVC.Scheme.Update.Machine

/-!
# Recursive update time after fixing the v1 configuration

HyperNova Definition 11(iv). The complete request still carries its configuration. The
lookup machine is specialized to that configuration and indexed by the dynamic fields.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateTime

open Protocols.IVC CompilerModel UpdateCountSnapshot VerifierPrefixTable

abbrev Request (c : Configuration) := {r : UpdateArgs c.lane // (Update.Accepted ⟨c,r⟩)}

def accepted {c : Configuration} (r : Request c) : UpdateCount.AcceptedUpdate := ⟨⟨c,r.val⟩,r.property⟩

def fields {c : Configuration} (r : Request c) := UpdateInput.dynamic (accepted r).val

theorem determines_output {c : Configuration} (a b : Request c) (same : fields a = fields b) :
    (accepted a).val.nextBytes = (accepted b).val.nextBytes := by
  apply UpdateMachine.output_eq
  have suffix : UpdateCount.suffix (accepted a).val = UpdateCount.suffix (accepted b).val := by
    rw [← UpdateInput.span_tape,← UpdateInput.span_tape]
    exact congrArg (UpdateInput.Spans.tape c.spans) same
  unfold bytes
  rw [suffix]
  rfl

def bound (c : Configuration) := 7 + 65*(8+c.lane.ww) + 268466001

theorem fields_size {c : Configuration} (r : Request c) : (fields r).length ≤ bound c := by
  let u := (accepted r).val
  have digits : (bits [u.2.i]).length ≤ 7 := by
    have cap : u.2.i < 2^6 := r.property.2.1
    simpa [bits] using Nat.succ_le_succ
      ((Nat.length_toDigits_le_iff (by decide : 1 < 2) (by decide : 0 < 6)).mpr cap)
  have initial := CompilerCCS.field_bytes_bound u.2.z0
  have current := CompilerCCS.field_bytes_bound u.2.zi
  have advice := CompilerCCS.field_bytes_bound u.2.advice
  change _ ≤ 65*4 at initial current
  change _ ≤ 65*c.lane.ww at advice
  have prior := UpdateInput.Snapshot.prior_size u
  change (UpdateInput.dynamic u).length ≤ bound c
  simp only [UpdateInput.dynamic,bound,CompilerCCS.ShapeMatrix.bits_append,List.length_append]
  omega

noncomputable def table (c : Configuration) (p : Prefix (bound c)) : List UInt8 := by
  classical
  exact if h : ∃ r : Request c, fields r = p.val then (accepted h.choose).val.nextBytes else []

theorem lookup {c : Configuration} (r : Request c) :
    table c (takePrefix (bound c) (fields r)) = (accepted r).val.nextBytes := by
  have size := fields_size r
  have all : (takePrefix (bound c) (fields r)).val = fields r := List.take_of_length_le size
  have found : ∃ x : Request c, fields x = (takePrefix (bound c) (fields r)).val := ⟨r,all.symm⟩
  rw [table,dite_eq_left found]
  exact determines_output _ _ (found.choose_spec.trans all)

noncomputable def control (c : Configuration) :=
  controlSize UpdateInput.dynamicProgram.tm + controlSize (program (table c)).tm + 6

theorem time (c : Configuration) :
    ByteTime.Timed (control c) (fun r : Request c => 26*(accepted r).val.inputBytes.length + (fields r).length + 19)
      (fun r => (accepted r).val.inputBytes) (fun r => (accepted r).val.nextBytes) := by
  have read : ByteTime.Timed (controlSize UpdateInput.dynamicProgram.tm)
      (fun r : Request c => 26*(accepted r).val.inputBytes.length+16)
      (fun r => (accepted r).val.inputBytes) fields :=
    ⟨⟨UpdateInput.dynamicProgram⟩,le_rfl,fun r => UpdateInput.dynamic_time _ r.property⟩
  obtain ⟨m,cost,run⟩ := UpdateSnapshotMachine.prefix_program (table c)
  have finish : ByteTime.Timed (controlSize (program (table c)).tm)
      (fun r : Request c => (fields r).length+1) fields (fun r => (accepted r).val.nextBytes) := by
    refine ⟨m,cost,fun r => ?_⟩
    dsimp only
    rw [← lookup r]
    exact run (fields r)
  apply (read.thenRun finish).enlarge
  intro r
  omega

theorem affine (c : Configuration) :
    ByteTime.Timed (control c) (fun r : Request c => 27*(accepted r).val.inputBytes.length + 19)
      (fun r => (accepted r).val.inputBytes) (fun r => (accepted r).val.nextBytes) := by
  apply (time c).enlarge
  intro r
  let u := (accepted r).val
  have suffix : (UpdateCount.suffix u).length ≤ u.inputBytes.length := by
    rw [UpdateCount.input,UpdateCount.record]
    simp only [List.length_append]
    omega
  have inside : (fields r).length ≤ (UpdateCount.suffix u).length := by
    rw [← UpdateInput.span_tape,UpdateInput.Spans.tape]
    simp only [List.length_append]
    change (UpdateInput.dynamic u).length ≤ _
    omega
  change 26*u.inputBytes.length+(fields r).length+19 ≤ 27*u.inputBytes.length+19
  omega

theorem costs (c : Configuration) :
    ByteTime.Timed (control c) (fun r : Request c => 27*(accepted r).val.inputBytes.length + 19)
      (fun r => (accepted r).val.inputBytes) (fun r => (accepted r).val.nextBytes) ∧
    256^(bound c) ≤ controlSize (program (table c)).tm ∧ bound c ≤ 2189310258 := by
  refine ⟨affine c,labels_lower _,?_⟩
  have width := UpdateInput.Snapshot.advice_count c
  unfold bound
  omega

end ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateTime
