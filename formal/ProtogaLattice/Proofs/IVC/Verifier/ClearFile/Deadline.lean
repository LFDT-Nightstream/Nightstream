import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.DeadlinePlan

/-! # One transition clock shared across all restarts in a forward-query session -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
open Protocols.IVC Producer Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)

variable (M : Turing.TM2ComputableAux (Option Bool) Bool) {n : ℕ} (t : Fin n → Bool)

def session : List ℕ → List Bool → ℕ → ℕ → Raw
  | [], x, m, u =>
    .pure ((Clocked.finish M x (List.ofFn (reuse t m)) u).map Prod.fst |>.getD [])
  | b :: bs, x, m, u =>
    match Clocked.finish M x (List.ofFn (reuse t m)) u with
    | none => .pure []
    | some (out,k) =>
      match read out with
      | none => .pure out
      | some ask => .query ask fun y => session bs (x ++ word y) b (u-k)

theorem query_bound (bs : List ℕ) (x : List Bool) (m u : ℕ) :
    (session M t bs x m u).QueryBound bs.length := by
  induction bs generalizing x m u with
  | nil => exact .pure _ _
  | cons b bs ih =>
    rw [session,List.length_cons]
    split
    · exact .pure _ _
    · split
      · exact .pure _ _
      · exact .query fun _ => ih ..

def Device.tree (D : Device) (r : Fin D.width → Bool) (z : Seed) : Raw :=
  session D.machine r D.replies (seedBits (List.ofFn z)) D.width D.fuel

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (C : ExpectedTime p.time bits A)

theorem exact_session (tape : ∀ j, bits j ≤ p.tape.eval j) (q : ℕ) (x : List Bool) (u : ℕ)
    (room : C.steps x (reuse t _) + later p q x.length ≤ u) :
    session C.machine t (widths bits q x.length) x (bits x.length) u = play A t q x := by
  induction q generalizing x u with
  | zero =>
    obtain ⟨k,_,halt⟩ := Clocked.finish_timely C x (reuse t _) (show _ ≤ u from room)
    rw [widths,session,halt,Producer.play]
    rfl
  | succ q ih =>
    obtain ⟨k,le,halt⟩ := Clocked.finish_timely C x (reuse t _) ((Nat.le_add_right ..).trans room)
    rw [widths,session,halt,Producer.play]
    dsimp only
    cases h : Producer.read (A x (reuse t (bits x.length)))
    · rfl
    · rename_i ask
      apply congrArg (RoK.OracleComp.query ask)
      funext y
      let v := x ++ word y
      have len : v.length = x.length + 1024 := by simp [v,word_length]
      have bound := (Finset.single_le_sum (f := C.steps v) (fun _ _ => Nat.zero_le _)
        (Finset.mem_univ (reuse t (bits v.length)))).trans (C.expected v)
      have hard := bound.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) (tape v.length)))
      rw [← len]
      refine ih v (u-k) ?_
      simp only [later,←len] at room
      omega

def initialSteps (z : Seed) (r : Tape bits) :=
  C.steps (seedBits (List.ofFn z)) (fun i => r (Fin.cast (congrArg bits (input_length z)) i))

theorem exact_tree (tape : ∀ j, bits j ≤ p.tape.eval j) (q T : ℕ) (z : Seed) (r : Tape bits)
    (room : initialSteps (p := p) C z r ≤ T) :
    (device (p := p) C q T).tree r z = original A q z r := by
  let v := seedBits (List.ofFn z)
  have len : v.length = 256 := input_length z
  suffices ∀ h : v.length = 256,
      session C.machine r (widths bits q 256) v (bits 256) (T + later p q 256) =
        play A (fun i => r (Fin.cast (congrArg bits h) i)) q v from this len
  intro h
  have transfer {l : ℕ} (e : l = 256) :
      (fun i => r (Fin.cast (congrArg bits e) i)) = reuse r (bits l) := by
    subst l
    exact (reuse_self r).symm
  unfold initialSteps at room
  rw [transfer len] at room
  rw [transfer len]
  have same : play A (reuse r (bits v.length)) q v = play A r q v := by rw [len,reuse_self]
  rw [same]
  have answer := exact_session r C tape q v _ (Nat.add_le_add_right room (later p q v.length))
  rw [len] at answer
  exact answer

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
