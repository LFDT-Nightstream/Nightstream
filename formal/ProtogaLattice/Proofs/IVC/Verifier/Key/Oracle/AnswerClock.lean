import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorWriter
import ProtogaLattice.Implementation.Machines.Bytecode.ClockedOutput

/-! # Budgeted Paper 2 answers on every random tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire

noncomputable def profile (source : MachineProfile) (limit : ℕ) :=
  ClockedOutput.profile (source.control+46674701) limit source.tape

def meanBound (source : MachineProfile) (n width : ℕ) :=
  (1+3*source.control)*source.time.eval n + 3*(n+1+width)+12954107920

def Lost (app : Encoding Application) (original encoded : List Bool) : Prop :=
  ∃ z, KeyOracleWitness.read app original = some z ∧ encoded ≠ witness z

theorem preserves (app : Encoding Application) {source : MachineProfile} {bits : ℕ → ℕ}
    {run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool} (S : ExpectedTime source.time bits run)
    (size : controlSize S.machine.tm ≤ source.control) (time : ∀ x r, S.steps x r ≤ source.time.eval x.length)
    (tape : ∀ n, bits n ≤ source.tape.eval n) (n : ℕ) :
    let limit := meanBound source n (bits n)
    ∃ encoded : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool,
      (profile source limit).Admits bits encoded ∧
      ∀ x, x.length = n → ∀ r z, KeyOracleWitness.read app (run x r) = some z → encoded x r = witness z := by
  intro limit
  obtain ⟨M,ctrl,finite,converts⟩ := KeyOracleVectorWriter.from_certificate app S size
  refine ⟨_,ClockedOutput.admits M _ limit _ bits ctrl finite tape,?_⟩
  intro x len r z read
  obtain ⟨h⟩ := converts x r z read
  apply ClockedOutput.agrees M h
  obtain ⟨first⟩ := S.computes x r
  have length := OutputCleanup.output_length S.machine.tm first
  simp only [List.length_map,machineInput,List.length_append,List.length_singleton,List.length_ofFn] at length
  have rate := (OutputCleanup.maxPushes_le S.machine.tm).trans size
  have output := length.trans (Nat.add_le_add_left (Nat.mul_le_mul_left _ rate) _)
  have bound := time x r
  have prod := Nat.mul_le_mul_right source.control bound
  unfold limit meanBound
  rw [← len]
  nlinarith only [output,bound,prod]

private theorem totalLength {p : MachineProfile} {bits : ℕ → ℕ}
    {run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool} (admits : p.Admits bits run)
    (x : List Bool) :
    (∑ r, (run x r).length) ≤ ((x.length+1+bits x.length)+p.control*p.time.eval x.length)*2^bits x.length := by
  obtain ⟨_,S,control⟩ := admits
  have point (r : Fin (bits x.length) → Bool) :
      (run x r).length ≤ x.length+1+bits x.length+p.control*S.steps x r := by
    obtain ⟨h⟩ := S.computes x r
    have length := OutputCleanup.output_length S.machine.tm h
    simp only [List.length_map,machineInput,List.length_append,List.length_singleton,List.length_ofFn] at length
    have rate := (OutputCleanup.maxPushes_le S.machine.tm).trans control
    exact length.trans (by rw [Nat.mul_comm (p.control)]; exact Nat.add_le_add_left (Nat.mul_le_mul_left _ rate) _)
  have all := Finset.sum_le_sum (s := Finset.univ) (fun r _ => point r)
  rw [Finset.sum_add_distrib,← Finset.mul_sum] at all
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,smul_eq_mul] at all
  have time := Nat.mul_le_mul_left p.control (S.expected x)
  calc
    _ ≤ _ := all
    _ ≤ _ := Nat.add_le_add_left time _
    _ = _ := by ring

open Classical in
theorem budgeted (app : Encoding Application) (p : MachineProfile) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) (admits : p.Admits bits run) :
    ∃ encoded : ℕ → (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool,
      ∀ limit, (profile p limit).Admits bits (encoded limit) ∧ ∀ x,
        (limit+1)*(∑ r, if Lost app (run x r) (encoded limit x r) then 1 else 0) ≤
          meanBound p x.length (bits x.length)*2^bits x.length := by
  obtain ⟨M,steps,ctrl,finite,expected,converts⟩ := KeyOracleVectorWriter.solver app p bits run admits
  let encoded := fun limit x (r : Fin (bits (List.length x)) → Bool) =>
    ClockedOutput.output M limit (machineInput x (List.ofFn r))
  refine ⟨encoded,fun limit => ⟨ClockedOutput.admits M _ _ _ _ ctrl finite admits.1,?_⟩⟩
  intro x
  have point (r : Fin (bits x.length) → Bool) :
      (limit+1)*(if Lost app (run x r) (encoded limit x r) then 1 else 0) ≤
        steps x r+3*(run x r).length+12954107920 := by
    split
    · rename_i lost
      obtain ⟨z,decoded,wrong⟩ := lost
      obtain ⟨h⟩ := converts x r z decoded
      by_contra! bad
      exact wrong (ClockedOutput.agrees M h (by omega))
    · simp
  have all := Finset.sum_le_sum (s := Finset.univ) (fun r _ => point r)
  simp only [Finset.sum_add_distrib,← Finset.mul_sum,Finset.sum_const,Finset.card_univ,Fintype.card_fun,
    Fintype.card_bool,Fintype.card_fin,smul_eq_mul] at all
  have length := Nat.mul_le_mul_left 3 (totalLength admits x)
  calc
    _ ≤ _ := all
    _ ≤ _ := Nat.add_le_add_right (Nat.add_le_add (expected x) length) _
    _ = _ := by unfold meanBound; ring

open ModuleSISExperiment ModuleSISCoins

def writesSolution (key : MatrixInput) (output : List Bool) : Prop :=
  ∃ z, output = witness z ∧ solution key z

open Classical in
private theorem combine {T : Type} [Fintype T] (a b c d : T → Prop) (left right u v : ℕ)
    (cover : ∀ t, a t → ¬c t → ¬b t ∨ d t)
    (first : left*(∑ t, if a t ∧ ¬b t then 1 else 0) ≤ u)
    (second : right*(∑ t, if d t then 1 else 0) ≤ v) :
    left*right*(∑ t, if a t ∧ ¬c t then 1 else 0) ≤ right*u+left*v := by
  have split : (∑ t, if a t ∧ ¬c t then 1 else 0) ≤
      (∑ t, if a t ∧ ¬b t then 1 else 0)+(∑ t, if d t then 1 else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro t _
    by_cases h : a t ∧ ¬c t
    · rcases cover t h.1 h.2 with no | yes
      · simp [h,no]
      · simp [h,yes]
    · simp [h]
  calc
    _ ≤ _ := Nat.mul_le_mul_left (left*right) split
    _ = _ := by rw [Nat.mul_add]; ac_rfl
    _ ≤ _ := Nat.add_le_add (Nat.mul_le_mul_left right first) (Nat.mul_le_mul_left left second)

open Classical in
theorem transfer {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool, (profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ) (key : MatrixInput),
          let wire := FramedMSIS.wire base app
          let x := seedBits (KeyOracleMatrixTape.bytes key)
          let wins := KeyOracleClock.reportWins p budget q fuel wire key
          ∃ work : Bits width → ℕ,
            (∀ r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work r)) ∧
            (inner+1)*(outer+1)*(∑ r, if wins r ∧ ¬writesSolution key (encoded x r) then 1 else 0) ≤
              (outer+1)*(∑ r, if wins r then work r else 0) +
              (inner+1)*(meanBound source x.length width * 2^width) := by
  obtain ⟨c,d,producer,loss⟩ := KeyOracleOutput.budgeted_loss p
  refine ⟨c,d,?_⟩
  intro app budget q inner outer width source
  let original := fun x (r : Bits width) => KeyOracleOutput.output p c d (256+budget 256) inner (machineInput x (List.ofFn r))
  obtain ⟨ans,halting⟩ := budgeted app source (fun _ => width) original (producer _ _ _)
  refine ⟨ans outer,(halting outer).1,?_⟩
  intro base fuel key wire x wins
  obtain ⟨work,priced,dropped⟩ := loss budget q fuel wire key
  refine ⟨work,priced,?_⟩
  apply combine wins (KeyOracleOutput.success p c d budget q inner wire key)
    (fun r => writesSolution key (ans outer x r)) (fun r => Lost app (original x r) (ans outer x r))
    _ _ _ _ _ (dropped inner) ((halting outer).2 x)
  intro r _ missed
  by_cases good : KeyOracleOutput.success p c d budget q inner wire key r
  · right
    obtain ⟨z,read,valid⟩ := (KeyOracleWitness.read_iff base app key (decode budget q r).1 (original x r)).2 good
    exact ⟨z,read,fun eqn => missed ⟨z,eqn,valid⟩⟩
  · exact Or.inl good

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAnswerClock
