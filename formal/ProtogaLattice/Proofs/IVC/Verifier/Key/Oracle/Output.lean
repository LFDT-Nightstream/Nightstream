import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Clock
import ProtogaLattice.Implementation.Machines.Bytecode.OutputStatus

/-! # A budgeted binary-output machine for the clocked Module-SIS experiment -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame IdealDR011 ModuleSISCoins ModuleSISExperiment

variable {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
  (p : KeyOracleDriver.Program K L V) (c d : Routine) (n limit : ℕ)

private abbrev raw := KeyOracleCanonical.machine p c d n
private abbrev clock := TransitionClock.machine (raw p c d n) limit

private def status : (clock p c d n limit).σ → Bool × Bool
  | .inl (.inr (.inl _)) => (true,false)
  | .inr _ => (false,true)
  | _ => (false,false)

def payload : List Bool → Option (List Bool)
  | true :: false :: bits => some bits
  | _ => none

def output (input : List (Option Bool)) : List Bool :=
  let m := raw p c d n
  let final := TransitionClock.finalState m limit (TransitionClock.runFor m limit (initList m input)).2
  let tag := status p c d n limit final.var
  tag.1 :: tag.2 :: final.stk m.k₁

noncomputable def profile (tape : ℕ) : MachineProfile :=
  let size := (limit+3)*(KeyOracleCanonical.controlBound p n+1)
  ⟨4*(size+4)+5,Polynomial.C tape,Polynomial.X + Polynomial.C (tape+2+(limit+2)*(size+5))⟩

private theorem alphabet {J : Type} (k : BitByteCall.Stack J) : Finite (BitByteCall.Alphabet k) := by
  rcases k with j|port
  · exact inferInstanceAs (Finite UInt8)
  · cases port with
    | input => exact inferInstanceAs (Finite (Option Bool))
    | result | scratch => exact inferInstanceAs (Finite Bool)

theorem certificate (width : ℕ) (bound : controlSize (raw p c d n) ≤ KeyOracleCanonical.controlBound p n) :
    let source := profile p n limit width
    ∃ S : ExpectedTime source.time (fun _ => width) (fun x r => output p c d n limit (machineInput x (List.ofFn r))),
      controlSize S.machine.tm ≤ source.control ∧ ∀ x r, S.steps x r ≤ source.time.eval x.length := by
  intro source
  let m := raw p c d n
  let clk := clock p c d n limit
  let tag := status p c d n limit
  let tm := OutputStatus.clean clk tag
  let size := (limit+3)*(KeyOracleCanonical.controlBound p n+1)
  have sized : controlSize clk ≤ size :=
    (TransitionClock.control_bound m limit).trans (Nat.mul_le_mul_left _ (Nat.succ_le_succ bound))
  refine ⟨{
    machine := { tm := tm, inputAlphabet := Equiv.refl _, outputAlphabet := Equiv.refl _ }
    finiteAlphabet := ?_
    steps := fun x _ => x.length+(width+2+(limit+2)*(size+5))
    computes := ?_
    expected := ?_ },?_,?_⟩
  · intro k
    rcases k with (a|b)|c
    · exact alphabet a
    · exact alphabet b
    · exact alphabet c
  · intro x r
    let input := machineInput x (List.ofFn r)
    obtain ⟨path,within,_⟩ := TransitionClock.clocked m limit input
    obtain ⟨cert⟩ := OutputStatus.clean_output clk tag path rfl
    have time := Nat.mul_le_mul (Nat.succ_le_succ (Nat.succ_le_succ within)) (Nat.add_le_add_right sized 5)
    change ((TransitionClock.runFor m limit (initList m input)).1+1+1)*(controlSize clk+5) ≤ (limit+2)*(size+5) at time
    have length : input.length = x.length+1+width := by simp [input,machineInput]; omega
    change Nonempty (TM2OutputsInTime tm (input.map id) (some ((output p c d n limit input).map id)) _)
    erw [List.map_id,List.map_id]
    exact ⟨{cert with steps_le_m := cert.steps_le_m.trans (by erw [length]; omega)}⟩
  · intro x
    simp [source,profile,size,Nat.mul_comm]
  · have eqn := OutputStatus.control clk tag
    exact (OutputCleanup.control_bound _).trans (by change 4*controlSize (OutputStatus.machine clk tag)+5 ≤ 4*(size+4)+5; omega)

  · intro x r
    simp [source,profile,size]

theorem admits (width : ℕ) (bound : controlSize (raw p c d n) ≤ KeyOracleCanonical.controlBound p n) :
    (profile p n limit width).Admits (fun _ => width)
      (fun x r => output p c d n limit (machineInput x (List.ofFn r))) := by
  obtain ⟨S,size,_⟩ := certificate p c d n limit width bound
  exact ⟨fun _ => by simp [profile],S,size⟩

set_option backward.isDefEq.respectTransparency false in
private theorem decodes (v : (clock p c d n limit).σ) (bits : List Bool) (wire : Wire)
    (key : MatrixInput) (seed : SetupSeed) :
    let tag := status p c d n limit v
    (∃ bs, payload (tag.1 :: tag.2 :: bits) = some bs ∧ solution key (ModuleSISOracle.witness wire seed bs)) ↔
      ∃ u, v = .inl u ∧ KeyOracleClock.valid p c d n wire key seed u bits := by
  rcases v with (a|b)|u
  · simp [status,payload,KeyOracleClock.valid]
    intro x impossible; cases impossible
  · cases b with
    | inl v => simp [status,payload,KeyOracleClock.valid]; exact fun _ => ⟨v,rfl⟩
    | inr v => simp [status,payload,KeyOracleClock.valid]; intro x impossible; cases impossible
  · simp [status,payload]

theorem payload_iff (budget : ℕ → ℕ) (q : ℕ) (wire : Wire) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) :
    let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
    (∃ bits, payload (output p c d (256+budget 256) limit input) = some bits ∧
      solution key (ModuleSISOracle.witness wire (decode budget q tape).1 bits)) ↔
      KeyOracleClock.wins p c d budget q limit wire key tape := by
  intro input
  let m := raw p c d (256+budget 256)
  let final := TransitionClock.finalState m limit (TransitionClock.runFor m limit (initList m input)).2
  exact (decodes p c d _ limit final.var (final.stk m.k₁) wire key _).trans
    ⟨fun h => ⟨rfl,h⟩,And.right⟩

def success (budget : ℕ → ℕ) (q limit : ℕ) (wire : Wire) (key : MatrixInput)
    (tape : Bits (256+(budget 256+q*5376))) : Prop :=
  let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
  ∃ bits, payload (output p c d (256+budget 256) limit input) = some bits ∧
    solution key (ModuleSISOracle.witness wire (decode budget q tape).1 bits)

open Classical in
theorem budgeted_loss :
    ∃ c d : Routine,
      (∀ n limit width, (profile p n limit width).Admits (fun _ => width)
        (fun x r => output p c d n limit (machineInput x (List.ofFn r)))) ∧
      ∀ (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput),
        ∃ work : Bits (256+(budget 256+q*5376)) → ℕ,
          (∀ tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work tape)) ∧
          ∀ limit, let lost := fun tape => KeyOracleClock.reportWins p budget q fuel wire key tape ∧
              ¬success p c d budget q limit wire key tape
            (limit+1) * (∑ tape, if lost tape then 1 else 0) ≤
              ∑ tape, if KeyOracleClock.reportWins p budget q fuel wire key tape then work tape else 0 := by
  obtain ⟨c,d,raw,_,loss⟩ := KeyOracleClock.loss_resources p
  refine ⟨c,d,fun n limit width => admits p c d n limit width (raw n),fun budget q fuel wire key => ?_⟩
  obtain ⟨work,prices,bound⟩ := loss budget q fuel wire key
  refine ⟨work,prices,fun limit => ?_⟩
  have eqn (tape) : success p c d budget q limit wire key tape ↔ KeyOracleClock.wins p c d budget q limit wire key tape :=
    payload_iff p c d limit budget q wire key tape
  simpa only [eqn] using bound limit

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOutput
