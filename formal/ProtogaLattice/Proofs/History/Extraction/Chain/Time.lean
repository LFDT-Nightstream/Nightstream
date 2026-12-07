import ProtogaLattice.Proofs.History.Extraction.Chain.Experiment
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family

/-! # Expected transitions on one fixed history-extractor input -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainTime

open Protocols.IVC CompactRecursiveChain HistoryChainExperiment HistoryChainLoss
open InitialHistoryRecord PhysicalRecursiveStage

theorem encoded_length {s : TapeState} {n : ℕ} (ch : Chain s n) (t : ch.finalState.Tape) :
    (ch.finalState.enc.encode t).length =
      (s.enc.encode (origin ch t)).length + 2 * privateWidth ch + n := by
  induction ch with
  | nil s => simp [Chain.finalState,origin,privateWidth]; rfl
  | @cons s n k ext run answer admitted correct rest ih =>
    change (rest.finalState.enc.encode t).length = _
    rw [ih t]
    let u := origin rest t
    change (((childTape s.enc k).encode (u.1,u.2)).length + 2 * privateWidth rest + n) =
      (s.enc.encode u.1).length + 2 * (k + privateWidth rest) + (n+1)
    rw [child_bytes,FramedMSIS.frame_length,List.length_ofFn]
    omega

theorem root_count (a : ℕ → ℕ) : Fintype.card (Root a) = 2^(256 + a 256) := by
  rw [Fintype.card_prod, show Fintype.card SeededRecursiveUpdate.Seed = 2^256 from SeededKernelCoverage.seedCount]
  simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,pow_add]

theorem tape_length {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    (t : ch.finalState.Tape) : (ch.finalState.enc.encode t).length = 513 + a 256 + 2 * privateWidth ch + n := by
  rw [encoded_length]
  change (rootFrame (origin ch t)).length + _ + _ = _
  change (extractorInput (seedBits (List.ofFn (origin ch t).1)) (List.ofFn (origin ch t).2)).length + _ + _ = _
  rw [extractorInput_length,seedBits_length,List.length_ofFn,List.length_ofFn]
  rfl

theorem total_steps {s : TapeState} {n : ℕ} (ch : Chain s n) {β : Type} {out : Encoding β}
    {p : MachineProfile} {f : ch.finalState.Tape → β} (m : TapeMachine p ch.finalState.enc out f)
    (w : ℕ) (width : ∀ t, (ch.finalState.enc.encode t).length ≤ w) :
    (∑ z : s.Tape, ∑ v, m.steps ((flatten ch).symm (z,v))) ≤
      p.time.eval w * Fintype.card s.Tape * 2 ^ privateWidth ch := by
  have total := m.expected w width
  rw [Fintype.card_congr (flatten ch),Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,
    Fintype.card_bool, ← Nat.mul_assoc] at total
  rw [← Fintype.sum_prod_type (fun pair => m.steps ((flatten ch).symm pair)),
    (flatten ch).symm.sum_comp m.steps]
  exact total

theorem fiber_steps {s : TapeState} {n : ℕ} (ch : Chain s n) {β : Type} {out : Encoding β}
    {p : MachineProfile} {f : ch.finalState.Tape → β} (m : TapeMachine p ch.finalState.enc out f)
    (w : ℕ) (width : ∀ t, (ch.finalState.enc.encode t).length ≤ w) (u : s.Tape) :
    ∑ v, m.steps ((flatten ch).symm (u,v)) ≤ p.time.eval w * Fintype.card s.Tape * 2 ^ privateWidth ch := by
  classical
  have one : (∑ v, m.steps ((flatten ch).symm (u,v))) ≤
      ∑ z : s.Tape, ∑ v, m.steps ((flatten ch).symm (z,v)) :=
    Finset.single_le_sum (f := fun z => ∑ v, m.steps ((flatten ch).symm (z,v)))
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ u)
  exact one.trans (total_steps ch m w width)

/-- The denominator cancels the private coin count. Conditioning the joint running-time
bound on one setup seed and attacker tape can cost a factor of `2^(256 + a 256)`. -/
theorem root_mean {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    {β : Type} {out : Encoding β} {p : MachineProfile} {f : ch.finalState.Tape → β}
    (m : TapeMachine p ch.finalState.enc out f) (u : Root a) :
    (∑ v, (m.steps ((flatten ch).symm (u,v)) : ℚ)) / (2 : ℚ) ^ privateWidth ch ≤
      ((p.time.eval (513 + a 256 + 2 * privateWidth ch + n) : ℕ) : ℚ) * 2 ^ (256 + a 256) := by
  apply (div_le_iff₀ (by positivity)).mpr
  have bound := fiber_steps ch m _ (fun t => (tape_length ch t).le) u
  change _ ≤ _ * Fintype.card (Root a) * _ at bound
  rw [root_count] at bound
  exact_mod_cast bound

/-- Share of setup seeds and attacker tapes whose mean over private opening coins exceeds
the cutoff, measured for the supplied machine's step certificate. -/
theorem root_mean_tail {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    {β : Type} {out : Encoding β} {p : MachineProfile} {f : ch.finalState.Tape → β}
    (m : TapeMachine p ch.finalState.enc out f) (cutoff : ℚ) (positive : 0 < cutoff) :
    mass (fun u : Root a =>
      cutoff < (∑ v, (m.steps ((flatten ch).symm (u,v)) : ℚ)) / (2 : ℚ) ^ privateWidth ch) ≤
      ((p.time.eval (513 + a 256 + 2 * privateWidth ch + n) : ℕ) : ℚ) / cutoff := by
  classical
  let cost (u : Root a) := ∑ v, (m.steps ((flatten ch).symm (u,v)) : ℚ)
  let coins := (2 : ℚ) ^ privateWidth ch
  have hc : 0 < coins := by dsimp [coins]; positivity
  have total : ∑ u, cost u ≤
      ((p.time.eval (513 + a 256 + 2 * privateWidth ch + n) : ℕ) : ℚ) * Fintype.card (Root a) * coins := by
    dsimp [cost, coins]
    exact_mod_cast total_steps ch m _ (fun t => (tape_length ch t).le)
  unfold mass
  apply (div_le_div_iff₀ (by positivity) positive).mpr
  apply (mul_le_mul_iff_left₀ hc).mp
  refine le_trans ?_ total
  rw [Finset.sum_mul, Finset.sum_mul]
  apply Finset.sum_le_sum
  intro u _
  split_ifs with h
  · simpa using ((lt_div_iff₀ hc).mp h).le
  · simp only [zero_mul]
    dsimp [cost]
    positivity

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainTime
