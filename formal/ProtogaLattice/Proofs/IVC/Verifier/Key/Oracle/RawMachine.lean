import ProtogaLattice.Proofs.IVC.Verifier.Key.Seeded.Entry
import ProtogaLattice.Proofs.IVC.Verifier.Key.Seeded.Matrix
import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime
import ProtogaLattice.Spec.Security.Oracle.Keys.KeyOracleGame

/-! # Byte-machine cost of deployed SHAKE128 on arbitrary DR-011 oracle addresses -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRawMachine

open IdealDR011 Protocols.IVC BytePipeline KeccakMachine

def address (x : OracleInput) := List.ofFn x
def output (x : OracleInput) := shake128 (address x) (8*keyWords)

theorem length (x : OracleInput) : (address x).length = 85 := by
  simp only [address,List.length_ofFn,SeededKeyEntry.domain_length]

attribute [local irreducible] Feasible Keccak.keccakF Keccak.rateBytes Keccak.squeeze fill padded in
theorem raw_machine : Feasible 11656474 121 address output := by
  let state := fun x : OracleInput => fill (padded (address x)) 21
  have perm := KeySponge.permute state (fun _ => [])
  simp only [List.append_nil] at perm
  have out := KeySponge.four_blocks.reindex (fun x => Keccak.keccakF (state x))
  have run := ((SeededKeyEntry.address_padding address length).thenRun perm).thenRun out
  have correct (x : OracleInput) : output x = Keccak.squeeze 168 4 (Keccak.keccakF (state x)) :=
    shake_address (address x) (length x)
  rw [funext correct]
  exact run

theorem output_length (x : OracleInput) : (output x).length = 672 := by
  simp [output,shake128,Keccak.shake,Keccak.shake128Rate,keyWords,KeySampler.squeeze_length]

theorem word_at (x : OracleInput) (j : Fin 84) :
    wordBytes 8 (shakeWords x j).val = ((output x).drop (8*j.val)).take 8 := by
  let part := ((output x).drop (8*j.val)).take 8
  have len : part.length = 8 := by
    simp only [part,List.length_take,List.length_drop,output_length]
    omega
  change wordBytes 8 (wordValue part) = part
  exact len ▸ wordBytes_wordValue part

theorem batch : ByteTime.Timed 11659204 (fun xs : List OracleInput => 796*xs.length+2)
    (List.flatMap address) (List.flatMap output) := by
  obtain ⟨a,hc,run⟩ := raw_machine
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockMap.program a.program 85 672⟩,?_,fun xs => ?_⟩
  · change controlSize (BlockMap.program a.program 85 672).tm ≤ _
    rw [BlockMap.control]
    change controlSize a.program.tm ≤ _ at hc
    omega
  · have time := BlockMap.map_time a.program 85 672 121 address output length output_length (by decide) run xs
    rw [SeededKeyMatrix.uniform_length _ _ _ output_length] at time
    rw [show xs.length*(121+3) + xs.length*672 + 2 = 796*xs.length+2 by omega] at time
    exact time

private theorem chunks {n : ℕ} (bs : List UInt8) (len : bs.length = 8*n) :
    (List.range n).flatMap (fun i => (bs.drop (8*i)).take 8) = bs := by
  induction n generalizing bs with
  | zero => simp_all
  | succ n ih =>
    rw [List.range_succ_eq_map,List.flatMap_cons,List.flatMap_map]
    have shift (i : ℕ) : bs.drop (8*(i+1)) = (bs.drop 8).drop (8*i) := by
      rw [List.drop_drop]; congr 1; omega
    simp only [Nat.succ_eq_add_one,shift,Nat.mul_zero,List.drop_zero]
    rw [ih _ (by rw [List.length_drop,len]; omega),List.take_append_drop]

def serialize (r : IdealDR011.Stream) := (words r).flatMap (wordBytes 8)

theorem serialize_response (x : OracleInput) : serialize (shakeWords x) = output x := by
  rw [serialize,shakeWords,blockWords_values,List.flatMap_map]
  refine Eq.trans (List.flatMap_congr ?_) (chunks (n := 84) (output x) (output_length x))
  intro i hi
  exact word_at x ⟨i,List.mem_range.mp hi⟩

theorem deployed_call : computesWithin 11656474 address (fun x => serialize (shakeWords x)) (fun _ => 121) := by
  simpa only [serialize_response] using (ByteTime.constant raw_machine).realizes

open OracleComp KeyOracleGame in
theorem logged_responses {α : Type} :
    let trace := fun B : OracleComp Words α => runLog ⟨shakeWords⟩ B
    computesWithin 11659204 (fun B => (trace B).flatMap (fun r => address r.1))
      (fun B => (trace B).flatMap (fun r => serialize r.2)) (fun B => 796*(trace B).length+2) := by
  dsimp only
  let reads := fun B : OracleComp Words α => (runLog ⟨shakeWords⟩ B).map Sigma.fst
  have replies (B : OracleComp Words α) : (runLog ⟨shakeWords⟩ B).flatMap (fun r => serialize r.2) =
      (reads B).flatMap output := by
    induction B using OracleComp.inductionOn with
    | pure a => rfl
    | query_bind x k ih =>
      simp only [reads,runLog_query_bind,List.map_cons,List.flatMap_cons,serialize_response] at ih ⊢
      rw [ih]
  obtain ⟨m,finite,control,run⟩ := batch.realizes
  refine ⟨m,finite,control,?_⟩
  intro B
  dsimp only
  rw [replies B]
  simpa only [reads,List.flatMap_map,Function.comp_def,List.length_map] using run (reads B)

open OracleComp KeyOracleGame Turing

inductive Answered (m : TM2ComputableAux UInt8 UInt8) {α : Type} : OracleComp Words α → α → ℕ → Prop
  | pure (a : α) : Answered m (.pure a) a 0
  | read {x : OracleInput} {k : IdealDR011.Stream → OracleComp Words α}
      {bs : List UInt8} {a : α} {t rest : ℕ}
      (run : TM2OutputsInTime m.tm ((address x).map m.inputAlphabet.symm)
        (some (bs.map m.outputAlphabet.symm)) t) (tail : Answered m (k (blockWords bs)) a rest) :
      Answered m (.queryBind x k) a (run.steps + rest)

theorem adaptive_calls :
    ∃ m : TM2ComputableAux UInt8 UInt8, (∀ k, Finite (m.tm.Γ k)) ∧ controlSize m.tm ≤ 11656474 ∧
      ∀ {α : Type} (B : OracleComp Words α), ∃ t ≤ 121*(runLog ⟨shakeWords⟩ B).length,
        Answered m B (evalWithAnswerFn ⟨shakeWords⟩ B) t := by
  obtain ⟨m,finite,hc,run⟩ := (ByteTime.constant raw_machine).realizes
  refine ⟨m,finite,hc,?_⟩
  intro α B
  induction B using OracleComp.inductionOn with
  | pure a => exact ⟨0,Nat.zero_le _,Answered.pure a⟩
  | query_bind x k ih =>
    obtain ⟨call⟩ := run x
    obtain ⟨t,ht,tail⟩ := ih (shakeWords x)
    refine ⟨call.steps+t,?_,Answered.read call tail⟩
    rw [runLog_query_bind,List.length_cons,Nat.mul_succ]
    change call.steps+t ≤ 121*(runLog ⟨shakeWords⟩ (k (shakeWords x))).length+121
    have le := call.steps_le_m
    change _ ≤ 121 at le
    omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRawMachine
