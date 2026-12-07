import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterRun

/-! # Averaging adaptive matrix calls over the physical solver coin pool -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean

open Params.ModuleSISWire KeyOracleOuterRun

abbrev Block (bits : ℕ) := Fin bits → Bool

def pool {blocks bits : ℕ} (rs : Fin blocks → Block bits) := (List.ofFn (fun i => List.ofFn (rs i))).flatten

theorem length_pool {blocks bits : ℕ} (rs : Fin blocks → Block bits) : (pool rs).length = blocks*bits := by
  induction blocks with
  | zero => simp [pool]
  | succ k ih =>
    rw [pool,List.ofFn_succ,List.flatten_cons,List.length_append,List.length_ofFn]
    exact (congrArg (bits+·) (ih (fun i => rs i.succ))).trans (by rw [Nat.succ_mul,Nat.add_comm])

private def reversedBlocks (fuel bits : ℕ) : (Fin fuel → Block bits) ≃ Block (fuel*bits) where
  toFun rs i := let pair := finProdFinEquiv.symm i.rev; rs pair.1 pair.2
  invFun raw i j := raw (finProdFinEquiv (i,j)).rev
  left_inv _ := by funext i j; simp
  right_inv r := by
    funext i
    change r (finProdFinEquiv (finProdFinEquiv.symm i.rev)).rev = r i
    rw [Equiv.apply_symm_apply,Fin.rev_rev]

def rawCoins (fuel bits : ℕ) :
    ((Fin fuel → Block bits) × Block fuel) ≃ Block (fuel*bits+fuel) :=
  ((reversedBlocks fuel bits).prodCongr (Equiv.refl _)).trans (Fin.appendEquiv (fuel*bits) fuel)

theorem split_rawCoins {fuel bits : ℕ} (rs : Fin fuel → Block bits) (outer : Block fuel) :
    splitMachineCoins fuel bits (List.ofFn (rawCoins fuel bits (rs,outer))) = (List.ofFn outer,pool rs) := by
  have rev (r : Block (fuel*bits)) : (List.ofFn r).reverse = List.ofFn (fun i => r i.rev) := by
    apply List.ext_getElem
    · simp
    · intro i hi _
      simp [List.getElem_reverse,Fin.rev,Nat.sub_sub,Nat.add_comm]
  have cells : (List.ofFn ((reversedBlocks fuel bits) rs)).reverse = pool rs := by
    rw [rev,List.ofFn_mul]
    unfold pool
    congr 1
    apply congrArg List.ofFn
    funext i
    apply congrArg List.ofFn
    funext j
    change rs _ _ = rs i j
    have idx : (⟨↑i * bits + ↑j, by have := (finProdFinEquiv (i,j)).isLt; simpa [Nat.mul_comm,Nat.add_comm] using this⟩ : Fin (fuel*bits)) = finProdFinEquiv (i,j) := by
      apply Fin.ext
      simp [Nat.mul_comm,Nat.add_comm]
    simp only [Fin.rev_rev,idx,Equiv.symm_apply_apply]
  change splitMachineCoins fuel bits (List.ofFn (Fin.append ((reversedBlocks fuel bits) rs) outer)) = _
  rw [List.ofFn_fin_append]
  simpa [splitMachineCoins] using cells

private theorem sum_blocks {k bits : ℕ} (f : (Fin (k+1) → Block bits) → ℕ) :
    ∑ rs, f rs = ∑ r : Block bits, ∑ tail : Fin k → Block bits, f (Fin.cons r tail) := by
  rw [← (Fin.consEquiv (fun _ : Fin (k+1) => Block bits)).sum_comp f,Fintype.sum_prod_type]
  rfl

private theorem pool_cons {k bits : ℕ} (r : Block bits) (rs : Fin k → Block bits) :
    pool (Fin.cons r rs) = List.ofFn r ++ pool rs := by simp [pool,List.ofFn_succ]

private theorem first {bits : ℕ} (r : Block bits) (tail : List Bool) :
    solverCoinBlock bits (List.ofFn r ++ tail) = r := by
  funext i
  simp [solverCoinBlock,List.getElem?_append,i.isLt]

theorem mean {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (query : Fin n) (resume : Q)
    (reply : List Bool → Block bits → List Bool) (cost : List Bool → Block bits → ℕ) (budget : List Bool → ℕ)
    (bound : ∀ s, ∑ r, cost s r ≤ 2^bits * budget s)
    (fuel blocks : ℕ) (enough : fuel ≤ blocks) (cfg : (Q ⊕ Bool) × (Fin n → TapePair)) :
    ∑ rs : Fin blocks → Block bits, playCost rule query resume reply cost fuel cfg (pool rs) ≤
    ∑ rs : Fin blocks → Block bits, playCost rule query resume reply (fun s _ => budget s) fuel cfg (pool rs) := by
  induction fuel generalizing blocks cfg with
  | zero => simp [playCost]
  | succ k ih =>
    obtain ⟨q|(_|_),p⟩ := cfg
    · simp only [playCost,Finset.sum_add_distrib]
      exact Nat.add_le_add_left (ih blocks (by omega) (outerStep rule q p)) _
    · obtain _|b := blocks
      · omega
      rw [sum_blocks,sum_blocks]
      simp only [playCost,pool_cons,first,List.drop_left' (List.length_ofFn ..)]
      simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← Finset.mul_sum]
      apply Nat.add_le_add
      · apply Nat.add_le_add_right
        apply Nat.add_le_add_right
        rw [Nat.mul_left_comm]
        apply Nat.mul_le_mul_left
        simpa [Block] using bound (queryStackPrefix (p query).2)
      · exact Finset.sum_le_sum fun r _ => ih b (by omega) _
    · simp [playCost]

private def tapeSize (p : TapePair) := p.1.length + p.2.length

private theorem move_size (p : TapePair) (a : Option Bool × SignType) :
    tapeSize (moveTape p a) ≤ tapeSize p + 2 := by
  rcases a with ⟨x,(_|_|_)⟩ <;> simp [moveTape,tapeSize,List.length_tail] <;> omega

def stepBound (n base width : ℕ) := max (2*n+10) (base+6*width+5)

theorem path_bound {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (io query : Fin n) (resume : Q)
    (reply : List Bool → Block bits → List Bool) (budget : List Bool → ℕ) (base width : ℕ)
    (price : ∀ a, budget (matrix a) ≤ base+4*(matrix a).length)
    (short : ∀ a r, (reply (matrix a) r).length ≤ width)
    (fuel : ℕ) (cfg : (Q ⊕ Bool) × (Fin n → TapePair)) (coins log)
    (valid : ∀ e ∈ (playStacks rule io query resume reply fuel cfg coins log).2, ∃ a, e.1 = matrix a) :
    playCost rule query resume reply (fun s _ => budget s) fuel cfg coins ≤
      fuel * stepBound n base width + 4 * tapeSize (cfg.2 query) := by
  induction fuel generalizing cfg coins log with
  | zero => simp [playCost]
  | succ k ih =>
    obtain ⟨q|(_|_),p⟩ := cfg
    · have tail := ih (outerStep rule q p) coins log valid
      have grow := move_size (p query) ((rule q (fun j => tapeHead (p j))).2 query)
      change tapeSize ((outerStep rule q p).2 query) ≤ _ at grow
      have h := Nat.le_max_left (2*n+10) (base+6*width+5)
      change 2*n+10 ≤ stepBound n base width at h
      simp only [playCost,Nat.succ_mul] at *
      omega
    · let str := queryStackPrefix (p query).2
      let ans := reply str (solverCoinBlock bits coins)
      let next := Function.update p query ([],ans.map some)
      have entry := log_mem_playStacks rule io query resume reply k (.inl resume,next) (coins.drop bits)
        ((str,ans)::log) (List.mem_cons_self ..)
      obtain ⟨a,ha⟩ := valid _ entry
      change str = matrix a at ha
      have bill := price a
      have len := short a (solverCoinBlock bits coins)
      rw [← ha] at bill len
      change ans.length ≤ width at len
      have tail := ih (.inl resume,next) (coins.drop bits) ((str,ans)::log) valid
      have installed : tapeSize (next query) = ans.length := by simp [next,tapeSize]
      have splitSize := congrArg List.length (List.takeWhile_append_dropWhile (p := Option.isSome) (l := (p query).2))
      rw [List.length_append] at splitSize
      have prefixSize : str.length ≤ ((p query).2.takeWhile Option.isSome).length := List.length_filterMap_le ..
      have h := Nat.le_max_right (2*n+10) (base+6*width+5)
      change base+6*width+5 ≤ stepBound n base width at h
      change budget str + replyTransferSteps (p query).1 _ ans + 2 +
        playCost rule query resume reply _ k (.inl resume,next) (coins.drop bits) ≤ _
      simp only [Nat.succ_mul,replyTransferSteps,tapeSize,List.length_tail] at *
      omega
    · simp [playCost]

open Turing Protocols.IVC AdaptiveFoldGame KeyOracleOuterCall
open BytePipeline.BlockMap (Runs)

def invocationBase (profile : MachineProfile) (bits : ℕ) :=
  KeyOracleUniformCall.meanBound profile bits + KeyOracleInvocation.overhead bits 0

def runBound (n fuel width : ℕ) (profile : MachineProfile) (bits : ℕ) (initialQuery : TapePair) :=
  fuel * stepBound n (invocationBase profile bits) width + 4 * tapeSize initialQuery

theorem expected {n bits : ℕ} {Q : Type} [Fintype Q] {rule : TapeRule n Q} {io query : Fin n} {start resume : Q}
    {profile : MachineProfile} {encoded : List Bool → Block bits → List Bool} {P work}
    (machine : Realizes profile bits rule io query start resume encoded P work)
    (width : ℕ) (reply : List Bool → Block bits → List Bool)
    (agrees : ∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r))
    (fuel : ℕ) (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool)
    (out : (Fin fuel → Block bits) → List Bool)
    (done : ∀ rs, (playStacks rule io query resume reply fuel (s,p) (pool rs) []).1 = some (out rs))
    (valid : ∀ (rs : Fin fuel → Block bits), ∀ e ∈ (playStacks rule io query resume reply fuel (s,p) (pool rs) []).2,
      ∃ a, e.1 = matrix a) :
    ∃ steps : (Fin fuel → Block bits) → ℕ,
      (∀ rs, ∃ tapes last remaining, queryStackPrefix (tapes io).2 = out rs ∧
        Runs (matrixMachine bits rule io query start resume P)
          (atState bits rule io query start resume P width s p heads (pool rs))
          (atState bits rule io query start resume P width (.inr true) tapes last remaining) (steps rs)) ∧
      ∑ rs, steps rs ≤ 2^(fuel*bits) * runBound n fuel width profile bits (p query) := by
  classical
  have physical (rs : Fin fuel → Block bits) := machine.run width reply agrees fuel s p heads (pool rs) [] (out rs)
    (length_pool rs).ge (done rs) (valid rs)
  choose tapes last remaining steps output time runs using physical
  refine ⟨steps,fun rs => ⟨_,_,_,output rs,runs rs⟩,?_⟩
  let budget (s : List Bool) := ((readMatrix s).map fun x =>
    KeyOracleUniformCall.meanBound profile bits + KeyOracleInvocation.overhead bits (matrix x.1).length).getD 0
  have one (s : List Bool) : ∑ r, matrixCost work s r ≤ 2^bits * budget s := by
    cases h : readMatrix s with
    | none => simp [budget,matrixCost,h]
    | some x => simpa [budget,matrixCost,h,Nat.mul_comm] using machine.mean x.1
  have price (a : Params.ModuleSISGame.Input) : budget (matrix a) ≤ invocationBase profile bits + 4*(matrix a).length := by
    have parse : readMatrix (matrix a) = some (a,[]) := by simpa using matrix_tail a []
    simp [budget,parse,invocationBase,KeyOracleInvocation.overhead]
    omega
  have short (a : Params.ModuleSISGame.Input) (r : Block bits) : (reply (matrix a) r).length ≤ width := by
    rw [agrees,replyString]
    split <;> simp_all
  apply (Finset.sum_le_sum fun rs _ => time rs).trans
  apply (mean rule query resume reply (matrixCost work) budget one fuel fuel le_rfl (s,p)).trans
  calc
    _ ≤ ∑ _ : Fin fuel → Block bits, runBound n fuel width profile bits (p query) :=
      Finset.sum_le_sum fun rs _ => path_bound rule io query resume reply budget _ width price short fuel (s,p)
        (pool rs) [] (valid rs)
    _ = _ := by simp [Block,pow_mul,Nat.mul_comm]

def RawRuns {k bits : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (P : TM2ComputableAux (Option Bool) Bool) (fuel width : ℕ) (input raw out : List Bool) (steps : ℕ) : Prop :=
  let coins := splitMachineCoins fuel bits raw
  ∃ tapes last remaining, queryStackPrefix (tapes 0).2 = out ∧
    Runs (matrixMachine bits rule 0 2 start resume P)
      (atState bits rule 0 2 start resume P width (.inl start) (initialPairs k input coins.1) (fun _ => none) coins.2)
      (atState bits rule 0 2 start resume P width (.inr true) tapes last remaining) steps

theorem raw_expected {k bits : ℕ} {Q : Type} [Fintype Q] {rule : TapeRule (k+3) Q} {start resume : Q}
    {profile : MachineProfile} {encoded : List Bool → Block bits → List Bool} {P work}
    (machine : Realizes profile bits rule 0 2 start resume encoded P work)
    (fuel width : ℕ) (input : List Bool) (reply : List Bool → Block bits → List Bool)
    (agrees : ∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r))
    (paths : ∀ raw : List Bool, raw.length = fuel*bits+fuel →
      let z := playLoaded rule start resume reply fuel input raw
      (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = matrix a) :
    ∃ steps : Block (fuel*bits+fuel) → ℕ,
      (∀ raw, ∃ out, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
        RawRuns (bits := bits) rule start resume P fuel width input (List.ofFn raw) out (steps raw)) ∧
      ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * (fuel * stepBound (k+3) (invocationBase profile bits) width) := by
  classical
  let eqv := rawCoins fuel bits
  have paths' (outer : Block fuel) (rs : Fin fuel → Block bits) :=
    paths (List.ofFn (eqv (rs,outer))) List.length_ofFn
  simp only [playLoaded,eqv,split_rawCoins] at paths'
  choose out done using fun outer rs => (paths' outer rs).1
  have one (outer : Block fuel) := expected machine width reply agrees fuel (.inl start)
    (initialPairs k input (List.ofFn outer)) (fun _ => none) (out outer) (done outer) (fun rs => (paths' outer rs).2)
  choose ticks run total using one
  refine ⟨fun raw => ticks (eqv.symm raw).2 (eqv.symm raw).1,?_,?_⟩
  · intro raw
    obtain ⟨⟨rs,outer⟩,rfl⟩ := eqv.surjective raw
    refine ⟨out outer rs,?_,?_⟩
    · simpa only [playLoaded,eqv,split_rawCoins] using done outer rs
    · simpa only [RawRuns,Equiv.symm_apply_apply,eqv,split_rawCoins] using run outer rs
  · rw [← eqv.sum_comp,Fintype.sum_prod_type,Finset.sum_comm]
    simp only [Equiv.symm_apply_apply]
    have query (outer : Block fuel) : (initialPairs k input (List.ofFn outer) 2) = ([],[]) := by
      rw [show (2 : Fin (k+3)) = (0 : Fin (k+1)).succ.succ by apply Fin.ext; simp]
      simp only [initialPairs,Fin.cons_succ,List.map_nil]
    apply (Finset.sum_le_sum fun outer _ => total outer).trans
    simp [query,runBound,tapeSize,Block,pow_add,Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm]

theorem admitted {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P work, KeyOracleOuterRun.Realizes profile bits rule 0 2 start resume encoded P work ∧
      ∀ (fuel width : ℕ) (input : List Bool) (reply : List Bool → Block bits → List Bool),
      (∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
      (∀ raw : List Bool, raw.length = fuel*bits+fuel →
        let z := playLoaded rule start resume reply fuel input raw
        (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = matrix a) →
      ∃ steps : Block (fuel*bits+fuel) → ℕ,
        (∀ raw, ∃ out, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
          RawRuns (bits := bits) rule start resume P fuel width input (List.ofFn raw) out (steps raw)) ∧
        ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * (fuel * stepBound (k+3) (invocationBase profile bits) width) := by
  obtain ⟨P,work,physical⟩ := KeyOracleOuterRun.admitted rule 0 2 start resume profile encoded admits
  exact ⟨P,work,physical,raw_expected physical⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleRunMean
