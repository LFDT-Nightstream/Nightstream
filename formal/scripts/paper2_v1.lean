import QL.P02.PartOne.ModuleEnd
import QL.Consistency.Turing.Oracle
import QL.Consistency.Turing.Program
import QL.Quantum.Expand.Passed
import QL.Given.Programs.Basic
import QL.Num.Bits.BitVec
import QL.Close.Words.Shapes
import QL.Tree.Decode
import ProtogaLattice.Spec.Security.ModuleSIS.ReductionRun

/-! # Paper 2, Theorem 10.2 at the v1 parameters (formal-math 487d5598). -/

namespace PGL.Paper2V1

open QL QL.Common QL.P02 QL.P02.End Real ProtogaLattice Params Params.ModuleSISGame

abbrev dimension : ℕ := 1088
abbrev columns : ℕ := 2^19
abbrev squaredRadius : ℕ := 2^73
noncomputable abbrev factor (δ : ℚ) : ℝ := cMod * √squaredRadius * √(dimension * logb 2 (dimension * columns / δ))
noncomputable abbrev target (δ : ℚ) :=
  AllSublattices dimension (factor δ)
    (cMod * √squaredRadius * √dimension) ((δ / (dimension * columns)) ^ cMod)

private theorem records_bits {α : Type} [Enc α] (xs : List α) :
    ModuleSISWire.records xs bitsOf = bitsOf xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change _ = true :: (bitsOf x ++ bitsOf xs)
    rw [← ih]
    simp only [ModuleSISWire.records,List.flatMap_cons,List.cons_append,List.append_assoc]

theorem reduction_input_bits {α : Type} [Enc α] (u : ℕ) (x : α) :
    ModuleSISWire.reductionInput u (bitsOf x) = bitsOf (UnaryNumber.mk u, x) := by
  have unary (n : ℕ) : ModuleSISWire.unaryArgument n (bitsOf x) =
      ModuleSISWire.records (List.replicate n ()) bitsOf ++ bitsOf x := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [List.replicate_succ]
      simp only [ModuleSISWire.unaryArgument, ih, ModuleSISWire.records, List.flatMap_cons,
        List.cons_append, List.append_assoc, List.nil_append, show bitsOf () = [false] by rfl]
  change true :: ModuleSISWire.unaryArgument u (bitsOf x) = true :: (bitsOf (UnaryNumber.mk u) ++ bitsOf x)
  rw [unary, records_bits]
  rfl

theorem reduction_input_width {α : Type} [Enc α] (P : PolyOracleProgram) (u : ℕ) (x : α) :
    ModuleSISWire.readWidth P.widthExponent (bitsOf (UnaryNumber.mk u, x)) = some (P.width (wordsOf x).length u) := by
  rw [← reduction_input_bits, ModuleSISWire.read_width, length_wordsOf_eq]
  rfl

private theorem natural_bits (n : ℕ) : ModuleSISWire.natural n = bitsOf n := by
  have bit : ModuleSISWire.bit = bitsOf := by funext b; cases b <;> rfl
  rw [ModuleSISWire.natural,bit,records_bits]
  rfl

private theorem integer_bits (z : ℤ) : ModuleSISWire.integer z = bitsOf z := by
  rw [ModuleSISWire.integer,natural_bits]
  have bit (b : Bool) : ModuleSISWire.bit b = bitsOf b := by cases b <;> rfl
  rw [bit]
  rfl

private theorem indexed_bits {n : ℕ} {α : Type} [Enc α] (f : Fin n → α) :
    ModuleSISWire.indexed (fun i => bitsOf (f i)) = bitsOf f := by
  let entry (i : Fin n) : Σ _ : Fin n, α := ⟨i,f i⟩
  change _ = bitsOf ((List.finRange n).map entry)
  rw [← records_bits,ModuleSISWire.indexed]
  have component (i : Fin n) : true :: (ModuleSISWire.natural i.val ++ bitsOf (f i)) = bitsOf (entry i) := by
    rw [natural_bits]; rfl
  simp only [component,ModuleSISWire.records,List.flatMap_map]

theorem witness_bits (z : Witness) : ModuleSISWire.witness z = bitsOf z := by
  simp only [ModuleSISWire.witness,integer_bits,indexed_bits]

theorem read_answer (xs : List Bool) (z : Witness) :
    ModuleSISWire.readWitness columns 64 xs = some z ↔ xs = bitsOf z := by
  rw [ModuleSISWire.read_witness,witness_bits]

theorem witness_prefix {z y : Witness} {xs ys : List Bool} (same : bitsOf z ++ xs = bitsOf y ++ ys) :
    z = y ∧ xs = ys := by
  rw [← witness_bits,← witness_bits] at same
  exact ModuleSISWire.witness_prefix same

open Crypto QL.Machine

theorem matrix_bits (a : Input) : ModuleSISWire.matrix a = bitsOf a := by
  have cell (x : ZMod v1Modulus) : ModuleSISWire.residue x = bitsOf x := by
    rw [ModuleSISWire.residue,natural_bits,integer_bits,← ZMod.cast_eq_val]
    rfl
  simp only [ModuleSISWire.matrix,cell,indexed_bits]

theorem matrix_bitSize (a : Input) : bitSize a =
    ModuleSISWire.indexedWidth (fun c => ModuleSISWire.indexedWidth fun r =>
      ModuleSISWire.indexedWidth fun j => 1 + ModuleSISWire.naturalWidth v1Modulus +
        ModuleSISWire.integerWidth (a c r j).val) := by
  simp only [bitSize,← matrix_bits,ModuleSISWire.matrix,ModuleSISWire.indexed_exact,
    ModuleSISWire.residue,List.length_cons,List.length_append,ModuleSISWire.natural_exact,
    ModuleSISWire.integer_exact,Nat.add_comm,Nat.add_left_comm]

theorem matrix_query_tape {W : ℕ} {q : BitVec W} {a : Input} (valid : IsQuery q a) :
    bitList q = ModuleSISWire.matrix a ++ List.replicate (W - bitSize a) false := by
  rw [valid.2,bitList_word_of_le valid.1,matrix_bits]

theorem read_matrix_query {W : ℕ} {q : BitVec W} {a : Input} (valid : IsQuery q a) :
    ∃ tail, ModuleSISWire.readMatrix (bitList q) = some (a,tail) := by
  exact ⟨_, by rw [matrix_query_tape valid,ModuleSISWire.matrix_tail]⟩

private theorem tree_slots (t : BinaryTree) (n : ℕ) :
    ModuleSISWire.openSlots (n+1) t.prefixCode = some n := by
  induction t generalizing n with
  | nil => rfl
  | cons a b ha hb =>
    change ModuleSISWire.openSlots (n+2) (a.prefixCode ++ b.prefixCode) = some n
    rw [ModuleSISWire.slots_append,ha,Option.bind_some,hb]

def framedWord (W : ℕ) (xs : List Bool) : BitVec W :=
  if xs.length ≤ W ∧ ModuleSISWire.openSlots 1 xs = some 0 then word W xs else .allOnes W

theorem framed_bits (W : ℕ) (xs : List Bool) : bitList (framedWord W xs) = ModuleSISWire.replyBits W xs := by
  unfold framedWord ModuleSISWire.replyBits
  split_ifs with h
  · exact bitList_word_of_le h.1
  · simp [bitList]

theorem holds_framed (W : ℕ) (xs : List Bool) (z : Witness) :
    Holds (framedWord W xs) z ↔ ModuleSISWire.witnessWidth z ≤ W ∧ xs = ModuleSISWire.witness z := by
  have complete : ModuleSISWire.openSlots 1 (bitsOf z) = some 0 := tree_slots (enc z) 0
  rw [← ModuleSISWire.witness_exact,witness_bits]
  unfold framedWord
  split_ifs with h
  · constructor
    · intro held
      have raw : xs <+: bitList (word W xs) := prefix_bitList_word h.1
      rcases List.prefix_or_prefix_of_prefix raw held with prefixA | prefixB
      · exact ⟨held.length_le.trans_eq (length_bitList _), ModuleSISWire.complete_prefix h.2 complete prefixA⟩
      · exact ⟨held.length_le.trans_eq (length_bitList _), (ModuleSISWire.complete_prefix complete h.2 prefixB).symm⟩
    · rintro ⟨fits,same⟩
      rw [same]
      exact holds_word fits
  · constructor
    · exact fun held => (not_holds_allOnes z held).elim
    · rintro ⟨fits,same⟩
      rw [same] at h
      exact (h ⟨fits,complete⟩).elim

def solverReply {T : Type} (encoded : Input → T → List Bool) {W : ℕ} (q : BitVec W) (r : T) :=
  ((ModuleSISWire.readMatrix (bitList q)).map fun (a,_) => framedWord W (encoded a r)).getD (.allOnes W)

theorem solver_reply_bits {T : Type} (encoded : Input → T → List Bool) {W : ℕ}
    {q : BitVec W} {a : Input} (valid : IsQuery q a) (r : T) :
    bitList (solverReply encoded q r) = ModuleSISWire.replyBits W (encoded a r) := by
  obtain ⟨tail, reads⟩ := read_matrix_query valid
  simp only [solverReply, reads, Option.map_some, Option.getD_some, framed_bits]

private theorem slots_forest {xs : List Bool} {n : ℕ} (complete : ModuleSISWire.openSlots n xs = some 0) :
    ∃ ts : List BinaryTree, ts.length = n ∧ ts.flatMap BinaryTree.prefixCode = xs := by
  induction xs generalizing n with
  | nil =>
    exact ⟨[], (Option.some.inj complete).symm, rfl⟩
  | cons b xs ih =>
    cases n with
    | zero => contradiction
    | succ n =>
      cases b with
      | false =>
        obtain ⟨ts, size, bits⟩ := ih (n := n) complete
        exact ⟨.nil :: ts, congrArg Nat.succ size, congrArg (false :: ·) bits⟩
      | true =>
        obtain ⟨ts, size, bits⟩ := ih (n := n+2) complete
        rcases ts with _ | ⟨a, _ | ⟨b,ts⟩⟩ <;> simp_all
        exact ⟨.cons a b :: ts, by simp [*], by simp [BinaryTree.prefixCode, List.append_assoc, bits]⟩

theorem framed_string_short (W : ℕ) (xs : List Bool) :
    (ModuleSISWire.replyString W xs).length ≤ W ∧
      (ModuleSISWire.replyString W xs = [] ∨ ∃ v : BinaryTree, ModuleSISWire.replyString W xs = bitsOf v) := by
  unfold ModuleSISWire.replyString
  split_ifs with h
  · obtain ⟨ts, size, bits⟩ := slots_forest h.2
    obtain ⟨v, rfl⟩ := List.length_eq_one_iff.mp size
    exact ⟨h.1, .inr ⟨v, by change xs = v.prefixCode; simpa using bits.symm⟩⟩
  · simp

theorem pad_framed_string (W : ℕ) (xs : List Bool) :
    StringOracle.pad W (ModuleSISWire.replyString W xs) = framedWord W xs := by
  unfold ModuleSISWire.replyString framedWord
  split_ifs with h
  · have nonempty : xs ≠ [] := by rintro rfl; exact (by decide : ¬ ModuleSISWire.openSlots 1 [] = some 0) h.2
    simp [StringOracle.pad, nonempty]
  · rfl

def solverStringReply {T : Type} (W : ℕ) (encoded : Input → T → List Bool) (s : List Bool) (r : T) :=
  ((ModuleSISWire.readMatrix s).map fun (a,_) => ModuleSISWire.replyString W (encoded a r)).getD []

private theorem string_matrix_reply {T : Type} (W : ℕ) (encoded : Input → T → List Bool) (a : Input) (r : T) :
    solverStringReply W encoded (bitsOf a) r = ModuleSISWire.replyString W (encoded a r) := by
  have reads := ModuleSISWire.matrix_tail a []
  simp only [List.append_nil, matrix_bits] at reads
  simp only [solverStringReply, reads, Option.map_some, Option.getD_some]

theorem string_reply_bits {T : Type} (encoded : Input → T → List Bool) {W : ℕ} {q : BitVec W}
    {a : Input} (valid : IsQuery q a) (r : T) :
    bitList (StringOracle.pad W (solverStringReply W encoded (StringOracle.spell q) r)) =
      ModuleSISWire.replyBits W (encoded a r) := by
  have held : bitsOf a <+: bitList q := by
    rw [valid.2]
    exact prefix_bitList_word valid.1
  have spelt : StringOracle.spell q = bitsOf a := congrArg BinaryTree.prefixCode (BinaryTree.parse_eq_of_prefix held)
  rw [spelt, string_matrix_reply, pad_framed_string, framed_bits]

noncomputable def solverStrings {T : Type} (W : ℕ) (coins : PMF T) (encoded : Input → T → List Bool) :
    StringOracle := fun _ s => coins.map (solverStringReply W encoded s)

theorem solver_strings_obey {T : Type} (W : ℕ) (coins : PMF T) (encoded : Input → T → List Bool) :
    (solverStrings W coins encoded).Obeys W (RandomFunction.spec (ModuleSISWire.answerOracle coins encoded)) := by
  constructor
  · intro history s answer possible
    obtain ⟨r, _, rfl⟩ := (PMF.mem_support_map_iff ..).1 possible
    unfold solverStringReply
    cases ModuleSISWire.readMatrix s with
    | none => simp
    | some p => exact framed_string_short W (encoded p.1 r)
  · intro history a
    refine ⟨_, Set.mem_singleton _, fun y fits => ?_⟩
    change (coins.map _) (bitsOf y) = (coins.map _) (some y)
    rw [PMF.map_apply, PMF.map_apply]
    apply tsum_congr
    intro r
    simp only [string_matrix_reply]
    have complete := tree_slots (enc y) 0
    change ModuleSISWire.openSlots 1 (bitsOf y) = some 0 at complete
    have nonempty : bitsOf y ≠ [] := by
      intro empty
      rw [empty] at complete
      contradiction
    have same : bitsOf y = ModuleSISWire.replyString W (encoded a r) ↔
        some y = ModuleSISWire.readWitness columns 64 (encoded a r) := by
      rw [eq_comm (a := some y), read_answer]
      unfold ModuleSISWire.replyString
      split_ifs with h
      · exact eq_comm
      · exact iff_of_false nonempty (fun eqn => h (eqn ▸ ⟨fits,complete⟩))
    by_cases h : some y = ModuleSISWire.readWitness columns 64 (encoded a r) <;> simp only [same, h, ite_true, ite_false]

theorem solver_work_by_reply {T : Type} [Fintype T] {W : ℕ} (encoded : Input → T → List Bool)
    (q : BitVec W) (work : T → ℕ) (next : BitVec W → ℕ) :
    ∑ r, (work r + next (solverReply encoded q r)) =
      ∑ y : BitVec W, ((∑ r ∈ Finset.univ.filter (fun r => solverReply encoded q r = y), work r) +
        (Finset.univ.filter (fun r => solverReply encoded q r = y)).card * next y) := by
  simp only [Finset.sum_add_distrib, Finset.sum_fiberwise]
  congr 1
  simpa [Finset.sum_const, nsmul_eq_mul] using
    (Finset.sum_fiberwise' Finset.univ (solverReply encoded q) next).symm

theorem holds_encoded_reply (W : ℕ) (xs : List Bool) (z : Witness) :
    Holds (writeAns W (ModuleSISWire.readWitness columns 64 xs)) z ↔
      ModuleSISWire.witnessWidth z ≤ W ∧ xs = ModuleSISWire.witness z := by
  rw [holds_writeAns,ModuleSISWire.read_witness,← witness_bits,ModuleSISWire.witness_exact]

theorem encoded_words_obey {T : Type} (coins : PMF T) (encoded : Input → T → List Bool) (W : ℕ) :
    Obeys (fun _ q => coins.map fun r => writeAns W
      (ModuleSISWire.readWitness columns 64 (encoded (readQuery q) r)))
      (RandomFunction.spec (ModuleSISWire.answerOracle coins encoded)) := by
  have obeys := RandomFunction.obeys_onWords (W := W)
    (𝒪 := (ModuleSISWire.answerOracle coins encoded : RandomFunction Input fun _ => Witness))
  convert obeys using 1
  funext t q
  exact (PMF.map_comp (fun r => ModuleSISWire.readWitness columns 64 (encoded (readQuery q) r)) coins (writeAns W)).symm

theorem solver_replies_obey {T : Type} (coins : PMF T) (encoded : Input → T → List Bool) (W : ℕ) :
    Obeys (fun _ (q : BitVec W) => coins.map (solverReply encoded q))
      (RandomFunction.spec (ModuleSISWire.answerOracle coins encoded)) := by
  intro t q a valid
  obtain ⟨tail,reads⟩ := read_matrix_query valid
  obtain ⟨μ,member,law⟩ := encoded_words_obey coins encoded W t q a valid
  refine ⟨μ,member,fun y fits => ?_⟩
  have original := law y fits
  rw [PMF.toOuterMeasure_map_apply] at original ⊢
  rw [← original]
  apply congrArg _
  ext r
  change Holds (solverReply encoded q r) y ↔ Holds (writeAns W _) y
  simp only [solverReply,reads,Option.map_some,Option.getD_some,valid.read,holds_framed,holds_encoded_reply]

theorem parameter_at_100_bits :
    2^19 + ⌈1 / (1 / 2^100 : ℚ)⌉₊ = (2^19 + 2^100 : ℕ) := by norm_num

theorem reduction : ∃ P : PolyOracleProgram, ∀ (δ : ℚ) (o : Oracle), 0 < δ → δ ≤ 1 →
    (∀ ν, Uniform ν → δ ≤ success ν o) →
    SolvesWith P (2^19 + ⌈1 / δ⌉₊) ((64 : ℕ),(17 : ℕ),(2^19 : ℕ),v1Modulus,(2^73 : ℕ),δ) o
      ⟨fun B => HasIndependentColumns B ∧ IsModuleLattice 64 B, (target δ).IsSolution⟩ (1 - 2⁻¹ ^ 1088) := by
  obtain ⟨s,hs⟩ := exists_modules
  refine ⟨s.oalg,?_⟩
  intro δ o positive atMostOne wins
  have call := hs.1 6 17 (2^19) v1Modulus (2^73) δ o (by decide) (by decide)
    Params.v1_prime.isPrimePow (by decide) positive atMostOne
    (by convert reduction_modulus using 1; norm_num [cMod]) (by
      have h := wins (uniformLaw Input) (PMF.uniformOfFintype_apply (α := Input))
      change (δ : ℝ) ≤ (uniformLaw Input |>.bind fun a =>
        (o a).map (⟨a, ·⟩ : _ → Σ _ : Input, Option Witness)).prob
          {pair | ∃ z ∈ pair.2, (QL.P02.ModuleSIS 64 17 columns v1Modulus √squaredRadius).IsSolution pair.1 z}
      simpa only [success, event, QL.P02.ModuleSIS, solution, polynomial, squaredRadius,
        Nat.cast_pow, Nat.cast_ofNat, Negacyclic.ofCoefficients, Negacyclic.zeta, PMF.prob] using h)
  intro basis admissible
  exact call.2 basis admissible.1 admissible.2

theorem encoded_reduction : ∃ P : PolyOracleProgram, ∀ (width : ℕ) (coins : PMF (Fin width → Bool)) (encoded : Input → (Fin width → Bool) → List Bool)
    (δ : ℚ), let o := ModuleSISWire.answerOracle coins encoded
    0 < δ → δ ≤ 1 → (∀ ν, Uniform ν → δ ≤ success ν o) →
    SolvesWith P (columns + ⌈1 / δ⌉₊) ((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ) o
      ⟨fun B => HasIndependentColumns B ∧ IsModuleLattice 64 B, (target δ).IsSolution⟩ (1 - 2⁻¹ ^ 1088) := by
  obtain ⟨P,h⟩ := reduction
  exact ⟨P,fun _ coins encoded δ => h δ (ModuleSISWire.answerOracle coins encoded)⟩

theorem encoded_word_reduction : ∃ P : PolyOracleProgram, ∀ {T : Type} (coins : PMF T)
    (encoded : Input → T → List Bool) (δ : ℚ), 0 < δ → δ ≤ 1 →
    (∀ ν, Uniform ν → δ ≤ success ν (ModuleSISWire.answerOracle coins encoded)) →
    ∀ B : RatMatrix dimension dimension, HasIndependentColumns B → IsModuleLattice 64 B →
    ∀ κ input, Gives κ input (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B) →
    let u := columns + ⌈1 / δ⌉₊
    let W := P.width κ u
    ∃ μ, 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ ∧ ∀ y,
      P.prob u input (fun _ (q : BitVec W) => coins.map (solverReply encoded q)) (Says ·.out y) = μ (some y) := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro T coins encoded δ pos small wins B basis moduleB κ input given
  have run := bound δ _ pos small wins B ⟨basis,moduleB⟩
  exact run.output κ input given _ (solver_replies_obey coins encoded _)

open Crypto QL.Machine in
theorem metered_word_reduction : ∃ P : PolyOracleProgram, ∀ {T : Type} (coins : PMF T)
    (encoded : Input → T → List Bool) (δ : ℚ), 0 < δ → δ ≤ 1 →
    (∀ ν, Uniform ν → δ ≤ success ν (ModuleSISWire.answerOracle coins encoded)) →
    ∀ B : RatMatrix dimension dimension, HasIndependentColumns B → IsModuleLattice 64 B →
    ∀ κ input, Gives κ input (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B) →
    let u := columns + ⌈1 / δ⌉₊
    let W := P.width κ u
    ∀ work : BitVec W → T → ℕ,
    let joint := fun (q : BitVec W) => coins.map fun r => (solverReply encoded q r, work q r)
    let K : AnswerLaw W := fun _ q => (joint q).map Prod.fst
    (∃ μ, 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ ∧ ∀ y,
      P.prob u input K (Says ·.out y) = μ (some y)) ∧
    P.prob u input K (fun result =>
      result.side.base.log.length ≤ P.time κ u ∧
      ∀ e ∈ result.side.base.log, ∃ a : Input,
        bitList e.1 = ModuleSISWire.matrix a ++ List.replicate (W - bitSize a) false ∧
        ∀ r, bitList (solverReply encoded e.1 r) = ModuleSISWire.replyBits W (encoded a r)) = 1 := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro T coins encoded δ pos small wins B basis moduleB κ input given u W work joint K
  have run := bound δ _ pos small wins B ⟨basis,moduleB⟩
  have law : K = fun _ q => coins.map (solverReply encoded q) := by
    funext t q
    exact PMF.map_comp _ _ _
  have obeys : Obeys K (RandomFunction.spec (ModuleSISWire.answerOracle coins encoded)) :=
    law.symm ▸ solver_replies_obey coins encoded W
  refine ⟨run.output κ input given K obeys, ?_⟩
  have halts := run.halts κ input given
  have count := QL.Expand.prob_length (K := K) (m := W) halts
  have valid := run.calls κ input given K obeys
  have both := QL.Expand.prob_inf (K := K) (m := W)
    (A := fun log => log.length ≤ P.time κ u)
    (B := QueriesIn (fun l : List Input => (l.length : ℕ∞) ≤ ⊤ ∧ ∀ y ∈ l, (⊤ : Input → Prop) y))
    halts count valid
  refine QL.Tape.prob_eq_one_of_imp both ?_
  rintro result ⟨length, matrices, paired, _⟩
  refine ⟨length, ?_⟩
  intro e member
  obtain ⟨a, _, query⟩ := forall₂_mem_left paired member
  exact ⟨a, matrix_query_tape query, solver_reply_bits encoded query⟩

section AdaptiveWork

open Crypto Crypto.Comp Crypto.Quantum ITree QL.Tape
open scoped ENNReal

variable {W : ℕ} {T : Type} [Fintype T]

noncomputable def solverStep (coins : PMF T) (encoded : Input → T → List Bool)
    (work : BitVec W → T → ℕ) : FnT (effSig (oracleAndCoin W).qsig) (Seen (oracleAndCoin W))
  | ⟨.call (some none), q⟩, f, (x, ψ) =>
      ∑ r, coins r * ((work q r : ℝ≥0∞) +
        f (solverReply encoded q r) (⟨some none, q, solverReply encoded q r⟩ :: x, ψ))
  | e, f, μ => drawn (AnswerLaw.law (fun _ q => coins.map (solverReply encoded q))) e f μ

theorem solver_step_zero (coins : PMF T) (encoded : Input → T → List Bool) :
    solverStep (W := W) coins encoded (fun _ _ => 0) =
      drawn (AnswerLaw.law (fun _ q => coins.map (solverReply encoded q))) := by
  funext ⟨e,q⟩ f μ
  cases e with
  | call o =>
    rcases o with _ | (_ | no)
    · rfl
    · obtain ⟨x, ψ⟩ := μ
      change (∑ r, coins r * ((0 : ℕ) + f _ _)) =
        ∑ a, (coins.map (solverReply encoded q)) a * f a (⟨some none,q,a⟩ :: x, ψ)
      simp only [Nat.cast_zero, zero_add, PMF.map_apply, tsum_fintype, Finset.sum_mul]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro r _
      rw [Finset.sum_eq_single (solverReply encoded q r)]
      · simp
      · intro a _ ne
        simp [ne]
      · simp
    · exact no.elim
  | _ => rfl

private def matrixCall : Eff (Adjoin (Adjoin Empty)) Empty → ℕ
  | .call (some none) => 1
  | _ => 0

def matrixCallSteps (W : ℕ) := 2 * words W + 2

def matrixCallLimit (P : PolyOracleProgram) (κ u : ℕ) :=
  (P.time κ u - startCost(P.prog, [κ,u])) / matrixCallSteps (P.width κ u)

private theorem matrix_trace_steps (es : Trace (oracleAndCoin W).qsig) :
    Trace.weight matrixCall es * matrixCallSteps W ≤
      Trace.weight (Eff.charge ((oracleAndCoin W).qsig.callSteps + (oracleAndCoin W).prices)) es := by
  induction es with
  | nil => simp
  | cons event es ih =>
    obtain ⟨e,q,a⟩ := event
    simp only [Trace.weight_cons, Nat.add_mul]
    apply Nat.add_le_add _ ih
    cases e with
    | call o =>
      rcases o with _ | (_ | no)
      · simp [matrixCall]
      · change 1 * (2 * words W + 2) ≤ (words W + words W + 1) + 1
        omega
      · exact no.elim
    | _ => simp [matrixCall]

private theorem matrix_calls_within (P : PolyOracleProgram) (κ u : ℕ) (input : List Word)
    (halts : HaltsWith (oracleAndCoin (P.width κ u)) P.prog [κ,u] (P.time κ u) input) :
    (P.prog.tree (oracleAndCoin (P.width κ u)).qsig 0 0 (.start [κ,u] input) (P.time κ u)).Within
      (fun e _ => matrixCall e) (matrixCallLimit P κ u) := by
  have timely := (haltsWith_iff.1 halts).2
  apply within_of_all
  refine timely.of_path fun es l path => ?_
  apply (Nat.le_div_iff_mul_le (by unfold matrixCallSteps; omega)).2
  have calls := matrix_trace_steps es
  rw [Trace.weight_charge_add] at calls
  have io := Prog.weight_callSteps_le path
  have time := timely.path path
  omega

private theorem exchange_steps (es : Trace (oracleAndCoin W).qsig) :
    let tr : Transcript (oracleAndCoin W) := (Trace.exchanges es).reverse
    tr.base.log.length * matrixCallSteps W + tr.log.length * 3 =
      Trace.weight (Eff.charge ((oracleAndCoin W).qsig.callSteps + (oracleAndCoin W).prices)) es := by
  let cost := Eff.charge ((oracleAndCoin W).qsig.callSteps + (oracleAndCoin W).prices)
  have coin : cost (.call none) = 3 := by
    change words 0 + words 64 + 1 + 1 = 3
    norm_num [words, wordBits]
  have matrix : cost (.call (some none)) = matrixCallSteps W := by
    change words W + words W + 1 + 1 = 2 * words W + 2
    omega
  change _ = Trace.weight cost es
  induction es with
  | nil => simp [Trace.exchanges, Transcript.base, Transcript.log]
  | cons event es ih =>
    obtain ⟨e,q,a⟩ := event
    dsimp only at ih ⊢
    rw [Trace.weight_cons, ← ih]
    cases e with
    | call o =>
      rcases o with _ | (_ | no)
      · rw [coin]
        simp [Trace.exchanges, Transcript.base, Transcript.log]
        omega
      · rw [matrix]
        simp [Trace.exchanges, Transcript.base, Transcript.log, Nat.add_mul]
        omega
      · exact no.elim
    | qcall no | idle no => exact no.elim
    | _ => simp [cost, Eff.charge, Trace.exchanges]

theorem reduction_run_resources (P : PolyOracleProgram) (κ u : ℕ) (input : List Word)
    (halts : HaltsWith (oracleAndCoin (P.width κ u)) P.prog [κ,u] (P.time κ u) input) :
    let W := P.width κ u
    ∀ (O : Crypto.Oracle (oracleAndCoin W)) r, r ∈ runsWith P.prog [κ,u] (P.time κ u) input O W →
      r.halted ∧ r.space ≤ r.cost ∧ r.cost ≤ P.time κ u ∧
        startCost(P.prog, [κ,u]) + r.side.base.log.length * matrixCallSteps W +
          r.side.log.length * 3 ≤ r.cost := by
  intro W O r member
  have halted := (haltsWith_iff.1 halts).2
  obtain ⟨h, time⟩ := (forall_runsWith_iff (Φ := fun _ k _ => k ≤ P.time κ u)).2
    (halted.mono fun _ _ ht => ⟨ht, ht⟩) O r member
  obtain ⟨es,l,path,out,cost,space,side⟩ := path_of_halted member h
  have footprint := Prog.space_le_of_path_tree path
  have start := Prog.fp_start [κ,u] input
  have io := Prog.weight_callSteps_le path
  have eqn := exchange_steps es
  rw [Trace.weight_charge_add] at eqn
  refine ⟨h, ?_, time, ?_⟩
  · omega
  · dsimp only at eqn
    rw [← side, List.reverse_reverse] at eqn
    omega

private theorem prob_one_on_runs (P : PolyOracleProgram) (κ u : ℕ) (input : List Word)
    (halts : HaltsWith (oracleAndCoin (P.width κ u)) P.prog [κ,u] (P.time κ u) input)
    (K : AnswerLaw (P.width κ u)) {event : RunOutcome (oracleAndCoin (P.width κ u)) (P.width κ u) → Prop}
    (sure : ∀ O r, r ∈ runsWith P.prog [κ,u] (P.time κ u) input O (P.width κ u) → event r) :
    P.prob u input K event = 1 := by
  classical
  unfold PolyOracleProgram.prob OracleLaw.prob
  conv_rhs => rw [← mean_const (K := K.law) (m := P.width κ u) halts 1]
  simp only [OracleLaw.mean_classical halts.1]
  congr 1
  funext t
  congr 1
  exact iSup_congr fun O => iSup_congr fun r => iSup_congr fun hr => by simp [sure O r hr]

private theorem step_work_le (coins : PMF T) (encoded : Input → T → List Bool)
    (work : BitVec W → T → ℕ) (U : ℝ≥0∞) (bounded : ∀ q, ∑ r, coins r * work q r ≤ U)
    (e : Eff (Adjoin (Adjoin Empty)) Empty) (q : (oracleAndCoin W).qsig.effects.In e)
    (f : (oracleAndCoin W).qsig.effects.Out e → Seen (oracleAndCoin W) → ℝ≥0∞)
    (μ : Seen (oracleAndCoin W)) (rest : ℝ≥0∞) (future : ∀ a ν, f a ν ≤ rest) :
    solverStep coins encoded work ⟨e,q⟩ f μ ≤ U * matrixCall e + rest := by
  by_cases matrix : e = .call (some none)
  · subst e
    rcases μ with ⟨x, ψ⟩
    simp only [solverStep, mul_add, Finset.sum_add_distrib]
    have mass : ∑ r, coins r = 1 := (tsum_fintype _).symm.trans coins.tsum_coe
    change _ ≤ U * (1 : ℕ) + rest
    rw [Nat.cast_one, mul_one]
    refine add_le_add (bounded q) ?_
    calc _ ≤ ∑ r, coins r * rest := Finset.sum_le_sum fun r _ => mul_le_mul_right (future _ _) _
         _ = rest := by rw [← Finset.sum_mul, mass, one_mul]
  · have eqn : solverStep coins encoded work ⟨e,q⟩ f μ =
        drawn (AnswerLaw.law (fun _ (q : BitVec W) => coins.map (solverReply encoded q))) ⟨e,q⟩ f μ := by
      cases e with
      | call o => rcases o with _ | (_ | no) <;> first | rfl | contradiction
      | _ => rfl
    rw [eqn]
    obtain ⟨ι, _, p, a, ν, mass, _, value⟩ := averages_drawn (K := AnswerLaw.law
      (fun _ (q : BitVec W) => coins.map (solverReply encoded q))) e q μ
    rw [value]
    calc _ ≤ ∑ i, p i * rest := Finset.sum_le_sum fun i _ => mul_le_mul_right (future _ _) _
         _ ≤ rest := by rw [← Finset.sum_mul]; exact mul_le_of_le_one_left' mass
         _ ≤ _ := le_add_left le_rfl

private theorem tree_work_le {α : Type} (coins : PMF T) (encoded : Input → T → List Bool)
    (work : BitVec W → T → ℕ) (U : ℝ≥0∞) (bounded : ∀ q, ∑ r, coins r * work q r ≤ U)
    (tree : Comp (oracleAndCoin W).qsig α) (fuel : ℕ)
    (timed : tree.Within (fun e _ => matrixCall e) fuel)
    (μ : Seen (oracleAndCoin W)) :
    val (solverStep coins encoded work) tree (fun _ _ => 0) μ ≤ U * fuel := by
  induction tree generalizing fuel μ with
  | done => exact zero_le
  | ask e q k ih =>
    let price := matrixCall e
    refine (step_work_le coins encoded work U bounded e q _ μ (U * (fuel - price : ℕ))
      (fun a ν => ih a _ (timed.2 a) ν)).trans ?_
    rw [← mul_add, ← Nat.cast_add, Nat.add_sub_of_le timed.1]

theorem solver_adaptive_work (P : PolyOracleProgram) (κ u : ℕ) (input : List Word)
    (halts : HaltsWith (oracleAndCoin (P.width κ u)) P.prog [κ,u] (P.time κ u) input)
    (coins : PMF T) (encoded : Input → T → List Bool) (work : BitVec (P.width κ u) → T → ℕ)
    (U : ℝ≥0∞) (bounded : ∀ q, ∑ r, coins r * work q r ≤ U) :
    val (solverStep coins encoded work)
      (P.prog.tree (oracleAndCoin (P.width κ u)).qsig 0 0 (.start [κ,u] input) (P.time κ u))
      (fun _ _ => 0) (Seen.start _ 0) ≤ U * matrixCallLimit P κ u := by
  exact tree_work_le coins encoded work U bounded _ _ (matrix_calls_within P κ u input halts) _

open Classical in
noncomputable def queryWork {T : Type} (work : Input → ℕ → T → ℕ) (q : BitVec W) (r : T) :=
  if ∃ a : Input, IsQuery q a then work (readQuery q) (W - bitSize (readQuery q : Input)) r else 0

theorem valid_query_work {T : Type} (work : Input → ℕ → T → ℕ) {q : BitVec W} {a : Input}
    (valid : IsQuery q a) (r : T) : queryWork work q r = work a (W - bitSize a) r := by
  simp only [queryWork, ite_eq_left (Exists.intro a valid), valid.read]

private theorem uniform_query_work (bits U : ℕ) (work : Input → ℕ → (Fin bits → Bool) → ℕ)
    (bounded : ∀ a j, j ≤ W → ∑ r, work a j r ≤ U * 2^bits) (q : BitVec W) :
    ∑ r, PMF.uniformOfFintype (Fin bits → Bool) r * queryWork work q r ≤ (U : ℝ≥0∞) := by
  classical
  by_cases valid : ∃ a : Input, IsQuery q a
  · obtain ⟨a, valid⟩ := valid
    simp only [PMF.uniformOfFintype_apply, valid_query_work work valid, ← Finset.mul_sum,
      ← Nat.cast_sum, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool]
    have eqn : ((2^bits : ℕ) : ℝ≥0∞)⁻¹ * (U * ((2^bits : ℕ) : ℝ≥0∞)) = U := by
      rw [mul_left_comm, ENNReal.inv_mul_cancel (by positivity) (by simp), mul_one]
    refine le_trans ?_ eqn.le
    apply mul_le_mul_right
    exact_mod_cast bounded a _ (Nat.sub_le _ _)
  · simp [queryWork, valid]

theorem reduction_tape_work : ∃ P : PolyOracleProgram, ∀ (bits : ℕ)
    (encoded : Input → (Fin bits → Bool) → List Bool) (δ : ℚ), 0 < δ → δ ≤ 1 →
    let coins := PMF.uniformOfFintype (Fin bits → Bool)
    (∀ ν, Uniform ν → δ ≤ success ν (ModuleSISWire.answerOracle coins encoded)) →
    ∀ B : RatMatrix dimension dimension, HasIndependentColumns B → IsModuleLattice 64 B →
    ∀ κ input, Gives κ input (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B) →
    let u := columns + ⌈1 / δ⌉₊
    let W := P.width κ u
    HaltsWith (oracleAndCoin W) P.prog [κ,u] (P.time κ u) input ∧
    (∃ μ, 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ ∧ ∀ y,
      P.prob u input (fun _ (q : BitVec W) => coins.map (solverReply encoded q)) (Says ·.out y) = μ (some y)) ∧
    ∀ (work : Input → ℕ → (Fin bits → Bool) → ℕ) (U : ℕ),
      (∀ a j, j ≤ W → ∑ r, work a j r ≤ U * 2^bits) →
      val (solverStep coins encoded (queryWork work))
        (P.prog.tree (oracleAndCoin W).qsig 0 0 (.start [κ,u] input) (P.time κ u))
        (fun _ _ => 0) (Seen.start _ 0) ≤ (U : ℝ≥0∞) * matrixCallLimit P κ u := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro bits encoded δ pos small coins wins B basis moduleB κ input given u W
  have run := bound δ _ pos small wins B ⟨basis,moduleB⟩
  refine ⟨run.halts κ input given, run.output κ input given _ (solver_replies_obey coins encoded W), ?_⟩
  intro work U bounded
  exact solver_adaptive_work P κ u input (run.halts κ input given) coins encoded _ U
    (uniform_query_work bits U work bounded)

section TapeVolume

open Cryptography

private def CoversTape (cells : Finset ℤ) (t : ℤ → Option Bool) :=
  ∀ z, t z ≠ none → z ∈ cells

private theorem query_length_le {cells : Finset ℤ} {t : ℤ → Option Bool} (covers : CoversTape cells t) :
    (Turing.string t).length ≤ cells.card := by
  classical
  unfold Turing.string
  split
  · rename_i blank
    let n := Nat.find blank
    let positions := (Finset.range n).image (fun i : ℕ => (i : ℤ))
    have subset : positions ⊆ cells := by
      intro z hz
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.1 hz
      exact covers _ (Nat.find_min blank (Finset.mem_range.1 hi))
    have count : positions.card = n := by
      rw [Finset.card_image_of_injective _ Nat.cast_injective, Finset.card_range]
    apply (List.length_filterMap_le ..).trans
    rw [List.length_range]
    exact count.symm.le.trans (Finset.card_le_card subset)
  · simp

private theorem step_query_cells {k : ℕ} {Q : Type} (M : OracleTuring k Q) (state : Q)
    (tapes : Fin (k+3) → ℤ → Option Bool) (cells : Finset ℤ) (covers : CoversTape cells (tapes 2)) :
    ∃ next : Finset ℤ, CoversTape next ((M.step (.inl state, tapes)).2 2) ∧ next.card ≤ cells.card + 1 := by
  let entry := (M.next state (fun i => tapes i 0)).2 2
  refine ⟨(insert 0 cells).image (fun z => z - (entry.2 : ℤ)), ?_,
    Finset.card_image_le.trans (Finset.card_insert_le ..)⟩
  intro z written
  refine Finset.mem_image.2 ⟨z + (entry.2 : ℤ), ?_, by simp⟩
  change Function.update (tapes 2) 0 entry.1 (z + (entry.2 : ℤ)) ≠ none at written
  by_cases atHead : z + (entry.2 : ℤ) = 0
  · simp [atHead]
  · exact Finset.mem_insert_of_mem (covers _ (by simpa [Function.update_of_ne atHead] using written))

private theorem answer_cells (a : BitSequence) :
    ∃ cells : Finset ℤ, CoversTape cells (Turing.tape a) ∧ cells.card ≤ a.length := by
  refine ⟨(Finset.range a.length).image (fun i : ℕ => (i : ℤ)), ?_,
    Finset.card_image_le.trans (Finset.card_range _).le⟩
  intro z symbol
  by_cases nonneg : 0 ≤ z
  · refine Finset.mem_image.2 ⟨z.toNat, Finset.mem_range.2 ?_, Int.toNat_of_nonneg nonneg⟩
    by_contra! past
    simp [Turing.tape, nonneg, List.getElem?_eq_none past] at symbol
  · simp [Turing.tape, nonneg] at symbol

abbrev StringExchanges := List (BitSequence × BitSequence)

def queryBits (log : StringExchanges) := (log.map fun e => e.1.length).sum
def answerBits (log : StringExchanges) := (log.map fun e => e.2.length).sum

open private QL.OracleTuring.Lists QL.OracleTuring.cell QL.OracleTuring.string_cell from QL.Consistency.Turing.Program

theorem stack_query (p : QL.OracleTuring.Lists) :
    ModuleSISWire.queryStackPrefix p.2 = Turing.string (QL.OracleTuring.cell p) :=
  (QL.OracleTuring.string_cell p).symm

open private QL.OracleTuring.move QL.OracleTuring.cell_move QL.OracleTuring.cell_holding from QL.Consistency.Turing.Program

theorem stack_answer (a : BitSequence) : QL.OracleTuring.cell ([], a.map some) = Turing.tape a :=
  QL.OracleTuring.cell_holding a

theorem outer_step_cells {k : ℕ} {Q : Type} (M : OracleTuring k Q) (q : Q)
    (p : Fin (k+3) → ModuleSISWire.TapePair) :
    let after := ModuleSISWire.outerStep M.next q p
    (after.1, fun i => QL.OracleTuring.cell (after.2 i)) =
      M.step (.inl q, fun i => QL.OracleTuring.cell (p i)) := by
  have head (i) : QL.OracleTuring.cell (p i) 0 = ModuleSISWire.tapeHead (p i) := by
    simp [QL.OracleTuring.cell, ModuleSISWire.tapeHead, List.head?_eq_getElem?]
  have move (t : ModuleSISWire.TapePair) (s : Option Bool) (d : SignType) :
      ModuleSISWire.moveTape t (s,d) = QL.OracleTuring.move t (s,d) := by cases d <;> rfl
  simp only [ModuleSISWire.outerStep, Turing.step, head, Prod.mk.injEq, true_and]
  funext i
  rw [← Prod.eta ((M.next q _).2 i), move, QL.OracleTuring.cell_move]

theorem outer_prefix_cells {k : ℕ} {Q : Type} (M : OracleTuring k Q) (steps : ℕ)
    (s : Q ⊕ Bool) (p : Fin (k+3) → ModuleSISWire.TapePair) (out)
    (run : ModuleSISWire.ordinaryPrefix M.next steps (s,p) = some out) :
    (out.1, fun i => QL.OracleTuring.cell (out.2 i)) =
      M.step^[steps] (s, fun i => QL.OracleTuring.cell (p i)) := by
  induction steps generalizing s p with
  | zero => cases Option.some.inj run; rfl
  | succ n ih =>
    cases s with
    | inr => contradiction
    | inl q =>
      rw [Function.iterate_succ_apply, ← outer_step_cells M q p]
      exact ih _ _ run

private def nextQueryStacks {k : ℕ} {Q : Type} (M : OracleTuring k Q) (q : Q)
    (ts : Fin (k+3) → ℤ → Option Bool) (p : QL.OracleTuring.Lists) :=
  let entry := (M.next q fun i => ts i 0).2 2
  QL.OracleTuring.move p (entry.1, entry.2)

theorem next_query_cells {k : ℕ} {Q : Type} (M : OracleTuring k Q) (q : Q)
    (ts : Fin (k+3) → ℤ → Option Bool) (p : QL.OracleTuring.Lists)
    (represents : QL.OracleTuring.cell p = ts 2) :
    QL.OracleTuring.cell (nextQueryStacks M q ts p) = (M.step (.inl q,ts)).2 2 := by
  unfold nextQueryStacks
  rw [QL.OracleTuring.cell_move, represents]
  rfl

private theorem next_stack_size {k : ℕ} {Q : Type} (M : OracleTuring k Q) (q : Q)
    (ts : Fin (k+3) → ℤ → Option Bool) (p : QL.OracleTuring.Lists) :
    let n := nextQueryStacks M q ts p
    n.1.length + n.2.length ≤ p.1.length + p.2.length + 2 := by
  dsimp only [nextQueryStacks, QL.OracleTuring.move]
  split_ifs <;> simp <;> omega

noncomputable def replyTransferWork {k : ℕ} {Q : Type} (M : OracleTuring k Q) :
    ℕ → Turing.Configuration (k+3) Q Bool → QL.OracleTuring.Lists → StringExchanges → ℕ
  | fuel+1, (.inl q, ts), p, es =>
    replyTransferWork M fuel (M.step (.inl q,ts)) (nextQueryStacks M q ts p) es
  | fuel+1, (.inr false, ts), p, e :: es =>
    ModuleSISWire.replyTransferSteps p.1 ((p.2.dropWhile Option.isSome).tail) e.2 +
      replyTransferWork M fuel (.inl M.resume, Function.update ts 2 (Turing.tape e.2)) ([], e.2.map some) es
  | _, _, _, _ => 0

private theorem play_reply_work {k : ℕ} {Q : Type} (M : OracleTuring k Q) (K : StringOracle) (fuel : ℕ)
    (cfg : Turing.Configuration (k+3) Q Bool) (p : QL.OracleTuring.Lists)
    (log : StringExchanges) (z) (possible : z ∈ ((M.play fuel cfg).run K.logging log).support) :
    ∃ es : StringExchanges, z.2 = es.reverse ++ log ∧ replyTransferWork M fuel cfg p es ≤
      p.1.length + p.2.length + 2*fuel + es.length + 3*answerBits es := by
  induction fuel generalizing cfg p log with
  | zero =>
    obtain ⟨_ | (_ | _), ts⟩ := cfg <;>
      simp only [OracleTuring.play, Process.run_ret, PMF.mem_support_pure_iff] at possible <;>
      subst z <;> exact ⟨[], by simp, by simp [replyTransferWork]⟩
  | succ fuel ih =>
    obtain ⟨q | (_ | _), ts⟩ := cfg
    · obtain ⟨es, logEq, cost⟩ := ih (M.step (.inl q,ts)) (nextQueryStacks M q ts p) log possible
      have size := next_stack_size M q ts p
      exact ⟨es, logEq, by simp only [replyTransferWork]; dsimp only at size; omega⟩
    · simp only [OracleTuring.play, Process.run_ask, PMF.mem_support_bind_iff] at possible
      obtain ⟨r, sampled, branch⟩ := possible
      obtain ⟨a, _, rfl⟩ := (PMF.mem_support_map_iff ..).1 sampled
      obtain ⟨es, logEq, cost⟩ := ih _ ([], a.map some) _ branch
      let e := (Turing.string (ts 2), a)
      refine ⟨e::es, by simpa [e, List.append_assoc] using logEq, ?_⟩
      have suffix := (List.dropWhile_suffix (p := Option.isSome) (l := p.2)).length_le
      simp only [List.length_nil, List.length_map, Nat.zero_add] at cost
      simp only [replyTransferWork, e, ModuleSISWire.replyTransferSteps, List.length_tail, List.length_cons,
        answerBits, List.map_cons, List.sum_cons] at cost ⊢
      omega
    · simp only [OracleTuring.play, Process.run_ret, PMF.mem_support_pure_iff] at possible
      subst z
      exact ⟨[], by simp, by simp [replyTransferWork]⟩

theorem tape_reply_work {k : ℕ} {Q : Type} (M : OracleTuring k Q) (K : StringOracle) (fuel : ℕ)
    (input coins : BitSequence) (z) (possible : z ∈ ((M.onTape fuel input coins).run K.logging []).support) :
    replyTransferWork M fuel (.inl M.start, fun i => Turing.tape (Turing.tapes input coins i))
      ([], []) z.2.reverse ≤ 2*fuel + z.2.length + 3*answerBits z.2 := by
  obtain ⟨es, eqn, cost⟩ := play_reply_work M K fuel _ ([], []) [] z possible
  simpa [eqn, answerBits] using cost

def queryTransferWork (log : StringExchanges) :=
  (log.map fun e => ModuleSISWire.queryTransferSteps e.1).sum

private theorem query_transfer_work (log : StringExchanges) :
    queryTransferWork log = 2 * (queryBits log + log.length) := by
  induction log with
  | nil => rfl
  | cons e log ih =>
    simp only [queryTransferWork, queryBits, List.map_cons, List.sum_cons, List.length_cons,
      ModuleSISWire.queryTransferSteps] at ih ⊢
    omega

private theorem play_volume {k : ℕ} {Q : Type} (M : OracleTuring k Q) (K : StringOracle) (fuel : ℕ)
    (cfg : Turing.Configuration (k+3) Q Bool) (cells : Finset ℤ) (covers : CoversTape cells (cfg.2 2))
    (log : StringExchanges) (z) (possible : z ∈ ((M.play fuel cfg).run K.logging log).support) :
    z.2.length ≤ log.length + fuel ∧
    (∀ e ∈ z.2, e ∈ log ∨ ∃ history, e.2 ∈ (K history e.1).support) ∧
    queryBits z.2 + z.2.length + answerBits log ≤
      queryBits log + log.length + cells.card + fuel + answerBits z.2 := by
  induction fuel generalizing cfg cells log with
  | zero =>
    obtain ⟨_ | (_ | _), ts⟩ := cfg <;>
      simp only [OracleTuring.play, Process.run_ret, PMF.mem_support_pure_iff] at possible <;>
      subst z <;> exact ⟨by simp, fun _ h => .inl h, by dsimp; omega⟩
  | succ fuel ih =>
    obtain ⟨q | (_ | _), ts⟩ := cfg
    · obtain ⟨next, holds, grows⟩ := step_query_cells M q ts cells covers
      obtain ⟨count, answers, remaining⟩ := ih (M.step (.inl q,ts)) next holds log possible
      exact ⟨by omega, answers, by omega⟩
    · simp only [OracleTuring.play, Process.run_ask, PMF.mem_support_bind_iff] at possible
      obtain ⟨r, sampled, branch⟩ := possible
      obtain ⟨a, drawn, rfl⟩ := (PMF.mem_support_map_iff ..).1 sampled
      obtain ⟨next, holds, size⟩ := answer_cells a
      have bound := query_length_le covers
      have updated : CoversTape next ((Function.update ts 2 (Turing.tape a)) 2) := by simpa using holds
      obtain ⟨count, answers, remaining⟩ := ih _ next updated _ branch
      refine ⟨by simp only [List.length_cons] at count; omega, ?_, ?_⟩
      · intro e member
        rcases answers e member with h | h
        · rcases List.mem_cons.1 h with rfl | prior
          exacts [.inr ⟨log, drawn⟩, .inl prior]
        · exact .inr h
      · simp only [queryBits, answerBits, List.map_cons, List.sum_cons, List.length_cons] at remaining ⊢
        dsimp only at bound remaining
        omega
    · simp only [OracleTuring.play, Process.run_ret, PMF.mem_support_pure_iff] at possible
      subst z
      exact ⟨by simp, fun _ h => .inl h, by dsimp; omega⟩

theorem string_tape_volume {k : ℕ} {Q : Type} (M : OracleTuring k Q) (K : StringOracle) {W : ℕ}
    (short : K.Short W) (fuel : ℕ)
    (input : BitSequence) (z) (possible : z ∈ (M.law fuel input K).support) :
    z.2.length ≤ fuel ∧ answerBits z.2 ≤ z.2.length * W ∧
      queryBits z.2 + answerBits z.2 + z.2.length ≤ fuel + 2 * answerBits z.2 ∧
      queryTransferWork z.2 ≤ 2 * (fuel + answerBits z.2) := by
  obtain ⟨r, _, run⟩ := (PMF.mem_support_bind_iff ..).1 possible
  have empty : CoversTape ∅ (Turing.tape (Turing.tapes (k := k+1) input r 2)) := by
    change CoversTape ∅ (Turing.tape ([] : List Bool))
    simp [CoversTape,Turing.tape]
  obtain ⟨count, replies, volume⟩ := play_volume M K fuel _ ∅ empty [] z run
  simp only [List.length_nil, Nat.zero_add] at count
  have bound : ∀ e ∈ z.2, e.2.length ≤ W := by
    intro e member
    obtain ⟨h, drawn⟩ := (replies e member).resolve_left (List.not_mem_nil)
    exact (short h e.1 e.2 drawn).1
  refine ⟨count, ?_, ?_⟩
  · calc answerBits z.2 ≤ (z.2.map fun _ => W).sum :=
          List.sum_le_sum bound
         _ = _ := by simp
  · rw [query_transfer_work]
    change queryBits z.2 + z.2.length + 0 ≤ 0 + 0 + 0 + fuel + answerBits z.2 at volume
    omega

end TapeVolume

section SolverCoins

open private QL.OracleTuring.cell from QL.Consistency.Turing.Program

open Cryptography

noncomputable def playWithCoins {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ}
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) :
    ℕ → Turing.Configuration (k+3) Q Bool → BitSequence → StringExchanges → Option BitSequence × StringExchanges
  | _, (.inr true, ts), _, log => (some (Turing.string (ts 0)), log)
  | 0, _, _, log => (none, log)
  | fuel+1, (.inl q, ts), pool, log => playWithCoins M reply fuel (M.step (.inl q,ts)) pool log
  | fuel+1, (.inr false, ts), pool, log =>
    let s := Turing.string (ts 2)
    let a := reply s (ModuleSISWire.solverCoinBlock bits pool)
    playWithCoins M reply fuel (.inl M.resume, Function.update ts 2 (Turing.tape a))
      (pool.drop bits) ((s,a)::log)

theorem play_stacks_eq {k bits : ℕ} {Q : Type} (M : OracleTuring k Q)
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (s : Q ⊕ Bool)
    (p : Fin (k+3) → ModuleSISWire.TapePair) (pool : BitSequence) (log : StringExchanges) :
    ModuleSISWire.playStacks M.next 0 2 M.resume reply fuel (s,p) pool log =
      playWithCoins M reply fuel (s, fun i => QL.OracleTuring.cell (p i)) pool log := by
  induction fuel generalizing s p pool log with
  | zero =>
    obtain q | (_ | _) := s <;> simp [ModuleSISWire.playStacks,playWithCoins,stack_query]
  | succ fuel ih =>
    obtain q | (_ | _) := s
    · simp only [ModuleSISWire.playStacks,playWithCoins, ← outer_step_cells M q p]
      exact ih _ _ _ _
    · simp only [ModuleSISWire.playStacks,playWithCoins,stack_query]
      rw [ih]
      congr 3
      funext i
      by_cases h : i = 2
      · subst i; simp [stack_answer]
      · simp [Function.update_of_ne h]
    · simp [ModuleSISWire.playStacks,playWithCoins,stack_query]

private theorem play_coins_law {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ}
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) (fuel blocks : ℕ) (enough : fuel ≤ blocks)
    (cfg : Turing.Configuration (k+3) Q Bool) (log : StringExchanges) :
    (Cryptography.coins (blocks*bits)).map (fun pool => playWithCoins M reply fuel cfg pool log) =
      ((M.play fuel cfg).run (StringOracle.logging fun _ s => (PMF.uniformOfFintype _).map (reply s)) log) := by
  induction fuel generalizing blocks cfg log with
  | zero =>
    obtain ⟨_ | (_ | _), ts⟩ := cfg <;> simp [playWithCoins, OracleTuring.play, Process.run_ret, PMF.map_const']
  | succ fuel ih =>
    obtain ⟨q | (_ | _), ts⟩ := cfg
    · exact ih blocks (by omega) (M.step (.inl q,ts)) log
    · obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : blocks ≠ 0)
      rw [show (n+1)*bits = bits + n*bits by rw [Nat.succ_mul, Nat.add_comm], coins_add, coins_eq_uniform bits]
      simp only [PMF.map_bind, PMF.bind_map, PMF.map_comp, OracleTuring.play, Process.run_ask,
        StringOracle.logging]
      apply congrArg (PMF.bind (PMF.uniformOfFintype (Fin bits → Bool)))
      funext r
      have block (tail : BitSequence) : ModuleSISWire.solverCoinBlock bits (List.ofFn r ++ tail) = r := by
        funext i
        simp [ModuleSISWire.solverCoinBlock, List.getElem?_append, i.isLt]
      simpa [PMF.map_map, Function.comp_def, playWithCoins, block, List.drop_append] using
        ih n (by omega) (.inl M.resume, Function.update ts 2 (Turing.tape (reply (Turing.string (ts 2)) r)))
          ((Turing.string (ts 2),reply (Turing.string (ts 2)) r)::log)
    · simp [OracleTuring.play, playWithCoins, Process.run_ret, PMF.map_const']

noncomputable def runWithCoins {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ}
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input pool : BitSequence) :=
  playWithCoins M reply fuel (.inl M.start, fun i => Turing.tape (Turing.tapes input (pool.take fuel) i))
    (pool.drop fuel) []

theorem solver_coin_law {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ} (W : ℕ)
    (encoded : Input → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input : BitSequence) :
    (Cryptography.coins (fuel + fuel*bits)).map (runWithCoins M (solverStringReply W encoded) fuel input) =
      M.law fuel input (solverStrings W (PMF.uniformOfFintype _) encoded) := by
  rw [coins_add, coins_eq_uniform fuel]
  simp only [PMF.map_bind, PMF.bind_map, OracleTuring.law, OracleTuring.party, Process.run_draw,
    coins_eq_uniform fuel]
  apply congrArg (PMF.bind (PMF.uniformOfFintype (Fin fuel → Bool)))
  funext r
  unfold solverStrings OracleTuring.onTape
  simpa [PMF.map_map, runWithCoins, Function.comp_def, solverStrings, List.drop_append, List.take_append] using
    play_coins_law M (solverStringReply W encoded) fuel fuel le_rfl
      (.inl M.start, fun i => Turing.tape (Turing.tapes input (List.ofFn r) i)) []

private theorem reverse_coins (n : ℕ) : (Cryptography.coins n).map List.reverse = Cryptography.coins n := by
  have reverse (r : Fin n → Bool) : (List.ofFn r).reverse = List.ofFn (fun i => r i.rev) := by
    apply List.ext_getElem
    · simp
    · intro i hi _
      simp [List.getElem_reverse, Fin.rev, Nat.sub_sub, Nat.add_comm]
  rw [coins_eq_uniform, PMF.map_map]
  simpa only [reverse, PMF.map_map] using congrArg (PMF.map List.ofFn)
    (PMF.map_uniform_injective (α := Bool) (@Fin.rev_injective n))

private theorem loader_coins (fuel bits : ℕ) :
    (Cryptography.coins (fuel*bits+fuel)).map (ModuleSISWire.splitMachineCoins fuel bits) =
      (Cryptography.coins fuel).bind fun r => (Cryptography.coins (fuel*bits)).map (r, ·) := by
  let m := fuel*bits
  calc
    _ = (Cryptography.coins m).bind fun s => (Cryptography.coins fuel).map fun r => (r,s.reverse) := by
      rw [coins_add, PMF.map_bind]
      apply PMF.bind_congr_support
      intro s hs
      rw [PMF.map_map]
      have size := length_of_mem_coins hs
      simp [ModuleSISWire.splitMachineCoins, size]
    _ = (Cryptography.coins fuel).bind fun r => (Cryptography.coins m).map fun s => (r,s.reverse) :=
      PMF.bind_comm (Cryptography.coins m) (Cryptography.coins fuel) (fun s r => PMF.pure (r,s.reverse))
    _ = _ := by
      apply congrArg (PMF.bind (Cryptography.coins fuel))
      funext r
      simpa only [PMF.map_map] using congrArg (PMF.map (r, ·)) (reverse_coins m)

noncomputable def runLoaded {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ}
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input raw : BitSequence) :=
  let tapes := ModuleSISWire.splitMachineCoins fuel bits raw
  playWithCoins M reply fuel (.inl M.start, fun i => Turing.tape (Turing.tapes input tapes.1 i)) tapes.2 []

theorem loaded_solver_law {k : ℕ} {Q : Type} (M : OracleTuring k Q) {bits : ℕ} (W : ℕ)
    (encoded : Input → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input : BitSequence) :
    (Cryptography.coins (fuel*bits+fuel)).map (runLoaded M (solverStringReply W encoded) fuel input) =
      M.law fuel input (solverStrings W (PMF.uniformOfFintype _) encoded) := by
  let execute := fun (tapes : BitSequence × BitSequence) => playWithCoins M (solverStringReply W encoded) fuel
    (.inl M.start, fun i => Turing.tape (Turing.tapes input tapes.1 i)) tapes.2 []
  change (Cryptography.coins _).map (execute ∘ ModuleSISWire.splitMachineCoins fuel bits) = _
  rw [← PMF.map_comp, loader_coins, PMF.map_bind]
  change _ = (Cryptography.coins fuel).bind _
  apply congrArg (PMF.bind (Cryptography.coins fuel))
  funext r
  rw [PMF.map_map]
  unfold OracleTuring.onTape solverStrings
  simpa only [execute] using play_coins_law M (solverStringReply W encoded) fuel fuel le_rfl
    (.inl M.start, fun i => Turing.tape (Turing.tapes input r i)) []

noncomputable def runStacks {k bits : ℕ} {Q : Type} (M : OracleTuring k Q)
    (reply : BitSequence → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input raw : BitSequence) :=
  ModuleSISWire.playLoaded M.next M.start M.resume reply fuel input raw

theorem stack_solver_law {k bits : ℕ} {Q : Type} (M : OracleTuring k Q) (W : ℕ)
    (encoded : Input → (Fin bits → Bool) → BitSequence) (fuel : ℕ) (input : BitSequence) :
    (Cryptography.coins (fuel*bits+fuel)).map (runStacks M (solverStringReply W encoded) fuel input) =
      M.law fuel input (solverStrings W (PMF.uniformOfFintype _) encoded) := by
  rw [← loaded_solver_law]
  congr 1
  funext raw
  simp only [runStacks, ModuleSISWire.playLoaded, ModuleSISWire.initialPairs, runLoaded, play_stacks_eq, stack_answer]

theorem stack_solver_paths {k bits : ℕ} {Q : Type} (M : OracleTuring k Q) (W : ℕ)
    (encoded : Input → (Fin bits → Bool) → BitSequence) (τ : ℕ) (input : BitSequence)
    (L : OracleClass Input (fun _ => Witness))
    (halts : ¬(M.party τ input).CanReturn (fun _ (a : BitSequence) => a.length ≤ W) none)
    (asks : M.Asks τ input W L (fun _ => True))
    (obeys : (solverStrings W (PMF.uniformOfFintype _) encoded).Obeys W L)
    (raw : BitSequence) (size : raw.length = τ*bits+τ) :
    let z := runStacks M (solverStringReply W encoded) τ input raw
    (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = ModuleSISWire.matrix a := by
  let K := solverStrings W (PMF.uniformOfFintype _) encoded
  let z := runStacks M (solverStringReply W encoded) τ input raw
  have hz : z ∈ (M.law τ input K).support := by
    rw [← stack_solver_law]
    exact (PMF.mem_support_map_iff ..).2 ⟨raw,mem_support_coins.2 size,rfl⟩
  have within : (M.party τ input).Within (fun _ (a : BitSequence) => a.length ≤ W) K.logging [] := by
    apply Process.Within.of_arrives
    intro q history _ pair hp
    obtain ⟨a, ha, rfl⟩ := (PMF.mem_support_map_iff ..).1 hp
    exact (obeys.short history q _ ha).1
  constructor
  · cases h : z.1 with
    | none => exact False.elim (halts (h ▸ within.out hz))
    | some a => exact ⟨a,rfl⟩
  · obtain ⟨qs,eqs,_⟩ := asks K obeys z hz
    intro e mem
    have hm : e.1 ∈ qs.map bitsOf := eqs ▸ List.mem_map_of_mem (f := Prod.fst) mem
    obtain ⟨a,_,eq⟩ := List.mem_map.mp hm
    exact ⟨a,eq.symm.trans (matrix_bits a).symm⟩

end SolverCoins

theorem oracle_turing_reduction : ∃ (P : PolyOracleProgram) (k : ℕ) (Q : Type) (_ : Finite Q)
    (M : OracleTuring k Q) (d : ℕ), M.Simulates d P ∧
    ∀ (bits : ℕ) (encoded : Input → (Fin bits → Bool) → List Bool) (δ : ℚ), 0 < δ → δ ≤ 1 →
    let o := ModuleSISWire.answerOracle (PMF.uniformOfFintype (Fin bits → Bool)) encoded
    (∀ ν, Uniform ν → δ ≤ success ν o) →
    ∀ B : RatMatrix dimension dimension, HasIndependentColumns B → IsModuleLattice 64 B →
    let u := columns + ⌈1 / δ⌉₊
    let x := (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B)
    let W := P.width (wordsOf x).length u
    let args := (UnaryNumber.mk u, x)
    let L := RandomFunction.spec (o : RandomFunction Input fun _ => Witness)
    ∀ τ ≥ (bitSize args + 2)^d,
      M.Runs τ (bitsOf args) W L (fun μ => 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ) ∧
      M.Asks τ (bitsOf args) W L (fun _ => True) ∧
      let K := solverStrings W (PMF.uniformOfFintype (Fin bits → Bool)) encoded
      ModuleSISWire.readWidth P.widthExponent (bitsOf args) = some W ∧
      (∀ raw : List Bool, raw.length = τ*bits+τ →
        let z := runStacks M (solverStringReply W encoded) τ (bitsOf args) raw
        (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = ModuleSISWire.matrix a) ∧
      (Cryptography.coins (τ*bits + τ)).map (runStacks M (solverStringReply W encoded) τ (bitsOf args)) =
        M.law τ (bitsOf args) K ∧
      (Cryptography.coins (τ*bits + τ)).map (runLoaded M (solverStringReply W encoded) τ (bitsOf args)) =
        M.law τ (bitsOf args) K ∧
      (Cryptography.coins (τ + τ*bits)).map (runWithCoins M (solverStringReply W encoded) τ (bitsOf args)) =
        M.law τ (bitsOf args) K ∧
      (∃ μ, 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ ∧
        ∀ y, (M.law τ (bitsOf args) K).map (·.1) (some (bitsOf y)) = μ (some y)) ∧
      (∀ z ∈ (M.law τ (bitsOf args) K).support, z.2.length ≤ τ ∧
        answerBits z.2 ≤ z.2.length * W ∧
        queryBits z.2 + answerBits z.2 + z.2.length ≤ τ + 2 * answerBits z.2 ∧
        queryTransferWork z.2 ≤ 2 * (τ + answerBits z.2)) ∧
      ∀ r z, z ∈ ((M.onTape τ (bitsOf args) r).run K.logging []).support →
        replyTransferWork M τ (.inl M.start, fun i => Turing.tape (Turing.tapes (bitsOf args) r i))
          ([], []) z.2.reverse ≤ 2*τ + z.2.length + 3*answerBits z.2 := by
  obtain ⟨P, bound⟩ := reduction
  obtain ⟨k, Q, finite, M, d, sim⟩ := P.exists_simulates
  refine ⟨P, k, Q, finite, M, d, sim, ?_⟩
  intro bits encoded δ pos small o wins B basis moduleB u x W args L τ late
  have run := bound δ o pos small wins B ⟨basis,moduleB⟩
  obtain ⟨halts, queries⟩ := sim u x L _ _ _ run τ late
  exact ⟨halts, fun K obeys z hz => (queries K obeys z hz).imp fun _ h => ⟨h.1, trivial⟩,
    reduction_input_width P u x,
    stack_solver_paths M W encoded τ _ L halts.halts (fun K obeys z hz =>
      (queries K obeys z hz).imp fun _ h => ⟨h.1,trivial⟩) (solver_strings_obey W _ encoded),
    stack_solver_law M W encoded τ _, loaded_solver_law M W encoded τ _, solver_coin_law M W encoded τ _, halts.output _ (solver_strings_obey W _ encoded),
    string_tape_volume M _ (solver_strings_obey W _ encoded).1 τ _, tape_reply_work M _ τ _⟩

private theorem encoded_probability {Y : Type} [Enc Y] [Enc.Injective Y] (μ : PMF (Option Y))
    (raw : PMF (Option (List Bool))) (valid : Y → Prop)
    (law : ∀ y, raw (some (bitsOf y)) = μ (some y)) :
    raw.prob {out | ∃ y, out = some (bitsOf y) ∧ valid y} =
      μ.prob {out | ∃ y ∈ out, valid y} := by
  classical
  let f := Option.map (bitsOf : Y → List Bool)
  have inj : Function.Injective f := Option.map_injective bitsOf_injective
  let good : Set (Option (List Bool)) := {out | ∃ y, out = some (bitsOf y) ∧ valid y}
  have onGood : raw.prob good = (μ.map f).prob good := by
    rw [PMF.pr_eq_tsum_subtype,PMF.pr_eq_tsum_subtype]
    apply tsum_congr
    intro out
    obtain ⟨y,eq,_⟩ := out.2
    change (raw out.val).toReal = ((μ.map f) out.val).toReal
    rw [eq,law,← μ.map_apply_of_injective inj (some y)]
    rfl
  rw [onGood,PMF.pr_map]
  congr 1
  ext out
  cases out with
  | none => simp [f,good]
  | some y => simp [f,good,bitsOf_injective.eq_iff]

theorem physical_reduction_paths : ∃ (P : PolyOracleProgram) (k : ℕ) (Q : Type) (_ : Finite Q)
    (M : OracleTuring k Q) (d : ℕ), M.Simulates d P ∧
    ∀ (bits : ℕ) (encoded : Input → (Fin bits → Bool) → List Bool) (δ : ℚ), 0 < δ → δ ≤ 1 →
    ∀ coins : PMF (Fin bits → Bool), (∀ r, coins r = (2^bits : ℝ≥0∞)⁻¹) →
    let o := ModuleSISWire.answerOracle coins encoded
    (∀ ν, Uniform ν → δ ≤ success ν o) →
    ∀ B : RatMatrix dimension dimension, HasIndependentColumns B → IsModuleLattice 64 B →
    let u := columns + ⌈1 / δ⌉₊
    let x := (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B)
    ∀ τ ≥ (bitSize (UnaryNumber.mk u, x) + 2)^d,
      ModuleSISWire.MatrixPaths M.next M.start M.resume encoded P.widthExponent τ u (bitsOf x) ∧
      let run := ModuleSISWire.reductionRun M.next M.start M.resume encoded P.widthExponent τ u (bitsOf x)
      (∃ μ, 1 - 2⁻¹ ^ 1088 ≤ (target δ).wins B μ ∧
        ∀ y, ((Cryptography.coins (τ*bits+τ)).map (fun raw => (run raw).1)) (some (bitsOf y)) = μ (some y)) ∧
      1 - 2⁻¹ ^ 1088 ≤ ModuleSISWire.tapeSuccess (fun raw : Fin (τ*bits+τ) → Bool =>
        ∃ y, (run (List.ofFn raw)).1 = some (bitsOf y) ∧ (target δ).IsSolution B y) := by
  obtain ⟨P,k,Q,finite,M,d,sim,go⟩ := oracle_turing_reduction
  refine ⟨P,k,Q,finite,M,d,sim,?_⟩
  intro bits encoded δ pos small coins fair o wins B basis moduleB u x τ late
  have eqCoins : coins = PMF.uniformOfFintype (Fin bits → Bool) := by
    ext r
    simp [fair,PMF.uniformOfFintype_apply]
  change ∀ ν, Uniform ν → δ ≤ success ν (ModuleSISWire.answerOracle coins encoded) at wins
  rw [eqCoins] at wins
  obtain ⟨_,_,width,paths,law,_,_,⟨μ,win,output⟩,_⟩ := go bits encoded δ pos small wins B basis moduleB τ late
  have sameWidth : 64*(ModuleSISWire.widthBase u (bitsOf x))^P.widthExponent = P.width (wordsOf x).length u := by
    apply Option.some.inj
    rw [← ModuleSISWire.read_width,reduction_input_bits]
    exact width
  have eqRun : ModuleSISWire.reductionRun M.next M.start M.resume encoded P.widthExponent τ u (bitsOf x) =
      runStacks M (solverStringReply (P.width (wordsOf x).length u) encoded) τ (bitsOf (UnaryNumber.mk u,x)) := by
    funext raw
    unfold ModuleSISWire.reductionRun
    rw [sameWidth,reduction_input_bits]
    rfl
  constructor
  · intro raw size
    rw [eqRun]
    exact paths raw size
  · let run := ModuleSISWire.reductionRun M.next M.start M.resume encoded P.widthExponent τ u (bitsOf x)
    have points (y) : ((Cryptography.coins (τ*bits+τ)).map (fun raw => (run raw).1)) (some (bitsOf y)) = μ (some y) := by
      dsimp only [run]
      rw [eqRun]
      rw [← law,PMF.map_map] at output
      exact output y
    refine ⟨⟨μ,win,points⟩,?_⟩
    have prob := encoded_probability μ _ ((target δ).IsSolution B) points
    rw [Cryptography.coins_eq_uniform,PMF.pr_map,PMF.pr_map,PMF.pr_uniform_natCard] at prob
    apply win.trans_eq
    have two : Nat.card Bool = 2 := by simp
    simp only [Nat.card_fun,Nat.card_fin,two,Nat.cast_pow,Nat.cast_ofNat] at prob
    exact prob.symm


abbrev ValidBasis := {B : RatMatrix dimension dimension // HasIndependentColumns B ∧ IsModuleLattice 64 B}

noncomputable def basisTask (d : ℕ) (δ : ℚ) : ModuleSISWire.BasisTask ValidBasis where
  payload B := bitsOf (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B.val)
  fuel B := (bitSize (UnaryNumber.mk (columns + ⌈1 / δ⌉₊),
    (((64 : ℕ),(17 : ℕ),columns,v1Modulus,squaredRadius,δ),B.val)) + 2)^d
  valid B out := ∃ y, out = bitsOf y ∧ (target δ).IsSolution B.val y

theorem basis_transfer : ∃ (P : PolyOracleProgram) (k : ℕ) (Q : Type) (_ : Finite Q)
    (M : OracleTuring k Q) (d : ℕ), M.Simulates d P ∧ ∀ δ : ℚ, 0 < δ → δ ≤ 1 →
    ModuleSISWire.BasisTransfer (basisTask d δ) δ M.next M.start M.resume P.widthExponent := by
  obtain ⟨P,k,Q,finite,M,d,sim,run⟩ := physical_reduction_paths
  refine ⟨P,k,Q,finite,M,d,sim,?_⟩
  intro δ pos small bits solver coins fair succeeds B
  obtain ⟨paths,_,wins⟩ := run bits solver δ pos small coins fair succeeds B.val B.property.1 B.property.2 _ le_rfl
  refine ⟨paths,wins.trans (ModuleSISWire.tapeSuccess_mono ?_)⟩
  intro raw ⟨y,out,valid⟩
  exact ⟨bitsOf y,out,y,rfl,valid⟩

end AdaptiveWork

theorem shortest_output {δ : ℚ} {B : RatMatrix dimension dimension} {v}
    (basis : HasIndependentColumns B) (valid : (target δ).IsSolution B v) :
    ∃ i, (SVP dimension (factor δ)).IsSolution B (v i) := by
  obtain ⟨i, shortest⟩ := Finite.exists_min (fun j => ‖toSpace (v j)‖)
  exact ⟨i, svp_of_minima basis valid.1 i shortest⟩

/-- Paper 2, Definition 1.2 and Theorem 10.2. The same output solves module-lattice
SIVP and contains an approximate shortest vector. -/
theorem sivp_reduction : ∃ P : PolyOracleProgram, ∀ (δ : ℚ) (o : Oracle), 0 < δ → δ ≤ 1 →
    (∀ ν, Uniform ν → δ ≤ success ν o) →
    SolvesWith P (2^19 + ⌈1 / δ⌉₊) ((64 : ℕ),(17 : ℕ),(2^19 : ℕ),v1Modulus,(2^73 : ℕ),δ) o
      ⟨fun B => HasIndependentColumns B ∧ IsModuleLattice 64 B,
        fun B v => (SIVP dimension (factor δ)).IsSolution B v ∧
          ∃ i, (SVP dimension (factor δ)).IsSolution B (v i)⟩ (1 - 2⁻¹ ^ 1088) := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro δ o pos le wins B admissible
  have run := bound δ o pos le wins B admissible
  refine ⟨run.halts, run.total, run.calls, ?_⟩
  intro κ input enc oracle obeys
  obtain ⟨law, probability, output⟩ := run.output κ input enc oracle obeys
  refine ⟨law, probability.trans ?_, output⟩
  apply PMF.pr_mono
  rintro _ ⟨v,member,hv⟩
  exact ⟨v, member, sivp_of_minima (by unfold factor; positivity) admissible.1 hv.1, shortest_output admissible.1 hv⟩

theorem factor_at_100_bits : (2 : ℝ)^53 < factor (1 / 2^100) ∧ factor (1 / 2^100) < (2 : ℝ)^54 := by
  let x : ℝ := 1088 * 2^19 / (1 / 2^100)
  have lower : 128 ≤ logb 2 x := by
    calc (128 : ℝ) = logb 2 ((2 : ℝ)^128) := by rw [logb_pow]; norm_num [logb_self_eq_one]
         _ ≤ _ := logb_le_logb_of_le (by norm_num) (by norm_num) (by norm_num [x])
  have upper : logb 2 x ≤ 130 := by
    calc _ ≤ logb 2 ((2 : ℝ)^130) := logb_le_logb_of_le (by norm_num) (by norm_num [x]) (by norm_num [x])
         _ = _ := by rw [logb_pow]; norm_num [logb_self_eq_one]
  have low : (2:ℝ)^45 < √((2:ℝ)^73 * (1088 * logb 2 x)) :=
    Real.lt_sqrt_of_sq_lt (by linarith)
  have high : √((2:ℝ)^73 * (1088 * logb 2 x)) < (2:ℝ)^46 :=
    (Real.sqrt_lt' (by positivity)).mpr (by linarith)
  have eqn : factor (1 / 2^100) = 256 * √((2:ℝ)^73 * (1088 * logb 2 x)) := by
    rw [Real.sqrt_mul (by positivity), ← mul_assoc]
    simp only [factor,cMod,squaredRadius,dimension,columns,x,Nat.cast_ofNat,Nat.cast_pow,
      Rat.cast_div,Rat.cast_one,Rat.cast_pow,Rat.cast_ofNat]
  rw [eqn]
  constructor <;> linarith

/-- A failure of the reduction program on its worst-case task bounds uniform Module-SIS success. -/
theorem below_of_hardness : ∃ P : PolyOracleProgram, ∀ (δ : ℚ) (o : Oracle), 0 < δ → δ ≤ 1 →
    ¬ SolvesWith P (2^19 + ⌈1 / δ⌉₊) ((64 : ℕ),(17 : ℕ),(2^19 : ℕ),v1Modulus,(2^73 : ℕ),δ) o
      ⟨fun B => HasIndependentColumns B ∧ IsModuleLattice 64 B, (target δ).IsSolution⟩ (1 - 2⁻¹ ^ 1088) →
    success (uniformLaw Input) o < δ := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro δ o positive atMostOne hard
  by_contra! wins
  apply hard (bound δ o positive atMostOne ?_)
  intro ν uniform
  have eqLaw : ν = uniformLaw Input := PMF.ext fun a =>
    (uniform a).trans (PMF.uniformOfFintype_apply a).symm
  rwa [eqLaw]

open Crypto QL.Machine in
/-- Paper 2, Theorem 10.2. Random bits include the reducer’s coin words and the fair tape
in `KeyOracle.msis_oracle_bits` for each matrix call. -/
theorem reduction_calls : ∃ P : PolyOracleProgram, ∀ (δ : ℚ) (o : Oracle), 0 < δ → δ ≤ 1 →
    (∀ ν, Uniform ν → δ ≤ success ν o) →
    let u := 2^19 + ⌈1 / δ⌉₊
    let args := ((64 : ℕ),(17 : ℕ),(2^19 : ℕ),v1Modulus,(2^73 : ℕ),δ)
    SolvesWith P u args o
      ⟨fun B => HasIndependentColumns B ∧ IsModuleLattice 64 B, (target δ).IsSolution⟩ (1 - 2⁻¹ ^ 1088) ∧
    ∀ (B : RatMatrix dimension dimension), HasIndependentColumns B → IsModuleLattice 64 B →
      ∀ κ input, Gives κ input (args,B) → ∀ K : AnswerLaw (P.width κ u),
        ∀ (b q : ℕ), let tape := 256 + (b + q*5376)
        P.prob u input K (fun r => r.side.base.log.length ≤ matrixCallLimit P κ u ∧
          r.side.base.log.length * tape + 64 * r.side.log.length ≤
            matrixCallLimit P κ u * tape + 64 * ((P.time κ u - startCost(P.prog, [κ,u]) -
              r.side.base.log.length * matrixCallSteps (P.width κ u)) / 3)) = 1 := by
  obtain ⟨P, bound⟩ := reduction
  refine ⟨P, ?_⟩
  intro δ o positive small wins
  have solves := bound δ o positive small wins
  refine ⟨solves, ?_⟩
  intro B basis moduleB κ input enc K b q
  let u := 2^19 + ⌈1 / δ⌉₊
  have halts := (solves B ⟨basis,moduleB⟩).halts κ input enc
  apply prob_one_on_runs P κ u input halts
  intro O r member
  obtain ⟨_, _, time, paid⟩ := reduction_run_resources P κ u input halts O r member
  have budget := paid.trans time
  have matrices : r.side.base.log.length ≤ matrixCallLimit P κ u := by
    apply (Nat.le_div_iff_mul_le (by unfold matrixCallSteps; omega)).2
    omega
  refine ⟨matrices, Nat.add_le_add (Nat.mul_le_mul_right _ matrices) (Nat.mul_le_mul_left 64 ?_)⟩
  apply (Nat.le_div_iff_mul_le (by decide : 0 < 3)).2
  change r.side.log.length * 3 ≤ P.time κ u - startCost(P.prog, [κ,u]) -
    r.side.base.log.length * matrixCallSteps (P.width κ u)
  omega


theorem witness_bitSize (z : Witness) : bitSize z = ModuleSISWire.witnessWidth z := by
  rw [bitSize,← witness_bits,ModuleSISWire.witness_exact]

/-- info: 'PGL.Paper2V1.encoded_words_obey' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms encoded_words_obey

/-- info: 'PGL.Paper2V1.encoded_word_reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms encoded_word_reduction

/-- info: 'PGL.Paper2V1.metered_word_reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms metered_word_reduction

/-- info: 'PGL.Paper2V1.solver_step_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms solver_step_zero

/-- info: 'PGL.Paper2V1.reduction_run_resources' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reduction_run_resources

/-- info: 'PGL.Paper2V1.string_reply_bits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms string_reply_bits

/-- info: 'PGL.Paper2V1.basis_transfer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms basis_transfer

/-- info: 'PGL.Paper2V1.physical_reduction_paths' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms physical_reduction_paths

/-- info: 'PGL.Paper2V1.oracle_turing_reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms oracle_turing_reduction

/-- info: 'PGL.Paper2V1.reduction_tape_work' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reduction_tape_work

/-- info: 'PGL.Paper2V1.encoded_reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms encoded_reduction

/-- info: 'PGL.Paper2V1.witness_bitSize' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms witness_bitSize

/-- info: 'PGL.Paper2V1.reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reduction
/-- info: 'PGL.Paper2V1.below_of_hardness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms below_of_hardness
/-- info: 'PGL.Paper2V1.sivp_reduction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sivp_reduction
/-- info: 'PGL.Paper2V1.factor_at_100_bits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms factor_at_100_bits
/-- info: 'PGL.Paper2V1.reduction_calls' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reduction_calls
end PGL.Paper2V1
