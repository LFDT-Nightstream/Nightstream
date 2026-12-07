import ProtogaLattice.Implementation.IVC.Compiler.Dimensions.Equations
import ProtogaLattice.Proofs.Compiler.Metadata.Encoding

/-!
# Reading and validating the four binary dimension fields of a CCS source
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.DimensionReader

open Turing Protocols.IVC.ByteSubroutine
open Dimensions (Field Carry)
open CellReader (Byte digits)
abbrev Stack := Option Field
abbrev Reg := Dimensions.Reg ⊕ Option Byte

inductive Label | header (field : Field) | compare (c : Carry) | result | erase (ok : Bool)
  deriving DecidableEq, Fintype

def call : Call Stack Carry Dimensions.Reg Stack Label Reg where
  stack := id
  localStack := some
  local_iff := by simp
  label := .compare
  resume := .result
  state := Sum.inl
  localState := Sum.elim id (fun _ _ => none)
  local_state := fun _ => rfl

def byte : Reg → Option Byte := Sum.elim (fun _ => none) id

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => .inr none) (.goto fun _ => l)

def compare (complete : Bool) : Code Stack Label Reg :=
  .load (fun _ => .inl fun _ => none) (.goto fun _ => .compare { Dimensions.initial with matched := complete })

def after : Field → Code Stack Label Reg
  | .rows => jump (.header .cols)
  | .cols => jump (.header .advice)
  | .advice => jump (.header .count)
  | .count => compare true

def machine : FinTM2 where
  K := Stack
  k₀ := none
  k₁ := none
  Γ _ := Byte
  Λ := Label
  main := .header .rows
  σ := Reg
  initialState := .inr none
  m
    | .header i => .pop none (fun _ c => .inr c) <| .branch (fun s => (byte s).isNone)
      (compare false) <| .branch (fun s => byte s == some 44) (after i)
        (.push (some i) (fun s => (byte s).getD 0) (jump (.header i)))
    | .compare c => call.code (Dimensions.machine.m c)
    | .result => .pop none (fun _ c => .inr c) (.branch (fun s => byte s == some 1)
      (jump (.erase true)) (jump (.erase false)))
    | .erase ok => .pop none (fun _ c => .inr c) (.branch (fun s => (byte s).isSome)
      (jump (.erase ok)) (.push none (fun _ => if ok then 1 else 0) (.load (fun _ => .inr none) .halt)))

def cfg (l : Label) (s : Reg) (xs : Field → List Byte) (tail : List Byte) : machine.Cfg :=
  ⟨some l,s,Dimensions.memory xs tail⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

theorem step_then {a b d : machine.Cfg} {n : ℕ} (one : machine.step a = some b) (rest : Steps n b d) :
    Steps (n+1) a d := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [one]

def store (xs : Field → List Byte) (i : Field) (ds : List Byte) :=
  Function.update xs i (ds.reverse ++ xs i)

def nextCfg (i : Field) (xs : Field → List Byte) (tail : List Byte) : machine.Cfg :=
  match i with
  | .rows => cfg (.header .cols) (.inr none) xs tail
  | .cols => cfg (.header .advice) (.inr none) xs tail
  | .advice => cfg (.header .count) (.inr none) xs tail
  | .count => cfg (.compare Dimensions.initial) (.inl fun _ => none) xs tail

theorem set_mem (xs : Field → List Byte) (i : Field) (tail fresh : List Byte) :
    Function.update (Dimensions.memory xs tail) (some i) fresh =
      Dimensions.memory (Function.update xs i fresh) tail := by
  funext k
  cases k with
  | none => rfl
  | some j => by_cases same : j = i <;> simp [Dimensions.memory, same]

theorem read_header (i : Field) (ds : List Byte) (safe : 44 ∉ ds) (xs : Field → List Byte)
    (tail : List Byte) : Steps (ds.length+1) (cfg (.header i) (.inr none) xs (ds ++ 44::tail))
      (nextCfg i (store xs i ds) tail) := by
  induction ds generalizing xs with
  | nil =>
    have eq : store xs i [] = xs := by simp [store]
    rw [eq]
    apply step_then (rest := (rfl : Steps 0 _ _))
    cases i <;> simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, byte, jump, after, compare,
      nextCfg, Dimensions.memory, Dimensions.initial]
    all_goals congr 2; funext k; cases k <;> rfl
  | cons d ds ih =>
    have nd : (d == 44) = false := beq_eq_false_iff_ne.mpr fun eq => safe (by simp [eq])
    let fresh := Function.update xs i (d :: xs i)
    apply step_then (b := cfg (.header i) (.inr none) fresh (ds ++ 44::tail))
    · have popMem : Function.update (Dimensions.memory xs (d::(ds++44::tail))) none (ds++44::tail) =
          Dimensions.memory xs (ds++44::tail) := by funext k; cases k <;> rfl
      change some (TM2.stepAux (machine.m _) _ _) = _
      simp only [machine, TM2.stepAux, byte, Dimensions.memory, List.cons_append, List.head?_cons,
        List.tail_cons, Option.isNone_some, Bool.cond_false, Stack, Sum.elim_inr, id_eq,
        Option.some_beq_some, nd, jump, Option.getD_some]
      exact congrArg (fun mem => some (⟨some (.header i), .inr none, mem⟩ : machine.Cfg))
        (popMem ▸ set_mem xs i (ds++44::tail) (d::xs i))
    · have eq : store fresh i ds = store xs i (d::ds) := by
        simp [store, fresh, List.append_assoc, Function.update_idem]
      rw [← eq]
      exact ih (fun h => safe (List.mem_cons_of_mem _ h)) fresh

theorem append_steps {a b d : machine.Cfg} {m n : ℕ} (p : Steps m a b) (q : Steps n b d) :
    Steps (m+n) a d := by
  unfold Steps at *
  rw [Nat.add_comm, Function.iterate_add_apply, p, q]

def blank : Field → List Byte := fun _ => []

theorem erase_steps (tail : List Byte) (ok : Bool) :
    Steps (tail.length + 1) (cfg (.erase ok) (.inr none) blank tail)
      (haltList machine [if ok then (1 : Byte) else (0 : Byte)]) := by
  induction tail with
  | nil =>
    apply step_then (rest := (rfl : Steps 0 _ _))
    cases ok <;> simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, byte, Dimensions.memory, haltList]
    all_goals congr 2; funext k; cases k <;> rfl
  | cons d ds ih =>
    apply step_then (b := cfg (.erase ok) (.inr none) blank ds) _ ih
    simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, byte, jump, Dimensions.memory]
    congr 2; funext k; cases k <;> rfl

theorem result_steps (tail : List Byte) (ok : Bool) :
    Steps (tail.length + 2) (cfg .result (.inl fun _ => none) blank ((if ok then 1 else 0)::tail))
      (haltList machine [if ok then (1 : Byte) else (0 : Byte)]) := by
  apply step_then (b := cfg (.erase ok) (.inr none) blank tail) _ (erase_steps tail ok)
  cases ok <;> simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, byte, jump, Dimensions.memory]
  all_goals congr 2; funext k; cases k <;> rfl

def test (complete : Bool) (xs : Field → List Byte) : Bool :=
  decide (Dimensions.accepts { Dimensions.initial with matched := complete } (fun i => RowCompare.lowValue (xs i)))

theorem compare_steps (complete : Bool) (xs : Field → List Byte) (tail : List Byte) :
    ∃ n ≤ Dimensions.width xs + tail.length + 3,
      Steps n (cfg (.compare {Dimensions.initial with matched := complete}) (.inl fun _ => none) xs tail)
        (haltList machine [if test complete xs then (1 : Byte) else (0 : Byte)]) := by
  let c : Carry := { Dimensions.initial with matched := complete }
  obtain ⟨n, limit, run⟩ := Dimensions.checked c (fun _ => none) xs tail
  have lift := call.run (fun _ => []) Dimensions.machine.m machine.m (fun _ => rfl) n run
  have start : call.config (fun _ => []) (Dimensions.cfg c (fun _ => none) xs tail) =
      cfg (.compare c) (.inl fun _ => none) xs tail := rfl
  have finish (v : List Byte) : call.config (fun _ => []) (haltList Dimensions.machine v) =
      cfg .result (.inl fun _ => none) blank v := by
    unfold Call.config cfg haltList blank
    congr 1
    funext k
    cases k <;> rfl
  erw [start, finish] at lift
  by_cases h : Dimensions.accepts c (fun i => RowCompare.lowValue (xs i))
  · erw [ite_eq_left h] at lift
    have b : test complete xs = true := decide_eq_true h
    rw [b]
    exact ⟨n + (tail.length + 2), by omega, append_steps lift (result_steps tail true)⟩
  · erw [ite_eq_right h] at lift
    have b : test complete xs = false := decide_eq_false h
    rw [b]
    exact ⟨n + (tail.length + 2), by omega, append_steps lift (result_steps tail false)⟩

theorem emptyHeader (i : Field) (xs : Field → List Byte) :
    machine.step (cfg (.header i) (.inr none) xs []) =
      some (cfg (.compare {Dimensions.initial with matched := false}) (.inl fun _ => none) xs []) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, byte, compare, Dimensions.memory]
  congr 2; funext k; cases k <;> rfl

def headerMatches (r k : ℕ) : List ℕ → Bool
  | a :: n :: _ => decide (4*n + 10 = r ∧ a+n+9 = k)
  | _ => false

def staged (r k a n : List Byte) : Field → List Byte
  | .rows => r | .cols => k | .advice => a | .count => n

theorem staged_width (r k a n : List Byte) : Dimensions.width (staged r k a n) =
    r.length + k.length + a.length + n.length := rfl

theorem test_false (xs : Field → List Byte) : test false xs = false := by simp [test, Dimensions.accepts]

theorem test_staged (r k a n : ℕ) :
    test true (staged (digits r).reverse (digits k).reverse (digits a).reverse (digits n).reverse) =
      decide (4*n+10 = r ∧ a+n+9 = k) := by
  simp [test, Dimensions.accepts, Dimensions.initial, staged, RowCompare.lowValue_reverse, binaryValue_digits]

theorem bits_len (n : ℕ) (ws : List ℕ) :
    (bits (n :: ws)).length = (digits n).length + 1 + (bits ws).length := by
  rw [ShapeMatrix.bits_cons, List.length_append, MatrixReader.word_length]

theorem header_word (i : Field) (n : ℕ) (ws : List ℕ) (xs : Field → List Byte) :
    Steps ((digits n).length+1) (cfg (.header i) (.inr none) xs (bits (n::ws)))
      (nextCfg i (store xs i (digits n)) (bits ws)) := by
  simpa only [ShapeMatrix.bits_cons, MatrixReader.word, List.append_assoc, List.singleton_append] using
    read_header i (digits n) (CellReader.comma_not_mem n) xs (bits ws)

theorem read_time (r k : ℕ) (ws : List ℕ) :
    Nonempty (TM2OutputsInTime machine (bits (r::k::ws)) (some [if headerMatches r k ws then (1 : Byte) else (0 : Byte)])
      (3*(bits (r::k::ws)).length + 8)) := by
  let x₁ := store blank .rows (digits r)
  let x₂ := store x₁ .cols (digits k)
  have first := append_steps (header_word .rows r (k::ws) blank) (header_word .cols k ws x₁)
  have init : initList machine (bits (r::k::ws)) = cfg (.header .rows) (.inr none) blank (bits (r::k::ws)) := by
    unfold cfg initList
    congr 1
    funext j
    cases j <;> rfl
  have pref : Steps ((digits r).length+1 + ((digits k).length+1))
      (initList machine (bits (r::k::ws))) (cfg (.header .advice) (.inr none) x₂ (bits ws)) := init ▸ first
  cases ws with
  | nil =>
    obtain ⟨n, hn, run⟩ := compare_steps false x₂ []
    rw [test_false] at run
    have done := append_steps pref (step_then (emptyHeader .advice x₂) run)
    refine ⟨{ steps := _, evals_in_steps := done, steps_le_m := ?_ }⟩
    simp [Dimensions.width,x₂,x₁,store,blank,Function.update] at hn
    simp only [bits_len]
    omega
  | cons a ws =>
    let x₃ := store x₂ .advice (digits a)
    have adv := append_steps pref (header_word .advice a ws x₂)
    cases ws with
    | nil =>
      obtain ⟨n, hn, run⟩ := compare_steps false x₃ []
      rw [test_false] at run
      have done := append_steps adv (step_then (emptyHeader .count x₃) run)
      refine ⟨{ steps := _, evals_in_steps := done, steps_le_m := ?_ }⟩
      simp [Dimensions.width,x₃,x₂,x₁,store,blank,Function.update] at hn
      simp only [bits_len]
      omega
    | cons n tail =>
      let x₄ := store x₃ .count (digits n)
      have all := append_steps adv (header_word .count n tail x₃)
      obtain ⟨m, hm, run⟩ := compare_steps true x₄ (bits tail)
      have xs : x₄ = staged (digits r).reverse (digits k).reverse (digits a).reverse (digits n).reverse := by
        funext i; cases i <;> simp [x₄,x₃,x₂,x₁,store,blank,Function.update,staged]
      rw [xs, test_staged] at run
      rw [xs, staged_width] at hm
      have done := append_steps all (xs ▸ run)
      refine ⟨{ steps := _, evals_in_steps := done, steps_le_m := ?_ }⟩
      simp only [List.length_reverse] at hm
      simp only [bits_len]
      omega

def program : Protocols.IVC.BytePipeline.Program Stack Label Reg :=
  ⟨none, .header .rows, .inr none, machine.m⟩

theorem program_run (r k : ℕ) (ws : List ℕ) :
    Nonempty (TM2OutputsInTime program.tm (bits (r::k::ws))
      (some [if headerMatches r k ws then (1 : Byte) else (0 : Byte)]) (3*(bits (r::k::ws)).length+8)) :=
  read_time r k ws

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.DimensionReader
