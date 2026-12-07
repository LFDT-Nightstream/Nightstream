import ProtogaLattice.Proofs.Compiler.Shape.Bytes

/-!
# Validating recovered source words and declared CCS dimensions (HyperNova Definition 12)
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Validation

def refs (bound : ℕ) (g : Gate) : Bool :=
  match g with
  | .constant _ => true
  | .add x y | .mul x y => decide (x < bound ∧ y < bound)

def finish (bound : ℕ) : List ℕ → Bool
  | [a,b,c,d] => decide (a < bound ∧ b < bound ∧ c < bound ∧ d < bound)
  | _ => false

def scan : (remaining bound : ℕ) → List ℕ → Bool
  | 0, bound, ws => finish bound ws
  | n+1, bound, ws => match Gate.read ws with
    | none => false
    | some (g, rest) => refs bound g && scan n (bound+1) rest

def check (m n : ℕ) : List ℕ → Bool
  | advice :: count :: ws => decide (9 + (advice + count) = n ∧ 4 * count + 10 = m) &&
    scan count (4 + advice) ws
  | _ => false

def ValidGates (limit : ℕ) (gs : List Gate) : Prop :=
  ∀ i : Fin gs.length, refs (limit+i.val) gs[i] = true

theorem valid_cons (limit : ℕ) (g : Gate) (gs : List Gate) :
    ValidGates limit (g::gs) ↔ refs limit g = true ∧ ValidGates (limit+1) gs := by
  constructor
  · intro h
    refine ⟨by simpa using h ⟨0, by simp⟩, ?_⟩
    intro i
    simpa [Nat.add_right_comm, Nat.add_assoc] using h i.succ
  · rintro ⟨head, tail⟩ i
    refine Fin.cases (by simpa using head) (fun j => ?_) i
    simpa [Nat.add_right_comm, Nat.add_assoc] using tail j

theorem scan_iff (n limit : ℕ) (ws : List ℕ) :
    scan n limit ws = true ↔ ∃ gs rest, Program.readGates n ws = some (gs,rest) ∧
      ValidGates limit gs ∧ finish (limit+n) rest = true := by
  induction n generalizing limit ws with
  | zero => simp [scan, Program.readGates, ValidGates]
  | succ n ih =>
    rw [scan]
    cases h : Gate.read ws with
    | none => simp [Program.readGates, h]
    | some pair =>
      obtain ⟨g, rest⟩ := pair
      simp only [Bool.and_eq_true, ih, Program.readGates, h, Option.bind_some, Option.bind_eq_bind]
      cases next : Program.readGates n rest with
      | none => simp
      | some p =>
        obtain ⟨gs, tail⟩ := p
        simp [valid_cons, Nat.add_right_comm, Nat.add_assoc, and_assoc]

theorem source_refs (p : Program) :
    p.WellFormed ↔ ValidGates (4+p.advice) p.gates ∧
      finish (4+p.advice+p.gates.length) (List.ofFn p.outputs) = true := by
  have h : (∀ j, p.outputs j < 4 + p.advice + p.gates.length) ↔
      finish (4+p.advice+p.gates.length) (List.ofFn p.outputs) = true := by
    simp only [List.ofFn_succ, List.ofFn_zero, finish, decide_eq_true_eq]
    constructor
    · exact fun H => ⟨H _,H _,H _,H _⟩
    · rintro ⟨a,b,c,d⟩ j
      fin_cases j <;> assumption
  rw [Program.WellFormed, h]
  apply and_congr_left'
  constructor <;> intro H i <;> specialize H i <;>
    cases e : p.gates[i] <;> simp_all [refs]

theorem check_canonical (m n : ℕ) (ws : List ℕ) :
    check m n ws = true ↔ ∃ p : Source, ws = p.val.words ∧ rows p.val = m ∧ columns p.val = n := by
  constructor
  · intro ok
    match ws with
    | advice :: count :: payload =>
      simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
      obtain ⟨⟨hn,hm⟩, h⟩ := ok
      obtain ⟨gs, rest, read, gates, outputs⟩ := (scan_iff _ _ _).mp h
      obtain ⟨len, words⟩ := Program.words_of_readGates read
      obtain ⟨a,b,c,d,rfl⟩ : ∃ a b c d, rest = [a,b,c,d] := by
        unfold finish at outputs
        split at outputs
        · exact ⟨_,_,_,_,rfl⟩
        · contradiction
      let p : Program := ⟨advice,gs,![a,b,c,d]⟩
      have wf : p.WellFormed := (source_refs p).mpr ⟨gates, by simpa [p,len,List.ofFn_succ] using outputs⟩
      refine ⟨⟨p,wf⟩, ?_, ?_, ?_⟩
      · simp [p, Program.words, List.ofFn_succ, len, words]
      · simpa [rows, p, len] using hm
      · simpa [columns_eq, p, len] using hn
    | [] | [_] => contradiction
  · rintro ⟨⟨p,wf⟩,rfl,rfl,rfl⟩
    obtain ⟨gates,outputs⟩ := (source_refs p).mp wf
    simp only [check, Program.words, List.cons_append, columns_eq, rows]
    exact (scan_iff _ _ _).mpr ⟨p.gates,List.ofFn p.outputs,Program.readGates_words _ _,gates,outputs⟩

/-- Upon success the original payload is already the canonical source representation. -/
theorem check_readShape (S : Shape) :
    (if check S.rows S.cols (shapeWords S) then 1 :: bits (shapeWords S) else [0]) =
      optionalBytes (fun p : Source => bits p.val.words) (readShape S) := by
  cases h : readShape S with
  | some p =>
    unfold readShape at h
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨u, read, h⟩ := h
    split at h <;> simp_all only [Option.some.injEq, reduceCtorEq]
    rename_i dims
    have canon := (Program.readSource_canonical _ _).mp read
    rw [ite_eq_left ((check_canonical _ _ _).mpr ⟨p,canon,dims.2,dims.1⟩), canon]
    rfl
  | none =>
    have fail : check S.rows S.cols (shapeWords S) ≠ true := by
      intro ok
      obtain ⟨p,eq,hm,hn⟩ := (check_canonical _ _ _).mp ok
      simp [readShape,eq,Program.readSource_words,hm,hn] at h
    simp [fail, optionalBytes]

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Validation
