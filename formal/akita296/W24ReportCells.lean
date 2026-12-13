import W24ReportMeter

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.Checkpoint

variable {A C K V : Type} {b d : ℕ}

def Cells (A C : Type) (b : ℕ) : ℕ → Type
  | 0 => Empty
  | d + 1 => Cells A C b d ⊕ ((Option C × Fin b) × ((A × C) ⊕ Cells A C b d))

instance [Fintype A] [Fintype C] (b : ℕ) : (d : ℕ) → Fintype (Cells A C b d)
  | 0 => inferInstanceAs (Fintype Empty)
  | d + 1 =>
    letI := instFintypeCells b d
    inferInstanceAs (Fintype (Cells A C b d ⊕ ((Option C × Fin b) × ((A × C) ⊕ Cells A C b d))))

instance [DecidableEq A] [DecidableEq C] (b : ℕ) : (d : ℕ) → DecidableEq (Cells A C b d)
  | 0 => inferInstanceAs (DecidableEq Empty)
  | d + 1 =>
    letI := instDecidableEqCells b d
    inferInstanceAs (DecidableEq (Cells A C b d ⊕ ((Option C × Fin b) × ((A × C) ⊕ Cells A C b d))))

def fill (σ : K → V) (table : A → C → K) : A → C → V := fun a i => σ (table a i)

def fillTape (σ : K → V) : {d : ℕ} → Tape A C K b d → Tape A C V b d
  | 0, _ => ()
  | _ + 1, tape => (fillTape σ tape.own, fun i j =>
      (fill σ (tape.loops i j).1, fillTape σ (tape.loops i j).2))

def decode : {d : ℕ} → (Cells A C b d → V) → Tape A C V b d
  | 0, _ => ()
  | _ + 1, σ =>
    (decode (fun k => σ (.inl k)),
      fun i j => ((fun a c => σ (.inr ((i, j), .inl (a, c)))),
        decode (fun k => σ (.inr ((i, j), .inr k)))))

def encode : {d : ℕ} → Tape A C V b d → Cells A C b d → V
  | 0, _, k => Empty.elim k
  | _ + 1, tape, .inl k => encode tape.own k
  | _ + 1, tape, .inr ((i, j), .inl (a, c)) => (tape.loops i j).1 a c
  | _ + 1, tape, .inr ((i, j), .inr k) => encode (tape.loops i j).2 k

theorem fill_decode (σ : K → V) (labels : Cells A C b d → K) :
    fillTape σ (decode labels) = decode (σ ∘ labels) := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [decode, fillTape, Tape.own, Tape.loops, ih]
    rfl

theorem decode_encode (tape : Tape A C V b d) : decode (encode tape) = tape := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [decode]
    refine Prod.ext (ih tape.own) ?_
    funext i j
    exact Prod.ext rfl (ih (tape.loops i j).2)

theorem encode_decode (σ : Cells A C b d → V) : encode (decode σ) = σ := by
  induction d with
  | zero => exact funext fun k => Empty.elim k
  | succ d ih =>
    funext k
    rcases (k : Cells A C b d ⊕ ((Option C × Fin b) × ((A × C) ⊕ Cells A C b d))) with
      k | ⟨⟨i, j⟩, ⟨a, c⟩ | k⟩
    · exact congrFun (ih (fun k => σ (.inl k))) k
    · rfl
    · exact congrFun (ih (fun k => σ (.inr ((i,j), .inr k)))) k

abbrev Cell (A C : Type) (b d : ℕ) := (A × C) ⊕ Cells A C b d

def original : A → C → Cell A C b d := fun a i => .inl (a, i)
def retries : Tape A C (Cell A C b d) b d := decode Sum.inr

/-- The independent cells of the original table and of every fresh retry table,
including those below earlier retries. -/
def environment : (Cell A C b d → V) ≃ ((A → C → V) × Tape A C V b d) where
  toFun σ := (fill σ original, fillTape σ retries)
  invFun coins := Sum.elim (Function.uncurry coins.1) (encode coins.2)
  left_inv σ := by
    simp only [retries, fill_decode, encode_decode]
    funext k
    cases k <;> rfl
  right_inv coins := by
    simp only [retries, fill_decode]
    exact Prod.ext rfl (decode_encode coins.2)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.environment

end ProtogaLattice.Akita.Fresh24.W24.Lazy
