import ProtogaLattice.Spec.Security.Oracle.Oracle

/-!
# DR-008's duplex sponge, as a computation that calls its permutation

DR-008 (`paper/decisions/DR-008-recursion-transcript.md`) reads every challenge from a duplex
sponge. This module is its only definition. Each permutation call is a query of an oracle
computation (`Spec.Security.Oracle.Oracle`): the executable sponge (`Exec.Duplex`) answers the calls with
Poseidon2, and DR-013's permutation step (`paper/decisions/DR-013-fiat-shamir-assumption.md`,
Next item 1) answers the same calls with a uniform permutation.

The sponge adds each absorbed element into the rate, where Chiesa and Orrù's (ePrint 2025/536)
overwrites it. Its states are `R × C`, the rate `R = Fin r → F` and the capacity `C = Fin c → F`.

* `Block F r c`: a state of the permutation, the rate and then the capacity. `BlockComp F r c`: a
  computation whose queries are permutation calls, each answered by the permuted state.
* `DState`: the permutation state with the absorb position and the squeeze position, each in
  `0, …, r`. `init root` starts from the capacity `root` and a zero rate, with the absorb
  position `0` and the squeeze position `r`.
* `absorbOne` adds an element into the rate at the absorb position, after a call if it is `r`.
  `squeezeOne` reads the rate at the squeeze position, after a call if it is `r`, which also
  resets the absorb position. `absorb` ends with the squeeze position at `r`, so the next squeeze
  calls first.
* `SpongeOp`, `step`, `run`: absorbs and squeezes from `init root`, returning the final state and
  the last squeeze's elements. `hash` absorbs, then squeezes.
* `calls r ops` and `hashCalls r n m`: the permutation calls, counted on the positions alone, which
  no answer of the permutation changes. `run` and `hash` make at most that many queries
  (`queryBound_run`, `queryBound_hash`), and the count depends only on the operations' sizes
  (`calls_erase`).
-/

namespace ProtogaLattice.RoK

/-- A state of the permutation: the rate, then the capacity. -/
abbrev Block (F : Type*) (r c : ℕ) := (Fin r → F) × (Fin c → F)

/-- A computation whose queries are calls of a permutation of `Block F r c`. -/
abbrev BlockComp (F : Type*) (r c : ℕ) := OracleComp (Block F r c) (Block F r c)

/-- The sponge's state: the permutation state, the absorb position and the squeeze position. -/
structure DState (F : Type*) (r c : ℕ) where
  block : Block F r c
  absorbPos : Fin (r + 1)
  squeezePos : Fin (r + 1)

/-- The absorb and squeeze positions of a state. -/
def DState.pos {F : Type*} {r c : ℕ} (st : DState F r c) : Fin (r + 1) × Fin (r + 1) :=
  (st.absorbPos, st.squeezePos)

@[simp] theorem DState.pos_fst {F : Type*} {r c : ℕ} (st : DState F r c) :
    st.pos.1 = st.absorbPos :=
  rfl

@[simp] theorem DState.pos_snd {F : Type*} {r c : ℕ} (st : DState F r c) :
    st.pos.2 = st.squeezePos :=
  rfl

/-- A sponge operation: absorb elements, or squeeze `n` of them. -/
inductive SpongeOp (F : Type*)
  | absorb (xs : List F)
  | squeeze (n : ℕ)

namespace Duplex

variable {F : Type*} [Add F] [Zero F] {r c : ℕ}

/-- The initial state at the capacity `root`. -/
def init (root : Fin c → F) : DState F r c :=
  ⟨(0, root), 0, Fin.last r⟩

/-- Add `x` into the rate at the absorb position and advance it, if it is below `r`. -/
def addAt (st : DState F r c) (x : F) : DState F r c :=
  if h : st.absorbPos.val < r then
    let i : Fin r := ⟨st.absorbPos, h⟩
    ⟨(Function.update st.block.1 i (st.block.1 i + x), st.block.2), ⟨i + 1, by omega⟩,
      st.squeezePos⟩
  else st

/-- The rate's element at the squeeze position, and the state with it advanced, if it is below
`r`. -/
def readAt (st : DState F r c) : F × DState F r c :=
  if h : st.squeezePos.val < r then
    (st.block.1 ⟨st.squeezePos, h⟩, { st with squeezePos := ⟨st.squeezePos + 1, by omega⟩ })
  else (0, st)

/-- Absorb one element: call the permutation first if the rate is full. -/
def absorbOne (st : DState F r c) (x : F) : BlockComp F r c (DState F r c) :=
  if st.absorbPos = Fin.last r then
    (fun s => addAt ⟨s, 0, st.squeezePos⟩ x) <$> OracleComp.ask st.block
  else pure (addAt st x)

/-- Absorb `xs`, then mark the squeeze position full. -/
def absorb (st : DState F r c) (xs : List F) : BlockComp F r c (DState F r c) :=
  (fun st => { st with squeezePos := Fin.last r }) <$> xs.foldlM absorbOne st

/-- Squeeze one element: call the permutation first, and reset both positions, if the rate is
used up. -/
def squeezeOne (st : DState F r c) : BlockComp F r c (F × DState F r c) :=
  if st.squeezePos = Fin.last r then (fun s => readAt ⟨s, 0, 0⟩) <$> OracleComp.ask st.block
  else pure (readAt st)

/-- Squeeze `n` elements. -/
def squeeze : DState F r c → ℕ → BlockComp F r c (List F × DState F r c)
  | st, 0 => pure ([], st)
  | st, n + 1 => squeezeOne st >>= fun p => (fun ps => (p.1 :: ps.1, ps.2)) <$> squeeze p.2 n

/-- One operation, with the elements of the last squeeze. -/
def step (acc : DState F r c × List F) : SpongeOp F → BlockComp F r c (DState F r c × List F)
  | .absorb xs => (·, []) <$> absorb acc.1 xs
  | .squeeze n => (fun p => (p.2, p.1)) <$> squeeze acc.1 n

/-- Operations from the initial state at `root`. -/
def run (root : Fin c → F) (ops : List (SpongeOp F)) : BlockComp F r c (DState F r c × List F) :=
  ops.foldlM step (init root, [])

/-- The sponge as a hash: absorb `xs` from `root`, then squeeze `n` elements. -/
def hash (root : Fin c → F) (xs : List F) (n : ℕ) : BlockComp F r c (List F) :=
  absorb (init root) xs >>= fun st => Prod.fst <$> squeeze st n

end Duplex

/-! ## Calls -/

/-- An operation with its elements forgotten, all its calls depend on. -/
def SpongeOp.erase {F : Type*} : SpongeOp F → SpongeOp Unit
  | .absorb xs => .absorb (xs.map fun _ => ())
  | .squeeze n => .squeeze n

namespace Duplex

variable {F : Type*} {r c : ℕ}

/-- A position moved up by one, if it is below `r`. -/
def succPos (p : Fin (r + 1)) : Fin (r + 1) :=
  if h : p.val < r then ⟨p + 1, by omega⟩ else p

/-- The absorb position after `n` more elements from `a`, and the calls on the way. -/
def absorbCalls : Fin (r + 1) → ℕ → Fin (r + 1) × ℕ
  | a, 0 => (a, 0)
  | a, n + 1 =>
    if a = Fin.last r then (absorbCalls (succPos 0) n).map id (· + 1)
    else absorbCalls (succPos a) n

/-- The positions after `n` more squeezed elements from `p`, and the calls on the way. -/
def squeezeCalls : Fin (r + 1) × Fin (r + 1) → ℕ → (Fin (r + 1) × Fin (r + 1)) × ℕ
  | p, 0 => (p, 0)
  | p, n + 1 =>
    if p.2 = Fin.last r then (squeezeCalls (0, succPos 0) n).map id (· + 1)
    else squeezeCalls (p.1, succPos p.2) n

/-- The positions after an operation from `p`, and its calls. -/
def stepCalls (p : Fin (r + 1) × Fin (r + 1)) :
    SpongeOp F → (Fin (r + 1) × Fin (r + 1)) × ℕ
  | .absorb xs => (((absorbCalls p.1 xs.length).1, Fin.last r), (absorbCalls p.1 xs.length).2)
  | .squeeze n => squeezeCalls p n

/-- The calls of operations from the positions `p`. -/
def callsFrom : Fin (r + 1) × Fin (r + 1) → List (SpongeOp F) → ℕ
  | _, [] => 0
  | p, o :: os => (stepCalls p o).2 + callsFrom (stepCalls p o).1 os

/-- The permutation calls of `run` on `ops`, at rate `r`. -/
def calls (r : ℕ) (ops : List (SpongeOp F)) : ℕ :=
  callsFrom (r := r) (0, Fin.last r) ops

/-- The permutation calls of `hash` on `n` elements, squeezing `m`, at rate `r`. -/
def hashCalls (r n m : ℕ) : ℕ :=
  (absorbCalls (r := r) 0 n).2 + (squeezeCalls ((absorbCalls (r := r) 0 n).1, Fin.last r) m).2

theorem callsFrom_erase (p : Fin (r + 1) × Fin (r + 1)) (ops : List (SpongeOp F)) :
    callsFrom p (ops.map SpongeOp.erase) = callsFrom p ops := by
  have hstep : ∀ (p : Fin (r + 1) × Fin (r + 1)) (o : SpongeOp F),
      stepCalls p o.erase = stepCalls p o := by
    intro p o
    cases o <;> simp [stepCalls, SpongeOp.erase]
  induction ops generalizing p with
  | nil => rfl
  | cons o os ih => simp only [List.map_cons, callsFrom, hstep, ih]

theorem calls_erase (r : ℕ) (ops : List (SpongeOp F)) :
    calls r (ops.map SpongeOp.erase) = calls r ops :=
  callsFrom_erase _ ops

theorem absorbCalls_one (a : Fin (r + 1)) :
    absorbCalls a 1 = if a = Fin.last r then (succPos 0, 1) else (succPos a, 0) := by
  simp only [absorbCalls]
  split <;> rfl

theorem absorbCalls_succ (a : Fin (r + 1)) (n : ℕ) :
    absorbCalls a (n + 1) = ((absorbCalls (absorbCalls a 1).1 n).1,
      (absorbCalls a 1).2 + (absorbCalls (absorbCalls a 1).1 n).2) := by
  rw [absorbCalls_one, absorbCalls]
  split
  · simp [Prod.ext_iff]; omega
  · simp

theorem squeezeCalls_one (p : Fin (r + 1) × Fin (r + 1)) :
    squeezeCalls p 1 =
      if p.2 = Fin.last r then ((0, succPos 0), 1) else ((p.1, succPos p.2), 0) := by
  simp only [squeezeCalls]
  split <;> rfl

theorem squeezeCalls_succ (p : Fin (r + 1) × Fin (r + 1)) (n : ℕ) :
    squeezeCalls p (n + 1) = ((squeezeCalls (squeezeCalls p 1).1 n).1,
      (squeezeCalls p 1).2 + (squeezeCalls (squeezeCalls p 1).1 n).2) := by
  rw [squeezeCalls_one, squeezeCalls]
  split
  · simp [Prod.ext_iff]; omega
  · simp

section Absorb

variable [Add F]

theorem pos_addAt (st : DState F r c) (x : F) :
    (addAt st x).pos = (succPos st.absorbPos, st.squeezePos) := by
  by_cases h : st.absorbPos.val < r <;> simp [addAt, succPos, DState.pos, h]

theorem absorbOne_ensures (st : DState F r c) (x : F) :
    (absorbOne st x).Ensures fun st' =>
      st'.pos = ((absorbCalls st.absorbPos 1).1, st.squeezePos) := by
  rw [absorbCalls_one]
  unfold absorbOne
  by_cases ha : st.absorbPos = Fin.last r
  · simp only [ha, ↓reduceIte]
    exact .map (.ask _ fun s => by simp [pos_addAt])
  · simp only [ha, ↓reduceIte]
    exact .pure (by simp [pos_addAt])

theorem absorbOne_queryBound (st : DState F r c) (x : F) :
    (absorbOne st x).QueryBound (absorbCalls st.absorbPos 1).2 := by
  rw [absorbCalls_one]
  unfold absorbOne
  by_cases ha : st.absorbPos = Fin.last r
  · simp only [ha, ↓reduceIte]
    exact (OracleComp.QueryBound.ask _).map
  · simp only [ha, ↓reduceIte]
    exact .pure _ 0

theorem foldlM_absorbOne_ensures (xs : List F) (st : DState F r c) :
    (xs.foldlM absorbOne st).Ensures fun st' =>
      st'.pos = ((absorbCalls st.absorbPos xs.length).1, st.squeezePos) := by
  induction xs generalizing st with
  | nil => exact .pure rfl
  | cons x xs ih =>
    rw [List.foldlM_cons, OracleComp.bind_eq, List.length_cons, absorbCalls_succ]
    refine (absorbOne_ensures st x).bind fun st' h => ?_
    have ha : st'.absorbPos = (absorbCalls st.absorbPos 1).1 := congrArg Prod.fst h
    have hz : st'.squeezePos = st.squeezePos := congrArg Prod.snd h
    simpa [ha, hz] using ih st'

theorem foldlM_absorbOne_queryBound (xs : List F) (st : DState F r c) :
    (xs.foldlM absorbOne st).QueryBound (absorbCalls st.absorbPos xs.length).2 := by
  induction xs generalizing st with
  | nil => exact .pure _ 0
  | cons x xs ih =>
    rw [List.foldlM_cons, OracleComp.bind_eq, List.length_cons, absorbCalls_succ]
    refine (absorbOne_queryBound st x).bind (absorbOne_ensures st x) fun st' h => ?_
    have ha : st'.absorbPos = (absorbCalls st.absorbPos 1).1 := congrArg Prod.fst h
    simpa [ha] using ih st'

theorem absorb_ensures (st : DState F r c) (xs : List F) :
    (absorb st xs).Ensures fun st' =>
      st'.pos = ((absorbCalls st.absorbPos xs.length).1, Fin.last r) :=
  .map ((foldlM_absorbOne_ensures xs st).mono fun st' h => by
    simp only [DState.pos, Prod.mk.injEq] at h
    simp [DState.pos, h.1])

theorem absorb_queryBound (st : DState F r c) (xs : List F) :
    (absorb st xs).QueryBound (absorbCalls st.absorbPos xs.length).2 :=
  (foldlM_absorbOne_queryBound xs st).map

end Absorb

section Squeeze

variable [Zero F]

theorem pos_readAt (st : DState F r c) :
    (readAt st).2.pos = (st.absorbPos, succPos st.squeezePos) := by
  by_cases h : st.squeezePos.val < r <;> simp [readAt, succPos, DState.pos, h]

theorem squeezeOne_ensures (st : DState F r c) :
    (squeezeOne st).Ensures fun p => p.2.pos = (squeezeCalls st.pos 1).1 := by
  rw [squeezeCalls_one]
  unfold squeezeOne
  by_cases hz : st.squeezePos = Fin.last r
  · simp only [hz, DState.pos_snd, ↓reduceIte]
    exact .map (.ask _ fun s => by simp [pos_readAt])
  · simp only [hz, DState.pos_snd, ↓reduceIte]
    exact .pure (by simp [pos_readAt])

theorem squeezeOne_queryBound (st : DState F r c) :
    (squeezeOne st).QueryBound (squeezeCalls st.pos 1).2 := by
  rw [squeezeCalls_one]
  unfold squeezeOne
  by_cases hz : st.squeezePos = Fin.last r
  · simp only [hz, DState.pos_snd, ↓reduceIte]
    exact (OracleComp.QueryBound.ask _).map
  · simp only [hz, DState.pos_snd, ↓reduceIte]
    exact .pure _ 0

theorem squeeze_ensures (n : ℕ) (st : DState F r c) :
    (squeeze st n).Ensures fun p => p.2.pos = (squeezeCalls st.pos n).1 := by
  induction n generalizing st with
  | zero => exact .pure rfl
  | succ n ih =>
    simp only [squeeze, OracleComp.bind_eq]
    rw [squeezeCalls_succ]
    refine (squeezeOne_ensures st).bind fun p h => ?_
    exact .map ((ih p.2).mono fun ps hps => by simpa [h] using hps)

theorem squeeze_queryBound (n : ℕ) (st : DState F r c) :
    (squeeze st n).QueryBound (squeezeCalls st.pos n).2 := by
  induction n generalizing st with
  | zero => exact .pure _ 0
  | succ n ih =>
    simp only [squeeze, OracleComp.bind_eq]
    rw [squeezeCalls_succ]
    refine (squeezeOne_queryBound st).bind (squeezeOne_ensures st) fun p h => ?_
    rw [← h]
    exact (ih p.2).map

end Squeeze

section

variable [Add F] [Zero F]

theorem step_ensures (acc : DState F r c × List F) (o : SpongeOp F) :
    (step acc o).Ensures fun acc' => acc'.1.pos = (stepCalls acc.1.pos o).1 := by
  cases o with
  | absorb xs => exact .map (absorb_ensures acc.1 xs)
  | squeeze n => exact .map (squeeze_ensures n acc.1)

theorem step_queryBound (acc : DState F r c × List F) (o : SpongeOp F) :
    (step acc o).QueryBound (stepCalls acc.1.pos o).2 := by
  cases o with
  | absorb xs => exact (absorb_queryBound acc.1 xs).map
  | squeeze n => exact (squeeze_queryBound n acc.1).map

theorem foldlM_step_queryBound (ops : List (SpongeOp F)) (acc : DState F r c × List F) :
    (ops.foldlM step acc).QueryBound (callsFrom acc.1.pos ops) := by
  induction ops generalizing acc with
  | nil => exact .pure _ 0
  | cons o os ih =>
    rw [List.foldlM_cons, OracleComp.bind_eq, callsFrom]
    refine (step_queryBound acc o).bind (step_ensures acc o) fun acc' h => ?_
    rw [← h]
    exact ih acc'

/-- `run` calls the permutation at most `calls r ops` times. -/
theorem queryBound_run (root : Fin c → F) (ops : List (SpongeOp F)) :
    (run root ops : BlockComp F r c _).QueryBound (calls r ops) :=
  foldlM_step_queryBound ops (init root, [])

/-- `hash` on `xs`, squeezing `n`, calls the permutation at most `hashCalls r xs.length n` times. -/
theorem queryBound_hash (root : Fin c → F) (xs : List F) (n : ℕ) :
    (hash root xs n : BlockComp F r c _).QueryBound (hashCalls r xs.length n) := by
  unfold hash hashCalls
  refine (absorb_queryBound (init root) xs).bind (absorb_ensures (init root) xs) fun st h => ?_
  rw [show ((absorbCalls 0 xs.length).1, Fin.last r) = st.pos from h.symm]
  exact (squeeze_queryBound n st).map

end

end Duplex

end ProtogaLattice.RoK
