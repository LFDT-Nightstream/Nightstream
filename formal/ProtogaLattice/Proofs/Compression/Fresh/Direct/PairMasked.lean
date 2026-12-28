import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedTable

/-!
# The main sum-check on two committed tables with weights set to zero on cells of the first

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

A first committed table `F` is read at the cells `cells`, a part of the cells `early` that are
set aside for it. The weights are zero at the cells of `early` outside `cells`
(`unreadCells`). Then the main sum-check on `F` and `M` that splits the weights at `cells` is
the one that splits them at `early`, and the game with values left out on the table that is
`F` on `cells`, zero on the rest of `early` and `M` elsewhere is the game on the merged table
of `F` on `early` and `M` elsewhere with the weights and the forms set to zero on those
cells.

* `unreadCells`, `readTable`, `readTable_mul`: the cells with no weight, the table that is
  read, and a weighted cell of it as a cell of the merged table with the masked weight.
* `offCells_solvedForms`: the forms of the main sum-check of masked forms are the masked
  forms.
* `pairMainGame_masked`: **the main sum-check that splits masked weights at `cells` is the
  one that splits them at `early`.**
* `columns_masked`: the batch's columns of the merged table with masked weights are those of
  the table that is read.
* `solvedSplitGame_masked`: **the game with values left out on the table that is read, with
  the main sum-check on `F` and `M` at `cells` and masked weights, is the game on the merged
  table with masked weights and forms and the main sum-check at `early`.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E]

/-- **The cells of `early` that are not read.** -/
def unreadCells (early cells : ℕ → Bool) (x : ℕ) : Bool :=
  early x && !cells x

/-- **The table that is read of `F` and `M`**: `F` on `cells`, zero on the other cells of
`early`, and `M` on every other cell. -/
def readTable (early cells : ℕ → Bool) (F M : ℕ → E) (x : ℕ) : E :=
  if cells x then F x else if early x then 0 else M x

/-- **A weighted cell of the table that is read is the cell of the merged table with the
weight set to zero where `F` is not read**, when every cell that is read is a cell of
`early`. -/
theorem readTable_mul {early cells : ℕ → Bool} (inside : ∀ x, cells x = true → early x = true)
    (F M G : ℕ → E) (x : ℕ) :
    mergeTable early F M x * offCells (unreadCells early cells) G x =
      readTable early cells F M x * G x := by
  unfold mergeTable offCells unreadCells readTable
  cases marked : cells x
  · cases early x <;> simp
  · rw [inside x marked]
    simp

/-- A weighted cell of the merged table at `cells` with a masked weight is that of the merged
table at `early`. -/
theorem mergeTable_masked {early cells : ℕ → Bool}
    (inside : ∀ x, cells x = true → early x = true) (F M G : ℕ → E) (x : ℕ) :
    mergeTable cells F M x * offCells (unreadCells early cells) G x =
      mergeTable early F M x * offCells (unreadCells early cells) G x := by
  unfold mergeTable offCells unreadCells
  cases marked : cells x
  · cases early x <;> simp
  · rw [inside x marked]

variable {k eqs : ℕ}

/-- **The forms of the main sum-check of masked forms are the masked forms of the main
sum-check.** -/
theorem offCells_solvedForms (F : (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (mask : ℕ → Bool) (G : Fin k → Fin eqs → ℕ → E)
    (v : Fin k → Fin eqs → E) :
    (fun c e => offCells mask (solvedForms F free pivot G v c e)) =
      solvedForms F free pivot (fun c e => offCells mask (G c e)) v := by
  funext c e x
  unfold offCells solvedForms
  cases masked : mask x <;> simp [masked]

/-- The combined masked weights on `cells` are those on `early`. -/
theorem onCells_masked {early cells : ℕ → Bool} (inside : ∀ x, cells x = true → early x = true)
    (G : Fin k → Fin eqs → ℕ → E) (ω μ : E) :
    onCells cells (combinedG (fun c e => offCells (unreadCells early cells) (G c e)) ω μ) =
      onCells early (combinedG (fun c e => offCells (unreadCells early cells) (G c e)) ω μ) := by
  funext x
  unfold onCells combinedG offCells unreadCells
  cases marked : cells x
  · cases held : early x <;> simp [marked, held]
  · rw [inside x marked]

/-- The combined masked weights outside `cells` are those outside `early`. -/
theorem offCells_masked {early cells : ℕ → Bool} (inside : ∀ x, cells x = true → early x = true)
    (G : Fin k → Fin eqs → ℕ → E) (ω μ : E) :
    offCells cells (combinedG (fun c e => offCells (unreadCells early cells) (G c e)) ω μ) =
      offCells early (combinedG (fun c e => offCells (unreadCells early cells) (G c e)) ω μ) := by
  funext x
  unfold combinedG offCells unreadCells
  cases marked : cells x
  · cases held : early x <;> simp [marked, held]
  · rw [inside x marked]

variable [Fintype E] [DecidableEq E]

/-- **The main sum-check that splits masked weights at `cells` is the one that splits them
at `early`.** The first table `F` has weight zero at every cell of `early` outside `cells`,
so each bad set, each round and the last check are the same. -/
theorem pairMainGame_masked (wVars : ℕ) {early cells : ℕ → Bool}
    (inside : ∀ x, cells x = true → early x = true) (F M : ℕ → E)
    (G : Fin k → Fin eqs → ℕ → E) (v : Fin k → Fin eqs → E) :
    pairMainGame wVars k eqs cells F M (fun c e => offCells (unreadCells early cells) (G c e)) v =
      pairMainGame wVars k eqs early F M
        (fun c e => offCells (unreadCells early cells) (G c e)) v := by
  have sums : ∀ H : ℕ → E,
      cubeSum wVars (fun x => mergeTable cells F M x * offCells (unreadCells early cells) H x) =
        cubeSum wVars fun x =>
          mergeTable early F M x * offCells (unreadCells early cells) H x := fun H =>
    congrArg (cubeSum wVars) (funext fun x => mergeTable_masked inside F M H x)
  have omega : omegaBad wVars k eqs (mergeTable cells F M)
      (fun c e => offCells (unreadCells early cells) (G c e)) v =
      omegaBad wVars k eqs (mergeTable early F M)
        (fun c e => offCells (unreadCells early cells) (G c e)) v := by
    unfold omegaBad
    simp only [sums]
  have mu : ∀ ω, muBad wVars k eqs (mergeTable cells F M)
      (fun c e => offCells (unreadCells early cells) (G c e)) v ω =
      muBad wVars k eqs (mergeTable early F M)
        (fun c e => offCells (unreadCells early cells) (G c e)) v ω := fun ω => by
    unfold muBad claimResidual
    simp only [sums]
  unfold pairMainGame
  rw [omega]
  refine congrArg (Game.draw E _) (funext fun ω => ?_)
  rw [mu ω]
  refine congrArg (Game.draw E _) (funext fun μ => ?_)
  unfold pairTables
  rw [onCells_masked inside G ω μ, offCells_masked inside G ω μ]

variable (B : DirectBatch E k eqs)

omit [Fintype E] [DecidableEq E] in
/-- **The batch's columns of the merged table with masked weights are those of the table
that is read.** -/
theorem columns_masked (w : ℕ) {early cells : ℕ → Bool}
    (inside : ∀ x, cells x = true → early x = true) (F M : ℕ → E)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) :
    B.columns w (mergeTable early F M)
        (fun c e i => offCells (unreadCells early cells) (A c e i)) =
      B.columns w (readTable early cells F M) A := by
  funext s i
  unfold DirectBatch.columns
  rcases s.2 with _ | e
  · rfl
  · exact congrArg (B.known s i + ·) (congrArg (cubeSum w) (funext fun x =>
      readTable_mul inside F M (A (B.run s.1) e i) x))

/-- **The game with values left out on the table that is read, with the main sum-check on
`F` and `M` at `cells` and masked weights, is the game on the merged table with masked
weights and forms and the main sum-check at `early`.** -/
theorem solvedSplitGame_masked (w : ℕ) {early cells : ℕ → Bool}
    (inside : ∀ x, cells x = true → early x = true) (F M : ℕ → E)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) {D : ℕ} (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) :
    solvedSplitGame B A (readTable early cells F M) w
        (fun G v => pairMainGame w k eqs cells F M
          (fun c e => offCells (unreadCells early cells) (G c e)) v)
        head tail S G finish free pivot Sent sent =
      solvedSplitGame B (fun c e i => offCells (unreadCells early cells) (A c e i))
        (mergeTable early F M) w (pairMainGame w k eqs early F M) head tail S
        (fun at' c e => offCells (unreadCells early cells) (G at' c e)) finish free pivot Sent
        sent := by
  unfold solvedSplitGame solvedGame
  dsimp only
  rw [columns_masked B w inside F M A]
  refine congrArg (Game.draw _ _) (funext fun α => ?_)
  refine congrArg (Game.draw _ _) (funext fun γ => ?_)
  refine congrArg (Game.draw _ _) (funext fun β => ?_)
  refine congrArg (Game.draw _ _) (funext fun mix => ?_)
  refine congrArg (Game.bind _) (funext fun res => ?_)
  refine congrArg (Game.recv Sent) (funext fun m => ?_)
  rw [← offCells_solvedForms]
  exact pairMainGame_masked w inside F M _ _

end ProtogaLattice.Exec.IVC.DirectFresh
