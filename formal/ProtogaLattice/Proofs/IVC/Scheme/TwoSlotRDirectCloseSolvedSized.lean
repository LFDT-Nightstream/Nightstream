import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedCodes
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedRelabel
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedTable

/-!
# Variant R: the width, the depth and the sized positions of the codes of a register with
every reduction of its message

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRDirectCloseSolvedCodes` gives the game of a register `Solved` a code at each node.
Here are the bounds on those codes, the statement that every coin and message below a main
message is sized, and the maps of the main messages that the register's argument does not
tell from the identity.

* `pairMainCodes_within`, `splitSumcheckCodes_within`, `solvedSplitCodes_within`,
  `Solved.bitCodes_within`: **the codes are at most `w` bits wide and the game is at most
  `2 n + 2 wVars + 14` nodes deep.**
* `pairMainCodes_total`, `splitSumcheckCodes_total`, `solvedSplitCodes_total`,
  `Solved.MessageCodes.Total`, `Solved.argumentCodes_total`: every coin and message of the
  argument is sized where the drawn positions, the field elements, the round messages and the
  sent values are.
* `Solved.bitCodes_eq`: the codes are `Argued.gameCodes` at the argument's codes.
* `Solved.Reads`, `Solved.Reads.argued`: **a map of the main messages that keeps the body, the
  clear value, the first `2^wVars` cells of the table committed with the main message and the
  sums is one that the game does not tell from the identity.**
* `Solved.Reads.moved`: such a map of a register is one of the moved register.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

theorem pairMainCodes_within (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E) {w : ℕ}
    (wide : 2 * cE.width ≤ w) :
    BitCodes.Within _ (pairMainCodes wVars k eCount early F M G v cE) w (2 * wVars + 2) := by
  have narrow : cE.width ≤ w := by omega
  refine .ofDraw narrow fun ω => .ofDraw narrow fun μ => ?_
  refine BitCodes.Within.bind _ _ _ _ (e := 0)
    (codedSumcheckCodes_within _ _ _ cE wide narrow wVars [] _) ?_
  exact fun _ => trivial

theorem pairMainCodes_total (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E)
    (total : ∀ e, cE.Sized e) :
    BitCodes.Total _ (pairMainCodes wVars k eCount early F M G v cE) :=
  ⟨total, fun _ => ⟨total, fun _ => BitCodes.Total.bind _ _ _ _
    (codedSumcheckCodes_total _ _ _ cE (fun _ _ => total _) total wVars [] _)
    fun _ => trivial⟩⟩

theorem splitSumcheckCodes_within {d : ℕ} (head : RoundCodec E d) (tail : E → RoundCodec E d)
    (round : List E → E[X]) (cH : BitCode head.Msg) (cT : ∀ hint, BitCode (tail hint).Msg)
    (cE : BitCode E) (first rest : ℕ) (claim : E) {w : ℕ} (hH : cH.width ≤ w)
    (hT : ∀ hint, (cT hint).width ≤ w) (hE : cE.width ≤ w) :
    BitCodes.Within _ (splitSumcheckCodes head tail round cH cT cE first rest claim) w
      (2 * first + (2 * rest + 1)) :=
  BitCodes.Within.bind _ _ _ _ (codedSumcheckCodes_within head round cH cE hH hE first [] claim)
    fun mid => .ofRecv hE fun hint =>
      codedSumcheckCodes_within (tail hint) round (cT hint) cE (hT hint) hE rest mid.1 mid.2

theorem splitSumcheckCodes_total {d : ℕ} (head : RoundCodec E d) (tail : E → RoundCodec E d)
    (round : List E → E[X]) (cH : BitCode head.Msg) (cT : ∀ hint, BitCode (tail hint).Msg)
    (cE : BitCode E) (first rest : ℕ) (claim : E) (hH : ∀ m, cH.Sized m)
    (hT : ∀ hint m, (cT hint).Sized m) (hE : ∀ e, cE.Sized e) :
    BitCodes.Total _ (splitSumcheckCodes head tail round cH cT cE first rest claim) :=
  BitCodes.Total.bind _ _ _ _ (codedSumcheckCodes_total head round cH cE hH hE first [] claim)
    fun mid => ⟨hE, fun hint =>
      codedSumcheckCodes_total (tail hint) round (cT hint) cE (hT hint) hE rest mid.1 mid.2⟩

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

theorem solvedSplitCodes_within (early : ℕ → Bool) (F M : ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent] (sent : Sent → Fin k → Fin eqs → E)
    (cE : BitCode E) (cHead : ∀ α, BitCode (head α).Msg)
    (cTail : ∀ α hint, BitCode (tail α hint).Msg) (cSent : BitCode Sent) {width : ℕ}
    (rounds : S.rounds ≤ B.n) (point : B.n * cE.width ≤ width) (wide : 2 * cE.width ≤ width)
    (heads : ∀ α, (cHead α).width ≤ width) (tails : ∀ α hint, (cTail α hint).width ≤ width)
    (name : cSent.width ≤ width) :
    BitCodes.Within _ (solvedSplitCodes B A W w early F M head tail S G finish free pivot Sent
      sent cE cHead cTail cSent) width (2 * B.n + 2 * w + 8) := by
  have narrow : cE.width ≤ width := by omega
  refine BitCodes.Within.mono _ _
    (d := 2 * S.rounds + (2 * (B.n - S.rounds) + 1) + (2 * w + 2 + 1) + 1 + 1 + 1 + 1)
    (.ofDraw point fun α => .ofDraw narrow fun γ => .ofDraw narrow fun β =>
      .ofDraw narrow fun mix => ?_) le_rfl (by omega)
  refine BitCodes.Within.bind _ _ _ _
    (splitSumcheckCodes_within _ _ _ _ _ cE _ _ _ (heads α) (tails α) narrow) ?_
  exact fun res => .ofRecv name fun m => pairMainCodes_within w k eqs early F M _ _ cE wide

theorem solvedSplitCodes_total (early : ℕ → Bool) (F M : ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent] (sent : Sent → Fin k → Fin eqs → E)
    (cE : BitCode E) (cHead : ∀ α, BitCode (head α).Msg)
    (cTail : ∀ α hint, BitCode (tail α hint).Msg) (cSent : BitCode Sent)
    (total : ∀ e, cE.Sized e) (heads : ∀ α m, (cHead α).Sized m)
    (tails : ∀ α hint m, (cTail α hint).Sized m) (name : ∀ m, cSent.Sized m) :
    BitCodes.Total _ (solvedSplitCodes B A W w early F M head tail S G finish free pivot Sent
      sent cE cHead cTail cSent) :=
  ⟨fun _ _ => total _, fun α => ⟨total, fun _ => ⟨total, fun _ => ⟨total, fun _ =>
    BitCodes.Total.bind _ _ _ _
      (splitSumcheckCodes_total _ _ _ _ _ cE _ _ _ (heads α) (tails α) total) fun _ =>
        ⟨name, fun _ => pairMainCodes_total w k eqs early F M _ _ cE total⟩⟩⟩⟩⟩

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} {D : S.Solved}

/-- **Every drawn position, field element, round message and sent message is sized.** -/
structure MessageCodes.Total (C : D.MessageCodes) : Prop where
  spot : ∀ x, C.spot.Sized x
  field : ∀ e, C.field.Sized e
  head : ∀ V α m, (C.head V α).Sized m
  tail : ∀ V α hint m, (C.tail V α hint).Sized m
  sent : ∀ m, C.sent.Sized m

omit [DecidableEq K] in
/-- **Every coin and message of the register's argument is sized.** -/
theorem argumentCodes_total {C : D.MessageCodes} (total : C.Total)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : BitCodes.Total _ (argumentCodes C pl f point m batch) :=
  ⟨total.field, fun _ => solvedSplitCodes_total _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ C.field _ _
    C.sent total.field (total.head _) (total.tail _) total.sent⟩

omit [DecidableEq K] in
/-- **The codes of the register's argument are at most `w` bits wide and the argument is at
most `2 n + 2 wVars + 9` nodes deep**, for batches of at most `n` rounds. -/
theorem argumentCodes_within (C : D.MessageCodes) {w n : ℕ}
    (rounds : ∀ V, (D.split.base.batch V).n ≤ n) (alpha : n * C.field.width ≤ w)
    (wide : 2 * C.field.width ≤ w) (head : ∀ V α, (C.head V α).width ≤ w)
    (tail : ∀ V α hint, (C.tail V α hint).width ≤ w) (sent : C.sent.width ≤ w)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) :
    BitCodes.Within _ (argumentCodes C pl f point m batch) w (2 * n + 2 * S.wVars + 9) := by
  have narrow : C.field.width ≤ w := by omega
  have short := rounds (S.view pl f point m batch)
  refine BitCodes.Within.mono _ _
    (d := 2 * (D.split.base.batch (S.view pl f point m batch)).n + 2 * S.wVars + 8 + 1)
    (.ofDraw narrow fun ζ => ?_) le_rfl (by omega)
  exact solvedSplitCodes_within _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ C.field _ _ C.sent
    (D.split.base.rounds _) ((Nat.mul_le_mul_right _ short).trans alpha) wide (head _) (tail _)
    sent

/-- **The codes of the register's game are those of the game around its argument**, at the
codes of the argument. -/
theorem bitCodes_eq (C : D.MessageCodes) :
    bitCodes C = D.argued.gameCodes C.first C.main C.spot C.field (argumentCodes C) :=
  rfl

/-- **The codes of the register's game are at most `w` bits wide and the game is at most
`2 n + 2 wVars + 14` nodes deep**, for batches of at most `n` rounds and `w` at least each
message type's width. -/
theorem bitCodes_within (C : D.MessageCodes) {w n : ℕ}
    (rounds : ∀ V, (D.split.base.batch V).n ≤ n) (first : 1 + C.first.width ≤ w)
    (main : 1 + C.main.width ≤ w) (spot : C.spot.width ≤ w) (point : ℓz * C.field.width ≤ w)
    (alpha : n * C.field.width ≤ w) (wide : 2 * C.field.width ≤ w)
    (head : ∀ V α, (C.head V α).width ≤ w) (tail : ∀ V α hint, (C.tail V α hint).width ≤ w)
    (sent : C.sent.width ≤ w) :
    BitCodes.Within _ (bitCodes C) w (2 * n + 2 * S.wVars + 14) :=
  D.argued.gameCodes_within C.first C.main C.spot C.field (argumentCodes C) first main spot
    point (by omega) (argumentCodes_within C rounds alpha wide head tail sent)

variable (D)

/-- **A map of the main messages that the register does not tell from the identity**: after
every first message, the mapped main message has the body and the clear value of the main
message, the first `2^wVars` cells of its table committed with the main message, and its
sums with their rounds. -/
structure Reads (norm : S.First → S.Main → S.Main) : Prop where
  body : ∀ f m, S.body f (norm f m) = S.body f m
  shown : ∀ f m, S.shown f (norm f m) = S.shown f m
  main : ∀ f m, ∀ x < 2 ^ S.wVars, D.groups.main (norm f m) x = D.groups.main m x
  sideTruth : ∀ pl f point m batch, D.split.base.sideTruth pl f point (norm f m) batch =
    D.split.base.sideTruth pl f point m batch
  sideRound : ∀ pl f point m batch, D.split.base.sideRound pl f point (norm f m) batch =
    D.split.base.sideRound pl f point m batch

/-- The register's argument at a clear value, a bad set of the mixing challenge, a side claim
and the two tables that the main message fixes. -/
noncomputable def argumentOn (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (shown : Shown) (bad : Finset E) (side : E → SideClaim E)
    (W M : ℕ → E) (batch : E) : Game Bool :=
  .draw E bad fun ζ =>
    solvedSplitGame (D.split.base.batch (CompactView.at pl (S.opening f) shown point batch))
      (D.split.base.weights (CompactView.at pl (S.opening f) shown point batch)) W S.wVars
      (pairMainGame S.wVars D.split.base.lanes D.split.base.values D.groups.early
        (D.groups.group f) M)
      (D.split.base.codec (CompactView.at pl (S.opening f) shown point batch))
      (D.split.tail (CompactView.at pl (S.opening f) shown point batch)) (side ζ)
      (D.split.base.forms (CompactView.at pl (S.opening f) shown point batch))
      (D.split.base.finish (CompactView.at pl (S.opening f) shown point batch) ζ) D.free D.pivot
      D.Sent (D.sent (CompactView.at pl (S.opening f) shown point batch))

omit [DecidableEq K] in
/-- The argument at two pairs of tables that agree below `2^wVars`, table by table, is one
game. -/
theorem argumentOn_congr (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (shown : Shown) (bad : Finset E) (side : E → SideClaim E)
    {W W' M M' : ℕ → E} (batch : E) (table : ∀ x < 2 ^ S.wVars, W x = W' x)
    (main : ∀ x < 2 ^ S.wVars, M x = M' x) :
    D.argumentOn pl f point shown bad side W M batch =
      D.argumentOn pl f point shown bad side W' M' batch := by
  have mains : pairMainGame S.wVars D.split.base.lanes D.split.base.values D.groups.early
        (D.groups.group f) M =
      pairMainGame S.wVars D.split.base.lanes D.split.base.values D.groups.early
        (D.groups.group f) M' :=
    funext fun G => funext fun v =>
      pairMainGame_congr _ _ _ _ G v (fun _ _ => rfl) main
  unfold argumentOn
  rw [mains]
  exact congrArg (Game.draw E bad) (funext fun ζ =>
    solvedSplitGame_congr _ _ _ _ _ _ _ _ _ _ _ _ _ table)

variable {D}

omit [DecidableEq K] in
/-- **The argument on the mapped main message is the argument on the main message.** -/
theorem Reads.argument {norm : S.First → S.Main → S.Main} (reads : D.Reads norm)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) :
    D.argument pl f point (norm f m) batch = D.argument pl f point m batch := by
  have view : S.view pl f point (norm f m) batch = S.view pl f point m batch :=
    congrArg (fun shown => CompactView.at pl (S.opening f) shown point batch) (reads.shown f m)
  have bad : D.split.base.mixBad pl f point (norm f m) batch =
      D.split.base.mixBad pl f point m batch := by
    unfold Sided.mixBad
    rw [view, reads.sideTruth]
  have side : D.split.base.side pl f point (norm f m) batch =
      D.split.base.side pl f point m batch := by
    unfold Sided.side
    rw [view, reads.sideTruth, reads.sideRound]
  have table : ∀ x < 2 ^ S.wVars, S.table f (norm f m) x = S.table f m x := fun x below => by
    rw [D.groups.reads, D.groups.reads]
    unfold mergeTable
    rw [reads.main f m x below]
  show D.argumentOn pl f point (S.shown f (norm f m)) (D.split.base.mixBad pl f point (norm f m)
      batch) (D.split.base.side pl f point (norm f m) batch) (S.table f (norm f m))
      (D.groups.main (norm f m)) batch =
    D.argumentOn pl f point (S.shown f m) (D.split.base.mixBad pl f point m batch)
      (D.split.base.side pl f point m batch) (S.table f m) (D.groups.main m) batch
  rw [reads.shown, bad, side]
  exact D.argumentOn_congr pl f point _ _ _ batch table (reads.main f m)

omit [DecidableEq K] in
/-- **The game around the register's argument does not tell the map from the identity.** -/
theorem Reads.argued {norm : S.First → S.Main → S.Main} (reads : D.Reads norm) :
    D.argued.Reads norm :=
  ⟨reads.body, reads.argument⟩

omit [DecidableEq K] in
/-- **A map that the register does not tell from the identity is one that the moved register
does not tell from it.** -/
theorem Reads.moved {norm : S.First → S.Main → S.Main} (reads : D.Reads norm)
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (D.moved σ within).Reads norm :=
  ⟨reads.body, reads.shown, fun f m x below => reads.main f m (σ x) ((within x).mpr below),
    reads.sideTruth, reads.sideRound⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved
