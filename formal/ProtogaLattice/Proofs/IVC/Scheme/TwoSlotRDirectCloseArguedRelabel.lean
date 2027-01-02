import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinSized

/-!
# Variant R: the game around an argument with public rounds, with each main message mapped,
and the codes of its nodes

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRDirectCloseCoinRelabel` and `TwoSlotRDirectCloseCoinSized` relabel the main messages
of the first register's game and size its positions. Here are the same definitions and
theorems for the game around any argument (`Argued.game`), with the codes of the argument's
nodes as a parameter.

* `Argued.Reads`: a map of the main messages that keeps the body and the argument.
* `Argued.after`, `Argued.Reads.after`, `Argued.relabel`: the game after a main message, which
  is the game after the mapped message, and the relabelling of the game.
* `Argued.gameCodes`: **the codes of the game's nodes** from codes of the two messages, the
  positions, a field element and the argument's nodes.
* `Argued.gameCodes_within`: the codes are as wide as the widest message and five nodes deeper
  than the argument's.
* `Argued.afterCodes_total`, `Argued.gameCodes_drawsTotal`: every draw is sized where the
  positions, the field elements and the argument's nodes are.
* `Argued.sizedPos_relabel`, `Argued.sizedPos_of_on`: **a position with a sized first message
  and a sized main message, or a main message that the map sizes, is sized.**
* `Argued.game_drawsLe`: a path of the game has three draws more than a path of the rounds.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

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
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)

/-- **A map of the main messages that the game around the argument does not tell from the
identity**: after every first message, the mapped main message has the body of the main
message, and the argument on it is the argument on the main message. -/
structure Reads (norm : S.First → S.Main → S.Main) : Prop where
  body : ∀ f m, S.body f (norm f m) = S.body f m
  argument : ∀ pl f point m batch,
    A.argument pl f point (norm f m) batch = A.argument pl f point m batch

/-- **The game after a main message**: the batching challenge, the argument and the result. -/
noncomputable def after (f : S.First) (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    Game (Option (R.CoinTranscript Ds E)) :=
  .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
      (S.body f m)) fun batch =>
    Game.bind (A.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
      .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

variable {A}

omit [DecidableEq K] in
/-- **The game after the mapped main message is the game after the main message.** -/
theorem Reads.after {norm : S.First → S.Main → S.Main} (reads : A.Reads norm) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    A.after f x point (norm f m) = A.after f x point m := by
  unfold Argued.after
  simp only [reads.argument, DirectCloseCoin.transcript, reads.body]

variable (A)

/-- **The relabelling of the game that maps each main message** by `norm` and moves no other
message. -/
noncomputable def relabel (norm : S.First → S.Main → S.Main) (reads : A.Reads norm) :
    Relabel A.game :=
  show Relabel (Game.recv (Option S.First) _) from
    ⟨⟨fun o => o, fun _ => rfl⟩, fun
      | none => ()
      | some f => fun x point =>
        show Relabel (Game.recv (Option S.Main) _) from
          ⟨⟨Option.map (norm f), fun
            | none => rfl
            | some m => reads.after f x point m⟩, fun
            | none => ()
            | some m => Relabel.id (A.after f x point m)⟩⟩

variable (cF : BitCode S.First) (cM : BitCode S.Main) (cS : BitCode (SpotCoins Ds))
  (cE : BitCode E) (cA : ∀ pl f point m batch, BitCodes (A.argument pl f point m batch))

/-- **The codes of the nodes of the game around the argument**: each message with a bit that
says whether it was sent, the positions, the point and the batching challenge, and the
argument's nodes. -/
noncomputable def gameCodes : BitCodes A.game :=
  show BitCodes (Game.recv (Option S.First) _) from
  .ofRecv (BitCode.option cF) fun
    | none => ()
    | some f => .ofDraw cS fun x => .ofDraw (BitCode.vec cE ℓz) fun point =>
      .ofRecv (BitCode.option cM) fun
        | none => ()
        | some m => .ofDraw cE fun batch =>
          BitCodes.bind _ (cA (R.placesAt Ds x.lists) f point m batch) _
            fun _ => by exact ()

/-- **The game's codes are at most `w` bits wide and the game is five nodes deeper than the
argument**, for `w` at least each message type's width. -/
theorem gameCodes_within {w d : ℕ} (first : 1 + cF.width ≤ w) (main : 1 + cM.width ≤ w)
    (spot : cS.width ≤ w) (point : ℓz * cE.width ≤ w) (field : cE.width ≤ w)
    (argument : ∀ pl f point m batch, BitCodes.Within _ (cA pl f point m batch) w d) :
    BitCodes.Within _ (A.gameCodes cF cM cS cE cA) w (d + 5) := by
  refine BitCodes.Within.mono _ _ (d := d + 0 + 1 + 0 + 1 + 1 + 1 + 1)
    (.ofRecv first fun f => ?_) le_rfl (by omega)
  cases f with
  | none => trivial
  | some f =>
    refine .ofDraw spot fun x => .ofDraw point fun pt => .ofRecv main fun m => ?_
    cases m with
    | none => trivial
    | some m =>
      refine .ofDraw field fun batch => ?_
      exact BitCodes.Within.bind _ _ _ _ (e := 0) (argument _ f pt m batch) fun _ => trivial

/-- The codes of the game after a main message: those of `gameCodes` there. -/
noncomputable def afterCodes (f : S.First) (x : SpotCoins Ds) (point : Fin ℓz → E)
    (m : S.Main) : BitCodes (A.after f x point m) :=
  .ofDraw cE fun batch =>
    BitCodes.bind _ (cA (R.placesAt Ds x.lists) f point m batch) _ fun _ => by exact ()

variable {A cF cM cS cE cA}

omit [DecidableEq K] in
/-- **After a main message every coin and message of the game is sized**, where the field
elements and the argument's nodes are. -/
theorem afterCodes_total (field : ∀ e, cE.Sized e)
    (argument : ∀ pl f point m batch, BitCodes.Total _ (cA pl f point m batch)) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    BitCodes.Total _ (A.afterCodes cE cA f x point m) :=
  ⟨field, fun _ => BitCodes.Total.bind _ _ _ _ (argument _ f point m _) fun _ => trivial⟩

/-- **Every draw of the game is sized**, where the positions, the field elements and the
argument's nodes are. -/
theorem gameCodes_drawsTotal (spot : ∀ x, cS.Sized x) (field : ∀ e, cE.Sized e)
    (argument : ∀ pl f point m batch, BitCodes.Total _ (cA pl f point m batch)) :
    BitCodes.DrawsTotal A.game (A.gameCodes cF cM cS cE cA) := by
  rintro (_ | f)
  · trivial
  refine ⟨spot, fun x => ⟨fun _ _ => field _, fun point => ?_⟩⟩
  rintro (_ | m)
  · trivial
  · exact BitCodes.Total.draws _ _ (afterCodes_total field argument f x point m)

/-- **The mapped position of a position whose first message is sized and whose mapped main
message is sized, is sized**, at codes with every other coin and message sized. -/
theorem sizedPos_relabel (spot : ∀ x, cS.Sized x) (field : ∀ e, cE.Sized e)
    (argument : ∀ pl f point m batch, BitCodes.Total _ (cA pl f point m batch))
    (norm : S.First → S.Main → S.Main) (reads : A.Reads norm) :
    ∀ p : Pos A.game, A.PosOn cF.Sized (fun f m => cM.Sized (norm f m)) p →
      BitCodes.SizedPos A.game (A.gameCodes cF cM cS cE cA)
        (Relabel.pos A.game (A.relabel norm reads) p)
  | none, _ => trivial
  | some ⟨none, _⟩, _ => ⟨trivial, trivial⟩
  | some ⟨some _, none⟩, first => ⟨first, trivial⟩
  | some ⟨some _, some ⟨x, none⟩⟩, first => ⟨first, spot x, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, none⟩⟩⟩, first =>
    ⟨first, spot x, fun _ => field _, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, some ⟨none, _⟩⟩⟩⟩, first =>
    ⟨first, spot x, fun _ => field _, trivial, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨both.1, spot x, fun _ => field _, both.2,
      BitCodes.Total.sizedPos _ _ (afterCodes_total field argument f x point (norm f m)) _⟩

/-- **A position whose first message is sized and whose main message, if the path has one,
is sized, is sized**, at codes with every other coin and message sized. -/
theorem sizedPos_of_on (spot : ∀ x, cS.Sized x) (field : ∀ e, cE.Sized e)
    (argument : ∀ pl f point m batch, BitCodes.Total _ (cA pl f point m batch)) :
    ∀ p : Pos A.game, A.PosOn cF.Sized (fun _ m => cM.Sized m) p →
      BitCodes.SizedPos A.game (A.gameCodes cF cM cS cE cA) p
  | none, _ => trivial
  | some ⟨none, _⟩, _ => ⟨trivial, trivial⟩
  | some ⟨some _, none⟩, first => ⟨first, trivial⟩
  | some ⟨some _, some ⟨x, none⟩⟩, first => ⟨first, spot x, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, none⟩⟩⟩, first =>
    ⟨first, spot x, fun _ => field _, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, some ⟨none, _⟩⟩⟩⟩, first =>
    ⟨first, spot x, fun _ => field _, trivial, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨both.1, spot x, fun _ => field _, both.2,
      BitCodes.Total.sizedPos _ _ (afterCodes_total field argument f x point m) _⟩

/-- **A path of the game has at most `draws + 3` draws**: the positions, the consistency
point, the batching challenge, and the draws of the rounds. -/
theorem game_drawsLe {ε : ℝ} {draws : ℕ} (fits : A.Fits ε draws) :
    A.game.DrawsLe (draws + 3) := by
  rintro (_ | f)
  · trivial
  refine ⟨by omega, fun x => ⟨by omega, fun point => ?_⟩⟩
  rintro (_ | m)
  · trivial
  refine ⟨by omega, fun batch => ?_⟩
  refine DrawsLe.mono (d := draws + 0 + 0) ?_ (by omega)
  refine (congrArg (fun g => Game.DrawsLe (Game.bind g _) _)
    (A.argument_eq (R.placesAt Ds x.lists) f point m batch)).mpr ?_
  exact DrawsLe.bind (DrawsLe.bind (fits.short _ (f, m)) fun _ => trivial) fun _ => trivial

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued
