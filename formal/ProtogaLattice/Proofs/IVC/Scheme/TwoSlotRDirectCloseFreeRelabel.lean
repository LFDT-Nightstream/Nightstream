import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeRegister
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedRelabel
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedSized

/-!
# Variant R: the game around an argument with each first message mapped

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`Argued.relabel` maps each main message of the game around an argument and moves no first
message. A first message with a table of its own holds more than the game reads, as a main
message does: the table is a function on `ℕ`. Here the relabelling maps both messages.

* `BitCodes.sizedPos_cast`: a position along an equation of games is sized as the position
  is, at codes that the equation carries.
* `BitCodes.draw_congr`, `BitCodes.recv_congr`: two draws, or two receives, with one game and
  the same codes below are one game with the same codes.
* `afterFirstWith`, `firstCodesWith`, `afterMainWith`, `mainCodesWith`: **the game after a
  first message** and after a main message, and the codes of their nodes.
* `Argued.relabelBoth`: the relabelling that maps each first message by `norm₁`, where the
  game after `norm₁ f` is the game after `f`, and each main message by `norm`.
* `Argued.sizedPos_relabelBoth`: **the mapped position of a position whose mapped first
  message and mapped main message are sized, is sized.**
* `Solved.Reads.freed`: a map of the main messages that a register does not tell from the
  identity is one that the register on any first table does not tell from it.
* `Solved.freed_first_congr`: **the game of the register on any first table after a
  first message, with its codes, is a function of the decoded message, the cells that are
  read and the committed table.**
-/

namespace ProtogaLattice.Compression.Game.BitCodes

/-- **A position along an equation of games is sized as the position is**, at codes that the
equation carries. -/
theorem sizedPos_cast {β : Type} {g g' : Game β} {K : BitCodes g} {K' : BitCodes g'}
    (same : g = g') (codes : HEq K K') (p : Pos g) :
    SizedPos g' K' (Pos.cast same p) ↔ SizedPos g K p := by
  subst same
  cases codes
  rfl

/-- **Two draws with one bad set, and one game with the same codes after each draw, are one
game with the same codes.** -/
theorem draw_congr {β C : Type} [Fintype C] [Nonempty C] {bad bad' : Finset C}
    {next next' : C → Game β} (c : BitCode C) {K : ∀ x, BitCodes (next x)}
    {K' : ∀ x, BitCodes (next' x)} (same : bad = bad')
    (after : ∀ x, (⟨next x, K x⟩ : Σ g : Game β, BitCodes g) = ⟨next' x, K' x⟩) :
    (⟨Game.draw C bad next, BitCodes.ofDraw c K⟩ : Σ g : Game β, BitCodes g) =
      ⟨Game.draw C bad' next', BitCodes.ofDraw c K'⟩ := by
  subst same
  obtain rfl : next = next' := funext fun x => congrArg Sigma.fst (after x)
  obtain rfl : K = K' := funext fun x => eq_of_heq (Sigma.mk.inj (after x)).2
  rfl

/-- **Two receives with one game and the same codes after each message are one game with the
same codes.** -/
theorem recv_congr {β M : Type} [Nonempty M] {next next' : M → Game β} (c : BitCode M)
    {K : ∀ m, BitCodes (next m)} {K' : ∀ m, BitCodes (next' m)}
    (after : ∀ m, (⟨next m, K m⟩ : Σ g : Game β, BitCodes g) = ⟨next' m, K' m⟩) :
    (⟨Game.recv M next, BitCodes.ofRecv c K⟩ : Σ g : Game β, BitCodes g) =
      ⟨Game.recv M next', BitCodes.ofRecv c K'⟩ := by
  obtain rfl : next = next' := funext fun m => congrArg Sigma.fst (after m)
  obtain rfl : K = K' := funext fun m => eq_of_heq (Sigma.mk.inj (after m)).2
  rfl

end ProtogaLattice.Compression.Game.BitCodes

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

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
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The game after a first message**, around the argument `arg`: the draw of the positions,
with the consistency point, the main message, the batching challenge, the argument and the
result below it. -/
noncomputable def afterFirstWith (arg : S.Argument) (f : S.First) :
    Game (Option (R.CoinTranscript Ds E)) :=
  Pos.node (S.gameWith arg) (some ⟨some f, none⟩)

/-- The codes of the game after a first message, from codes of the game. -/
noncomputable def firstCodesWith (arg : S.Argument) (codes : BitCodes (S.gameWith arg))
    (f : S.First) : BitCodes (S.afterFirstWith arg f) :=
  (show BitCode (Option S.First) × ∀ _ : Option S.First, BitCodes (_ : Game _) from codes).2
    (some f)

/-- **The game after a main message**, around the argument `arg`: the batching challenge, the
argument and the result. -/
noncomputable def afterMainWith (arg : S.Argument) (f : S.First) (x : SpotCoins Ds)
    (point : Fin ℓz → E) (m : S.Main) : Game (Option (R.CoinTranscript Ds E)) :=
  .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
      (S.body f m)) fun batch =>
    Game.bind (arg (R.placesAt Ds x.lists) f point m batch) fun ok =>
      .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

/-- The codes of the game after a main message: the batching challenge and the argument's
nodes. -/
noncomputable def mainCodesWith (arg : S.Argument) (cE : BitCode E)
    (cA : ∀ pl f point m batch, BitCodes (arg pl f point m batch)) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    BitCodes (S.afterMainWith arg f x point m) :=
  .ofDraw cE fun batch =>
    BitCodes.bind _ (cA (R.placesAt Ds x.lists) f point m batch) _ fun _ => by exact ()

namespace Argued

variable {S} (A : S.Argued)

/-- **The relabelling of the game that maps each first message** by `norm₁`, where the game
after `norm₁ f` is the game after `f`, **and each main message** by `norm`. -/
noncomputable def relabelBoth (norm₁ : S.First → S.First) (norm : S.First → S.Main → S.Main)
    (first : ∀ f, S.afterFirstWith A.argument (norm₁ f) = S.afterFirstWith A.argument f)
    (reads : A.Reads norm) : Relabel A.game :=
  show Relabel (Game.recv (Option S.First) _) from
    ⟨⟨Option.map norm₁, fun
      | none => rfl
      | some f => first f⟩, fun
      | none => ()
      | some f => fun x point =>
        show Relabel (Game.recv (Option S.Main) _) from
          ⟨⟨Option.map (norm f), fun
            | none => rfl
            | some m => reads.after f x point m⟩, fun
            | none => ()
            | some m => Relabel.id (A.after f x point m)⟩⟩

variable {A} {cF : BitCode S.First} {cM : BitCode S.Main} {cS : BitCode (SpotCoins Ds)}
  {cE : BitCode E} {cA : ∀ pl f point m batch, BitCodes (A.argument pl f point m batch)}

/-- **The mapped position of a position whose mapped first message is sized and whose mapped
main message is sized, is sized**, at codes with every other coin and message sized, where
the codes after `norm₁ f` are the codes after `f`. -/
theorem sizedPos_relabelBoth (spot : ∀ x, cS.Sized x) (field : ∀ e, cE.Sized e)
    (argument : ∀ pl f point m batch, BitCodes.Total _ (cA pl f point m batch))
    (norm₁ : S.First → S.First) (norm : S.First → S.Main → S.Main)
    (first : ∀ f, S.afterFirstWith A.argument (norm₁ f) = S.afterFirstWith A.argument f)
    (codes : ∀ f, HEq (S.firstCodesWith A.argument (A.gameCodes cF cM cS cE cA) f)
      (S.firstCodesWith A.argument (A.gameCodes cF cM cS cE cA) (norm₁ f)))
    (reads : A.Reads norm) :
    ∀ p : Pos A.game,
      A.PosOn (fun f => cF.Sized (norm₁ f)) (fun f m => cM.Sized (norm f m)) p →
      BitCodes.SizedPos A.game (A.gameCodes cF cM cS cE cA)
        (Relabel.pos A.game (A.relabelBoth norm₁ norm first reads) p)
  | none, _ => trivial
  | some ⟨none, _⟩, _ => ⟨trivial, trivial⟩
  | some ⟨some f, none⟩, sized => by
    refine ⟨sized, (BitCodes.sizedPos_cast (first f).symm (codes f) _).mpr ?_⟩
    exact trivial
  | some ⟨some f, some ⟨x, none⟩⟩, sized => by
    refine ⟨sized, (BitCodes.sizedPos_cast (first f).symm (codes f) _).mpr ?_⟩
    exact ⟨spot x, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨_, none⟩⟩⟩, sized => by
    refine ⟨sized, (BitCodes.sizedPos_cast (first f).symm (codes f) _).mpr ?_⟩
    exact ⟨spot x, fun _ => field _, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨_, some ⟨none, _⟩⟩⟩⟩, sized => by
    refine ⟨sized, (BitCodes.sizedPos_cast (first f).symm (codes f) _).mpr ?_⟩
    exact ⟨spot x, fun _ => field _, trivial, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, _⟩⟩⟩⟩, both => by
    refine ⟨both.1, (BitCodes.sizedPos_cast (first f).symm (codes f) _).mpr ?_⟩
    exact ⟨spot x, fun _ => field _, both.2,
      BitCodes.Total.sizedPos _ _ (afterCodes_total field argument f x point (norm f m)) _⟩

end Argued

namespace Solved

variable {S} {D : S.Solved}

omit [DecidableEq K] in
/-- **A map of the main messages that a register does not tell from the identity is one that
the register on any first table does not tell from it**, at the decoded first message. -/
theorem Reads.freed {norm : S.First → S.Main → S.Main} (reads : D.Reads norm)
    (Φ : D.groups.Free) (P : Φ.Public) :
    (D.freed Φ P).Reads fun f m => norm (Φ.decode f) m :=
  ⟨fun f => reads.body (Φ.decode f), fun f => reads.shown (Φ.decode f),
    fun f => reads.main (Φ.decode f), fun pl f => reads.sideTruth pl (Φ.decode f),
    fun pl f => reads.sideRound pl (Φ.decode f)⟩

variable (D) (Φ : D.groups.Free) (P : Φ.Public)

/-- The first message with a table that is read as `d` on the cells `c` with the table `t`,
and no other. -/
private def pointFree (d : S.First) (c : ℕ → Bool) (t : ℕ → E)
    (reads : ∀ m x, S.table d m x =
      if c x then t x else if D.groups.early x then 0 else D.groups.main m x) :
    D.groups.Free :=
  ⟨Unit, fun _ => d, fun _ => c, fun _ => t, fun _ => reads⟩

private def pointPublic {Φ : D.groups.Free} (P : Φ.Public) (d : S.First) (c : ℕ → Bool)
    (t : ℕ → E)
    (reads : ∀ m x, S.table d m x =
      if c x then t x else if D.groups.early x then 0 else D.groups.main m x)
    (unread : ∀ pl point m batch,
      unreadCells D.groups.early c = P.mask (S.view pl d point m batch))
    (inside : ∀ x, c x = true → D.groups.early x = true) :
    (pointFree D d c t reads).Public :=
  ⟨P.mask, fun pl _ => unread pl, fun _ => inside⟩

private noncomputable def pointAfter {Φ : D.groups.Free} {P : Φ.Public}
    (C : (D.freed Φ P).MessageCodes) (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main)
    (d : S.First) (c : ℕ → Bool) (t : ℕ → E)
    (reads : ∀ m x, S.table d m x =
      if c x then t x else if D.groups.early x then 0 else D.groups.main m x)
    (unread : ∀ pl point m batch,
      unreadCells D.groups.early c = P.mask (S.view pl d point m batch))
    (inside : ∀ x, c x = true → D.groups.early x = true) :
    Σ g : Game (Option (R.CoinTranscript Ds E)), BitCodes g :=
  let C' : (D.freed (pointFree D d c t reads)
      (pointPublic D P d c t reads unread inside)).MessageCodes :=
    ⟨BitCode.unit, C.main, C.spot, C.field, C.head, C.tail, C.sent⟩
  ⟨DirectCloseCoin.afterMainWith _ (D.freed (pointFree D d c t reads)
      (pointPublic D P d c t reads unread inside)).argument () x point m,
    DirectCloseCoin.mainCodesWith _ _ C'.field (argumentCodes C') () x point m⟩

/-- **The game of the register on any first table after a first message, with its codes, is
a function of the decoded message, the cells that are read and the committed table.** Two
first messages with these three equal have one game after them and the same codes. -/
theorem freed_first_congr (C : (D.freed Φ P).MessageCodes) {f f' : Φ.First}
    (decode : Φ.decode f = Φ.decode f') (cells : Φ.cells f = Φ.cells f')
    (table : Φ.table f = Φ.table f') :
    (⟨(Φ.setup P).afterFirstWith (D.freed Φ P).argument f,
        (Φ.setup P).firstCodesWith _ (bitCodes C) f⟩ :
      Σ g : Game (Option (R.CoinTranscript Ds E)), BitCodes g) =
      ⟨(Φ.setup P).afterFirstWith (D.freed Φ P).argument f',
        (Φ.setup P).firstCodesWith _ (bitCodes C) f'⟩ := by
  have point : ∀ x pt m (d d' : S.First) (c c' : ℕ → Bool) (t t' : ℕ → E) reads reads' unread
      unread' inside inside', d = d' → c = c' → t = t' →
      pointAfter D C x pt m d c t reads unread inside =
        pointAfter D C x pt m d' c' t' reads' unread' inside' := by
    intro x pt m d d' c c' t t' reads reads' unread unread' inside inside' one two three
    subst one two three
    rfl
  refine BitCodes.draw_congr C.spot (congrArg S.spotExceptions decode) fun x => ?_
  refine BitCodes.draw_congr (BitCode.vec C.field ℓz)
    (congrArg (fun d => pointExceptions S.generator (S.opening d)) decode) fun pt => ?_
  refine BitCodes.recv_congr (BitCode.option C.main) fun o => ?_
  cases o with
  | none => rfl
  | some m =>
    exact point x pt m (Φ.decode f) (Φ.decode f') (Φ.cells f) (Φ.cells f') (Φ.table f)
      (Φ.table f') (Φ.reads f) (Φ.reads f') (fun pl => P.unread pl f)
      (fun pl => P.unread pl f') (P.inside f) (P.inside f') decode cells table

end Solved

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
