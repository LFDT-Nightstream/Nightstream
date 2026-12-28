import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinSized

/-!
# Variant R: where the map of the trees sends a kept position

Decision record: `paper/decisions/DR-050-final-composition.md`.

`truncated_honest_of_prints` asks one machine to print the image, under the map of the
trees, of the honest family of the committed games. This file shows what the image is made
of: the map along the tables of the commitments sends a kept position to a position whose
first table is the table of a truncated first table and whose main table, if the path has
one, is the table of a truncated main table (`Truncation.fine_pos_on`). So at codes of the
table game that size those tables, the image restores and names sized positions alone
(`sizedPos_of_on`, `Restorer.Names.along`).

* `Emb.cast_recv_pos_none`, `Emb.cast_recv_pos_some`, `Emb.cast_draw_pos_none`,
  `Emb.cast_draw_pos_some`: the image of a position under a map into an equal game.
* `Restorer.Names.along`: the mapped prover names the images of the prover's positions.
* `DirectCloseCoin.sizedPos_of_on`: a position with a sized first table and a sized main
  table is sized.
* `DirectCloseCoin.Truncation.fine_pos_on`: **the image of a kept position holds tables of
  truncated tables.**
-/

namespace ProtogaLattice.Compression.Game

variable {T F α β β' : Type}

theorem draw_next_eq {C : Type} [Fintype C] [Nonempty C] {bad₁ bad₂ : Finset C}
    {k k' : C → Game β'} (same : Game.draw C bad₁ k' = Game.draw C bad₂ k) (c : C) :
    k' c = k c := by
  cases same
  rfl

theorem recv_next_eq {M : Type} [Nonempty M] {k k' : M → Game β'}
    (same : Game.recv M k' = Game.recv M k) (m : M) : k' m = k m := by
  cases same
  rfl

namespace Emb

theorem cast_draw_pos_none {C : Type} [Fintype C] [Nonempty C] {bad bad₁ bad₂ : Finset C}
    {next : C → Game β} {k k' : C → Game β'}
    (same : Game.draw C bad₁ k' = Game.draw C bad₂ k)
    (e₀ : Emb (Game.draw C bad next) (Game.draw C bad₁ k')) (e : ∀ c, Emb (next c) (k' c))
    (is : e₀ = Emb.draw e) (Q : Pos (Game.draw C bad₂ k) → Prop)
    (here : Q (none : Option (Σ c : C, Pos (k c)))) :
    Q ((e₀.cast same).pos (none : Option (Σ c : C, Pos (next c)))) := by
  cases same
  subst is
  exact here

theorem cast_draw_pos_some {C : Type} [Fintype C] [Nonempty C] {bad bad₁ bad₂ : Finset C}
    {next : C → Game β} {k k' : C → Game β'}
    (same : Game.draw C bad₁ k' = Game.draw C bad₂ k)
    (e₀ : Emb (Game.draw C bad next) (Game.draw C bad₁ k')) (e : ∀ c, Emb (next c) (k' c))
    (is : e₀ = Emb.draw e) (Q : Pos (Game.draw C bad₂ k) → Prop) (c : C) (p : Pos (next c))
    (below : Q (some ⟨c, ((e c).cast (draw_next_eq same c)).pos p⟩ :
      Option (Σ c : C, Pos (k c)))) :
    Q ((e₀.cast same).pos (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c)))) := by
  cases same
  subst is
  exact below

theorem cast_recv_pos_none {M M' : Type} [Nonempty M] [Nonempty M'] {next : M → Game β}
    {k k' : M' → Game β'} (same : Game.recv M' k' = Game.recv M' k)
    (e₀ : Emb (Game.recv M next) (Game.recv M' k')) (f : M → M')
    (e : ∀ m, Emb (next m) (k' (f m))) (is : e₀ = Emb.recv f e)
    (Q : Pos (Game.recv M' k) → Prop) (here : Q (none : Option (Σ m : M', Pos (k m)))) :
    Q ((e₀.cast same).pos (none : Option (Σ m : M, Pos (next m)))) := by
  cases same
  subst is
  exact here

theorem cast_recv_pos_some {M M' : Type} [Nonempty M] [Nonempty M'] {next : M → Game β}
    {k k' : M' → Game β'} (same : Game.recv M' k' = Game.recv M' k)
    (e₀ : Emb (Game.recv M next) (Game.recv M' k')) (f : M → M')
    (e : ∀ m, Emb (next m) (k' (f m))) (is : e₀ = Emb.recv f e)
    (Q : Pos (Game.recv M' k) → Prop) (m : M) (p : Pos (next m))
    (below : Q (some ⟨f m, ((e m).cast (recv_next_eq same (f m))).pos p⟩ :
      Option (Σ m : M', Pos (k m)))) :
    Q ((e₀.cast same).pos (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m)))) := by
  cases same
  subst is
  exact below

end Emb

/-- **The mapped prover names the images of the prover's positions.** -/
theorem Restorer.Names.along {g : Game β} {g' : Game β'} (e : Emb g g') {Q : Pos g → Prop}
    {Q' : Pos g' → Prop} (imp : ∀ p, Q p → Q' (e.pos p)) {X : Restorer T F g α}
    (names : X.Names Q) : (X.along e).Names Q' := by
  induction names with
  | query h ih => exact .query ih
  | restore here h ih => exact .restore (imp _ here) fun c => ih _
  | name a here => exact .name a (imp _ here)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {S : R.DirectCloseCoin Ds Shown O E} {sized : Shown → Prop}

/-- **A position whose first table is sized and whose main table, if the path has one, is
sized, is sized**, at codes with every other coin and message sized. -/
theorem sizedPos_of_on {C : S.MessageCodes} (total : C.Total) :
    ∀ p : Pos S.game, S.PosOn C.first.Sized (fun _ m => C.main.Sized m) p →
      BitCodes.SizedPos S.game (bitCodes C) p
  | none, _ => trivial
  | some ⟨none, _⟩, _ => ⟨trivial, trivial⟩
  | some ⟨some _, none⟩, first => ⟨first, trivial⟩
  | some ⟨some _, some ⟨x, none⟩⟩, first => ⟨first, total.spot x, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, none⟩⟩⟩, first =>
    ⟨first, total.spot x, fun _ => total.field _, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, some ⟨none, _⟩⟩⟩⟩, first =>
    ⟨first, total.spot x, fun _ => total.field _, trivial, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨both.1, total.spot x, fun _ => total.field _, both.2,
      BitCodes.Total.sizedPos _ _ (afterCodes_total total f x point m) _⟩

namespace Truncation

variable {T₁ T₂ : Type} (U : S.Truncation sized T₁ T₂) {Key : Type}

/-- **The image of a kept position holds tables of truncated tables.** The map of the trees
along the tables of the commitments sends a position that it keeps to a position of the
table game whose first table is the table of a truncated first table, and whose main table,
if the path has one, is the table of a truncated main table. -/
theorem fine_pos_on (key : Key)
    (p : Pos ((S.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key))
    (live : (S.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).Live p) :
    S.PosOn (fun f => ∃ t, U.lift₁ t = f) (fun _ m => ∃ u, U.lift₂ u = m)
      ((S.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).pos p) := by
  classical
  match p with
  | none => exact Emb.cast_recv_pos_none S.game_eq.symm _ _ _ rfl (S.PosOn _ _) trivial
  | some ⟨m, p'⟩ =>
    refine Emb.cast_recv_pos_some S.game_eq.symm _ (fun m => (U.tables Key).1 m)
      (fun m => S.restEmb sized U.commit₂ U.argue key m.1 ((U.tables Key).1 m) m.2
        ((U.tables Key).2 m.1)) rfl (S.PosOn _ _) m p' ?_
    have live₁ : (S.restEmb sized U.commit₂ U.argue key m.1 (m.2.map U.lift₁) m.2
        (U.restTables Key m.1)).Live p' := (Emb.cast_live S.game_eq.symm _ _).mp live
    obtain ⟨x₁, f, clear, first, seen⟩ := S.restEmb_live sized U.commit₂ U.argue key _ _ _ _ p'
      live₁
    obtain ⟨x₁', c₁⟩ := m
    obtain rfl : x₁' = some x₁ := clear
    rcases c₁ with _ | t
    · cases first
    obtain rfl : U.lift₁ t = f := Option.some.inj first
    have unfolded : S.restEmb sized U.commit₂ U.argue key (some x₁) (some (U.lift₁ t)) (some t)
          (U.restTables Key (some x₁)) =
        .draw fun x => .draw fun point =>
          .recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            S.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2 :=
      dite_eq_left seen
    match p' with
    | none =>
      exact Emb.cast_draw_pos_none _ _ _ unfolded
        (fun q₁ => S.PosOn _ _ (some ⟨some (U.lift₁ t), q₁⟩)) ⟨t, rfl⟩
    | some ⟨x, p₂⟩ =>
      refine Emb.cast_draw_pos_some _ _ _ unfolded
        (fun q₁ => S.PosOn _ _ (some ⟨some (U.lift₁ t), q₁⟩)) x p₂ ?_
      match p₂ with
      | none =>
        exact Emb.cast_draw_pos_none _ _ _ rfl
          (fun q₂ => S.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, q₂⟩⟩)) ⟨t, rfl⟩
      | some ⟨point, p₃⟩ =>
        refine Emb.cast_draw_pos_some _ _
          (fun point => Emb.recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            S.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
          (fun q₂ => S.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, q₂⟩⟩)) point p₃ ?_
        match p₃ with
        | none =>
          exact Emb.cast_recv_pos_none _ _ (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂)
            (fun m₂ => S.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
            (fun q₃ => S.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, some ⟨point, q₃⟩⟩⟩))
            ⟨t, rfl⟩
        | some ⟨m₂, p₄⟩ =>
          refine Emb.cast_recv_pos_some _ _ (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂)
            (fun m₂ => S.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
            (fun q₃ => S.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, some ⟨point, q₃⟩⟩⟩))
            m₂ p₄ ?_
          obtain ⟨x₂, c₂⟩ := m₂
          rcases c₂ with _ | u
          · exact ⟨t, rfl⟩
          · exact ⟨⟨t, rfl⟩, u, rfl⟩

end Truncation

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
