import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalImage

/-!
# Variant R: where the map of the trees sends a kept position, around any argument with public
rounds

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalImage` shows, for the first register's argument, what the image of a kept
position under the map of the trees is made of. Here is the same theorem for the game around
any argument with public rounds and one test (`DirectCloseCoin.Argued`): the map along the
tables of the commitments sends a kept position to a position whose first table is the table
of a truncated first table and whose main table, if the path has one, is the table of a
truncated main table.

* `Argued.PosOn.mono`: the condition of a position is monotone in its two predicates.
* `Argued.Truncation.fine_pos_on`: **the image of a kept position holds tables of truncated
  tables.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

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
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} {A : S.Argued} {sized : Shown → Prop}

theorem PosOn.mono {QF QF' : S.First → Prop} {QM QM' : S.First → S.Main → Prop}
    (first : ∀ f, QF f → QF' f) (main : ∀ f m, QF f → QM f m → QM' f m) :
    ∀ p : Pos A.game, A.PosOn QF QM p → A.PosOn QF' QM' p
  | none, _ => trivial
  | some ⟨none, _⟩, _ => trivial
  | some ⟨some f, none⟩, here => first f here
  | some ⟨some f, some ⟨_, none⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, none⟩⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨none, _⟩⟩⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨first f both.1, main f m both.1 both.2⟩

namespace Truncation

variable {T₁ T₂ : Type} (U : A.Truncation sized T₁ T₂) {Key : Type}

/-- **The image of a kept position holds tables of truncated tables.** The map of the trees
along the tables of the commitments sends a position that it keeps to a position of the
table game whose first table is the table of a truncated first table, and whose main table,
if the path has one, is the table of a truncated main table. -/
theorem fine_pos_on (key : Key)
    (p : Pos ((A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key))
    (live : (A.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).Live p) :
    A.PosOn (fun f => ∃ t, U.lift₁ t = f) (fun _ m => ∃ u, U.lift₂ u = m)
      ((A.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).pos p) := by
  classical
  match p with
  | none => exact Emb.cast_recv_pos_none A.game_eq.symm _ _ _ rfl (A.PosOn _ _) trivial
  | some ⟨m, p'⟩ =>
    refine Emb.cast_recv_pos_some A.game_eq.symm _ (fun m => (U.tables Key).1 m)
      (fun m => A.restEmb sized U.commit₂ U.argue key m.1 ((U.tables Key).1 m) m.2
        ((U.tables Key).2 m.1)) rfl (A.PosOn _ _) m p' ?_
    have live₁ : (A.restEmb sized U.commit₂ U.argue key m.1 (m.2.map U.lift₁) m.2
        (U.restTables Key m.1)).Live p' := (Emb.cast_live A.game_eq.symm _ _).mp live
    obtain ⟨x₁, f, clear, first, seen⟩ := A.restEmb_live sized U.commit₂ U.argue key _ _ _ _ p'
      live₁
    obtain ⟨x₁', c₁⟩ := m
    obtain rfl : x₁' = some x₁ := clear
    rcases c₁ with _ | t
    · cases first
    obtain rfl : U.lift₁ t = f := Option.some.inj first
    have unfolded : A.restEmb sized U.commit₂ U.argue key (some x₁) (some (U.lift₁ t)) (some t)
          (U.restTables Key (some x₁)) =
        .draw fun x => .draw fun point =>
          .recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            A.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2 :=
      dite_eq_left seen
    match p' with
    | none =>
      exact Emb.cast_draw_pos_none _ _ _ unfolded
        (fun q₁ => A.PosOn _ _ (some ⟨some (U.lift₁ t), q₁⟩)) ⟨t, rfl⟩
    | some ⟨x, p₂⟩ =>
      refine Emb.cast_draw_pos_some _ _ _ unfolded
        (fun q₁ => A.PosOn _ _ (some ⟨some (U.lift₁ t), q₁⟩)) x p₂ ?_
      match p₂ with
      | none =>
        exact Emb.cast_draw_pos_none _ _ _ rfl
          (fun q₂ => A.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, q₂⟩⟩)) ⟨t, rfl⟩
      | some ⟨point, p₃⟩ =>
        refine Emb.cast_draw_pos_some _ _
          (fun point => Emb.recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            A.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
          (fun q₂ => A.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, q₂⟩⟩)) point p₃ ?_
        match p₃ with
        | none =>
          exact Emb.cast_recv_pos_none _ _ (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂)
            (fun m₂ => A.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
            (fun q₃ => A.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, some ⟨point, q₃⟩⟩⟩))
            ⟨t, rfl⟩
        | some ⟨m₂, p₄⟩ =>
          refine Emb.cast_recv_pos_some _ _ (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂)
            (fun m₂ => A.mainEmb sized U.argue key x₁.1 (U.lift₁ t) seen x point (some t) m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2) rfl
            (fun q₃ => A.PosOn _ _ (some ⟨some (U.lift₁ t), some ⟨x, some ⟨point, q₃⟩⟩⟩))
            m₂ p₄ ?_
          obtain ⟨x₂, c₂⟩ := m₂
          rcases c₂ with _ | u
          · exact ⟨t, rfl⟩
          · exact ⟨⟨t, rfl⟩, u, rfl⟩

end Truncation

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued
