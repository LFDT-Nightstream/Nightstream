import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedWitness
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalClass

/-!
# Variant R: what the class of committed provers at the truncated codes leaves out, around any
argument with public rounds

Decision records: `paper/decisions/DR-050-final-composition.md` and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalClass` shows, for the first register's argument, that the positions of the
committed game that the codes read through the map of the trees leave out are ones the
committed verifier never accepts through. Here are the same theorems for the game around any
argument with public rounds and one test (`DirectCloseCoin.Argued`).

That is a statement about provers, not about machines. The family found replaces each
restoration at a position that is not kept by its best coins, so it depends on the
permutation and no profile is shown to print it.

* `Argued.fineEmb_not_live_unsized`, `Argued.truncated_class_excludes`: **a prover that the
  class leaves out.**
* `Argued.Truncation.fine_accepted_kept`, `Argued.truncated_accepted_kept`: **every accepted
  path is kept.**
* `Argued.truncated_confined_share`: **a family confined to kept positions is accepted at
  least as often.**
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
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued) (sized : Shown → Prop)

section Map

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
  (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool) (key : Key)

/-- The position after a first message with no clear part, stopped there. -/
noncomputable def unsizedPos (c₁ : Com₁) : Pos ((A.fine sized commit₁ commit₂ argue).real key) :=
  (some ⟨(none, c₁), Pos.stop _⟩ :
    Option (Σ m : Option {x : A.Clear // A.ClearSized x} × Com₁,
      Pos ((A.fineRest sized commit₂ argue m.1).real key ((), m.2))))

/-- **The map of the trees keeps no position after a first message with no clear part**, for
every commitments, every opening argument and every tables. -/
theorem fineEmb_not_live_unsized (w : (A.fine sized commit₁ commit₂ argue).protocol.Tables)
    (c₁ : Com₁) :
    ¬ (A.fineEmb sized commit₂ argue key commit₁ w).Live
      (A.unsizedPos sized commit₁ commit₂ argue key c₁) := fun live =>
  (Emb.cast_live _ _ _).mp live

/-- **The map of the trees keeps the root**, for every tables. -/
theorem fineEmb_live_root (w : (A.fine sized commit₁ commit₂ argue).protocol.Tables) :
    (A.fineEmb sized commit₂ argue key commit₁ w).Live
      (none : Option (Σ m : Option {x : A.Clear // A.ClearSized x} × Com₁,
        Pos ((A.fineRest sized commit₂ argue m.1).real key ((), m.2)))) :=
  (Emb.cast_live _ _ _).mpr trivial

omit [DecidableEq K] [Nonempty Com₁] [Nonempty Com₂] in
theorem tailEmb_kept (plain : ∀ c₁ c₂ v, ∃ ok, argue key c₁ c₂ v = Game.pure ok) (x₁ : A.Clear)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (x₂ : Shown) (batch : E) (f : S.First) (m : S.Main)
    (cs : (Unit × Com₁) × Com₂)
    (steps : List (Step ((A.fineTail argue x₁ x point x₂ batch).real key cs)))
    (p : Pos ((A.fineTail argue x₁ x point x₂ batch).real key cs)) (b : A.FineView × Bool)
    (followed : follow _ steps p = some b) :
    (A.tailEmb argue key x₁ x point x₂ batch f m cs).Kept p :=
  TGame.emb_kept _ _ _ key (f, m) (fun c _ => plain c.1 c.2 _) _ _ _ cs steps p b followed

end Map

namespace Truncation

variable {A sized} {T₁ T₂ : Type} (U : A.Truncation sized T₁ T₂) {Key : Type}

omit [DecidableEq K] in
theorem branch_kept (key : Key) (x₁ : A.Clear) (f : S.First) (h₁ : x₁ = A.clear (S.opening f).seen)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (c₁ : Option T₁)
    (first : c₁.map U.lift₁ = some f) :
    ∀ (x₂ : Option {x : Shown // sized x}) (c₂ : Option T₂)
      (steps : List (Step ((A.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂))))
      (p : Pos ((A.fineBranch sized U.argue x₁ x point x₂).real key (((), c₁), c₂)))
      (v : A.FineView), follow _ steps p = some (v, true) →
      (A.mainEmb sized U.argue key x₁ f h₁ x point c₁ x₂ (c₂.map U.lift₂) c₂).Kept p := by
  classical
  rintro (_ | x₂) c₂ steps p v followed
  · have ends := U.branch_ends key x₁ x point c₁ c₂ none fun _ _ _ same => by cases same
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)
  by_cases opens : ∃ o batch, A.ClearOpens (c₁.map U.lift₁) (c₂.map U.lift₂)
      (some (x₁, x, point, some ((x₂.1, o), batch)))
  · obtain ⟨o, batch₀, accepted⟩ := opens
    obtain ⟨f', m, first', second, -, shown, -⟩ := U.argue_accepts accepted
    obtain rfl : f = f' := Option.some.inj (first.symm.trans first')
    rw [second]
    have unfolded : A.mainEmb sized U.argue key x₁ f h₁ x point c₁ (some x₂) (some m) c₂ =
        .draw fun batch => Emb.cast (A.argument_bind_eq x₁ x₂.1 x point batch f m h₁ shown)
          (A.tailEmb U.argue key x₁ x point x₂.1 batch f m (((), c₁), c₂)) :=
      dite_eq_left shown
    rw [unfolded]
    match p with
    | none => exact absurd followed (by simp [fineBranch, CommitProtocol.real, follow])
    | some ⟨batch, p'⟩ =>
      have followed' : follow ((A.fineTail U.argue x₁ x point x₂.1 batch).real key
          (((), c₁), c₂)) (steps.filterMap (Step.belowDraw batch)) p' = some (v, true) := by
        have h := followed
        simp only [fineBranch, CommitProtocol.real, follow] at h
        split_ifs at h
        exact h
      have inner := (Emb.cast_kept (A.argument_bind_eq x₁ x₂.1 x point batch f m h₁ shown) _
        p').mpr (A.tailEmb_kept U.argue key (fun _ _ _ => ⟨_, rfl⟩) x₁ x point x₂.1 batch f m
          (((), c₁), c₂) _ p' _ followed')
      exact ⟨inner.1, trivial, inner.2⟩
  · have ends := U.branch_ends key x₁ x point c₁ c₂ (some x₂) fun x₂' o batch same accepted =>
      opens ⟨o, batch, by cases same; exact accepted⟩
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)

theorem rest_kept (key : Key) (c₁ : Option T₁) :
    ∀ (x₁ : Option {x : A.Clear // A.ClearSized x})
      (steps : List (Step ((A.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁))))
      (p : Pos ((A.fineRest sized U.commit₂ U.argue x₁).real key ((), c₁))) (v : A.FineView),
      follow _ steps p = some (v, true) →
      (A.restEmb sized U.commit₂ U.argue key x₁ (c₁.map U.lift₁) c₁
        (U.restTables Key x₁)).Kept p := by
  classical
  rintro (_ | x₁) steps p v followed
  · have ends := U.rest_ends key c₁ none fun _ _ _ _ _ _ _ same => by cases same
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)
  by_cases opens : ∃ x point c₂ x₂ o batch, A.ClearOpens (c₁.map U.lift₁)
      ((c₂ : Option T₂).map U.lift₂) (some (x₁.1, x, point, some ((x₂, o), batch)))
  · obtain ⟨x₀, point₀, c₂, x₂, o, batch, accepted⟩ := opens
    obtain ⟨f, m, first, -, seen, -, -⟩ := U.argue_accepts accepted
    rw [first]
    have unfolded : A.restEmb sized U.commit₂ U.argue key (some x₁) (some f) c₁
          (U.restTables Key (some x₁)) =
        .draw fun x => .draw fun point =>
          .recv (fun m₂ => (U.restTables Key (some x₁) x point).1 m₂) fun m₂ =>
            A.mainEmb sized U.argue key x₁.1 f seen x point c₁ m₂.1
              ((U.restTables Key (some x₁) x point).1 m₂) m₂.2 :=
      dite_eq_left seen
    rw [unfolded]
    match p with
    | none => exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, none⟩ =>
      exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, some ⟨point, none⟩⟩ =>
      exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, some ⟨point, some ⟨m₂, p'⟩⟩⟩ =>
      have followed' : follow ((A.fineBranch sized U.argue x₁.1 x point m₂.1).real key
          (((), c₁), m₂.2)) (((steps.filterMap (Step.belowDraw x)).filterMap
            (Step.belowDraw point)).filterMap (Step.belowRecv m₂)) p' = some (v, true) := by
        have h := followed
        simp only [fineRest, CommitProtocol.real, follow] at h
        split_ifs at h
        exact h
      have inner := U.branch_kept key x₁.1 f seen x point c₁ first m₂.1 m₂.2 _ p' v followed'
      exact ⟨inner.1, trivial, trivial, inner.2⟩
  · have ends := U.rest_ends key c₁ (some x₁) fun x₁' x point c₂ x₂ o batch same accepted =>
      opens ⟨x, point, c₂, x₂, o, batch, by cases same; exact accepted⟩
    exact absurd (Game.follow_ends _ ends steps p _ followed) (by simp)

/-- **Every path that the committed verifier of the truncated tables accepts is kept by the
map of the trees along the tables of the commitments**, with each draw on it. -/
theorem fine_accepted_kept (key : Key)
    (steps : List (Step ((A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key)))
    (p : Pos ((A.fine sized (U.commit₁ (Key := Key)) U.commit₂ U.argue).real key))
    (v : A.FineView) (followed : follow _ steps p = some (v, true)) :
    (A.fineEmb sized U.commit₂ U.argue key U.commit₁ (U.tables Key)).Kept p := by
  match p with
  | none => exact absurd followed (by simp [Committed.real, follow])
  | some ⟨m, p'⟩ =>
    have followed' : follow ((A.fineRest sized U.commit₂ U.argue m.1).real key ((), m.2))
        (steps.filterMap (Step.belowRecv m)) p' = some (v, true) := by
      have h := followed
      simp only [Committed.real, follow] at h
      exact h
    have inner := U.rest_kept key m.2 m.1 _ p' v followed'
    exact (Emb.cast_kept A.game_eq.symm _ _).mpr ⟨inner.1, inner.2⟩

end Truncation

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}
  {T₁ T₂ : Type} (U : ∀ seed, (A seed).Truncation sized T₁ T₂) {Key : Type}
  (key : List UInt8 → Key) {α : Type}

/-- **The positions of the committed game of the truncated tables that the map of the trees
keeps**, along the tables of the commitments. The codes `truncatedCodes` read a move at no
other position. -/
def TruncatedKept (seed : List UInt8) :
    Pos ((truncatedProtocol U seed).real (key seed)) → Prop :=
  ((A seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed) (U seed).commit₁
    (truncatedTables U Key seed)).Live

/-- **A prover of the committed game of the truncated tables that is in no profile's class
at `truncatedCodes`**, whatever the codes of the table game: the one that names the path
stopped after a first message with no clear part. So the class at these codes is not all
provers. The committed verifier accepts no such path (`truncated_accepted_kept`). -/
theorem truncated_class_excludes
    (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (A seed).game α)
    (c₁ : Option T₁) (a : α) (profile : MachineProfile) (tape : ℕ) :
    ¬ Restorer.Prints (g := fun seed => (truncatedProtocol U seed).real (key seed)) profile tape
      (truncatedCodes U key codesT)
      (fun seed _ => Restorer.name ((A seed).unsizedPos sized (U seed).commit₁ (U seed).commit₂
        (U seed).argue (key seed) c₁) a) := by
  rintro ⟨-, play, -, reads⟩
  have read := reads (fun _ => 0) (fun _ => false) [] _ (Restorer.Plays.name _ a)
  exact (A _).fineEmb_not_live_unsized sized _ _ _ _ _ c₁ (Restorer.Codes.pull_move read).1

/-- **Every family in the class at `truncatedCodes` names kept positions alone.** -/
theorem truncated_class_names
    (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (A seed).game α)
    {profile : MachineProfile} {tape : ℕ}
    {prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (truncatedProtocol U) key α tape}
    (prints : Restorer.Prints (g := fun seed => (truncatedProtocol U seed).real (key seed))
      profile tape (truncatedCodes U key codesT) prover)
    (z : Fin 32 → UInt8) (b : Fin tape → Bool) :
    (prover (List.ofFn z) b).Names (TruncatedKept U key (List.ofFn z)) :=
  (Restorer.Prints.along _ codesT prints).1 z b

/-- **Every path that the committed verifier of the truncated tables accepts is at a kept
position, and so is each draw on it.** -/
theorem truncated_accepted_kept (seed : List UInt8)
    (steps : List (Step ((truncatedProtocol U seed).real (key seed))))
    (p : Pos ((truncatedProtocol U seed).real (key seed))) (v : (A seed).FineView)
    (followed : follow _ steps p = some (v, true)) :
    TruncatedKept U key seed p ∧
      Pos.Answered _ (fun q' _ => TruncatedKept U key seed q') p :=
  (U seed).fine_accepted_kept (key seed) steps p v followed

/-- **A family confined to kept positions is accepted at least as often.** For every family
of provers of the committed games of the truncated tables and every sets `Bad` of views,
some family on the same tape restores and names kept positions alone, restores at most as
often at every seed and tape, and is accepted with a view in `Bad` at least as often, at the
fixed permutation. The family found is a family of provers and no machine is shown to print
it. -/
theorem truncated_confined_share {tape : ℕ} (Bad : ∀ seed, (A seed).FineView → Prop)
    (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (truncatedProtocol U) key α tape) :
    ∃ confined : CommittedProvers (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (truncatedProtocol U) key α tape,
      (∀ seed b, (confined seed b).Names (TruncatedKept U key seed)) ∧
      (∀ seed b n, (prover seed b).AtMost n → (confined seed b).AtMost n) ∧
      acceptedShare (truncatedProtocol U) key (fun _ : Unit => answer σ) prover Bad ≤
        acceptedShare (truncatedProtocol U) key (fun _ : Unit => answer σ) confined Bad := by
  have each := fun (seed : List UInt8) (b : Fin tape → Bool) =>
    Emb.exists_names_live
      ((A seed).fineEmb sized (U seed).commit₂ (U seed).argue (key seed) (U seed).commit₁
        (truncatedTables U Key seed)) (answer σ)
      (fun y : (A seed).FineView × Bool => y.2 = true ∧ Bad seed y.1) _
      ((A seed).fineEmb_live_root sized _ _ _ (key seed) _)
      (fun steps p y followed holds => (U seed).fine_accepted_kept (key seed) steps p y.1
        (by rw [followed]; exact congrArg some (Prod.ext rfl holds.1)))
      (prover seed b)
  choose confined names atMost le using each
  refine ⟨confined, names, fun seed b n => atMost seed b n, seedMean_mono fun z b => ?_⟩
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun _ _ => ?_) (Nat.cast_nonneg _)
  refine (Interaction.prob_mono _ _ ?_).trans
    ((le (List.ofFn z) b).trans (Interaction.prob_mono _ _ ?_))
  · rintro _ y ⟨v, followed, bad⟩
    exact ⟨(v, true), followed, rfl, bad⟩
  · rintro _ y ⟨⟨v, ok⟩, followed, accepted, bad⟩
    obtain rfl : ok = true := accepted
    exact ⟨v, followed, bad⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
