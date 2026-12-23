import ProtogaLattice.Implementation.FPrime.TwoSlot.Light
import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshVerifier

/-!
# The refresh fold verifier of the two-slot step circuit

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. The refresh step circuit's fold
verifier (`refreshGadget`): the refresh step's verifier at radix `3` with `K` children
(`laneRefreshVerifierFC`) on the refresh proof's slot, with the guard `depth = cap` and the next
depth `0`. As the light one (`lightGadget`), it verifies a fresh instance of either kind with the
light circuit's CCS, so it asks that both kinds' circuits be the same.

* `refreshProofSlot`: a refresh proof's values on columns: the children's commitments, the
  sum-check's rounds, the fresh input's and the children's values and claims, and `F`.
* `rxof_eq`, `refreshVerify_kind`, `refreshVerify_decodes`: the scheme's refresh hashes are
  `laneRefreshStepHash`, the refresh fold of either kind is the light circuit's, and an accepted
  proof decodes.
* `refreshGuard`: `e = 0` or `depth = cap`, one row.
* `refreshGadget`: the gadget, for DR-008's sponge, the same circuit of both kinds, a cap below
  `q` and `K + 1 < 2^32` children.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- The refresh step's proof on columns: the children's commitments, the sum-check's rounds, the
fresh input's values and each child's, the fresh input's claims and each child's, and `F`. -/
def refreshProofSlot (r κ ℓ₀ ℓ₁ kh J t K : ℕ) :
    Slot (LaneRefreshProof Q r 64 κ ℓ₀ ℓ₁ kh J t K) (LRefreshProof Q 64 κ ℓ₀ ℓ₁ kh J t K) :=
  (((rSlot.vec κ).vec K).pair ((((eSlot r).vec kh).vec ℓ₀).pair ((((eSlot r).vec kh).vec ℓ₁).pair
    (((eSlot r).vec J).pair ((((eSlot r).vec J).vec K).pair ((rSlot.vec 2).pair
    (((rSlot.vec 2).vec K).pair (rSlot.vec t)))))))).map
    (fun a => ⟨a.1, a.2.1, a.2.2.1, a.2.2.2.1, a.2.2.2.2.1, a.2.2.2.2.2.1, a.2.2.2.2.2.2.1,
      a.2.2.2.2.2.2.2⟩)
    (fun a => (a.cms, a.lo, a.hi, a.vf, a.vc, a.Yf, a.Yc, a.F)) (fun _ => rfl)
    (fun b => ⟨b.1, b.2.1, b.2.2.1, b.2.2.2.1, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2.1,
      b.2.2.2.2.2.2.2⟩)
    (fun b env => b.eval r env) (fun _ _ => rfl) LRefreshProof.DependsBelow
    (fun _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
      h.2.2.2.2.2.2.2⟩)
    (fun _ _ _ h hm => h.mono hm)

omit [Fact (NonSquare Q r)] in
/-- On DR-008's sponge, a kind's refresh hashes are the refresh step's on that kind's CCS. -/
theorem rxof_eq (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hX : X.sponge = Duplex.v1)
    (kind : CircuitKind) :
    X.rxof kind = laneRefreshStepHash (N := 64) (ℓ₀ := ℓ₀) r X.params X.b (X.cs kind) X.K := by
  show laneRefreshHash X.sponge _ _ _ _ _ _ _ _ _ _ _ = _
  rw [hX]

/-- With the same circuit of both kinds, the refresh fold of a fresh instance of either kind is
the light circuit's. -/
theorem refreshVerify_kind (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hc : X.circuits.refresh = X.circuits.light) (src : CircuitKind) (d L : ℕ)
    (st : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w) (bs : List UInt8) :
    laneRefreshFsVerify (X.rxof src) (X.cs src) d X.K X.b L X.idx X.bits st bs =
      laneRefreshFsVerify (X.rxof .light) (X.cs .light) d X.K X.b L X.idx X.bits st bs := by
  cases src
  · rfl
  · obtain ⟨sponge, params, seed, ⟨cl, cr⟩, w, hw, b, cap, K, idx, bits, zw, app⟩ := X
    dsimp only at hc
    subst hc
    rfl

/-- A proof that the refresh fold accepts decodes. -/
theorem refreshVerify_decodes {N K : ℕ} [NeZero N] (xof : LaneHash Q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement Q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (o : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ)
    (h : laneRefreshFsVerify xof cs d K b L idx bits st bs = some o) :
    ∃ π, decodeLaneRefreshProof (q := Q) (r := r) N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K
      bs = some π := by
  obtain ⟨-, π, hπ, -⟩ := (laneRefreshFsVerify_eq_some_iff_holds xof cs d K b L idx bits st bs
    o).mp h
  exact ⟨π, hπ⟩

variable (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The refresh fold on a decoded proof, on the light circuit's CCS and refresh hashes. -/
def refreshRun (st : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w)
    (π : LaneRefreshProof Q r 64 κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree) (s + 2) t X.K) :
    Option X.shape.Acc :=
  (laneRefreshFsVerify (X.rxof .light) (X.cs .light) 3 X.K X.b (X.cap + 1) X.idx X.bits st
    (encodeLaneRefreshProof π)).map Prod.fst

/-- A refresh proof's bytes decoded, or the proof of zeros when they do not decode. -/
def refreshParse (π : List UInt8 ⊕ List UInt8) :
    LaneRefreshProof Q r 64 κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree) (s + 2) t X.K :=
  match π with
  | .inr bs => (decodeLaneRefreshProof (q := Q) (r := r) 64 κ ℓ₀ ℓ₁ _ (s + 2) t X.K bs).getD
      ((refreshProofSlot r κ ℓ₀ ℓ₁ _ (s + 2) t X.K).eval
        ((refreshProofSlot r κ ℓ₀ ℓ₁ _ (s + 2) t X.K).forms 0) fun _ => 0)
  | .inl _ => (refreshProofSlot r κ ℓ₀ ℓ₁ _ (s + 2) t X.K).eval
      ((refreshProofSlot r κ ℓ₀ ℓ₁ _ (s + 2) t X.K).forms 0) fun _ => 0

/-- The guard of the refresh fold: `e = 0` or `depth = cap`, the row `e · (depth − cap) = 0`. -/
def refreshGuard (cap : ℕ) (e d : Lin Q) : FormalCircuit Q Unit :=
  condEqCircuit e d (Lin.ofConst (Fin.ofNat Q cap))

/-- The refresh step circuit's fold verifier, for DR-008's sponge, the same circuit of both kinds,
a cap below `q` and `K + 1 < 2^32` children. -/
def refreshGadget (hX : X.sponge = Duplex.v1) (hc : X.circuits.refresh = X.circuits.light)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t)
    (hcap : X.cap < Q) : FoldGadget X .refresh where
  Val := LaneRefreshProof Q r 64 κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree) (s + 2) t X.K
  Form := LRefreshProof Q 64 κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree) (s + 2) t X.K
  slot := refreshProofSlot r κ ℓ₀ ℓ₁ _ (s + 2) t X.K
  bytes π := .inr (encodeLaneRefreshProof π)
  parse := refreshParse X
  run _ := refreshRun X
  Depth d := d = X.cap
  guard := refreshGuard X.cap
  next _ := Lin.ofConst 0
  fc e x dig π := laneRefreshVerifierFC .products r X.idx X.bits X.params X.b (X.cs .light) X.K
    fprime_hN 3 e x dig π
  kind_bytes _ := rfl
  depth_iff d := by
    constructor
    · rintro rfl
      exact ⟨le_rfl, ite_eq_right (lt_irrefl _)⟩
    · rintro ⟨hle, h⟩
      by_contra hn
      rw [ite_eq_left (lt_of_le_of_ne hle hn)] at h
      cases h
  run_folds key src depth acc u π out := by
    show (laneRefreshFsVerify (X.rxof .light) (X.cs .light) 3 X.K X.b (X.cap + 1) X.idx X.bits _
        _).map Prod.fst = _ ↔
      (laneRefreshFsVerify (X.rxof src) (X.cs src) 3 X.K X.b (X.cap + 1) X.idx X.bits _
        _).map Prod.fst = _
    rw [refreshVerify_kind X hc src]
  folds_run key src depth acc u π out hπ h := by
    cases π with
    | inl bs => cases hπ
    | inr bs =>
      have h' : (laneRefreshFsVerify (X.rxof src) (X.cs src) 3 X.K X.b (X.cap + 1) X.idx X.bits
          (X.statement key src depth acc u) bs).map Prod.fst = some out := h
      rw [refreshVerify_kind X hc src] at h'
      obtain ⟨o, ho, -⟩ := Option.map_eq_some_iff.mp h'
      obtain ⟨π', hπ'⟩ := refreshVerify_decodes _ _ _ _ _ _ _ _ _ _ ho
      show (laneRefreshFsVerify (X.rxof .light) (X.cs .light) 3 X.K X.b (X.cap + 1) X.idx X.bits _
        (encodeLaneRefreshProof (refreshParse X (.inr bs)))).map Prod.fst = _
      rw [show refreshParse X (.inr bs) = π' from by
        show (decodeLaneRefreshProof (q := Q) (r := r) 64 κ ℓ₀ ℓ₁ _ (s + 2) t X.K bs).getD _ = π'
        rw [hπ']
        rfl, (decodeLaneRefreshProof_eq_some_iff modulus_le_pow64 bs π').mp hπ']
      exact h'
  eval_agree hπ hag := LRefreshProof.eval_agree r hπ hag
  guard_sound e d m env h he := by
    have hd : d.eval env = Fin.ofNat Q X.cap := by
      have h' : e.eval env = 0 ∨ d.eval env = (Lin.ofConst (Fin.ofNat Q X.cap)).eval env := h
      rw [Lin.eval_ofConst] at h'
      refine h'.resolve_left fun h0 => ?_
      rw [he] at h0
      have h1 := congrArg Fin.val h0
      rw [val_one_Q] at h1
      exact absurd h1 Nat.one_ne_zero
    rw [hd]
    exact Nat.mod_eq_of_lt hcap
  guard_assumptions he hd := condEqCircuit_assumptions he hd (Lin.dependsBelow_ofConst _ _)
  guard_pre {e d m} _ _ env hcase := by
    show e.eval env = 0 ∨ d.eval env = (Lin.ofConst (Fin.ofNat Q X.cap)).eval env
    refine hcase.imp_right fun h => ?_
    rw [Lin.eval_ofConst]
    exact Fin.ext (h.2.trans (Nat.mod_eq_of_lt hcap).symm)
  next_depends _ := Lin.dependsBelow_ofConst _ _
  next_eval d env _ := by
    rw [Lin.eval_ofConst]
    rfl
  sound src e x dig π m env h hdig hen hD := by
    have hv := laneRefreshVerifierFC_sound .products r X.idx X.bits X.params X.b (X.cs .light) X.K
      fprime_hN 3 e x dig π hℓ hℓ₂ hK ht (X.cap + 1) m env h hdig hen
      (Nat.lt_succ_of_le (le_of_eq hD))
    show (laneRefreshFsVerify (X.rxof .light) (X.cs .light) 3 X.K X.b (X.cap + 1) X.idx X.bits
      (x.eval r env) (encodeLaneRefreshProof (π.eval r env))).map Prod.fst = some _
    rw [rxof_eq X hX, hv]
    rfl
  assumptions hx hdig hπ he :=
    laneRefreshVerifierFC_assumptions .products r X.idx X.bits X.params X.b (X.cs .light) X.K
      fprime_hN 3 hx hdig hπ he
  pre src {e x dig π m} hx hdigD hπ he env hdig hcase := by
    refine laneRefreshVerifierFC_pre .products r X.idx X.bits X.params X.b (X.cs .light) X.K
      fprime_hN hℓ hℓ₂ hK ht 3 (X.cap + 1) hx hdigD hπ he env hdig (hcase.imp id ?_)
    rintro ⟨out, ho⟩
    have ho' : (laneRefreshFsVerify (X.rxof .light) (X.cs .light) 3 X.K X.b (X.cap + 1) X.idx
        X.bits (x.eval r env) (encodeLaneRefreshProof (π.eval r env))).map Prod.fst = some out :=
      ho
    rw [rxof_eq X hX] at ho'
    obtain ⟨o, ho'', -⟩ := Option.map_eq_some_iff.mp ho'
    exact ⟨o, ho''⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
