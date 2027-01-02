import ProtogaLattice.Proofs.FPrime.TwoSlot.Transition
import ProtogaLattice.Implementation.FPrime.CCS

/-!
# The light fold verifier of the two-slot step circuit

The light step circuit's fold verifier (`lightGadget`): the one-slot `F'`'s verifier
(`laneVerifierFC`) on DR-027's proof slot, with the guard `depth < cap` for a cap `2^k` and the
next depth `depth + 1`. It verifies a fresh instance of either kind with the light circuit's CCS,
so it asks that both kinds' circuits be the same, as they are in the shape the step circuits are
built against: the verifier reads a CCS through its link rows alone (`laneFsVerify_linkedCCS`).
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

omit [Fact (NonSquare Q r)] in
/-- On DR-008's sponge, a kind's light hashes are the lane step's on that kind's CCS. -/
theorem xof_eq (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hX : X.sponge = Duplex.v1)
    (kind : CircuitKind) :
    X.xof kind = laneStepHash (N := 64) (ℓ₀ := ℓ₀) r X.params X.b (X.cs kind) := by
  show laneHash X.sponge _ _ _ _ _ _ _ _ _ _ = _
  rw [hX]

/-- With the same circuit of both kinds, the light fold of a fresh instance of either kind is the
light circuit's. -/
theorem fsVerify_kind (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hc : X.circuits.refresh = X.circuits.light) (src : CircuitKind) (L : ℕ)
    (st : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w) (bs : List UInt8) :
    laneFsVerify (X.xof src) (X.cs src) X.b L X.idx X.bits st bs =
      laneFsVerify (X.xof .light) (X.cs .light) X.b L X.idx X.bits st bs := by
  cases src
  · rfl
  · obtain ⟨sponge, params, seed, ⟨cl, cr⟩, w, hw, b, cap, K, idx, bits, zw, app⟩ := X
    dsimp only at hc
    subst hc
    rfl

/-- A proof that the light fold accepts decodes. -/
theorem fsVerify_decodes {N : ℕ} [NeZero N] (xof : LaneHash Q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement Q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) (o : LaneAccC (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ)
    (h : laneFsVerify xof cs b L idx bits st bs = some o) :
    ∃ π, decodeStackProof (q := Q) (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
      bs = some π := by
  by_contra hne
  have hnone : decodeStackProof (q := Q) (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree)
      (s + 2) t bs = none := by
    cases hd : decodeStackProof (q := Q) (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree)
      (s + 2) t bs with
    | none => rfl
    | some π => exact absurd ⟨π, hd⟩ hne
  unfold laneFsVerify laneFsCheck at h
  rw [hnone] at h
  split_ifs at h <;> cases h

variable (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The light fold on a decoded proof, on the light circuit's CCS and hashes. -/
def lightRun (st : LaneStatement Q r 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w)
    (π : StackProof Q r 64 ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree)
      (mergedKh X.b (X.cs .light).degree) (s + 2) t) : Option X.shape.Acc :=
  (laneFsVerify (X.xof .light) (X.cs .light) X.b X.cap X.idx X.bits st
    (encodeStackProof π)).map Prod.fst

/-- A light proof's bytes decoded, or the proof of zeros when they do not decode. -/
def lightParse (π : List UInt8 ⊕ List UInt8) :
    StackProof Q r 64 ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree)
      (mergedKh X.b (X.cs .light).degree) (s + 2) t :=
  match π with
  | .inl bs => (decodeStackProof (q := Q) (r := r) 64 ℓ₀ ℓ₁ _ _ (s + 2) t bs).getD
      ((proofSlot r ℓ₀ ℓ₁ _ _ (s + 2) t).eval ((proofSlot r ℓ₀ ℓ₁ _ _ (s + 2) t).forms 0)
        fun _ => 0)
  | .inr _ => (proofSlot r ℓ₀ ℓ₁ _ _ (s + 2) t).eval ((proofSlot r ℓ₀ ℓ₁ _ _ (s + 2) t).forms 0)
      fun _ => 0

/-- The guard of the light fold: `e · depth < 2^k`. -/
def lightGuard (k : ℕ) (hk : 2 ^ k + 1 < Q) (e d : Lin Q) : FormalCircuit Q Unit :=
  (selectCircuit e d 0).andThen fun ed => rangeCircuit ed k (Nat.lt_of_succ_lt hk)

/-- The light step circuit's fold verifier, for DR-008's sponge, the same circuit of both kinds
and a cap `2^k`. -/
def lightGadget (hX : X.sponge = Duplex.v1) (hc : X.circuits.refresh = X.circuits.light)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q)
    (hcap : X.cap = 2 ^ k) : FoldGadget X .light where
  Val := StackProof Q r 64 ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree)
    (mergedKh X.b (X.cs .light).degree) (s + 2) t
  Form := LStackProof Q 64 ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree)
    (mergedKh X.b (X.cs .light).degree) (s + 2) t
  slot := proofSlot r ℓ₀ ℓ₁ _ _ (s + 2) t
  bytes π := .inl (encodeStackProof π)
  parse := lightParse X
  run _ := lightRun X
  Depth d := d < X.cap
  guard := lightGuard k hk
  next d := d + Lin.ofConst 1
  fc e x dig π := laneVerifierFC .products r X.idx X.bits X.params X.b (X.cs .light) fprime_hN e x
    dig π
  kind_bytes _ := rfl
  depth_iff d := by
    constructor
    · exact fun h => ⟨h.le, ite_eq_left h⟩
    · rintro ⟨-, h⟩
      by_contra hn
      rw [ite_eq_right hn] at h
      cases h
  run_folds key src depth acc u π out := by
    show (laneFsVerify (X.xof .light) (X.cs .light) X.b X.cap X.idx X.bits _ _).map Prod.fst = _ ↔
      (laneFsVerify (X.xof src) (X.cs src) X.b X.cap X.idx X.bits _ _).map Prod.fst = _
    rw [fsVerify_kind X hc src]
  folds_run key src depth acc u π out hπ h := by
    cases π with
    | inr bs => cases hπ
    | inl bs =>
      have h' : (laneFsVerify (X.xof src) (X.cs src) X.b X.cap X.idx X.bits
          (X.statement key src depth acc u) bs).map Prod.fst = some out := h
      rw [fsVerify_kind X hc src] at h'
      obtain ⟨o, ho, -⟩ := Option.map_eq_some_iff.mp h'
      obtain ⟨π', hπ'⟩ := fsVerify_decodes _ _ _ _ _ _ _ _ _ ho
      show (laneFsVerify (X.xof .light) (X.cs .light) X.b X.cap X.idx X.bits _
        (encodeStackProof (lightParse X (.inl bs)))).map Prod.fst = _
      rw [show lightParse X (.inl bs) = π' from by
        show (decodeStackProof (q := Q) (r := r) 64 ℓ₀ ℓ₁ _ _ (s + 2) t bs).getD _ = π'
        rw [hπ']
        rfl, (decodeStackProof_eq_some_iff modulus_le_pow64 bs π').mp hπ']
      exact h'
  eval_agree hπ hag := LStackProof.eval_agree r hπ hag
  guard_sound e d m env h he := by
    obtain ⟨hsel, hrng⟩ := h
    have hed := selectZero_spec hsel
    have hr : (((selectCircuit e d 0).main.output m).eval env).val < 2 ^ k := hrng
    rw [hed, he, one_mul, ← hcap] at hr
    exact hr
  guard_assumptions he hd :=
    ⟨(select_assumptions he hd (Lin.dependsBelow_zero _)).1,
      (select_assumptions he hd (Lin.dependsBelow_zero _)).2⟩
  guard_pre {e d m} he hd env hcase := by
    refine FormalCircuit.andThen_pre_of (select_assumptions he hd (Lin.dependsBelow_zero _)).1
      trivial fun E hs hag => ?_
    show (((selectCircuit e d 0).main.output m).eval E).val < 2 ^ k
    rw [selectZero_spec hs, he _ _ hag, hd _ _ hag]
    rcases hcase with h0 | ⟨h1, hD⟩
    · rw [h0, zero_mul]
      exact Nat.pos_of_ne_zero (by positivity)
    · rw [h1, one_mul, ← hcap]
      exact hD
  next_depends hd := hd.add (Lin.dependsBelow_ofConst _ _)
  next_eval d env _ := by
    rw [Lin.eval_add, Lin.eval_ofConst, ← ofNat_val_succ]
    rfl
  sound src e x dig π m env h hdig hen hD := by
    have hv := laneVerifierFC_sound .products r X.idx X.bits X.params X.b (X.cs .light) fprime_hN e
      x dig π hℓ hℓ₂ ht X.cap m env h hdig hen hD
    show (laneFsVerify (X.xof .light) (X.cs .light) X.b X.cap X.idx X.bits (x.eval r env)
      (encodeStackProof (π.eval r env))).map Prod.fst = some _
    rw [xof_eq X hX, hv]
    rfl
  assumptions hx hdig hπ he :=
    laneVerifierFC_assumptions .products r X.idx X.bits X.params X.b (X.cs .light) fprime_hN hx
      hdig hπ he
  pre src {e x dig π m} hx hdigD hπ he env hdig hcase := by
    refine laneVerifierFC_pre .products r X.idx X.bits X.params X.b (X.cs .light) fprime_hN hℓ hℓ₂
      ht X.cap hx hdigD hπ he env hdig (hcase.imp id ?_)
    rintro ⟨out, ho⟩
    have ho' : (laneFsVerify (X.xof .light) (X.cs .light) X.b X.cap X.idx X.bits (x.eval r env)
        (encodeStackProof (π.eval r env))).map Prod.fst = some out := ho
    rw [xof_eq X hX] at ho'
    obtain ⟨o, ho'', -⟩ := Option.map_eq_some_iff.mp ho'
    exact ⟨o, ho''⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
