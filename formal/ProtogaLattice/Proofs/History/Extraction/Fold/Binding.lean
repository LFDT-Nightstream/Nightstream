import ProtogaLattice.Proofs.History.Extraction.Fold.Collision
import ProtogaLattice.Proofs.IVC.Scheme.SplitExtractionPath

/-! # DR-018 and DR-038. Binding across reverse extraction paths -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Math Relations Protocols Protocols.IVC Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 8000
attribute [local irreducible] LaneIVC.foldChallenge deriveKey
variable (a : Application) (seed : List UInt8)
local notation "X" => a.lane seed
local notation "R" => a.relation seed
local notation "Q" => Params.v1Modulus
local notation "N" => negaNorm Q 64
local notation "A" => Matrix.map (LaneIVC.key (a.lane seed)) RqC.toRq
local notation "V" => Fin (2^19) → RqC Q 64

theorem opening_difference {x y : V} {cm : Fin 17 → NegaQ Q 64} {B : ℕ}
    (first : A *ᵥ (fun j => RqC.toRq (x j)) = cm)
    (second : A *ᵥ (fun j => RqC.toRq (y j)) = cm)
    (left : (N).vecNorm (fun j => RqC.toRq (x j)) ≤ B)
    (right : (N).vecNorm (fun j => RqC.toRq (y j)) ≤ B)
    (small : 2 * B ≤ Params.v1.chainMSIS) (ne : x ≠ y) :
    (R).breaks (x - y) := by
  have distinct : (fun j => RqC.toRq (x j)) ≠ (fun j => RqC.toRq (y j)) :=
    fun eq => ne (funext fun j => RqC.toRq_injective (congrFun eq j))
  obtain ⟨nz, ker, bound⟩ := binding_collision first second left right distinct
  change IsMSISSolution N A Params.v1.chainMSIS (fun j => RqC.toRq ((x - y) j))
  simp only [Pi.sub_apply, RqC.toRq_sub]
  exact ⟨nz, ker, bound.trans small⟩

theorem folded_binding {f g : FoldClaim (X).types}
    (hf : f.Accepted (a.scheme seed) R) (hg : g.Accepted (a.scheme seed) R)
    (folds : f.folds = g.folds) (running : f.running = g.running) (fresh : f.fresh = g.fresh)
    (rounds : f.proof.roundBytes = g.proof.roundBytes) (values : f.proof.valueBytes = g.proof.valueBytes)
    (claims : f.proof.claimBytes = g.proof.claimBytes) (foldMsg : f.proof.F = g.proof.F) :
    f.witness = g.witness ∨ (R).breaks (f.witness - g.witness) := by
  obtain ⟨l, nl⟩ := HistoryFoldCollision.bounded_leaf a seed f hf
  obtain ⟨r, nr⟩ := HistoryFoldCollision.bounded_leaf a seed g hg
  have challenge := (X).foldChallenge_eq_of_same_prefix (a := f) (b := g)
    folds running fresh rounds values claims foldMsg
  rw [running, fresh, challenge] at l
  exact or_iff_not_imp_left.mpr
    (opening_difference a seed (x := f.witness) (y := g.witness) l r nl nr (by decide))

theorem running_binding {i j : ℕ} {u v : (X).types.Running} {x y : V}
    (hx : (R).running i u x) (hy : (R).running j v y) (same : u.cm = v.cm)
    (ne : x ≠ y) : (R).breaks (x - y) := by
  have bound (k : ℕ) : v1LaneGamma k ≤ 16384 := by
    change 8192 + (64 - k) * 128 ≤ 16384
    omega
  have h := (laneDecide_iff (X).lay (X).idx (X).bits (X).dk.cs (X).key (v1LaneGamma i) u x).mp hx
  have k := (laneDecide_iff (X).lay (X).idx (X).bits (X).dk.cs (X).key (v1LaneGamma j) v y).mp hy
  have eq : A *ᵥ (fun j => RqC.toRq (x j)) = fun j => RqC.toRq (u.cm j) := h.1
  rw [same] at eq
  exact opening_difference a seed (x := x) (y := y) eq k.1
    (h.2.1.trans (bound i)) (k.2.1.trans (bound j)) (by decide) ne

theorem fresh_binding {u v : (X).types.Fresh} {x y : V}
    (hx : (R).fresh u x) (hy : (R).fresh v y) (same : u.1 = v.1)
    (ne : x ≠ y) : (R).breaks (x - y) := by
  have opening {w : V} {t : (X).types.Fresh} (h : (R).fresh t w) :
      A *ᵥ (fun j => RqC.toRq (w j)) = (fun j => RqC.toRq (t.1 j)) ∧
      (N).vecNorm (fun j => RqC.toRq (w j)) ≤ 1 := by
    constructor
    · funext j
      rw [← RqC.toRq_commit, RqC.commit_eq_mulVec]
      exact congrArg RqC.toRq (congrFun h.1 j)
    · exact (N).vecNorm_le_iff.mpr (fun j => by
        simpa only [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm] using h.2.1 j)
  obtain ⟨l, nl⟩ := opening hx
  obtain ⟨r, nr⟩ := opening hy
  rw [same] at l
  exact opening_difference a seed (x := x) (y := y) l r nl nr (by decide) ne

local notation "T" => LaneIVC.types (a.lane seed)
local notation "S" => a.scheme seed

abbrev FoldResponse := (V) × (V) ⊕ (V)

/-- DR-018. Compare the running and fresh witnesses in reverse extraction order.
Return a reported break, the first differing opening's difference, or zero on exhaustion. -/
def firstDifference : List FoldResponse → List FoldResponse → (V)
  | .inr b :: _, _ :: _ => b
  | .inl _ :: _, .inr b :: _ => b
  | .inl (x,w) :: xs, .inl (y,v) :: ys =>
    if x ≠ y then x - y else if w ≠ v then w - v else firstDifference xs ys
  | _, _ => 0

theorem compare_openings {i j : ℕ} {u v : (T).Running} {s t : (T).Fresh}
    {x y w z : V} (hx : (R).running i u x) (hy : (R).running j v y)
    (hw : (R).fresh s w) (hz : (R).fresh t z) (running : u.cm = v.cm) (fresh : s.1 = t.1)
    (xs ys : List FoldResponse) :
    let d := firstDifference (.inl (x,w) :: xs) (.inl (y,z) :: ys)
    (x = y ∧ w = z ∧ d = firstDifference xs ys) ∨ (R).breaks d := by
  simp only [firstDifference]
  split_ifs with h k
  · exact Or.inr (running_binding a seed hx hy running h)
  · exact Or.inr (fresh_binding a seed hw hz fresh k)
  · exact Or.inl ⟨not_ne_iff.mp h, not_ne_iff.mp k, rfl⟩

theorem replay_binding {p : Pending T} {xs ys : List FoldResponse} {r t : Extraction T}
    (vx : p.ValidResponses S R xs) (vy : p.ValidResponses S R ys)
    (rx : xs.foldl (Pending.advance S R) p = .done r)
    (ry : ys.foldl (Pending.advance S R) p = .done t) :
    (xs = ys ∧ r = t) ∨ (R).breaks (firstDifference xs ys) := by
  induction xs generalizing p ys with
  | nil =>
    cases ys with
    | nil => exact Or.inl ⟨rfl, Pending.done.inj (rx.symm.trans ry)⟩
    | cons => cases p <;> contradiction
  | cons x xs ih =>
    cases p with
    | done => contradiction
    | fold i z0 zi ws f =>
      cases ys with
      | nil => contradiction
      | cons y ys =>
        obtain ⟨_, left, tail⟩ := vx
        obtain ⟨_, right, rest⟩ := vy
        cases x with
        | inr b => exact Or.inr left
        | inl x =>
          cases y with
          | inr b => exact Or.inr right
          | inl y =>
            obtain ⟨u,w⟩ := x
            obtain ⟨v,z⟩ := y
            rcases compare_openings a seed left.1 right.1 left.2 right.2 rfl rfl xs ys with
              ⟨rfl, rfl, eq⟩ | bad
            · rw [eq]
              exact (ih tail rest rx ry).imp_left fun ⟨eqs, eqr⟩ => ⟨congrArg (List.cons _) eqs, eqr⟩
            · exact Or.inr bad

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
