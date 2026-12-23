import ProtogaLattice.Implementation.Folding.Lane.Computation.Rounds
import ProtogaLattice.Proofs.Folding.Steps

/-! # Sequential and simultaneous contributions to a lane sum-check message

The slot and position provers run in sequence. The fresh polynomial runs alongside
both. Each transition receives the challenge drawn after its message.
-/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.LaneRounds

inductive Phase (R : Type) : ℕ → Type
  | done : Phase R 0
  | send {n : ℕ} (message : UPoly R) (next : R → Phase R n) : Phase R (n + 1)

namespace Phase

variable {R : Type} {a b n : ℕ}

def prover : {n : ℕ} → Phase R n → SumcheckProverC R n
  | _, .done, i, _ => i.elim0
  | _, .send m _, ⟨0, _⟩, _ => m
  | _, .send _ k, ⟨i+1, h⟩, pre =>
    prover (k (pre 0)) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

theorem msgs_send (p : UPoly R) (k : R → Phase R n) (ρ : Fin (n + 1) → R) :
    (send p k).prover.msgs ρ = Fin.cons p ((k (ρ 0)).prover.msgs (Fin.tail ρ)) := by
  funext i
  cases i using Fin.cases
  · rw [Fin.cons_zero]; rfl
  · rw [Fin.cons_succ]; rfl

def batch : {n : ℕ} → Phase R n → (Fin n → R) → Vector (UPoly R) n
  | _, .done, _ => #v[]
  | _, .send p k, ρ =>
    let rest := batch (k (ρ 0)) (Fin.tail ρ)
    Vector.ofFn (Fin.cons p rest.get)

theorem batch_eq (s : Phase R n) (ρ : Fin n → R) :
    (s.batch ρ).get = s.prover.msgs ρ := by
  induction s with
  | done => exact funext fun i => i.elim0
  | send p k ih =>
    rw [batch, msgs_send, ← ih]
    funext i
    exact Vector.getElem_ofFn i.isLt

section
variable [CommRing R]

def ofSteps {k : ℕ} {e : TExpr R k} {State : ℕ → Type} (s : TExpr.Steps e State) :
    {n : ℕ} → State n → Phase R n
  | 0, _ => .done
  | _+1, u => .send (s.message u) fun x => ofSteps s (s.bind x u)

theorem ofSteps_eq {k : ℕ} {e : TExpr R k} {State : ℕ → Type} (s : TExpr.Steps e State)
    (u : State n) : (ofSteps s u).prover = s.prover u := by
  induction n with
  | zero => exact funext fun i => i.elim0
  | succ n ih =>
    funext i pre
    cases i using Fin.cases with
    | zero => rfl
    | succ i =>
      change Fin (i.val+1) → R at pre
      exact congrFun (congrFun (ih (s.bind (pre 0) u)) i) (Fin.tail pre)

def mix (c : R) : {n : ℕ} → Phase R n → Phase R n → Phase R n
  | _, .done, .done => .done
  | _, .send p k, .send q l => .send (p + c • q) fun x => mix c (k x) (l x)

theorem mix_msgs (c : R) (s t : Phase R n) (ρ : Fin n → R) (i : Fin n) :
    (mix c s t).prover.msgs ρ i = s.prover.msgs ρ i + c • t.prover.msgs ρ i := by
  induction s with
  | done => exact i.elim0
  | send p k ih =>
    cases t with
    | send q l =>
      rw [mix, msgs_send, msgs_send, msgs_send]
      cases i using Fin.cases with
      | zero => simp only [Fin.cons_zero]
      | succ i => simp only [Fin.cons_succ]; exact ih _ _ _ _

end

def followedBy : {a : ℕ} → Phase R a → ((Fin a → R) → Phase R b) → Phase R (a+b)
  | _, .done, k => (Nat.zero_add b).symm ▸ k Fin.elim0
  | _+1, .send p l, k =>
    (Nat.succ_add _ b).symm ▸ send p fun x => followedBy (l x) fun xs => k (Fin.cons x xs)

theorem msgs_cast (h : a = b) (s : Phase R b) (ρ : Fin b → R) :
    (h.symm ▸ s : Phase R a).prover.msgs (ρ ∘ Fin.cast h) = s.prover.msgs ρ ∘ Fin.cast h := by
  subst b
  rfl

theorem followedBy_msgs (s : Phase R a) (k : (Fin a → R) → Phase R b)
    (lo : Fin a → R) (hi : Fin b → R) :
    (s.followedBy k).prover.msgs (Fin.append lo hi) =
      Fin.append (s.prover.msgs lo) ((k lo).prover.msgs hi) := by
  induction s with
  | done =>
    rw [Subsingleton.elim lo Fin.elim0, followedBy, Fin.elim0_append,
      msgs_cast, Fin.append_left_nil _ _ rfl]
  | send p l ih =>
    obtain ⟨x, xs, rfl⟩ : ∃ x xs, lo = Fin.cons x xs :=
      ⟨_, _, (Fin.cons_self_tail lo).symm⟩
    rw [followedBy, Fin.append_cons, msgs_cast, msgs_send, msgs_send]
    simp only [Fin.cons_zero, Fin.tail_cons, ih, Fin.append_cons]

section Live

open ProtogaLattice.Protocols

variable {q r : ℕ} [Fact q.Prime]
local notation "E" => Fq2 q r

structure Played (q r n : ℕ) where
  draws : Fin n → Fq2 q r
  last : Transcript
  messages : Vector (UPoly (Fq2 q r)) n

variable (H : Transcript → Nat → List UInt8) (w : ℕ)

def play : {n : ℕ} → Phase E n → Transcript → Played q r n
  | _, .done, tr => ⟨Fin.elim0, tr, #v[]⟩
  | _, .send p k, tr =>
    let (bs, t) := (tr.absorb "sum/round" (encodeRound (compress w p))).squeeze H "sum/r" kindE 1 16
    let x := sampleE q r bs
    let tail := play (k x) t
    ⟨Fin.cons x tail.draws, tail.last, Vector.ofFn (Fin.cons p tail.messages.get)⟩

theorem play_messages (s : Phase E n) (tr : Transcript) :
    (s.play H w tr).messages.get = s.prover.msgs (s.play H w tr).draws := by
  induction s generalizing tr with
  | done => exact funext fun i => i.elim0
  | send p k ih =>
    rw [play, msgs_send]
    simp only [Fin.cons_zero, Fin.tail_cons, ← ih]
    funext i
    exact Vector.getElem_ofFn i.isLt

theorem after_first (p : UPoly E) (k : E → Phase E n) (x : E) (m : ℕ)
    (tr : Transcript) (rs : List E) :
    scRoundsProve H "sum/round" "sum/r" (fun _ => w) (send p k).prover m tr (x :: rs) =
      Prod.map (x :: ·) id
        (scRoundsProve H "sum/round" "sum/r" (fun _ => w) (k x).prover m tr rs) := by
  induction m generalizing tr rs with
  | zero => rfl
  | succ m ih =>
    rw [scRoundsProve, scRoundsProve]
    by_cases h : rs.length < n
    · rw [dite_eq_left (show (x :: rs).length < n+1 from Nat.succ_lt_succ h), dite_eq_left h]
      have msg : (send p k).prover ⟨(x :: rs).length, Nat.succ_lt_succ h⟩
          (fun j => (x :: rs).getD j.val 0) =
          (k x).prover ⟨rs.length,h⟩ (fun j => rs.getD j.val 0) := by
        rfl
      simp only [msg, List.cons_append, ih]
    · rw [dite_eq_right (show ¬ (x :: rs).length < n+1 from mt Nat.lt_of_succ_lt_succ h),
        dite_eq_right h]
      rfl

theorem play_eq (s : Phase E n) (tr : Transcript) :
    scRoundsProve H "sum/round" "sum/r" (fun _ => w) s.prover n tr [] =
      (List.ofFn (s.play H w tr).draws, (s.play H w tr).last) := by
  induction s generalizing tr with
  | done => simp [play, scRoundsProve]
  | send p k ih =>
    rw [scRoundsProve, dite_eq_left (by simp), play, List.ofFn_succ]
    simp only [List.nil_append, after_first, ih, Prod.map_apply, id_eq, Fin.cons_zero, Fin.cons_succ]
    rfl

end Live

/-- A phase need not store the reference prover's tables. Equality on whole
paths suffices since round i can inspect only the first i challenges. -/
def replace [CommRing R] (s : Phase R n) {p : SumcheckProverC R n}
    (same : ∀ ρ i, (s.prover.msgs ρ i).toPoly = (p.msgs ρ i).toPoly) :
    SumcheckProverC.Replacement p where
  tables := #[]
  run := s.prover
  agree i past := by
    let path : Fin n → R := fun j => if h : j.val < i.val then past ⟨j.val, h⟩ else 0
    have pre : Fin.take i.val i.isLt.le path = past := by
      funext j
      exact dite_eq_left j.isLt
    simpa only [SumcheckProverC.msgs, pre] using same path i

end Phase

open ProtogaLattice.Protocols

variable {q r N M ℓ₀ ℓ₁ ℓz s : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
local notation "E" => Fq2 q r

/-- The slot draw fixes the inputs of the position prover. Each component
may use its own representation and transition rules. -/
def compose (γ : E) (fresh : Phase E (ℓ₀ + ℓ₁)) (slots : Phase E ℓ₀)
    (positions : (Fin ℓ₀ → E) → Phase E ℓ₁) : Phase E (ℓ₀ + ℓ₁) :=
  Phase.mix (γ ^ 2) fresh (slots.followedBy positions)

theorem compose_eq (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (lin : AccLin (RqC q N) E (ℓ₀ + ℓ₁) ((s + 1) * 2)) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (α : Fin (ℓ₀ + ℓ₁) → E) (β : Fin ℓ₀ → E) (γ : E)
    (fresh : Phase E (ℓ₀ + ℓ₁)) (slots : Phase E ℓ₀) (positions : (Fin ℓ₀ → E) → Phase E ℓ₁)
    (hf : fresh.prover.toSpec = (VPoly.prover (laneQ0 b L idx cs x lin w1 α β γ)).toSpec)
    (hs : slots.prover.toSpec = (VPoly.prover (laneSlotHonest L idx cs lin w0 β)).toSpec)
    (hp : ∀ lo, (positions lo).prover.toSpec =
      (VPoly.prover (lanePosHonest L idx cs lin w0 β lo)).toSpec)
    (ρ : Fin (ℓ₀ + ℓ₁) → E) (i : Fin (ℓ₀ + ℓ₁)) :
    ((compose γ fresh slots positions).prover.msgs ρ i).toPoly =
      ((laneScC b L idx cs x lin w0 w1 α β γ).run.msgs ρ i).toPoly := by
  let lo := fun j => ρ (Fin.castAdd ℓ₁ j)
  let hi := fun j => ρ (Fin.natAdd ℓ₀ j)
  have parts := Phase.followedBy_msgs slots positions lo hi
  rw [show Fin.append lo hi = ρ from Fin.append_castAdd_natAdd] at parts
  rw [compose, Phase.mix_msgs, UPoly.toPoly_add, UPoly.toPoly_smul, parts]
  have same {n : ℕ} {u v : SumcheckProverC E n} (h : u.toSpec = v.toSpec) (p : Fin n → E) (j : Fin n) :
      (u.msgs p j).toPoly = (v.msgs p j).toPoly :=
    congrFun (congrFun h j) (Fin.take j j.isLt.le p)
  rw [same hf]
  cases i using Fin.addCases with
  | left i =>
    rw [Fin.append_left, same hs, msgs_laneScC_coeff]
  | right i =>
    rw [Fin.append_right, same (hp lo), msgs_laneScC_pos]

end ProtogaLattice.Exec.LaneRounds
