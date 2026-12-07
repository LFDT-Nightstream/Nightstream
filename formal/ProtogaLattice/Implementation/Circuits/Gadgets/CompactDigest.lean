import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize
import ProtogaLattice.Implementation.Circuits.Lane.Transcript
import ProtogaLattice.Implementation.Folding.Lane.Computation.Compact

/-!
# Poseidon2 binding and circuit projection for the compact accumulator
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open ProtogaLattice.Exec.CompactLane (Compact)
local notation "Q" => Params.v1Modulus

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
local notation "P" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N

def forms (a : P) : List (Lin Q) :=
  vecForms a.cm ++ (List.ofFn a.r).flatMap eForms ++ (List.ofFn a.lam).flatMap eForms ++
    eForms a.μ0 ++ (List.ofFn a.K).flatMap (fun Kl => (List.ofFn Kl).flatMap eForms) ++
    vecForms a.β ++ rForms a.c0 ++ rForms a.u

def compactLen (N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) : ℕ :=
  (κ + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N)

theorem forms_length (a : P) : (forms a).length = compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t := by
  simp only [forms, compactLen, List.length_append, vecForms_length, rForms, List.length_ofFn,
    List.length_flatMap, eForms, List.length_cons, List.length_nil, smul_eq_mul, List.map_ofFn,
    Function.comp_def, List.sum_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  ring

def tag (params : List ℕ) (len : ℕ) : Fin Q × Fin Q :=
  Duplex.tag "ProtogaLattice/v2/acc-c0/poseidon2" params
    [Duplex.absorbPattern "acc/instance" len, Duplex.squeezePattern "acc/digest" kindF 4]

def compactDigestFC (params : List ℕ) (a : P) : FormalCircuit Q (List (Lin Q)) :=
  hashFC (rootForms (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) (forms a) 4

theorem compactDigest_sized (params : List ℕ) (a : P) :
    (compactDigestFC params a).Sized
      (150 * RoK.Duplex.hashCalls 12 (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4)
      (150 * RoK.Duplex.hashCalls 12 (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4) := by
  have h := hashFC_sized (rootForms (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) (forms a) 4
  rw [forms_length] at h
  exact h

theorem compactDigest_sound (params : List ℕ) (a : P) (m : ℕ) (env : Env Q)
    (holds : (compactDigestFC params a).Spec m env) :
    ((compactDigestFC params a).main.output m).map (·.eval env) =
      Duplex.hash Duplex.v1 (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t))
        ((forms a).map (·.eval env)) 4 :=
  hashFC_sound _ _ 4 m env holds

set_option maxRecDepth 100000 in
theorem compactDigest_v1_sized (params : List ℕ)
    (a : Compact (RLin Q 64) (ELin Q) 17 6 19 4 3 1 64) :
    (compactDigestFC params a).Sized 23250 23250 :=
  (compactDigest_sized params a).congr (by decide +kernel) (by decide +kernel)

end ProtogaLattice.Exec.Circuit.CompactLane

namespace ProtogaLattice.Exec.Circuit.CompactLane
open ProtogaLattice.Exec.CompactLane (Compact)
variable {q : ℕ} [NeZero q]
structure WordEncoding (α : Type) (q : ℕ) where
  words : α → List (Fin q)
  width : ℕ
  fixed : ∀ a, (words a).length = width
  injective : Function.Injective words

def WordEncoding.vec {α : Type} (e : WordEncoding α q) (n : ℕ) : WordEncoding (Fin n → α) q where
  words f := (List.ofFn f).flatMap e.words
  width := n * e.width
  fixed f := by simp [List.length_flatMap, e.fixed, List.map_ofFn, Function.comp_def]
  injective := by
    induction n with
    | zero =>
        intro _ _ _
        ext i
        exact Fin.elim0 i
    | succ n ih =>
        intro a b h
        change (List.ofFn a).flatMap e.words = (List.ofFn b).flatMap e.words at h
        rw [List.ofFn_succ (f:=a), List.ofFn_succ (f:=b), List.flatMap_cons, List.flatMap_cons] at h
        obtain ⟨h₀, hs⟩ := List.append_inj h ((e.fixed _).trans (e.fixed _).symm)
        exact funext (Fin.cases (e.injective h₀) (congrFun (ih hs)))

def extensionWords (q r : ℕ) : WordEncoding (Fq2 q r) q where
  words := eElems
  width := 2
  fixed _ := rfl
  injective := by
    rintro ⟨a,b⟩ ⟨c,d⟩ h
    simpa [eElems] using h

def ringWords (q N : ℕ) : WordEncoding (RqC q N) q where
  words := rElems
  width := N
  fixed _ := List.length_ofFn
  injective := fun _ _ h => RqC.ext_coeff (congrFun (List.ofFn_injective h))

variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
local notation "V" => Compact (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N

def nativeWords (a : V) : List (Fin q) :=
  vecElems a.cm ++ (List.ofFn a.r).flatMap eElems ++ (List.ofFn a.lam).flatMap eElems ++
    eElems a.μ0 ++ (List.ofFn a.K).flatMap (fun v => (List.ofFn v).flatMap eElems) ++
    vecElems a.β ++ rElems a.c0 ++ rElems a.u

omit [NeZero q] in
set_option maxHeartbeats 2000000 in
theorem nativeWords_injective : Function.Injective (nativeWords (q:=q) (r:=r) (N:=N) (κ:=κ)
    (ℓ₀:=ℓ₀) (ℓ₁:=ℓ₁) (s:=s) (ℓ₂:=ℓ₂) (t:=t)) := by
  let R := ringWords q N
  let E := extensionWords q r
  let run : WordEncoding (Fin κ → RqC q N) q := R.vec κ
  let point : WordEncoding (Fin (ℓ₀ + ℓ₁) → Fq2 q r) q := E.vec _
  let lam : WordEncoding (Fin ℓ₂ → Fq2 q r) q := E.vec _
  let K : WordEncoding (Fin s → Fin N → Fq2 q r) q := (E.vec N).vec s
  let B : WordEncoding (Fin t → RqC q N) q := R.vec t
  rintro ⟨cm,a,b,c,d,e,f,g⟩ ⟨cm',a',b',c',d',e',f',g'⟩ he
  change run.words cm ++ point.words a ++ lam.words b ++ E.words c ++ K.words d ++
    B.words e ++ R.words f ++ R.words g =
    run.words cm' ++ point.words a' ++ lam.words b' ++ E.words c' ++ K.words d' ++
    B.words e' ++ R.words f' ++ R.words g' at he
  simp only [List.append_assoc] at he
  obtain ⟨hcm, he⟩ := List.append_inj he ((run.fixed _).trans (run.fixed _).symm)
  obtain ⟨ha, he⟩ := List.append_inj he ((point.fixed _).trans (point.fixed _).symm)
  obtain ⟨hb, he⟩ := List.append_inj he ((lam.fixed _).trans (lam.fixed _).symm)
  obtain ⟨hc, he⟩ := List.append_inj he ((E.fixed _).trans (E.fixed _).symm)
  obtain ⟨hd, he⟩ := List.append_inj he ((K.fixed _).trans (K.fixed _).symm)
  obtain ⟨he', he⟩ := List.append_inj he ((B.fixed _).trans (B.fixed _).symm)
  obtain ⟨hf, hg⟩ := List.append_inj he ((R.fixed _).trans (R.fixed _).symm)
  exact (Compact.mk.injEq ..).mpr ⟨run.injective hcm, point.injective ha, lam.injective hb,
    E.injective hc, K.injective hd, B.injective he', R.injective hf, R.injective hg⟩

end ProtogaLattice.Exec.Circuit.CompactLane

namespace ProtogaLattice.Exec.Circuit.CompactLane
open ProtogaLattice.Exec.CompactLane (Compact project lift)
local notation "Q" => Params.v1Modulus
variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
local notation "V" => Compact (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N
local notation "P" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N

def evalCompact (r : ℕ) (a : P) (env : Env Q) :
    Compact (RqC Q N) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  ⟨fun i => (a.cm i).eval env, fun i => (a.r i).eval env, fun i => (a.lam i).eval env,
    a.μ0.eval env, fun j i => (a.K j i).eval env, fun l => (a.β l).eval env, a.c0.eval env,
    a.u.eval env⟩

theorem eval_forms (r : ℕ) (a : P) (env : Env Q) :
    (forms a).map (·.eval env) = nativeWords (evalCompact r a env) := by
  have hK : (List.ofFn a.K).flatMap (fun Kl => (List.ofFn fun j => ((Kl j).eval env : Fq2 Q r)).flatMap
      eElems) = (List.ofFn fun j t => ((a.K j t).eval env : Fq2 Q r)).flatMap
        (fun Kl => (List.ofFn Kl).flatMap eElems) := by
    rw [show (List.ofFn fun j t => ((a.K j t).eval env : Fq2 Q r)) =
      (List.ofFn a.K).map (fun Kl t => ((Kl t).eval env : Fq2 Q r)) by rw [List.map_ofFn]; rfl,
      List.flatMap_map]
  have hμ : (eForms a.μ0).map (·.eval env) = eElems (a.μ0.eval env : Fq2 Q r) := rfl
  simp only [forms, nativeWords, evalCompact, List.map_append, map_vecForms, map_rForms,
    map_flatMap_eForms (r := r), List.map_flatMap, hK, hμ]

def nativeDigest (params : List ℕ) (a : V) : List (Fin Q) :=
  Duplex.hash Duplex.v1 (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) (nativeWords a) 4

theorem digest_matches (params : List ℕ) (a : P) (r m : ℕ) (env : Env Q)
    (holds : (compactDigestFC params a).Spec m env) :
    ((compactDigestFC params a).main.output m).map (·.eval env) =
      nativeDigest params (evalCompact r a env) := by
  rw [compactDigest_sound _ _ _ _ holds, eval_forms r, nativeDigest]

theorem compact_digest_collision {a b : V} (params : List ℕ) (different : a ≠ b)
    (same : nativeDigest params a = nativeDigest params b) :
    nativeWords a ≠ nativeWords b ∧
      Duplex.hash Duplex.v1 (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) (nativeWords a) 4 =
      Duplex.hash Duplex.v1 (tag params (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t)) (nativeWords b) 4 :=
  ⟨fun h => different (nativeWords_injective h), same⟩

end ProtogaLattice.Exec.Circuit.CompactLane

namespace ProtogaLattice.Exec.Circuit.CompactLane

open ProtogaLattice.Exec.CompactLane (Compact project lift)

local notation "Q" => Params.v1Modulus
variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
local notation "P" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
local notation "A" => LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N

def liftForms (a : P) : A :=
  ⟨a.cm, a.r, a.lam, a.μ0, a.K, fun _ => RLin.zero, a.β, a.c0, a.u⟩

theorem eval_liftForms [NeZero N] (a : P) (env : Env Q) :
    laneAccEval r (liftForms a) env = lift (evalCompact r a env) := by
  simp [liftForms, lift, laneAccEval, evalCompact, RLin.eval_zero]
  rfl

def projectFC [NeZero N] (hN : 2 * N < Q) (ht : 0 < t) (a : A) : FormalCircuit Q P :=
  (ringMulCircuit hN (a.β ⟨0, ht⟩) (a.Y 1)).mapOut fun p =>
    ⟨a.cm, a.r, a.lam, a.μ0, a.K, a.β, RLin.add a.e (RLin.add (a.Y 0) p), a.u⟩

theorem first_power {R : Type} [CommRing R] (ht : 0 < t) (β : Fin t → R) :
    Relations.pow β 1 = β ⟨0, ht⟩ := by
  unfold Relations.pow
  rw [Finset.prod_eq_single (⟨0, ht⟩ : Fin t)]
  · simp
  · intro b _ hb
    have hn : b.val ≠ 0 := fun e => hb (Fin.ext e)
    obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero hn
    simp [hm, Nat.testBit_succ]
  · simp

theorem projectFC_sound [NeZero N] [Fact (NonSquare Q r)] (hN : 2 * N < Q) (ht : 0 < t)
    (a : A) (m : ℕ) (env : Env Q) (h : (projectFC hN ht a).Spec m env) :
    evalCompact r ((projectFC hN ht a).main.output m) env = project (laneAccEval r a env) := by
  have hm : ((ringMulCircuit hN (a.β ⟨0, ht⟩) (a.Y 1)).main.output m).eval env =
      (a.β ⟨0, ht⟩).eval env * (a.Y 1).eval env := h
  simp [projectFC, FormalCircuit.mapOut_output, evalCompact, project, laneAccEval, RLin.eval_add,
    hm, Fin.sum_univ_two, pow_zero_index, first_power ht]

theorem projectFC_noPre [NeZero N] (hN : 2 * N < Q) (ht : 0 < t) (a : A) :
    (projectFC hN ht a).NoPre :=
  ringMulCircuit_noPre hN (a.β ⟨0, ht⟩) (a.Y 1)

theorem projectFC_sized [NeZero N] (hN : 2 * N < Q) (ht : 0 < t) (a : A) :
    (projectFC hN ht a).Sized (2 * N - 1) (2 * N - 1) :=
  (ringMulCircuit_sized hN (a.β ⟨0, ht⟩) (a.Y 1)).mapOut _

end ProtogaLattice.Exec.Circuit.CompactLane

namespace ProtogaLattice.Exec.Circuit.CompactLane

open ProtogaLattice.Exec.CompactLane (Compact)
local notation "Q" => Params.v1Modulus
variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}
local notation "P" => Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N
local notation "A" => LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N

def DependsBelow (a : P) (m : ℕ) : Prop :=
  LaneAccDepends (liftForms a) m

theorem projectFC_assumptions [NeZero N] (hN : 2 * N < Q) (ht : 0 < t) {a : A} {m : ℕ}
    (h : LaneAccDepends a m) :
    (projectFC hN ht a).Assumptions m ∧
    DependsBelow ((projectFC hN ht a).main.output m) ((projectFC hN ht a).main.next m) := by
  obtain ⟨hc, hr, hl, hμ, hK, hY, hβ, he, hu⟩ := h
  obtain ⟨hA, hP⟩ := ringMulCircuit_assume hN (hβ ⟨0, ht⟩) (hY 1)
  have hle := (ringMulCircuit hN (a.β ⟨0, ht⟩) (a.Y 1)).le_next m
  refine ⟨hA, fun i => (hc i).mono hle, fun i => (hr i).mono hle, fun i => (hl i).mono hle,
    hμ.mono hle, fun i j => (hK i j).mono hle, fun _ => RLin.dependsBelow_zero _,
    fun i => (hβ i).mono hle, (he.mono hle).add (((hY 0).mono hle).add hP), hu.mono hle⟩

theorem forms_depends {a : P} {m : ℕ} (h : DependsBelow a m) :
    ∀ f ∈ forms a, f.DependsBelow m := by
  intro f hf
  have ha := laneAccForms_depends h f
  apply ha
  simp only [forms, List.mem_append] at hf
  rcases hf with ((((((hf | hf) | hf) | hf) | hf) | hf) | hf) | hf <;>
    simp only [laneAccForms, liftForms, List.mem_append] <;> tauto

theorem compactDigestFC_assumptions (params : List ℕ) {a : P} {m : ℕ} (h : DependsBelow a m) :
    (compactDigestFC params a).Assumptions m ∧ ∀ f ∈ (compactDigestFC params a).main.output m,
      f.DependsBelow ((compactDigestFC params a).main.next m) :=
  ⟨hashFC_assumptions _ _ _ _ (forms_depends h), hashFC_depends _ _ _ _ (forms_depends h)⟩

theorem compactDigestFC_noPre (params : List ℕ) (a : P) : (compactDigestFC params a).NoPre :=
  hashFC_pre _ _ 4

end ProtogaLattice.Exec.Circuit.CompactLane
