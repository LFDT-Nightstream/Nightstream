import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock
import NightstreamFPrime.Lifecycle.RandomOracle.SelectedQueries
import Mathlib.Data.Fintype.EquivFin

set_option autoImplicit false

namespace WasmFreshQuerySupport

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.RandomOracle
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle

variable {width : ℕ} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}

private local instance : NeZero Poseidon2.rate := ⟨by decide⟩

private abbrev S := LightSchedule.schedule width fits
private abbrev P := Test.Point (S (fits := fits)) 8
private abbrev M := (S (fits := fits)).Messages 8
private def firstRound : Fin (S (fits := fits)).shape.cubeVariables := ⟨0, by change 0 < 28; decide⟩

private def firstWord (m : M (fits := fits)) : F :=
  ((m.rounds firstRound).coefficients.headD K.zero).c0

private def tag (m : M (fits := fits)) : F := if firstWord m = 0 then 1 else 0

private def row {n : ℕ} (codes : Fin n ↪ (Fin 8 → F)) (m : M (fits := fits))
    (b : F) (j : Fin n) : M (fits := fits) :=
  ⟨fun _ => ⟨(⟨tag m, b⟩ : K) :: List.ofFn (fun k => K.embed (codes j k)), by simp⟩, m.output⟩

private noncomputable def address {n : ℕ} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) (k : F × Fin n) : P (fits := fits) :=
  Test.point s (row codes m k.1 k.2) (.rho LightFork.first)

private theorem address_injective {n : ℕ} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) :
    Function.Injective (address codes s m) := by
  intro x y eq
  have msgs := (Fork.rhoPoint_identifies LightFork.first eq).2
  have coeff := congrArg (fun v : M (fits := fits) => (v.rounds firstRound).coefficients) msgs
  have parts := List.cons.inj coeff
  refine Prod.ext (congrArg K.c1 parts.1) (codes.injective ?_)
  exact funext fun k => congrArg K.c0 (congrFun (List.ofFn_injective parts.2) k)

private theorem address_ne_pivot {n : ℕ} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) (k : F × Fin n) :
    address codes s m k ≠ Test.point s m (.rho LightFork.first) := by
  intro eq
  have same := congrArg firstWord (Fork.rhoPoint_identifies LightFork.first eq).2
  change tag m = firstWord m at same
  unfold tag at same
  split at same <;> simp_all [fieldModulus]

private def probe {Point Out : Type} (finish : Bool → Out) :
    List Point → Bool → OracleComp Point Test.Answer Out
  | [], seen => .done (finish seen)
  | p :: rest, seen => .query p fun a =>
      probe finish rest (seen || decide (Fork.scalar a = Fork.scalar (fun _ => 0)))

private theorem probe_queries {Point Out : Type} (o : Point → Test.Answer) (finish : Bool → Out)
    (l : List Point) (seen : Bool) : (probe finish l seen).queries o = l := by
  induction l generalizing seen with
  | nil => rfl
  | cons p l ih => exact congrArg (p :: ·) (ih _)

private theorem probe_run {Point Out : Type} (o : Point → Test.Answer) (finish : Bool → Out)
    (l : List Point) (seen : Bool) :
    (probe finish l seen).run o =
      finish (seen || l.any (fun p => decide (Fork.scalar (o p) = Fork.scalar (fun _ => 0)))) := by
  induction l generalizing seen with
  | nil => simp [probe, OracleComp.run]
  | cons p l ih =>
    simp only [probe, OracleComp.run, ih, List.any_cons, Bool.or_assoc]

private theorem probe_bound {Point Out : Type} (finish : Bool → Out) (l : List Point) (seen : Bool) :
    (probe finish l seen).QueryBound l.length := by
  induction l generalizing seen with
  | nil => exact .done _ _
  | cons p l ih => exact .query _ _ _ (fun _ => ih _)

private noncomputable def branching {n : ℕ} {Out : Type} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) (base : Out) (other : Bool → Out) :
    OracleComp (P (fits := fits)) Test.Answer Out :=
  .query (Test.point s m (.rho LightFork.first)) fun a =>
    probe (if a 0 = 0 then fun _ => base else other)
      (List.ofFn fun j : Fin n => address codes s m (a 0, j)) false

private theorem branching_bound {n : ℕ} {Out : Type} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) (base : Out) (other : Bool → Out) :
    (branching codes s m base other).QueryBound (n+1) := by
  refine .query _ _ n fun a => ?_
  simpa only [List.length_ofFn] using probe_bound
    (if a 0 = 0 then fun _ => base else other)
    (List.ofFn fun j : Fin n => address codes s m (a 0, j)) false

private theorem branching_queries {n : ℕ} {Out : Type} (codes : Fin n ↪ (Fin 8 → F))
    (s : (S (fits := fits)).Statement) (m : M (fits := fits))
    (base : Out) (other : Bool → Out) (o : LightFork.Oracle width fits) :
    let pivot := Test.point s m (.rho LightFork.first)
    (branching codes s m base other).queries o =
      pivot :: List.ofFn (fun j : Fin n => address codes s m ((o pivot) 0, j)) := by
  simp only [branching, OracleComp.queries, probe_queries]

private abbrev span : ℕ := 2^127-1
private abbrev branches : ℕ := 2^22

private noncomputable def codes : Fin span ↪ (Fin 8 → F) :=
  Classical.choice (Function.Embedding.nonempty_of_card_le (by
    calc
      Fintype.card (Fin span) = span := Fintype.card_fin _
      _ ≤ fieldModulus ^ 8 := by decide +kernel
      _ = Fintype.card (Fin 8 → F) := by rw [Fintype.card_pi_const]; exact congrArg (· ^ 8) (Fintype.card_fin fieldModulus).symm))

private def label (i : Fin branches) : F :=
  ⟨i.val + 1, (Nat.succ_le_of_lt i.isLt).trans_lt (by decide +kernel : branches < fieldModulus)⟩

private theorem label_injective : Function.Injective label := by
  intro i j eq
  apply Fin.ext
  have h := congrArg Fin.val eq
  change i.val + 1 = j.val + 1 at h
  omega

private theorem label_ne_zero (i : Fin branches) : label i ≠ 0 := by
  intro eq
  have h := congrArg Fin.val eq
  change i.val + 1 = 0 at h
  omega

private noncomputable def named {n b : ℕ} (encode : Fin n ↪ (Fin 8 → F)) (labels : Fin b ↪ F)
    (s : (S (fits := fits)).Statement) (m : M (fits := fits)) : (Fin b × Fin n) ↪ P (fits := fits) where
  toFun k := address encode s m (labels k.1, k.2)
  inj' := fun x y eq => by
    have paired := address_injective encode s m eq
    exact Prod.ext (labels.injective (congrArg Prod.fst paired))
      (congrArg (fun k : F × Fin n => k.2) paired)

def HasFreshSupport {Out Start : Type} (game : Fork.Game (S (fits := fits)) 8 Out Start)
    (base : Out) (o : LightFork.Oracle width fits) (calls b count : ℕ) : Prop :=
    ∃ (a : OracleComp (P (fits := fits)) Test.Answer Out) (tape : Fin b → LightFork.Oracle width fits)
      (fresh : Finset (P (fits := fits))),
      a.QueryBound calls ∧ a.run o = base ∧
      (LightReverseClock.retryTargets game a o b tape).length = b ∧
      fresh.card = count ∧
      (∀ p, p ∈ fresh ↔ p ∉ a.queries o ∧
        ∃ r ∈ LightReverseClock.retryTargets game a o b tape, p ∈ a.queries r) ∧
      (∀ p ∈ fresh, ∃ msgs, p = Test.point (game.statement base) msgs (.rho LightFork.first))

private theorem support {n b budget : ℕ} (encode : Fin n ↪ (Fin 8 → F)) (labels : Fin b ↪ F)
    (nonzero : ∀ i, labels i ≠ 0) (pick : Fin budget → Fin b) (covers : Function.Surjective pick)
    {Out Start : Type} (game : Fork.Game (S (fits := fits)) 8 Out Start)
    (base : Out) (other : Bool → Out)
    (different : ∀ seen, LightReverseClock.target game (other seen) ≠ LightReverseClock.target game base)
    (o : LightFork.Oracle width fits) (initial : o (LightReverseClock.target game base) 0 = 0) :
    HasFreshSupport game base o (n+1) budget (b*n) := by
  classical
  let s := game.statement base
  let m := game.messages base
  let pivot := LightReverseClock.target game base
  let a := branching encode s m base other
  let tape := fun i : Fin budget => (fun _ _ => labels (pick i) : LightFork.Oracle width fits)
  let replay := fun i => LightReverseClock.retryOracle game o base (tape i)
  have val (i) : replay i pivot 0 = labels (pick i) := by
    simp [replay, LightReverseClock.retryOracle, pivot, tape]
  have ha : a.run o = base := by
    change o (Test.point s m (.rho LightFork.first)) 0 = 0 at initial
    simp only [a, branching, OracleComp.run, probe_run, initial, ite_true]
  have miss (i : Fin budget) : LightReverseClock.target game (a.run (replay i)) ≠ pivot := by
    have h : ∃ seen, a.run (replay i) = other seen := by
      unfold a branching
      simp only [OracleComp.run, probe_run]
      change ∃ seen, (if replay i pivot 0 = 0 then _ else other) _ = other seen
      rw [val, ite_eq_right (nonzero (pick i))]
      exact ⟨_, rfl⟩
    obtain ⟨seen, hs⟩ := h
    rw [hs]
    exact different seen
  have runs := LightReverseClock.retryTargets_of_mismatch game a o budget tape (by
    rw [ha]; exact miss)
  rw [ha] at runs
  let fresh := Finset.univ.map (named encode labels s m)
  refine ⟨a, tape, fresh, branching_bound .., ha, ?_, ?_, ?_, ?_⟩
  · rw [runs, List.length_ofFn]
  · simp only [fresh, Finset.card_map, Finset.card_univ, Fintype.card_prod, Fintype.card_fin]
  · intro p
    constructor
    · intro hp
      obtain ⟨⟨i,j⟩, _, rfl⟩ := Finset.mem_map.mp hp
      have inBase := branching_queries encode s m base other o
      obtain ⟨index, found⟩ := covers i
      have inRetry := branching_queries encode s m base other (replay index)
      change o pivot 0 = 0 at initial
      change a.queries o = pivot :: _ at inBase
      constructor
      · rw [inBase]
        simp only [List.mem_cons, List.mem_ofFn, not_or]
        refine ⟨address_ne_pivot encode s m (labels i, j), ?_⟩
        rintro ⟨k, same⟩
        have h := congrArg Prod.fst (address_injective encode s m same)
        change o pivot 0 = labels i at h
        exact nonzero i (h.symm.trans initial)
      · refine ⟨replay index, ?_, ?_⟩
        · rw [runs]
          exact List.mem_ofFn.mpr ⟨index, rfl⟩
        · rw [inRetry]
          apply List.mem_cons_of_mem
          apply List.mem_ofFn.mpr
          exact ⟨j, by change address encode s m (replay index pivot 0, j) = _; rw [val, found]; rfl⟩
    · rintro ⟨outside, r, member, queried⟩
      rw [runs] at member
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp member
      change p ∈ a.queries (replay i) at queried
      rw [branching_queries] at queried
      rcases List.mem_cons.mp queried with atPivot | suffix
      · exact False.elim (outside (by rw [branching_queries, atPivot]; exact List.mem_cons_self))
      · obtain ⟨j, atSuffix⟩ := List.mem_ofFn.mp suffix
        apply Finset.mem_map.mpr
        refine ⟨(pick i,j), Finset.mem_univ _, ?_⟩
        change address encode s m (labels (pick i),j) = p
        change address encode s m (replay i pivot 0,j) = p at atSuffix
        rwa [val] at atSuffix
  · intro p hp
    obtain ⟨⟨i,j⟩, _, rfl⟩ := Finset.mem_map.mp hp
    exact ⟨row encode m (labels i) j, rfl⟩

theorem light_rho_support (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))
    (key : BoundedDepth.CircuitKey width fits) (base : ForkLink.Attempt width fits)
    (budget : ℕ) (enough : 2^22 ≤ budget) (o : LightFork.Oracle width fits)
    (initial : o (LightReverseClock.target (LightFork.game ajtai key) base) 0 = 0) :
    HasFreshSupport (LightFork.game ajtai key) base o (2^127) budget (2^22 * (2^127-1)) := by
  let game := LightFork.game ajtai key
  let m := game.messages base
  let j : Fin span := ⟨0, by decide +kernel⟩
  let other (hit : Bool) : ForkLink.Attempt width fits :=
    let msg := row codes m (if hit then 1 else 0) j
    {base with link := {base.link with fold := {base.link.fold with proof := .light ⟨msg.rounds, msg.output⟩}}}
  have different (hit : Bool) : LightReverseClock.target game (other hit) ≠ LightReverseClock.target game base :=
    address_ne_pivot codes (game.statement base) m ((if hit then 1 else 0), j)
  let pick (i : Fin budget) : Fin branches := if h : i.val < branches then ⟨i.val, h⟩ else ⟨0, by decide⟩
  have covers (i : Fin branches) : ∃ j, pick j = i :=
    ⟨i.castLE enough, by simp [pick, i.isLt]⟩
  have found := support codes (⟨label, label_injective⟩ : Fin branches ↪ F) label_ne_zero pick covers
    game base other different o initial
  rwa [show span + 1 = 2^127 by decide +kernel] at found

end WasmFreshQuerySupport

namespace SelectedAddressTest

open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle

private def program : OracleComp (Fin 3) Bool (Fin 3) :=
  .query 2 fun _ => .query 0 fun b => .query 2 fun _ => .done (if b then 0 else 1)

example : SelectedQueries.live program id (fun _ => false) = {0, 1} := by
  ext p
  fin_cases p <;>
    simp [SelectedQueries.live, program, OracleComp.run, OracleComp.queries, Bool.exists_bool, Function.update]

end SelectedAddressTest

namespace SharedSuffixTest

open NightstreamFPrime.Spec.RandomOracle

private def twoReads : OracleComp Bool Bool Bool := .query false fun _ => .query true .done

private def table (pivot suffix : Bool) : Bool → Bool := fun p => if p then suffix else pivot

example (before after : Bool) :
    (Finset.univ.filter (fun coins : Bool × Bool =>
      twoReads.run (table before coins.1) = twoReads.run (Function.update (table before coins.1) false after))).card = 4 ∧
    (Finset.univ.filter (fun coins : Bool × Bool =>
      twoReads.run (table before coins.1) = twoReads.run (table after coins.2))).card = 2 := by
  cases before <;> cases after <;> decide

end SharedSuffixTest
