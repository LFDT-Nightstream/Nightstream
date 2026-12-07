import ProtogaLattice.Implementation.Compression.Akita.StageTwo.PackingLayout
import ProtogaLattice.Implementation.Compression.Verifier.Pass

/-!
# Quotient-lift relation-matrix weight for the ordinary Akita root

Akita d50f700 `relation/evaluation.rs::eval_flat_at_point_with_deferred_setup`,
`setup_contribution/structured.rs::evaluate_structured_group` and
`witness.rs::{t_coefficient_index,r_coefficient_index}`. The registered coefficient-packing
groups contribute their T columns to the structured term. The Stage 3 input is a claimed
setup contribution, whose authentication requires the setup sumcheck and the successor opening.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRelationMatrix

open CompressedArgument CompressedProfile Compression.Lib AkitaStageTwoPacking
attribute [local instance] Circuit.fact_nonSquare_v1

structure EqualityTable where
  coordinates : List E
  entries : Array E

def tabulate (point : List E) : EqualityTable :=
  ⟨point, Array.ofFn fun i : Fin (2^point.length) => eqAt point i.val⟩

def EqualityTable.lookup (t : EqualityTable) (j : ℕ) : E :=
  if h : j < t.entries.size then t.entries[j] else eqAt t.coordinates j

theorem tabulate_eq (p : List E) (j : ℕ) : (tabulate p).lookup j = eqAt p j := by
  simp [tabulate, EqualityTable.lookup]

structure Selector where
  stride : ℕ
  low : EqualityTable
  high : EqualityTable

def selector (point : List E) : Selector :=
  let k := point.length/2
  ⟨2^k,tabulate (point.take k),tabulate (point.drop k)⟩

def Selector.get (s : Selector) (j : ℕ) : E :=
  s.low.lookup (j%s.stride) * s.high.lookup (j/s.stride)

theorem selector_eq (point : List E) (j : ℕ) : (selector point).get j = eqAt point j := by
  simp only [selector,Selector.get,tabulate_eq,Compression.Verifier.eqAt_split]

def coefficientBits := 7

def sum (n : ℕ) (f : ℕ → E) : E := (List.range n).foldl (fun v i => v+f i) 0

structure Group where
  profile : Profile
  layout : GroupLayout

def Group.tStart (g : Group) := g.layout.eStart + g.profile.geometry.blocks * 22 * 256
def Group.innerRow (g : Group) := g.layout.consistencyRow + 1
def Group.outerRow (g : Group) := g.innerRow + g.profile.inner.rank
def Group.outerRows (g : Group) := g.profile.outer.rank * g.profile.geometry.slices
def Group.innerQuotient (g : Group) := g.layout.quotientStart + 22 * 256
def Group.outerQuotient (g : Group) :=
  g.innerQuotient + 22 * g.profile.inner.rank * g.profile.inner.dimension

def ambientValue (powers : Array E) (dimension : ℕ) (c : AkitaSparseGroup.Challenge) : E :=
  (c.ambient dimension).foldl (fun v (i, sign) =>
    let coeff := powers[i]?.getD 0
    if sign < 0 then v-coeff else v+coeff) 0

/-- The inner dimensions, outer dimensions and common 128-coefficient block determine
the subcolumn and lane powers. Digits increase within a subcolumn in the physical T span. -/
def Group.structured (g : Group) (alpha : E) (tau1 : List E) (select : ℕ → E)
    (challenges : List AkitaSparseGroup.Challenge) : E :=
  let a := g.profile.inner.dimension
  let b := g.profile.outer.dimension
  let subcolumns := a/b
  let lanes := b/128
  let powers := ((List.range a).scanl (fun x _ => x*alpha) 1).toArray
  let digits := ((List.range 22).map fun d => (8:E)^d).zipIdx
  let low := ((List.range lanes).map fun j => powers[128*j]?.getD 0).zipIdx
  let base := g.tStart/128
  let selectDigit := fun idx => digits.foldl (fun v (digit,i) =>
    v + digit * (low.foldl (fun z (power,j) =>
      z + power * select (base+(idx*22+i)*lanes+j)) 0)) 0
  (challenges.zipIdx).foldl (fun v (c,block) =>
    let t := sum g.profile.inner.rank fun i =>
      eqAt tau1 (g.innerRow+i) * sum subcolumns fun s =>
        (powers[s*b]?.getD 0) * selectDigit ((block*g.profile.inner.rank+i)*subcolumns+s)
    v + ambientValue powers a c * t) 0

def quotientRows (alpha : E) (tau1 : List E) (select : ℕ → E)
    (first count start dimension : ℕ) : E :=
  let lanes := dimension/128
  let powers := (List.range lanes).map fun j => alpha^(128*j)
  let digits := (List.range 22).map fun k => (8:E)^k
  Neg.neg (alpha^dimension+1) * sum count fun i =>
    eqAt tau1 (first+i) * (digits.zipIdx).foldl (fun v (digit,k) =>
      v + digit * (powers.zipIdx).foldl (fun z (power,j) =>
        z + power*select (start/128+(i*22+k)*lanes+j)) 0) 0

def Group.quotients (g : Group) (alpha : E) (tau1 : List E) (select : ℕ → E) : E :=
  quotientRows alpha tau1 select g.innerRow g.profile.inner.rank g.innerQuotient g.profile.inner.dimension +
    quotientRows alpha tau1 select g.outerRow g.outerRows g.outerQuotient g.profile.outer.dimension

/-- The final uncompressed output row follows the witness group's outer rows,
after the inverse, key and witness relation groups. -/
def openingQuotient (w : Group) (alpha : E) (tau1 : List E) (select : ℕ → E) : E :=
  quotientRows alpha tau1 select (w.outerRow + w.outerRows) 1
    (w.outerQuotient + w.outerRows*22*w.profile.outer.dimension) 256

def groups (row : ℕ × ℕ) : Option (Fin 3 → Group) := do
  let (w,v) ← catalog.lookup row
  let gs ← registeredLayout row
  return fun i => ⟨![key30,w,v] i,gs i⟩

def Group.Fits (g : Group) (shape : AkitaRingSwitch.Shape) : Prop :=
  128 ∣ g.profile.outer.dimension ∧ g.profile.outer.dimension ∣ g.profile.inner.dimension ∧
    g.tStart % 128 = 0 ∧ g.innerQuotient % 128 = 0 ∧
    g.tStart + g.profile.geometry.blocks * g.profile.inner.rank * 22 * g.profile.inner.dimension ≤
      shape.liveCoefficients ∧
    g.outerQuotient + g.outerRows * 22 * g.profile.outer.dimension ≤ shape.liveCoefficients ∧
    g.outerRow + g.outerRows ≤ shape.relationRows

instance (g : Group) (shape : AkitaRingSwitch.Shape) : Decidable (g.Fits shape) := by
  unfold Group.Fits
  infer_instance

theorem registered_ranges (row : ℕ × ℕ) (gs : Fin 3 → Group) (geom : AkitaRingSwitch.Shape)
    (registered : groups row = some gs) (shape : AkitaRingSwitch.shape row = some geom) :
    (∀ i, (gs i).Fits geom) ∧
    (gs 1).outerQuotient + ((gs 1).outerRows * (gs 1).profile.outer.dimension + 256) * 22 ≤
      geom.liveCoefficients ∧ (gs 1).outerRow + (gs 1).outerRows < geom.relationRows := by
  obtain ⟨profiles,hp,_⟩ := Option.bind_eq_some_iff.mp registered
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp hp
  have member : (row,profiles) ∈ catalog := by rw [eq]; simp
  have all : catalog.all (fun e => (groups e.1).any fun resolved =>
      (AkitaRingSwitch.shape e.1).any fun geometry => decide
        ((∀ i, (resolved i).Fits geometry) ∧
          (resolved 1).outerQuotient + ((resolved 1).outerRows * (resolved 1).profile.outer.dimension + 256) * 22 ≤
            geometry.liveCoefficients ∧ (resolved 1).outerRow + (resolved 1).outerRows < geometry.relationRows)) = true := by decide
  simpa only [registered,shape,Option.any_some,decide_eq_true_eq] using List.all_eq_true.mp all (row,profiles) member

def evaluate (gs : Fin 3 → Group) (challenges : Fin 3 → List AkitaSparseGroup.Challenge)
    (alpha : E) (tau1 point : List E) (setupClaim : E) : E :=
  let common := mle (point.take coefficientBits) (fun i => alpha^i)
  let select := (selector (point.drop coefficientBits)).get
  let structured := (List.finRange 3).map fun i => (gs i).structured alpha tau1 select (challenges i)
  let quotients := (List.finRange 3).map fun i => (gs i).quotients alpha tau1 select
  common * (structured.sum + quotients.sum + openingQuotient (gs 1) alpha tau1 select + setupClaim)

def weight (row : ℕ × ℕ) {r : AkitaRootVerifier.Root} (decoded : AkitaFoldChallengeVerifier.Decoded r)
    (alpha : E) (tau1 point : List E) (setupClaim : E) : Option E := do
  let gs ← groups row
  let geom ← AkitaRingSwitch.shape row
  let challenges := rootChallenges decoded
  guard (tau1.length = geom.tau1Vars ∧ point.length = geom.tau0Vars ∧
    ∀ i, (challenges i).length = (gs i).profile.geometry.blocks)
  return evaluate gs challenges alpha tau1 point setupClaim

theorem weight_iff (row : ℕ × ℕ) {r : AkitaRootVerifier.Root} (decoded : AkitaFoldChallengeVerifier.Decoded r)
    (alpha : E) (tau1 point : List E) (setupClaim value : E) :
    weight row decoded alpha tau1 point setupClaim = some value ↔ ∃ gs geom,
      groups row = some gs ∧ AkitaRingSwitch.shape row = some geom ∧
      tau1.length = geom.tau1Vars ∧ point.length = geom.tau0Vars ∧
      (∀ i, (rootChallenges decoded i).length = (gs i).profile.geometry.blocks) ∧
      evaluate gs (rootChallenges decoded) alpha tau1 point setupClaim = value := by
  constructor
  · intro ok
    obtain ⟨gs,registered,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨geom,shape,ok⟩ := Option.bind_eq_some_iff.mp ok
    by_cases h : tau1.length = geom.tau1Vars ∧ point.length = geom.tau0Vars ∧
      ∀ i, (rootChallenges decoded i).length = (gs i).profile.geometry.blocks
    · exact ⟨gs,geom,registered,shape,h.1,h.2.1,h.2.2,by simpa [h,guard] using ok⟩
    · simp [h,guard] at ok
  · rintro ⟨gs,geom,reg,shape,rows,coords,blocks,rfl⟩
    simp [weight,reg,shape,rows,coords,blocks,guard]

theorem evaluate_change (gs : Fin 3 → Group) (cs : Fin 3 → List AkitaSparseGroup.Challenge)
    (alpha : E) (tau1 point : List E) (setupClaim change : E) :
    evaluate gs cs alpha tau1 point (setupClaim+change) =
      evaluate gs cs alpha tau1 point setupClaim + mle (point.take coefficientBits) (fun i => alpha^i) * change := by
  simp only [evaluate]
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaRelationMatrix
