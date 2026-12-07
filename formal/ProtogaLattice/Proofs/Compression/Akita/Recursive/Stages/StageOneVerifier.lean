import ProtogaLattice.Implementation.Compression.Akita.Recursive.Stages.StageOne

/-!
# Accepted first-child digit-range checks and the uniform interstage challenge
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageOne

open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

theorem product_checked {tau : List E} {state : Array UInt64} {raw : Bytes} {p : Product}
    (ok : prepare .basis16 tau state raw = some (.batched p)) :
    tau.length = 24 ∧
    AkitaSumcheckWire.Replayed productFormat true state raw p.trace.rounds p.trace.state p.trace.remaining ∧
    p.trace.rounds.length = 24 ∧
    AkitaFactored.finish (steps (Route.basis16.equality tau) p.trace) 0 = p.children 0 * p.children 1 ∧
    p.trace.remaining = (element.vector 2).encode p.children ++ (AkitaFoldResponseNonce.leb 3 p.nonce.val ++ p.remaining) ∧
    gammaState p.trace.state p.children p.nonce = p.state ∧ AkitaRingSwitch.workPasses 1 p.state = true ∧
    AkitaSuccessor.alphaAt p.state = some p.gamma := by
  have dims : tau.length = 24 := by
    by_contra bad
    simp [prepare,Route.variables,bad] at ok
  have pr : readProduct (Route.basis16.equality tau) state raw = some p := by
    cases h : readProduct (Route.basis16.equality tau) state raw with
    | none => simp [prepare,Route.variables,dims,h] at ok
    | some found => simpa [prepare,Route.variables,dims,h] using ok
  obtain ⟨read,bytes,product,g,work,challenge⟩ := (readProduct_iff ..).mp pr
  obtain ⟨length,replayed⟩ := (AkitaSumcheckWire.readRounds_iff ..).mp read
  exact ⟨dims,replayed,length.trans ((Route.equality_length ..).trans dims),product,bytes,g,work,challenge⟩

/-- A fixed false pair of child claims can match the honest batched leaf input at
at most one value of the interstage challenge. -/
theorem unique_batch {K : Type} [Field K] (left right a b x y : K) (different : (left,right) ≠ (a,b))
    (atX : left + x*right = a + x*b) (atY : left + y*right = a + y*b) : x = y := by
  have zero : (x-y)*(right-b) = 0 := by linear_combination atX - atY
  rcases mul_eq_zero.mp zero with hx | hr
  · exact sub_eq_zero.mp hx
  · have same := sub_eq_zero.mp hr
    rw [same] at atX
    exact (different (Prod.ext (add_right_cancel atX) same)).elim

theorem interstage_count {K : Type} [Field K] [Fintype K] [DecidableEq K]
    (left right a b : K) (different : (left,right) ≠ (a,b)) :
    (Finset.univ.filter fun x : K => left+x*right = a+x*b).card ≤ 1 :=
  Finset.card_le_one.mpr fun x hx y hy =>
    unique_batch left right a b x y different (Finset.mem_filter.mp hx).2 (Finset.mem_filter.mp hy).2

/-- Under a uniform extension-field challenge, the false pair is concealed on a
fraction at most `1/q²`. The pair and the two reference evaluations are fixed first. -/
theorem interstage_uniform (left right a b : E) (different : (left,right) ≠ (a,b)) :
    Compression.Lib.density (Finset.univ.filter fun x : E => left+x*right = a+x*b) ≤
      1 / (Params.v1Modulus : ℝ)^2 := by
  have count := interstage_count left right a b different
  simp only [Compression.Lib.density,E,Fq2.card,Nat.cast_pow]
  gcongr
  exact_mod_cast count

abbrev Next := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint →
  AkitaRecursiveFold.Checkpoint → ((g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) →
  Checkpoint → Bool

def afterSwitch (next : Next) : AkitaRecursiveSwitch.Next :=
  fun key row batch response sw => (read row sw).any (next key row batch response sw)

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaRecursiveSwitch.verify (afterSwitch next)

theorem child_stage_one (next : Next) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (afterSwitch next))) key row s t two) key row d s t two = some value) :
    ∃ three batch response sw one, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ read row sw = some one ∧
      next key row batch response sw one = true := by
  obtain ⟨three,batch,response,sw,setup,child,fold,switch,ok⟩ :=
    AkitaRecursiveSwitch.child_switch (afterSwitch next) key row d s t two value resolved
  change (read row sw).any (next key row batch response sw) = true at ok
  cases h : read row sw with
  | none => simp [h] at ok
  | some one => exact ⟨three,batch,response,sw,one,setup,child,fold,switch,h,by simpa [h] using ok⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveStageOne
