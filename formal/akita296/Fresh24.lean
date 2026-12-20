import W24Schedules
import tests.Meta.AxiomAudit

/-! The live 512-row create's W-only opening in the schedule model of SuperNeo #296,
commit `68b0b0d553297d83f1b6fbdd4216a032ce5f9e89`. Run `formal/scripts/check_fresh_akita.sh`.
The root's single evaluation opens a 24-variable polynomial. The two groups in the next
fold open the setup prefix and the folded witness (Akita §9).
-/

set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec (fieldModulus)
open Key20 (maps)

def root : Batch (Fin 1) where
  shape _ := { Key20.shapeW with
    innerDegree := 1024, innerPositive := ⟨by decide⟩, divides := ⟨8, rfl⟩, blocks := 128, blockLength := 128,
    sourceBase := 256, sourceDigits := 8, innerRank := 1, slices := 4, slicesPositive := ⟨by decide⟩, chain := some (maps 512) }
  carrierDegree _ := 128
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing _ := 4
  tower _ := rfl
  fold _ := ⟨31, 8, 6⟩
  openDegree := 128
  openDivides _ := ⟨2, rfl⟩
  openRank := 1
  chain := some (maps 128)

def prefixShape : Shape := { Key30.shapeS with
  outerDegree := 128, outerPositive := ⟨by decide⟩, divides := ⟨4, rfl⟩, blocks := 32, blockLength := 64, chain := some (maps 128) }

def witnessShape : Shape := { Key30.shapeW₁ Key30.w27 with
  outerDegree := 128, outerPositive := ⟨by decide⟩, divides := ⟨4, rfl⟩, blocks := 39, blockLength := 512, chain := some (maps 256) }

def offload : Batch (Fin 2) where
  shape := ![prefixShape, witnessShape]
  carrierDegree _ := 128
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing _ := 2
  tower i := by fin_cases i <;> rfl
  fold := ![⟨31, 16, 4⟩, ⟨31, 16, 3⟩]
  openDegree := 128
  openDivides i := by fin_cases i <;> decide
  openRank := 1
  chain := some (maps 128)

def packing : Key20.Level where
  shape := { (Key30.level₂ Key30.w27).shape with blocks := 26, blockLength := 1024 }
  opening := {
    carrierDegree := 64, planes := 2, packing := 1, tower := rfl, openDegree := 128,
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨51, 16, 3⟩
  vars := 20
  batch := 4

def trace₃ : Key20.Level where
  shape := { Key30.level₄.shape with
    blocks := 13, openingBase := 16, openingDigits := 16,
    certifiedBase := 16 }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128,
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 16, 3⟩
  vars := 19
  batch := 4

def trace₄ : Key20.Level where
  shape := { Key30.level₄.shape with blocks := 11, blockLength := 256, chain := none }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128,
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := none }
  fold := ⟨31, 32, 2⟩
  vars := 18
  batch := 3

def trace₅ : Key20.Level where
  shape := { Key20.level₄.shape with blocks := 5, outerRank := 2 }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64,
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := none }
  fold := ⟨53, 64, 2⟩
  vars := 17
  batch := 4

def terminal : Shape := { Key20.terminal with blocks := 6 }

def norm₃ : Key20.Squared := ⟨13, 702149281, 16⟩
def norm₅ : Key20.Squared := ⟨18, 1251384714, 15⟩
def normTerminal : Key20.Squared := ⟨18, 2550799754, 14⟩

theorem packingFits :
    root.quotientRoom 22 ≤ 2 ^ 24 ∧ root.rowCount + 1 ≤ 2 ^ 4 ∧
    prefixShape.blocks * prefixShape.blockLength * prefixShape.innerDegree = 2 ^ 20 ∧
    offload.quotientRoom 16 ≤ 2 ^ 22 ∧ offload.rowCount + 1 ≤ 2 ^ 5 ∧
    packing.opening.quotientRoom packing.fold 16 ≤ 2 ^ packing.vars ∧
    packing.opening.rowCount + 1 ≤ 2 ^ packing.batch := by decide

theorem tracesFit : ∀ L ∈ [trace₃, trace₄, trace₅],
    L.opening.cells L.fold ≤ 2 ^ L.vars ∧
    L.opening.traceRowCount + 1 ≤ 2 ^ L.batch ∧ 2 ≤ L.fold.responseBase ∧
    L.shape.certifiedBase < fieldModulus := by decide

theorem normsFit : ∀ entry ∈ [(trace₃, norm₃), (trace₅, norm₅)],
    entry.1.shape.blockLength * entry.1.shape.sourceDigits * entry.1.shape.innerDegree =
      2 ^ entry.2.vars ∧
    max (entry.1.shape.directLimit entry.1.fold) entry.2.limit < fieldModulus := by
  simp only [Shape.directLimit_eq]
  decide

def schedule : Row :=
  let pack : Group := ⟨false, .packing, .coefficient⟩
  let setup : Group := ⟨true, .packing, .coefficient⟩
  let coeff : Group := ⟨false, .trace, .coefficient⟩
  let euclid : Group := ⟨false, .trace, .euclidean⟩
  ⟨[⟨[pack], true, .quotientLift, 1, 2 ^ 24, 9991552⟩,
    ⟨[setup, pack], true, .quotientLift, 1, 9991552, 3387904⟩,
    ⟨[pack], true, .quotientLift, 1, 3387904, 812032⟩,
    ⟨[euclid], true, .quotientFree, 1, 812032, 354304⟩,
    ⟨[coeff], false, .quotientFree, 1, 354304, 157056⟩,
    ⟨[euclid], false, .quotientFree, 1, 157056, 97216⟩], 97216⟩

theorem scheduleConditions :
    schedule.Compressed ∧ schedule.RingChecks ∧ schedule.Interface ∧
    schedule.Chained ∧ ¬schedule.Methods := by decide

section Extraction

abbrev rootChallenges (E : Type) (_ : Fin 1) : Set (Rq 128) :=
  {c | ∃ slot : Replay.CodeSlot E, Replay.CodeSlot.open Key20.open128 Key20.open128_fits slot = some c}

variable {E : Type} [CommRing E] [Module Zq E]
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E} {st : root.Statement E}
  {fork : root.Fork} {digits : root.Carried}

set_option maxHeartbeats 1000000 in
theorem rootOpensOrCollision
    (accepts : fork.Accepts β (rootChallenges E) st) (opens : digits.Opens β st) :
    (root.forkCollision st fork digits).isSome ∨
      (Batch.extract fork digits).Opens β (fun _ => 62)
        (fun g => (root.fold g).sourceBound (root.shape g)) st
        (fun g => (root.shape g).decode ((Batch.extract fork digits).certified g).source) :=
  Batch.extract_opens_or_collision (mass := fun _ => 31) (peak := fun _ => 1)
    (fun _ => Key20.units_of_mem (decode := Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits) (ones := 31) (twos := 0) 6 (by decide)
      fun decoded => (Replay.open_mem decoded).1)
    (fun _ => Key20.sparse_of_mem (decode := Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits) (ones := 31) (twos := 0) fun decoded => (Replay.open_mem decoded).1)
    (fun _ => by decide +revert) accepts opens

/-- Akita Corollaries 10.25 and 10.32 on the one W24 commitment. The reference opens the same
key and payload for every fork. Its table is base-field valued, including zero padding. -/
theorem rootTableOrCollision {reference : Decommitment (root.shape 0)} {table : Table}
    (bound : reference.Opens (st.key 0) (st.payload 0) table)
    (short : ∀ i, vecNormInf (reference.source i) ≤ 128)
    (accepts : fork.Accepts β (rootChallenges E) st) (opens : digits.Opens β st) :
    (root.forkCollision st fork digits).isSome ∨
      (collision (st.key 0) ((root.fold 0).innerBound (root.shape 0))
        ((Batch.extract fork digits).certified 0) reference).isSome ∨
      (root.shape 0).decode ((Batch.extract fork digits).certified 0).source = table := by
  obtain fail | recovered := rootOpensOrCollision accepts opens
  · exact Or.inl fail
  refine Or.inr (or_iff_not_imp_right.mpr fun different => ?_)
  exact collision_isSome (recovered.groups 0).certified bound short (by decide) different

/-- Two extractions under the same early commitment may use different opening points, claims,
and challenges. If both produce a weak opening, disagreeing W tables yield a Module-SIS solution
(Akita Lemma 10.23). -/
theorem compatibleTables {other : root.Statement E} {otherFork : root.Fork} {otherDigits : root.Carried}
    (sameKey : other.key 0 = st.key 0) (samePayload : other.payload 0 = st.payload 0)
    (accepts : fork.Accepts β (rootChallenges E) st) (opens : digits.Opens β st)
    (otherAccepts : otherFork.Accepts β (rootChallenges E) other) (otherOpens : otherDigits.Opens β other) :
    (root.forkCollision st fork digits).isSome ∨ (root.forkCollision other otherFork otherDigits).isSome ∨
      (tableCollision (st.key 0) ((root.fold 0).innerBound (root.shape 0))
        ((Batch.extract fork digits).certified 0) ((Batch.extract otherFork otherDigits).certified 0)).isSome ∨
      (root.shape 0).decode ((Batch.extract fork digits).certified 0).source =
        (root.shape 0).decode ((Batch.extract otherFork otherDigits).certified 0).source := by
  obtain fail | recovered := rootOpensOrCollision accepts opens
  · exact Or.inl fail
  obtain fail | recovered' := rootOpensOrCollision otherAccepts otherOpens
  · exact Or.inr (Or.inl fail)
  have bound := (recovered'.groups 0).certified
  change ((Batch.extract otherFork otherDigits).certified 0).Opens 62
    ((root.fold 0).sourceBound (root.shape 0)) (other.key 0) (other.payload 0) _ at bound
  rw [sameKey, samePayload] at bound
  exact Or.inr (Or.inr (or_iff_not_imp_right.mpr fun different =>
    tableCollision_isSome (recovered.groups 0).certified bound (by decide) different))

end Extraction

open NightstreamFPrime.Spec.Compression.Lib (mle)

theorem rootEvaluation {E : Type} [CommRing E] [Algebra Zq E]
    {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E} {st : root.Statement E}
    {ω : root.Weak} {factorBound sourceBound : Fin 1 → ℕ}
    (opened : ω.Opens β factorBound sourceBound st
      (fun g => (root.shape g).decode (ω.certified g).source))
    (block position pack tail : List E)
    (blocks : block.length = 7) (positions : position.length = 7)
    (packs : pack.length = 3) (tails : tail.length = 7)
    (placed : st.point 0 = Point.ofSegments (root.opening 0) block position pack tail) :
    st.weight 0 * mle (pack ++ tail ++ position ++ block)
      (fun cell => algebraMap Zq E ((root.shape 0).decode (ω.certified 0).source cell)) = st.value := by
  have planes : (root.opening 0).partialPlane (fun column => ω.partials ⟨0, column⟩) =
      fun i t => contract (β 0) (st.point 0) t (gadget (root.shape 0).sourceBase ((ω.certified 0).source i)) :=
    funext fun i => funext fun t => (opened.groups 0).planes i t
  have row := opened.value
  unfold Batch.scalar at row
  rw [Fin.sum_univ_one, planes, placed, scalar_contract_eq_mle (O := root.opening 0) (β 0) block position pack tail
    (by rw [blocks]; decide) (by rw [positions]; decide) (by rw [packs]; decide)
    (by rw [tails]; decide) ((ω.certified 0).source)] at row
  simpa only [List.append_assoc] using row

open AkitaSchedules in
def expectedTower : List (List (List ℕ) × List ℕ) :=
  let groups {n : ℕ} (B : Batch (Fin n)) (digits align vars batch : ℕ) :=
    ((List.finRange n).map fun g => entry (31, 0) (B.shape g) (B.opening g) (B.fold g) none,
      [((List.finRange n).map fun g => columns (B.shape g) (B.opening g)).sum,
        aligned (B.quotientRoom digits) align, vars, B.rowCount, batch])
  let trace (L : Key20.Level) (twos : ℕ) (norm : Option Key20.Squared) :=
    ([entry (31, twos) L.shape L.opening L.fold norm], [columns L.shape L.opening,
      L.opening.cells L.fold, L.vars, L.opening.traceRowCount, L.batch])
  [groups root 22 (block (root.opening 0)) 24 4,
    groups offload 16 (groupsAlign offload) 22 5,
    ([entry (31, 10) packing.shape packing.opening packing.fold none],
      [columns packing.shape packing.opening, aligned (packing.opening.quotientRoom packing.fold 16)
        (block packing.opening), packing.vars, packing.opening.rowCount, packing.batch]),
    trace trace₃ 0 norm₃, trace trace₄ 0 none, trace trace₅ 11 norm₅]

open AkitaSchedules in
#eval show IO Unit from do
  let catalog ← IO.ofExcept (Lean.Json.parse (include_str "../../crates/protogalattice/artifacts/key30_fresh.aks"))
  let schedules ← IO.ofExcept <| do
    let rows ← (← catalog.getObjVal? "rows").getArr?
    let schedules ← rows.toList.mapM (·.getObjVal? "schedule")
    schedules.filterM fun schedule => do
      return (← nat schedule ["root", "input_witness_len"]) == 2 ^ 24
  let [s] := schedules | throw <| IO.userError "expected one W24 row"
  let actualSchedule ← IO.ofExcept <| row (Lean.Json.mkObj [("schedule", s)])
  unless actualSchedule == schedule do throw <| IO.userError s!"W24 schedule differs: {repr actualSchedule}"
  let actual ← IO.ofExcept (fileTower s)
  unless actual == expectedTower do
    throw <| IO.userError s!"W24 folds differ: file {actual}, model {expectedTower}"
  let term ← IO.ofExcept (s.getObjVal? "terminal" >>= fileTerminal)
  unless term == terminalNumbers (31, 11) terminal normTerminal do
    throw <| IO.userError s!"W24 terminal differs: {term}"
  let folds ← IO.ofExcept ((s.getObjVal? "recursive_folds") >>= Lean.Json.getArr?)
  let setup ← IO.ofExcept <| do
    let first ← folds[0]?.elim (throw "missing setup fold") pure
    let groups ← (← field first ["params", "groups", "entries"]).getArr?
    nat (← groups[0]?.elim (throw "missing setup group") pure) ["setup_natural_len"]
  unless setup == 2 ^ 20 do throw <| IO.userError s!"W24 setup prefix differs: {setup}"

#audit_axioms ProtogaLattice.Akita.Fresh24.packingFits
#audit_axioms ProtogaLattice.Akita.Fresh24.tracesFit
#audit_axioms ProtogaLattice.Akita.Fresh24.normsFit
#audit_axioms ProtogaLattice.Akita.Fresh24.scheduleConditions
#audit_axioms ProtogaLattice.Akita.Fresh24.rootOpensOrCollision
#audit_axioms ProtogaLattice.Akita.Fresh24.rootTableOrCollision
#audit_axioms ProtogaLattice.Akita.Fresh24.compatibleTables
#audit_axioms ProtogaLattice.Akita.Fresh24.rootEvaluation

end ProtogaLattice.Akita.Fresh24
