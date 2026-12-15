import K30RomSealRepackCarry

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Fresh24.W24Link (Row)
open K30V29W29 hiding mass
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
noncomputable section

structure Branch where
  cert : Certificate
  table : Table
  answers : Fin 5 → Reply
  slot : Wire.Opening.Slot

variable (s : Supply) (A : Fresh.Key) (z : Branch)

def output₂ := Lift.output (supply .v29w29 s) (Registered.tower s A).β₂
  (Row.segment (z.cert.opening.fold 0).row coefficient.opening) z.table (z.answers 0)

theorem live₃ (cell : ℕ) (large : 1310720 ≤ cell) :
    packed (E := E) (output₂ s A z) cell = 0 := by
  apply packed_of_le (bound := 2600832) _ (by omega)
  intro k hk
  unfold output₂ Lift.output liftNext
  apply FlatRelation.completion_of_le _ (flatRelation_counts _ _ _ _ _ _) _
  exact (flatRelation_quotientEnd (O := coefficient.opening) (fold := coefficient.fold)
    (Registered.tower s A).β₂ _ _ coefficient.vars _ quotientDigits).trans_le hk

def slots₃ (b : Fin level₃.shape.blocks) :=
  z.answers 1 (some ((Registered.tower s A).block₃ b))

def challenge₃ (b : Fin level₃.shape.blocks) : Rq level₃.shape.innerDegree :=
  (Replay.CodeSlot.kept128 (slots₃ s A z b)).getD 0

def output₃ := traceNext quarter₃ (Registered.tower s A).key₃
  (Registered.tower s A).openKey₃ level₃.fold (packed (E := E) (output₂ s A z))
  (List.ofFn (z.cert.opening.fold 1).row.1.position) (challenge₃ s A z)

theorem live₄ (cell : ℕ) (large : 229376 ≤ cell) :
    packed (E := E) (output₃ s A z) cell = 0 := by
  apply packed_of_le (bound := 453120) _ (by omega)
  intro k hk
  unfold output₃ traceNext
  exact Witness.flat_of_le _ hk

def slots₄ (b : Fin level₄.shape.blocks) :=
  z.answers 2 (some ((Registered.tower s A).block₄ b))

def challenge₄ (b : Fin level₄.shape.blocks) : Rq level₄.shape.innerDegree :=
  (Replay.CodeSlot.kept64 (slots₄ s A z b)).getD 0

def output₄ := traceNext quarter₄ (Registered.tower s A).key₄
  (Registered.tower s A).openKey₄ level₄.fold (packed (E := E) (output₃ s A z))
  (List.ofFn (z.cert.opening.fold 2).row.1.position) (challenge₄ s A z)

theorem live₅ (cell : ℕ) (large : 114688 ≤ cell) :
    packed (E := E) (output₄ s A z) cell = 0 := by
  apply packed_of_le (bound := 227712) _ (by omega)
  intro k hk
  unfold output₄ traceNext
  exact Witness.flat_of_le _ hk

def slots₅ (b : Fin level₅.shape.blocks) :=
  z.answers 3 (some ((Registered.tower s A).block₅ b))

def challenge₅ (b : Fin level₅.shape.blocks) : Rq level₅.shape.innerDegree :=
  (Replay.CodeSlot.kept64 (slots₅ s A z b)).getD 0

def output₅ := traceNext quarter₅ (Registered.tower s A).key₅
  (Registered.tower s A).openKey₅ level₅.fold (packed (E := E) (output₄ s A z))
  (List.ofFn (z.cert.opening.fold 3).row.1.position) (challenge₅ s A z)

theorem live₆ (cell : ℕ) (large : 57344 ≤ cell) :
    packed (E := E) (output₅ s A z) cell = 0 := by
  apply packed_of_le (bound := 109888) _ (by omega)
  intro k hk
  unfold output₅ traceNext
  exact Witness.flat_of_le _ hk

def slots₆ (b : Fin level₆.shape.blocks) :=
  z.answers 4 (some ((Registered.tower s A).block₆ b))

def challenge₆ (b : Fin level₆.shape.blocks) : Rq level₆.shape.innerDegree :=
  (Replay.CodeSlot.kept64 (slots₆ s A z b)).getD 0

def output₆ := traceNext quarter₆ (Registered.tower s A).key₆
  (Registered.tower s A).openKey₆ level₆.fold (packed (E := E) (output₅ s A z))
  (List.ofFn (z.cert.opening.fold 4).row.1.position) (challenge₆ s A z)

theorem live₇ (cell : ℕ) (large : 40960 ≤ cell) :
    packed (E := E) (output₆ s A z) cell = 0 := by
  apply packed_of_le (bound := 77120) _ (by omega)
  intro k hk
  unfold output₆ traceNext
  exact Witness.flat_of_le _ hk

def terminal (V : Targets) : Last.Handoff :=
  ⟨V,z.cert,z.slot,packed (output₅ s A z),
    List.ofFn (z.cert.opening.fold 4).row.1.position,z.answers 4⟩

theorem terminal_table (V : Targets) :
    (Last.handoff s A (terminal s A z V)).table = packed (E := E) (output₆ s A z) := rfl

open NightstreamFPrime.Spec.Compression.Lib (eqAt)

def Accepted {S : Shape} {O : OpeningShape S} {m : ℕ} (quarter : 4*m = S.innerDegree)
    (key : NightstreamFPrime.Spec.Compression.Akita.Key S) (openKey : OpeningKey O)
    (fold : Descriptor) (g : ℕ → E) (block position pack : List E) (θ : E)
    (c : Fin S.blocks → Rq S.innerDegree) (limit : ℕ) : Prop :=
  (honestTrace openKey (subfield quarter).toRingHom
      (fun x : Fin S.blockLength => eqAt position x) fold c
      (commitSource key (traceSource quarter g)).2).TraceSatisfies
      ((honestTraceClaim quarter key openKey g block position pack θ).statement key openKey) c ∧
    vecNormSq (traceResponse c (traceSource quarter g)) ≤ limit

def source₃ := traceSource quarter₃ (packed (E := E) (output₂ s A z))

theorem accepted₃
    (enc : Encodable level₃.fold.responseBase level₃.fold.responseDigits
      (traceResponse (challenge₃ s A z) (source₃ s A z)))
    (short : vecNormSq (traceResponse (challenge₃ s A z) (source₃ s A z)) ≤ norm₃.limit) :
    let row := (z.cert.opening.fold 1).row
    Accepted quarter₃ (Registered.tower s A).key₃ (Registered.tower s A).openKey₃ level₃.fold
      (packed (E := E) (output₂ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₃ s A z) norm₃.limit := by
  dsimp only
  refine ⟨?_,short⟩
  exact honestTraceClaim_satisfies (fold := level₃.fold) quarter₃
    ⟨⟨by decide,by decide,by decide,by decide⟩,by decide,by decide,by decide,
      by unfold PathFits; exact ⟨by decide,by decide⟩⟩ Key20.units.1
    (by constructor <;> decide) (by decide) (by unfold PathFits; exact ⟨by decide,by decide⟩) (by decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (live₃ s A z) _ _ _ _
    enc

theorem honest₃ (kept : Key20.Kept)
    (low : ∀ j, Norm.column (source₃ s A z) j ≤ 396)
    (total : Norm.energy (source₃ s A z) ≤ 178666) :
    let row := (z.cert.opening.fold 1).row
    Accepted quarter₃ (Registered.tower s A).key₃ (Registered.tower s A).openKey₃ level₃.fold
      (packed (E := E) (output₂ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₃ s A z) norm₃.limit := by
  exact accepted₃ s A z (Norm.byColumn₃ kept _ (slots₃ s A z) low)
    (Norm.trace₃ kept _ (slots₃ s A z) total)

def source₄ := traceSource quarter₄ (packed (E := E) (output₃ s A z))

theorem accepted₄
    (enc : Encodable level₄.fold.responseBase level₄.fold.responseDigits
      (traceResponse (challenge₄ s A z) (source₄ s A z)))
    (short : vecNormSq (traceResponse (challenge₄ s A z) (source₄ s A z)) ≤ norm₄.limit) :
    let row := (z.cert.opening.fold 2).row
    Accepted quarter₄ (Registered.tower s A).key₄ (Registered.tower s A).openKey₄ level₄.fold
      (packed (E := E) (output₃ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₄ s A z) norm₄.limit := by
  dsimp only
  refine ⟨?_,short⟩
  exact honestTraceClaim_satisfies (fold := level₄.fold) quarter₄
    ⟨⟨by decide,by decide,by decide,by decide⟩,by decide,by decide,by decide,
      by unfold PathFits; exact ⟨by decide,by decide⟩⟩ Key20.units.2
    (by constructor <;> decide) (by decide) (by unfold PathFits; exact ⟨by decide,by decide⟩) (by decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (live₄ s A z) _ _ _ _
    enc

theorem honest₄ (kept : Key20.Kept)
    (low : ∀ j, Norm.column (source₄ s A z) j ≤ 239440)
    (total : Norm.energy (source₄ s A z) ≤ 663689) :
    let row := (z.cert.opening.fold 2).row
    Accepted quarter₄ (Registered.tower s A).key₄ (Registered.tower s A).openKey₄ level₄.fold
      (packed (E := E) (output₃ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₄ s A z) norm₄.limit := by
  exact accepted₄ s A z (Norm.byColumn₄ kept _ (slots₄ s A z) low)
    (Norm.trace₄ kept _ (slots₄ s A z) total)

def source₅ := traceSource quarter₅ (packed (E := E) (output₄ s A z))

theorem accepted₅
    (enc : Encodable level₅.fold.responseBase level₅.fold.responseDigits
      (traceResponse (challenge₅ s A z) (source₅ s A z)))
    (short : vecNormSq (traceResponse (challenge₅ s A z) (source₅ s A z)) ≤ norm₅.limit) :
    let row := (z.cert.opening.fold 3).row
    Accepted quarter₅ (Registered.tower s A).key₅ (Registered.tower s A).openKey₅ level₅.fold
      (packed (E := E) (output₄ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₅ s A z) norm₅.limit := by
  dsimp only
  refine ⟨?_,short⟩
  exact honestTraceClaim_satisfies (fold := level₅.fold) quarter₅
    Key20.bounded.2.2.1 Key20.units.2
    (by constructor <;> decide) (by decide) (by trivial) (by decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (live₅ s A z) _ _ _ _
    enc

theorem honest₅ (kept : Key20.Kept)
    (low : ∀ j, Norm.column (source₅ s A z) j ≤ 7741)
    (total : Norm.energy (source₅ s A z) ≤ 704649) :
    let row := (z.cert.opening.fold 3).row
    Accepted quarter₅ (Registered.tower s A).key₅ (Registered.tower s A).openKey₅ level₅.fold
      (packed (E := E) (output₄ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₅ s A z) norm₅.limit := by
  exact accepted₅ s A z (Norm.byColumn₅ kept _ (slots₅ s A z) low)
    (Norm.trace₅ kept _ (slots₅ s A z) total)

def source₆ := traceSource quarter₆ (packed (E := E) (output₅ s A z))

theorem accepted₆
    (enc : Encodable level₆.fold.responseBase level₆.fold.responseDigits
      (traceResponse (challenge₆ s A z) (source₆ s A z)))
    (short : vecNormSq (traceResponse (challenge₆ s A z) (source₆ s A z)) ≤ norm₆.limit) :
    let row := (z.cert.opening.fold 4).row
    Accepted quarter₆ (Registered.tower s A).key₆ (Registered.tower s A).openKey₆ level₆.fold
      (packed (E := E) (output₅ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₆ s A z) norm₆.limit := by
  dsimp only
  refine ⟨?_,short⟩
  exact honestTraceClaim_satisfies (fold := level₆.fold) quarter₆
    Key20.bounded.2.2.2.1 Key20.units.2
    (by constructor <;> decide) (by decide) (by trivial) (by decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (live₆ s A z) _ _ _ _
    enc

theorem honest₆ (kept : Key20.Kept)
    (low : ∀ j, Norm.column (source₆ s A z) j ≤ 7741)
    (total : Norm.energy (source₆ s A z) ≤ 1345050) :
    let row := (z.cert.opening.fold 4).row
    Accepted quarter₆ (Registered.tower s A).key₆ (Registered.tower s A).openKey₆ level₆.fold
      (packed (E := E) (output₅ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₆ s A z) norm₆.limit := by
  exact accepted₆ s A z (Norm.byColumn₆ kept _ (slots₆ s A z) low)
    (Norm.trace₆ kept _ (slots₆ s A z) total)

def emit {l : Key20.Level} {m : ℕ} (quarter : 4 * m = l.shape.innerDegree)
    (key : NightstreamFPrime.Spec.Compression.Akita.Key l.shape) (op : OpeningKey l.opening)
    (g : ℕ → E) (r : Readers.Tensor E l.shape × E) : Readers.Fold E l true :=
  let claim := honestTraceClaim quarter key op g (List.ofFn r.1.block) (List.ofFn r.1.position)
    (List.ofFn r.1.pack) r.2
  ⟨claim.payload,claim.openPayload,({r.1 with value := claim.value},r.2)⟩

def claim₂ :=
  let u := supply .v29w29 s
  sourceClaim (O := coefficient.opening) (Registered.tower s A).β₂ (Lift.key u) (Lift.openKey u) (Lift.source z.table)
    (Row.segment (z.cert.opening.fold 0).row coefficient.opening)

def write (i : Fin 5) : Readers.Fold E (Readers.level row i)
    (decide (Readers.traceFrom row ≤ i.val + 2)) := by
  match i with
  | ⟨0,_⟩ =>
    let claim := claim₂ s A z
    let r : Readers.Packed E level₂.opening := (z.cert.opening.fold 0).row
    exact ⟨claim.payload,claim.openPayload,{r with value := claim.value}⟩
  | ⟨1,_⟩ =>
    exact emit (l := level₃) quarter₃ (Registered.tower s A).key₃ (Registered.tower s A).openKey₃
      (packed (output₂ s A z)) (z.cert.opening.fold 1).row
  | ⟨2,_⟩ =>
    exact emit (l := level₄) quarter₄ (Registered.tower s A).key₄ (Registered.tower s A).openKey₄
      (packed (output₃ s A z)) (z.cert.opening.fold 2).row
  | ⟨3,_⟩ =>
    exact emit (l := level₅) quarter₅ (Registered.tower s A).key₅ (Registered.tower s A).openKey₅
      (packed (output₄ s A z)) (z.cert.opening.fold 3).row
  | ⟨4,_⟩ =>
    exact emit (l := level₆) quarter₆ (Registered.tower s A).key₆ (Registered.tower s A).openKey₆
      (packed (output₅ s A z)) (z.cert.opening.fold 4).row

def certificate : Certificate :=
  {z.cert with opening := {z.cert.opening with fold := write s A z}}

def send (V : Targets) : Last.Handoff :=
  {terminal s A z V with cert := certificate s A z}

theorem sent_table (V : Targets) :
    (Last.handoff s A (send s A z V)).table = packed (E := E) (output₆ s A z) := rfl

theorem read_emit {l : Key20.Level} (q : 4 * (l.shape.innerDegree / 4) = l.shape.innerDegree)
    (key : NightstreamFPrime.Spec.Compression.Akita.Key l.shape) (op : OpeningKey l.opening)
    (g : ℕ → E) (r : Readers.Tensor E l.shape × E) :
    Readers.Fold.claim q (emit (l := l) q key op g r) =
      honestTraceClaim q key op g (List.ofFn r.1.block) (List.ofFn r.1.position)
        (List.ofFn r.1.pack) r.2 := rfl

theorem written (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) (i : Fin 5)
    (k : ℕ) (le : k ≤ 627) (hc : Wire.commitAt i ≤ 108+k) (ho : Wire.openAt i ≤ 108+k) :
    (p.wire k).opening.fold i = write s A z i := by
  rw [a.released k le]
  simp only [Wire.visible,hc,ho,ite_true,sent]

theorem read₃ (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) :
    let r := (z.cert.opening.fold 1).row
    (Packet.tier₃ s A).claim (p.wire 272) =
      honestTraceClaim quarter₃ (Registered.tower s A).key₃ (Registered.tower s A).openKey₃
        (packed (output₂ s A z)) (List.ofFn r.1.block) (List.ofFn r.1.position)
        (List.ofFn r.1.pack) r.2 := by
  dsimp only
  change Readers.Fold.claim (Readers.quarters .v29w29 1) ((p.wire 272).opening.fold 1) = _
  rw [written s A z p m a sent 1 _ (by decide) (by decide) (by decide)]
  exact read_emit (l := level₃) quarter₃ (Registered.tower s A).key₃
    (Registered.tower s A).openKey₃ (packed (output₂ s A z)) (z.cert.opening.fold 1).row

theorem read₄ (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) :
    let r := (z.cert.opening.fold 2).row
    (Packet.tier₄ s A).claim (p.wire 357) =
      honestTraceClaim quarter₄ (Registered.tower s A).key₄ (Registered.tower s A).openKey₄
        (packed (output₃ s A z)) (List.ofFn r.1.block) (List.ofFn r.1.position)
        (List.ofFn r.1.pack) r.2 := by
  dsimp only
  change Readers.Fold.claim (Readers.quarters .v29w29 2) ((p.wire 357).opening.fold 2) = _
  rw [written s A z p m a sent 2 _ (by decide) (by decide) (by decide)]
  exact read_emit (l := level₄) quarter₄ (Registered.tower s A).key₄
    (Registered.tower s A).openKey₄ (packed (output₃ s A z)) (z.cert.opening.fold 2).row

theorem read₅ (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) :
    let r := (z.cert.opening.fold 3).row
    (Packet.tier₅ s A).claim (p.wire 438) =
      honestTraceClaim quarter₅ (Registered.tower s A).key₅ (Registered.tower s A).openKey₅
        (packed (output₄ s A z)) (List.ofFn r.1.block) (List.ofFn r.1.position)
        (List.ofFn r.1.pack) r.2 := by
  dsimp only
  change Readers.Fold.claim (Readers.quarters .v29w29 3) ((p.wire 438).opening.fold 3) = _
  rw [written s A z p m a sent 3 _ (by decide) (by decide) (by decide)]
  exact read_emit (l := level₅) quarter₅ (Registered.tower s A).key₅
    (Registered.tower s A).openKey₅ (packed (output₄ s A z)) (z.cert.opening.fold 3).row

theorem read₆ (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) :
    let r := (z.cert.opening.fold 4).row
    (Packet.tier₆ s A).claim (p.wire 532) =
      honestTraceClaim quarter₆ (Registered.tower s A).key₆ (Registered.tower s A).openKey₆
        (packed (output₅ s A z)) (List.ofFn r.1.block) (List.ofFn r.1.position)
        (List.ofFn r.1.pack) r.2 := by
  dsimp only
  change Readers.Fold.claim (Readers.quarters .v29w29 4) ((p.wire 532).opening.fold 4) = _
  rw [written s A z p m a sent 4 _ (by decide) (by decide) (by decide)]
  exact read_emit (l := level₆) quarter₆ (Registered.tower s A).key₆
    (Registered.tower s A).openKey₆ (packed (output₅ s A z)) (z.cert.opening.fold 4).row

private def parse₂ (f : Readers.Fold E level₂ false) : Claim coefficient.opening E :=
  let r : Readers.Packed E coefficient.opening := f.row
  ⟨f.payload,f.opening,r.segment coefficient.opening,r.value⟩

private theorem lift_read (r : Readers.Packed E level₂.opening) (c : Claim coefficient.opening E)
    (point : Row.segment r coefficient.opening = c.point) :
    parse₂ ⟨c.payload,c.openPayload,{r with value := c.value}⟩ = c := by
  cases c with
  | mk p o t v =>
    change Row.segment r coefficient.opening = t at point
    subst t
    rfl

theorem read₂ (p : Path E (Word Body) maxStages) (m : Data)
    (a : Carry.Frames p m) (sent : m.fold = write s A z) :
    (Packet.second s A).claim (p.wire 200) = claim₂ s A z := by
  change parse₂ ((p.wire 200).opening.fold 0) = _
  rw [written s A z p m a sent 0 _ (by decide) (by decide) (by decide)]
  exact lift_read (z.cert.opening.fold 0).row (claim₂ s A z) rfl

theorem sent (V : Targets) (n : Fin 4096) (h : Oracle Body) :
    let x := Last.handoff s A (send s A z V)
    (Last.result s x.targets x.cert x.table x.slot n h).opening.fold = write s A z := rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.Branch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.output₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.live₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.slots₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.challenge₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.output₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.live₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.slots₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.challenge₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.output₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.live₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.slots₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.challenge₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.output₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.live₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.slots₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.challenge₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.output₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.live₇
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.terminal_table
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.Accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.source₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.honest₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.source₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.honest₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.source₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.honest₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.source₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.honest₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.emit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.claim₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.write
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.certificate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.send
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.sent_table
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read_emit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.written
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.read₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.sent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.accepted₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.accepted₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.accepted₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Layers.accepted₆
