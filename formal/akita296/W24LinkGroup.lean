import W24LinkTrace

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section


open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Compression.Game

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {read : Reader Wire} {d : Wire → Data E}
  {payload : Wire → (g : Fin 1) → (root.shape g).Payload}
  {x : Wire} {w : Table} {r : Reply (Replay.CodeSlot E)}



def openRoot (s : Supply) (w : Table) (z : Row E 3 7 7 7) :=
  (Batch.honestClaim (B := root) (fun _ => Replay.basis20 E) (keys s)
    (Batch.OpenKey.ofSetup s root) (fun _ => w)
    (fun g => z.segment (root.opening g)) (fun _ => 1)).openPayload

omit [Fintype E] [DecidableEq E] in
theorem rootReady
    (committed : payload x = fun g => (commit (keys s g) w).1)
    (opened : (d x).opening₀ = openRoot s w (d x).row₀)
    (valued : (d x).row₀.value = mle (d x).row₀.coords (lifted E w))
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    claim₀ d payload x = Batch.honestClaim (B := root) (fun _ => Replay.basis20 E)
      (keys s) (Batch.OpenKey.ofSetup s root) (fun _ => w)
      (fun g => (d x).row₀.segment (root.opening g)) (fun _ => 1) := by
  dsimp only [claim₀, Batch.honestClaim]
  rw [committed, opened, valued, Fin.sum_univ_one, one_mul]
  congr 1
  exact (honestClaim_value (O := root.opening 0) (β := Replay.basis20 E)
    (key := keys s 0) (openKey := (Batch.OpenKey.ofSetup s root).group 0)
    (rootHonest 0) w
    (List.ofFn (d x).row₀.block) (List.ofFn (d x).row₀.position) (List.ofFn (d x).row₀.pack) (List.ofFn (d x).row₀.tail)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide) live).symm

def offPoint (a : Row E 2 7 6 5) (b : Row E 2 7 9 6) (g : Fin 2) : Point (offload.opening g) E :=
  if g = 0 then a.segment (offload.opening g) else b.segment (offload.opening g)

def groupClaim (s : Supply) (w : Table) (a : Row E 2 7 6 5) (b : Row E 2 7 9 6)
    (weight : Fin 2 → E) :=
  Batch.stateClaim (B := offload) (fun _ => Replay.basis20 E) (Batch.OpenKey.ofSetup s offload)
    (states s w) (offPoint a b) weight

def Received₁ (s : Supply) (w : Table) (z : Data E) : Prop :=
  claim₁ s id z = groupClaim s w z.prefixRow z.witnessRow z.weight

omit [Fintype E] [DecidableEq E] in
theorem groupReady (s : Supply) (w : Table) (z : Data E) (a : Row E 2 7 6 5) (b : Row E 2 7 9 6)
    (live : ∀ i, root.quotientRoom 22 ≤ i → w i = 0)
    (va : a.value = mle a.coords (lifted E (flat s))) (vb : b.value = mle b.coords (lifted E w))
    (weight : Fin 2 → E) :
    Received₁ s w {z with
      prefixRow := a, witnessRow := b, weight := weight,
      commit₁ := (states s w 1).1, opening₁ := (groupClaim s w a b 0).openPayload} := by
  have pa : scalar (O := offload.opening 0) (Replay.basis20 E) (a.segment (offload.opening 0))
      (fun i t => contract (Replay.basis20 E) (a.segment (offload.opening 0)) t
        (gadget (offload.shape 0).sourceBase ((reg s).2.source i))) = a.value := by
    unfold Row.segment
    rw [scalar_contract_eq_mle (O := offload.opening 0) (source := (reg s).2.source) (Replay.basis20 E)
      (List.ofFn a.block) (List.ofFn a.position) (List.ofFn a.pack) (List.ofFn a.tail)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide), va, (pinned s).opens.decodes]
    rfl
  have pb := sourceClaim_value (O := offload.opening 1) (β := Replay.basis20 E)
    (key := keys₁ s 1) (openKey := (Batch.OpenKey.ofSetup s offload).group 1) bounded₁ w
    (List.ofFn b.block) (List.ofFn b.position) (List.ofFn b.pack) (List.ofFn b.tail)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    (fun i h => live i (le_trans (by decide) h))
  dsimp only [Received₁, groupClaim, claim₁, Batch.stateClaim, id_eq]
  congr 1
  · funext g
    fin_cases g <;> rfl
  · rw [Fin.sum_univ_two, Fin.sum_univ_two]
    exact congrArg₂ (· + ·) (congrArg (weight 0 * ·) pa.symm)
      (congrArg (weight 1 * ·) (vb.trans pb.symm))

def Weight (d : Wire → Data E) (p : Path E Wire) :=
  ∃ reply, p.reply 149 = some reply ∧
    reply none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 2) ∧
    d (p.wire 150) = {d (p.wire 149) with
      weight := sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (view reply)}

def answers (z : Data E) := (z.witnessRow.result, z.prefixRow.result)

theorem passTo₁ (carries : CanSend read d) (use : Usable r)
    (low : read.nonce x < responseTries)
    (dec : Ready (tier₀ s read d payload) r (draw (tier₀ s read d payload) r))
    (live : ∀ i, root.quotientRoom 22 ≤ i → w i = 0)
    (wins : WinsAt (Send E) 4
      ((tier₀ s read d payload).check x (draw (tier₀ s read d payload) r) w)
      (tier₀ s read d payload).costs.length 0 fun o _ _ =>
        ∃ r2 ρ : List E, r2.length = 24 ∧ ρ.length = 20 ∧
          o = some ((r2, mle r2 (lifted E w)), (ρ, mle ρ (lifted E (flat s))))) :
    ∃ y, read.nonce y < responseTries ∧ Received₁ s w (d y) ∧ Pass 75 150 x y
      (fun p => Handoff (tier₀ s read d payload) d Data.commit₁ answers p ∧ Weight d p) := by
  let weights := sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (view r)
  have mid := handoff (tier₀ s read d payload) d Data.commit₁ answers
    (playable₀ s read d payload) carries low dec wins {d x with commit₁ := (states s w 1).1}
    (fun z => Received₁ s w {z with weight := weights})
  obtain ⟨y, _, received, pass⟩ := mid fun out goal => by
    obtain ⟨r2, ρ, len, len', rfl⟩ := goal
    obtain ⟨a, eq, va⟩ := rowExists (a := 2) (b := 7) (c := 6) (k := 5) len'
      (mle ρ (lifted E (flat s)))
    obtain ⟨b, eq', vb⟩ := rowExists (a := 2) (b := 7) (c := 9) (k := 6) len
      (mle r2 (lifted E w))
    refine ⟨{d x with
      prefixRow := a, witnessRow := b, commit₁ := (states s w 1).1
      opening₁ := (groupClaim s w a b 0).openPayload}, ?_, rfl,
      groupReady s w (d x) a b live (by rw [eq, va]) (by rw [eq', vb]) weights⟩
    change some ((b.coords, b.value), (a.coords, a.value)) = _
    rw [eq, eq', va, vb]
  obtain ⟨z, hz, low'⟩ := carries.one {d y with weight := weights}
  refine ⟨z, low', hz.symm ▸ received, pass.join ((Pass.single 149 y z r).map ?_)⟩
  intro p first last answered
  change p.wire 150 = z at last
  exact ⟨r, answered, workZeros_anti _ (Root.rootBits_le _) use.work, by rw [first, last, hz]⟩

end
end ProtogaLattice.Akita.Fresh24.W24Link
