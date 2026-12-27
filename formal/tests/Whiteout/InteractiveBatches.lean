import tests.Whiteout.InteractiveRounds

/-! # Challenge error bounds for interactive batches -/

namespace Whiteout.Interactive

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "E" => Fq2 ProtogaLattice.Params.v1Modulus 2

noncomputable section

variable {n m : ℕ}

private theorem coefficient_bound (c : Fin m → E) :
    density (zeros (coeffPoly c)) ≤ error (m - 1) := by
  cases m with
  | zero => exact density_zeros_le (coeffPoly_natDegree_le c)
  | succ m => exact density_zeros_le (coeffPoly_natDegree c)

structure FreshTrace (n : ℕ) where
  draw : Draw E n
  tails : Fin n → Tail E

def startBad (n : ℕ) (H F : Fin m → ℕ → E) :=
  paired (batchAlphaBad n m H F) fun a =>
    paired (batchGammaBad H F a) (batchBetaBad H F a)

theorem start_density (n : ℕ) (H F : Fin m → ℕ → E) :
    density (startBad n H F) ≤ error (n + (1 + (m - 1))) := by
  classical
  refine paired_density ?_ fun a => paired_density ?_ fun _ => coefficient_bound _
  · rw [batchAlphaBad]
    split_ifs with hH hF
    · exact density_mle_zero_le n _ (Classical.choose_spec hH)
    · exact density_mle_zero_le n _ (Classical.choose_spec hF)
    · rw [density_empty]
      exact error_nonneg n
  · rw [batchGammaBad]
    split_ifs
    · rw [error, Nat.cast_one]
      exact density_linePoly_le _ _
    · rw [density_empty]
      exact error_nonneg 1

def freshGame (H F : Fin m → ℕ → E) (round : (Fin n → E) → E → E → List E → E[X]) :
    Game (FreshTrace n) :=
  .draw _ (startBad n H F) fun s =>
    Game.bind (play (M := Tail E) (round s.1 s.2.1 s.2.2) n
      (fun i t r => fresh (s.1 i) r t) [] 0) fun trace =>
        .pure ⟨⟨s.1, s.2.1, s.2.2, trace.point⟩, trace.messages⟩

theorem fresh_budget {H F : Fin m → ℕ → E}
    {truth : (Fin n → E) → E → E → List E → E}
    {round : (Fin n → E) → E → E → List E → E[X]}
    (ht : BatchedFreshTruth n 8 m H F truth round) (size : n + (1 + (m - 1)) ≤ 23) :
    Budget (freshGame H F round) (n + (1 + (m - 1)) + n * 8) := by
  refine Budget.draw (start_density n H F) size fun s => ?_
  rw [← Nat.add_zero (n * 8)]
  refine Budget.bind (play_budget (d := 8) (by decide) _ _ _ _ _ ?_ ?_) fun _ => Budget.pure _
  · exact fun _ _ => fresh_valid _ _ _
  · simpa only [List.length_nil, Nat.zero_add] using (ht.roundTruth s.1 s.2.1 s.2.2).degree

theorem fresh_avoids (H F : Fin m → ℕ → E) (round : (Fin n → E) → E → E → List E → E[X]) :
    (freshGame H F round).Avoids fun t => FreshGood H F round t.draw t.tails := by
  intro s outside
  obtain ⟨alpha, rest⟩ := outside_pair outside
  obtain ⟨gamma, beta⟩ := outside_pair rest
  rw [avoids_bind]
  refine (play_avoids _ _ _ _ _ (fun _ _ _ => rfl) (fun _ _ _ => rfl)).mono ?_
  intro t steps
  exact ⟨alpha, gamma, beta, steps⟩

structure MainTrace (n : ℕ) where
  omega : E
  mu : E
  transcript : Trace (Pair E) n

abbrev Weights := Fin 3 → Fin 5 → ℕ → E

def namedBad (n : ℕ) (W : ℕ → E) (G : Weights) (v : Fin 3 → Named E) :=
  paired (omegaBad n 3 5 W G v) (muBad n 3 5 W G v)

theorem named_density (n : ℕ) (W : ℕ → E) (G : Weights) (v : Fin 3 → Named E) :
    density (namedBad n W G v) ≤ error 6 := by
  classical
  refine paired_density (m := 4) (n := 2) ?_ (fun _ => coefficient_bound _)
  rw [omegaBad]
  split_ifs
  · exact coefficient_bound _
  · rw [density_empty]
    exact error_nonneg _

def quadratic (n : ℕ) : Messages (Pair E) n := fun _ t r => main r t

private theorem quadratic_early (i : Fin n) (t : Pair E) (r : E) :
    (quadratic n i t r).message = (quadratic n i t 0).message := rfl

private theorem quadratic_draw (i : Fin n) (t : Pair E) (r : E) :
    (quadratic n i t r).challenge = r := rfl

def mainStage (n : ℕ) (first : Finset E) (second : E → Finset E)
    (truth : E → E → List E → E[X]) (init : E → E → E) : Game (MainTrace n) :=
  .draw _ (paired first second) fun s =>
    Game.bind (play (M := Pair E) (truth s.1 s.2) n
      (quadratic n) [] (init s.1 s.2)) fun trace =>
        .pure ⟨s.1, s.2, trace⟩

def mainTruth (n : ℕ) (W : ℕ → E) (G : Weights) (w m : E) :=
  combRound n (Fin.cases W (fun _ : Fin 1 => combinedG G w m)) productComb

def mainGame (n : ℕ) (W : ℕ → E) (G : Weights) (v : Fin 3 → Named E) : Game (MainTrace n) :=
  mainStage n (omegaBad n 3 5 W G v) (muBad n 3 5 W G v) (mainTruth n W G) (combinedClaim v)

theorem main_budget (W : ℕ → E) (G : Weights) (v : Fin 3 → Named E) :
    Budget (mainGame 22 W G v) 50 := by
  refine Budget.draw (n := 44) (named_density 22 W G v) (by decide) fun s => ?_
  refine Budget.bind (m := 44) (n := 0) (play_budget (d := 2) (by decide)
    _ _ _ _ _ (fun _ _ => main_valid _ _) ?_) fun _ => Budget.pure _
  exact (combRound_truth 22 2 _ productComb productComb_degree).degree

structure GoodMain (n : ℕ) (first : Finset E) (second : E → Finset E)
    (truth : E → E → List E → E[X]) (init : E → E → E) (t : MainTrace n) : Prop where
  omega : t.omega ∉ first
  mu : t.mu ∉ second t.omega
  rounds : Outside (truth t.omega t.mu)
    (List.ofFn fun i => quadratic n i (t.transcript.messages i) (t.transcript.point i))
    [] (init t.omega t.mu)

structure Safe {α : Type} (g : Game α) (P : α → Prop) : Prop where
  avoids : g.Avoids P

theorem Safe.draw {α C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} {P : α → Prop} (h : ∀ c, c ∉ bad → Safe (next c) P) :
    Safe (.draw C bad next) P := ⟨fun c hc => (h c hc).avoids⟩

theorem Safe.recv {α M : Type} [Nonempty M] {next : M → Game α} {P : α → Prop}
    (h : ∀ x, Safe (next x) P) : Safe (.recv M next) P := ⟨fun x => (h x).avoids⟩

theorem Safe.bind {α β : Type} {g : Game α} {k : α → Game β} {P : α → Prop} {Q : β → Prop}
    (h : Safe g P) (f : ∀ a, P a → Safe (k a) Q) :
    Safe (Game.bind g k) Q := ⟨(avoids_bind g k Q).mpr (h.avoids.mono fun a ha => (f a ha).avoids)⟩

theorem Safe.pure {α : Type} {a : α} {P : α → Prop} (h : P a) : Safe (.pure a) P := ⟨h⟩

private theorem main_step (n : ℕ) (first : Finset E) (second : E → Finset E)
    (truth : E → E → List E → E[X]) (init : E → E → E) (s : E × E)
    (outside : s ∉ paired first second) (t : Trace (Pair E) n)
    (steps : Outside (truth s.1 s.2)
      (List.ofFn fun i => quadratic n i (t.messages i) (t.point i)) [] (init s.1 s.2)) :
    GoodMain n first second truth init ⟨s.1, s.2, t⟩ :=
  ⟨(outside_pair outside).1, (outside_pair outside).2, steps⟩

private theorem play_safe {M : Type} [Nonempty M] (truth : List E → E[X]) (n : ℕ)
    (make : Messages M n) (pt : List E) (c : E)
    (early : ∀ i x r, (make i x r).message = (make i x 0).message)
    (draw : ∀ i x r, (make i x r).challenge = r) :
    Safe (play truth n make pt c) (fun t =>
      Outside truth (List.ofFn fun i => make i (t.messages i) (t.point i)) pt c) :=
  ⟨play_avoids truth n make pt c early draw⟩

theorem main_avoids (n : ℕ) (first : Finset E) (second : E → Finset E)
    (truth : E → E → List E → E[X]) (init : E → E → E) :
    Safe (mainStage n first second truth init) (GoodMain n first second truth init) :=
  Safe.draw fun s outside =>
    Safe.bind (play_safe (M := Pair E) (truth s.1 s.2) n (quadratic n) []
      (init s.1 s.2) quadratic_early quadratic_draw) fun t steps =>
      Safe.pure (main_step n first second truth init s outside t steps)

end
end Whiteout.Interactive
