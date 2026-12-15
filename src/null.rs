//! The signal test on random signals, which shows what chance alone produces.
//!
//! A random signal gives each name a uniform score. On each later session a name keeps its
//! score with a fixed probability, the *persistence*, and draws a new one otherwise. The
//! scores hold no information about returns, so every t-statistic they earn is luck.
//!
//! A slow signal repeats its luck for many sessions, which widens its t-statistic. Random
//! signals therefore need the persistence of the signal they are compared with.

use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::{Table, ranks::average_ranks, stats::newey_west_t};

/// Random scores that persist from session to session.
struct Noise {
    rng: Xoshiro256PlusPlus,
    persistence: f64,
    scores: Vec<f64>,
    /// Whether each name drew a new score on the current session.
    redrawn: Vec<bool>,
}

impl Noise {
    /// Draws the scores of the first session.
    fn new(mut rng: Xoshiro256PlusPlus, names: usize, persistence: f64) -> Self {
        Self {
            scores: (0..names).map(|_| uniform(&mut rng)).collect(),
            redrawn: vec![true; names],
            rng,
            persistence,
        }
    }

    /// Moves to the next session.
    fn advance(&mut self) {
        for (score, redrawn) in self.scores.iter_mut().zip(&mut self.redrawn) {
            *redrawn = uniform(&mut self.rng) >= self.persistence;
            if *redrawn {
                *score = uniform(&mut self.rng);
            }
        }
    }
}

/// Returns a random number in [0, 1) with 53 random bits.
fn uniform(rng: &mut Xoshiro256PlusPlus) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Returns one generator for each draw of a seed. Their sequences do not overlap.
fn generators(seed: u64) -> impl Iterator<Item = Xoshiro256PlusPlus> {
    std::iter::successors(Some(Xoshiro256PlusPlus::seed_from_u64(seed)), |rng| {
        let mut next = rng.clone();
        next.jump();
        Some(next)
    })
}

/// The names of one session sorted by score.
///
/// Names that keep their scores also keep their order, so a session sorts only the new
/// scores and merges them in. For a slow signal this is far cheaper than a full sort.
struct Order {
    sorted: Vec<(f64, u32)>,
    fresh: Vec<(f64, u32)>,
    merged: Vec<(f64, u32)>,
}

impl Order {
    /// Creates an empty order; the first update fills it.
    fn new(names: usize) -> Self {
        Self {
            sorted: Vec::with_capacity(names),
            fresh: Vec::with_capacity(names),
            merged: Vec::with_capacity(names),
        }
    }

    /// Sorts the current session of `noise`, given the order of the session before.
    fn update(&mut self, noise: &Noise) {
        let redrawn = |name: u32| noise.redrawn[name as usize];
        self.fresh.clear();
        self.fresh.extend(
            (0..noise.scores.len() as u32)
                .filter(|&name| redrawn(name))
                .map(|name| (noise.scores[name as usize], name)),
        );
        self.fresh.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        self.merged.clear();
        let mut fresh = self.fresh.iter().copied().peekable();
        for &kept in self.sorted.iter().filter(|cell| !redrawn(cell.1)) {
            while let Some(new) = fresh.next_if(|new| new.0 < kept.0) {
                self.merged.push(new);
            }
            self.merged.push(kept);
        }
        self.merged.extend(fresh);
        std::mem::swap(&mut self.sorted, &mut self.merged);
    }
}

/// Forward ranks of every session, prepared once for all draws.
///
/// Random scores exist for every name, so each draw correlates with the same forward ranks
/// over the same names. Only the order of the names differs.
struct Targets {
    names: usize,
    /// Forward ranks minus their session mean, sessions by names; NaN for unused names.
    centred: Vec<f64>,
    /// For each session, the product of both ranks' standard deviations times the number of
    /// names; NaN for a session without an IC.
    scale: Vec<f64>,
}

impl Targets {
    fn new(forward: Table<f64>, usable: Table<bool>, min_names: usize) -> Self {
        let [sessions, names] = forward.shape();
        let mut centred = vec![f64::NAN; sessions * names];
        let scale = centred
            .par_chunks_exact_mut(names)
            .enumerate()
            .map_init(Vec::new, |cells, (session, row)| {
                cells.clear();
                cells.extend((0..names).filter_map(|name| {
                    let value = forward.at(session, name);
                    (usable.at(session, name) && !value.is_nan()).then_some((value, name as u32))
                }));
                let n = cells.len() as f64;
                if cells.len() < min_names {
                    return f64::NAN;
                }
                let mut squares = 0.0;
                average_ranks(cells, |name, rank| {
                    let distance = rank - (n + 1.0) / 2.0;
                    squares += distance * distance;
                    row[name as usize] = distance;
                });
                // Scores are distinct, so the squares of their ranks have a closed form.
                let scale = (squares * n * (n * n - 1.0) / 12.0).sqrt();
                // A session whose returns are all tied has no IC either.
                if scale > 0.0 { scale } else { f64::NAN }
            })
            .collect();
        Self {
            names,
            centred,
            scale,
        }
    }

    /// Returns the IC of one session, given all names in the order of their scores.
    fn ic(&self, session: usize, order: &[(f64, u32)]) -> f64 {
        let row = &self.centred[session * self.names..][..self.names];
        let (mut sum, mut rank) = (0.0, 0.0);
        for &(_, name) in order {
            let target = row[name as usize];
            if !target.is_nan() {
                rank += 1.0;
                // The targets sum to zero, so the score ranks need no centring.
                sum += rank * target;
            }
        }
        sum / self.scale[session]
    }
}

/// Returns the t-statistics of `draws` random signals.
///
/// Each draw is tested as a real signal is: its daily rank ICs against `forward` over the
/// names where `usable` holds, then the Newey–West t-statistic of their mean with `lags`.
/// `persistence` is the probability that a name keeps its score from one session to the next.
/// Draw `k` scores the names as [`persistent_noise`] does for the same seed and draw.
///
/// # Panics
///
/// Panics if the tables differ in shape.
pub fn null_t_stats(
    forward: Table<f64>,
    usable: Table<bool>,
    persistence: f64,
    min_names: usize,
    lags: usize,
    draws: usize,
    seed: u64,
) -> Vec<f64> {
    assert_eq!(forward.shape(), usable.shape(), "tables differ in shape");
    let [sessions, names] = forward.shape();
    if names == 0 {
        return vec![f64::NAN; draws];
    }
    let targets = Targets::new(forward, usable, min_names);
    let generators: Vec<_> = generators(seed).take(draws).collect();
    generators
        .into_par_iter()
        .map(|rng| {
            let mut noise = Noise::new(rng, names, persistence);
            let mut order = Order::new(names);
            let mut ics = Vec::with_capacity(sessions);
            for session in 0..sessions {
                if session > 0 {
                    noise.advance();
                }
                order.update(&noise);
                if !targets.scale[session].is_nan() {
                    ics.push(targets.ic(session, &order.sorted));
                }
            }
            newey_west_t(&ics, lags)
        })
        .collect()
}

/// Returns the scores of one random signal, row-major.
///
/// `draw` selects one of the non-overlapping random sequences of `seed`.
///
/// # Examples
///
/// ```
/// use dartboard::null::persistent_noise;
///
/// // With a persistence of 1, no name ever changes its score.
/// let scores = persistent_noise(3, 2, 1.0, 7, 0);
/// assert_eq!(scores[..2], scores[4..]);
/// ```
pub fn persistent_noise(
    sessions: usize,
    names: usize,
    persistence: f64,
    seed: u64,
    draw: usize,
) -> Vec<f64> {
    let rng = generators(seed)
        .nth(draw)
        .expect("the generators never end");
    let mut noise = Noise::new(rng, names, persistence);
    let mut scores = Vec::with_capacity(sessions * names);
    for session in 0..sessions {
        if session > 0 {
            noise.advance();
        }
        scores.extend_from_slice(&noise.scores);
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranks::rank_ic;

    /// Forward returns with ties and missing cells, and a universe that changes.
    fn panel(sessions: usize, names: usize) -> (Vec<f64>, Vec<bool>) {
        let noise = persistent_noise(sessions, names, 0.0, 99, 0);
        let forward = noise
            .iter()
            .map(|&x| {
                if x < 0.1 {
                    f64::NAN
                } else {
                    (x * 50.0).round()
                }
            })
            .collect();
        let usable = persistent_noise(sessions, names, 0.9, 98, 0)
            .iter()
            .map(|&x| x < 0.8)
            .collect();
        (forward, usable)
    }

    #[test]
    fn a_draw_is_tested_as_a_real_signal_with_the_same_scores() {
        let shape = [60, 40];
        let (forward, usable) = panel(60, 40);
        let forward = Table::row_major(&forward, shape);
        let usable = Table::row_major(&usable, shape);
        for persistence in [0.0, 0.5, 0.97] {
            let found = null_t_stats(forward, usable, persistence, 25, 4, 3, 5);
            for (draw, t) in found.iter().enumerate() {
                let scores = persistent_noise(60, 40, persistence, 5, draw);
                let signal = Table::row_major(&scores, shape);
                let mut ics = rank_ic(signal, forward, usable, 25);
                ics.retain(|ic| !ic.is_nan());
                assert!(ics.len() > 30 && ics.len() < 60, "both cases must occur");
                let expected = newey_west_t(&ics, 4);
                assert!((t - expected).abs() < 1e-10, "{t} != {expected}");
            }
        }
    }

    #[test]
    fn names_keep_their_scores_at_the_given_rate() {
        let scores = persistent_noise(400, 100, 0.9, 1, 0);
        let kept = (100..scores.len())
            .filter(|&k| scores[k] == scores[k - 100])
            .count();
        let share = kept as f64 / (399.0 * 100.0);
        assert!((share - 0.9).abs() < 0.01, "{share}");
        assert!(scores.iter().all(|score| (0.0..1.0).contains(score)));
    }

    #[test]
    fn draws_and_seeds_differ_and_repeat() {
        let noise = |seed, draw| persistent_noise(2, 5, 0.5, seed, draw);
        assert_eq!(noise(1, 2), noise(1, 2));
        assert_ne!(noise(1, 2), noise(1, 3));
        assert_ne!(noise(1, 2), noise(2, 2));
    }
}
