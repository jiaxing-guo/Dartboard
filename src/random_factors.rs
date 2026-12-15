//! The factor test on random factors, which shows what luck alone earns.
//!
//! A random factor gives each asset a uniform score. On each later date an asset keeps its
//! score with a fixed probability, the *persistence*, and draws a new one otherwise. The
//! scores hold no information about returns, so every t-statistic they earn is luck.
//!
//! A slow factor repeats its luck for many dates, which widens its t-statistic. Random
//! factors therefore need the persistence of the factor they are compared with.

use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::{
    PanelView,
    information_coefficient::{
        centered_rank_share, collect_known_values, group_lookup, rank_within_groups,
    },
    newey_west::newey_west_t_statistic,
    panel::assert_group_shape,
};

/// The scores of a random factor on one date.
struct RandomFactor {
    random_generator: Xoshiro256PlusPlus,
    persistence: f64,
    scores: Vec<f64>,
    /// Whether each asset drew a new score on the current date.
    has_new_score: Vec<bool>,
}

impl RandomFactor {
    /// Draws the scores of the first date.
    fn new(mut random_generator: Xoshiro256PlusPlus, num_assets: usize, persistence: f64) -> Self {
        Self {
            scores: (0..num_assets)
                .map(|_| random_uniform(&mut random_generator))
                .collect(),
            has_new_score: vec![true; num_assets],
            random_generator,
            persistence,
        }
    }

    /// Moves to the next date.
    fn advance(&mut self) {
        for (score, is_new) in self.scores.iter_mut().zip(&mut self.has_new_score) {
            *is_new = random_uniform(&mut self.random_generator) >= self.persistence;
            if *is_new {
                *score = random_uniform(&mut self.random_generator);
            }
        }
    }
}

/// Returns a random number in [0, 1) with 53 random bits.
fn random_uniform(random_generator: &mut Xoshiro256PlusPlus) -> f64 {
    (random_generator.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Returns one generator for each random factor of a seed. Their sequences do not overlap.
fn random_generators(seed: u64) -> impl Iterator<Item = Xoshiro256PlusPlus> {
    let first = Xoshiro256PlusPlus::seed_from_u64(seed);
    std::iter::successors(Some(first), |generator| {
        let mut next = generator.clone();
        next.jump();
        Some(next)
    })
}

/// The assets of one date sorted by score.
///
/// Assets that keep their scores also keep their order, so each date sorts only the new
/// scores and merges them in. For a slow factor this is far cheaper than a full sort.
struct SortedAssets {
    sorted: Vec<(f64, u32)>,
    new_scores: Vec<(f64, u32)>,
    merged: Vec<(f64, u32)>,
}

impl SortedAssets {
    /// Creates an empty list; the first update fills it.
    fn new(num_assets: usize) -> Self {
        Self {
            sorted: Vec::with_capacity(num_assets),
            new_scores: Vec::with_capacity(num_assets),
            merged: Vec::with_capacity(num_assets),
        }
    }

    /// Sorts the current date of `factor`, given the order of the date before.
    fn update(&mut self, factor: &RandomFactor) {
        let has_new_score = |asset: u32| factor.has_new_score[asset as usize];
        self.new_scores.clear();
        self.new_scores.extend(
            (0..factor.scores.len() as u32)
                .filter(|&asset| has_new_score(asset))
                .map(|asset| (factor.scores[asset as usize], asset)),
        );
        self.new_scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        self.merged.clear();
        let mut new_scores = self.new_scores.iter().copied().peekable();
        for &kept in self.sorted.iter().filter(|kept| !has_new_score(kept.1)) {
            while let Some(new) = new_scores.next_if(|new| new.0 < kept.0) {
                self.merged.push(new);
            }
            self.merged.push(kept);
        }
        self.merged.extend(new_scores);
        std::mem::swap(&mut self.sorted, &mut self.merged);
    }
}

/// The forward returns of every date, ranked once for all random factors.
///
/// Random scores exist for every asset, so each random factor is correlated with the same
/// ranked returns over the same assets. Only the order of the assets differs.
struct RankedForwardReturns<'a> {
    num_assets: usize,
    groups: Option<PanelView<'a, u32>>,
    num_groups: usize,
    /// What one step in an asset's score rank adds to the covariance of its date, dates by
    /// assets; NaN for assets that take no part.
    rank_weights: Vec<f64>,
    /// Divides the covariance of each date to give its IC; NaN for a date without an IC.
    ic_divisors: Vec<f64>,
}

impl<'a> RankedForwardReturns<'a> {
    fn new(
        forward_returns: PanelView<f64>,
        universe: PanelView<bool>,
        groups: Option<PanelView<'a, u32>>,
        min_assets: usize,
    ) -> Self {
        let [num_dates, num_assets] = forward_returns.shape();
        let mut rank_weights = vec![f64::NAN; num_dates * num_assets];
        let ic_divisors = rank_weights
            .par_chunks_exact_mut(num_assets)
            .enumerate()
            .map_init(Vec::new, |asset_returns, (date, date_weights)| {
                collect_known_values(asset_returns, forward_returns, universe, date);
                let group_of = group_lookup(groups, date);
                let mut assets_taking_part = 0;
                let (mut score_variance, mut return_variance) = (0.0, 0.0);
                rank_within_groups(asset_returns, group_of, |asset, rank, group_size| {
                    let n = group_size as f64;
                    let return_rank = centered_rank_share(rank, group_size);
                    return_variance += return_rank * return_rank;
                    // Random scores are distinct, so the squares of a group's centered score
                    // ranks sum to (n^2 - 1) / 12n. Each of its n assets adds an equal part.
                    score_variance += (n * n - 1.0) / (12.0 * n * n);
                    date_weights[asset as usize] = return_rank / n;
                    assets_taking_part += usize::from(group_size > 1);
                });
                let divisor = (score_variance * return_variance).sqrt();
                // A date whose returns are all tied has no IC either.
                if assets_taking_part >= min_assets && divisor > 0.0 {
                    divisor
                } else {
                    f64::NAN
                }
            })
            .collect();
        let num_groups = groups.map_or(1, |groups| {
            let highest_group = (0..num_dates)
                .into_par_iter()
                .flat_map_iter(|date| (0..num_assets).map(move |asset| groups.get(date, asset)))
                .max();
            highest_group.map_or(1, |highest| highest as usize + 1)
        });
        Self {
            num_assets,
            groups,
            num_groups,
            rank_weights,
            ic_divisors,
        }
    }

    /// Returns the IC of one date, given all assets in the order of their scores.
    ///
    /// `group_ranks` is scratch space with one element for each group.
    fn ic(&self, date: usize, sorted_assets: &[(f64, u32)], group_ranks: &mut [f64]) -> f64 {
        let date_weights = &self.rank_weights[date * self.num_assets..][..self.num_assets];
        let group_of = group_lookup(self.groups, date);
        group_ranks.fill(0.0);
        let mut covariance = 0.0;
        for &(_, asset) in sorted_assets {
            let weight = date_weights[asset as usize];
            if !weight.is_nan() {
                let rank = &mut group_ranks[group_of(asset) as usize];
                *rank += 1.0;
                // The weights of a group sum to zero, so its score ranks need no centering.
                covariance += *rank * weight;
            }
        }
        covariance / self.ic_divisors[date]
    }
}

/// Returns the t-statistics of `num_random_factors` random factors.
///
/// Each random factor is tested as a real one is: its rank ICs against `forward_returns` over
/// the assets in the universe, within `groups` if there are any, then the Newey–West
/// t-statistic of their mean. `persistence` is the probability that an asset keeps its score
/// from one date to the next. Random factor `k` scores the assets as
/// [`generate_random_factor`] does for the same seed and `factor_number`.
///
/// Groups must be numbered from 0 without large gaps, because each random factor keeps an
/// element for every number up to the highest.
///
/// # Panics
///
/// Panics if the panels differ in shape.
#[allow(clippy::too_many_arguments)]
pub fn test_random_factors(
    forward_returns: PanelView<f64>,
    universe: PanelView<bool>,
    groups: Option<PanelView<u32>>,
    persistence: f64,
    min_assets: usize,
    newey_west_lags: usize,
    num_random_factors: usize,
    random_seed: u64,
) -> Vec<f64> {
    let shape = forward_returns.shape();
    assert_eq!(shape, universe.shape(), "panels differ in shape");
    assert_group_shape(groups, shape);
    let [num_dates, num_assets] = shape;
    if num_assets == 0 {
        return vec![f64::NAN; num_random_factors];
    }
    let ranked_returns = RankedForwardReturns::new(forward_returns, universe, groups, min_assets);
    let generators: Vec<_> = random_generators(random_seed)
        .take(num_random_factors)
        .collect();
    generators
        .into_par_iter()
        .map(|generator| {
            let mut factor = RandomFactor::new(generator, num_assets, persistence);
            let mut sorted_assets = SortedAssets::new(num_assets);
            let mut group_ranks = vec![0.0; ranked_returns.num_groups];
            let mut ics = Vec::with_capacity(num_dates);
            for date in 0..num_dates {
                if date > 0 {
                    factor.advance();
                }
                sorted_assets.update(&factor);
                if !ranked_returns.ic_divisors[date].is_nan() {
                    ics.push(ranked_returns.ic(date, &sorted_assets.sorted, &mut group_ranks));
                }
            }
            newey_west_t_statistic(&ics, newey_west_lags)
        })
        .collect()
}

/// Returns the scores of one random factor, row-major.
///
/// `factor_number` selects one of the non-overlapping random sequences of `random_seed`.
///
/// # Examples
///
/// ```
/// use dartboard::random_factors::generate_random_factor;
///
/// // With a persistence of 1, no asset ever changes its score.
/// let scores = generate_random_factor(3, 2, 1.0, 7, 0);
/// assert_eq!(scores[..2], scores[4..]);
/// ```
pub fn generate_random_factor(
    num_dates: usize,
    num_assets: usize,
    persistence: f64,
    random_seed: u64,
    factor_number: usize,
) -> Vec<f64> {
    let generator = random_generators(random_seed)
        .nth(factor_number)
        .expect("the generators never end");
    let mut factor = RandomFactor::new(generator, num_assets, persistence);
    let mut scores = Vec::with_capacity(num_dates * num_assets);
    for date in 0..num_dates {
        if date > 0 {
            factor.advance();
        }
        scores.extend_from_slice(&factor.scores);
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::information_coefficient::compute_rank_ic;

    const SHAPE: [usize; 2] = [60, 40];

    /// Returns forward returns with ties and missing values, and a universe that changes.
    fn forward_returns_and_universe() -> (Vec<f64>, Vec<bool>) {
        let forward_returns = generate_random_factor(60, 40, 0.0, 99, 0)
            .iter()
            .map(|&x| {
                if x < 0.1 {
                    f64::NAN
                } else {
                    (x * 50.0).round()
                }
            })
            .collect();
        let universe = generate_random_factor(60, 40, 0.9, 98, 0)
            .iter()
            .map(|&x| x < 0.8)
            .collect();
        (forward_returns, universe)
    }

    #[test]
    fn a_random_factor_is_tested_as_a_real_one_with_the_same_scores() {
        let (forward_returns, universe) = forward_returns_and_universe();
        let forward_returns = PanelView::row_major(&forward_returns, SHAPE);
        let universe = PanelView::row_major(&universe, SHAPE);
        // Seven groups whose members change every ten dates.
        let groups: Vec<u32> = (0..60 * 40)
            .map(|k| ((k % 40 + k / 400) % 7) as u32)
            .collect();
        let groups = Some(PanelView::row_major(&groups, SHAPE));
        for (persistence, groups) in [
            (0.0, None),
            (0.5, None),
            (0.97, None),
            (0.5, groups),
            (0.97, groups),
        ] {
            let found =
                test_random_factors(forward_returns, universe, groups, persistence, 25, 4, 3, 5);
            for (factor_number, t_statistic) in found.iter().enumerate() {
                let scores = generate_random_factor(60, 40, persistence, 5, factor_number);
                let factor = PanelView::row_major(&scores, SHAPE);
                let mut ics = compute_rank_ic(factor, forward_returns, universe, groups, 25);
                ics.retain(|ic| !ic.is_nan());
                assert!(ics.len() > 30 && ics.len() < 60, "both cases must occur");
                let expected = newey_west_t_statistic(&ics, 4);
                assert!(
                    (t_statistic - expected).abs() < 1e-10,
                    "{t_statistic} != {expected}"
                );
            }
        }
    }

    #[test]
    fn assets_keep_their_scores_at_the_given_rate() {
        let scores = generate_random_factor(400, 100, 0.9, 1, 0);
        let kept = (100..scores.len())
            .filter(|&k| scores[k] == scores[k - 100])
            .count();
        let share_kept = kept as f64 / (399.0 * 100.0);
        assert!((share_kept - 0.9).abs() < 0.01, "{share_kept}");
        assert!(scores.iter().all(|score| (0.0..1.0).contains(score)));
    }

    #[test]
    fn factor_numbers_and_seeds_differ_and_repeat() {
        let scores = |seed, number| generate_random_factor(2, 5, 0.5, seed, number);
        assert_eq!(scores(1, 2), scores(1, 2));
        assert_ne!(scores(1, 2), scores(1, 3));
        assert_ne!(scores(1, 2), scores(2, 2));
    }
}
