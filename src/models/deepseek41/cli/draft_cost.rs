// Adapt the cost objective of CCAMoE to DSpark widths. https://arxiv.org/abs/2611.28550
// Compare the complete draft + verify time per committed token. A rejected
// proposal still advances the target by one. Keep measurements request-local.
use super::dspark::BLOCK;
#[derive(Default, Clone, Copy)]
struct Cost {
    seconds: f64,
    tokens: f64,
}
pub(super) struct Controller {
    max: usize,
    steps: usize,
    pub(super) rounds: [usize; BLOCK + 1],
    costs: [Cost; BLOCK + 1],
}
impl Controller {
    pub(super) fn new(max: usize) -> Self {
        Self {
            max,
            steps: 0,
            rounds: [0; BLOCK + 1],
            costs: [Cost::default(); BLOCK + 1],
        }
    }
    pub(super) fn width(&self) -> usize {
        if self.max <= 1 {
            return self.max;
        }
        // Start at the configured cap. Explore each width twice and
        // periodically probe alternatives as locality changes.
        if self.steps < 2 * self.max {
            return self.max - self.steps % self.max;
        }
        if self.steps.is_multiple_of(16) {
            return 1 + (self.steps / 16) % self.max;
        }
        (1..=self.max)
            .min_by(|&i, &j| {
                let rate = |k: usize| self.costs[k].seconds / self.costs[k].tokens;
                rate(i).total_cmp(&rate(j))
            })
            .unwrap()
    }
    pub(super) fn record(&mut self, width: usize, seconds: f64, tokens: usize) {
        let c = &mut self.costs[width];
        c.seconds = c.seconds * 0.75 + seconds;
        c.tokens = c.tokens * 0.75 + tokens as f64;
        self.rounds[width] += 1;
        self.steps += 1;
    }
}
#[test]
fn chooses_time_per_commit_not_acceptance() {
    let mut c = Controller::new(4);
    for _ in 0..8 {
        let k = c.width();
        c.record(k, [0., 2., 2.1, 5., 8.][k], k + 1);
    }
    assert_eq!(c.width(), 2);
    for _ in 0..160 {
        let k = c.width();
        c.record(k, if k == 1 { 0.1 } else { 10. }, 1);
    }
    assert_eq!(c.width(), 1);
    assert_eq!(Controller::new(1).width(), 1);
}
