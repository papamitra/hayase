//! Process-local, per-model cache. The owner controls where embeddings live.
//! Taking an entry pins it outside the eviction queue for the current request.
use std::collections::VecDeque;

pub(super) type Key = [u8; 32];
pub(super) fn key(format: &str, data: &[u8]) -> Key {
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    hash.update(format.as_bytes());
    hash.update(data);
    hash.finish().as_ref().try_into().unwrap()
}

pub(super) const LIMIT: usize = 64;
pub(super) struct Cache<T> {
    entries: VecDeque<(Key, T, usize)>,
    budget: usize,
    used: usize,
}

impl<T> Cache<T> {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            budget,
            used: 0,
        }
    }

    pub(super) fn take(&mut self, key: &Key) -> Option<T> {
        let i = self.entries.iter().position(|e| &e.0 == key)?;
        let (_, item, size) = self.entries.remove(i)?;
        self.used -= size;
        Some(item)
    }

    pub(super) fn insert(&mut self, key: Key, value: T, size: usize) {
        self.take(&key);
        if size <= self.budget {
            self.entries.push_back((key, value, size));
            self.used += size;
            self.trim(LIMIT, self.budget);
        }
    }

    pub(super) fn trim(&mut self, count: usize, budget: usize) {
        while self.entries.len() > count || self.used > budget {
            self.used -= self.entries.pop_front().unwrap().2;
        }
    }

    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.entries.iter_mut().map(|e| &mut e.1)
    }
}

#[test]
fn pins_and_refreshes_entries() {
    let mut c = Cache::new(128);
    for i in 0..64 {
        c.insert([i; 32], i, 2);
    }
    let pinned = c.take(&[0; 32]).unwrap();
    let hit = c.take(&[1; 32]).unwrap();
    c.insert([1; 32], hit, 2);
    c.insert([64; 32], 64, 4);
    assert_eq!(pinned, 0);
    assert_eq!(c.take(&[2; 32]), None);
    assert_eq!(c.take(&[1; 32]), Some(1));
    c.insert([65; 32], 65, 129);
    assert_eq!(c.take(&[65; 32]), None);
    assert_eq!(c.take(&[64; 32]), Some(64));
}
