//! Bound temporary handle-cache allocations before committing a prepared AVI clip.

use super::{IdleKey, Inner, MAX_HANDLES, MAX_REMEMBERED_IMAGES, MediaStore, PendingImage};
use crate::video::{EncodedVideo, preparation_error};
use crate::{Error, Result};

impl Inner {
    /// The idle-key vector and a conservative bound for the new hash table if it grows.
    /// The current table belongs to the store. SwissTable uses power-of-two bucket counts
    /// and a control byte per bucket plus a trailing control group. It can rehash in place
    /// if the required entries fit in half the old table's full capacity. Otherwise doubling
    /// that capacity, or rounding up the requested entries, fits under eight buckets per
    /// required entry (including the 7/8 load factor).
    fn video_reservation_scratch(&self, fresh: usize) -> Result<usize> {
        let keys = self
            .by_hash
            .len()
            .checked_add(fresh)
            .ok_or_else(preparation_error)?;
        let idle = if keys > MAX_REMEMBERED_IMAGES {
            keys.checked_mul(size_of::<IdleKey>())
                .ok_or_else(preparation_error)?
        } else {
            0
        };
        let cap = self.by_hash.capacity();
        let used = keys.saturating_add(self.by_hash_removed);
        if fresh == 0 || used <= cap || keys <= cap / 2 {
            return Ok(idle);
        }
        let bucket = size_of::<((bool, [u8; 32]), (u32, u64))>() + 1;
        keys.checked_mul(8 * bucket)
            .and_then(|n| n.checked_add(64))
            .and_then(|n| n.checked_add(idle))
            .ok_or_else(preparation_error)
    }
}

impl MediaStore {
    pub(in crate::vision) fn check_video_handle_budget(
        &self,
        clip: &EncodedVideo<'_>,
        retained: usize,
    ) -> Result<()> {
        // Admit against every frame being fresh. The cache may change before the commit.
        self.lock()?
            .check_video_handle_budget(clip, retained, clip.frame_count())
    }

    /// Reserve the whole prepared clip after decoding and resizing have succeeded.
    pub(in crate::vision) fn reserve_video_handles(
        &self,
        staged: &mut [PendingImage],
        clip: &EncodedVideo<'_>,
        retained: usize,
    ) -> Result<()> {
        let mut g = self.lock()?;
        let fresh = staged
            .iter()
            .enumerate()
            .filter(|(i, p)| {
                !g.by_hash.contains_key(&(false, p.key))
                    && !staged[..*i].iter().any(|q| q.key == p.key)
            })
            .count();
        if fresh > (MAX_HANDLES - g.next_vision) as usize {
            return Err(Error::Unsupported(format!(
                "more than {MAX_HANDLES} distinct images in one server run"
            )));
        }
        g.check_video_handle_budget(clip, retained, fresh)?;
        let keys = g.by_hash.len() + fresh;
        let idle = if keys > MAX_REMEMBERED_IMAGES {
            crate::image::try_vec(keys)?
        } else {
            Vec::new()
        };
        let cap_before = g.by_hash.capacity();
        let bytes = fresh * size_of::<((bool, [u8; 32]), (u32, u64))>();
        g.by_hash
            .try_reserve(fresh)
            .map_err(|_| Error::Allocation { bytes })?;
        if g.by_hash.capacity() != cap_before {
            g.by_hash_removed = 0;
        }
        for p in staged {
            g.clock += 1;
            let now = g.clock;
            p.handle = if let Some((handle, time)) = g.by_hash.get_mut(&(false, p.key)) {
                *time = now;
                *handle
            } else {
                let handle = g.next_vision;
                g.next_vision += 1;
                g.by_hash.insert((false, p.key), (handle, now));
                handle
            };
        }
        g.forget_oldest_keys(idle);
        Ok(())
    }
}

impl Inner {
    fn check_video_handle_budget(
        &self,
        clip: &EncodedVideo<'_>,
        retained: usize,
        fresh: usize,
    ) -> Result<()> {
        let live = retained
            .checked_add(self.video_reservation_scratch(fresh)?)
            .ok_or_else(preparation_error)?;
        clip.check_live_buffers(live)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_handle_table_growth_fits_its_budget() -> Result<()> {
        let store = MediaStore::new(7, 0);
        for i in 0..MAX_REMEMBERED_IMAGES {
            let mut key = [0; 32];
            key[..size_of::<usize>()].copy_from_slice(&i.to_le_bytes());
            store.reserve(key)?;
            let g = store.lock()?;
            if g.by_hash.len() >= MAX_REMEMBERED_IMAGES / 2
                && g.by_hash.len() == g.by_hash.capacity()
            {
                break;
            }
        }
        let mut g = store.lock()?;
        let old_capacity = g.by_hash.capacity();
        assert_eq!(
            g.by_hash.len(),
            old_capacity,
            "fixture must fill the handle table"
        );
        let scratch = g.video_reservation_scratch(1)?;
        let (result, usage) = metal::test_alloc::heap_usage(|| g.by_hash.try_reserve(1));
        assert!(result.is_ok());
        assert!(g.by_hash.capacity() > old_capacity);
        assert!(usage.peak_bytes > 0 && usage.peak_bytes <= scratch);
        Ok(())
    }

    #[test]
    fn video_handle_tombstone_rehash_fits_its_budget() -> Result<()> {
        let store = MediaStore::new(7, 0);
        let key_of = |i: usize| {
            let mut key = [0; 32];
            key[..size_of::<usize>()].copy_from_slice(&i.to_le_bytes());
            key
        };
        // Fill the table to full capacity so probe groups are dense, remove a quarter of entries
        // (leaving tombstones with len > capacity()/2 and len < capacity()), then insert fresh keys
        // until hashbrown's `try_reserve(1)` must allocate a resized table while len < capacity().
        let mut g = store.lock()?;
        let mut next = 0usize;
        while g.by_hash.capacity() < 512 || g.by_hash.len() < g.by_hash.capacity() {
            g.by_hash.insert((false, key_of(next)), (next as u32 + 1, next as u64));
            next += 1;
        }
        let cap = g.by_hash.capacity();
        let drop_n = cap / 4;
        for i in 0..drop_n {
            if g.by_hash.remove(&(false, key_of(i))).is_some() {
                g.by_hash_removed = g.by_hash_removed.saturating_add(1);
            }
        }
        assert!(g.by_hash.len() > cap / 2 && g.by_hash.len() < cap);
        let mut grew = false;
        for removed in (drop_n..).take(cap * 2) {
            assert!(g.by_hash.len() < cap, "must trigger rehash before reaching full capacity");
            let scratch = g.video_reservation_scratch(1)?;
            let (res, usage) = metal::test_alloc::heap_usage(|| g.by_hash.try_reserve(1));
            assert!(res.is_ok());
            assert!(
                usage.peak_bytes <= scratch,
                "tombstone rehash peak {} exceeded scratch {}",
                usage.peak_bytes,
                scratch
            );
            if usage.peak_bytes > 0 {
                assert!(g.by_hash.capacity() > cap);
                grew = true;
                break;
            }
            g.by_hash.insert((false, key_of(next)), (next as u32 + 1, next as u64));
            next += 1;
            if g.by_hash.remove(&(false, key_of(removed))).is_some() {
                g.by_hash_removed = g.by_hash_removed.saturating_add(1);
            }
        }
        assert!(grew, "tombstone churn should trigger a hashbrown rehash allocation");
        Ok(())
    }
}
