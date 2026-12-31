//! Page-aligned Metal windows around retained spans and host-only barriers.

use super::PAGE_SIZE;

/// Minimum supported OS page size in bytes (`4 KiB`), shared by M0 `filemap` and `transport`.
pub(crate) const MIN_OS_PAGE_BYTES: usize = 4096;

/// Validate a host VM allocation granularity against the M0 host page floor.
#[cfg(any(not(target_os = "macos"), test))]
pub(super) fn resolve_mapping_page_size(probed: Option<usize>) -> usize {
    probed
        .filter(|&p| p.is_power_of_two() && p >= MIN_OS_PAGE_BYTES)
        .unwrap_or(PAGE_SIZE)
}

/// Active OS VM offset granularity for file-mapping windows (`PAGE_SIZE` on macOS Metal;
/// `sys::vm_alloc_granularity()` on Linux and Windows).
pub(super) fn mapping_page_size() -> usize {
    #[cfg(target_os = "macos")]
    {
        PAGE_SIZE
    }
    #[cfg(not(target_os = "macos"))]
    {
        resolve_mapping_page_size(kernels::metal::sys::vm_alloc_granularity())
    }
}

/// Largest window for `page`: page multiple `<= min(max_buffer, 2 * u32::MAX)` (~8 GiB).
pub(super) fn window_cap_for(max_buffer: usize, page: usize) -> usize {
    if !page.is_power_of_two() || page == 0 {
        return 0;
    }
    let cap = (u32::MAX as usize).saturating_mul(2);
    max_buffer.min(cap) / page * page
}

/// Largest window for the host's active mapping page size.
#[cfg(test)]
pub(super) fn window_cap(max_buffer: usize) -> usize {
    window_cap_for(max_buffer, mapping_page_size())
}

pub(super) fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|&(b, e)| e > b);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (b, e) in ranges {
        if let Some(last) = out.last_mut()
            && b <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            out.push((b, e));
        }
    }
    out
}

#[cfg(test)]
pub(super) fn plan_windows(
    file_len: usize,
    max_buffer: usize,
    spans: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    plan_windows_with_barriers(file_len, max_buffer, spans, &[])
}

pub(super) fn plan_windows_with_barriers(
    file_len: usize,
    max_buffer: usize,
    spans: &[(usize, usize)],
    barriers: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    plan_windows_with_barriers_for(file_len, max_buffer, spans, barriers, mapping_page_size())
}

pub(super) fn plan_windows_with_barriers_for(
    file_len: usize,
    max_buffer: usize,
    spans: &[(usize, usize)],
    barriers: &[(usize, usize)],
    page: usize,
) -> Vec<(usize, usize)> {
    let cap = window_cap_for(max_buffer, page);
    if !page.is_power_of_two() || cap < page || file_len == 0 {
        return Vec::new();
    }
    let Some(file_end) = file_len.div_ceil(page).checked_mul(page) else {
        return Vec::new();
    };
    let align_down = |x: usize| x & !(page - 1);
    let align_up = |x: usize| x.div_ceil(page).saturating_mul(page);
    let occupied = merge_ranges(spans.to_vec());
    let spans: Vec<_> = spans
        .iter()
        .copied()
        .filter(|&(b, e)| align_up(e).saturating_sub(align_down(b)) <= cap)
        .collect();
    if spans.is_empty() {
        return Vec::new();
    }
    let intersects = |begin: usize, end: usize| {
        begin < end
            && occupied
                .get(occupied.partition_point(|&(_, e)| e <= begin))
                .is_some_and(|&(b, _)| b < end)
    };
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (begin, end) in merge_ranges(barriers.to_vec()) {
        if let Some(last) = runs.last_mut()
            && !intersects(last.1, begin)
        {
            last.1 = end;
        } else {
            runs.push((begin, end));
        }
    }
    let holes = merge_ranges(
        runs.into_iter()
            .filter_map(|(begin, end)| {
                let lo = if intersects(align_down(begin), begin) {
                    align_up(begin)
                } else {
                    align_down(begin)
                };
                let hi = if intersects(end, align_up(end)) {
                    align_down(end)
                } else {
                    align_up(end)
                }
                .min(file_end);
                (lo < hi).then_some((lo, hi))
            })
            .collect(),
    );
    let (mut segments, mut cur) = (Vec::with_capacity(holes.len() + 1), 0usize);
    for (lo, hi) in holes {
        if lo > cur {
            segments.push((cur, lo));
        }
        cur = hi;
    }
    if cur < file_end {
        segments.push((cur, file_end));
    }
    let mut windows = Vec::new();
    for (seg_start, seg_end) in segments {
        let seg_spans: Vec<(usize, usize)> = spans
            .iter()
            .copied()
            .filter(|&(b, e)| b >= seg_start && e <= seg_end)
            .collect();
        if seg_spans.is_empty() {
            continue;
        }
        let mut start = seg_start;
        while start < seg_end {
            let limit = start.saturating_add(cap).min(seg_end);
            let (mut end, mut next) = (limit, limit);
            if let Some(&(b, e)) = seg_spans
                .iter()
                .filter(|&&(b, e)| b < end && e > end)
                .min_by_key(|&&(b, _)| b)
            {
                let (lo, hi) = (align_down(b), align_up(e.min(file_len)));
                if hi > lo && hi - lo <= cap && lo > start {
                    match seg_spans
                        .iter()
                        .filter(|&&(sb, se)| sb < lo && se > lo)
                        .map(|&(_, se)| align_up(se))
                        .max()
                    {
                        None => {
                            end = lo;
                            next = lo;
                        }
                        Some(tail) if tail > lo && tail <= limit => {
                            end = tail;
                            next = lo;
                        }
                        Some(_) => {}
                    }
                }
            }
            if end <= start || next <= start {
                break;
            }
            if seg_spans.iter().any(|&(b, e)| b < end && e > start) {
                windows.push((start, end - start));
            }
            start = next;
        }
    }
    windows
}
