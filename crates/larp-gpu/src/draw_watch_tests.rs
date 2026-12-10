use super::{Picked, Picks, joined};

type Range = (u64, u64);

fn picked(watch: Range) -> Picked<()> {
    Picked {
        copy: None,
        watch,
        entry: None,
    }
}

fn assert_changed_slots(picks: &Picks<()>, changes: &[Range]) {
    // Include slots already named by the dirty / release paths. Count every
    // appended occurrence before the buffer pass sorts and deduplicates.
    let mut actual = vec![2, 0, 2];
    let mut expected = actual.clone();
    picks.append_changed_slots(changes, &mut actual);
    expected.extend(picks.slots.iter().filter_map(|(&slot, picked)| {
        let (start, end) = picked.watch;
        changes
            .iter()
            .any(|&(from, to)| to > start && from < end)
            .then_some(slot)
    }));
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn changed_watches_follow_slot_updates() {
    let mut picks = Picks::default();
    let changes = joined(vec![(30, 40), (16, 20), (10, 15), (15, 20)]);
    assert_changed_slots(&picks, &changes);
    for (slot, watch) in [
        (0, (0, 100)),
        (1, (12, 14)),
        (2, (12, 14)),
        (3, (20, 30)),
        (4, (39, 45)),
        (5, (15, 15)),
        (6, (16, 14)),
        (7, (u64::MAX - 4, u64::MAX)),
        (8, (u64::MAX, u64::MAX)),
        (9, (11, 40)),
    ] {
        picks.update(slot, Some(picked(watch)));
    }
    assert_changed_slots(&picks, &changes);
    assert_changed_slots(&picks, &[]);
    assert_changed_slots(&picks, &[(u64::MAX - 2, u64::MAX)]);
    picks.update(1, Some(picked((12, 14)))); // Identical pick.
    picks.update(2, Some(picked((30, 31)))); // Move one slot of a shared watch.
    picks.update(0, None); // Remove the widest known watch.
    picks.update(4, None);
    assert_changed_slots(&picks, &changes);
    assert_changed_slots(&picks, &[(40, 100)]);
    picks.update(1, None); // Remove the last slot of the old shared watch.
    assert_changed_slots(&picks, &changes);
}

#[test]
fn changed_watches_match_linear_oracle_for_few_or_many_changes() {
    let mut picks = Picks::default();
    for start in 0..16 {
        for end in 0..16 {
            picks.update((start * 16 + end) as u32, Some(picked((start, end))));
        }
    }
    for start in 0..16 {
        for end in start + 1..=16 {
            assert_changed_slots(&picks, &[(start, end)]);
        }
    }
    assert_changed_slots(&picks, &[(0, 2), (4, 8), (9, 10), (11, 14)]);

    let mut picks = Picks::default();
    picks.update(0, Some(picked((12_279, 12_285))));
    picks.update(1, Some(picked((12_285, 12_286))));
    picks.update(2, Some(picked((12_286, 12_288))));
    let changes: Vec<_> = (0..4096).map(|i| (3 * i, 3 * i + 1)).collect();
    assert_changed_slots(&picks, &changes);
}

#[test]
fn changed_watches_cover_width_boundaries_and_touching_windows() {
    for width in [
        0,
        1,
        255,
        256,
        65_535,
        65_536,
        (1 << 56) - 1,
        1 << 56,
        u64::MAX,
    ] {
        let mut picks = Picks::default();
        let end = u64::MAX - u64::from(width < u64::MAX);
        let start = end - width;
        picks.update(10, Some(picked((start, end))));
        assert_changed_slots(&picks, &[(end - 1, end)]);
        if end < u64::MAX {
            assert_changed_slots(&picks, &[(end, end + 1)]);
            assert_changed_slots(&picks, &[(end - 1, end + 1)]);
        }
    }

    let mut picks = Picks::default();
    for (slot, watch) in [
        (0, (12, 100)),
        (1, (12, 100)),
        (2, (13, 27)),
        (3, (20, 200)),
        (4, (28, 283)),
        (5, (440, 600)),
    ] {
        picks.update(slot, Some(picked(watch)));
    }
    // At width 255 the first two search windows overlap, the second touches
    // the third, and the last is separate. Both slots on (12, 100) match twice.
    assert_changed_slots(&picks, &[(11, 13), (27, 28), (283, 284), (550, 551)]);
}

const DISTINCT_WATCHES: u32 = 73_000;

fn distinct_watch_heap() -> Picks<()> {
    let mut picks = Picks::default();
    for slot in 0..DISTINCT_WATCHES {
        picks.update(slot, Some(picked(watch(slot))));
    }
    picks.update(DISTINCT_WATCHES, Some(picked((0, u64::MAX))));
    picks
}

fn sparse_distinct_changes() -> Vec<Range> {
    (0..32)
        .rev()
        .map(|index| {
            let (start, end) = watch(1 + index * (DISTINCT_WATCHES / 32));
            let changed = if index % 2 == 0 { start } else { end };
            (changed, changed + 1)
        })
        .collect()
}

#[test]
fn sparse_distinct_watches_match_with_and_without_a_full_width_watch() {
    let mut picks = distinct_watch_heap();
    let changes = joined(sparse_distinct_changes());
    assert_changed_slots(&picks, &changes);
    assert_changed_slots(&picks, &[(u64::MAX - 1, u64::MAX)]);
    picks.update(DISTINCT_WATCHES, None);
    assert_changed_slots(&picks, &changes);
    assert_changed_slots(&picks, &[(u64::MAX - 1, u64::MAX)]);
}

const BENCH_HEAPS: [(u32, u32); 4] = [(256, 64), (8_000, 1_000), (80_000, 6_400), (24_000, 32)];

fn watch(group: u32) -> Range {
    let start = u64::from(group) * 65_536;
    (start, start + 8_192 + u64::from(group % 4) * 64)
}

fn bench_pick(slot: u32, group: u32, copies: &[std::sync::Arc<()>]) -> Picked<()> {
    let (from, to) = watch(group);
    Picked {
        copy: Some((
            copies[group as usize].clone(),
            from + u64::from(slot % 256),
            to,
        )),
        watch: (from, to),
        entry: Some(slot % 1024),
    }
}

fn bench_heap(slots: u32, copies: &[std::sync::Arc<()>]) -> Picks<()> {
    let mut picks = Picks::default();
    for slot in 0..slots {
        picks.update(
            slot,
            Some(bench_pick(slot, slot * 131 % copies.len() as u32, copies)),
        );
    }
    picks
}

fn bench_churn(
    picks: &mut Picks<()>,
    edits: u32,
    slots: u32,
    copies: &[std::sync::Arc<()>],
    frame: u32,
) {
    let groups = copies.len() as u32;
    for edit in 0..edits {
        let slot = (edit * 157 + frame * 31) % slots;
        let original = slot * 131 % groups;
        let now = match (edit + frame) % 4 {
            0 => None,
            1 => Some(bench_pick(slot, original, copies)),
            _ => Some(bench_pick(slot, (original + 1 + frame) % groups, copies)),
        };
        picks.update(slot, now);
    }
}

fn bench_changes(groups: u32) -> [(&'static str, Vec<Range>); 8] {
    let at = |i| {
        let (start, _) = watch(i);
        (start, start + 8)
    };
    let sparse = 64.min(groups / 4);
    [
        ("empty", vec![]),
        ("single_low", vec![at(1)]),
        ("single_high", vec![at(groups - 2)]),
        (
            "clustered",
            (0..sparse).rev().map(|i| at(groups / 3 + i * 2)).collect(),
        ),
        (
            "dispersed",
            (0..sparse).rev().map(|i| at(i * groups / sparse)).collect(),
        ),
        ("dense", (0..groups).rev().step_by(2).map(at).collect()),
        (
            "log_capacity",
            (0..4096)
                .rev()
                .map(|i| {
                    let start = watch(i * groups / 4096).0 + u64::from(i % 64) * 64;
                    (start, start + 1)
                })
                .collect(),
        ),
        ("full_overlap", vec![(0, watch(groups).0)]),
    ]
}

fn bench_pass(picks: &Picks<()>, changes: Vec<Range>, mut slots: Vec<u32>) -> Vec<u32> {
    if !changes.is_empty() {
        picks.append_changed_slots(&joined(changes), &mut slots);
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

fn report_time(name: &str, samples: &mut [f64]) {
    samples.sort_unstable_by(f64::total_cmp);
    eprintln!(
        "{name} {:.2} {:.2} {:.2}",
        samples[0],
        samples[samples.len() / 2],
        samples[samples.len() - 1]
    );
}

fn bench_query(picks: &Picks<()>, name: &str, ranges: &[Range], iterations: u32) {
    use std::hint::black_box;
    use std::time::Instant;

    let mut samples = [0.; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(bench_pass(
                black_box(picks),
                black_box(ranges).to_vec(),
                Vec::new(),
            ));
        }
        *sample = start.elapsed().as_secs_f64() * 1.0e6 / f64::from(iterations);
    }
    report_time(name, &mut samples);
}

#[test]
#[ignore = "deterministic release CPU benchmark"]
fn benchmark_changed_watches() {
    use std::hint::black_box;
    use std::time::Instant;

    // Measure both isolated passes and a mixed heap lifetime. Weights here
    // define a reproducible synthetic load. They can differ from title traces.
    let mix = [0, 2, 0, 1, 4, 2, 0, 2, 3, 0, 2, 1, 0, 4, 2, 0, 2, 5, 6, 7];
    for (slots, groups) in BENCH_HEAPS {
        eprintln!("heap {slots} {groups} (min median max microseconds)");
        let changes = bench_changes(groups);
        let copies: Vec<_> = (0..groups).map(|_| std::sync::Arc::new(())).collect();
        let mut picks = bench_heap(slots, &copies);
        for (_, ranges) in &changes {
            assert_changed_slots(&picks, &joined(ranges.clone()));
        }
        for (name, ranges) in changes.iter().chain(std::iter::once(&(
            "stale_bound_single_high",
            changes[2].1.clone(),
        ))) {
            if *name == "stale_bound_single_high" {
                picks.update(slots, Some(picked((0, u64::MAX))));
                picks.update(slots, None);
            }
            let iterations = if slots < 1_000 { 512 } else { 128 };
            bench_query(&picks, name, ranges, iterations);
        }
        let edits = slots.div_ceil(8);
        let mut samples = [0.; 7];
        for (frame, sample) in samples.iter_mut().enumerate() {
            let start = Instant::now();
            bench_churn(&mut picks, edits, slots, &copies, frame as u32);
            *sample = start.elapsed().as_secs_f64() * 1.0e6;
        }
        eprintln!("churn_edits {edits}");
        report_time("churn", &mut samples);
        drop(picks);

        let mut build = [0.; 7];
        let mut teardown = [0.; 7];
        let mut lifetime = [0.; 7];
        for ((build, teardown), lifetime) in build.iter_mut().zip(&mut teardown).zip(&mut lifetime)
        {
            let start = Instant::now();
            let mut picks = bench_heap(slots, &copies);
            *build = start.elapsed().as_secs_f64() * 1.0e6;
            for (frame, case) in mix.into_iter().cycle().take(200).enumerate() {
                bench_churn(&mut picks, 32, slots, &copies, frame as u32);
                let named = (0..48)
                    .map(|i| (i / 2 * 157 + frame as u32 * 31) % slots)
                    .collect();
                black_box(bench_pass(&picks, changes[case].1.clone(), named));
            }
            let dropping = Instant::now();
            drop(picks);
            *teardown = dropping.elapsed().as_secs_f64() * 1.0e6;
            *lifetime = start.elapsed().as_secs_f64() * 1.0e6;
        }
        report_time("build", &mut build);
        report_time("teardown", &mut teardown);
        report_time("lifetime_200_frames", &mut lifetime);
    }

    let mut picks = distinct_watch_heap();
    let ranges = sparse_distinct_changes();
    eprintln!("heap {DISTINCT_WATCHES} {DISTINCT_WATCHES} (min median max microseconds)");
    bench_query(&picks, "sparse_wide_present", &ranges, 128);
    picks.update(DISTINCT_WATCHES, None);
    bench_query(&picks, "sparse_wide_removed", &ranges, 128);
}
