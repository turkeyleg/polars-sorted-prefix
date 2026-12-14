//! Planner selection and streaming execution through the public lazy API.
#![cfg(all(feature = "streaming", feature = "dot_diagram"))]
use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::prelude::AExprSorted;

fn fixture() -> DataFrame {
    df!["date" => [0, 0, 0, 0, 1, 1, 1, 1], "entity" => [1, 0, 1, 0, 1, 0, 1, 0],
        "v" => [Some(1.0), None, Some(3.0), Some(4.0), Some(5.0), Some(6.0), None, Some(8.0)]]
    .unwrap()
}
fn marked(df: DataFrame) -> LazyFrame {
    df.lazy()
        .with_column(col("date").set_sorted_flag(AExprSorted {
            descending: Some(false),
            nulls_last: Some(false),
        }))
}
fn aggs() -> Vec<Expr> {
    vec![
        col("v").mean().alias("mean"),
        col("v").count().alias("count"),
        col("v").sum().alias("sum"),
        col("v").min().alias("min"),
        col("v").max().alias("max"),
        len().alias("len"),
        (col("v") * lit(2.0)).mean().alias("derived"),
    ]
}
fn assert_equal(query: LazyFrame) {
    let actual = query
        .clone()
        .collect_with_engine(Engine::Streaming)
        .unwrap()
        .unwrap_single()
        .sort(["date", "entity"], Default::default())
        .unwrap();
    let expected = query
        .collect_with_engine(Engine::InMemory)
        .unwrap()
        .unwrap_single()
        .sort(["date", "entity"], Default::default())
        .unwrap();
    assert_eq!(actual.schema(), expected.schema());
    assert!(
        actual
            .columns()
            .iter()
            .zip(expected.columns())
            .all(|(a, b)| a.equals_missing(b))
    );
}
fn prefix_plan(query: &LazyFrame, selected: bool) {
    let plan = query.to_dot_streaming_phys(true).unwrap();
    assert_eq!(plan.contains("sorted-prefix-group-by"), selected, "{plan}");
}

#[test]
fn sorted_prefix_selected_automatically_and_matches_hash() {
    for n in 0..=8 {
        let query = marked(fixture().head(Some(n)))
            .group_by([col("date"), col("entity")])
            .agg(aggs());
        prefix_plan(&query, true);
        assert_equal(query);
    }
}

#[test]
fn sorted_prefix_sort_alias_and_computed_inputs() {
    let source = marked(fixture()).select([col("date").alias("day"), col("entity"), col("v")]);
    let query = source
        .group_by([
            col("day").cast(DataType::Int64).alias("date"),
            col("entity"),
        ])
        .agg(aggs());
    prefix_plan(&query, true);
    assert_equal(query);
}

#[test]
fn sorted_prefix_full_sort_keeps_existing_operator() {
    let query = fixture()
        .lazy()
        .sort(["date", "entity"], Default::default())
        .with_row_index("row", None)
        .group_by([col("date"), col("entity")])
        .agg([aggs(), vec![col("row").sum().alias("row_sum")]].concat());
    prefix_plan(&query, false);
    assert!(
        query
            .to_dot_streaming_phys(true)
            .unwrap()
            .contains("sorted-group-by")
    );
    assert_equal(query);
}

#[test]
fn sorted_prefix_fallbacks() {
    for source in [
        fixture().lazy(),
        fixture()
            .lazy()
            .with_column(col("entity").set_sorted_flag(AExprSorted::default())),
    ] {
        let query = source.group_by([col("date"), col("entity")]).agg(aggs());
        prefix_plan(&query, false);
        // The second fixture deliberately asserts an untrue secondary order;
        // it must never be used as evidence for the leading date prefix.
    }
    for agg in [
        col("v").first(),
        col("v").last(),
        col("v").implode(true),
        col("v").median(),
        col("v").filter(col("v").gt(lit(2.0))).mean(),
    ] {
        let query = marked(fixture())
            .group_by([col("date"), col("entity")])
            .agg([agg]);
        prefix_plan(&query, false);
        assert_equal(query);
    }
    let query = marked(fixture())
        .group_by_stable([col("date"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, false);
    assert_equal(query);
}

#[test]
fn sorted_prefix_slices_repeated_execution_and_phases() {
    let source = marked(fixture());
    let query = source
        .clone()
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    for _ in 0..3 {
        assert_equal(query.clone());
    }
    for offset in [0, 1, -2] {
        // Sort first so the selected groups are comparable across hash layouts.
        assert_equal(
            query
                .clone()
                .sort(["date", "entity"], Default::default())
                .slice(offset, 2),
        );
    }
    let mut big = fixture();
    for _ in 0..14 {
        big.vstack_mut_owned(big.clone()).unwrap();
    }
    let query = marked(big.sort(["date"], Default::default()).unwrap())
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, true);
    assert_equal(query.clone());
    assert_eq!(
        query
            .limit(1)
            .collect_with_engine(Engine::Streaming)
            .unwrap()
            .unwrap_single()
            .height(),
        1
    );
}

#[test]
fn sorted_prefix_longest_prefix_and_duplicate_keys() {
    let source = fixture()
        .lazy()
        .with_column((col("entity") * lit(-1)).alias("other"))
        .sort(["date", "entity"], Default::default())
        .with_row_index("row", None);
    // Reading the row index makes the sort observable, so it cannot be removed.
    let query = source
        .group_by([col("date"), col("entity"), col("other")])
        .agg([aggs(), vec![col("row").sum().alias("row_sum")]].concat());
    prefix_plan(&query, true);
    assert!(
        query
            .to_dot_streaming_phys(true)
            .unwrap()
            .contains("prefix length: 2")
    );
    assert_equal(query);
    let query = marked(fixture())
        .group_by([col("date"), col("date").alias("same"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, true);
    assert_equal(query);
}

#[test]
fn sorted_prefix_custom_ooc_budget_keeps_prefix() {
    if std::env::var("SORTED_PREFIX_BUDGET_CHILD").is_ok() {
        let query = marked(fixture())
            .group_by([col("date"), col("entity")])
            .agg(aggs());
        prefix_plan(&query, true);
        assert_equal(query);
        return;
    }
    for (key, value) in [
        ("POLARS_OOC_MEMORY_BUDGET_MB", "16"),
        ("POLARS_OOC_MEMORY_BUDGET_FRACTION", "0.25"),
    ] {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "sorted_prefix_custom_ooc_budget_keeps_prefix"])
                .env("SORTED_PREFIX_BUDGET_CHILD", "1")
                .env(key, value)
                .status()
                .unwrap()
                .success()
        );
    }
}

#[test]
fn sorted_prefix_hash_join_does_not_inherit_ordering() {
    let mapping = df!["entity" => [0, 1], "mapped" => [17, 9]].unwrap().lazy();
    let query = marked(fixture())
        .join(
            mapping,
            [col("entity")],
            [col("entity")],
            JoinArgs::new(JoinType::Left),
        )
        .unwrap()
        .group_by([col("date"), col("mapped").alias("entity")])
        .agg(aggs());
    prefix_plan(&query, false);
    assert_equal(query);
}

#[test]
fn sorted_prefix_shared_input_and_blocking_downstream() {
    let source = marked(fixture());
    let left = source
        .clone()
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    let right = source
        .group_by([col("date"), col("entity")])
        .agg([col("v").first().alias("first")]);
    let query = left
        .join(
            right,
            [col("date"), col("entity")],
            [col("date"), col("entity")],
            JoinArgs::new(JoinType::Inner),
        )
        .unwrap();
    prefix_plan(&query, true);
    assert_equal(query);
}

#[test]
fn sorted_prefix_many_runs_and_early_cancellation() {
    let n = 10_003;
    let df = df!["date" => (0..n).flat_map(|d| std::iter::repeat_n(d, 3)).collect::<Vec<_>>(),
        "entity" => [1, 0, 1].into_iter().cycle().take(n as usize * 3).collect::<Vec<_>>(),
        "v" => [Some(1.0), None, Some(3.0)].into_iter().cycle().take(n as usize * 3).collect::<Vec<_>>()].unwrap();
    let query = marked(df)
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, true);
    assert_equal(query.clone());
    let actual = query
        .clone()
        .limit(1)
        .collect_with_engine(Engine::Streaming)
        .unwrap()
        .unwrap_single();
    assert_eq!(actual.height(), 1);
    assert_eq!(
        actual.column("date").unwrap().i32().unwrap().get(0),
        Some(0)
    );
    let entity = actual
        .column("entity")
        .unwrap()
        .i32()
        .unwrap()
        .get(0)
        .unwrap();
    let expected = query
        .collect_with_engine(Engine::InMemory)
        .unwrap()
        .unwrap_single()
        .sort(["date", "entity"], Default::default())
        .unwrap()
        .slice(entity as i64, 1);
    assert!(
        actual
            .columns()
            .iter()
            .zip(expected.columns())
            .all(|(a, b)| a.equals_missing(b))
    );
}

#[cfg(feature = "dtype-date")]
#[test]
fn sorted_prefix_logical_date_preserved() {
    let mut df = fixture();
    df.with_column(df.column("date").unwrap().cast(&DataType::Date).unwrap())
        .unwrap();
    let query = marked(df)
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, true);
    assert_equal(query);
}

#[test]
fn sorted_prefix_memory_fallback_resumes_after_completed_output() {
    if std::env::var("SORTED_PREFIX_MEMORY_CHILD").is_err() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sorted_prefix_memory_fallback_resumes_after_completed_output",
                "--nocapture",
            ])
            .env("SORTED_PREFIX_MEMORY_CHILD", "1")
            .env("POLARS_OVERRIDE_TOTAL_MEMORY_MB", "1")
            .env("POLARS_MAX_THREADS", "4")
            .env("POLARS_IDEAL_MORSEL_SIZE", "128")
            .env("POLARS_VERBOSE", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("falling back to hash: memory budget")
        );
        return;
    }
    let n = 12_003;
    let df = df!["date" => (0..n).map(|i| if i<100 {0} else {1}).collect::<Vec<_>>(),
        "entity" => (0..n).map(|i|i%17).collect::<Vec<_>>(),
        "v" => (0..n).map(|i| if i%5==0 {None} else {Some((i%19) as f64)}).collect::<Vec<_>>()]
    .unwrap();
    let source = marked(df);
    let query = source
        .clone()
        .group_by([col("date"), col("entity")])
        .agg(aggs());
    prefix_plan(&query, true);
    for _ in 0..3 {
        assert_equal(query.clone());
    }
    let other = source
        .group_by([col("date"), col("entity")])
        .agg([col("v").first().alias("first")]);
    let joined = query
        .clone()
        .join(
            other,
            [col("date"), col("entity")],
            [col("date"), col("entity")],
            JoinArgs::new(JoinType::Inner),
        )
        .unwrap();
    assert_equal(joined);
    assert_eq!(
        query
            .limit(1)
            .collect_with_engine(Engine::Streaming)
            .unwrap()
            .unwrap_single()
            .height(),
        1
    );
    // A failing fused expression in the replayed tail must reach the caller,
    // including closing the other sink pipelines rather than waiting forever.
    let df = df!["date" => vec![0i32; 12_003],
        "entity" => (0..12_003).map(|i| i % 17).collect::<Vec<_>>(),
        "text" => (0..12_003).map(|i| if i < 8000 { "1" } else { "invalid" }).collect::<Vec<_>>()]
    .unwrap();
    let failing = marked(df)
        .group_by([col("date"), col("entity")])
        .agg([col("text").strict_cast(DataType::Int32).sum()]);
    prefix_plan(&failing, true);
    let error = failing
        .collect_with_engine(Engine::Streaming)
        .err()
        .expect("strict cast must fail");
    assert!(error.to_string().contains("invalid"), "{error}");
}

#[test]
fn sorted_prefix_concurrent_queries_with_one_worker() {
    if std::env::var("SORTED_PREFIX_CONCURRENT_CHILD").is_err() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sorted_prefix_concurrent_queries_with_one_worker",
            ])
            .env("SORTED_PREFIX_CONCURRENT_CHILD", "1")
            .env("POLARS_MAX_THREADS", "1")
            .env("POLARS_IDEAL_MORSEL_SIZE", "17")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() > deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("concurrent prefix queries failed to finish with one worker");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let threads:Vec<_> = (0..8).map(|_| {
        let barrier=barrier.clone();
        std::thread::spawn(move || {
            let df=df!["date"=>(0..4096).map(|i|i/64).collect::<Vec<_>>(),
                "entity"=>(0..4096).map(|i|i%5).collect::<Vec<_>>(),
                "v"=>(0..4096).map(|i|if i%7==0 {None} else {Some((i%17) as f64)}).collect::<Vec<_>>()].unwrap();
            let query=marked(df).group_by([col("date"),col("entity")]).agg(aggs());
            barrier.wait();
            for _ in 0..3 { assert_equal(query.clone()); }
        })
    }).collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[cfg(feature = "parquet")]
#[test]
fn sorted_prefix_preserves_read_ahead_across_join_phases() {
    // A downstream sampling join can stop this node while the ordered upstream
    // join has already read further morsels. They must survive the phase change.
    if std::env::var("SORTED_PREFIX_JOIN_PHASE_CHILD").is_err() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sorted_prefix_preserves_read_ahead_across_join_phases",
            ])
            .env("SORTED_PREFIX_JOIN_PHASE_CHILD", "1")
            .env("POLARS_MAX_THREADS", "4")
            .env("POLARS_IDEAL_MORSEL_SIZE", "100000")
            .env("POLARS_JOIN_SAMPLE_LIMIT", "10000000")
            .env_remove("POLARS_OOC_MEMORY_BUDGET_MB")
            .env_remove("POLARS_OOC_MEMORY_BUDGET_FRACTION")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if std::time::Instant::now() > deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("prefix aggregation did not resume after the sampling join paused");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use polars_defs::join::MaintainOrderJoin;
    use polars_io::prelude::*;
    use polars_utils::pl_path::PlRefPath;

    const DATES: i32 = 400;
    const ENTITIES: i32 = 4000;
    const N: i32 = DATES * ENTITIES * 2;
    let path = std::env::temp_dir().join(format!(
        "polars-prefix-join-phases-{}.parquet",
        std::process::id()
    ));
    let mut df = df![
        "date" => (0..N).map(|i| i / (ENTITIES * 2)).collect::<Vec<_>>(),
        "raw_id" => (0..N).map(|i| (i % ENTITIES * 37) % ENTITIES).collect::<Vec<_>>(),
        "v" => (0..N).map(|i| (i % 101) as f64).collect::<Vec<_>>()
    ]
    .unwrap();
    ParquetWriter::new(std::fs::File::create(&path).unwrap())
        .with_row_group_size(Some(65536))
        .finish(&mut df)
        .unwrap();
    drop(df);
    let source =
        LazyFrame::scan_parquet(PlRefPath::new(path.to_str().unwrap()), Default::default())
            .unwrap();
    let mapping = df!["raw_id" => (0..ENTITIES).collect::<Vec<_>>(),
        "entity_id" => (0..ENTITIES).map(|i| (i * 17) % ENTITIES).collect::<Vec<_>>()]
    .unwrap()
    .lazy();
    let master = df!["entity_id" => (0..ENTITIES).collect::<Vec<_>>(),
        "category_id" => (0..ENTITIES).map(|i| (i * 37 % ENTITIES) / 4).collect::<Vec<_>>()]
    .unwrap()
    .lazy();
    let mut args = JoinArgs::new(JoinType::Left);
    args.maintain_order = MaintainOrderJoin::Left;
    let joined = source
        .join(mapping, [col("raw_id")], [col("raw_id")], args)
        .unwrap();
    let joined = joined.with_column(col("date").set_sorted_flag(AExprSorted {
        descending: Some(false),
        nulls_last: Some(false),
    }));
    let pipeline = |prefix| {
        let keys = if prefix {
            [col("date"), col("entity_id")]
        } else {
            [col("entity_id"), col("date")]
        };
        joined
            .clone()
            .group_by(keys)
            .agg([
                col("v").mean().alias("mean"),
                col("v").count().alias("count"),
            ])
            .join(
                master.clone(),
                [col("entity_id")],
                [col("entity_id")],
                JoinArgs::new(JoinType::Left),
            )
            .unwrap()
            .group_by([col("date"), col("category_id")])
            .agg([col("mean").mean(), col("count").sum()])
    };
    let prefix = pipeline(true);
    prefix_plan(&prefix, true);
    let hash = pipeline(false);
    prefix_plan(&hash, false);
    let expected = hash
        .collect_with_engine(Engine::Streaming)
        .unwrap()
        .unwrap_single()
        .sort(["date", "category_id"], Default::default())
        .unwrap();
    assert_eq!(expected.height(), (DATES * ENTITIES / 4) as usize);
    for _ in 0..3 {
        let actual = prefix
            .clone()
            .collect_with_engine(Engine::Streaming)
            .unwrap()
            .unwrap_single()
            .sort(["date", "category_id"], Default::default())
            .unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert!(
            actual
                .columns()
                .iter()
                .zip(expected.columns())
                .all(|(a, b)| a.equals_missing(b))
        );
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn sorted_prefix_invalid_order_errors_across_morsels_and_after_fallback() {
    if let Ok(mode) = std::env::var("SORTED_PREFIX_ORDER_CHILD") {
        let df = if mode.starts_with("fallback") {
            let n = 20_000;
            df!["date" => (0..n).map(|i| if i < 512 {0} else if i == n-1 {if mode == "fallback_valid" {2} else {0}} else {1}).collect::<Vec<_>>(),
                "entity" => (0..n).collect::<Vec<_>>(), "v" => (0..n).map(|i| i as f64).collect::<Vec<_>>()].unwrap()
        } else {
            df!["date" => [0,0,1,1,2,2,0,0], "entity" => [1,0,1,0,1,0,1,0], "v" => [1.;8]].unwrap()
        };
        let query = marked(df)
            .group_by([col("date"), col("entity")])
            .agg([col("v").mean(), col("v").count().alias("count")]);
        prefix_plan(&query, true);
        if mode == "fallback_valid" {
            assert_equal(query);
            return;
        }
        let error = query
            .collect_with_engine(Engine::Streaming)
            .err()
            .expect("invalid date order must fail");
        assert!(
            error
                .to_string()
                .contains("violates the declared sorted prefix order"),
            "{error}"
        );
        return;
    }
    for (mode, morsel) in [
        ("prefix", "2"),
        ("fallback", "128"),
        ("fallback_valid", "128"),
    ] {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "sorted_prefix_invalid_order_errors_across_morsels_and_after_fallback",
                "--nocapture",
            ])
            .env("SORTED_PREFIX_ORDER_CHILD", mode)
            .env("POLARS_MAX_THREADS", "1")
            .env("POLARS_IDEAL_MORSEL_SIZE", morsel)
            .env("POLARS_VERBOSE", "1")
            .env_remove("POLARS_OOC_MEMORY_BUDGET_FRACTION")
            .env_remove("POLARS_OOC_MEMORY_BUDGET_MB");
        if mode.starts_with("fallback") {
            command.env("POLARS_OOC_MEMORY_BUDGET_MB", "1");
        }
        let child = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success(),
            "{}\n{stderr}",
            String::from_utf8_lossy(&child.stdout)
        );
        if mode.starts_with("fallback") {
            assert!(
                stderr.contains("falling back to hash: memory budget"),
                "{stderr}"
            );
            assert!(
                stderr.contains("transferring live prefix reductions"),
                "{stderr}"
            );
        }
    }
}

#[test]
fn sorted_prefix_composite_order_metadata_survives_lowering() {
    let df = df!["date"=>[0,0,0,0,1,1,1,1], "part"=>["a","b","a","b","a","b","a","b"],
        "entity"=>[1,1,0,0,1,1,0,0], "v"=>[1.,2.,3.,4.,5.,6.,7.,8.]]
    .unwrap();
    let query = df
        .lazy()
        .sort(
            ["date", "part"],
            SortMultipleOptions::default()
                .with_order_descending_multi([false, true])
                .with_maintain_order(true),
        )
        .with_row_index("row", None)
        .group_by([col("date"), col("part"), col("entity")])
        .agg([col("v").sum(), col("row").sum().alias("row_sum")]);
    prefix_plan(&query, true);
    assert!(
        query
            .to_dot_streaming_phys(true)
            .unwrap()
            .contains("prefix length: 2")
    );
    let actual = query
        .clone()
        .collect_with_engine(Engine::Streaming)
        .unwrap()
        .unwrap_single()
        .sort(["date", "part", "entity"], Default::default())
        .unwrap();
    let expected = query
        .collect_with_engine(Engine::InMemory)
        .unwrap()
        .unwrap_single()
        .sort(["date", "part", "entity"], Default::default())
        .unwrap();
    assert_eq!(actual.schema(), expected.schema());
    assert!(
        actual
            .columns()
            .iter()
            .zip(expected.columns())
            .all(|(a, b)| a.equals_missing(b))
    );
}

#[test]
fn sorted_prefix_declared_direction_and_null_position_are_checked() {
    for (dates, descending, nulls_last, valid) in [
        (vec![Some(3), Some(2), Some(1)], true, false, true),
        (vec![Some(1), Some(2), Some(3)], true, false, false),
        (vec![Some(3), Some(2), None], true, true, true),
        (vec![None, Some(3), Some(2)], true, true, false),
        (vec![None, Some(1), Some(2)], false, false, true),
        (vec![Some(1), Some(2), None], false, false, false),
    ] {
        let df = df!["date"=>dates,"entity"=>[1,0,1],"v"=>[1.,2.,3.]].unwrap();
        let query = df
            .lazy()
            .with_column(col("date").set_sorted_flag(AExprSorted {
                descending: Some(descending),
                nulls_last: Some(nulls_last),
            }))
            .group_by([col("date"), col("entity")])
            .agg(aggs());
        prefix_plan(&query, true);
        if valid {
            assert_equal(query);
        } else {
            let error = query
                .collect_with_engine(Engine::Streaming)
                .err()
                .expect("declared order must be checked");
            assert!(
                error
                    .to_string()
                    .contains("violates the declared sorted prefix order"),
                "{error}"
            );
        }
    }
}
