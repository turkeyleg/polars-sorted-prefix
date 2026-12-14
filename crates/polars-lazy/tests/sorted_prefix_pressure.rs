//! Actual spilling with the allocator used by the Python runtime.
#![cfg(all(feature = "streaming", feature = "parquet", feature = "dot_diagram"))]
use polars_core::prelude::*;
use polars_io::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::prelude::AExprSorted;
use polars_utils::pl_path::PlRefPath;

#[global_allocator]
static ALLOC: polars_ooc::Allocator = polars_ooc::Allocator;

#[test]
fn sorted_prefix_budgets_fallback_actually_spill() {
    if std::env::var("SORTED_PREFIX_PRESSURE_CHILD").is_err() {
        for budget in ["default", "megabytes", "fraction"] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--exact",
                    "sorted_prefix_budgets_fallback_actually_spill",
                    "--nocapture",
                ])
                .env("SORTED_PREFIX_PRESSURE_CHILD", "1")
                .env("POLARS_OVERRIDE_TOTAL_MEMORY_MB", "16")
                .env_remove("POLARS_OOC_MEMORY_BUDGET_MB")
                .env_remove("POLARS_OOC_MEMORY_BUDGET_FRACTION")
                .env("POLARS_MAX_THREADS", "4")
                .env("POLARS_IDEAL_MORSEL_SIZE", "8192")
                .env("POLARS_VERBOSE", "1")
                .env("POLARS_OOC_LOG_METRICS", "1");
            match budget {
                "megabytes" => {
                    command.env("POLARS_OOC_MEMORY_BUDGET_MB", "12");
                },
                "fraction" => {
                    command.env("POLARS_OOC_MEMORY_BUDGET_FRACTION", "0.5");
                },
                _ => {},
            }
            let child = command.output().unwrap();
            let stderr = String::from_utf8_lossy(&child.stderr);
            assert!(
                child.status.success(),
                "budget={budget}: {}\n{stderr}",
                String::from_utf8_lossy(&child.stdout)
            );
            assert!(stderr.contains("falling back to hash:"), "{stderr}");
            assert!(
                stderr.contains("transferring live prefix reductions"),
                "{stderr}"
            );
            let spilled = stderr
                .lines()
                .filter(|line| line.starts_with("prefetch_stats(group-by"))
                .filter_map(|line| line.split("file_mb(written=").nth(1))
                .filter_map(|s| s.split(',').next()?.parse::<f64>().ok())
                .sum::<f64>();
            assert!(
                spilled > 0.0,
                "no group-by spill writes for {budget}:\n{stderr}"
            );
            println!("{budget} budget group-by spill writes: {spilled:.1} MiB");
        }
        return;
    }
    const N: i32 = 1_000_000;
    let path = std::env::temp_dir().join(format!(
        "polars-sorted-prefix-pressure-{}.parquet",
        std::process::id()
    ));
    {
        let mut df =
            df!["date"=>vec![0i32;N as usize], "entity"=>(0..N).map(|i| ((i as i64 * 104729 % N as i64) / 2) as i32).collect::<Vec<_>>(),
            "v"=>(0..N).map(|i| { let p = i as i64 * 104729 % N as i64; if p%5==0 {None} else {Some((p%31) as f64)} }).collect::<Vec<_>>()]
            .unwrap();
        ParquetWriter::new(std::fs::File::create(&path).unwrap())
            .with_row_group_size(Some(8192))
            .finish(&mut df)
            .unwrap();
    }
    let query = LazyFrame::scan_parquet(PlRefPath::new(path.to_str().unwrap()), Default::default())
        .unwrap()
        .with_column(col("date").set_sorted_flag(AExprSorted {
            descending: Some(false),
            nulls_last: Some(false),
        }))
        .group_by([col("date"), col("entity")])
        .agg([
            col("v").mean().alias("mean"),
            col("v").count().alias("count"),
        ]);
    assert!(
        query
            .to_dot_streaming_phys(true)
            .unwrap()
            .contains("sorted-prefix-group-by")
    );
    let output = query
        .collect_with_engine(Engine::Streaming)
        .unwrap()
        .unwrap_single();
    assert_eq!(output.height(), N as usize / 2);
    let entity = output.column("entity").unwrap().i32().unwrap();
    let mean = output.column("mean").unwrap().f64().unwrap();
    let count = output.column("count").unwrap().u32().unwrap();
    let mut seen = vec![false; N as usize / 2];
    for row in 0..output.height() {
        let id = entity.get(row).unwrap();
        assert!(!seen[id as usize]);
        seen[id as usize] = true;
        let values = [2 * id, 2 * id + 1]
            .into_iter()
            .filter(|i| i % 5 != 0)
            .map(|i| (i % 31) as f64)
            .collect::<Vec<_>>();
        assert_eq!(count.get(row), Some(values.len() as u32));
        assert_eq!(
            mean.get(row),
            Some(values.iter().sum::<f64>() / values.len() as f64)
        );
    }
    std::fs::remove_file(path).unwrap();
    polars_ooc::flush_ooc_cleanup();
}
