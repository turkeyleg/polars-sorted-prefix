//! Hash aggregation within contiguous runs of a sorted leading grouping key.
//!
//! Runs are independent jobs. Each worker owns at most one reduction table, and
//! only the last run survives between batches. Aggregate state therefore depends
//! on the largest active prefixes, rather than the total number of prefixes.
//! Unsuitable batches and large prefixes transfer to the ordinary spill-capable
//! hash operator, including the live unfinalized reduction states of the tail.
use std::collections::VecDeque;
use std::sync::Arc;

use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator};
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::*;
use polars_expr::groups::new_hash_grouper;
use polars_expr::hash_keys::HashKeys;
use polars_ops::series::rle_lengths;
use polars_plan::prelude::AExprSorted;

use super::super::compute_node_prelude::*;
use super::GroupByNode;
use super::prefix_order::PrefixOrderValidator;
use super::table::{GroupByParams, PartitionTable};
use crate::expression::StreamExpr;
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::metrics::NodeMetricsRegistry;
use crate::morsel::{SourceToken, get_ideal_morsel_size};

// Avoid paying per-prefix finalization for tiny runs, or using a serial table
// where a large prefix leaves the hash operator's pipelines idle.
const MIN_ADMISSION_ROWS: usize = 65_536;
const MIN_ROWS_PER_PREFIX: usize = 256;

fn prefix_boundaries(keys: &DataFrame, prefix_len: usize) -> PolarsResult<Vec<usize>> {
    // The union of column boundaries is precisely the tuple's run boundaries.
    // rle_lengths uses the same total equality as grouping (including null/NaN).
    let mut boundaries = Vec::new();
    let mut lengths = Vec::new();
    for col in keys.columns().iter().take(prefix_len) {
        rle_lengths(col, &mut lengths)?;
        let mut end = 0;
        boundaries.extend(lengths.iter().map(|&length| {
            end += length as usize;
            end
        }));
    }
    if prefix_len > 1 {
        boundaries.sort_unstable();
        boundaries.dedup();
    }

    Ok(boundaries)
}

struct PrefixTable {
    prefix: DataFrame,
    table: PartitionTable,
    rows: usize,
    #[cfg(test)]
    _guard: TableGuard,
}

#[cfg(test)]
#[derive(Default)]
struct TableCounts {
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
struct TableGuard(Arc<TableCounts>);

#[cfg(test)]
impl TableGuard {
    fn new(counts: &Arc<TableCounts>) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let live = counts.live.fetch_add(1, Relaxed) + 1;
        counts.peak.fetch_max(live, Relaxed);
        Self(counts.clone())
    }
}

#[cfg(test)]
impl Drop for TableGuard {
    fn drop(&mut self) {
        self.0
            .live
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl PrefixTable {
    fn finish(mut self) -> PolarsResult<DataFrame> {
        let out = self.table.finish()?;
        let columns = self
            .prefix
            .columns()
            .iter()
            .map(|c| c.new_from_index(0, out.height()))
            .chain(out.columns().iter().cloned())
            .collect();
        DataFrame::new(out.height(), columns)
    }
}

struct PrefixJobs {
    params: Arc<GroupByParams>,
    prefix_len: usize,
    workers: usize,
    random_state: PlRandomState,
    payload_names: Vec<PlSmallStr>,
    carry: Option<PrefixTable>,
    #[cfg(test)]
    table_counts: Arc<TableCounts>,
}

struct Job {
    start: usize,
    length: usize,
    table: Option<PrefixTable>,
    output: Option<DataFrame>,
    tail: bool,
}

struct PrefixWork {
    jobs: Vec<Job>,
    prefix: DataFrame,
    suffix: DataFrame,
    payload: DataFrame,
    params: Arc<GroupByParams>,
    random_state: PlRandomState,
    #[cfg(test)]
    table_counts: Arc<TableCounts>,
}

impl PrefixWork {
    fn run(mut self) -> PolarsResult<Vec<Job>> {
        let prefix = &self.prefix;
        let suffix = &self.suffix;
        let payload = &self.payload;
        let params = &self.params;
        let random_state = &self.random_state;
        #[cfg(test)]
        let table_counts = &self.table_counts;
        for job in &mut self.jobs {
            let mut table = job.table.take().unwrap_or_else(|| PrefixTable {
                // Scalar copies avoid retaining the entire input batch's buffers.
                prefix: DataFrame::new(
                    1,
                    prefix
                        .columns()
                        .iter()
                        .map(|c| c.new_from_index(job.start, 1))
                        .collect(),
                )
                .unwrap(),
                table: PartitionTable::new(params.clone(), 0),
                rows: 0,
                #[cfg(test)]
                _guard: TableGuard::new(table_counts),
            });
            let keys = suffix.slice(job.start as i64, job.length);
            let mut frame = payload.slice(job.start as i64, job.length);
            // GroupedReduction subset updates require single-chunk inputs.
            frame.rechunk_mut();
            table.table.add_rows(
                0,
                &FrameWithKeys {
                    frame,
                    keys: HashKeys::from_df(&keys, random_state.clone(), true, false),
                    mask: None,
                },
                None,
            )?;
            table.rows += job.length;
            if job.tail {
                job.table = Some(table);
            } else {
                job.output = Some(table.finish()?);
            }
        }
        Ok(self.jobs)
    }
}

impl PrefixJobs {
    fn new(
        mut params: GroupByParams,
        prefix_len: usize,
        workers: usize,
        random_state: PlRandomState,
    ) -> Self {
        assert!(prefix_len > 0 && prefix_len < params.key_schema.len());
        assert!(workers > 0 && !params.has_order_sensitive_agg);
        params.key_schema = Arc::new(Schema::from_iter(
            params
                .key_schema
                .iter()
                .skip(prefix_len)
                .map(|(n, d)| (n.clone(), d.clone())),
        ));
        params.output_schema = Arc::new(Schema::from_iter(
            params
                .output_schema
                .iter()
                .skip(prefix_len)
                .map(|(n, d)| (n.clone(), d.clone())),
        ));
        params.grouper = new_hash_grouper(params.key_schema.clone());
        let mut payload_names = Vec::new();
        for name in params.grouped_reduction_cols.iter().flatten() {
            if !payload_names.contains(name) {
                payload_names.push(name.clone());
            }
        }
        Self {
            params: Arc::new(params),
            prefix_len,
            workers,
            random_state,
            payload_names,
            carry: None,
            #[cfg(test)]
            table_counts: Arc::default(),
        }
    }

    #[cfg(test)]
    async fn push(
        &mut self,
        df: &DataFrame,
        keys: &DataFrame,
        metrics: Option<&TaskMetricAggregator>,
    ) -> PolarsResult<Vec<DataFrame>> {
        let boundaries = prefix_boundaries(keys, self.prefix_len)?;
        self.push_with_boundaries(df, keys, &boundaries, metrics)
            .await
    }

    async fn push_with_boundaries(
        &mut self,
        df: &DataFrame,
        keys: &DataFrame,
        boundaries: &[usize],
        metrics: Option<&TaskMetricAggregator>,
    ) -> PolarsResult<Vec<DataFrame>> {
        if df.height() == 0 {
            return Ok(Vec::new());
        }
        let prefix = DataFrame::new(keys.height(), keys.columns()[..self.prefix_len].to_vec())?;
        let suffix = DataFrame::new(keys.height(), keys.columns()[self.prefix_len..].to_vec())?;
        let mut output = Vec::new();
        if self.carry.as_ref().is_some_and(|carry| {
            !carry
                .prefix
                .columns()
                .iter()
                .zip(prefix.columns())
                .all(|(a, b)| a.equals_missing(&b.slice(0, 1)))
        }) {
            output.push(self.carry.take().unwrap().finish()?);
        }
        let payload = DataFrame::new(
            df.height(),
            self.payload_names
                .iter()
                .map(|name| df.column(name).cloned())
                .collect::<PolarsResult<_>>()?,
        )?;
        let mut start = 0;
        let jobs: Vec<_> = boundaries
            .iter()
            .copied()
            .map(|end| {
                let job = Job {
                    start,
                    length: end - start,
                    table: if start == 0 { self.carry.take() } else { None },
                    output: None,
                    tail: end == df.height(),
                };
                start = end;
                job
            })
            .collect();
        let total_jobs = jobs.len();
        let chunk_len = total_jobs.div_ceil(self.workers);
        let mut remaining = jobs.into_iter();
        let mut handles = Vec::new();
        let mut jobs = Vec::new();
        loop {
            let chunk: Vec<_> = remaining.by_ref().take(chunk_len).collect();
            if chunk.is_empty() {
                break;
            }
            let work = PrefixWork {
                jobs: chunk,
                prefix: prefix.clone(),
                suffix: suffix.clone(),
                payload: payload.clone(),
                params: self.params.clone(),
                random_state: self.random_state.clone(),
                #[cfg(test)]
                table_counts: self.table_counts.clone(),
            };
            if self.workers == 1 || total_jobs == 1 {
                jobs.extend(work.run()?);
            } else {
                handles.push(AbortOnDropHandle::new(executor::spawn(
                    TaskPriority::High,
                    metrics,
                    async move { work.run() },
                )));
            }
        }
        for handle in handles {
            jobs.extend(handle.await?);
        }
        self.carry = jobs.last_mut().unwrap().table.take();
        output.extend(jobs.into_iter().filter_map(|job| job.output));
        Ok(output)
    }

    fn finish(&mut self) -> PolarsResult<Option<DataFrame>> {
        self.carry.take().map(PrefixTable::finish).transpose()
    }
}

pub(crate) struct SortedPrefixGroupBy {
    selectors: Vec<StreamExpr>,
    order_validator: PrefixOrderValidator,
    fallback: GroupByNode,
    fallback_active: bool,
    started: bool,
    jobs: PrefixJobs,
    output_schema: Arc<Schema>,
    input_buffer: DataFrame,
    output_buffer: DataFrame,
    pending: VecDeque<DataFrame>,
    seq: MorselSeq,
    finalized: bool,
    upstream_done: bool,
    done: bool,
}

impl SortedPrefixGroupBy {
    pub fn new(
        params: GroupByParams,
        selectors: Vec<StreamExpr>,
        prefix_order: Vec<AExprSorted>,
        random_state: PlRandomState,
        workers: usize,
        registry: NodeMetricsRegistry,
    ) -> Self {
        let fallback = GroupByNode::new(
            params.key_schema.clone(),
            vec![selectors.clone()],
            params.reductions_per_input.clone(),
            params.grouper.new_empty(),
            params.grouped_reduction_cols.clone(),
            params.payload_per_input.clone(),
            params
                .grouped_reductions
                .iter()
                .map(|r| r.new_empty())
                .collect(),
            params.output_schema.clone(),
            random_state.clone(),
            workers,
            false,
            registry,
        );
        Self {
            fallback,
            fallback_active: false,
            started: false,
            output_schema: params.output_schema.clone(),
            selectors,
            jobs: PrefixJobs::new(params, prefix_order.len(), workers, random_state),
            order_validator: PrefixOrderValidator::new(prefix_order),
            input_buffer: DataFrame::empty(),
            output_buffer: DataFrame::empty(),
            pending: VecDeque::new(),
            seq: MorselSeq::default(),
            finalized: false,
            upstream_done: false,
            done: false,
        }
    }

    fn queue_output(&mut self, df: DataFrame) -> PolarsResult<()> {
        if self.output_buffer.height() == 0 {
            self.output_buffer = df;
        } else {
            self.output_buffer.vstack_mut_owned(df)?;
        }
        if self.output_buffer.height() >= get_ideal_morsel_size() {
            self.flush_output();
        }
        Ok(())
    }

    fn flush_output(&mut self) {
        if self.output_buffer.height() > 0 {
            let mut out = std::mem::take(&mut self.output_buffer);
            out.rechunk_mut();
            self.pending.push_back(out);
        }
    }

    fn fallback_reason(
        &self,
        df: &DataFrame,
        keys: &DataFrame,
        tune: bool,
        ends: &[usize],
    ) -> PolarsResult<Option<&'static str>> {
        let carry_rows = self.jobs.carry.as_ref().map_or(0, |c| c.rows);
        let state_per_row = 64 + 32 * self.jobs.params.grouped_reductions.len() as u64;
        let projected = (df.height().saturating_add(carry_rows) as u64)
            .saturating_mul(state_per_row)
            .saturating_add(df.estimated_size(true) as u64)
            .saturating_add(keys.estimated_size(true) as u64);
        let budget = polars_config::config().ooc_memory_budget_bytes();
        if projected > budget / 4 || polars_ooc::estimate_memory_usage() > budget / 4 * 3 {
            return Ok(Some("memory budget"));
        }
        if tune && df.height() >= MIN_ADMISSION_ROWS {
            if ends.len() == 1
                || (self.started
                    && self.jobs.workers > 1
                    && ends.len() < self.jobs.workers.div_ceil(2))
            {
                return Ok(Some("too few independent prefixes"));
            }
            // Ignore truncated runs at both ends of the batch.
            if ends.len() >= 4
                && (ends[ends.len() - 2] - ends[0]) / (ends.len() - 2) < MIN_ROWS_PER_PREFIX
            {
                return Ok(Some("prefixes too small"));
            }
        }
        Ok(None)
    }

    async fn process_input(
        &mut self,
        state: &StreamingExecutionState,
        tune: bool,
        input_source: Option<&SourceToken>,
    ) -> PolarsResult<()> {
        if self.input_buffer.height() == 0 {
            return Ok(());
        }
        let mut df = std::mem::take(&mut self.input_buffer);
        // The native hash sink prepares its own suffix keys after handoff.
        let key_count = if self.fallback_active {
            self.jobs.prefix_len
        } else {
            self.selectors.len()
        };
        let mut columns = Vec::with_capacity(key_count);
        for selector in self.selectors.iter().take(key_count) {
            columns.push(
                selector
                    .evaluate(&df, &state.in_memory_exec_state)
                    .await?
                    .into_column(),
            );
        }
        let keys = unsafe { DataFrame::new_unchecked_with_broadcast(df.height(), columns)? };

        let boundaries = prefix_boundaries(&keys, self.jobs.prefix_len)?;
        self.order_validator.validate(&keys, &boundaries)?;
        if self.fallback_active {
            return self.fallback.add_prefix_frame(df, state).await;
        }
        let reason = self.fallback_reason(&df, &keys, tune, &boundaries)?;
        self.started = true;
        if let Some(reason) = reason {
            // Stop read-ahead before the potentially expensive state handoff.
            if let Some(source) = input_source {
                source.stop();
            }
            if polars_config::config().verbose() {
                eprintln!("[sorted-prefix-group-by]: falling back to hash: {reason}");
            }
            if let Some(carry) = self.jobs.carry.take() {
                if polars_config::config().verbose() {
                    eprintln!(
                        "[sorted-prefix-group-by]: transferring live prefix reductions to hash"
                    );
                }
                let pre_agg = carry
                    .table
                    .into_prefix_pre_agg(&carry.prefix, self.jobs.random_state.clone())?;
                self.fallback.add_prefix_pre_agg(pre_agg);
            }
            self.fallback.add_prefix_frame(df, state).await?;
            self.fallback_active = true;
            self.flush_output();
            return Ok(());
        }
        self.jobs.params.payload_per_input[0]
            .push_fused(&mut df, &state.in_memory_exec_state)
            .await?;
        for out in self
            .jobs
            .push_with_boundaries(&df, &keys, &boundaries, state.task_metrics())
            .await?
        {
            self.queue_output(out)?;
        }
        Ok(())
    }

    // Preserve unsent outputs across execution phases. A closed phase channel is
    // not upstream EOF or downstream cancellation.
    async fn send_pending(&mut self, send: &mut Option<PortSender>, source: &SourceToken) -> bool {
        if self.pending.is_empty() {
            return true;
        }
        let send = send
            .as_mut()
            .expect("pending prefix output requires an output port");
        let wg = WaitGroup::default();
        while let Some(df) = self.pending.pop_front() {
            let mut morsel = Morsel::new_unregistered(df, self.seq, source.clone());
            morsel.set_consume_token(wg.token());
            if let Err(morsel) = send.send(morsel).await {
                self.pending.push_front(morsel.into_df().await);
                return false;
            }
            self.seq = self.seq.successor();
            wg.wait().await;
            if source.stop_requested() {
                return false;
            }
        }
        true
    }
}

impl ComputeNode for SortedPrefixGroupBy {
    fn name(&self) -> &str {
        "sorted-prefix-group-by"
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        if self.fallback_active && self.pending.is_empty() {
            self.fallback.memory_usage()
        } else {
            NodeMemoryUsage::Unbounded
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        if self.fallback_active && self.pending.is_empty() {
            // Outputs from completed prefixes precede the remaining hash result.
            if matches!(self.fallback.state, super::GroupByState::Sink(_)) {
                self.fallback.set_output_seq_offset(self.seq.to_u64());
            }
            return self.fallback.update_state(recv, send, state);
        }
        self.upstream_done |= recv[0] == PortState::Done;
        if self.done || send[0] == PortState::Done || (self.finalized && self.pending.is_empty()) {
            self.done = true;
            self.jobs.carry = None;
            self.pending.clear();
            self.input_buffer = DataFrame::empty();
            self.output_buffer = DataFrame::empty();
            recv[0] = PortState::Done;
            send[0] = PortState::Done;
        } else if !self.pending.is_empty() || recv[0] == PortState::Done {
            if recv[0] != PortState::Done {
                recv[0] = PortState::Blocked;
            }
            send[0] = PortState::Ready;
        } else {
            recv.swap_with_slice(send);
        }
        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        if self.fallback_active
            && self.pending.is_empty()
            && !matches!(self.fallback.state, super::GroupByState::Sink(_))
        {
            self.fallback
                .spawn(scope, recv_ports, send_ports, state, handles);
            return;
        }
        let recv = recv_ports[0].take().map(|recv| recv.serial());
        let mut send = send_ports[0].take().map(|send| send.serial());
        handles.push(scope.spawn_task(TaskPriority::High, async move {
            let source = SourceToken::new();
            if !self.send_pending(&mut send, &source).await {
                return Ok(());
            }
            if let Some(mut recv) = recv {
                let mut input_source = None;
                let mut stopped = false;
                while let Ok(morsel) = recv.recv().await {
                    let (sf, _, token, wait) = morsel.into_inner();
                    let df = sf.into_df().await;
                    drop(wait);
                    input_source = Some(token);
                    if df.height() == 0 {
                        continue;
                    }
                    if self.input_buffer.height() == 0 {
                        self.input_buffer = df;
                    } else {
                        self.input_buffer.vstack_mut_owned(df)?;
                    }
                    if self.fallback_active {
                        // Serial receivers can already hold rows beyond the morsel
                        // that chose fallback. Drain this phase through the ordinary
                        // spillable sink before delegating its next phase.
                        if stopped {
                            input_source.as_ref().unwrap().stop();
                        }
                        self.process_input(state, false, input_source.as_ref())
                            .await?;
                        continue;
                    }
                    if stopped {
                        input_source.as_ref().unwrap().stop();
                        continue;
                    }
                    let probe_workers = if self.started { self.jobs.workers } else { 1 };
                    if self.input_buffer.height()
                        < get_ideal_morsel_size().saturating_mul(probe_workers).max(1)
                    {
                        continue;
                    }
                    self.process_input(state, true, input_source.as_ref())
                        .await?;
                    let sent = self.send_pending(&mut send, &source).await;
                    if self.fallback_active || !sent {
                        input_source.as_ref().unwrap().stop();
                        stopped = true;
                    }
                }
                // Any queued input has now been preserved. Pending outputs and a
                // partial input buffer can safely resume in the next phase.
                self.fallback.finish_prefix_replay().await?;
                if stopped {
                    return Ok(());
                }
                // A phase can end in the middle of a prefix. Reduce buffered rows
                // but retain that prefix's table until a later boundary or EOF.
                self.process_input(state, false, input_source.as_ref())
                    .await?;
                self.flush_output();
                if !self.send_pending(&mut send, &source).await
                    && let Some(token) = input_source
                {
                    token.stop();
                }
            } else if self.upstream_done && !self.finalized {
                self.process_input(state, false, None).await?;
                if self.fallback_active {
                    self.fallback.finish_prefix_replay().await?;
                    self.flush_output();
                    self.send_pending(&mut send, &source).await;
                    return Ok(());
                }
                if let Some(out) = self.jobs.finish()? {
                    self.queue_output(out)?;
                }
                self.flush_output();
                if self.pending.is_empty() {
                    self.pending
                        .push_back(DataFrame::empty_with_arc_schema(self.output_schema.clone()));
                }
                self.finalized = true;
                self.send_pending(&mut send, &source).await;
            }
            self.fallback.finish_prefix_replay().await?;
            Ok(())
        }));
    }
}

#[cfg(test)]
mod tests {
    use polars_expr::reduce::into_reduction;
    use polars_plan::prelude::*;
    use polars_utils::arena::Arena;

    use super::*;

    fn params(df: &DataFrame, names: &[&str]) -> GroupByParams {
        let key_schema = df.select(names.iter().copied()).unwrap().schema().clone();
        let mut output = (*key_schema).clone();
        output.insert("mean".into(), DataType::Float64);
        output.insert("count".into(), DataType::IDX_DTYPE);
        let mut arena = Arena::new();
        let v = arena.add(AExpr::Column("v".into()));
        let mean = arena.add(AExpr::Agg(IRAggExpr::Mean(v)));
        let count = arena.add(AExpr::Agg(IRAggExpr::Count {
            input: v,
            include_nulls: false,
        }));
        let reducers = [mean, count]
            .map(|node| {
                into_reduction(node, &mut arena, df.schema(), true)
                    .unwrap()
                    .0
            })
            .into();
        GroupByParams {
            key_schema: key_schema.clone(),
            output_schema: Arc::new(output),
            reductions_per_input: vec![vec![0, 1]],
            grouped_reduction_cols: vec![vec!["v".into()], vec!["v".into()]],
            payload_per_input: vec![],
            grouper: new_hash_grouper(key_schema),
            grouped_reductions: reducers,
            has_order_sensitive_agg: false,
        }
    }

    fn check_all_boundaries(df: DataFrame, names: &[&str], prefix_len: usize) {
        let keys = df.select(names.iter().copied()).unwrap();
        let random = PlRandomState::default();
        let mut table = PartitionTable::new(Arc::new(params(&df, names)), 0);
        let mut frame = df.clone();
        frame.rechunk_mut();
        table
            .add_rows(
                0,
                &FrameWithKeys {
                    frame,
                    keys: HashKeys::from_df(&keys, random.clone(), true, false),
                    mask: None,
                },
                None,
            )
            .unwrap();
        let expected = table
            .finish()
            .unwrap()
            .sort(names.iter().copied(), Default::default())
            .unwrap();
        for workers in [1, 2, 8] {
            for batch_len in 1..=df.height().max(1) {
                let mut jobs =
                    PrefixJobs::new(params(&df, names), prefix_len, workers, random.clone());
                let mut actual = DataFrame::empty_with_arc_schema(expected.schema().clone());
                for start in (0..df.height()).step_by(batch_len) {
                    let part = df.slice(start as i64, batch_len);
                    let keys = part.select(names.iter().copied()).unwrap();
                    for out in polars_async::ASYNC
                        .block_in_place_on(jobs.push(&part, &keys, None))
                        .unwrap()
                    {
                        actual.vstack_mut_owned(out).unwrap();
                    }
                    // Only the unfinished tail can survive a batch.
                    assert!(jobs.carry.is_some());
                    assert_eq!(
                        jobs.table_counts
                            .live
                            .load(std::sync::atomic::Ordering::Relaxed),
                        1
                    );
                    assert!(
                        jobs.table_counts
                            .peak
                            .load(std::sync::atomic::Ordering::Relaxed)
                            <= workers
                    );
                }
                if let Some(out) = jobs.finish().unwrap() {
                    actual.vstack_mut_owned(out).unwrap();
                }
                assert!(jobs.carry.is_none());
                assert_eq!(
                    jobs.table_counts
                        .live
                        .load(std::sync::atomic::Ordering::Relaxed),
                    0
                );
                assert!(jobs.finish().unwrap().is_none());
                let actual = actual
                    .sort(names.iter().copied(), Default::default())
                    .unwrap();
                assert_eq!(actual.schema(), expected.schema());
                assert!(
                    actual
                        .columns()
                        .iter()
                        .zip(expected.columns())
                        .all(|(a, b)| a.equals_missing(b)),
                    "workers={workers}, batch_len={batch_len}"
                );
            }
        }
    }

    #[test]
    fn sorted_prefix_every_batch_boundary_nulls_and_descending() {
        let df = df!["date" => [None, None, Some(2), Some(2), Some(2), Some(1), Some(1), Some(1)],
            "entity" => [Some(0), None, Some(1), Some(0), Some(1), None, Some(0), Some(0)],
            "v" => [Some(1.0), None, Some(2.0), Some(3.0), Some(4.0), None, Some(5.0), Some(7.0)]]
        .unwrap();
        check_all_boundaries(df, &["date", "entity"], 1);
    }

    #[test]
    fn sorted_prefix_multiple_keys_and_chunked_strings() {
        let mut df = df!["date" => [0, 0, 0, 0, 0], "part" => ["a", "a", "b", "b", "b"],
            "entity" => [1, 0, 1, 0, 1], "v" => [1.0, 2.0, 3.0, 4.0, 5.0]]
        .unwrap();
        df.vstack_mut_owned(
            df!["date" => [1, 1, 1], "part" => ["a", "a", "b"],
            "entity" => [1, 1, 0], "v" => [6.0, 7.0, 8.0]]
            .unwrap(),
        )
        .unwrap();
        check_all_boundaries(df, &["date", "part", "entity"], 2);
    }

    #[test]
    fn sorted_prefix_float_total_equality() {
        let df = df!["date" => [0.0, -0.0, 1.0, 1.0, f64::NAN, -f64::NAN],
            "entity" => [0, 0, 0, 0, 0, 0], "v" => [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]]
        .unwrap();
        check_all_boundaries(df, &["date", "entity"], 1);
    }

    #[test]
    fn sorted_prefix_string_and_nulls_last() {
        let df = df!["date" => [Some("a"), Some("a"), Some("b"), Some("b"), None, None],
            "entity" => [0, 1, 1, 0, 0, 0], "v" => [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]]
        .unwrap();
        check_all_boundaries(df, &["date", "entity"], 1);
    }

    #[test]
    fn sorted_prefix_empty_and_single_large_prefix() {
        let df = df!["date" => [None::<i32>; 31], "entity" => [0; 31], "v" => [None::<f64>; 31]]
            .unwrap();
        check_all_boundaries(df.head(Some(0)), &["date", "entity"], 1);
        check_all_boundaries(df, &["date", "entity"], 1);
    }
    #[test]
    fn prefix_fallback_transfers_live_reducers_without_finalizing() {
        let df = df!["date" => [0,0,0,0,1,1,1,1,1], "entity" => [0,1,0,0,1,0,1,0,1],
            "v" => [Some(1.0), None, Some(4.0), Some(10.0), Some(3.0), Some(2.0), None, Some(8.0), Some(9.0)]].unwrap();
        let random = PlRandomState::default();
        let names = ["date", "entity"];
        for split in 1..df.height() {
            let mut jobs = PrefixJobs::new(params(&df, &names), 1, 4, random.clone());
            let first = df.head(Some(split));
            let outputs = polars_async::ASYNC
                .block_in_place_on(jobs.push(&first, &first.select(names).unwrap(), None))
                .unwrap();
            let carry = jobs.carry.take().unwrap();
            let pre_agg = carry
                .table
                .into_prefix_pre_agg(&carry.prefix, random.clone())
                .unwrap();
            let mut resumed = PartitionTable::new(Arc::new(params(&df, &names)), 0);
            resumed.add_pre_agg(&pre_agg, None).unwrap();
            let mut remaining = df.slice(split as i64, df.height() - split);
            remaining.rechunk_mut();
            let keys = remaining.select(names).unwrap();
            resumed
                .add_rows(
                    0,
                    &FrameWithKeys {
                        frame: remaining,
                        keys: HashKeys::from_df(&keys, random.clone(), true, false),
                        mask: None,
                    },
                    None,
                )
                .unwrap();
            let mut actual = resumed.finish().unwrap();
            for out in outputs {
                actual.vstack_mut_owned(out).unwrap();
            }
            let mut reference = PartitionTable::new(Arc::new(params(&df, &names)), 0);
            reference
                .add_rows(
                    0,
                    &FrameWithKeys {
                        frame: df.clone(),
                        keys: HashKeys::from_df(
                            &df.select(names).unwrap(),
                            random.clone(),
                            true,
                            false,
                        ),
                        mask: None,
                    },
                    None,
                )
                .unwrap();
            let expected = reference
                .finish()
                .unwrap()
                .sort(names, Default::default())
                .unwrap();
            let actual = actual.sort(names, Default::default()).unwrap();
            assert!(
                actual
                    .columns()
                    .iter()
                    .zip(expected.columns())
                    .all(|(a, b)| a.equals_missing(b)),
                "split={split}"
            );
        }
    }
}
