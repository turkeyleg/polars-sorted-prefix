//! Validate the leading-key contract before finalized prefixes can escape.
use std::cmp::Ordering;

use polars_core::chunked_array::ops::row_encode::_get_rows_encoded;
use polars_core::prelude::*;
use polars_plan::prelude::AExprSorted;

struct ColumnOrder {
    options: Vec<(bool, bool)>,
    possible: u8,
    last: Vec<Option<Vec<u8>>>,
}

pub(super) struct PrefixOrderValidator {
    columns: Vec<ColumnOrder>,
    has_last: bool,
}

impl PrefixOrderValidator {
    pub(super) fn new(order: Vec<AExprSorted>) -> Self {
        let columns = order
            .into_iter()
            .map(|order| {
                let options: Vec<_> = [false, true]
                    .into_iter()
                    .filter(|&desc| order.descending.is_none_or(|declared| declared == desc))
                    .flat_map(|desc| {
                        [false, true]
                            .into_iter()
                            .filter(move |&nulls_last| {
                                order
                                    .nulls_last
                                    .is_none_or(|declared| declared == nulls_last)
                            })
                            .map(move |nulls_last| (desc, nulls_last))
                    })
                    .collect();
                ColumnOrder {
                    possible: (1 << options.len()) - 1,
                    last: vec![None; options.len()],
                    options,
                }
            })
            .collect();
        Self {
            columns,
            has_last: false,
        }
    }

    pub(super) fn validate(&mut self, keys: &DataFrame, boundaries: &[usize]) -> PolarsResult<()> {
        if boundaries.is_empty() {
            return Ok(());
        }
        let starts: Vec<IdxSize> = std::iter::once(0)
            .chain(boundaries.iter().copied().take(boundaries.len() - 1))
            .map(|i| i as IdxSize)
            .collect();
        // Encode run representatives, not every input row. Use the same ordered
        // encoding as sorting, including nested nulls, NaNs and signed zero.
        // Unspecified contract fields retain every consistent ordering until
        // observations rule it out; declared fields are never inferred or changed.
        let encoded = keys.columns()[..self.columns.len()]
            .iter()
            .zip(&self.columns)
            .map(|(column, order)| {
                let representatives = column.take_slice(&starts)?;
                order
                    .options
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| order.possible & (1 << i) != 0)
                    .map(|(i, &(desc, nulls_last))| {
                        Ok((
                            i,
                            _get_rows_encoded(
                                std::slice::from_ref(&representatives),
                                &[desc],
                                &[nulls_last],
                            )?,
                        ))
                    })
                    .collect::<PolarsResult<Vec<_>>>()
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        for run in 0..starts.len() {
            if run == 0 && !self.has_last {
                continue;
            }
            for (i, (order, encodings)) in self.columns.iter_mut().zip(&encoded).enumerate() {
                let mut differs = false;
                for (option, rows) in encodings {
                    if order.possible & (1 << option) == 0 {
                        continue;
                    }
                    let previous = if run == 0 {
                        order.last[*option].as_deref().unwrap()
                    } else {
                        rows.value(run - 1)
                    };
                    match previous.cmp(rows.value(run)) {
                        Ordering::Equal => {},
                        Ordering::Less => {
                            differs = true;
                        },
                        Ordering::Greater => {
                            differs = true;
                            order.possible &= !(1 << option);
                        },
                    }
                }
                polars_ensure!(order.possible != 0, InvalidOperation:
                    "sorted-prefix-group-by: input violates the declared sorted prefix order at key {} (run {}); check sortedness assertions",
                    i + 1, run);
                // Following columns are ordered only within equal leading keys.
                if differs {
                    break;
                }
            }
        }
        let last = starts.len() - 1;
        for (order, encodings) in self.columns.iter_mut().zip(&encoded) {
            for (option, rows) in encodings {
                if order.possible & (1 << option) != 0 {
                    order.last[*option] = Some(rows.value(last).to_vec());
                } else {
                    order.last[*option] = None;
                }
            }
        }
        self.has_last = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn order(descending: Option<bool>, nulls_last: Option<bool>) -> AExprSorted {
        AExprSorted {
            descending,
            nulls_last,
        }
    }
    fn check(df: DataFrame, order: Vec<AExprSorted>, valid: bool) {
        for batch in 1..=df.height().max(1) {
            let mut validator = PrefixOrderValidator::new(order.clone());
            let mut result = Ok(());
            for offset in (0..df.height()).step_by(batch) {
                let part = df.slice(offset as i64, batch);
                result = validator.validate(&part, &(1..=part.height()).collect::<Vec<_>>());
                if result.is_err() {
                    break;
                }
            }
            assert_eq!(result.is_ok(), valid, "batch={batch}: {result:?}");
            if let Err(error) = result {
                assert!(
                    error
                        .to_string()
                        .contains("violates the declared sorted prefix order")
                );
            }
        }
    }
    #[test]
    fn prefix_order_ascending_descending_and_repeated_runs() {
        check(
            df!["key" => [0,0,1,1,2]].unwrap(),
            vec![order(Some(false), Some(false))],
            true,
        );
        check(
            df!["key" => [2,2,1,0]].unwrap(),
            vec![order(Some(true), Some(false))],
            true,
        );
        check(
            df!["key" => [0,1,0]].unwrap(),
            vec![order(Some(false), None)],
            false,
        );
        check(
            df!["key" => [2,1,2]].unwrap(),
            vec![order(Some(true), None)],
            false,
        );
        check(
            df!["key" => Vec::<i32>::new()].unwrap(),
            vec![order(Some(false), None)],
            true,
        );
    }
    #[test]
    fn prefix_order_nulls_and_unknown_contract_fields() {
        check(
            df!["key" => [None,None,Some(0),Some(1)]].unwrap(),
            vec![order(Some(false), Some(false))],
            true,
        );
        check(
            df!["key" => [Some(2),Some(1),None,None]].unwrap(),
            vec![order(Some(true), Some(true))],
            true,
        );
        check(
            df!["key" => [Some(0),None,Some(1)]].unwrap(),
            vec![order(Some(false), None)],
            false,
        );
        check(
            df!["key" => [None,Some(1),None]].unwrap(),
            vec![order(None, None)],
            false,
        );
        check(
            df!["key" => [Some(3),Some(2),Some(1),None]].unwrap(),
            vec![order(None, None)],
            true,
        );
        check(
            df!["key" => [None,Some(1)]].unwrap(),
            vec![order(Some(false), Some(true))],
            false,
        );
        check(
            df!["key" => [Some(1),None]].unwrap(),
            vec![order(Some(false), Some(false))],
            false,
        );
    }
    #[test]
    fn prefix_order_lexicographic_strings_nan_and_signed_zero() {
        let order = vec![
            order(Some(false), Some(false)),
            order(Some(true), Some(true)),
        ];
        check(
            df!["day" => [0,0,1,1], "part" => ["b","a","z","a"]].unwrap(),
            order.clone(),
            true,
        );
        check(
            df!["day" => [0,0,1,1], "part" => ["b","a","a","z"]].unwrap(),
            order,
            false,
        );
        check(
            df!["key" => [-0.0,0.0,1.0,f64::NAN,-f64::NAN]].unwrap(),
            vec![super::tests::order(Some(false), None)],
            true,
        );
        check(
            df!["key" => [f64::NAN,1.0,0.0,-0.0]].unwrap(),
            vec![super::tests::order(Some(true), None)],
            true,
        );
        check(
            df!["key" => [f64::NAN,1.0]].unwrap(),
            vec![super::tests::order(Some(false), None)],
            false,
        );
    }
    #[test]
    fn prefix_order_nested_keys() {
        let a = Series::new("".into(), [1i32]);
        let b = Series::new("".into(), [2i32]);
        check(
            df!["key" => [a.clone(),b.clone()]].unwrap(),
            vec![order(Some(false), None)],
            true,
        );
        check(
            df!["key" => [b,a]].unwrap(),
            vec![order(Some(false), None)],
            false,
        );
    }
    #[test]
    fn prefix_order_nested_nulls_match_native_sort() {
        let df = df!["key" => [
            Series::new("".into(),[None,Some(1i32)]),
            Series::new("".into(),[Some(1i32),None]),
            Series::new("".into(),[Some(2i32),Some(0)])]]
        .unwrap();
        for desc in [false, true] {
            for nulls_last in [false, true] {
                let sorted = df
                    .clone()
                    .sort(
                        ["key"],
                        SortMultipleOptions::default()
                            .with_order_descending(desc)
                            .with_nulls_last(nulls_last),
                    )
                    .unwrap();
                check(
                    sorted.clone(),
                    vec![order(Some(desc), Some(nulls_last))],
                    true,
                );
                check(sorted, vec![order(Some(desc), None)], true);
            }
        }
    }
}
