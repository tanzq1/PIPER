# Run PIPER

## 1. Install

With Git and Python 3.11 on Linux, run:

```bash
git clone --branch master https://github.com/tanzq1/PIPER.git
cd PIPER
python3.11 -m venv "$HOME/.virtualenvs/piper"
source "$HOME/.virtualenvs/piper/bin/activate"
python -m pip install numpy==2.4.6 pandas==3.1.0 torch==2.5.1 onnxruntime==1.20.1 pymoo==0.6.1.5
```

## 2. Prepare a query plan

Start with [examples/tpch-q5-plan.csv](examples/tpch-q5-plan.csv). This TPC-H Q5 instance was planned at query DOP 64. Its 22 nodes scan six tables, join them, aggregate revenue by nation, and sort the result. For example, node 6 is a hash join whose two inputs are nodes 7 and 16. To use your own plan, copy the example and replace the rows:

```bash
cp examples/tpch-q5-plan.csv my-plan.csv
```

Supply a UTF-8, **semicolon-separated CSV** with a header and one row per physical plan node. It can contain multiple queries. Supply one rooted plan tree per `query_id`. A plan uses one `query_dop` value throughout.

| Required column | Value |
| --- | --- |
| `query_id`, `plan_id` | Nonnegative integer query and node IDs. Node IDs are unique within each query. |
| `child_plan` | Child node IDs in input order, separated by commas (e.g., `3,7` for a join). Leave empty for a leaf. |
| `operator_type` | Physical operator name as used by the operator models, e.g., `CStore Scan`. |
| `query_dop`, `dop` | Positive integer DOP used to generate the plan and DOP assigned to this node, respectively. |
| `estimate_rows`, `width` | Estimated output rows and average row width in bytes. An exchange needs a positive estimated transfer volume. |
| `up_dop`, `down_dop` | Exchange DOP fields from the plan. Use zero for non-exchange operators. |

Include operator-specific plan attributes when available, such as `filter`, `jointype`, `index_names`, and `agg_col`. Execution measurements are unnecessary.

## 3. Prediction

Set `--model-dir` to the root of your complete pretrained model bundle. Keep its directory structure intact. Selected execution-time model files are shown below:

```text
pretrained-models/tpch/
|-- operator_dop_aware/
|   |-- CStore Scan/
|   |   `-- exec_CStore_Scan.onnx
|   `-- Vector Sonic Hash Join/
|       `-- exec_Vector_Sonic_Hash_Join.onnx
`-- operator_non_dop_aware/
    `-- Vector Nest Loop/
        `-- exec_Vector_Nest_Loop.onnx
```

Operator directory names match the plan's `operator_type` exactly, including spaces. Execution-time model filenames start with `exec_`.

Run the Q5 example below. To use your own plan, replace `examples/tpch-q5-plan.csv` with your CSV path.

```bash
python scripts/main.py --algorithm dependency-guided \
  --input examples/tpch-q5-plan.csv \
  --model-dir pretrained-models/tpch \
  --sla-seconds 10 \
  --output recommendations.json
```

The command prints the recommended DOP for each stage and writes the same recommendations to the output. To view the file:

```bash
cat recommendations.json
```

For each query, `stage_dops` maps stage IDs to recommended DOPs, and `stage_plan_ids` lists the plan nodes in each stage. `sla_feasible` reports whether the **predicted** latency meets the requested SLA. This command performs offline prediction.