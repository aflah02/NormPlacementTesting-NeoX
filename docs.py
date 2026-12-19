"""Regenerate the three changed argument entries and check validation boundaries."""
from pathlib import Path

from configs.gen_docs import get_docs, to_md
from megatron.neox_arguments import NeoXArgs, neox_args

args = get_docs(neox_args)["NeoXArgsModel"]["attributes"]
doc = Path("configs/neox_arguments.md").read_text()
for name in ("norm_placement", "sandwich_norm_depth_init", "final_norm"):
    md = to_md({"Model": {"doc": "", "attributes": {name: args[name]}}})
    entry = md[md.index(f"- **{name}**"):].rstrip()
    header = f"- **{name}**:"
    committed = doc.split(header, 1)[1].split("\n- **", 1)[0].strip()
    generated = entry.removeprefix(header).strip()
    committed_type, committed_description = committed.split("\n", 1)
    generated_type, generated_description = generated.split("\n", 1)
    print("DOC_TYPE", name, "generated", generated_type, "committed", committed_type, flush=True)
    assert committed_description.strip() == generated_description.strip(), (name, committed, generated)
    print("DOCUMENTED_DEFAULT_AND_DESCRIPTION_MATCH", name)

base = dict(global_num_gpus=1, num_layers=2, hidden_size=32, num_attention_heads=4,
            max_position_embeddings=16, seq_length=8, train_micro_batch_size_per_gpu=1,
            norm="rmsnorm", te_layernorm_mlp=False, lr=1e-3)
cases = [
    (dict(norm_placement="sandwich_norm_inside_residual", te_mha=True), "te_mha"),
    (dict(norm_placement="sandwich_norm_outside_residual", te_mha=True), "te_mha"),
    (dict(norm_placement="post_norm_inside_residual", gpt_j_residual=True,
          te_columnparallel=True), "te_columnparallel"),
    (dict(norm_placement="post_norm_outside_residual", global_num_gpus=2, model_parallel_size=2,
          sequence_parallel=True, moe_num_experts=2), "sequence_parallel=False"),
]
for changes, expected in cases:
    try:
        NeoXArgs.from_dict(base | changes)
    except ValueError as exc:
        assert expected in str(exc), str(exc)
        print("CONFIG_REJECTED", changes, str(exc))
    else:
        raise AssertionError(changes)
