"""Fit the count readout on complete frozen trajectories, including covered states.

Examples are trusted local PyTorch records: a list of dictionaries containing
`inputs` (CountLawInput), `previous` ([1,W] incoming document memory), `target`
(int or None), `document`, `call`, and `source`. Generate labels at the frozen
pre-opening read, never from the fitted action. Memory and all retained snapshot
parameters stay fixed, so other document-memory heads retain their interface.
"""

import argparse
import json
from pathlib import Path
import time

import torch

from dre.head.count import CountNetwork


def supported_examples(examples):
    """A degenerate full canvas cannot teach whether an ordinary call needs births."""
    examples = [example for example in examples
                if example["target"] is not None and example["inputs"].support() > 1]
    if not any(example["target"] == 0 for example in examples):
        raise ValueError("count fitting requires a zero-count label with room left")
    # The owner's short-fit cohort limit, not a decoder quantity.
    if len({example["document"] for example in examples}) > 3:
        raise ValueError("a count fit uses at most three documents")
    return examples


@torch.no_grad()
def count_report(model, examples):
    inputs = [example["inputs"] for example in examples]
    previous = torch.cat([example["previous"] for example in examples])
    logs, _, _ = model.read(inputs, previous)
    modes = logs.argmax(-1)
    counts = torch.arange(logs.shape[-1], dtype=logs.dtype, device=logs.device)
    expected = (logs.exp() * counts).sum(-1)
    rows = []
    for index, example in enumerate(examples):
        rows.append(dict(document=example["document"], call=example["call"], source=example["source"],
                         slots=example["inputs"].slots, target=example["target"],
                         support=example["inputs"].support(), mode=int(modes[index]),
                         probability_zero=float(logs[index, 0].exp()), expected=float(expected[index]),
                         nll=float(-logs[index, example["target"]])))
    covered = [row for row in rows if row["target"] == 0]
    return dict(examples=len(rows), agreements=sum(row["mode"] == row["target"] for row in rows),
                mean_nll=sum(row["nll"] for row in rows) / len(rows),
                covered_ready=all(row["mode"] == 0 for row in covered), covered=covered, rows=rows)


def fit_readout(model, examples, settings, updates):
    examples = supported_examples(examples)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("count_readout_"))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=settings["learning_rate"],
                                 betas=(settings["beta_1"], settings["beta_2"]), eps=settings["epsilon"])
    before = count_report(model, examples)
    inputs = [example["inputs"] for example in examples]
    previous = torch.cat([example["previous"].detach() for example in examples])
    targets = torch.tensor([example["target"] for example in examples], device=previous.device)
    documents = sorted({example["document"] for example in examples})
    document_rows = [torch.tensor([index for index, example in enumerate(examples) if example["document"] == document],
                                  device=previous.device) for document in documents]
    started = time.perf_counter()
    for update in range(updates):
        optimizer.zero_grad(set_to_none=True)
        logs, _, _ = model.read(inputs, previous)
        losses = -logs.gather(1, targets[:, None]).squeeze(1)
        loss = torch.stack([losses[rows].mean() for rows in document_rows]).mean()
        loss.backward()
        optimizer.step()
        if bool((logs.argmax(-1) == targets).all()):
            break
    return dict(updates=update + 1, seconds=time.perf_counter() - started,
                before=before, after=count_report(model, examples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True, help="trusted count checkpoint with a 'count' state dict")
    parser.add_argument("--examples", type=Path, required=True, help="trusted frozen trajectory examples")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error("--updates must be positive")
    config = json.loads(args.config.read_text())
    model = CountNetwork(config["denoiser"]["hidden"])
    model.load_state_dict(torch.load(args.initial, map_location="cpu", weights_only=True)["count"])
    examples = torch.load(args.examples, map_location="cpu", weights_only=False)
    report = fit_readout(model, examples, config["train"]["optimizer"], args.updates)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    torch.save({"count": model.state_dict(), "report": report}, args.output)
    if not report["after"]["covered_ready"]:
        raise RuntimeError("count fit still opens slots on covered states; no overlay exported")
    overlay = {"count." + name: parameter.detach() for name, parameter in model.state_dict().items()
               if name in model.new_parameter_names()}
    torch.save(overlay, args.output.with_suffix(".overlay.pt"))
    print(json.dumps({key: value for key, value in report.items() if key not in ("before", "after")}, indent=2))
    print(json.dumps({name: {key: value for key, value in part.items() if key not in ("rows", "covered")}
                      for name, part in report.items() if name in ("before", "after")}, indent=2))


if __name__ == "__main__":
    main()
