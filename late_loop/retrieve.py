"""A frozen LingBot patch-token place key shortlists the past archive before geometric verification."""

import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from visits import OUT, Route, pack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "history_write"))
from stream import load_model  # noqa: E402


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    route = Route()
    data = json.loads((OUT / "visits.json").read_text())
    out = OUT / "token-retrieval"
    (out / "events").mkdir(parents=True, exist_ok=True)
    model = load_model().aggregator
    cached = {}

    def key(cam, i):
        if (cam, i) not in cached:
            image = (
                torch.from_numpy(route.image(cam, i))
                .permute(2, 0, 1)[None, None]
                .float()
                / 255
            )
            image = (image - model._resnet_mean) / model._resnet_std
            patches = model.patch_embed(image.flatten(0, 1))["x_norm_patchtokens"][0]
            places = F.adaptive_avg_pool2d(patches.T.reshape(1, -1, 18, 24), (2, 2))
            cached[cam, i] = F.normalize(places.reshape(-1), dim=0)
        return cached[cam, i]

    records = []
    events = []
    for e in data["events"]:
        c = e["indices"][-1]
        cc = e["cameras"][-1]
        earlier = [
            m
            for m in data["archive"]
            if route.times[cc, c] - route.times[m[2], m[3]] >= 20
        ]
        q = key(cc, c)
        ranked = sorted(
            [(float(key(ca, a) @ q), ca, a) for ca, a, *_ in earlier], reverse=True
        )
        shortlist = {(ca, a) for _, ca, a in ranked[:5]}
        eligible = next(
            x["candidates"] for x in data["candidate_arrivals"] if x["c"] == c
        )
        passing = [
            cand
            for cand in eligible
            if cand[5] == cc and (cand[1], cand[2]) in shortlist
        ]
        r = dict(
            c=c,
            camera=cc,
            archive_size=len(earlier),
            ranked=ranked,
            passing=len(passing),
        )
        if passing:
            candidate = max(passing)
            if (candidate[1], candidate[2], candidate[3], candidate[4]) == (
                e["cameras"][0],
                e["indices"][0],
                e["cameras"][4],
                e["indices"][4],
            ):
                selected = e
                dest = out / "events" / e["name"]
                if not dest.exists():
                    dest.symlink_to(
                        (OUT / "events" / e["name"]).resolve(), target_is_directory=True
                    )
            else:
                selected = pack(route, candidate, out)
            r["selected"] = selected["name"]
            events.append(selected)
        records.append(r)
        print(c, r["archive_size"], r.get("selected"), flush=True)
    (out / "visits.json").write_text(
        json.dumps(dict(events=events, queries=records), indent=2)
    )


if __name__ == "__main__":
    main()
