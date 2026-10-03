from bhashameet.data.split import make_split


def _rows():
    rows = []
    for lang in ("hi", "kn"):
        for cond in ("nf", "ff"):
            for i in range(10):
                rec = f"{lang}_{cond}_{i:03d}"
                minutes = 60 if i == 0 else 5  # one very long recording per stratum
                for j in range(2):  # two clips per recording
                    rows.append(
                        {
                            "sample_id": f"{rec}_c{j}",
                            "recording_id": rec,
                            "lang": lang,
                            "condition": cond,
                            "duration_s": minutes * 30,
                        }
                    )
    return rows


def test_split_is_disjoint_complete_and_grouped():
    rows = _rows()
    split = make_split(rows)
    dev, test = set(split["dev"]), set(split["test"])
    assert not dev & test
    assert dev | test == {r["sample_id"] for r in rows}
    rec_of = {r["sample_id"]: r["recording_id"] for r in rows}
    assert not {rec_of[s] for s in dev} & {rec_of[s] for s in test}


def test_every_stratum_has_dev_and_hours_near_target():
    rows = _rows()
    split = make_split(rows)
    dev = set(split["dev"])
    for lang in ("hi", "kn"):
        for cond in ("nf", "ff"):
            s = [r for r in rows if r["lang"] == lang and r["condition"] == cond]
            total = sum(r["duration_s"] for r in s)
            dev_rows = [r for r in s if r["sample_id"] in dev]
            dev_h = sum(r["duration_s"] for r in dev_rows)
            n_dev_recs = len({r["recording_id"] for r in dev_rows})
            assert dev_h > 0
            # Over 25% only if the single forced first recording is that long on its own.
            assert dev_h <= 0.25 * total or n_dev_recs == 1


def test_split_is_deterministic():
    assert make_split(_rows()) == make_split(_rows())
    assert make_split(_rows(), seed=1) != make_split(_rows(), seed=42)
