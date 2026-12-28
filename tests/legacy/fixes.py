"""The v2 bug fixes, expressed as minimal edits to the original (v1) source.

Each entry is ``(original text, replacement, expected number of occurrences)``. Applying
them to the untouched files in this directory gives the reference that the package must match
exactly, so everything not listed here is unchanged from the original.
"""


def apply(source, fixes):
    for old, new, count in fixes:
        assert source.count(old) == count, f"{source.count(old)} occurrences of {old!r}"
        source = source.replace(old, new)
    return source


# Helper_Functions.Load_Test_Data
LOADER = [
    # The first tracking frame was dropped along with the headers.
    (".to_numpy()[3:]", ".to_numpy()[2:]", 1),
    # Period labels parsed as text escaped the filter, mixing the two halves.
    ("datum[0] == 3-half", "float(datum[0]) == 3-half", 1),
    # Row 0 was left as zeros and the last row was lost.
    ("        n+=1\n", "        n=count-1\n", 1),
]

# Unseen players are spread evenly and the last player seen is no longer ignored.
_SPREAD = [
    ("np.linspace(0,80,(10-n+2))", "np.linspace(0,80,(10-n+1))", 2),
    ("other_ys[m-n+1]", "other_ys[m-n]", 2),
]

STATSBOMB = [
    # Extra time was assumed to start 45 minutes after the previous period.
    (
        "- 45*60*(ev['period'] - 1)",
        "- 60*{1: 0, 2: 45, 3: 90, 4: 105, 5: 120}[ev['period']]",
        1,
    ),
    # Frames recorded out of time order corrupted the whole ball path.
    (
        "    bs = []\n    ts = []\n",
        "    pdata = [d for d in pdata"
        " if Get_Associated_Event(d,edata,event_keys)['period'] == period]\n"
        "    pdata = sorted(pdata, key=lambda d:"
        " Filter_Positions(d,edata,event_keys,team_1,'low')[-1])\n"
        "    bs = []\n    ts = []\n    frame_ts = []\n",
        1,
    ),
    # The ball path was indexed by second but read by frame number, and blended x with y.
    ("        if len(ts) > 0:\n", "        frame_ts.append(t)\n        if len(ts) > 0:\n", 1),
    ("np.arange(int(np.max(ts)))", "np.arange(int(np.min(ts)),int(np.max(ts))+1)", 2),
    (
        "    all_exog = gaussian_filter(all_exog,sigma=4)\n",
        "    all_exog = gaussian_filter(all_exog,sigma=(4,0))\n"
        "    secs = np.arange(int(np.min(ts)),int(np.max(ts))+1)\n"
        "    all_exog = np.stack([np.interp(frame_ts,secs,all_exog[:,k]) for k in (0,1)],1)\n",
        1,
    ),
    # The defended end is known in StatsBomb data; it was guessed from the first frame.
    ("tkeep_pos = 'No'", "tkeep_pos = 'low'", 1),
    ("tkeep_pos = 'high'\n", "tkeep_pos = 'low'\n", 1),
    ("xloc = np.mean(curr_positions[:n,0])", "xloc = 0", 1),
    ("xloc = np.mean(curr_positions[10:10+n,0])", "xloc = 120", 1),
    *_SPREAD,
    # A keeper seen in the first frame had no sighting time.
    ("curr_positions[20] = tkeep\n", "curr_positions[20] = tkeep; curr_times[20] = 0\n", 1),
    (
        "                curr_positions[21] = okeep\n                visible",
        "                curr_positions[21] = okeep; curr_times[21] = 0\n                visible",
        1,
    ),
]

METRICA_TRACKING = [
    (
        "all_exog = gaussian_filter(all_exog,sigma=4)",
        "all_exog[:dat_num+1] = gaussian_filter(all_exog[:dat_num+1],sigma=(4,0))",
        1,
    ),
    ("np.mean(curr_positions[:n,0])", "np.mean(curr_positions[:n+1,0])", 1),
    ("np.mean(curr_positions[10:10+n,0])", "np.mean(curr_positions[10:10+n+1,0])", 1),
    # The last player seen was overwritten by a placeholder.
    ("for m in range(n,10):", "for m in range(n+1,10):", 2),
    *_SPREAD,
    ("curr_positions[20] = tkeep\n", "curr_positions[20] = tkeep; curr_times[20] = 0\n", 1),
    (
        "            curr_positions[21] = okeep\n            visible",
        "            curr_positions[21] = okeep; curr_times[21] = 0\n            visible",
        1,
    ),
    (
        "curr_positions[20] = [10,40]",
        "curr_positions[20] = [110 if np.mean(curr_positions[:len(tlocs),0]) > 60 else 10,40]",
        1,
    ),
    (
        "curr_positions[21] = [110,40]",
        "curr_positions[21] = [110 if np.mean(curr_positions[10:10+len(olocs),0]) > 60 else 10,40]",
        1,
    ),
]

# The out-of-phase benchmark was computed in phase.
METRICA_OUT_OF_PHASE = [
    (
        "compute_in_phase_errors(filtered_positions_static",
        "compute_out_of_phase_errors(filtered_positions_static",
        1,
    )
]
