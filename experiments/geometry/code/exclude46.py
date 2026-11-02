"""Exp 46: the columns the prefix models may not use, from the featpipe round trips (rt46.py, roundtrip46_<net>_k<K>.json):
  - every column the round trip did not reproduce (exact pass with the training seeds, or server pass with file number 0), over all
    networks and K checked so far (a column that moves with the surrogate seed on one network moves on all of them);
  - by name, every surrogate / seed-dependent column: *_dsur, *_z, *_ex, *_x, *_ph, *rand*, *_align, *_sur (the server always
    computes a single trace with file number 0, so these columns get another random draw than in the training tables).
-> 46-prefix-features/exclude46_<net>_k<K>.json for every network and K (read by select46.py, mode fp)
usage: exclude46.py"""
import os, sys, json, glob, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S

PAT = re.compile(r"(_dsur|_z|_ex|_x|_ph|_sur)$|rand|_align")


def main():
    bad = set(); seen = []
    for f in glob.glob(os.path.join(S.EXP, "roundtrip46_*_k*.json")):
        r = json.load(open(f)); bad |= set(r.get("bad_exact", [])) | set(r.get("bad_server", [])); seen.append(os.path.basename(f))
    for net in S.NETS:
        for K in (2048, 4096, 8192, 12288):
            tab = os.path.join(S.PRE, "%s-k%d" % (net, K), "tables")
            if not os.path.isdir(tab):
                continue
            raw, _ = S.load(net, K, filt=False)
            ex = sorted(c for c in raw if c in bad or PAT.search(c))
            json.dump(ex, open(os.path.join(S.EXP, "exclude46_%s_k%d.json" % (net, K)), "w"), indent=0)
            print(net, K, "excluded", len(ex), "of", len(raw))
    print("round trips used:", seen, "bad columns there:", len(bad))


if __name__ == "__main__":
    main()
