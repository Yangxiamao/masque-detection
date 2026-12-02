#!/usr/bin/env python3
"""ICOIN 2027 camera-ready: independent re-check of "one MASQUE flow = two visits".

An earlier internal count (2026-11-16) found, on the raw captures, 103-105
connects per MASQUE run and two complete outer handshakes per outer 5-tuple,
the second no earlier than packet 475.  The script behind that count was not
kept.  This script re-derives those numbers so that they can be cited from a
file (paper Sec. VI-A).  Read-only; nothing is retrained.

Needs the per-flow MASQUE pcaps (split) and the raw captures (raw), which are
not in this repository (see DATA_RELEASE.md); its outputs are committed under
outputs/icoin_camera_ready/.

  split : the 259 dataset MASQUE flows (data/processed/quic_vs_masque_bi/Masque,
          peer 162.159.198.2; these files hold only the first 50 packets) --
          where the first client Initial sits, how many flows contain a Retry.
  raw   : the five raw MASQUE captures (data/raw/class1_Masque_iter*.pcap) --
          connects (TCP SYNs to the WARP API address 104.24.0.1, one per
          distinct source port), outer 5-tuples to the ingress 162.159.198.2,
          handshakes per 5-tuple and the packet position of the second one.
          A handshake starts at a client Initial (long header, type 0, to port
          443) more than 1 s after the previous client Initial of the same
          5-tuple (the rule of the 11/16 entry).  Because a lost Initial is
          retransmitted after about 1 s, a start is also required to be
          followed by a server Retry (type 3) before the next start
          ("confirmed"); both counts are reported.

Output: outputs/icoin_camera_ready/tunnel_check_split.json, tunnel_check_raw.json
Run:    python experiments/icoin_camera_ready_tunnel_check.py [split|raw]
"""
import collections
import glob
import json
import os
import subprocess
import sys

_ROOT = os.environ.get("MASQUE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(_ROOT, "data", "processed", "quic_vs_masque_bi", "Masque")
RAW = os.path.join(_ROOT, "data", "raw")
OUT = os.path.join(_ROOT, "outputs", "icoin_camera_ready")
TSHARK = os.environ.get("TSHARK") or r"C:\Program Files\Wireshark\tshark.exe"
INGRESS = "162.159.198.2"
API = "104.24.0.1"
GAP_S = 1.0


def tshark(path, fields, display_filter=None):
    cmd = [TSHARK, "-r", path]
    if display_filter:
        cmd += ["-Y", display_filter]
    cmd += ["-T", "fields", "-E", "occurrence=a", "-E", "aggregator=,"]
    for f in fields:
        cmd += ["-e", f]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout.splitlines():
        f = line.split("\t")
        yield f + [""] * (len(fields) - len(f))


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def do_split():
    files = sorted(f for f in glob.glob(os.path.join(SPLIT, "*.pcap"))
                   if "_%s_" % INGRESS.replace(".", "_") in os.path.basename(f))
    assert len(files) == 259, len(files)
    first_pos, n_pk, retry, bursts = collections.Counter(), [], 0, collections.Counter()
    for f in files:
        rows = list(tshark(f, ["frame.time_relative", "udp.dstport", "quic.long.packet_type"]))
        n_pk.append(len(rows))
        starts, last, has_retry = [], None, False
        for idx, (t, dport, types) in enumerate(rows, 1):
            ty = types.split(",")
            has_retry |= "3" in ty
            if dport == "443" and "0" in ty:
                if last is None or float(t) - last > GAP_S:
                    starts.append(idx)
                last = float(t)
        first_pos[starts[0] if starts else None] += 1
        bursts[len(starts)] += 1
        retry += has_retry
    s = {"n_flows": len(files), "packets_per_file_min_max": [min(n_pk), max(n_pk)],
         "first_client_initial_position": {str(k): v for k, v in first_pos.items()},
         "client_initial_bursts_in_first_50": {str(k): v for k, v in sorted(bursts.items())},
         "flows_with_retry_in_first_50": retry}
    json.dump(s, open(os.path.join(OUT, "tunnel_check_split.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(s, indent=1), flush=True)


def do_raw():
    res = {}
    for path in sorted(glob.glob(os.path.join(RAW, "class1_Masque_iter*.pcap"))):
        name = os.path.basename(path)
        flt = "(udp && ip.addr==%s) || (tcp.flags.syn==1 && tcp.flags.ack==0 && ip.dst==%s)" % (INGRESS, API)
        tuples = collections.defaultdict(list)   # client port -> [(t, to_server, types)]
        syn_ports, syn_times = set(), []
        for t, proto, tsp, usp, udp_dp, types in tshark(
                path, ["frame.time_relative", "ip.proto", "tcp.srcport", "udp.srcport", "udp.dstport",
                       "quic.long.packet_type"], flt):
            if proto.split(",")[0] == "6":
                if tsp not in syn_ports:
                    syn_ports.add(tsp)
                    syn_times.append(float(t))
                continue
            to_server = udp_dp == "443"
            cport = usp if to_server else udp_dp
            tuples[cport].append((float(t), to_server, types.split(",")))
        per = {}
        for cport, pk in tuples.items():
            starts, last = [], None
            for idx, (t, to_server, ty) in enumerate(pk, 1):
                if to_server and "0" in ty:
                    if last is None or t - last > GAP_S:
                        starts.append([idx, t, False])
                    last = t
                elif (not to_server) and "3" in ty and starts:
                    starts[-1][2] = True
            per[cport] = {"n": len(pk), "starts": [s[0] for s in starts],
                          "confirmed": [s[0] for s in starts if s[2]],
                          "confirmed_t": [round(s[1], 2) for s in starts if s[2]]}
        ge50 = {k: v for k, v in per.items() if v["n"] >= 50}
        ge100 = {k: v for k, v in per.items() if v["n"] >= 100}
        sec50 = [v["confirmed"][1] for v in ge50.values() if len(v["confirmed"]) >= 2]
        sec100 = [v["confirmed"][1] for v in ge100.values() if len(v["confirmed"]) >= 2]
        gaps = [v["confirmed_t"][1] - v["confirmed_t"][0] for v in ge50.values() if len(v["confirmed"]) >= 2]
        res[name] = {
            "connects_api_tcp_syn_distinct_ports": len(syn_ports),
            "outer_5tuples": len(per), "outer_5tuples_ge50": len(ge50), "outer_5tuples_ge100": len(ge100),
            "handshakes_raw_bursts_total": sum(len(v["starts"]) for v in per.values()),
            "handshakes_confirmed_by_retry_total": sum(len(v["confirmed"]) for v in per.values()),
            "confirmed_handshakes_per_5tuple_ge50": dict(sorted(collections.Counter(
                str(len(v["confirmed"])) for v in ge50.values()).items())),
            "first_confirmed_handshake_position_ge50": dict(sorted(collections.Counter(
                str(v["confirmed"][0]) if v["confirmed"] else "none" for v in ge50.values()).items())),
            "second_handshake_earliest_packet_ge50": min(sec50) if sec50 else None,
            "second_handshake_earliest_packet_ge100": min(sec100) if sec100 else None,
            "second_handshake_packet_median_ge50": med(sec50),
            "seconds_between_handshakes_min_median_max_ge50":
                [round(min(gaps), 1), round(med(gaps), 1), round(max(gaps), 1)] if gaps else None,
            "packets_per_5tuple_ge50_min_median": [min(v["n"] for v in ge50.values()), med([v["n"] for v in ge50.values()])],
        }
        print(name, json.dumps(res[name]), flush=True)
    tot = {
        "connects_min_max": [min(v["connects_api_tcp_syn_distinct_ports"] for v in res.values()),
                             max(v["connects_api_tcp_syn_distinct_ports"] for v in res.values())],
        "outer_5tuples_ge50_total": sum(v["outer_5tuples_ge50"] for v in res.values()),
        "second_handshake_earliest_packet_ge50": min(v["second_handshake_earliest_packet_ge50"] for v in res.values()),
        "second_handshake_earliest_packet_ge100": min(v["second_handshake_earliest_packet_ge100"] for v in res.values()),
    }
    json.dump({"rule": "see module docstring", "total": tot, "per_capture": res},
              open(os.path.join(OUT, "tunnel_check_raw.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(tot, indent=1), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("split", "both"):
        do_split()
    if what in ("raw", "both"):
        do_raw()
