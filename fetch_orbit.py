#!/usr/bin/env python3
"""
Download Sentinel-5P TROPOMI Orbit L1B/L2 files (from Copernicus Data Space Ecosystem S3),
HITRAN2020 SWIR line lists + TIPS partition functions, and NASA TSIS-1 HSRS solar irradiance.

Usage:
  export CDSE_S3_KEY="..."
  export CDSE_S3_SECRET="..."
  python3 fetch_orbit.py --orbit 39560 --ir-date 2025-05-31
"""
import argparse
import datetime
import hashlib
import hmac
import json
import os
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def s3_download(s3_path, dst, ak, sk):
    parts = s3_path.lstrip("/").split("/", 1)
    bucket, key = parts[0], parts[1]
    host = "eodata.dataspace.copernicus.eu"
    url = f"https://{host}/{bucket}/{key}"
    part = dst + ".part"
    t0 = time.time()
    expected = -1
    for attempt in range(8):
        pos = os.path.getsize(part) if os.path.exists(part) else 0
        now = datetime.datetime.now(datetime.timezone.utc)
        ad, ds = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
        ph = hashlib.sha256(b"").hexdigest()
        cr = (f"GET\n/{bucket}/{key}\n\nhost:{host}\nx-amz-content-sha256:{ph}\n"
              f"x-amz-date:{ad}\n\nhost;x-amz-content-sha256;x-amz-date\n{ph}")
        cs = f"{ds}/default/s3/aws4_request"
        sts = f"AWS4-HMAC-SHA256\n{ad}\n{cs}\n{hashlib.sha256(cr.encode()).hexdigest()}"
        def sg(k, m): return hmac.new(k, m.encode(), hashlib.sha256).digest()
        k = sg(sg(sg(sg(("AWS4" + sk).encode(), ds), "default"), "s3"), "aws4_request")
        sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
        hdrs = {
            "Host": host, "x-amz-date": ad, "x-amz-content-sha256": ph,
            "Authorization": f"AWS4-HMAC-SHA256 Credential={ak}/{cs}, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature={sig}",
        }
        if pos > 0:
            hdrs["Range"] = f"bytes={pos}-"
        req = urllib.request.Request(url, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                crange = r.headers.get("Content-Range", "")
                clen = int(r.headers.get("Content-Length", "0") or "0")
                if crange and "/" in crange:
                    expected = int(crange.split("/")[-1])
                elif pos == 0 and clen > 0:
                    expected = clen
                mode = "ab" if (pos > 0 and r.status == 206) else "wb"
                if mode == "wb":
                    pos = 0
                with open(part, mode) as f:
                    while True:
                        b = r.read(4 * 1024 * 1024)
                        if not b:
                            break
                        f.write(b); pos += len(b)
        except Exception as e:
            print(f"[CDSE-S3] retry {attempt+1} on {os.path.basename(dst)} at {pos/1e6:.1f} MB: {e}", flush=True)
            time.sleep(2.0)
            continue
        if expected > 0 and pos == expected:
            os.replace(part, dst)
            print(f"[CDSE-S3] {os.path.basename(dst)} ({pos/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
            return
        print(f"[CDSE-S3] short read on {os.path.basename(dst)}: {pos}/{expected}, resuming ...", flush=True)
        time.sleep(1.0)
    raise RuntimeError(f"Failed complete download of {dst} ({pos}/{expected})")


def fetch_hitran_and_tsis():
    hdir = os.path.join(ROOT, "data/hitran")
    os.makedirs(hdir, exist_ok=True)
    gases = [
        ("ch4_swir.par", "iso_ids_list=32,33,34,35", [32, 33, 34, 35]),
        ("h2o_swir.par", "iso_ids_list=1,2,3,4",     [1, 2, 3, 4]),
        ("co_swir.par",  "iso_ids_list=26,27,28",    [26, 27, 28]),
    ]
    for fn, iso_q, qids in gases:
        dst = os.path.join(hdir, fn)
        if not os.path.exists(dst) or os.path.getsize(dst) < 1000:
            url = f"https://hitran.org/lbl/api?{iso_q}&numin=4175&numax=4365"
            print(f"[HITRAN] Downloading {fn} ...")
            subprocess.run(["curl", "--ignore-content-length", "-fsSL", url, "-o", dst], check=True)
        for qid in qids:
            qdst = os.path.join(hdir, f"q{qid}.txt")
            if not os.path.exists(qdst) or os.path.getsize(qdst) < 1000:
                qurl = f"https://hitran.org/data/Q/q{qid}.txt"
                subprocess.run(["curl", "-fsSL", qurl, "-o", qdst], check=True)

    tsis_dst = os.path.join(hdir, "tsis1_hsrs_swir.csv")
    if not os.path.exists(tsis_dst) or os.path.getsize(tsis_dst) < 100000:
        print("[TSIS-1] Downloading NASA TSIS-1 HSRS (2300-2390 nm) ...")
        url = "https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs.csv?wavelength>=2300&wavelength<=2390"
        subprocess.run(["curl", "-fsSL", url, "-o", tsis_dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orbit", type=int, default=39560)
    ap.add_argument("--ir-date", default="2025-05-31")
    ap.add_argument("--skip-spectroscopy", action="store_true")
    args = ap.parse_args()

    if not args.skip_spectroscopy:
        fetch_hitran_and_tsis()

    ak, sk = os.environ.get("CDSE_S3_KEY", ""), os.environ.get("CDSE_S3_SECRET", "")
    if not ak or not sk:
        print("[INFO] Set CDSE_S3_KEY and CDSE_S3_SECRET to download Sentinel-5P L1B/L2 orbits.")
        return

    odir = os.path.join(ROOT, "data/orbits")
    os.makedirs(odir, exist_ok=True)
    orb_tag = f"_{args.orbit:05d}_"
    queries = [
        ("L2__CH4___", f"contains(Name,%27L2__CH4___%27)%20and%20contains(Name,%27{orb_tag}%27)"),
        ("L1B_RA_BD7", f"contains(Name,%27L1B_RA_BD7%27)%20and%20contains(Name,%27{orb_tag}%27)"),
        ("L1B_RA_BD8", f"contains(Name,%27L1B_RA_BD8%27)%20and%20contains(Name,%27{orb_tag}%27)"),
        ("L1B_RA_BD6", f"contains(Name,%27L1B_RA_BD6%27)%20and%20contains(Name,%27{orb_tag}%27)"),
        ("L1B_IR_SIR", f"contains(Name,%27L1B_IR_SIR%27)%20and%20ContentDate/Start%20gt%20{args.ir_date}T00:00:00.000Z"),
    ]
    for tag, filt in queries:
        q = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter=Collection/Name%20eq%20%27SENTINEL-5P%27%20and%20{filt}&$orderby=ContentDate/Start%20asc&$top=3"
        vals = json.loads(urllib.request.urlopen(q, timeout=20).read().decode()).get("value", [])
        if not vals:
            print(f"[WARN] No product found for {tag}")
            continue
        it = vals[0]; nm = it["Name"]; dst = os.path.join(odir, nm)
        if os.path.exists(dst) and os.path.getsize(dst) > 1e6:
            print(f"[SKIP] {nm}")
            continue
        print(f"[CDSE-S3] Downloading {nm} ...")
        s3_download(it["S3Path"], dst, ak, sk)


if __name__ == "__main__":
    main()
