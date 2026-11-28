#!/usr/bin/env python3
"""Bounded, pinned HF shard sampling; no whole-corpus downloads.

Run on Spark in ~/data/dre/venv. `collect` builds a resumable candidate database;
`finalize` requires held-out texts before allocating and writing the 10M sample.
Only public, publisher-filtered train shards are eligible. Counts/temperature are
measured over this explicitly bounded audited pool, not invented full-corpus counts.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import unicodedata
import urllib.request

os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "2")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pyarrow.parquet as pq
import pycountry
import regex
from huggingface_hub import hf_hub_download
from expand_eval_wikipedia_links import SNAPSHOT, released_wikipedia_urls

SEED = 20261014
PINS = {
    "fineweb2": {"repo": "HuggingFaceFW/fineweb-2", "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9", "release": "v2.1.1", "license": "ODC-BY-1.0"},
    "fineweb": {"repo": "HuggingFaceFW/fineweb", "revision": "9bb295ddab0e05d785b879661af7260fed5140fc", "license": "ODC-BY-1.0"},
    "wikipedia": {"repo": "wikimedia/wikipedia", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "snapshot": "20231101", "license": "CC-BY-SA-3.0 AND GFDL"},
}
SCRIPTS = {"Latn":"Latin", "Cyrl":"Cyrillic", "Arab":"Arabic", "Deva":"Devanagari", "Ethi":"Ethiopic", "Thai":"Thai", "Beng":"Bengali", "Mymr":"Myanmar", "Cans":"Canadian_Aboriginal", "Hani":"Han", "Grek":"Greek", "Hebr":"Hebrew", "Tfng":"Tifinagh", "Tibt":"Tibetan", "Telu":"Telugu", "Syrc":"Syriac", "Armn":"Armenian", "Orya":"Oriya", "Knda":"Kannada", "Geor":"Georgian", "Laoo":"Lao", "Cher":"Cherokee", "Copt":"Coptic", "Thaa":"Thaana", "Goth":"Gothic", "Gujr":"Gujarati", "Khmr":"Khmer", "Hang":"Hangul", "Kali":"Kayah_Li", "Limb":"Limbu", "Lisu":"Lisu", "Mlym":"Malayalam", "Mtei":"Meetei_Mayek", "Nkoo":"Nko", "Guru":"Gurmukhi", "Olck":"Ol_Chiki", "Sinh":"Sinhala", "Mong":"Mongolian", "Taml":"Tamil", "Hira":"Hiragana", "Kana":"Katakana"}
SCRIPTS.update({"Bali":"Balinese", "Bamu":"Bamum", "Bopo":"Bopomofo", "Brai":"Braille", "Egyp":"Egyptian_Hieroglyphs", "Hluw":"Anatolian_Hieroglyphs", "Hung":"Old_Hungarian", "Lana":"Tai_Tham", "Lina":"Linear_A", "Newa":"Newa", "Sgnw":"SignWriting", "Shaw":"Shavian", "Sylo":"Syloti_Nagri", "Tang":"Tangut", "Vaii":"Vai", "Xsux":"Cuneiform", "Yiii":"Yi"})
SCRIPT_RE = regex.compile("|".join(f"(?P<{k}>\\p{{Script={v}}}+)" for k,v in SCRIPTS.items()))
MIN_SCRIPTS = {"Grek", "Arab", "Hebr", "Deva", "Beng", "Taml", "Thai", "Laoo", "Khmr", "Jpan", "Hang", "Ethi", "Armn", "Geor"}
REGRESSION = {"en":"eng", "el":"ell", "eu":"eus", "ar":"arb", "he":"heb", "fa":"fas", "ur":"urd", "hi":"hin", "bn":"ben", "ta":"tam", "th":"tha", "lo":"lao", "km":"khm", "zh":"cmn", "ja":"jpn", "ko":"kor", "vi":"vie", "tr":"tur", "fi":"fin", "hu":"hun", "sw":"swh", "am":"amh", "hy":"hye", "ka":"kat"}
WIKI_LANGS = {**REGRESSION, "de":"deu", "fr":"fra", "es":"spa", "it":"ita", "ru":"rus", "uk":"ukr", "pl":"pol", "pt":"por", "nl":"nld", "sv":"swe", "ca":"cat", "my":"mya", "bo":"bod", "te":"tel", "kn":"kan", "si":"sin", "gu":"guj", "pa":"pan", "ml":"mal", "ne":"npi", "as":"asm", "or":"ory", "az":"azj", "id":"ind", "ms":"zsm", "cs":"ces", "ro":"ron", "sk":"slk", "no":"nob", "nn":"nno", "da":"dan", "et":"est", "lt":"lit", "lv":"lav", "bg":"bul", "sr":"srp", "hr":"hrv", "bs":"bos", "mk":"mkd", "sq":"als", "af":"afr", "is":"isl", "ga":"gle", "cy":"cym", "mt":"mlt", "eo":"epo", "ceb":"ceb"}


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def windows(text):
    # Split only actual LF boundaries. A CR/tab/leading or repeated space is data.
    for line in unicodedata.normalize("NFC", text).split("\n"):
        if not line: continue
        encoded = line.encode("utf-8")
        while len(encoded) > 16384:
            end = 16384
            while encoded[end] & 0xC0 == 0x80: end -= 1
            yield encoded[:end].decode("utf-8")
            encoded = encoded[end:]
        if encoded: yield encoded.decode("utf-8")


def script_of(text, expected):
    counts = collections.Counter()
    for m in SCRIPT_RE.finditer(text): counts[m.lastgroup] += len(m.group())
    if expected == "Jpan":
        counts["Jpan"] = sum(counts.pop(k, 0) for k in ("Hani", "Hira", "Kana"))
    if not counts: return expected or "Zyyy"
    ordered = counts.most_common()
    total = sum(counts.values())
    # Explicit mixed-script pool: >=8 letters and >=15% in each secondary script.
    if len(ordered) > 1 and ordered[1][1] >= 8 and ordered[1][1] / total >= .15:
        return "Mixed"
    return ordered[0][0]


def document_is_mixed(record, expected):
    if script_of(record["text"], expected) == "Mixed":
        return True
    # GlotLID scores are competing language hypotheses, not measured fractions.
    # Conservatively reserve multi-hypothesis documents as mixed/unresolved.
    scores = json.loads(record.get("top_langs") or "{}")
    languages = {label.split("_",1)[0] for label,score in scores.items() if score >= .15}
    return len(languages) > 1


def audit_document_mixtures(db, root):
    mixed_documents = 0
    records = [json.loads(row[0]) for row in db.execute("SELECT record FROM shards ORDER BY source,path")]
    for info in records:
        file = pq.ParquetFile(root / "raw" / info["source"] / info["path"])
        columns = [c for c in ("text","top_langs") if c in file.schema.names]
        rownum = 0
        for batch in file.iter_batches(batch_size=256,columns=columns):
            for record in batch.to_pylist():
                if rownum >= info["audited_rows"]:
                    break
                if document_is_mixed(record,info["expected_script"]):
                    mixed_documents += 1
                    db.execute("UPDATE lines SET script='Mixed' WHERE source=? AND shard=? AND rownum=?", (info["source"],info["path"],rownum))
                rownum += 1
            if rownum >= info["audited_rows"]:
                break
    return mixed_documents


def connect(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "candidates.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS lines (hash BLOB PRIMARY KEY, shuffle BLOB, source TEXT, language TEXT, script TEXT, text TEXT, url TEXT, docid TEXT, shard TEXT, rownum INTEGER, line INTEGER) WITHOUT ROWID")
    db.execute("CREATE TABLE IF NOT EXISTS shards (source TEXT, path TEXT, record TEXT, PRIMARY KEY(source,path))")
    return db


def canonical_wiki_language(language):
    if language in WIKI_LANGS:
        return WIKI_LANGS[language]
    aliases = {"be-x-old":"bel", "simple":"eng", "als":"gsw", "bh":"bho", "zh-yue":"yue", "zh-min-nan":"nan", "zh-classical":"lzh", "bat-smg":"sgs", "fiu-vro":"vro"}
    if language in aliases:
        return aliases[language]
    entry = pycountry.languages.get(alpha_2=language) if len(language) == 2 else pycountry.languages.get(alpha_3=language)
    return entry.alpha_3 if entry else "wiki:" + language


def inventory(root):
    tasks = []
    for source, pin in PINS.items():
        cache = root / f"{source}-metadata.json"
        if not cache.exists():
            with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{pin['repo']}/revision/{pin['revision']}") as response:
                cache.write_bytes(response.read())
        metadata = json.loads(cache.read_text())
        paths = [s["rfilename"] for s in metadata["siblings"] if s["rfilename"].endswith(".parquet")]
        partitions = collections.defaultdict(list)
        for path in paths:
            parts = path.split("/")
            if source == "fineweb2":
                if len(parts) != 4 or parts[2] != "train" or "removed" in parts[1]: continue
                partitions[parts[1]].append(path)
            elif source == "fineweb":
                if not path.startswith("sample/10BT/"): continue
                partitions["eng_Latn"].append(path)
            elif path.startswith("20231101."):
                partitions[parts[0]].append(path)
        for partition, paths in sorted(partitions.items()):
            # Simplification E09 (operational limit): deterministic seed-ranked shard selection audits one
            # shard per partition (two FineWeb shards); omitted shards cannot affect this candidate pool.
            paths.sort(key=lambda p: hashlib.sha256(f"{SEED}:{source}:{p}".encode()).digest())
            if source == "wikipedia":
                language = partition.split(".", 1)[1]
                language = canonical_wiki_language(language)
                expected = "Jpan" if language == "jpn" else "Hang" if language == "kor" else None
            else: language, expected = partition.split("_", 1)
            for path in paths[:2 if source == "fineweb" else 1]:
                tasks.append((source, partition, language, expected, path, len(paths)))
    return tasks


def download(task, root):
    source, partition, language, expected, path, total = task
    pin = PINS[source]
    local = hf_hub_download(pin["repo"], path, repo_type="dataset", revision=pin["revision"], local_dir=root / "raw" / source)
    return task, local, digest_file(local)


def collect(root):
    db = connect(root)
    tasks = inventory(root)
    done = set(db.execute("SELECT source,path FROM shards"))
    tasks = [t for t in tasks if (t[0], t[4]) not in done]
    print(f"Collecting {len(tasks)} pinned partition shards", flush=True)
    # Only six in-flight shards; process/download overlap without an unbounded cache queue.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        pending = {}
        iterator = iter(tasks)
        for _ in range(min(6, len(tasks))):
            task = next(iterator); pending[executor.submit(download, task, root)] = task
        while pending:
            ready, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in sorted(ready, key=lambda f: pending[f][0:2]):
                task, local, sha = future.result()
                del pending[future]
                source, partition, language, expected, path, total = task
                limit = 1250000 if source == "fineweb" else 16000 if expected == "Latn" else 300000 if source == "fineweb2" else 50000
                # Simplification E10 (operational limit): deterministic shard prefixes cap the candidate pool
                # by source and script; hash ranking samples without replacement only inside that pool.
                # Latin FineWeb2 and later rows are especially underrepresented by this scan limit.
                # Deterministic prefix of one seed-selected shard defines a bounded audit
                # pool. The final hash-ranked selection samples WITHOUT replacement.
                count = 0; rows = 0; candidates = 0
                file = pq.ParquetFile(local)
                cols = [c for c in ("text", "id", "url", "language_script", "top_langs") if c in file.schema.names]
                for batch in file.iter_batches(batch_size=256, columns=cols):
                    for record in batch.to_pylist():
                        rownum = rows; rows += 1
                        mixed_document = document_is_mixed(record, expected)
                        for line_no, text in enumerate(windows(record["text"])):
                            candidates += 1
                            script = "Mixed" if mixed_document else script_of(text, expected)
                            h = hashlib.sha256(text.encode()).digest()
                            key = hashlib.sha256(str(SEED).encode() + h).digest()
                            docid = "" if record.get("id") is None else str(record["id"])
                            db.execute("INSERT INTO lines VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET source=excluded.source,language=excluded.language,script=excluded.script,url=excluded.url,docid=excluded.docid,shard=excluded.shard,rownum=excluded.rownum,line=excluded.line WHERE (excluded.source,excluded.language,excluded.shard,excluded.rownum,excluded.line)<(lines.source,lines.language,lines.shard,lines.rownum,lines.line)", (h,key,source,language,script,text,record.get("url", ""),docid,path,rownum,line_no))
                            count += 1
                            if count >= limit: break
                        if count >= limit: break
                    if count >= limit: break
                info = {"source":source, "partition":partition, "language":language, "expected_script":expected, "path":path, "sha256":sha, "bytes":Path(local).stat().st_size, "available_shards":total, "shard_rows":file.metadata.num_rows, "audited_rows":rows, "audited_lines":candidates, "pool_line_limit":limit, "exhausted_partition": total == 1 and rows == file.metadata.num_rows and candidates < limit}
                db.execute("INSERT INTO shards VALUES (?,?,?)", (source,path,json.dumps(info)))
                db.commit()
                print(json.dumps(info), flush=True)
                try:
                    task = next(iterator); pending[executor.submit(download, task, root)] = task
                except StopIteration: pass
    db.execute("CREATE INDEX IF NOT EXISTS partition_idx ON lines(source,language,script,shuffle)")
    db.execute("CREATE INDEX IF NOT EXISTS page_idx ON lines(url)")
    db.commit()


def capped_weights(counts, total, caps, minima):
    result = {k:min(float(minima.get(k,0)),float(v),float(caps.get(k,total))) for k,v in counts.items()}
    remaining = total - sum(result.values())
    while remaining > 1e-6:
        eligible = {k:v ** .3 for k,v in counts.items() if result[k] < min(v,caps.get(k,total)) - 1e-6}
        if not eligible: raise ValueError(f"Insufficient unique capacity; shortfall {remaining}")
        z = sum(eligible.values()); spent = 0
        for k,w in eligible.items():
            extra = min(remaining*w/z, min(counts[k],caps.get(k,total))-result[k])
            result[k] += extra; spent += extra
        remaining -= spent
    return result


def condition_source_budgets(cells, targets, budgets, caps, minima):
    """Proportionally condition hierarchical weights on source/cap constraints.

    An unconditioned L1 allocation has flat optima when English is forced to 1M:
    it can arbitrarily erase tail languages. Balance the positive n^.3 weights
    first, then let integer allocation only resolve rounding and exact budgets.
    """
    import numpy as np
    counts = collections.Counter()
    groups = [collections.defaultdict(list) for _ in range(3)]
    for i,(source,language,script,n) in enumerate(cells):
        counts[(language,script)] += n
        for group,key in zip(groups,(source,language,script)):
            group[key].append(i)
    groups = [{key:np.array(indices,dtype=np.int64) for key,indices in group.items()} for group in groups]
    capacity = np.array([c[3] for c in cells],dtype=float)
    mass = np.array([targets[(c[1],c[2])]*c[3]/counts[(c[1],c[2])] for c in cells],dtype=float)
    for source,budget in budgets.items():
        if source not in groups[0] or capacity[groups[0][source]].sum() < budget:
            raise ValueError(f"Insufficient unique post-filter {source} lines for {budget} budget")
    for iteration in range(10000):
        for source,indices in groups[0].items():
            mass[indices] *= budgets[source]/mass[indices].sum()
        np.minimum(mass,capacity,out=mass)
        for script,indices in groups[2].items():
            current = mass[indices].sum()
            lower = min(minima.get(script,0),capacity[indices].sum())
            target = min(max(current,lower),caps[script])
            if current: mass[indices] *= target/current
        for language,indices in groups[1].items():
            current = mass[indices].sum()
            limit = 1000000 if language == "eng" else 800000
            if current > limit: mass[indices] *= limit/current
        np.minimum(mass,capacity,out=mass)
        error = max(abs(mass[indices].sum()-budgets[source]) for source,indices in groups[0].items())
        script_error = max(max(0,min(minima.get(script,0),capacity[indices].sum())-mass[indices].sum()) for script,indices in groups[2].items())
        if max(error,script_error) < 1e-5:
            result = collections.Counter()
            for value,(_,language,script,_) in zip(mass,cells):
                result[(language,script)] += value
            return dict(result),iteration+1
    raise ValueError("Source-conditioned temperature quotas do not converge within unique-data capacities")

def remove_heldout_documents(db, rows):
    """Remove complete source documents; absent IDs use immutable shard/row coordinates."""
    db.execute("CREATE TEMP TABLE held_rows(source TEXT,shard TEXT,rownum INTEGER,PRIMARY KEY(source,shard,rownum)) WITHOUT ROWID")
    db.executemany("INSERT OR IGNORE INTO held_rows VALUES (?,?,?)",
                   [(r[0], r[6], r[7]) for r in rows])
    db.execute("CREATE TEMP TABLE held_docs(source TEXT,partition TEXT,docid TEXT,PRIMARY KEY(source,partition,docid)) WITHOUT ROWID")
    db.executemany("INSERT OR IGNORE INTO held_docs VALUES (?,?,?)",
                   [(r[0], r[6].split("/", 1)[0] if r[0] == "wikipedia" else "", r[1])
                    for r in rows if r[1] not in (None, "", "None")])
    db.execute("DELETE FROM lines WHERE EXISTS (SELECT 1 FROM held_rows h WHERE h.source=lines.source AND h.shard=lines.shard AND h.rownum=lines.rownum) OR EXISTS (SELECT 1 FROM held_docs h WHERE h.source=lines.source AND h.docid=lines.docid AND h.partition=CASE WHEN lines.source='wikipedia' THEN substr(lines.shard,1,instr(lines.shard,'/')-1) ELSE '' END)")



def finalize(root, heldout, output, heldout_links=()):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix, vstack
    db = connect(root)
    audited = set(db.execute("SELECT source,path FROM shards"))
    expected = {(task[0], task[4]) for task in inventory(root)}
    if audited != expected:
        raise ValueError(f"Source partition audit differs from pinned inventory: missing={sorted(expected-audited)}, unexpected={sorted(audited-expected)}")
    db.execute("CREATE INDEX IF NOT EXISTS language_shuffle_idx ON lines(language,shuffle)")
    db.execute("CREATE INDEX IF NOT EXISTS script_shuffle_idx ON lines(script,shuffle)")
    db.execute("CREATE INDEX IF NOT EXISTS document_id_idx ON lines(docid)")
    db.execute("CREATE INDEX IF NOT EXISTS document_coords_idx ON lines(source,shard,rownum)")
    db.commit()
    for (language,) in db.execute("SELECT DISTINCT language FROM lines WHERE language LIKE 'wiki:%'").fetchall():
        db.execute("UPDATE lines SET language=? WHERE language=?", (canonical_wiki_language(language[5:]),language))
    db.execute("UPDATE lines SET language='fas' WHERE language='pes'")
    db.execute("UPDATE lines SET language='cmn' WHERE language='zho'")
    # FineWeb's fixed 1M English lines already consume the entire English cap.
    # Wikipedia English is therefore ineligible, including its `simple` alias.
    removed_wikipedia_english = db.execute("DELETE FROM lines WHERE source='wikipedia' AND language='eng'").rowcount
    # Unknown-language partitions still have publisher script labels. Re-audit
    # actual Unicode scripts rather than misclassifying rare scripts as Latin.
    # Scan the primary-key table once. A hash-paginated WHERE query can choose
    # the partition index and repeatedly sort millions of und rows per batch.
    und_cursor = db.execute("SELECT hash,text,shard FROM lines NOT INDEXED WHERE source='fineweb2' AND language='und' ORDER BY hash")
    while True:
        rows = und_cursor.fetchmany(1000)
        if not rows:
            break
        for h,text,shard in rows:
            expected = shard.split("/")[1].split("_",1)[1]
            db.execute("UPDATE lines SET script=? WHERE hash=?", (script_of(text,expected),h))
    mixed_documents = audit_document_mixtures(db,root)
    exclusion_hashes = set(); urls = set(); ids = set(); page_refs = set(); records = 0
    for path in heldout:
        with open(path) as f:
            for raw in f:
                record = json.loads(raw); records += 1
                if not record.get("text"): raise ValueError(f"Held-out record without text in {path}")
                exclusion_hashes.update(hashlib.sha256(t.encode()).digest() for t in windows(record["text"]))
                urls.update(released_wikipedia_urls(record))
                for key in ("url","source_url","source_id"):
                    value = str(record.get(key) or "")
                    if value.startswith(("http://","https://")):
                        urls.add(value)
                if record.get("source_id"): ids.add(str(record["source_id"]))
    for path in heldout_links:
        with open(path) as f:
            for raw in f:
                family = json.loads(raw)
                urls.update(family["urls"])
                page_refs.update((ref["partition"],ref["page_id"]) for ref in family.get("page_refs",[]))
    # Publisher Wikipedia URLs are percent-encoded; held-out source titles may
    # have literal Unicode. Retain both forms, spaces/underscores, HTTP/HTTPS.
    from urllib.parse import quote, unquote, urlsplit, urlunsplit
    variants = set()
    for url in urls:
        parsed = urlsplit(url)
        path = unquote(parsed.path).replace(" ", "_")
        for scheme in ("http", "https"):
            for encoded in (path, quote(path, safe="/:")):
                variants.add(urlunsplit((scheme, parsed.netloc.lower(), encoded, "", "")))
    urls.update(variants)
    if not records: raise ValueError("Empty evaluation decontamination index")
    db.execute("CREATE TEMP TABLE exclusion(hash BLOB PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT OR IGNORE INTO exclusion VALUES (?)", [(h,) for h in exclusion_hashes])
    removed = db.execute("DELETE FROM lines WHERE hash IN (SELECT hash FROM exclusion)").rowcount
    db.executemany("DELETE FROM lines WHERE url=?", [(u,) for u in sorted(urls)])
    db.execute("CREATE TEMP TABLE excluded_wiki_pages(partition TEXT,page_id TEXT,PRIMARY KEY(partition,page_id)) WITHOUT ROWID")
    db.executemany("INSERT INTO excluded_wiki_pages VALUES (?,?)", sorted(page_refs))
    removed_translated = db.execute("DELETE FROM lines WHERE source='wikipedia' AND EXISTS (SELECT 1 FROM excluded_wiki_pages e WHERE e.partition=substr(lines.shard,1,instr(lines.shard,'/')-1) AND e.page_id=lines.docid)").rowcount
    checks = []
    for language in sorted(set(REGRESSION.values())):
        rows = db.execute("SELECT source,docid,text,language,script,url,shard,rownum FROM lines WHERE language=? ORDER BY shuffle LIMIT 200", (language,)).fetchall()
        if len(rows) < 200: raise ValueError(f"Fewer than 200 held-out lines for {language}")
        checks.extend(rows)
    db.execute("CREATE TEMP TABLE diagnostic_hashes(hash BLOB PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT INTO diagnostic_hashes VALUES (?)", [(hashlib.sha256(r[2].encode()).digest(),) for r in checks])
    mixed = db.execute("SELECT source,docid,text,language,script,url,shard,rownum FROM lines WHERE script='Mixed' AND hash NOT IN (SELECT hash FROM diagnostic_hashes) ORDER BY shuffle LIMIT 200").fetchall()
    if len(mixed) < 200:
        raise ValueError("Fewer than 200 additional unique mixed-script held-out lines")
    checks.extend(mixed)
    remove_heldout_documents(db, checks)
    # Keep source candidates intact: a failed/repeated finalization must not
    # accumulate previously reserved diagnostics or permanently delete pages.
    held_path = root / "tokenizer-heldout.jsonl"
    with open(held_path,"w") as f:
        for r in checks: f.write(json.dumps(dict(zip(("source","docid","text","language","script","url","shard","rownum"),r)),ensure_ascii=False)+"\n")
    cells = list(db.execute("SELECT source,language,script,count(*) FROM lines GROUP BY source,language,script ORDER BY source,language,script"))
    ns = collections.Counter(); nl = collections.Counter()
    for source,lang,script,n in cells: ns[script] += n; nl[lang] += n
    total = 10000000
    caps = {s:3000000 if s == "Latn" else 200000 if s == "Mixed" else 1200000 for s in ns}
    minima = {s:100000 for s in MIN_SCRIPTS}; minima["Mixed"] = 200000
    # Simplification E11 (design choice): tokenizer training uses fixed 10M-line quotas,
    # hierarchical count^.3 balancing and hard per-script/language/source caps; it is not
    # proportional sampling of underlying corpora, and quotas cannot recover absent candidate data.
    script_targets = capped_weights(ns,total,caps,minima)
    targets = {}
    for script, quota in script_targets.items():
        counts = collections.Counter()
        for source,lang,s,n in cells:
            if s == script: counts[lang] += n
        lang_targets = capped_weights(counts, quota, {l:1000000 if l == "eng" else 800000 for l in counts},{})
        for language,value in lang_targets.items(): targets[(language,script)] = value
    source_budgets = {"fineweb2":8000000,"fineweb":1000000,"wikipedia":1000000}
    targets, conditioning_iterations = condition_source_budgets(cells,targets,source_budgets,caps,minima)
    # Exact source budgets and script/language caps; minimize L1 distance to the
    # hierarchical n^.3 targets, rather than quietly sacrificing source proportions.
    m = len(cells)
    categories = sorted(targets)
    equality = lil_matrix((3,len(cells)+2*len(categories)))
    for i,(src,lang,s,n) in enumerate(cells): equality[list(source_budgets).index(src),i] = 1
    upper_bounds = [n for *_,n in cells] + [np.inf]*(2*len(categories))
    constraints=[]; limits=[]
    for script in sorted(ns):
        constraints.append({i:1 for i,c in enumerate(cells) if c[2] == script}); limits.append(caps[script])
        minimum = min(minima.get(script,0),ns[script])
        if minimum: constraints.append({i:-1 for i,c in enumerate(cells) if c[2] == script}); limits.append(-minimum)
    for language in sorted(nl):
        constraints.append({i:1 for i,c in enumerate(cells) if c[1] == language}); limits.append(1000000 if language == "eng" else 800000)
    for j,category in enumerate(categories):
        row={i:1 for i,c in enumerate(cells) if (c[1],c[2]) == category}
        row[m+2*j] = -1; row[m+2*j+1] = 1
        # Add target matching to equality matrix.
        equality.resize((equality.shape[0]+1,equality.shape[1]))
        for i,v in row.items(): equality[equality.shape[0]-1,i] = v
    aub = lil_matrix((len(constraints),equality.shape[1]))
    for j,row in enumerate(constraints):
        for i,v in row.items(): aub[j,i]=v
    cost = np.zeros(equality.shape[1]); cost[m:] = 1
    rhs = np.array(list(source_budgets.values())+[targets[c] for c in categories])
    matrix = vstack((aub.tocsr(),equality.tocsr()),format="csr")
    lower = np.concatenate((np.full(len(limits),-np.inf),rhs))
    upper = np.concatenate((np.array(limits),rhs))
    integer = np.zeros(len(cost)); integer[:m] = 1
    solution = milp(cost,integrality=integer,bounds=Bounds(np.zeros(len(cost)),upper_bounds),constraints=LinearConstraint(matrix,lower,upper),options={"mip_rel_gap":0.000001})
    if not solution.success: raise ValueError(f"Cannot meet production quotas: {solution.message}")
    quotas = [int(round(x)) for x in solution.x[:m]]
    actual_scripts = collections.Counter(); actual_languages = collections.Counter(); actual_sources = collections.Counter()
    for q,(source,language,script,n) in zip(quotas,cells):
        if not 0 <= q <= n: raise ValueError("Integer quota exceeds unique data capacity")
        actual_sources[source] += q; actual_scripts[script] += q; actual_languages[language] += q
    if actual_sources != source_budgets: raise ValueError("Integer allocation violates source budgets")
    for script,n in actual_scripts.items():
        if n > caps[script] or n < min(minima.get(script,0),ns[script]):
            raise ValueError(f"Integer allocation violates {script} script constraints")
    for language,n in actual_languages.items():
        if n > (1000000 if language == "eng" else 800000):
            raise ValueError(f"Integer allocation violates {language} language cap")
    db.execute("CREATE TEMP TABLE selected(hash BLOB PRIMARY KEY,shuffle BLOB) WITHOUT ROWID")
    for quota,(source,lang,script,n) in zip(quotas,cells):
        db.execute("INSERT INTO selected SELECT hash,shuffle FROM lines WHERE source=? AND language=? AND script=? ORDER BY shuffle LIMIT ?",(source,lang,script,quota))
    count = db.execute("SELECT count(*) FROM selected").fetchone()[0]
    if count != total: raise ValueError(f"Selected {count}, not {total}")
    db.execute("CREATE INDEX selected_shuffle ON selected(shuffle)")
    with open(root / "tokenizer-nfc-10m.txt","w",encoding="utf-8",newline="") as text_file, open(root / "tokenizer-provenance.jsonl","w") as sidecar:
        for row in db.execute("SELECT l.text,l.source,l.language,l.script,l.url,l.docid,l.shard,l.rownum,l.line,hex(l.hash) FROM selected s JOIN lines l ON l.hash=s.hash ORDER BY s.shuffle"):
            text_file.write(row[0]+"\n")
            sidecar.write(json.dumps(dict(zip(("source","language","script","url","docid","shard","row","line","text_sha256"),row[1:])),ensure_ascii=False)+"\n")
    audited_shards = [json.loads(row[0]) for row in db.execute("SELECT record FROM shards ORDER BY source,path")]
    for shard in audited_shards:
        # A limit reached within the final row does not prove its tail exhausted.
        shard["exhausted_partition"] = shard["exhausted_partition"] and shard["audited_lines"] < shard["pool_line_limit"]
    manifest = {
        "seed": SEED, "lines": count, "sources": PINS,
        "candidate_pool_policy": "One seed-hash-selected filtered train shard per FineWeb2/Wikipedia partition and two English FineWeb shards; bounded prefixes of at most 16k Latin FineWeb2 lines, 300k other FineWeb2 lines, 1.25M lines per English FineWeb shard, 50k Wikipedia lines; hierarchical temperature uses measured unique post-filter candidate counts, not full-corpus statistics.",
        "temperature_exponent": .3, "script_targets": script_targets,
        "source_conditioning": {"method":"Iterative proportional redistribution of positive hierarchical n^.3 weights under source budgets, script bounds, language caps, and unique cell capacities; integer L1 allocation only follows conditioning.","iterations":conditioning_iterations},
        "conditioned_language_script_targets": [{"language":language,"script":script,"lines":value} for (language,script),value in sorted(targets.items())],
        "mixed_document_audit": {"documents":mixed_documents,"rule":"Full-document secondary script >=15% and >=8 characters (Han/Kana combined for Japanese), or at least two distinct publisher GlotLID language hypotheses with score >=0.15; classifier ambiguity is conservatively mixed, not claimed to be a measured language fraction."},
        "partitions": [dict(source=c[0],language=c[1],script=c[2],available_postfilter=c[3],selected=q) for c,q in zip(cells,quotas)],
        "shards": audited_shards,
        "decontamination": {
            "records": records, "exact_line_matches_removed": removed,
            "page_urls": len(urls), "page_ids": len(ids),
            "translated_wikipedia_pages":len(page_refs), "translated_wikipedia_lines_removed":removed_translated,
            "wikipedia_english_ineligible_by_fixed_english_budget":removed_wikipedia_english,
            "inputs": [{"path":str(p),"sha256":digest_file(p)} for p in heldout],
            "translated_page_indexes": [{
                "path":str(path), "sha256":digest_file(path),
                "metadata_license":"Wikipedia CC-BY-SA/GFDL; Wikidata facts CC0-1.0", "snapshot":SNAPSHOT,
                "response_manifest_path":str(path.with_suffix(".manifest.json")),
                "response_manifest_sha256":digest_file(path.with_suffix(".manifest.json")),
            } for path in heldout_links],
        },
        "shortfalls": {s: {"required": minimum, "available_audited_unique_lines": ns.get(s,0)} for s,minimum in minima.items() if ns.get(s,0) < minimum},
        "artifacts": {p.name:{"path":str(p),"bytes":p.stat().st_size,"sha256":digest_file(p)} for p in (root/"tokenizer-nfc-10m.txt",root/"tokenizer-provenance.jsonl",held_path)},
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(manifest,indent=2)+"\n")
    db.rollback()
    db.close()
    print(json.dumps({"lines":count,"input_sha256":manifest["artifacts"]["tokenizer-nfc-10m.txt"]["sha256"]}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("collect","finalize"))
    parser.add_argument("--root",type=Path,default=Path.home()/"data/dre/tokenizer")
    parser.add_argument("--heldout",type=Path,action="append",default=[])
    parser.add_argument("--heldout-links",type=Path,action="append",default=[])
    parser.add_argument("--manifest",type=Path,default=Path("data/tokenizer_manifest.json"))
    args=parser.parse_args()
    if args.stage == "collect": collect(args.root)
    else:
        if not args.heldout: parser.error("finalize requires --heldout evaluation JSONL")
        finalize(args.root,args.heldout,args.manifest,args.heldout_links)


if __name__ == "__main__": main()
