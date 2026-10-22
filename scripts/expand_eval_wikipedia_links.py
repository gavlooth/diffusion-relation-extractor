#!/usr/bin/env python3
"""Build evaluation Wikipedia-family exclusions from pinned SQL metadata dumps.

No article bodies or whole Wikidata dump. Download page_props for each corpus
Wikipedia language, and page/redirect metadata only where held-out source URLs
lack QIDs. Never execute downloaded SQL. Use <=2 simultaneous bulk downloads.
"""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import urllib.parse
import urllib.request

SNAPSHOT = "20261001"
CORPUS_SNAPSHOT = "20231101"
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
BASE = "https://dumps.wikimedia.org"
UA = "DRE-evaluation-decontamination/1.0 (pinned bulk metadata; max two downloads)"
TITLE = rb"(?:'((?:\\.|[^'\\])*)'|0x([0-9A-Fa-f]*))"
PAGE_RE = re.compile(rb"\((\d+),0," + TITLE + rb",")
REDIRECT_RE = re.compile(rb"\((\d+),0," + TITLE + rb",(?:NULL|''|0x)[,)]")
PROP_RE = re.compile(rb"\((\d+),(?:'wikibase_item'|0x77696[bB]69626173655[fF]6974656[dD]),(?:'(Q[1-9][0-9]*)'|0x([0-9A-Fa-f]+)),")
ESCAPES = {b"0":b"\0",b"n":b"\n",b"r":b"\r",b"t":b"\t",b"Z":b"\x1a"}


def sha_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def wikipedia_url(value):
    parsed = urllib.parse.urlsplit(value)
    host = parsed.hostname or ""
    if not host.endswith(".wikipedia.org") or not parsed.path.startswith("/wiki/"):
        return None
    host = host.replace(".m.wikipedia.org",".wikipedia.org")
    path = urllib.parse.unquote(parsed.path).replace(" ","_")
    return "https://" + host.lower() + urllib.parse.quote(path,safe="/:")


def released_wikipedia_urls(record):
    urls = set()
    for field in ("url","source_url","source_id"):
        url = wikipedia_url(str(record.get(field) or ""))
        if url: urls.add(url)
    if record.get("source") in ("sredfm","redfm","redocred") and record.get("source_title"):
        language = record["language"]
        if not re.fullmatch(r"[a-z][a-z-]{1,19}",language):
            raise ValueError(f"Invalid publisher Wikipedia language {language!r}")
        title = record["source_title"].replace(" ","_")
        urls.add("https://" + language + ".wikipedia.org/wiki/" + urllib.parse.quote(title,safe="/:"))
    return urls


def mysql_title(quoted, hexadecimal):
    if quoted is None:
        value = bytes.fromhex(hexadecimal.decode("ascii"))
    else:
        value = quoted
        if b"\\" in value:
            value = re.sub(rb"\\(.)",lambda m:ESCAPES.get(m[1],m[1]),value)
    return value.decode("utf-8")


def sql_rows(path, table, pattern):
    prefix = ("INSERT INTO `" + table + "`").encode()
    in_values = False
    with gzip.open(path,"rb") as f:
        for line in f:
            if line.startswith(prefix):
                in_values = True
            if in_values:
                yield from pattern.finditer(line)
                if line.rstrip().endswith(b";"):
                    in_values = False


def properties(path):
    for match in sql_rows(path,"page_props",PROP_RE):
        qid = match[2].decode() if match[2] else bytes.fromhex(match[3].decode()).decode("ascii")
        if not re.fullmatch(r"Q[1-9][0-9]*",qid): raise ValueError("Malformed wikibase_item")
        yield int(match[1]),qid


def fetch_metadata(url, destination):
    if not destination.exists():
        request = urllib.request.Request(url,headers={"User-Agent":UA})
        with urllib.request.urlopen(request,timeout=90) as response:
            content = response.read()
        temporary = destination.with_suffix(destination.suffix+".part")
        temporary.write_bytes(content); temporary.replace(destination)
    return destination.read_bytes()


def dump_inventory(root, languages):
    cache = root / "wikipedia-metadata-dumps"
    cache.mkdir(parents=True,exist_ok=True)
    index = fetch_metadata(BASE+"/backup-index.html",cache/"backup-index.html")
    databases = set(m.decode() for m in re.findall(rb'href=["\']/?([a-z][a-z0-9_]*)/'+SNAPSHOT.encode()+rb'/?["\']',index))
    result = {}
    for language in sorted(languages):
        database = language.replace("-","_")+"wiki"
        if database not in databases:
            raise ValueError(f"No published {SNAPSHOT} metadata dump for {language} ({database})")
        status_path = cache / f"{database}-{SNAPSHOT}-dumpstatus.json"
        status = json.loads(fetch_metadata(f"{BASE}/{database}/{SNAPSHOT}/dumpstatus.json",status_path))
        entries = {}
        for job in status["jobs"].values():
            if job["status"] != "done": continue
            for name,info in job.get("files",{}).items():
                for table in ("page_props","page","redirect"):
                    if name == f"{database}-{SNAPSHOT}-{table}.sql.gz":
                        entries[table] = {"language":language,"database":database,"table":table,"url":BASE+info["url"],"bytes":info["size"],"publisher_sha1":info["sha1"],"snapshot":SNAPSHOT,"status_path":str(status_path),"status_sha256":sha_file(status_path)}
        if "page_props" not in entries: raise ValueError(f"Incomplete page_props dump for {database}")
        result[language] = entries
    return result


def download(entry,root):
    path = root / "wikipedia-metadata-dumps" / Path(urllib.parse.urlsplit(entry["url"]).path).name
    temporary = path.with_suffix(path.suffix+".part")
    if not path.exists() and temporary.exists() and temporary.stat().st_size >= entry["bytes"]:
        temporary.replace(path)
    if not path.exists():
        # A socket read timed out on a large dump. Curl resumes this same pinned
        # object rather than discarding already acquired metadata bytes.
        subprocess.run(["curl","--fail","--silent","--show-error","--retry","3",
                        "--retry-all-errors","--connect-timeout","30","--continue-at","-",
                        "--user-agent",UA,"--output",str(temporary),entry["url"]],check=True)
        if temporary.stat().st_size != entry["bytes"] or sha_file(temporary,"sha1") != entry["publisher_sha1"]:
            temporary.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            raise ValueError(f"Incomplete/corrupt metadata download {entry['url']}")
        temporary.replace(path)
        checksum = sha_file(path)
    else:
        if path.stat().st_size != entry["bytes"] or sha_file(path,"sha1") != entry["publisher_sha1"]:
            path.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Cached metadata checksum mismatch: {path}")
        checksum = sha_file(path)
    record = {**entry,"path":str(path),"sha256":checksum}
    print(json.dumps(record),flush=True)
    return path,record


def source_url_families(language,urls,entries,root,downloads,page_ids):
    if not all(table in entries for table in ("page","redirect")):
        raise ValueError(f"Missing title/redirect metadata for {language}")
    paths = {}
    for table in ("page","page_props","redirect"):
        paths[table],record = download(entries[table],root); downloads.append(record)
    titles = {}
    for match in sql_rows(paths["page"],"page",PAGE_RE):
        titles[mysql_title(match[2],match[3])] = int(match[1])
    if not titles: raise ValueError(f"No namespace-zero title rows parsed for {language}")
    qids = dict(properties(paths["page_props"]))
    if not qids: raise ValueError(f"No Wikidata page properties parsed for {language}")
    redirects = {}
    for match in sql_rows(paths["redirect"],"redirect",REDIRECT_RE):
        target = titles.get(mysql_title(match[2],match[3]))
        if target: redirects[int(match[1])] = target
    records = []
    wanted_ids = set()
    for url in sorted(urls):
        encoded_title = urllib.parse.unquote(urllib.parse.urlsplit(url).path[len("/wiki/"):])
        title = html.unescape(encoded_title)
        page = titles.get(title)
        method = "title_or_redirect"
        if page is None and title:
            page = titles.get(title[0].upper()+title[1:])
        seen = set()
        while page not in qids and page in redirects and page not in seen:
            seen.add(page); page = redirects[page]
        released = [pid for pid in sorted(page_ids.get(url,())) if pid in qids]
        if released:
            page = released[0]
            method = "released_numeric_page_id"
        qid = qids.get(page)
        if qid: wanted_ids.add(page)
        records.append({"source_url":url,"source_id":qid,"urls":[url],"resolved_page_id":str(page) if page else None,"resolution_method":method if qid else None,"decoded_html_title":title != encoded_title})
    canonical = {page:title for title,page in titles.items() if page in wanted_ids}
    for record in records:
        if record["source_id"]:
            title = canonical.get(int(record["resolved_page_id"]))
            if title is None:
                continue
            record["urls"] = sorted(set(record["urls"]) | {f"https://{language}.wikipedia.org/wiki/"+urllib.parse.quote(title,safe="/:")})
    return records


def write_jsonl(path,records):
    temporary = path.with_suffix(path.suffix+".part")
    with temporary.open("w") as f:
        for record in records: f.write(json.dumps(record,ensure_ascii=False)+"\n")
    temporary.replace(path)


def release_identity_families(records, manifest_path):
    """Use exact title/URI pairs from already acquired, pinned SREDFM metadata."""
    missing = collections.defaultdict(set)
    for record in records:
        if record["source_id"] is None:
            parsed = urllib.parse.urlsplit(record["source_url"])
            language = parsed.hostname.split(".",1)[0]
            title = html.unescape(urllib.parse.unquote(parsed.path[len("/wiki/"):]))
            missing[language].add(title.replace(" ","_"))
    aliases = collections.defaultdict(set); used = []
    catalog = json.loads(manifest_path.read_text())
    for entry in catalog["files"]:
        match = re.fullmatch(r"data/train\.([a-z-]+)\.jsonl",entry["path"])
        if entry["source"] != "sredfm" or not match or match[1] not in missing:
            continue
        language = match[1]; path = Path(entry["local_path"]); checksum = hashlib.sha256()
        with path.open("rb") as f:
            for line in f:
                checksum.update(line)
                row = json.loads(line)
                title = html.unescape(row.get("title") or "").replace(" ","_")
                if title in missing[language] and re.fullmatch(r"Q[1-9][0-9]*",row.get("uri") or ""):
                    aliases[(language,title)].add(row["uri"])
        if checksum.hexdigest() != entry["sha256"]:
            raise ValueError(f"Released identity metadata checksum mismatch: {path}")
        used.append({"path":str(path),"sha256":entry["sha256"],"revision":entry["revision"],"license":entry["licence"]})
    enriched = []
    for record in records:
        parsed = urllib.parse.urlsplit(record["source_url"])
        key = (parsed.hostname.split(".",1)[0],html.unescape(urllib.parse.unquote(parsed.path[len("/wiki/"):])).replace(" ","_"))
        if record["source_id"] is not None or key not in aliases:
            enriched.append(record)
        else:
            # Multiple actual published identities are excluded conservatively,
            # not resolved by guessing which old entity a reused title denotes.
            for qid in sorted(aliases[key],key=lambda q:int(q[1:])):
                enriched.append({**record,"source_id":qid,"resolution_method":"pinned_sredfm_title_uri"})
    return enriched,used


def write_manifest(path,data):
    destination = path.with_suffix(".manifest.json")
    temporary = destination.with_suffix(destination.suffix+".part")
    temporary.write_text(json.dumps({**data,"output_sha256":sha_file(path)},indent=2)+"\n")
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout",type=Path,action="append",required=True)
    parser.add_argument("--root",type=Path,default=Path.home()/"data/dre/tokenizer")
    parser.add_argument("--source-manifest",type=Path)
    args = parser.parse_args()
    root = args.root; root.mkdir(parents=True,exist_ok=True)
    meta_path = root / "wikipedia-metadata.json"
    meta = json.loads(meta_path.read_text())
    if meta["sha"] != WIKIPEDIA_REVISION: raise ValueError("Wikipedia corpus revision does not match pinned source")
    languages = {s["rfilename"].split("/")[0].split(".",1)[1] for s in meta["siblings"] if s["rfilename"].startswith(CORPUS_SNAPSHOT+".") and s["rfilename"].endswith(".parquet")}
    qids = set(); known_urls = collections.defaultdict(set); unknown_urls = collections.defaultdict(set)
    page_ids = collections.defaultdict(set)
    for path in args.heldout:
        with path.open() as f:
            for line in f:
                record = json.loads(line); value = str(record.get("source_id") or "")
                urls = released_wikipedia_urls(record)
                if record.get("source") in ("redfm","sredfm") and str(record.get("page_id") or "").isdigit():
                    for url in urls:
                        page_ids[url].add(int(record["page_id"]))
                if re.fullmatch(r"Q[1-9][0-9]*",value):
                    qids.add(value); known_urls[value].update(urls)
                else:
                    for url in urls:
                        language = urllib.parse.urlsplit(url).hostname.split(".",1)[0]
                        languages.add(language); unknown_urls[language].add(url)
    inventory = dump_inventory(root,languages)
    downloads = []; url_records = []
    for language,urls in sorted(unknown_urls.items()):
        resolved = source_url_families(language,urls,inventory[language],root,downloads,page_ids)
        url_records.extend(resolved)
        for record in resolved:
            if record["source_id"]:
                qids.add(record["source_id"]); known_urls[record["source_id"]].update(record["urls"])
        print(f"Resolved {language}: {sum(r['source_id'] is not None for r in resolved)}/{len(resolved)} source URLs",flush=True)
    reference_inputs = []
    if args.source_manifest:
        url_records,reference_inputs = release_identity_families(url_records,args.source_manifest)
        for record in url_records:
            if record["source_id"]:
                qids.add(record["source_id"]); known_urls[record["source_id"]].update(record["urls"])
    references = collections.defaultdict(list)
    # Only two simultaneous bulk downloads, below the publisher's three-connection limit.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(download,inventory[language]["page_props"],root):language for language in sorted(languages)}
        for future in concurrent.futures.as_completed(futures):
            language = futures[future]
            path,record = future.result(); downloads.append(record)
            count = 0; matched = 0
            for page,qid in properties(path):
                count += 1
                if qid in qids:
                    references[qid].append({"partition":CORPUS_SNAPSHOT+"."+language,"page_id":str(page)})
                    matched += 1
            print(f"Indexed {language}: {count} linked pages, {matched} held-out family counterparts",flush=True)
    base = root / "eval-wikipedia-links.jsonl"
    supplement = root / "eval-web-wikipedia-links.jsonl"
    write_jsonl(base,({"source_id":qid,"urls":sorted(known_urls[qid]),"page_refs":sorted(references[qid],key=lambda r:(r["partition"],int(r["page_id"]))) } for qid in sorted(qids,key=lambda q:int(q[1:]))))
    for record in url_records:
        record["page_refs"] = sorted(references[record["source_id"]],key=lambda r:(r["partition"],int(r["page_id"]))) if record["source_id"] else []
    write_jsonl(supplement,sorted(url_records,key=lambda r:r["source_url"]))
    unique_downloads = {entry["url"]:entry for entry in downloads}
    common = {"snapshot":SNAPSHOT,"corpus_snapshot":CORPUS_SNAPSHOT,"metadata_license":"Wikipedia metadata: CC-BY-SA/GFDL; Wikidata QID facts: CC0-1.0","acquisition":"Pinned Wikipedia page_props/page/redirect SQL dumps; no SQL execution or article-body downloads","downloads":[unique_downloads[url] for url in sorted(unique_downloads)],"source_family_qids":len(qids),"wiki_partitions":len(languages),"unresolved_source_urls":[r["source_url"] for r in url_records if r["source_id"] is None],"page_id_limitation":"Page IDs are stable across edits/moves but may change after deletion/restoration; current metadata is not asserted to reconstruct every historical deleted page."}
    common["released_identity_metadata"] = reference_inputs
    write_manifest(base,{**common,"mode":"qids"})
    write_manifest(supplement,{**common,"mode":"urls","sources":len(url_records)})
    print(json.dumps({"qid_families":len(qids),"source_urls":len(url_records),"unresolved_source_urls":len(common["unresolved_source_urls"]),"translated_page_refs":sum(map(len,references.values()))}),flush=True)


if __name__ == "__main__": main()
