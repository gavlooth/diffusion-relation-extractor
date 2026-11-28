"""Run on Spark: ~/data/dre/venv/bin/python -m unittest discover -s tests -p 'test_tokenizer_corpus.py'."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location("tokenizer_corpus", Path(__file__).resolve().parents[1] / "scripts/build_tokenizer_corpus.py")
corpus = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(corpus)
except ImportError as error:
    raise unittest.SkipTest(f"tokenizer corpus dependencies unavailable: {error}") from error
import expand_eval_wikipedia_links as family


class CorpusPolicyTests(unittest.TestCase):
    def test_nfc_without_losing_whitespace_or_compatibility_characters(self):
        raw = "  Cafe\u0301\tＡ  x\u200d  \r\nnext  "
        self.assertEqual(list(corpus.windows(raw)), ["  Café\tＡ  x\u200d  \r", "next  "])

    def test_released_wikipedia_titles_become_exact_source_urls(self):
        self.assertEqual(corpus.released_wikipedia_urls({"source":"redocred","language":"en","source_title":"Real title (2020)"}), {"https://en.wikipedia.org/wiki/Real_title_%282020%29"})
        self.assertEqual(corpus.released_wikipedia_urls({"source":"webred","source_id":"http://en.wikipedia.org/wiki/Real_title#section"}), {"https://en.wikipedia.org/wiki/Real_title"})
        self.assertEqual(corpus.released_wikipedia_urls({"source":"klue","language":"ko","source_title":"not a Wikipedia source"}), set())

    def test_publisher_sql_values_stream_across_newlines(self):
        import gzip
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            page = Path(directory)/"page.sql.gz"
            with gzip.open(page,"wt",encoding="utf-8") as f:
                f.write("INSERT INTO `page` VALUES\n(7,0,'ماء',0,0,0,'20261001000000',NULL,1,100,'wikitext',NULL),\n(9,3,'Talk',0,0,0,'20261001000000',NULL,1,100,'wikitext',NULL),\n(10,0,'L\\'Aquila',0,0,0,'20261001000000',NULL,1,100,'wikitext',NULL);\n")
            rows = [(int(m[1]),family.mysql_title(m[2],m[3])) for m in family.sql_rows(page,"page",family.PAGE_RE)]
            self.assertEqual(rows,[(7,"ماء"),(10,"L'Aquila")])
            props = Path(directory)/"page_props.sql.gz"
            with gzip.open(props,"wt",encoding="utf-8") as f:
                f.write("INSERT INTO `page_props` VALUES\n(7,'wikibase_item','Q283',NULL),\n(9,'displaytitle','other property',NULL),\n(10,0x77696b69626173655f6974656d,0x513432,NULL);\n")
            self.assertEqual(list(family.properties(props)),[(7,"Q283"),(10,"Q42")])

    def test_windowing_retains_every_byte_at_unicode_boundaries(self):
        raw = "ह" * 20000
        chunks = list(corpus.windows(raw))
        self.assertEqual("".join(chunks), raw)
        self.assertTrue(all(len(chunk.encode()) <= 16384 for chunk in chunks))

    def test_japanese_is_not_allocated_to_chinese(self):
        self.assertEqual(corpus.script_of("日本語の文章とカタカナ", "Jpan"), "Jpan")
        self.assertEqual(corpus.script_of("中华人民共和国", "Hani"), "Hani")
        self.assertEqual(corpus.script_of("한국어의 문장", "Hang"), "Hang")

    def test_reserving_wikipedia_page_keeps_same_number_in_another_language(self):
        import sqlite3
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE lines(source TEXT,docid TEXT,shard TEXT,rownum INTEGER)")
            db.executemany("INSERT INTO lines VALUES (?,?,?,?)", [
                ("wikipedia", "17", "20231101.el/train-0.parquet", 0),
                ("wikipedia", "17", "20231101.el/train-1.parquet", 1),
                ("wikipedia", "17", "20231101.ja/train-0.parquet", 0),
                ("wikipedia", "18", "20231101.el/train-0.parquet", 1),
                ("fineweb", "17", "data/train-0.parquet", 0),
            ])
            corpus.remove_heldout_documents(db, [
                ("wikipedia", "17", "held-out", "ell", "Grek", "", "20231101.el/train-0.parquet", 0),
            ])
            self.assertEqual(db.execute("SELECT source,docid,shard FROM lines ORDER BY source,shard").fetchall(), [
                ("fineweb", "17", "data/train-0.parquet"),
                ("wikipedia", "18", "20231101.el/train-0.parquet"),
                ("wikipedia", "17", "20231101.ja/train-0.parquet"),
            ])

    def test_reserving_document_without_id_removes_only_its_complete_row(self):
        import sqlite3
        for missing in ("", "None", None):
            with self.subTest(docid=missing), sqlite3.connect(":memory:") as db:
                db.execute("CREATE TABLE lines(source TEXT,docid TEXT,shard TEXT,rownum INTEGER,text TEXT)")
                db.executemany("INSERT INTO lines VALUES (?,?,?,?,?)", [
                    ("fineweb2", missing, "data/train-0.parquet", 7, "diagnostic"),
                    ("fineweb2", missing, "data/train-0.parquet", 7, "same document"),
                    ("fineweb2", missing, "data/train-0.parquet", 8, "different document"),
                    ("fineweb2", missing, "data/train-1.parquet", 7, "different shard"),
                    ("fineweb", missing, "data/train-0.parquet", 7, "different source"),
                ])
                corpus.remove_heldout_documents(db, [
                    ("fineweb2", missing, "diagnostic", "ell", "Grek", "", "data/train-0.parquet", 7),
                ])
                self.assertEqual({row[0] for row in db.execute("SELECT text FROM lines")},
                                 {"different document", "different shard", "different source"})

    def test_finalization_requires_exact_pinned_shards_not_equal_counts(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with corpus.connect(root) as db:
                db.execute("INSERT INTO shards VALUES (?,?,?)", ("fineweb2", "wrong.parquet", "{}"))
            task = ("fineweb2", "ell_Grek", "ell", "Grek", "pinned.parquet", 1)
            with patch.object(corpus, "inventory", return_value=[task]):
                with self.assertRaisesRegex(ValueError, "missing=.*pinned.parquet.*unexpected=.*wrong.parquet"):
                    corpus.finalize(root, [], root / "manifest.json")

    def test_code_switching_has_separate_stratum(self):
        self.assertEqual(corpus.script_of("English words العربية المكتوبة", "Arab"), "Mixed")

    def test_mixture_is_a_document_not_just_a_line_property(self):
        self.assertTrue(corpus.document_is_mixed({"text":"English words\nالعربية المكتوبة"}, "Arab"))
        self.assertTrue(corpus.document_is_mixed({"text":"English et français", "top_langs":'{"eng_Latn_score":0.6,"fra_Latn_score":0.3}'}, "Latn"))
        self.assertFalse(corpus.document_is_mixed({"text":"日本語の文章とカタカナ"}, "Jpan"))
        self.assertFalse(corpus.document_is_mixed({"text":"English words", "top_langs":'{"eng_Latn_score":0.99,"fra_Latn_score":0.01}'}, "Latn"))

    def test_language_aliases_share_caps_across_sources(self):
        self.assertEqual(corpus.canonical_wiki_language("fa"), "fas")
        self.assertEqual(corpus.canonical_wiki_language("zh"), "cmn")
        self.assertEqual(corpus.canonical_wiki_language("simple"), "eng")
        self.assertEqual(corpus.canonical_wiki_language("be-x-old"), "bel")
        self.assertEqual(corpus.canonical_wiki_language("ab"), "abk")
        self.assertEqual(corpus.canonical_wiki_language("ace"), "ace")

    def test_rare_partition_scripts_are_not_relabelled_latin(self):
        self.assertEqual(corpus.script_of("𒀀𒁹𒂗 ab", "Xsux"), "Xsux")
        self.assertEqual(corpus.script_of("𓀀𓀁𓀂 ab", "Egyp"), "Egyp")

    def test_temperature_redistribution_respects_capacity_cap_and_minimum(self):
        counts = {"Latn": 20000000, "Arab": 800000, "Ethi": 30, "Mixed": 600000}
        targets = corpus.capped_weights(counts, 1200000, {"Latn": 700000,"Arab":800000,"Ethi":100000,"Mixed":200000}, {"Arab":100000,"Ethi":100000,"Mixed":200000})
        self.assertAlmostEqual(sum(targets.values()),1200000)
        self.assertEqual(targets["Ethi"],30)
        self.assertEqual(targets["Mixed"],200000)
        self.assertLessEqual(targets["Latn"],700000)
        self.assertGreaterEqual(targets["Arab"],100000)

    def test_source_conditioning_preserves_relative_tail_weights(self):
        cells = [("fineweb","eng","Latn",100),("fineweb2","fin","Latn",100),
                 ("fineweb2","hun","Latn",100),("fineweb2","ell","Grek",100),
                 ("wikipedia","ell","Grek",100)]
        targets = {("eng","Latn"):20,("fin","Latn"):35,("hun","Latn"):35,("ell","Grek"):60}
        conditioned,iterations = corpus.condition_source_budgets(
            cells,targets,{"fineweb":50,"fineweb2":80,"wikipedia":20},
            {"Latn":90,"Grek":60},{"Grek":60})
        self.assertGreater(iterations,0)
        self.assertAlmostEqual(conditioned[("eng","Latn")],50,delta=1e-4)
        self.assertAlmostEqual(conditioned[("fin","Latn")],20,delta=1e-4)
        self.assertAlmostEqual(conditioned[("hun","Latn")],20,delta=1e-4)
        self.assertAlmostEqual(conditioned[("ell","Grek")],60,delta=1e-4)

    def test_unattainable_sample_fails_instead_of_duplicating(self):
        with self.assertRaisesRegex(ValueError,"shortfall"):
            corpus.capped_weights({"Laoo":3},10,{"Laoo":10},{})


if __name__ == "__main__":
    unittest.main()
