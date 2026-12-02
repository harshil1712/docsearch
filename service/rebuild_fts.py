import json, os, sqlite3
D="/volume2/docker/docsearch/index"
docs=[json.loads(l) for l in open(os.path.join(D,"docs_text.jsonl"))]
db=os.path.join(D,"fts.db")
if os.path.exists(db): os.remove(db)
c=sqlite3.connect(db)
c.execute("CREATE VIRTUAL TABLE fts USING fts5(path, text, tokenize=\x27unicode61 remove_diacritics 2\x27)")
c.executemany("INSERT INTO fts(rowid,path,text) VALUES (?,?,?)",
              [(n, d.get("path",""), d.get("text") or "") for n,d in enumerate(docs)])
c.commit(); c.execute("INSERT INTO fts(fts) VALUES(\x27optimize\x27)"); c.commit(); c.close()
print("fts rebuilt:", len(docs), "rows, columns=(path,text)")
