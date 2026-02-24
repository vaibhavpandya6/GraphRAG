"""
Run this to inspect what's actually stored in Neo4j.
Usage: python debug_graph.py
"""
from dotenv import load_dotenv
import os
load_dotenv()

from neo4j import GraphDatabase

uri = os.getenv("NEO4J_URI")
user = os.getenv("NEO4J_USERNAME", "neo4j")
password = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(uri, auth=(user, password))

def run(q):
    with driver.session() as s:
        return list(s.run(q))

print("\n=== ALL NODES (id + name) ===")
rows = run("MATCH (n) WHERE NOT n:Chunk AND NOT n:Document RETURN labels(n) AS label, n.id AS id, n.name AS name LIMIT 50")
for r in rows:
    print(f"  {r['label']} | id={r['id']} | name={r['name']}")

print("\n=== ALL RELATIONSHIPS ===")
rows = run("MATCH (a)-[r]->(b) WHERE NOT a:Chunk AND NOT a:Document AND NOT b:Chunk AND NOT b:Document RETURN COALESCE(a.name,a.id) AS from, type(r) AS rel, COALESCE(b.name,b.id) AS to LIMIT 50")
for r in rows:
    print(f"  {r['from']} -[{r['rel']}]-> {r['to']}")

print("\n=== PATH: Dr. Aris → space company ===")
rows = run("""
MATCH path = (p:Person)-[*1..4]->(f:Firm)
WHERE toLower(COALESCE(p.name, p.id)) CONTAINS 'aris'
RETURN [n in nodes(path) | COALESCE(n.name, n.id)] AS node_path,
       [r in relationships(path) | type(r)] AS rel_path
""")
if rows:
    for r in rows:
        print(f"  Nodes: {r['node_path']}")
        print(f"  Rels:  {r['rel_path']}")
else:
    print("  No path found!")

print("\n=== Dr. Aris node ===")
rows = run("MATCH (p:Person) WHERE toLower(COALESCE(p.name,p.id)) CONTAINS 'aris' RETURN p")
for r in rows:
    print(f"  {dict(r['p'])}")

driver.close()
