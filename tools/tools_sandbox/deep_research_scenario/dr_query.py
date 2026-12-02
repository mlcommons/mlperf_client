import json
import sys

from datetime import datetime

from dr_utils import *
from argparse import ArgumentParser


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("-q", "--query", type=str, required=True, help="Query to search for")
    parser.add_argument("--k", type=int, default=1, help="Number of results to return")
    parser.add_argument("-c", "--collection", type=str, default="demo_collection", help="Collection to search in")
    return parser.parse_args()


def main():
    args = parse_args()

    start = datetime.now()

    client = create_client()
    embedding_fn = create_embedding_fn()

    if not client.has_collection(collection_name=args.collection):
        print(json.dumps({"error": f"Collection '{args.collection}' does not exist"}), file=sys.stderr)
        sys.exit(1)

    client.load_collection(collection_name=args.collection)

    query_vectors = embedding_fn.encode_queries([args.query])
    results = client.search(
        collection_name=args.collection,
        data=query_vectors,
        limit=args.k,
        output_fields=["text", "doc_name"],
    )

    hits = []
    for hit in results[0]:
        entity = hit.get("entity", hit)
        hits.append({
            "id": int(hit["id"]),
            "distance": float(hit["distance"]),
            "text": entity.get("text"),
            "doc_name": entity.get("doc_name"),
        })

    end = datetime.now()
    print(f"Time taken: {(end - start).total_seconds()} seconds")

    print(json.dumps({
        "query": args.query,
        "collection": args.collection,
        "k": args.k,
        "results": hits,
    }))


if __name__ == "__main__":
    main()
