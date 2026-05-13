from src.ingest import ingest_pipeline


if __name__ == "__main__":
    stats = ingest_pipeline()
    print("Ingestion complete:")
    print(stats)
