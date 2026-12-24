"""Parquet fixtures for ParquetReaderTests: one table written with every codec and encoding the reader supports.

Run from this folder with pyarrow installed: python make_parquet_fixtures.py
Writes parquet/*.parquet and parquet/expected.jsonl (each row as JSON, the way pyarrow reads it back).
"""
import base64, datetime, decimal, json, os
import pyarrow as pa, pyarrow.parquet as pq

N = 240
OUT = "parquet"


def row(i):
    return {
        "id": i,
        "text": None if i % 7 == 0 else f"row {i} " + "é✓" * (i % 3),
        "score": None if i % 11 == 0 else i / 3.0,
        "flag": i % 2 == 0,
        "small": (i % 100) - 50,
        "tags": None if i % 13 == 0 else [f"t{j}" for j in range(i % 4)],
        "messages": [{"role": "user" if j % 2 == 0 else "assistant", "content": f"m{i}-{j}", "n": None if j == 1 else j} for j in range(i % 3)],
        "meta": None if i % 5 == 0 else {"a": i, "b": {"c": str(i)}},
        "nested": [[k for k in range(j)] for j in range(i % 3)],
        "day": datetime.date(2020, 1, 1) + datetime.timedelta(days=i),
        "ts": datetime.datetime(2021, 5, 6, 7, 8, 9, i * 1000 % 1000000),
        "price": decimal.Decimal(i) / 100,
        "blob": bytes([0xFF, i % 256]),
        "kv": [(f"k{j}", j) for j in range(i % 2 + 1)],
    }


schema = pa.schema([
    ("id", pa.int64()), ("text", pa.string()), ("score", pa.float64()), ("flag", pa.bool_()), ("small", pa.int32()),
    ("tags", pa.list_(pa.string())),
    ("messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string()), ("n", pa.int64())]))),
    ("meta", pa.struct([("a", pa.int64()), ("b", pa.struct([("c", pa.string())]))])),
    ("nested", pa.list_(pa.list_(pa.int32()))), ("day", pa.date32()), ("ts", pa.timestamp("us")),
    ("price", pa.decimal128(10, 2)), ("blob", pa.binary()), ("kv", pa.map_(pa.string(), pa.int32())),
])
table = pa.Table.from_pylist([row(i) for i in range(N)], schema=schema)


def plain(o):
    if isinstance(o, datetime.datetime):
        return o.isoformat()
    if isinstance(o, datetime.date):
        return o.isoformat()
    if isinstance(o, decimal.Decimal):
        return float(o)
    if isinstance(o, bytes):
        return base64.b64encode(o).decode()
    raise TypeError(o)


os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/expected.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in table.to_pylist():
        r["kv"] = [{"key": k, "value": v} for k, v in r["kv"]]
        f.write(json.dumps(r, default=plain, ensure_ascii=False) + "\n")
for codec in ["none", "snappy", "gzip", "zstd", "brotli", "lz4"]:
    pq.write_table(table, f"{OUT}/{codec}.parquet", compression=codec, row_group_size=60)
pq.write_table(table, f"{OUT}/v2.parquet", compression="snappy", data_page_version="2.0", row_group_size=100, data_page_size=1024)
pq.write_table(table, f"{OUT}/plain.parquet", use_dictionary=False, compression="zstd", data_page_size=512)
pq.write_table(table, f"{OUT}/delta.parquet", use_dictionary=False, data_page_version="2.0", column_encoding={
    "id": "DELTA_BINARY_PACKED", "small": "DELTA_BINARY_PACKED", "text": "DELTA_BYTE_ARRAY",
    "score": "BYTE_STREAM_SPLIT", "blob": "DELTA_LENGTH_BYTE_ARRAY"})
print("wrote", N, "rows")
