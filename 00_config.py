# Databricks notebook source
# DBTITLE 1,共通変数の定義
# --- カタログ・スキーマ ---
CATALOG = "konomi_demo_catalog"
SCHEMA = "llm_ops_handson"

# --- エンドポイント ---
# LLM_ENDPOINT = "databricks-claude-sonnet-4-6"
LLM_ENDPOINT = "databricks-claude-opus-4-6"
# EMBEDDING_ENDPOINT = "databricks-gte-large-en"
EMBEDDING_ENDPOINT = "databricks-qwen3-embedding-0-6b"
VS_ENDPOINT = "ka-8f6c4a51-vs-endpoint"

# --- カタログ・スキーマ初期化 ---
# spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

print(f"✅ Catalog:    {CATALOG}")
print(f"✅ Schema:     {SCHEMA}")
print(f"✅ LLM:        {LLM_ENDPOINT}")
print(f"✅ Embedding:  {EMBEDDING_ENDPOINT}")
print(f"✅ VS:         {VS_ENDPOINT}")
